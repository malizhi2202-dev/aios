//! Direct3D projections for mixed GSQ expert layers. Dispatch the unmodified
//! router choices. Optional chain also computes SiLU and the ordered sum on device.
use super::super::iq3::Experts;
use super::{CacheFn, Engine, GetProcAddress, Ptr, Weights, silu};
type Run = unsafe extern "C" fn(Ptr, i32, *const u32, u32, u32, u32, u32, *mut u32) -> i32;
type Chain =
    unsafe extern "C" fn(Ptr, *const i32, *const u32, *const u32, u32, *mut f32, u32) -> i32;
pub(in crate::host::qwen4) struct Gpu {
    ctx: Ptr,
    run: Run,
    keys: [[(i32, u32); 3]; 40],
    calls: [usize; 40],
    verify: bool,
    checked: usize,
    chain: Option<Chain>,
    batches: usize,
    mid_changed: usize,
    mid_max: f32,
    final_max: f32,
    final_changed: usize,
    elapsed: std::time::Duration,
}
impl Gpu {
    pub(super) fn upload(e: &Engine, cache: CacheFn, w: &Weights) -> Self {
        let addr = unsafe { GetProcAddress(e.lib, c"dx_run_gsq".as_ptr().cast()) };
        assert!(!addr.is_null(), "rebuild aios_dx12.dll for GSQ");
        let run = unsafe { std::mem::transmute::<Ptr, Run>(addr) };
        let mut keys = [[(-1, 0); 3]; 40];
        let mut size = 0;
        for (layer, iq) in w.iq3.iter().enumerate() {
            let Some(iq) = iq else { continue };
            for part in 0..3 {
                let (kind, bytes) = iq.stripe(part);
                assert!(
                    unsafe { (e.room)(e.ctx) } > bytes.len() + (128 << 20),
                    "insufficient DX12 budget for GSQ"
                );
                let key = unsafe { cache(e.ctx, bytes.as_ptr(), bytes.len()) };
                assert!(key >= 0, "DX12 GSQ upload");
                keys[layer][part] = (key, kind);
                size += bytes.len();
            }
            eprintln!("gsq_upload={layer} types={:?}", keys[layer].map(|p| p.1));
        }
        let verify = std::env::var("AIOS_LAB_GSQ_VERIFY").as_deref() == Ok("1");
        let chain = (std::env::var("AIOS_LAB_GSQ_CHAIN").as_deref() == Ok("1")).then(|| {
            let addr = unsafe { GetProcAddress(e.lib, c"dx_gsq_chain".as_ptr().cast()) };
            assert!(!addr.is_null(), "rebuild aios_dx12.dll for GSQ chain");
            unsafe { std::mem::transmute::<Ptr, Chain>(addr) }
        });
        eprintln!("gsq_dx_bytes={size} gsq_verify={verify}");
        Self {
            ctx: e.ctx,
            run,
            keys,
            calls: [0; 40],
            verify,
            checked: 0,
            chain,
            batches: 0,
            mid_changed: 0,
            mid_max: 0.,
            final_max: 0.,
            final_changed: 0,
            elapsed: Default::default(),
        }
    }
    fn project(
        &mut self,
        layer: usize,
        part: usize,
        iq: &Experts,
        records: &[u32],
        n: usize,
    ) -> Vec<f32> {
        let (key, kind) = self.keys[layer][part];
        let (rows, cols) = if part == 2 { (2048, 512) } else { (512, 2048) };
        assert!(key >= 0 && (1..=128).contains(&n));
        assert_eq!(records.len(), n * (cols + 1));
        let mut out = vec![0f32; n * rows];
        let rc = unsafe {
            (self.run)(
                self.ctx,
                key,
                records.as_ptr(),
                n as u32,
                rows as u32,
                (cols / 256) as u32,
                kind,
                out.as_mut_ptr().cast(),
            )
        };
        assert_eq!(rc, 0, "GSQ projection");
        if self.verify {
            for (row, rec) in out.chunks_exact(rows).zip(records.chunks_exact(cols + 1)) {
                let x = rec[1..]
                    .iter()
                    .copied()
                    .map(f32::from_bits)
                    .collect::<Vec<_>>();
                let reference = iq.reference(part, rec[0] as usize, &x);
                assert_eq!(reference.len(), row.len());
                for (i, (a, b)) in row.iter().zip(reference).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "GSQ layer {layer} projection {part} expert {} row {i}: {a} vs {b}",
                        rec[0]
                    );
                }
                self.checked += rows;
            }
        }
        out
    }
    fn chained<const N: usize>(
        &mut self,
        run: Chain,
        layer: usize,
        iq: &Experts,
        x: &[Vec<f32>; N],
        routes: &[Vec<usize>; N],
        scores: &[Vec<f32>; N],
        out: &mut [Vec<f32>; N],
    ) {
        assert!((1..=16).contains(&N));
        let mut records = Vec::with_capacity(N * 4112);
        for i in 0..N {
            assert_eq!(
                (routes[i].len(), scores[i].len(), x[i].len(), out[i].len()),
                (8, 8, 2048, 2048)
            );
            records.extend(routes[i].iter().map(|&id| u32::try_from(id).unwrap()));
            records.extend(
                scores[i]
                    .iter()
                    .chain(&x[i])
                    .chain(&out[i])
                    .map(|v| v.to_bits()),
            );
        }
        let keys = self.keys[layer].map(|p| p.0);
        let kinds = self.keys[layer].map(|p| p.1);
        let mut y = vec![0f32; if self.verify { 491520 } else { N * 2048 }];
        let rc = unsafe {
            run(
                self.ctx,
                keys.as_ptr(),
                kinds.as_ptr(),
                records.as_ptr(),
                N as u32,
                y.as_mut_ptr(),
                y.len() as u32,
            )
        };
        assert_eq!(rc, 0, "GSQ chained dispatch");
        for i in 0..N {
            let result = &y[i * 2048..(i + 1) * 2048];
            if self.verify {
                let mut ordered = out[i].clone();
                let mut reference = ordered.clone();
                for rank in 0..8 {
                    let id = routes[i][rank];
                    let j = i * 8 + rank;
                    let read = |base: usize, len: usize| &y[base + j * len..base + (j + 1) * len];
                    let mid = read(425984, 512);
                    let down = read(32768, 2048);
                    for (part, got, input) in [
                        (0, read(294912, 512), x[i].as_slice()),
                        (1, read(360448, 512), x[i].as_slice()),
                        (2, down, mid),
                    ] {
                        for (a, b) in got.iter().zip(iq.reference(part, id, input)) {
                            assert_eq!(
                                a.to_bits(),
                                b.to_bits(),
                                "layer {layer} expert {id} projection {part}"
                            );
                        }
                        self.checked += got.len();
                    }
                    let mut cpu_mid = [0.; 512];
                    for k in 0..512 {
                        let v = silu(read(294912, 512)[k]) * read(360448, 512)[k];
                        cpu_mid[k] = v;
                        assert!(v.is_finite() && mid[k].is_finite());
                        self.mid_max = self.mid_max.max((v - mid[k]).abs());
                        self.mid_changed += usize::from(v.to_bits() != mid[k].to_bits());
                    }
                    for (k, v) in iq.reference(2, id, &cpu_mid).into_iter().enumerate() {
                        ordered[k] += scores[i][rank] * down[k];
                        reference[k] += scores[i][rank] * v;
                    }
                }
                for k in 0..2048 {
                    assert_eq!(result[k].to_bits(), ordered[k].to_bits(), "GSQ rank order");
                    assert!(result[k].is_finite() && reference[k].is_finite());
                    self.final_changed +=
                        usize::from(reference[k].to_bits() != result[k].to_bits());
                    self.final_max = self.final_max.max((reference[k] - result[k]).abs());
                }
            }
            out[i].copy_from_slice(result);
        }
    }
    pub(in crate::host::qwen4) fn add<const N: usize>(
        &mut self,
        layer: usize,
        iq: &Experts,
        x: &[Vec<f32>; N],
        routes: &[Vec<usize>; N],
        scores: &[Vec<f32>; N],
        out: &mut [Vec<f32>; N],
    ) {
        let n = N * 8;
        let start = std::time::Instant::now();
        self.batches += 1;
        if let Some(run) = self.chain {
            self.chained(run, layer, iq, x, routes, scores, out);
            self.calls[layer] += n;
            self.elapsed += start.elapsed();
            return;
        }
        let mut records = Vec::with_capacity(n * 2049);
        for (row, ids) in x.iter().zip(routes) {
            assert_eq!((row.len(), ids.len()), (2048, 8));
            for &id in ids {
                records.push(id as u32);
                records.extend(row.iter().map(|f| f.to_bits()));
            }
        }
        let gate = self.project(layer, 0, iq, &records, n);
        let up = self.project(layer, 1, iq, &records, n);
        records.clear();
        for (j, &id) in routes.iter().flatten().enumerate() {
            records.push(id as u32);
            for k in j * 512..(j + 1) * 512 {
                records.push((silu(gate[k]) * up[k]).to_bits());
            }
        }
        let down = self.project(layer, 2, iq, &records, n);
        for (j, row) in down.chunks_exact(2048).enumerate() {
            let weight = scores[j / 8][j % 8];
            for (dst, &v) in out[j / 8].iter_mut().zip(row) {
                *dst += weight * v;
            }
        }
        self.calls[layer] += n;
        self.elapsed += start.elapsed();
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        eprintln!(
            "gsq_chain={} batches={} submissions={} gsq_ms={:.4} mid_changed={} mid_max={} final_changed={} final_max={}",
            self.chain.is_some(),
            self.batches,
            self.batches * if self.chain.is_some() { 1 } else { 3 },
            self.elapsed.as_secs_f64() * 1000.,
            self.mid_changed,
            self.mid_max,
            self.final_changed,
            self.final_max
        );
        eprintln!(
            "gsq_gpu_vectors={:?} gsq_checked={}",
            self.calls, self.checked
        );
    }
}
