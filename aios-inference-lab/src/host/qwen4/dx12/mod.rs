//! Experimental Direct3D 12 projection path for Stripe16 Q4.
//! Only load the companion backend from the executable directory when requested.
use super::{
    expert::{DOWN_Q4, GATE_Q4},
    model::silu,
    q8,
    weights::Weights,
};
use std::{collections::HashMap, ffi::c_void, os::windows::ffi::OsStrExt, time::Instant};
mod hot;
mod split;
mod budget;
mod gsq;
pub(crate) mod head6;
type CacheFn = unsafe extern "C" fn(Ptr, *const u8, usize) -> i32;
type Ptr = *mut c_void;
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: Ptr, flags: u32) -> Ptr;
    fn GetProcAddress(module: Ptr, name: *const u8) -> Ptr;
    fn FreeLibrary(module: Ptr) -> i32;
}
type Run = unsafe extern "C" fn(
    Ptr,
    i32,
    *const *const u8,
    u32,
    *const u32,
    u32,
    u32,
    u32,
    u32,
    *mut u32,
) -> i32;

pub(super) struct Engine {
    pub(super) gsq: Option<gsq::Gpu>,
    lib: Ptr,
    ctx: Ptr,
    run: Run,
    chain: unsafe extern "C" fn(Ptr,i32,i32,*const u32,u32,*mut u32)->i32,
    dense_start: unsafe extern "C" fn(Ptr,i32,*const u32,u32,u32)->i32,
    dense_finish: unsafe extern "C" fn(Ptr,*mut u32,u32,u32)->i32,
    split: split::Split,
    pub(super) dense: bool,
    overlap: bool,
    dense_calls: usize,
    dense_wait: f64,
    room: unsafe extern "C" fn(Ptr) -> usize,
    seal: unsafe extern "C" fn(Ptr),
    destroy: unsafe extern "C" fn(Ptr),
    keys: HashMap<String, i32>,
    pub(super) attention: bool,
    full_q8: bool,
    pub(super) hot: Option<hot::Worker>,
    worker: bool,
    compact: bool,
    stream: bool,
    layers: Vec<[i32; 2]>,
    verify: bool,
    calls: usize,
    heads: usize,
    pub(super) gpu_draft: bool,
    draft_calls: usize,
    vectors: usize,
    bytes: u64,
    checked: usize,
}

impl Engine {
    pub(super) fn new(w: &Weights, mode: &str) -> Self {
        assert!(
            matches!(mode, "gpu" | "mixed" | "head"),
            "AIOS_Q4_DX12 expects gpu, mixed, head or off"
        );
        let start = Instant::now();
        let (mut engine, cache) = Self::open(mode);
        engine.dense = std::env::var("AIOS_LAB_Q8_DENSE").as_deref()==Ok("1");
        engine.overlap = std::env::var("AIOS_LAB_Q8_ASYNC").as_deref()==Ok("1");
        engine.split = split::Split::from_env();
        assert!(!engine.split.enabled || (engine.full_q8 && engine.dense && engine.overlap));
        engine.gpu_draft = std::env::var("AIOS_LAB_Q8_DRAFT").as_deref() == Ok("1");
        assert!(!engine.gpu_draft || (engine.full_q8 && mode == "head"));
        let ctx = engine.ctx;
        let mut total = 0;
        for (k, bytes) in &w.matrices {
            let attention = k.contains(".self_attn.") || k.contains(".linear_attn.");
            let trunk = engine.dense && k.starts_with("layers.") &&
                (k.ends_with(".linear_attn.in_proj_qkv.weight") || k.ends_with(".self_attn.q_proj.weight"));
            if !trunk && k != "lm_head.weight" && !(mode != "head" && attention && bytes.len() >= 512 * 1024)
            {
                continue;
            }
            let mut packed;
            let bytes: &[u8] = if engine.full_q8 {
                assert!(trunk || k=="lm_head.weight");
                assert_eq!(bytes.len(), (if trunk {8192} else {248320}) * 64 * 34);
                packed = transpose_q8(bytes, 64);
                if engine.split.enabled && trunk && k.ends_with(".linear_attn.in_proj_qkv.weight") {
                    let z = &w.matrices[&k.replace(".in_proj_qkv.", ".in_proj_z.")];
                    assert_eq!(z.len(), 4096 * split::STRIDE);
                    packed.extend_from_slice(&transpose_q8(&z[..split::ROWS * split::STRIDE],64));
                }
                &packed
            } else {
                bytes
            };
            let key = unsafe { cache(ctx, bytes.as_ptr(), bytes.len()) };
            assert!(key >= 0, "DX12 weight transfer {k}");
            engine.keys.insert(k.clone(), key);
            total += bytes.len();
        }
        assert!(engine.keys.contains_key("lm_head.weight"));
        if engine.dense { assert_eq!(engine.keys.len(),41); }
        let count = std::env::var("AIOS_DX_EXPERT_LAYERS")
            .map_or(0, |s| s.parse::<usize>().expect("layer count"));
        assert!(
            count <= 12 && (!(engine.stream || engine.full_q8) || count == 0),
            "use 0..12 layers in head or mixed mode"
        );
        for layer in (40 - count)..40 {
            let maps = w.experts[layer][0].mmap.as_ref().unwrap();
            let mut keys = [0; 2];
            for j in 0..2 {
                let bytes = maps[j].as_slice();
                assert_eq!(bytes.len(), 256 * [GATE_Q4, DOWN_Q4][j]);
                keys[j] = unsafe { cache(ctx, bytes.as_ptr(), bytes.len()) };
                assert!(keys[j] >= 0, "DX12 expert transfer");
                total += bytes.len();
            }
            engine.layers.push(keys);
        }
        if std::env::var("AIOS_LAB_GSQ_GPU").as_deref()==Ok("1") {
            assert!(engine.full_q8 && mode=="head" && w.iq3.iter().any(Option::is_some));
            engine.gsq=Some(gsq::Gpu::upload(&engine,cache,w));
        }
        if engine.full_q8 {
            unsafe { (engine.seal)(engine.ctx) };
        }
        if let Ok(profile) = std::env::var("AIOS_LAB_HOT_PROFILE") {
            assert!(engine.full_q8 && mode == "head");
            engine.hot = Some(hot::Worker::new(w, &profile, engine.verify));
        }
        eprintln!("dx12_expert_layers={count}");
        eprintln!(
            "dx12_mode={mode} matrices={} bytes={total} verify={} init_ms={:.3}",
            engine.keys.len(),
            engine.verify,
            start.elapsed().as_secs_f64() * 1e3
        );
        engine
    }
    fn open(mode: &str) -> (Self, CacheFn) {
        let file = std::env::current_exe()
            .unwrap()
            .with_file_name("aios_dx12.dll");
        let path: Vec<_> = file.as_os_str().encode_wide().chain([0]).collect();
        let lib = unsafe { LoadLibraryExW(path.as_ptr(), std::ptr::null_mut(), 0x800) };
        assert!(
            !lib.is_null(),
            "cannot load {}: {}",
            file.display(),
            std::io::Error::last_os_error()
        );
        macro_rules! sym {
            ($name:literal,$ty:ty) => {{
                let p = unsafe { GetProcAddress(lib, concat!($name, "\0").as_ptr()) };
                assert!(!p.is_null());
                unsafe { std::mem::transmute::<Ptr, $ty>(p) }
            }};
        }
        let create = sym!("dx_create", unsafe extern "C" fn() -> Ptr);
        let cache = sym!(
            "dx_cache",
            unsafe extern "C" fn(Ptr, *const u8, usize) -> i32
        );
        let ctx = unsafe { create() };
        assert!(!ctx.is_null(), "Direct3D 12 device initialization failed");
        let engine = Self {
            gsq: None,
            lib,
            ctx,
            run: sym!("dx_run_v3", Run),
            chain: sym!("dx_hot_chain",unsafe extern "C" fn(Ptr,i32,i32,*const u32,u32,*mut u32)->i32),
            dense_start: sym!("dx_dense_rows_start",unsafe extern "C" fn(Ptr,i32,*const u32,u32,u32)->i32),
            dense_finish: sym!("dx_dense_rows_finish",unsafe extern "C" fn(Ptr,*mut u32,u32,u32)->i32),
            split: split::Split::default(),
            dense:false, overlap:false, dense_calls:0, dense_wait:0.,
            room: sym!("dx_room", unsafe extern "C" fn(Ptr) -> usize),
            seal: sym!("dx_seal", unsafe extern "C" fn(Ptr)),
            destroy: sym!("dx_destroy", unsafe extern "C" fn(Ptr)),
            keys: HashMap::new(),
            attention: mode != "head",
            full_q8: q8::weight_format() == q8::WeightFormat::Q8,
            hot: None,
            worker: mode == "worker",
            compact: mode == "worker" && std::env::var("AIOS_LAB_Q8_COMPACT").as_deref() == Ok("1"),
            stream: mode == "gpu",
            layers: vec![],
            verify: std::env::var("AIOS_DX_VERIFY").as_deref() == Ok("1"),
            calls: 0,
            heads: 0,
            gpu_draft: false,
            draft_calls: 0,
            vectors: 0,
            bytes: 0,
            checked: 0,
        };
        (engine, cache)
    }
    // The closure borrows only the CPU pool. The exclusive engine borrow
    // prevents another submission until the readback fence is consumed.
    pub(super) fn trunk<const N:usize>(&mut self,k:&str,w:&[u8],z:Option<&[u8]>,x:&[Vec<f32>;N],
        cpu:impl FnOnce(usize)->Vec<[Vec<f32>;N]>)->([Vec<f32>;N],Vec<[Vec<f32>;N]>) {
        assert!(self.dense && (1..=16).contains(&N) && x.iter().all(|r|r.len()==2048));
        let timed = (self.split.enabled && z.is_some()).then(Instant::now);
        let extra = if timed.is_some() && self.split.choose(N) { split::ROWS } else { 0 };
        let rows = 8192 + extra;
        let records=self.pack(x);
        let mut out=vec![0u32;rows*N];
        assert_eq!(unsafe{(self.dense_start)(self.ctx,self.keys[k],records.as_ptr(),N as u32,rows as u32)},0,"dense submit");
        let mut task=Some(||cpu(extra * split::STRIDE));
        let side=if self.overlap {Some(task.take().unwrap()())} else {None};
        let start=Instant::now();
        assert_eq!(unsafe{(self.dense_finish)(self.ctx,out.as_mut_ptr(),N as u32,rows as u32)},0,"dense finish");
        self.dense_wait+=start.elapsed().as_secs_f64()*1e3;
        self.dense_calls+=1;
        self.calls+=1;
        let mut side=side.unwrap_or_else(||task.take().unwrap()());
        let first = std::array::from_fn(|i| {
            let row = &out[i*rows..(i+1)*rows];
            if extra != 0 {
                let mut merged=Vec::with_capacity(4096);
                merged.extend(row[8192..].iter().copied().map(f32::from_bits));
                merged.extend_from_slice(&side[0][i]);
                assert_eq!(merged.len(),4096);
                side[0][i]=merged;
            }
            row[..8192].iter().copied().map(f32::from_bits).collect()
        });
        if let Some(t) = timed {
            self.split.observe(N,extra!=0,t.elapsed().as_nanos() as f64);
        }
        if self.verify {
            let reference=q8::local_batch(w,x.each_ref().map(Vec::as_slice));
            for (a,b) in out.chunks_exact(rows).zip(reference){self.check(&a[..8192],&b,k);}
            if let Some(z) = z.filter(|_| self.split.enabled) {
                let expected=q8::local_batch(z,x.each_ref().map(Vec::as_slice));
                for (got, reference) in side[0].iter().zip(expected) {
                    assert_eq!(got.len(),reference.len());
                    assert!(got.iter().zip(reference).all(|(a,b)|a.to_bits()==b.to_bits()),
                        "DX12 Z projection mismatch {k} width {N} prefix {extra}");
                    self.split.verified(got.len());
                }
            }
        }
        (first, side)
    }
    fn dispatch(
        &mut self,
        key: i32,
        weights: &[&[u8]],
        records: &[u32],
        n: usize,
        rows: usize,
        blocks: usize,
        reduce: bool,
    ) -> Vec<u32> {
        assert!((1..=128).contains(&n) && (1..=256).contains(&blocks));
        assert!(rows > 0 && rows <= 248320 && rows % 16 == 0 && (!reduce || rows % 128 == 0));
        let stride = if self.full_q8 {
            assert!(key >= 0 && weights.is_empty());
            if self.worker {
                assert!(!reduce && matches!((rows, blocks), (1024, 64) | (2048, 16)));
            } else {
                let draft = self.gpu_draft && rows == 40960 && !reduce && n == 1;
                assert!((rows == 248320 || draft) && blocks == 64 && n <= 16);
            }
            17 * blocks + 1
        } else {
            10 * blocks + 1
        };
        assert_eq!(records.len(), n * stride);
        let limit = if key < 0 { weights.len() } else { 256 };
        assert!(
            records
                .chunks_exact(stride)
                .all(|r| (r[0] as usize) < limit)
        );
        let ptrs: Vec<_> = weights
            .iter()
            .map(|w| {
                assert_eq!(w.len(), rows * blocks * 18);
                self.bytes += w.len() as u64;
                w.as_ptr()
            })
            .collect();
        let mut out = vec![0u32; n * rows / if reduce { 64 } else { 1 }];
        let rc = unsafe {
            (self.run)(
                self.ctx,
                key,
                ptrs.as_ptr(),
                ptrs.len() as u32,
                records.as_ptr(),
                n as u32,
                rows as u32,
                blocks as u32,
                reduce as u32 | ((self.full_q8 as u32) << 1) | ((self.compact as u32) << 2),
                out.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "DX12 projection");
        self.calls += 1;
        out
    }
    fn check(&mut self, got: &[u32], expected: &[f32], label: &str) {
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(expected).enumerate() {
            assert_eq!(
                *a,
                b.to_bits(),
                "DX12 mismatch {label} row {i}: {} != {b}",
                f32::from_bits(*a)
            );
        }
        self.checked += got.len();
    }
    fn pack<const N: usize>(&self, x: &[Vec<f32>; N]) -> Vec<u32> {
        let mut records = Vec::new();
        for v in x {
            records.push(0);
            if self.full_q8 {
                q8::head_record_q16(v, &mut records);
            } else {
                q8::head_record(v, &mut records);
            }
        }
        records
    }
    pub(super) fn project<const N: usize>(
        &mut self,
        k: &str,
        w: &[u8],
        x: &[Vec<f32>; N],
    ) -> Option<[Vec<f32>; N]> {
        let key = *self.keys.get(k)?;
        let blocks = x[0].len() / 32;
        let rows = w.len() / (blocks * if self.full_q8 { 34 } else { 18 });
        let out = self.dispatch(key, &[], &self.pack(x), N, rows, blocks, false);
        if self.verify {
            let reference = q8::local_batch(w, x.each_ref().map(Vec::as_slice));
            for (a, b) in out.chunks_exact(rows).zip(reference) {
                self.check(a, &b, k);
            }
        }
        Some(std::array::from_fn(|i| {
            out[i * rows..(i + 1) * rows]
                .iter()
                .copied()
                .map(f32::from_bits)
                .collect()
        }))
    }
    pub(super) fn predict<const N: usize>(&mut self, w: &[u8], x: &[Vec<f32>; N]) -> [usize; N] {
        const ROWS: usize = 248320;
        let key = self.keys["lm_head.weight"];
        let records = self.pack(x);
        let out = self.dispatch(key, &[], &records, N, ROWS, 64, true);
        let ids = std::array::from_fn(|i| {
            out[i * (ROWS / 64)..(i + 1) * (ROWS / 64)]
                .chunks_exact(2)
                .max_by_key(|p| (p[0], p[1]))
                .unwrap()[1] as usize
        });
        self.heads += N;
        if self.verify {
            let reference = self.project("lm_head.weight", w, x).unwrap();
            for (id, scores) in ids.iter().zip(reference) {
                assert_eq!(
                    *id,
                    scores
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                );
            }
        }
        ids
    }
    pub(super) fn draft_scores(
        &mut self,
        x: &[f32],
        reference: impl FnOnce() -> Vec<f32>,
    ) -> Vec<f32> {
        assert!(self.gpu_draft);
        let key = self.keys["lm_head.weight"];
        let scores = self.dispatch(key, &[], &draft_record(x), 1, 40960, 64, false);
        if self.verify {
            self.check(&scores, &reference(), "draft");
        }
        self.draft_calls += 1;
        scores.into_iter().map(f32::from_bits).collect()
    }
    pub(super) fn handles(&self, layer: usize) -> bool {
        self.stream || (40 - self.layers.len()..40).contains(&layer)
    }
    pub(super) fn experts<const N: usize>(
        &mut self,
        layer: usize,
        x: &[Vec<f32>; N],
        routes: &[Vec<usize>; N],
        g: &[u8],
        d: &[u8],
    ) -> Vec<u32> {
        let [gate_id, down_id] = if self.stream {
            [-1, -1]
        } else {
            self.layers[layer - (40 - self.layers.len())]
        };
        let mut slots = [usize::MAX; 256];
        let (mut gates, mut downs, mut packed) = (vec![], vec![], vec![]);
        for (input, ids) in x.iter().zip(routes) {
            assert_eq!(ids.len(), 8);
            let mut r = Vec::new();
            q8::head_record(input, &mut r);
            for &id in ids {
                if slots[id] == usize::MAX {
                    slots[id] = gates.len();
                    gates.push(&g[id * GATE_Q4..(id + 1) * GATE_Q4]);
                    downs.push(&d[id * DOWN_Q4..(id + 1) * DOWN_Q4]);
                }
                packed.push(if self.stream { slots[id] } else { id } as u32);
                packed.extend_from_slice(&r);
            }
        }
        let pair = self.dispatch(
            gate_id,
            if self.stream { &gates } else { &[] },
            &packed,
            N * 8,
            1024,
            64,
            false,
        );
        packed.clear();
        let mut mid = [0f32; 512];
        for (i, values) in pair.chunks_exact(1024).enumerate() {
            let slot = slots[routes[i / 8][i % 8]];
            if self.verify {
                let [reference] = q8::local_batch(gates[slot], [&x[i / 8]]);
                self.check(values, &reference, "gate_up");
            }
            for j in 0..512 {
                mid[j] = silu(f32::from_bits(values[j])) * f32::from_bits(values[j + 512]);
            }
            packed.push(if self.stream {
                slot
            } else {
                routes[i / 8][i % 8]
            } as u32);
            q8::head_record(&mid, &mut packed);
        }
        let result = self.dispatch(
            down_id,
            if self.stream { &downs } else { &[] },
            &packed,
            N * 8,
            2048,
            16,
            false,
        );
        self.vectors += N * 8;
        if self.verify {
            for (i, v) in result.chunks_exact(2048).enumerate() {
                let slot = slots[routes[i / 8][i % 8]];
                let [reference] = super::channel::guided::residual::tiled(
                    gates[slot],
                    downs[slot],
                    [&x[i / 8]],
                    false,
                    None,
                );
                self.check(v, &reference, "down");
            }
        }
        result
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        if !self.worker {
            if self.split.enabled { self.split.report(); }
            if self.dense {
                eprintln!("dense_calls={} overlap={} dense_wait_ms={:.3}",self.dense_calls,self.overlap,self.dense_wait);
            }
            if self.gpu_draft {
                eprintln!(
                    "dx12_drafts={} draft_rows=40960 draft_checked={}",
                    self.draft_calls,
                    if self.verify { self.draft_calls * 40960 } else { 0 }
                );
            }
            eprintln!(
                "dx12_calls={} heads={} experts={} streamed={} checked={}",
                self.calls, self.heads, self.vectors, self.bytes, self.checked
            );
        }
        unsafe {
            (self.destroy)(self.ctx);
            FreeLibrary(self.lib);
        }
    }
}

// Match PackedHead::project. The DX12 Q8 record reserves 64 scales but
// the draft needs only the first, applied after the last block.
fn draft_record(x: &[f32]) -> Vec<u32> {
    assert_eq!(x.len(), 2048);
    let step = x.iter().fold(1e-16f32, |a, v| a.max(v.abs())) / 8191.;
    let quant = |v: f32| (v / step).round() as i16 as u16 as u32;
    let mut record = vec![0; 1 + 64 * 17];
    for (j, pair) in x.chunks_exact(2).enumerate() {
        record[j + 1] = quant(pair[0]) | (quant(pair[1]) << 16);
    }
    record[1025] = step.to_bits();
    record
}

// Adjacent shader lanes read adjacent words. Preserve the exact half scale
// and all signed bytes; two padding bytes keep all loads word-aligned.
fn transpose_q8(src: &[u8], blocks: usize) -> Vec<u8> {
    assert!(blocks > 0 && src.len() % (32 * blocks * 34) == 0);
    let mut dst = vec![0u8; src.len() / 34 * 36];
    for (rows, target) in src
        .chunks_exact(32 * blocks * 34)
        .zip(dst.chunks_exact_mut(32 * blocks * 36))
    {
        for (i, block) in rows.chunks_exact(34).enumerate() {
            let start = (i % blocks) * 32 * 36 + (i / blocks) * 4;
            target[start..start + 2].copy_from_slice(&block[..2]);
            for (j, word) in block[2..].chunks_exact(4).enumerate() {
                let at = start + 128 * (j + 1);
                target[at..at + 4].copy_from_slice(word);
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::transpose_q8;

    #[test]
    fn draft_record_signed_pairs_rounding_and_scale() {
        let mut x = vec![0.; 2048];
        let zero = super::draft_record(&x);
        assert_eq!(zero.len(), 1089);
        assert!(zero[..1025].iter().all(|&v| v == 0));
        assert!(f32::from_bits(zero[1025]) > 0.);
        x[..4].copy_from_slice(&[-8191., 8191., 0.5, -0.5]);
        x[2047] = -7.;
        let record = super::draft_record(&x);
        assert_eq!(record[1], 0x1fff_e001);
        assert_eq!(record[2], 0xffff_0001);
        assert_eq!(record[1024], 0xfff9_0000);
        assert_eq!(record[1025], 1f32.to_bits());
    }

    #[test]
    fn all_q8_scales_and_signed_bytes_survive_transpose() {
        let blocks = 64;
        let raw: Vec<u8> = (0..96 * blocks * 34)
            .map(|i| (i * 137 + i / 67) as u8)
            .collect();
        let packed = transpose_q8(&raw, blocks);
        assert_eq!(packed.len(), 96 * blocks * 36);
        for row in 0..96 {
            for b in 0..blocks {
                let src = (row * blocks + b) * 34;
                let at = ((row / 32 * blocks + b) * 9 * 32 + row % 32) * 4;
                assert_eq!(&packed[at..at + 2], &raw[src..src + 2]);
                assert_eq!(&packed[at + 2..at + 4], &[0, 0]);
                for i in 0..32 {
                    assert_eq!(packed[at + 128 * (1 + i / 4) + i % 4], raw[src + 2 + i]);
                }
            }
        }
    }
}
