//! One Q8 core, Q4 switch and Q4 tail. Only the middle group can
//! request a separate Q4 approximation to the Q8 minus Q4 residual.
use super::*;
mod tiles;
pub(crate) use tiles::{Async, tiled};
const CORE: usize = bytes(MAIN, 34);
const MID: usize = bytes(SWITCH, 18);
pub(crate) const BASE_DOWN: usize = CORE + MID + bytes(LOW, 18);
pub(crate) const BASE_GATE: usize = BASE_DOWN * 2;
const CORRECTION: usize = MID * 3;

#[cfg(test)]
fn split(src: &[u8], factor: usize) -> (Vec<u8>, Vec<u8>) {
    use crate::host::gguf::{GgmlType, dequantize_row};
    let start = CORE * factor;
    let end = start + bytes(SWITCH, 34) * factor;
    assert_eq!(src.len(), DOWN * factor);
    let mut high = vec![0.; factor * SWITCH * DIM];
    let mut low = high.clone();
    dequantize_row(GgmlType::Q8_0, &src[start..end], &mut high).unwrap();
    dequantize_row(GgmlType::Q4_0, &src[end..end + MID * factor], &mut low).unwrap();
    let diff: Vec<_> = high
        .iter()
        .zip(low)
        .flat_map(|(a, b)| (((a - b).to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    ([&src[..start], &src[end..]].concat(), pack4(&diff))
}

fn eval_group<const N: usize>(
    g: &[u8],
    d: &[u8],
    xs: [&[f32]; N],
    q4: bool,
    delta: Option<(&[u8], [bool; N])>,
) -> [Vec<f32>; N] {
    let project = |w: &[u8], v: [&[f32]; N]| {
        if q4 {
            many4(w, v)
        } else {
            q8::local_batch(w, v)
        }
    };
    let mut pair = project(g, xs);
    if let Some((r, high)) = delta {
        add_selected(&r[..2 * MID], xs, high, &mut pair);
    }
    for p in &mut pair {
        let n = p.len() / 2;
        for i in 0..n {
            p[i] = silu(p[i]) * p[i + n];
        }
        p.truncate(n);
    }
    let z = pair.each_ref().map(Vec::as_slice);
    let mut y = project(d, z);
    if let Some((r, high)) = delta {
        add_selected(&r[2 * MID..], z, high, &mut y);
    }
    y
}
fn add_selected<const N: usize>(
    w: &[u8],
    xs: [&[f32]; N],
    high: [bool; N],
    out: &mut [Vec<f32>; N],
) {
    let stride = xs[0].len() / 32 * 18;
    assert_eq!(w.len(), stride * out[0].len());
    let ids: Vec<_> = (0..N).filter(|&i| high[i]).collect();
    // A correction tile is decoded once per selected group. Keep the original
    // routing order when scattering its contributions.
    let mut tile = |ids: &[usize]| {
        for (j, row) in w.chunks_exact(stride).enumerate() {
            let values = match ids {
                &[a, b, c, d] => unsafe { dot4_batch(row, [xs[a], xs[b], xs[c], xs[d]]) },
                &[a, b, c] => {
                    let [x, y, z] = unsafe { dot4_batch(row, [xs[a], xs[b], xs[c]]) };
                    [x, y, z, 0.]
                }
                &[a, b] => {
                    let [x, y] = unsafe { dot4_batch(row, [xs[a], xs[b]]) };
                    [x, y, 0., 0.]
                }
                &[a] => [unsafe { dot4(row, xs[a]) }, 0., 0., 0.],
                _ => unreachable!(),
            };
            for (&i, v) in ids.iter().zip(values) {
                out[i][j] += v;
            }
        }
    };
    for group in ids.chunks(4) {
        tile(group);
    }
}
fn many4<const N: usize>(w: &[u8], xs: [&[f32]; N]) -> [Vec<f32>; N] {
    let stride = xs[0].len() / 32 * 18;
    assert_eq!(w.len() % stride, 0);
    let mut out = std::array::from_fn(|_| vec![0.; w.len() / stride]);
    for (j, row) in w.chunks_exact(stride).enumerate() {
        let ys = unsafe { dot4_batch(row, xs) };
        for i in 0..N {
            out[i][j] = ys[i];
        }
    }
    out
}
#[cfg(test)]
fn evaluate<const N: usize>(
    g: &[u8],
    d: &[u8],
    xs: [&[f32]; N],
    delta: Option<(&[u8], [bool; N])>,
) -> [Vec<f32>; N] {
    evaluate_impl::<N, false>(g, d, xs, || delta)
}
fn evaluate_impl<'a, const N: usize, const TILED: bool>(
    g: &[u8],
    d: &[u8],
    xs: [&[f32]; N],
    correction: impl FnOnce() -> Option<(&'a [u8], [bool; N])>,
) -> [Vec<f32>; N] {
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    );
    assert!(xs.iter().all(|x| x.len() == DIM));
    assert_eq!((g.len(), d.len()), (BASE_GATE, BASE_DOWN));
    let eval = if TILED { tiled::<N> } else { eval_group::<N> };
    let mut out = eval(&g[..2 * CORE], &d[..CORE], xs, false, None);
    let delta = correction();
    for (a, b, extra) in [(CORE, CORE + MID, delta), (CORE + MID, BASE_DOWN, None)] {
        let t = eval(&g[2 * a..2 * b], &d[a..b], xs, true, extra);
        for (y, z) in out.iter_mut().zip(t) {
            for (k, v) in y.iter_mut().zip(z) {
                *k += v;
            }
        }
    }
    out
}
fn signature_v2(root: &Path, cache: &Path) -> String {
    format!("residual-q4-v1/{}", signature(root, cache))
}

#[test]
#[ignore = "offline conversion, requires 0036 plus original Q8"]
fn convert() {
    use engine::{expert, sparse, weights};
    use std::{
        io::{Read, Write},
        path::PathBuf,
        time::Instant,
    };
    let start = Instant::now();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let base = root.join("models/qwen4-parts");
    let cache = root.join("output/qwen4-q8-v1");
    let path = |k: &str| PathBuf::from(std::env::var_os(k).unwrap());
    let src = path("AIOS_RESIDUAL_SOURCE");
    let dest = path("AIOS_RESIDUAL_DEST");
    assert_eq!(
        fs::read_to_string(src.join("complete")).unwrap(),
        signature(&base, &cache)
    );
    fs::create_dir(&dest).unwrap();
    let samples = sparse::replay(
        &base,
        &cache,
        &weights::index(&base, false),
        "AIOS_CHANNEL_CAL",
        8,
    );
    let mut manifest = fs::File::create_new(dest.join("hashes.tsv")).unwrap();
    let mut scores = Vec::new();
    for l in 0..40 {
        let guides = fs::read(src.join(format!("{l}.guide"))).unwrap();
        assert_eq!(guides.len(), PROJECTION + 256 * RECORD);
        fs::write(dest.join(format!("{l}.guide")), &guides).unwrap();
        writeln!(manifest, "{:x}\t{l}.guide", Sha256::digest(&guides)).unwrap();
        let mut inputs =
            ["gate", "down"].map(|n| fs::File::open(src.join(format!("{l}.{n}"))).unwrap());
        let originals = ["gate_up", "down"].map(|n| {
            fs::File::open(cache.join(format!("layers.{l}.mlp.experts.{n}_proj"))).unwrap()
        });
        let kinds = ["gate", "down", "diff"];
        let mut files = kinds.map(|k| fs::File::create_new(dest.join(format!("{l}.{k}"))).unwrap());
        let mut hashes = kinds.map(|_| Sha256::new());
        let mut sums = [0f64; 3];
        let mut count = 0;
        for first in (0..256).step_by(8) {
            let batch = std::thread::scope(|scope| {
                let tasks: Vec<_> = (0..8)
                    .map(|_| {
                        let mut g = vec![0; GATE];
                        let mut d = vec![0; DOWN];
                        inputs[0].read_exact(&mut g).unwrap();
                        inputs[1].read_exact(&mut d).unwrap();
                        scope.spawn(move || {
                            let (g, dg) = split(&g, 2);
                            let (d, dd) = split(&d, 1);
                            [g, d, [dg, dd].concat()]
                        })
                    })
                    .collect();
                tasks
                    .into_iter()
                    .map(|t| t.join().unwrap())
                    .collect::<Vec<_>>()
            });
            for (off, parts) in batch.into_iter().enumerate() {
                let id = first + off;
                let [g, d, r] = &parts;
                assert_eq!(
                    (g.len(), d.len(), r.len()),
                    (BASE_GATE, BASE_DOWN, CORRECTION)
                );
                for (_, _, x) in samples.iter().filter(|(i, e, _)| *i == l && *e == id) {
                    let mut og = vec![0; expert::GATE];
                    let mut od = vec![0; expert::DOWN];
                    weights::read_at(&originals[0], (id * og.len()) as u64, &mut og);
                    weights::read_at(&originals[1], (id * od.len()) as u64, &mut od);
                    let [y] = eval_group(&og, &od, [x], false, None);
                    let [a] = evaluate(g, d, [x], None);
                    let [b] = evaluate(g, d, [x], Some((r, [true])));
                    for ((y, a), b) in y.into_iter().zip(a).zip(b) {
                        sums[0] += (y as f64).powi(2);
                        sums[1] += ((y - a) as f64).powi(2);
                        sums[2] += ((y - b) as f64).powi(2);
                    }
                    count += 1;
                }
                for (k, data) in parts.iter().enumerate() {
                    files[k].write_all(data).unwrap();
                    hashes[k].update(data);
                }
            }
        }
        assert_eq!(count, 32);
        for (name, h) in kinds.into_iter().zip(hashes) {
            writeln!(manifest, "{:x}\t{l}.{name}", h.finalize()).unwrap();
        }
        let (raw, corrected) = ((sums[1] / sums[0]).sqrt(), (sums[2] / sums[0]).sqrt());
        assert!(raw.is_finite() && corrected.is_finite());
        println!(
            "layer={l} samples={count} raw={raw:.7} corrected={corrected:.7} elapsed={:.2}",
            start.elapsed().as_secs_f64()
        );
        scores.push((l, raw, corrected));
    }
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut modes = [1u8; 40];
    for (i, &(l, _, _)) in scores.iter().enumerate() {
        modes[l] = if i < 10 {
            2
        } else if i >= 30 {
            0
        } else {
            1
        };
    }
    fs::write(dest.join("policy"), modes).unwrap();
    writeln!(manifest, "{:x}\tpolicy", Sha256::digest(modes)).unwrap();
    drop(manifest);
    println!("modes={modes:?}");
    fs::write(dest.join("complete"), signature_v2(&base, &cache)).unwrap();
}

use engine::expert::Buffer;
use std::{fs::File, sync::OnceLock};
#[derive(Default)]
pub(crate) struct Counters {
    projections: AtomicUsize,
    decisions: AtomicUsize,
    high: AtomicUsize,
    loads: AtomicUsize,
    grouped: AtomicUsize,
    waits: AtomicUsize,
    wait_ns: AtomicUsize,
    retained: AtomicUsize,
}
impl Counters {
    pub fn log(&self) {
        let [z, n, h, l, g] = [
            &self.projections,
            &self.decisions,
            &self.high,
            &self.loads,
            &self.grouped,
        ]
        .map(|v| v.swap(0, Ordering::Relaxed));
        let [waits, ns, retained] =
            [&self.waits, &self.wait_ns, &self.retained].map(|c| c.swap(0, Ordering::Relaxed));
        println!(
            "projections={z} decisions={n} corrected={h} diff_loads={l} diff_bytes={} mixed_reuse={g} diff_waits={waits} diff_wait_ns={ns} retained={retained}",
            l * CORRECTION
        );
    }
}
pub(crate) struct Policy {
    // Layer-local storage. Only the selected residuals allocate payloads.
    saved: Vec<Arc<OnceLock<Buffer>>>,
    data: Vec<u8>,
    diff: Option<File>,
    counters: Arc<Counters>,
}
impl Policy {
    pub(crate) fn project(&self, x: &[f32]) -> Vec<f32> {
        if self.diff.is_none() {
            return Vec::new();
        }
        self.counters.projections.fetch_add(1, Ordering::Relaxed);
        q8::rows(&self.data[..PROJECTION], x)
    }
}
#[derive(Clone)]
pub(crate) struct Resident {
    policy: Arc<Policy>,
    diff: Arc<OnceLock<Buffer>>,
}
impl Resident {
    pub(crate) fn scheduled(policy: Arc<Policy>, id: usize) -> Self {
        let Some(buf) = policy.saved.get(id) else {
            return Self::new(policy);
        };
        if buf.get().is_some() {
            policy.counters.retained.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            diff: buf.clone(),
            policy,
        }
    }
    pub(crate) fn new(policy: Arc<Policy>) -> Self {
        Self {
            policy,
            diff: Arc::default(),
        }
    }
    pub(crate) fn batch<const N: usize>(
        &self,
        id: usize,
        g: &[u8],
        d: &[u8],
        x: [&[f32]; N],
        z: [&[f32]; N],
    ) -> [Vec<f32>; N] {
        self.compute::<N, false>(id, g, d, x, z)
    }
    pub(crate) fn compute<const N: usize, const TILED: bool>(
        &self,
        id: usize,
        g: &[u8],
        d: &[u8],
        x: [&[f32]; N],
        z: [&[f32]; N],
    ) -> [Vec<f32>; N] {
        let p = &self.policy;
        let counts = &p.counters;
        counts.grouped.fetch_add(N - 1, Ordering::Relaxed);
        let correction = || {
            p.diff.as_ref().and_then(|_| {
                let high = z.map(|v| self.needs(id, v));
                let n = high.iter().filter(|&&h| h).count();
                counts.decisions.fetch_add(N, Ordering::Relaxed);
                counts.high.fetch_add(n, Ordering::Relaxed);
                if n == 0 {
                    return None;
                }
                let r = if let Some(buf) = self.diff.get() {
                    buf
                } else {
                    let t = std::time::Instant::now();
                    let buf = self.load(id);
                    counts
                        .wait_ns
                        .fetch_add(t.elapsed().as_nanos() as usize, Ordering::Relaxed);
                    counts.waits.fetch_add(1, Ordering::Relaxed);
                    buf
                };
                Some((r.slice(), high))
            })
        };
        if TILED && !p.saved.is_empty() {
            // Keep the reader busy during the entire Q8 core, preserving sum order.
            evaluate_impl::<N, TILED>(g, d, x, correction)
        } else {
            let delta = correction();
            evaluate_impl::<N, TILED>(g, d, x, || delta)
        }
    }
}
pub(crate) fn matches_cache(root: &Path, cache: &Path, dir: &Path) -> bool {
    fs::read_to_string(dir.join("complete"))
        .map(|s| s == signature_v2(root, cache))
        .unwrap_or(false)
}
pub(crate) fn install(
    w: &mut engine::weights::Weights,
    root: &Path,
    cache: &Path,
    dir: &Path,
    retain: bool,
) -> Arc<Counters> {
    assert_eq!(
        fs::read_to_string(dir.join("complete")).unwrap(),
        signature_v2(root, cache)
    );
    let modes = fs::read(dir.join("policy")).unwrap();
    assert_eq!(modes.len(), 40);
    assert_eq!(w.experts.len(), 40);
    let flags = if std::env::var_os("AIOS_Q4_BUFFERED").is_some() {
        0
    } else {
        0x20000000
    };
    let counters = Arc::new(Counters::default());
    for (i, (lanes, m)) in w.experts.iter_mut().zip(modes).enumerate() {
        assert!(m <= 2);
        if m == 2 {
            continue;
        }
        let open = |kind: &str, n: usize| {
            let f = File::options()
                .read(true)
                .custom_flags(flags)
                .open(dir.join(format!("{i}.{kind}")))
                .unwrap();
            assert_eq!(f.metadata().unwrap().len(), (256 * n) as u64);
            f
        };
        let data = if m == 1 {
            let bytes = fs::read(dir.join(format!("{i}.guide"))).unwrap();
            assert_eq!(bytes.len(), PROJECTION + 256 * RECORD);
            bytes
        } else {
            vec![]
        };
        let p = Arc::new(Policy {
            saved: if m == 1 && retain {
                (0..256).map(|_| Arc::default()).collect()
            } else {
                vec![]
            },
            data,
            diff: (m == 1).then(|| open("diff", CORRECTION)),
            counters: counters.clone(),
        });
        for pair in lanes {
            pair.residual = Some(p.clone());
            pair.files = [
                Arc::new(open("gate", BASE_GATE)),
                Arc::new(open("down", BASE_DOWN)),
            ];
        }
    }
    counters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_only_correct_the_selected_inputs() {
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma"))
        {
            return;
        }
        // Use distinct rows, lanes and corrections. Check a single selection,
        // multiple partial tiles and the two full tiles at width eight.
        let quantize = |seed: usize| {
            let bf: Vec<_> = (0..32 * 3 * 7)
                .flat_map(|i| {
                    let v = ((i * 29 + seed) % 59) as f32 - 29.;
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            pack4(&bf)
        };
        let base = quantize(7);
        let diff = quantize(31);
        let xs: [Vec<_>; 8] =
            std::array::from_fn(|i| (0..96).map(|j| ((i * 5 + j) as f32).sin()).collect());
        let inputs = xs.each_ref().map(Vec::as_slice);
        for n in 0..=8 {
            let selected = std::array::from_fn(|i| i * 3 % 8 < n);
            let mut result = many4(&base, inputs);
            add_selected(&diff, inputs, selected, &mut result);
            for i in 0..8 {
                let mut expected = rows4(&base, inputs[i]);
                if selected[i] {
                    for (v, d) in expected.iter_mut().zip(rows4(&diff, inputs[i])) {
                        *v += d;
                    }
                }
                assert_eq!(result[i], expected);
            }
        }
    }

    #[test]
    fn residual_layout_is_aligned_and_smaller_even_with_correction() {
        for n in [BASE_GATE, BASE_DOWN, CORRECTION] {
            assert_eq!(n % 4096, 0);
        }
        assert!(BASE_GATE + BASE_DOWN + CORRECTION < GATE + DOWN);
        assert_eq!(BASE_GATE + BASE_DOWN, 2_752_512);
        assert_eq!(CORRECTION, 221_184);
    }
}
