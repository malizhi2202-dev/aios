//! Offline inspection of routed FFNs. No changes to inference weights.
use super::{
    Pool, Precision,
    expert::{DOWN, GATE, Readers},
    model::{self, Decoder, Stats},
    q8, weights,
};
use std::{
    fs::{self, File},
    hint::black_box,
    io::Read,
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

static TRACE: AtomicBool = AtomicBool::new(false);
static ROUTES: Mutex<Vec<(usize, Vec<f32>)>> = Mutex::new(Vec::new());

pub(super) fn capture(id: usize, x: &[f32]) {
    if TRACE.load(Ordering::Relaxed) {
        ROUTES.lock().unwrap().push((id, x.to_vec()));
    }
}

#[derive(Default, Debug)]
struct Counts {
    elements: u64,
    zeros: u64,
    blocks: u64,
    empty_blocks: u64,
    rows: u64,
    empty_rows: u64,
    cols: u64,
    empty_cols: u64,
    dead: u64,
}
fn scan(w: &[u8], cols: usize, c: &mut Counts) -> (Vec<bool>, Vec<bool>) {
    let stride = cols / 32 * 34;
    assert_eq!(w.len() % stride, 0);
    let mut rows = vec![false; w.len() / stride];
    let mut used = vec![0u8; cols];
    let mut zeros = 0u64;
    let mut empty = 0u64;
    for (r, row) in rows.iter_mut().zip(w.chunks_exact(stride)) {
        for (b, flags) in row.chunks_exact(34).zip(used.chunks_exact_mut(32)) {
            if u16::from_le_bytes([b[0], b[1]]) & 32767 == 0 {
                empty += 1;
                zeros += 32;
                continue;
            }
            let mut z = 0u32;
            for i in 0..32 {
                flags[i] |= b[2 + i];
                z += (b[2 + i] == 0) as u32;
            }
            *r |= z != 32;
            zeros += z as u64;
            empty += u64::from(z == 32);
        }
    }
    c.zeros += zeros;
    c.elements += (rows.len() * cols) as u64;
    c.blocks += (w.len() / 34) as u64;
    c.empty_blocks += empty;
    c.rows += rows.len() as u64;
    c.empty_rows += rows.iter().filter(|&&v| !v).count() as u64;
    c.cols += cols as u64;
    c.empty_cols += used.iter().filter(|&&v| v == 0).count() as u64;
    (rows, used.into_iter().map(|v| v != 0).collect())
}

fn census(dest: &Path, index: &weights::Index) {
    let mut counts: [Counts; 3] = Default::default();
    let mut gate = vec![0u8; GATE];
    let mut down = vec![0u8; DOWN];
    for l in 0..40 {
        let open = |name: &str, n: usize| {
            let f = File::open(dest.join(format!("layers.{l}.mlp.experts.{name}_proj"))).unwrap();
            assert_eq!(f.metadata().unwrap().len(), (n * 256) as u64);
            f
        };
        let mut a = open("gate_up", GATE);
        let mut b = open("down", DOWN);
        for _ in 0..256 {
            a.read_exact(&mut gate).unwrap();
            b.read_exact(&mut down).unwrap();
            let (g, _) = scan(&gate[..GATE / 2], 2048, &mut counts[0]);
            let (u, _) = scan(&gate[GATE / 2..], 2048, &mut counts[1]);
            let (_, d) = scan(&down, 512, &mut counts[2]);
            counts[2].dead += (0..512).filter(|&i| !g[i] || !u[i] || !d[i]).count() as u64;
        }
        println!(
            "cumulative_layer={l} gate={:?} up={:?} down={:?}",
            counts[0], counts[1], counts[2]
        );
    }
    let mut other = Counts::default();
    let mut files = 0;
    for (key, e) in index {
        if !e.quant || key.contains(".experts.") {
            continue;
        }
        let bytes = fs::read(dest.join(key)).unwrap();
        assert_eq!(bytes.len(), e.size / 64 * 34);
        let prev = (other.empty_rows, other.empty_cols, other.empty_blocks);
        scan(&bytes, *e.shape.last().unwrap(), &mut other);
        files += 1;
        if prev != (other.empty_rows, other.empty_cols, other.empty_blocks) {
            println!(
                "matrix={key} zero_rows={} zero_cols={} zero_blocks={}",
                other.empty_rows - prev.0,
                other.empty_cols - prev.1,
                other.empty_blocks - prev.2
            );
        }
    }
    println!("non_routed_files={files} other={other:?}");
    let total: u64 = counts.iter().map(|c| c.elements).sum::<u64>() + other.elements;
    assert_eq!(
        total / 32 * 34,
        fs::read_to_string(dest.join("complete"))
            .unwrap()
            .parse::<u64>()
            .unwrap()
    );
}

fn trace(root: &Path, dest: &Path, index: &weights::Index) -> Vec<(usize, usize, Vec<f32>)> {
    replay(root, dest, index, "AIOS_SPARSE_LOG", 1)
}
pub(super) fn replay(
    root: &Path,
    dest: &Path,
    index: &weights::Index,
    log_key: &str,
    positions: usize,
) -> Vec<(usize, usize, Vec<f32>)> {
    let mut decoder = Decoder {
        mtp_batch: None,
        mtp_calls: 0,
        mtp_kv: 0,
        #[cfg(target_feature = "avx512vnni")]
        dx: None,
        depth: 1,
        budget: crate::host::scheduler::DepthBudget::new(0),
        rolling: false,
        allocation: None,
        draft_head: None,
        w: weights::Weights::load(root, dest, index),
        pool: Pool::new(8).unwrap(),
        readers: Readers::new(),
        cap: 8,
        caches: std::array::from_fn(|_| Default::default()),
    };
    let log = fs::read_to_string(std::env::var_os(log_key).unwrap()).unwrap();
    let parse = |line: &str| -> Vec<usize> {
        line.split_once('[')
            .unwrap()
            .1
            .trim_end_matches(']')
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect()
    };
    let mut samples = vec![];
    let done = log.lines().filter(|s| s.starts_with("done="));
    for (q, (request, result)) in log
        .lines()
        .filter(|s| s.starts_with("request="))
        .zip(done)
        .take(4)
        .enumerate()
    {
        let mut state: [model::State; 40] =
            std::array::from_fn(|_| model::State::new(Precision::Fp32));
        let mut ids = parse(request);
        let expected = parse(result);
        for n in 1..=ids.len() {
            let t = decoder.step(&mut state, &ids[..n], n == ids.len(), &mut Stats::default());
            if n == ids.len() {
                assert_eq!(t, expected[0]);
            }
        }
        for step in 0..positions {
            ids.push(expected[step]);
            TRACE.store(true, Ordering::SeqCst);
            let second = decoder.step(&mut state, &ids, true, &mut Stats::default());
            TRACE.store(false, Ordering::SeqCst);
            assert_eq!(second, expected[step + 1]);
            let mut all = std::mem::take(&mut *ROUTES.lock().unwrap());
            assert_eq!(all.len(), 320);
            for (l, group) in all.chunks_exact_mut(8).enumerate() {
                group.sort_by_key(|v| v.0);
                assert!(
                    group
                        .windows(2)
                        .all(|p| p[0].0 < p[1].0 && p[0].1 == p[1].1)
                );
                let (id, x) = &group[(q + l + step) % 8];
                samples.push((l, *id, x.clone()));
            }
            println!(
                "prompt={q} position={step} first={} second={second} routed={}",
                expected[0],
                all.len()
            );
        }
    }
    assert_eq!(samples.len(), 160 * positions);
    samples
}

// Preserve each Q8 scale and the order of non-zero signed bytes.
fn encode(w: &[u8]) -> Vec<u8> {
    let mut packed = Vec::with_capacity(w.len() / 34 * 38);
    for b in w.chunks_exact(34) {
        packed.extend_from_slice(&b[..2]);
        let mut bits = 0u32;
        for i in 0..32 {
            bits |= u32::from(b[i + 2] != 0) << i;
        }
        packed.extend_from_slice(&bits.to_le_bytes());
        for &v in &b[2..] {
            if v != 0 {
                packed.push(v);
            }
        }
    }
    packed
}
fn decode(mut bytes: &[u8], out: &mut [u8]) {
    for b in out.chunks_exact_mut(34) {
        b[..2].copy_from_slice(&bytes[..2]);
        let mask = u32::from_le_bytes(bytes[2..6].try_into().unwrap());
        bytes = &bytes[6..];
        for i in 0..32 {
            b[i + 2] = if mask & (1 << i) == 0 {
                0
            } else {
                let v = bytes[0];
                bytes = &bytes[1..];
                v
            };
        }
    }
    assert!(bytes.is_empty());
}
pub(super) fn raw(
    root: &Path,
    index: &weights::Index,
    layer: usize,
    id: usize,
    name: &str,
) -> Vec<u8> {
    let e = &index[&format!("layers.{layer}.mlp.experts.{name}_proj")];
    let n = e.size / 256;
    let mut bytes = vec![0; n];
    weights::read_at(
        &weights::source(root, e.shard),
        e.offset + (id * n) as u64,
        &mut bytes,
    );
    bytes
}
fn qpack(b: &[u8]) -> Vec<u8> {
    let mut w = vec![0; b.len() / 64 * 34];
    q8::pack(b, &mut w);
    w
}
// Static score independent of the selected prompt. Keep channel order
// aligned across both input projections and the columns of the output.
fn rank(gate: &[u8], down: &[u8]) -> Vec<usize> {
    let mut d = [0f64; 512];
    for (i, b) in down.chunks_exact(2).enumerate() {
        d[i % 512] += (q8::bf(b) as f64).powi(2);
    }
    let g: Vec<f64> = gate
        .chunks_exact(4096)
        .map(|r| r.chunks_exact(2).map(|v| (q8::bf(v) as f64).powi(2)).sum())
        .collect();
    let mut ids: Vec<usize> = (0..512).collect();
    let score = |i: usize| g[i] * g[512 + i] * d[i];
    ids.sort_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
    ids
}
// Transposed down projection. Preserve all signed Q8 weights and expand
// the FP16 scales once, outside the timed region.
struct Columns {
    codes: Vec<i8>,
    scales: Vec<f32>,
}
impl Columns {
    fn new(w: &[u8]) -> Self {
        assert_eq!(w.len(), DOWN);
        let mut codes = vec![0; 512 * 2048];
        let mut scales = vec![0.; 16 * 2048];
        for (row, line) in w.chunks_exact(544).enumerate() {
            for (j, b) in line.chunks_exact(34).enumerate() {
                scales[j * 2048 + row] = crate::mixed::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for i in 0..32 {
                    codes[(32 * j + i) * 2048 + row] = b[i + 2] as i8;
                }
            }
        }
        Self { codes, scales }
    }
    fn run(&self, w: &Dense, x: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let v = q8::rows(&w.gate, x);
        let mid: Vec<_> = (0..512).map(|i| model::silu(v[i]) * v[512 + i]).collect();
        let mut keep = [true; 512];
        if n < 512 {
            let mut order: [usize; 512] = std::array::from_fn(|i| i);
            order.select_nth_unstable_by(n, |&a, &b| {
                mid[b].abs().total_cmp(&mid[a].abs()).then(a.cmp(&b))
            });
            for &i in &order[n..] {
                keep[i] = false;
            }
        }
        (self.down(&mid, &keep), mid)
    }
    fn threshold(&self, w: &Dense, x: &[f32], divisor: f32) -> (Vec<f32>, Vec<f32>) {
        let v = q8::rows(&w.gate, x);
        let mut mid: Vec<_> = (0..512).map(|i| model::silu(v[i]) * v[512 + i]).collect();
        let min = mid.iter().map(|z| z.abs()).sum::<f32>() / (512. * divisor);
        let mut keep = [true; 512];
        for (active, z) in keep.iter_mut().zip(&mut mid) {
            if z.abs() < min {
                *active = false;
                *z = 0.;
            }
        }
        (self.down(&mid, &keep), mid)
    }
    fn down(&self, mid: &[f32], keep: &[bool; 512]) -> Vec<f32> {
        let mut y = vec![0f32; 2048];
        for (j, (&active, &z)) in keep.iter().zip(mid).enumerate() {
            if !active {
                continue;
            }
            let code = &self.codes[j * 2048..(j + 1) * 2048];
            let base = (j / 32) * 2048;
            let scale = &self.scales[base..base + 2048];
            for i in 0..2048 {
                y[i] += (code[i] as f32 * scale[i]) * z;
            }
        }
        y
    }
}
struct Dense {
    gate: Vec<u8>,
    down: Vec<u8>,
}
impl Dense {
    fn narrow(&self, down_bf: &[u8], rank: &[usize], n: usize) -> Self {
        let mut keep = rank[..n].to_vec();
        keep.sort_unstable();
        let mut gate = Vec::with_capacity(GATE * n / 512);
        for offset in [0, 512] {
            for &i in &keep {
                let j = (offset + i) * 2176;
                gate.extend_from_slice(&self.gate[j..j + 2176]);
            }
        }
        let mut down = Vec::with_capacity(n * 4096);
        for row in down_bf.chunks_exact(1024) {
            for &i in &keep {
                down.extend_from_slice(&row[2 * i..2 * i + 2]);
            }
        }
        Self {
            gate,
            down: qpack(&down),
        }
    }
    fn run(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let v = q8::rows(&self.gate, x);
        let n = v.len() / 2;
        let mid: Vec<_> = (0..n).map(|i| model::silu(v[i]) * v[i + n]).collect();
        (q8::rows(&self.down, &mid), mid)
    }
}
#[derive(Default)]
struct Error {
    diff: f64,
    norm: f64,
    worst: f64,
}
impl Error {
    fn add(&mut self, y: &[f32], candidate: &[f32]) -> f64 {
        assert_eq!(y.len(), candidate.len());
        let d: f64 = y
            .iter()
            .zip(candidate)
            .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
            .sum();
        let n: f64 = y.iter().map(|&v| (v as f64).powi(2)).sum();
        assert!(n > 0. && d.is_finite());
        self.diff += d;
        self.norm += n;
        let rel = (d / n).sqrt();
        self.worst = self.worst.max(rel);
        rel
    }
}
fn benchmark(
    root: &Path,
    dest: &Path,
    index: &weights::Index,
    samples: Vec<(usize, usize, Vec<f32>)>,
) {
    let mut cases = vec![];
    let (mut bf_zero, mut q_zero, mut mid_zero, mut packed_bytes) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut enc_us, mut dec_us, mut narrow_us) = (0u128, 0u128, 0u128);
    let mut dynamic: [Error; 3] = Default::default();
    let mut errors: [Error; 2] = Default::default();
    for (j, (layer, id, x)) in samples.into_iter().enumerate() {
        let g = raw(root, index, layer, id, "gate_up");
        let d = raw(root, index, layer, id, "down");
        let full = Dense {
            gate: qpack(&g),
            down: qpack(&d),
        };
        for (name, bf, w) in [("gate_up", &g, &full.gate), ("down", &d, &full.down)] {
            let f =
                File::open(dest.join(format!("layers.{layer}.mlp.experts.{name}_proj"))).unwrap();
            let mut restored = vec![0; w.len()];
            weights::read_at(&f, (id * w.len()) as u64, &mut restored);
            assert_eq!(restored.as_slice(), w.as_slice());
            bf_zero += bf.chunks_exact(2).filter(|b| q8::bf(b) == 0.).count();
            q_zero += w
                .chunks_exact(34)
                .map(|b| b[2..].iter().filter(|&&v| v == 0).count())
                .sum::<usize>();
            let start = Instant::now();
            let encoded = encode(w);
            enc_us += start.elapsed().as_micros();
            packed_bytes += encoded.len();
            restored.fill(0);
            let start = Instant::now();
            decode(&encoded, &mut restored);
            dec_us += start.elapsed().as_micros();
            assert_eq!(restored.as_slice(), w.as_slice());
        }
        let start = Instant::now();
        let order = rank(&g, &d);
        let a = full.narrow(&d, &order, 448);
        let b = full.narrow(&d, &order, 384);
        narrow_us += start.elapsed().as_micros();
        let (y, mid) = full.run(&x);
        mid_zero += mid.iter().filter(|&&v| v == 0.).count();
        let ra = errors[0].add(&y, &a.run(&x).0);
        let rb = errors[1].add(&y, &b.run(&x).0);
        println!("sample={j} layer={layer} expert={id} rel448={ra:.7} rel384={rb:.7}");
        let columns = Columns::new(&full.down);
        for (k, n) in [512, 448, 384].into_iter().enumerate() {
            let rel = dynamic[k].add(&y, &columns.run(&full, &x, n).0);
            if n == 512 {
                assert!(rel < 0.0001);
            }
            println!("dynamic={j} keep={n} rel={rel:.7}");
        }
        cases.push((x, [full, a, b], columns));
    }
    let count = cases.len();
    println!(
        "samples={count} elements={} mid_elements={} bf_zero={bf_zero} q_zero={q_zero} mid_zero={mid_zero} bytes={} mask_bytes={packed_bytes} encode_us={enc_us} decode_us={dec_us} narrow_us={narrow_us}",
        count * 3 * 1024 * 1024,
        count * 512,
        count * (GATE + DOWN)
    );
    for (n, e) in [448, 384].into_iter().zip(errors) {
        println!(
            "width={n} relative_l2={:.7} worst={:.7}",
            (e.diff / e.norm).sqrt(),
            e.worst
        );
    }
    for (n, e) in [512, 448, 384].into_iter().zip(dynamic) {
        println!(
            "active={n} relative_l2={:.7} worst={:.7}",
            (e.diff / e.norm).sqrt(),
            e.worst
        );
    }
    // Balanced order: each kernel visits each slot once.
    for round in 0..6 {
        for p in [0, 1, 5, 2, 4, 3] {
            let k = (round + p) % 6;
            let n = [512, 448, 384][k % 3];
            let start = Instant::now();
            for (x, weights, columns) in &cases {
                if k < 3 {
                    black_box(weights[k].run(black_box(x)));
                } else {
                    black_box(columns.run(&weights[0], black_box(x), n));
                }
            }
            println!(
                "round={round} path={} width={n} count={count} us={}",
                if k < 3 { "static" } else { "dynamic" },
                start.elapsed().as_micros()
            );
        }
    }
}

#[test]
#[ignore = "requires local Qwen4 shards, Q8 cache and archived CPU log"]
fn profile() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = workspace.join("models/qwen4-parts");
    let dest = workspace.join("output/qwen4-q8-v1");
    let index = weights::index(&root, false);
    let samples = trace(&root, &dest, &index);
    benchmark(&root, &dest, &index, samples);
    census(&dest, &index);
}

#[test]
fn zeros_and_mask_round_trip() {
    let mut w = vec![0; 4 * 34];
    w[1] = 60;
    w[2] = 1;
    w[33] = 255;
    w[35] = 60;
    w[69] = 60;
    w[103] = 128;
    let mut c = Counts::default();
    let (rows, cols) = scan(&w, 64, &mut c);
    assert_eq!(rows, [true, false]);
    assert!(cols[0] && cols[31] && !cols[32]);
    assert_eq!(
        (c.zeros, c.empty_blocks, c.empty_rows, c.empty_cols),
        (126, 3, 1, 62)
    );
    let mut out = vec![1; w.len()];
    decode(&encode(&w), &mut out);
    assert_eq!(out, w);
}

#[test]
#[ignore = "requires local Qwen4 shards, Q8 cache and archived CPU log"]
fn thresholds() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let root = workspace.join("models/qwen4-parts");
    let dest = workspace.join("output/qwen4-q8-v1");
    let index = weights::index(&root, false);
    let samples = trace(&root, &dest, &index);
    let mut cases = vec![];
    let mut errors: [Error; 8] = Default::default();
    let mut retained = [0usize; 8];
    let names = [
        "original", "columns", "top448", "top384", "mean32", "mean16", "mean8", "mean4",
    ];
    let run = |k: usize, w: &Dense, col: &Columns, x: &[f32]| match k {
        0 => w.run(x),
        1..=3 => col.run(w, x, [0, 512, 448, 384][k]),
        _ => col.threshold(w, x, [32., 16., 8., 4.][k - 4]),
    };
    for (j, (layer, id, x)) in samples.into_iter().enumerate() {
        let read = |name: &str, n: usize| {
            let mut w = vec![0; n];
            let f =
                File::open(dest.join(format!("layers.{layer}.mlp.experts.{name}_proj"))).unwrap();
            weights::read_at(&f, (id * n) as u64, &mut w);
            w
        };
        let w = Dense {
            gate: read("gate_up", GATE),
            down: read("down", DOWN),
        };
        let col = Columns::new(&w.down);
        let (y, _) = w.run(&x);
        for k in 0..8 {
            let (out, mid) = run(k, &w, &col, &x);
            let kept = match k {
                0 | 1 => 512,
                2 => 448,
                3 => 384,
                _ => mid.iter().filter(|&&v| v != 0.).count(),
            };
            retained[k] += kept;
            let rel = errors[k].add(&y, &out);
            if k == 1 {
                assert!(rel < 0.0001);
            }
            println!(
                "sample={j} layer={layer} expert={id} kernel={} kept={kept} rel={rel:.8}",
                names[k]
            );
        }
        cases.push((x, w, col));
    }
    for (i, e) in errors.iter().enumerate() {
        println!(
            "kernel={} mean_kept={:.4} relative_l2={:.8} worst={:.8}",
            names[i],
            retained[i] as f64 / cases.len() as f64,
            (e.diff / e.norm).sqrt(),
            e.worst
        );
    }
    let mut times = [[0u128; 8]; 8];
    for round in 0..8 {
        for p in [0, 1, 7, 2, 6, 3, 5, 4] {
            let k = (round + p) % 8;
            let start = Instant::now();
            for (x, w, col) in &cases {
                black_box(run(k, w, col, black_box(x)));
            }
            times[k][round] = start.elapsed().as_nanos();
            println!("round={round} kernel={} ns={}", names[k], times[k][round]);
        }
    }
    for (k, t) in times.iter_mut().enumerate() {
        t.sort_unstable();
        let avg = (t[3] + t[4]) as f64 / 2000. / cases.len() as f64;
        println!("kernel={} median_us={avg:.4}", names[k]);
    }
}
