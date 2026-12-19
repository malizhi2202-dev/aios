//! Expert kernels for calibration, held-out evaluation and opt-in guided decoding.
//! The decoder never silently substitutes these approximate projections.
use super::{model::silu, q8};
use crate::mixed::f32_to_f16;
use std::arch::x86_64::*;
pub(crate) mod guided;

const DIM: usize = 2048;
const WIDTH: usize = 512;
const RANK: usize = 32;

fn pack_f32(v: &[f32]) -> Vec<u8> {
    let bytes: Vec<_> = v
        .iter()
        .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    pack8(&bytes)
}
fn pack8(b: &[u8]) -> Vec<u8> {
    let mut w = vec![0; b.len() / 64 * 34];
    q8::pack(b, &mut w);
    w
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

/// A shared projection per layer. Fit on activation vectors independent
/// of evaluation. Empty directions are padded rather than amplified.
pub struct Basis {
    projection: Vec<u8>,
    directions: Vec<Vec<f32>>,
}
impl Basis {
    pub fn fit(xs: &[&[f32]]) -> Self {
        assert!(!xs.is_empty());
        let mut directions: Vec<Vec<f32>> = Vec::new();
        for x in xs {
            assert_eq!(x.len(), DIM);
            let mut v = x.to_vec();
            for _ in 0..2 {
                for d in &directions {
                    let p = dot(&v, d);
                    for (z, &u) in v.iter_mut().zip(d) {
                        *z -= p * u;
                    }
                }
            }
            let norm = dot(&v, &v).sqrt();
            if norm <= 1e-5 * dot(x, x).sqrt().max(1.) {
                continue;
            }
            for z in &mut v {
                *z /= norm;
            }
            directions.push(v);
            if directions.len() == RANK {
                break;
            }
        }
        assert!(!directions.is_empty());
        directions.resize(RANK, vec![0.; DIM]);
        let projection = pack_f32(&directions.concat());
        Self {
            projection,
            directions,
        }
    }
    pub fn project(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), DIM);
        q8::rows(&self.projection, x)
    }
    pub fn bytes(&self) -> usize {
        self.projection.len()
    }
}
/// Per-expert two-head regression: W_gate B^T and W_up B^T, both Q8.
pub struct ChannelGuide {
    weights: Vec<u8>,
}
impl ChannelGuide {
    pub fn build(gate: &[u8], basis: &Basis) -> Self {
        assert_eq!(gate.len(), WIDTH * 2 * DIM / 32 * 34);
        let mut p = vec![0.; 2 * WIDTH * RANK];
        for (k, x) in basis.directions.iter().enumerate() {
            for (i, v) in q8::rows(gate, x).into_iter().enumerate() {
                p[i * RANK + k] = v;
            }
        }
        Self {
            weights: pack_f32(&p),
        }
    }
    pub fn scores(&self, embedding: &[f32]) -> Vec<f32> {
        assert_eq!(embedding.len(), RANK);
        let p = q8::rows(&self.weights, embedding);
        (0..WIDTH)
            .map(|i| (silu(p[i]) * p[i + WIDTH]).abs())
            .collect()
    }
    pub fn bytes(&self) -> usize {
        self.weights.len()
    }
}
pub fn select(scores: &[f32], k: usize) -> [bool; WIDTH] {
    assert_eq!(scores.len(), WIDTH);
    assert!(k <= WIDTH);
    let mut ids: [usize; WIDTH] = std::array::from_fn(|i| i);
    let mut keep = [true; WIDTH];
    if k < WIDTH {
        ids.select_nth_unstable_by(k, |&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        for &i in &ids[k..] {
            keep[i] = false;
        }
    }
    keep
}

// Signed Q4_0. The two nibbles encode channels j and j+16.
fn pack4(src: &[u8]) -> Vec<u8> {
    assert_eq!(src.len() % 64, 0);
    let mut out = Vec::with_capacity(src.len() / 64 * 18);
    for block in src.chunks_exact(64) {
        let mut peak = 0f32;
        let mut v = [0f32; 32];
        for (z, b) in v.iter_mut().zip(block.chunks_exact(2)) {
            *z = q8::bf(b);
            if z.abs() > peak.abs() {
                peak = *z;
            }
        }
        let d = peak / -8.;
        let inv = if d == 0. { 0. } else { 1. / d };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let nibble = |j: usize| (v[j] * inv + 8.5).clamp(0., 15.) as u8;
        for i in 0..16 {
            out.push(nibble(i) | (nibble(i + 16) << 4));
        }
    }
    out
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4(row: &[u8], x: &[f32]) -> f32 {
    unsafe { dot4_batch(row, [x])[0] }
}
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_batch<const N: usize>(row: &[u8], xs: [&[f32]; N]) -> [f32; N] {
    // All vector loads stay within a complete 18-byte block or 32-float slice.
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); 4]; N];
        debug_assert!(xs.iter().all(|x| x.len() == row.len() / 18 * 32));
        for (block, b) in row.chunks_exact(18).enumerate() {
            let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            ))));
            let codes = _mm_loadu_si128(b.as_ptr().add(2).cast());
            for (half, raw) in [codes, _mm_srli_epi16::<4>(codes)].into_iter().enumerate() {
                let signed = _mm_sub_epi8(_mm_and_si128(raw, _mm_set1_epi8(15)), _mm_set1_epi8(8));
                for (lane, q) in [signed, _mm_srli_si128::<8>(signed)]
                    .into_iter()
                    .enumerate()
                {
                    let k = half * 2 + lane;
                    let w = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                    let w = _mm256_mul_ps(w, d);
                    for t in 0..N {
                        sums[t][k] = _mm256_fmadd_ps(
                            w,
                            _mm256_loadu_ps(xs[t].as_ptr().add(block * 32 + 8 * k)),
                            sums[t][k],
                        );
                    }
                }
            }
        }
        sums.map(|sums| {
            let sum = _mm256_add_ps(
                _mm256_add_ps(sums[0], sums[1]),
                _mm256_add_ps(sums[2], sums[3]),
            );
            let mut v = [0.; 8];
            _mm256_storeu_ps(v.as_mut_ptr(), sum);
            v.iter().sum()
        })
    }
}
fn rows4(w: &[u8], x: &[f32]) -> Vec<f32> {
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    );
    assert!(!x.is_empty() && x.len() % 32 == 0);
    let stride = x.len() / 32 * 18;
    assert_eq!(w.len() % stride, 0);
    w.chunks_exact(stride)
        .map(|row| unsafe { dot4(row, x) })
        .collect()
}

struct Part {
    indices: Vec<usize>,
    gate: Vec<u8>,
    down: Vec<u8>,
    q4: bool,
}
impl Part {
    fn build(g: &[u8], d: &[u8], indices: Vec<usize>, q4: bool) -> Self {
        let mut gate = Vec::with_capacity(indices.len() * 4 * DIM);
        let mut down = Vec::with_capacity(indices.len() * 2 * DIM);
        for offset in [0, WIDTH] {
            for &i in &indices {
                let p = (offset + i) * DIM * 2;
                gate.extend_from_slice(&g[p..p + DIM * 2]);
            }
        }
        for row in d.chunks_exact(WIDTH * 2) {
            for &i in &indices {
                down.extend_from_slice(&row[2 * i..2 * i + 2]);
            }
        }
        let pack = if q4 { pack4 } else { pack8 };
        Self {
            indices,
            gate: pack(&gate),
            down: pack(&down),
            q4,
        }
    }
    fn rows(&self, w: &[u8], x: &[f32]) -> Vec<f32> {
        if self.q4 { rows4(w, x) } else { q8::rows(w, x) }
    }
    fn run(&self, x: &[f32], mask: Option<&[bool; WIDTH]>) -> Vec<f32> {
        let n = self.indices.len();
        let pair = if let Some(keep) = mask {
            // A contiguous span of retained rows can be dispatched as one projection.
            // Skip the unselected Gate and Up rows before either dot product.
            let stride = self.gate.len() / (2 * n);
            let mut v = vec![0.; 2 * n];
            let mut j = 0;
            while j < n {
                if !keep[self.indices[j]] {
                    j += 1;
                    continue;
                }
                let start = j;
                while j < n && keep[self.indices[j]] {
                    j += 1;
                }
                for offset in [0, n] {
                    let a = start + offset;
                    let b = j + offset;
                    v[a..b].copy_from_slice(&self.rows(&self.gate[a * stride..b * stride], x));
                }
            }
            v
        } else {
            self.rows(&self.gate, x)
        };
        let mid: Vec<_> = (0..n).map(|i| silu(pair[i]) * pair[i + n]).collect();
        self.rows(&self.down, &mid)
    }
}

/// Repack the three BF16 matrices offline. Channels are permuted together
/// before quantization so no Q4 rounding is applied to primary channels.
pub struct MixedExpert {
    parts: Vec<Part>,
}
impl MixedExpert {
    pub fn from_bf16(gate_up: &[u8], down: &[u8], scores: &[f32], primary: usize) -> Self {
        assert_eq!(gate_up.len(), 4 * WIDTH * DIM);
        assert_eq!(down.len(), 2 * WIDTH * DIM);
        assert!(primary <= WIDTH && primary % 32 == 0);
        let high = select(scores, primary);
        let parts = [false, true]
            .into_iter()
            .filter_map(|q4| {
                let ids: Vec<_> = (0..WIDTH).filter(|&i| high[i] != q4).collect();
                (!ids.is_empty()).then(|| Part::build(gate_up, down, ids, q4))
            })
            .collect();
        Self { parts }
    }
    pub fn bytes(&self) -> usize {
        self.parts
            .iter()
            .map(|p| p.gate.len() + p.down.len() + p.indices.len() * size_of::<usize>())
            .sum()
    }
    pub fn run(&self, x: &[f32], mask: Option<&[bool; WIDTH]>) -> Vec<f32> {
        assert_eq!(x.len(), DIM);
        let mut iter = self.parts.iter();
        let mut y = iter.next().unwrap().run(x, mask);
        for p in iter {
            for (z, t) in y.iter_mut().zip(p.run(x, mask)) {
                *z += t;
            }
        }
        y
    }
}
#[test]
fn q4_matches_decoded_rows() {
    if !(is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c"))
    {
        return;
    }
    let x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.04).cos()).collect();
    let src: Vec<u8> = (0..128 * 5)
        .flat_map(|i| {
            let v = if i < 32 {
                0.
            } else {
                ((17 * i % 97) as f32 - 48.) / 23.
            };
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect();
    let w = pack4(&src);
    for (row, y) in w.chunks_exact(72).zip(rows4(&w, &x)) {
        let mut dec = [0.; 128];
        crate::host::gguf::dequantize_row(crate::host::gguf::GgmlType::Q4_0, row, &mut dec)
            .unwrap();
        assert!((y - dot(&dec, &x)).abs() < 1e-4);
    }
}
#[test]
fn deterministic_ties_and_full_coverage() {
    for n in [0, 32, 384, 448, 512] {
        let keep = select(&[1.; WIDTH], n);
        assert!(keep[..n].iter().all(|&k| k));
        assert!(keep[n..].iter().all(|&k| !k));
    }
}

#[test]
#[ignore = "requires separate local calibration and evaluation logs plus 35B weights"]
fn evaluate() {
    experiment(false);
}

#[test]
#[ignore = "requires separate local calibration and evaluation logs plus 35B weights"]
fn precision_control() {
    experiment(true);
}

#[cfg(test)]
fn experiment(controls: bool) {
    use super::{sparse, weights};
    use std::{hint::black_box, path::Path, time::Instant};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let base = root.join("models/qwen4-parts");
    let cache = root.join("output/qwen4-q8-v1");
    let index = weights::index(&base, false);
    let requests = |key: &str| {
        std::fs::read_to_string(std::env::var_os(key).unwrap())
            .unwrap()
            .lines()
            .filter(|s| s.starts_with("request="))
            .take(4)
            .map(|s| s.split_once(" ids=").unwrap().1.to_owned())
            .collect::<Vec<_>>()
    };
    let train_ids = requests("AIOS_CHANNEL_CAL");
    let eval_ids = requests("AIOS_SPARSE_LOG");
    assert!(eval_ids.iter().all(|s| !train_ids.contains(s)));
    let train = sparse::replay(&base, &cache, &index, "AIOS_CHANNEL_CAL", 8);
    let mut bases = vec![];
    let mut calibration = vec![];
    for layer in 0..40 {
        let inputs: Vec<_> = train
            .iter()
            .filter(|(l, _, _)| *l == layer)
            .map(|(_, _, v)| v.as_slice())
            .collect();
        assert_eq!(inputs.len(), 32);
        let basis = Basis::fit(&inputs);
        calibration.push(inputs.iter().map(|x| basis.project(x)).collect::<Vec<_>>());
        bases.push(basis);
    }
    let valid = sparse::replay(&base, &cache, &index, "AIOS_SPARSE_LOG", 8);
    struct Case {
        layer: usize,
        x: Vec<f32>,
        guide: ChannelGuide,
        full: MixedExpert,
        mixed: MixedExpert,
        half: MixedExpert,
        fixed: [bool; WIDTH],
        controls: Option<[MixedExpert; 3]>,
    }
    const N: usize = 6;
    let names = if controls {
        [
            "base",
            "random384",
            "random256",
            "mix384",
            "mix256",
            "pure4",
        ]
    } else {
        ["base", "static448", "guide448", "mix384", "mix256", "joint"]
    };
    let run = |c: &Case, k: usize| {
        let x = &c.x;
        match k {
            0 => c.full.run(x, None),
            1 | 2 | 5 if controls => {
                c.controls.as_ref().unwrap()[if k == 5 { 2 } else { k - 1 }].run(x, None)
            }
            1 => c.full.run(x, Some(&c.fixed)),
            2 | 5 => {
                let low = bases[c.layer].project(x);
                let keep = select(&c.guide.scores(&low), 448);
                if k == 2 {
                    c.full.run(x, Some(&keep))
                } else {
                    c.mixed.run(x, Some(&keep))
                }
            }
            3 => c.mixed.run(x, None),
            4 => c.half.run(x, None),
            _ => unreachable!(),
        }
    };
    let mut cases = Vec::new();
    let mut hits = [0usize; 2];
    let mut sum = [0f64; N];
    let mut worst = [0f64; N];
    let mut norm = 0f64;
    let mut prep_us = 0u128;
    for (j, (l, id, x)) in valid.into_iter().enumerate() {
        let step = j / 40 % 8;
        if step != 0 && step != 7 {
            continue;
        }
        let gate = sparse::raw(&base, &index, l, id, "gate_up");
        let down = sparse::raw(&base, &index, l, id, "down");
        let g = pack8(&gate);
        let now = Instant::now();
        let guide = ChannelGuide::build(&g, &bases[l]);
        // Static importance uses only activation statistics of calibration prompts.
        let mut score = [0.; WIDTH];
        for z in &calibration[l] {
            for (s, v) in score.iter_mut().zip(guide.scores(z)) {
                *s += v * v;
            }
        }
        let mut energy = [0.; WIDTH];
        for (idx, b) in down.chunks_exact(2).enumerate() {
            energy[idx % WIDTH] += q8::bf(b).powi(2);
        }
        for i in 0..WIDTH {
            score[i] *= energy[i];
        }
        let c = Case {
            controls: controls.then(|| {
                // Fixed per (layer, expert), independent of prompt and activation.
                let mut seed = 20261218u32 ^ ((l * 256 + id) as u32);
                let random: [f32; WIDTH] = std::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as f32
                });
                [384, 256, 0].map(|n| MixedExpert::from_bf16(&gate, &down, &random, n))
            }),
            layer: l,
            guide,
            x,
            fixed: select(&score, 448),
            full: MixedExpert::from_bf16(&gate, &down, &score, 512),
            mixed: MixedExpert::from_bf16(&gate, &down, &score, 384),
            half: MixedExpert::from_bf16(&gate, &down, &score, 256),
        };
        prep_us += now.elapsed().as_micros();
        let guess = c.guide.scores(&bases[l].project(&c.x));
        let v = q8::rows(&g, &c.x);
        let mid: Vec<_> = (0..WIDTH).map(|i| silu(v[i]) * v[i + WIDTH]).collect();
        let expected = q8::rows(&pack8(&down), &mid);
        let important = select(&mid.iter().map(|v| v.abs()).collect::<Vec<_>>(), 64);
        for (k, mask) in [c.fixed, select(&guess, 448)].iter().enumerate() {
            hits[k] += mask
                .iter()
                .zip(important)
                .filter(|(a, b)| **a && *b)
                .count();
        }
        let n = expected.iter().map(|&y| (y as f64).powi(2)).sum::<f64>();
        assert!(n > 0.);
        norm += n;
        for k in 0..N {
            let out = run(&c, k);
            if k == 0 {
                assert_eq!(out, expected);
            }
            let d = out
                .iter()
                .zip(&expected)
                .map(|(&a, &b)| (a as f64 - b as f64).powi(2))
                .sum::<f64>();
            assert!(d.is_finite());
            let rel = (d / n).sqrt();
            sum[k] += d;
            worst[k] = worst[k].max(rel);
            println!(
                "sample={} prompt={} pos={} layer={l} expert={id} method={} relative={rel:.8}",
                cases.len(),
                j / 320,
                step + 1,
                names[k]
            );
        }
        cases.push(c);
    }
    assert_eq!(cases.len(), 320);
    let c = &cases[0];
    if let Some([a, b, q]) = &c.controls {
        assert_eq!(a.bytes(), c.mixed.bytes());
        assert_eq!(b.bytes(), c.half.bytes());
        println!("pure4_bytes={}", q.bytes());
    }
    println!(
        "cases={} static_hits={} guide_hits={} important={} expert_guide={} layer_basis={} full={} mix384={} mix256={} prep_us={prep_us}",
        cases.len(),
        hits[0],
        hits[1],
        cases.len() * 64,
        c.guide.bytes(),
        bases[0].bytes(),
        c.full.bytes(),
        c.mixed.bytes(),
        c.half.bytes()
    );
    let mut times = [[0u128; N]; N];
    for round in 0..N {
        for slot in [0, 1, 5, 2, 4, 3] {
            let k = (round + slot) % N;
            let t = Instant::now();
            for c in &cases {
                black_box(run(black_box(c), k));
            }
            times[k][round] = t.elapsed().as_nanos();
            println!("round={round} method={} ns={}", names[k], times[k][round]);
        }
    }
    for k in 0..N {
        times[k].sort_unstable();
        let us = (times[k][2] + times[k][3]) as f64 / 2000. / cases.len() as f64;
        println!(
            "method={} median_us={us:.5} relative_l2={:.7} worst={:.7}",
            names[k],
            (sum[k] / norm).sqrt(),
            worst[k]
        );
    }
}
