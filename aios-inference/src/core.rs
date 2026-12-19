//! Allocation-free text inference, pinned to the verified Qwen3 4B Instruct 2507 GGUF.
//! All offsets below refer to that one SHA-256 checked file, never arbitrary GGUF input.
#![allow(unexpected_cfgs)]

mod kernel;
mod recurrence;
pub mod service;
mod token;

pub(crate) const PAGE: usize = 4;
pub(crate) const CHAT_PREFIX: [u32; 3] = [151644, 872, 198];
const _: () = assert!(CHAT_PREFIX.len() < PAGE);
const PAGES: usize = CTX / PAGE;
#[derive(Clone, Copy, Default)]
pub struct Position {
    pub(crate) pos: usize,
    pages: [u16; PAGES],
    pub(crate) template: bool,
}
impl Position {
    pub(crate) fn index(&self, i: usize) -> usize {
        self.pages[i / PAGE] as usize * PAGE + i % PAGE
    }
}

/// Prompt lookup uses only this request's past. The full model checks every proposal.
pub fn draft(history: &[u32], dst: &mut [u32]) -> usize {
    for size in (3..=8.min(history.len() / 2)).rev() {
        let before = history.len() - size;
        if let Some(i) = history[..before]
            .windows(size)
            .rposition(|s| s == &history[before..])
        {
            let mut n = 0;
            for &token in history[i + size..before].iter().take(dst.len()) {
                if token >= 151643 {
                    break;
                }
                dst[n] = token;
                n += 1;
            }
            if n > 0 {
                return n;
            }
        }
    }
    0
}
pub use kernel::Activation;

const H: usize = 2560;
const L: usize = 36;
const KV: usize = 1024;
const Q: usize = 4096;
const F: usize = 9728;
/// Width of the original CPU and device projection buffers.
pub const MAX_CONCURRENT: usize = 8;
/// Independently admitted requests on a wide Tensor backend.
pub const MAX_TENSOR_CONCURRENT: usize = 128;
const B: usize = MAX_CONCURRENT;
pub(crate) const CTX: usize = 128;
const BASE: usize = 5_957_216;
pub(crate) const EMB: usize = BASE + 10240;
pub const LEN: usize = 2_497_281_120;
pub(crate) fn layers() -> impl Iterator<Item = (usize, usize, bool, usize, usize)> {
    let mut offset = BASE + 319075840;
    (0..L).map(move |layer| {
        let six = layer < 4 || layer >= 30 || layer % 3 == 0;
        let start = offset;
        offset += if six { 63888384 } else { 56792064 };
        if layer + 1 == L {
            assert_eq!(offset, LEN);
        }
        (
            layer,
            start,
            six,
            if six { 35861504 } else { 28765184 },
            if six { 15432704 } else { 14756864 },
        )
    })
}
pub(crate) fn head_activation(data: &[u8], x: &mut [f32], act: &mut Activation) {
    norm(x, vector(data, BASE, H));
    act.quantize(x)
}
pub(crate) fn embed(data: &[u8], ids: &[u32], x: &mut [f32]) {
    assert_eq!(x.len(), ids.len() * H);
    for (&id, y) in ids.iter().zip(x.chunks_exact_mut(H)) {
        let start = EMB + id as usize * EMB_STRIDE;
        kernel::embedding(&data[start..start + EMB_STRIDE], y);
    }
}
const EMB_STRIDE: usize = 2100;

/// Compact zero-alloc online bigram + unigram predictor for lossless bare-metal speculation.
#[repr(C)]
struct SpecCache {
    bigrams: [(u32, u32, u32); 128],
    unigrams: [(u32, u32); 128],
}

impl SpecCache {
    #[inline]
    fn observe(&mut self, prev2: u32, prev1: u32, next: u32) {
        if next >= 151643 || prev1 >= 151643 {
            return;
        }
        let u = (prev1.wrapping_mul(2654435761) >> 25) as usize & 127;
        self.unigrams[u] = (prev1, next);
        if prev2 < 151643 {
            let b = (prev2.wrapping_mul(2246822519) ^ prev1.wrapping_mul(3266489917)) as usize & 127;
            self.bigrams[b] = (prev2, prev1, next);
        }
    }

    #[inline]
    fn predict(&self, prev2: u32, prev1: u32) -> Option<u32> {
        if prev1 >= 151643 {
            return None;
        }
        if prev2 < 151643 {
            let b = (prev2.wrapping_mul(2246822519) ^ prev1.wrapping_mul(3266489917)) as usize & 127;
            let (k2, k1, v) = self.bigrams[b];
            if k2 == prev2 && k1 == prev1 && v != 0 && v < 151643 {
                return Some(v);
            }
        }
        let u = (prev1.wrapping_mul(2654435761) >> 25) as usize & 127;
        let (k1, v) = self.unigrams[u];
        if k1 == prev1 && v != 0 && v < 151643 {
            return Some(v);
        }
        None
    }

    fn chain_predict(&self, mut prev2: u32, mut prev1: u32, dst: &mut [u32]) -> usize {
        let mut n = 0;
        for slot in dst.iter_mut() {
            if let Some(tok) = self.predict(prev2, prev1) {
                *slot = tok;
                prev2 = prev1;
                prev1 = tok;
                n += 1;
            } else {
                break;
            }
        }
        n
    }
}

#[repr(C)]
pub struct ModelState<const N: usize> {
    lex: token::Lexicon,
    history: [u32; CTX],
    used: usize,
    complete: bool,
    last_token: u32,
    cache: [[[[u16; KV]; 2]; N]; L],
    x: [f32; H * B],
    hidden: [f32; H * B],
    q: [f32; Q * B],
    k: [f32; KV * B],
    v: [f32; KV * B],
    attn: [f32; Q * B],
    gate: [f32; F * B],
    up: [f32; F * B],
    y: [f32; H * B],
    act: [Activation; B],
    freq: [f32; 64],
    output: [u8; 2048],
    len: usize,
    spec: SpecCache,
}
pub type Engine = ModelState<CTX>;
pub type ServerEngine = ModelState<{ CTX * B }>;
const _: () = assert!(core::mem::size_of::<Engine>() < 26 * 1024 * 1024);

fn exp(x: f32) -> f32 {
    if x < -85. {
        return 0.;
    }
    if x > 85. {
        return f32::MAX;
    }
    let n = (x * core::f32::consts::LOG2_E + if x < 0. { -0.5 } else { 0.5 }) as i32;
    let r = x - n as f32 * core::f32::consts::LN_2;
    f32::from_bits(((n + 127) as u32) << 23)
        * (1. + r * (1. + r * (0.5 + r * (1. / 6. + r * (1. / 24. + r * (1. / 120. + r / 720.))))))
}

#[cfg(target_feature = "avx2")]
#[inline(always)]
pub(crate) unsafe fn exp_avx2(x: core::arch::x86_64::__m256) -> core::arch::x86_64::__m256 {
    use core::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_ps();
        let lo_bound = _mm256_set1_ps(-85.0);
        let hi_bound = _mm256_set1_ps(85.0);
        let clamped = _mm256_min_ps(_mm256_max_ps(x, lo_bound), hi_bound);
        let log2e = _mm256_set1_ps(core::f32::consts::LOG2_E);
        let ln2 = _mm256_set1_ps(core::f32::consts::LN_2);
        let pos_half = _mm256_set1_ps(0.5);
        let neg_half = _mm256_set1_ps(-0.5);
        let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(clamped, zero);
        let bias = _mm256_blendv_ps(pos_half, neg_half, lt);
        let n = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(clamped, log2e), bias));
        let r = _mm256_sub_ps(clamped, _mm256_mul_ps(_mm256_cvtepi32_ps(n), ln2));
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(n, _mm256_set1_epi32(127))));
        let one = _mm256_set1_ps(1.0);
        let mut p = _mm256_add_ps(_mm256_set1_ps(1.0 / 120.0), _mm256_mul_ps(r, _mm256_set1_ps(1.0 / 720.0)));
        p = _mm256_add_ps(_mm256_set1_ps(1.0 / 24.0), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(_mm256_set1_ps(1.0 / 6.0), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(_mm256_set1_ps(0.5), _mm256_mul_ps(r, p));
        p = _mm256_add_ps(one, _mm256_mul_ps(r, p));
        p = _mm256_add_ps(one, _mm256_mul_ps(r, p));
        let mut res = _mm256_mul_ps(scale, p);
        res = _mm256_blendv_ps(res, zero, _mm256_cmp_ps::<_CMP_LT_OQ>(x, lo_bound));
        res = _mm256_blendv_ps(res, _mm256_set1_ps(f32::MAX), _mm256_cmp_ps::<_CMP_GT_OQ>(x, hi_bound));
        res
    }
}

#[allow(dead_code)]
pub(crate) fn swiglu_slice(gate: &mut [f32], up: &[f32]) {
    debug_assert_eq!(gate.len(), up.len());
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let n = gate.len() & !7;
        let gp = gate.as_mut_ptr();
        let up_p = up.as_ptr();
        let mut i = 0;
        while i < n {
            let a = _mm256_loadu_ps(gp.add(i));
            let b = _mm256_loadu_ps(up_p.add(i));
            let e = exp_avx2(_mm256_sub_ps(zero, a));
            let y = _mm256_mul_ps(_mm256_div_ps(a, _mm256_add_ps(one, e)), b);
            _mm256_storeu_ps(gp.add(i), y);
            i += 8;
        }
        for (a, &b) in gate[n..].iter_mut().zip(&up[n..]) {
            *a = *a / (1. + exp(-*a)) * b;
        }
        return;
    }
    #[cfg(not(target_feature = "avx2"))]
    for (a, &b) in gate.iter_mut().zip(up) {
        *a = *a / (1. + exp(-*a)) * b;
    }
}
#[derive(Clone, Copy)]
struct Rotation {
    s: [f32; 64],
    c: [f32; 64],
}
impl Rotation {
    const ZERO: Self = Self {
        s: [0.0; 64],
        c: [0.0; 64],
    };
}
fn rotation_split(freq: &[f32; 64], pos: usize) -> Rotation {
    let mut r = Rotation::ZERO;
    for (i, f) in freq.iter().enumerate() {
        let a = *f * pos as f32;
        let n = (a * core::f32::consts::FRAC_2_PI + 0.5) as i32;
        let x = (a - n as f32 * 1.57079625) - n as f32 * 7.54979e-8;
        let z = x * x;
        let s = x * (1. + z * (-1. / 6. + z * (1. / 120. + z * (-1. / 5040. + z / 362880.))));
        let c = 1. + z * (-0.5 + z * (1. / 24. + z * (-1. / 720. + z / 40320.)));
        let (sv, cv) = match n & 3 {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };
        r.s[i] = sv;
        r.c[i] = cv;
    }
    r
}
#[allow(dead_code)]
pub(crate) fn rotation(freq: &[f32; 64], pos: usize) -> [(f32, f32); 64] {
    let r = rotation_split(freq, pos);
    core::array::from_fn(|i| (r.s[i], r.c[i]))
}
fn norm(x: &mut [f32], w: &[f32]) {
    #[cfg(target_feature = "avx2")]
    let sum = unsafe {
        use core::arch::x86_64::*;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut p = x.as_ptr();
        let end = p.add(x.len());
        while p < end {
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v0, v0));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v1, v1));
            p = p.add(16);
        }
        let s = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let a = _mm_add_ps(lo, hi);
        let b = _mm_add_ps(a, _mm_movehl_ps(a, a));
        _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps::<1>(b, b)))
    };
    #[cfg(not(target_feature = "avx2"))]
    let sum = x.iter().map(|v| v * v).sum::<f32>();
    let a = sum / x.len() as f32 + 1e-6;
    let mut r = f32::from_bits(0x5f3759df - (a.to_bits() >> 1));
    for _ in 0..3 {
        r *= 1.5 - 0.5 * a * r * r;
    }
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let vr = _mm256_set1_ps(r);
        let mut xp = x.as_mut_ptr();
        let mut wp = w.as_ptr();
        let end = xp.add(x.len());
        while xp < end {
            let vx = _mm256_loadu_ps(xp);
            let vw = _mm256_loadu_ps(wp);
            _mm256_storeu_ps(xp, _mm256_mul_ps(vx, _mm256_mul_ps(vr, vw)));
            xp = xp.add(8);
            wp = wp.add(8);
        }
        return;
    }
    #[cfg(not(target_feature = "avx2"))]
    for (v, s) in x.iter_mut().zip(w) {
        *v *= r * s;
    }
}

#[inline(always)]
fn dot128(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        for i in (0..128).step_by(32) {
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8))));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16))));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24))));
        }
        let s = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let lo = _mm256_castps256_ps128(s);
        let hi = _mm256_extractf128_ps::<1>(s);
        let x = _mm_add_ps(lo, hi);
        let y = _mm_add_ps(x, _mm_movehl_ps(x, x));
        _mm_cvtss_f32(_mm_add_ss(y, _mm_shuffle_ps::<1>(y, y)))
    }
    #[cfg(not(target_feature = "avx2"))]
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>()
}

#[inline(always)]
fn axpy128(dst: &mut [f32], a: f32, v: &[f32]) {
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let va = _mm256_set1_ps(a);
        let dp = dst.as_mut_ptr();
        let vp = v.as_ptr();
        for i in (0..128).step_by(32) {
            _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_mul_ps(va, _mm256_loadu_ps(vp.add(i)))));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 8)), _mm256_mul_ps(va, _mm256_loadu_ps(vp.add(i + 8)))));
            _mm256_storeu_ps(dp.add(i + 16), _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 16)), _mm256_mul_ps(va, _mm256_loadu_ps(vp.add(i + 16)))));
            _mm256_storeu_ps(dp.add(i + 24), _mm256_add_ps(_mm256_loadu_ps(dp.add(i + 24)), _mm256_mul_ps(va, _mm256_loadu_ps(vp.add(i + 24)))));
        }
        return;
    }
    #[cfg(not(target_feature = "avx2"))]
    for (y, &val) in dst.iter_mut().zip(v) {
        *y += a * val;
    }
}
fn normal(x: &[f32], w: &[f32], out: &mut [f32]) {
    for (a, b) in x.chunks_exact(H).zip(out.chunks_exact_mut(H)) {
        b.copy_from_slice(a);
        norm(b, w);
    }
}
fn rope(x: &mut [f32], w: &[f32], table: &Rotation) {
    for head in x.chunks_exact_mut(128) {
        norm(head, w);
        #[cfg(target_feature = "avx2")]
        unsafe {
            use core::arch::x86_64::*;
            let hp = head.as_mut_ptr();
            let sp = table.s.as_ptr();
            let cp = table.c.as_ptr();
            for j in (0..64).step_by(8) {
                let a = _mm256_loadu_ps(hp.add(j));
                let b = _mm256_loadu_ps(hp.add(j + 64));
                let vs = _mm256_loadu_ps(sp.add(j));
                let vc = _mm256_loadu_ps(cp.add(j));
                _mm256_storeu_ps(
                    hp.add(j),
                    _mm256_sub_ps(_mm256_mul_ps(a, vc), _mm256_mul_ps(b, vs)),
                );
                _mm256_storeu_ps(
                    hp.add(j + 64),
                    _mm256_add_ps(_mm256_mul_ps(a, vs), _mm256_mul_ps(b, vc)),
                );
            }
            continue;
        }
        #[cfg(not(target_feature = "avx2"))]
        for j in 0..64 {
            let (s, c) = (table.s[j], table.c[j]);
            (head[j], head[j + 64]) = (
                head[j] * c - head[j + 64] * s,
                head[j] * s + head[j + 64] * c,
            );
        }
    }
}
fn vector(data: &[u8], offset: usize, len: usize) -> &[f32] {
    let src = &data[offset..][..len * 4];
    assert_eq!(src.as_ptr().align_offset(4), 0);
    // Checked byte length, aligned 32-bit little-endian floats.
    unsafe { core::slice::from_raw_parts(src.as_ptr().cast(), len) }
}
/// One quantized matrix, shared by a batch of prompt positions or one decode step.
pub struct Projection<'a, const SIX: bool> {
    pub offset: usize,
    pub cols: usize,
    pub rows: usize,
    pub weights: &'a [u8],
    pub(crate) act: &'a [Activation],
}

impl<const SIX: bool> Projection<'_, SIX> {
    pub fn cpu_from(&self, first: usize, out: &mut [f32]) {
        let stride = self.weights.len() / self.rows;
        self.cpu_block(first, &self.weights[first * stride..], out)
    }
    #[inline(never)]
    pub fn cpu_block(&self, first: usize, weights: &[u8], out: &mut [f32]) {
        let stride = self.weights.len() / self.rows;
        assert_eq!(weights.len() % stride, 0);
        assert!(first + weights.len() / stride <= self.rows);
        #[cfg(target_feature = "avx2")]
        {
            #[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
            if kernel::detect_avx512_tier() == 2 {
                unsafe {
                    kernel::cpu_block_vnni::<SIX>(self.act, self.rows, first, weights, stride, out);
                }
                return;
            }
            let batch = self.act.len();
            if batch == 1 {
                let a = &self.act[0];
                for (i, row) in weights.chunks_exact(stride).enumerate() {
                    out[first + i] = a.row::<SIX>(row);
                }
                return;
            }
            for (i, row) in weights.chunks_exact(stride).enumerate() {
                let mut pos = 0;
                while pos < batch {
                    match batch - pos {
                        4.. => {
                            let v = Activation::rows::<SIX, 4>(&self.act[pos..pos + 4], row);
                            for t in 0..4 {
                                out[(pos + t) * self.rows + first + i] = v[t];
                            }
                            pos += 4;
                        }
                        3 => {
                            let v = Activation::rows::<SIX, 3>(&self.act[pos..pos + 3], row);
                            for t in 0..3 {
                                out[(pos + t) * self.rows + first + i] = v[t];
                            }
                            pos += 3;
                        }
                        2 => {
                            let v = Activation::rows::<SIX, 2>(&self.act[pos..pos + 2], row);
                            for t in 0..2 {
                                out[(pos + t) * self.rows + first + i] = v[t];
                            }
                            pos += 2;
                        }
                        _ => {
                            out[pos * self.rows + first + i] = self.act[pos].row::<SIX>(row);
                            pos += 1;
                        }
                    }
                }
            }
            return;
        }
        #[cfg(not(target_feature = "avx2"))]
        for (i, row) in weights.chunks_exact(stride).enumerate() {
            for (j, a) in self.act.iter().enumerate() {
                out[j * self.rows + first + i] = a.row::<SIX>(row);
            }
        }
    }

    /// Give accelerators the same rounded activation values as the CPU path.
    pub fn unpack_input(&self, dst: &mut [f32]) {
        assert_eq!(dst.len(), self.act.len() * self.cols);
        for (a, tile) in self.act.iter().zip(dst.chunks_exact_mut(self.cols)) {
            a.unpack(tile);
        }
    }
}

pub trait Projector {
    /// Number of token positions reserved in the wide device KV store.
    fn tensor_kv_capacity(&self) -> usize {
        0
    }
    /// Active seats may exceed the number of full-length sequences.
    fn tensor_active_limit(&self) -> usize {
        self.tensor_kv_capacity() / CTX
    }
    /// Can store the fixed chat header outside all private KV pages.
    fn supports_template(&self) -> bool {
        false
    }
    fn wide_prefill(&self) -> bool {
        false
    }
    /// Device-owned output selection can also serve the small-batch scheduler.
    fn device_prefill(&self) -> bool {
        self.wide_prefill()
    }
    /// Total positions (including real decodes) allowed for CPU-path cold speculative lookahead.
    fn cpu_forecast_width(&self) -> usize {
        0
    }
    /// Max positions per single-pass CPU prefill (> B enables host-buffered wide prefill).
    fn cpu_prefill_width(&self) -> usize {
        B
    }
    /// Run `f(tid, nthreads)` in parallel on CPU workers (default: serial on caller thread).
    fn cpu_scope(&mut self, _max_threads: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        f(0, 1);
    }
    fn prefill(
        &mut self,
        _data: &[u8],
        _ids: &[u32],
        _p: &[Position],
        _freq: &[f32; 64],
        _heads: &[usize],
        _scratch: &mut Activation,
        _picks: &mut [u32],
    ) {
        unreachable!("wide prefill not supported")
    }
    fn bind_cache(&mut self, ticket: &mut Option<u64>) {
        assert_eq!(*ticket.get_or_insert(0), 0, "KV backend changed");
    }
    fn resident_forward(
        &mut self,
        _data: &[u8],
        _x: &mut [f32],
        _positions: &[Position],
        _freq: &[f32; 64],
    ) -> bool {
        false
    }
    fn device_pick(&mut self, _data: &[u8], _act: &[Activation]) -> Option<[u32; B]> {
        None
    }
    /// Combine independent projections sharing one activation. False requests the normal path.
    fn grouped<const K: usize>(
        &mut self,
        _data: &[u8],
        _act: &[Activation],
        _cols: usize,
        _matrices: [(usize, usize, bool); K],
        _dest: [&mut [f32]; K],
    ) -> bool {
        false
    }
    /// Fuse Gate + Up projections and SwiGLU activation directly into `out`.
    fn fused_swiglu(
        &mut self,
        _data: &[u8],
        _act: &[Activation],
        _cols: usize,
        _rows: usize,
        _gate_offset: usize,
        _up_offset: usize,
        _out: &mut [f32],
    ) -> bool {
        false
    }

    fn run<const SIX: bool>(&mut self, job: Projection<'_, SIX>, out: &mut [f32]);
}

pub struct Cpu;
impl Projector for Cpu {
    fn run<const SIX: bool>(&mut self, job: Projection<'_, SIX>, out: &mut [f32]) {
        job.cpu_from(0, out);
    }
}

fn project<const SIX: bool>(
    backend: &mut impl Projector,
    data: &[u8],
    offset: usize,
    cols: usize,
    rows: usize,
    act: &[Activation],
    out: &mut [f32],
) {
    let stride = cols / 256 * if SIX { 210 } else { 144 };
    let weights = &data[offset..][..rows * stride];
    backend.run(
        Projection::<SIX> {
            offset,
            cols,
            rows,
            weights,
            act,
        },
        &mut out[..rows * act.len()],
    );
}
fn quant(act: &mut [Activation], x: &[f32], width: usize) {
    for (a, v) in act.iter_mut().zip(x.chunks_exact(width)) {
        a.quantize(v);
    }
}

fn norm_quant_par(
    backend: &mut impl Projector,
    x: &[f32],
    w: &[f32],
    hidden: &mut [f32],
    act: &mut [Activation],
) {
    let count = act.len();
    if count <= 1 {
        normal(x, w, hidden);
        quant(act, hidden, H);
        return;
    }
    let h_ptr = hidden.as_mut_ptr() as usize;
    let a_ptr = act.as_mut_ptr() as usize;
    backend.cpu_scope(count, &|tid, nthreads| {
        let i0 = count * tid / nthreads;
        let i1 = count * (tid + 1) / nthreads;
        for i in i0..i1 {
            let dst =
                unsafe { core::slice::from_raw_parts_mut((h_ptr as *mut f32).add(i * H), H) };
            dst.copy_from_slice(&x[i * H..(i + 1) * H]);
            norm(dst, w);
            unsafe { (&mut *(a_ptr as *mut Activation).add(i)).quantize(dst) };
        }
    });
}

fn add_norm_quant_par(
    backend: &mut impl Projector,
    x: &mut [f32],
    y: &[f32],
    w: &[f32],
    hidden: &mut [f32],
    act: &mut [Activation],
) {
    let count = act.len();
    if count <= 1 {
        for (a, b) in x.iter_mut().zip(y) {
            *a += b;
        }
        normal(x, w, hidden);
        quant(act, hidden, H);
        return;
    }
    let x_ptr = x.as_mut_ptr() as usize;
    let h_ptr = hidden.as_mut_ptr() as usize;
    let a_ptr = act.as_mut_ptr() as usize;
    backend.cpu_scope(count, &|tid, nthreads| {
        let i0 = count * tid / nthreads;
        let i1 = count * (tid + 1) / nthreads;
        for i in i0..i1 {
            let xs = unsafe { core::slice::from_raw_parts_mut((x_ptr as *mut f32).add(i * H), H) };
            let ys = &y[i * H..(i + 1) * H];
            let dst =
                unsafe { core::slice::from_raw_parts_mut((h_ptr as *mut f32).add(i * H), H) };
            for j in 0..H {
                let v = xs[j] + ys[j];
                xs[j] = v;
                dst[j] = v;
            }
            norm(dst, w);
            unsafe { (&mut *(a_ptr as *mut Activation).add(i)).quantize(dst) };
        }
    });
}

fn quant_par(backend: &mut impl Projector, act: &mut [Activation], x: &[f32], width: usize) {
    let count = act.len();
    if count <= 1 {
        quant(act, x, width);
        return;
    }
    let a_ptr = act.as_mut_ptr() as usize;
    backend.cpu_scope(count, &|tid, nthreads| {
        let i0 = count * tid / nthreads;
        let i1 = count * (tid + 1) / nthreads;
        for i in i0..i1 {
            unsafe {
                (&mut *(a_ptr as *mut Activation).add(i))
                    .quantize(&x[i * width..(i + 1) * width]);
            }
        }
    });
}

#[inline(always)]
fn scale128(dst: &mut [f32], inv: f32) {
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let vi = _mm256_set1_ps(inv);
        let dp = dst.as_mut_ptr();
        for i in (0..128).step_by(32) {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i)), vi));
            _mm256_storeu_ps(dp.add(i + 8), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 8)), vi));
            _mm256_storeu_ps(dp.add(i + 16), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 16)), vi));
            _mm256_storeu_ps(dp.add(i + 24), _mm256_mul_ps(_mm256_loadu_ps(dp.add(i + 24)), vi));
        }
        return;
    }
    #[cfg(not(target_feature = "avx2"))]
    for y in dst {
        *y *= inv;
    }
}

#[inline(always)]
fn softmax_exp_inplace(scores: &mut [f32], mx: f32) -> f32 {
    #[cfg(target_feature = "avx2")]
    unsafe {
        use core::arch::x86_64::*;
        let vmx = _mm256_set1_ps(mx);
        let n = scores.len() & !7;
        let sp = scores.as_mut_ptr();
        let mut i = 0;
        let mut total = 0.0f32;
        while i < n {
            let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), vmx));
            _mm256_storeu_ps(sp.add(i), e);
            for k in 0..8 {
                total += *sp.add(i + k);
            }
            i += 8;
        }
        for s in &mut scores[n..] {
            let a = exp(*s - mx);
            *s = a;
            total += a;
        }
        return total;
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        let mut total = 0.0f32;
        for s in scores {
            let a = exp(*s - mx);
            *s = a;
            total += a;
        }
        total
    }
}

#[inline(always)]
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    sign | ((e as u16) << 10) | ((mant + 0x1000) >> 13) as u16
}

#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let b = h as u32;
    let m = b & 0x7fff;
    let v = if m < 1024 {
        m as f32 * (1.0 / 16777216.0)
    } else {
        f32::from_bits((m << 13) + (112 << 23))
    };
    if b < 32768 { v } else { -v }
}

#[inline]
fn store_kv_f16(dst: &mut [u16; KV], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = f32_to_f16(s);
    }
}

#[inline]
fn dot128_f16(q: &[f32], k: &[u16]) -> f32 {
    let mut tmp = [0.0f32; 128];
    for (d, &h) in tmp.iter_mut().zip(k.iter()) {
        *d = f16_to_f32(h);
    }
    dot128(q, &tmp)
}

#[inline]
fn axpy128_f16(dst: &mut [f32], a: f32, v: &[u16]) {
    let mut tmp = [0.0f32; 128];
    for (d, &h) in tmp.iter_mut().zip(v.iter()) {
        *d = f16_to_f32(h);
    }
    axpy128(dst, a, &tmp);
}

#[allow(clippy::too_many_arguments)]
fn rope_and_attend_par(
    backend: &mut impl Projector,
    count: usize,
    used: usize,
    positions: Option<&[Position]>,
    tables: &[Rotation],
    qw: &[f32],
    kw: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    attn: &mut [f32],
    cache: &mut [[[u16; KV]; 2]],
) {
    if count == 1 {
        let pos = positions.map_or(used, |p| p[0].pos);
        let addr = |j| positions.map_or(j, |p| p[0].index(j));
        let table = &tables[0];
        let qt = &mut q[..Q];
        rope(qt, qw, table);
        let kt = &mut k[..KV];
        rope(kt, kw, table);
        store_kv_f16(&mut cache[addr(pos)][0], kt);
        store_kv_f16(&mut cache[addr(pos)][1], &v[..KV]);
        for (h, query) in qt.chunks_exact(128).enumerate() {
            let base = h / 4 * 128;
            let dst = &mut attn[h * 128..][..128];
            dst.fill(0.);
            let mut mx = f32::NEG_INFINITY;
            let mut scores = [0.; CTX];
            for (j, score) in scores[..=pos].iter_mut().enumerate() {
                let entry = &cache[addr(j)];
                *score = dot128_f16(query, &entry[0][base..base + 128]) * 0.088388346;
                mx = mx.max(*score);
            }
            let total = softmax_exp_inplace(&mut scores[..=pos], mx);
            for (j, &a) in scores[..=pos].iter().enumerate() {
                let entry = &cache[addr(j)];
                axpy128_f16(dst, a, &entry[1][base..base + 128]);
            }
            scale128(dst, 1. / total);
        }
        return;
    }
    // Phase 1: parallel RoPE + disjoint FP16 KV cache writes across all `count` positions.
    let q_ptr = q.as_mut_ptr() as usize;
    let k_ptr = k.as_mut_ptr() as usize;
    let cache_ptr = cache.as_mut_ptr() as usize;
    backend.cpu_scope(count, &|tid, nthreads| {
        let i0 = count * tid / nthreads;
        let i1 = count * (tid + 1) / nthreads;
        for i in i0..i1 {
            let pos = positions.map_or(used + i, |p| p[i].pos);
            let slot = positions.map_or(pos, |p| p[i].index(pos));
            let table = &tables[i];
            let qt = unsafe { core::slice::from_raw_parts_mut((q_ptr as *mut f32).add(i * Q), Q) };
            rope(qt, qw, table);
            let kt =
                unsafe { core::slice::from_raw_parts_mut((k_ptr as *mut f32).add(i * KV), KV) };
            rope(kt, kw, table);
            let entry = unsafe { &mut *(cache_ptr as *mut [[u16; KV]; 2]).add(slot) };
            store_kv_f16(&mut entry[0], kt);
            store_kv_f16(&mut entry[1], &v[i * KV..(i + 1) * KV]);
        }
    });
    // Phase 2: parallel multi-head attention across all `count * 32` independent query heads.
    let total_heads = count * 32;
    let q_ro: &[f32] = q;
    let cache_ro: &[[[u16; KV]; 2]] = cache;
    let attn_ptr = attn.as_mut_ptr() as usize;
    let max_t = if count <= 3 {
        8
    } else {
        total_heads.div_ceil(4)
    };
    backend.cpu_scope(max_t, &|tid, nthreads| {
        let h0 = total_heads * tid / nthreads;
        let h1 = total_heads * (tid + 1) / nthreads;
        for idx in h0..h1 {
            let i = idx / 32;
            let h = idx % 32;
            let pos = positions.map_or(used + i, |p| p[i].pos);
            let query = &q_ro[i * Q + h * 128..][..128];
            let base = h / 4 * 128;
            let dst = unsafe {
                core::slice::from_raw_parts_mut((attn_ptr as *mut f32).add(i * Q + h * 128), 128)
            };
            dst.fill(0.);
            let mut mx = f32::NEG_INFINITY;
            let mut scores = [0.; CTX];
            for (j, score) in scores[..=pos].iter_mut().enumerate() {
                let slot = positions.map_or(j, |p| p[i].index(j));
                let entry = &cache_ro[slot];
                *score = dot128_f16(query, &entry[0][base..base + 128]) * 0.088388346;
                mx = mx.max(*score);
            }
            let total = softmax_exp_inplace(&mut scores[..=pos], mx);
            for (j, &a) in scores[..=pos].iter().enumerate() {
                let slot = positions.map_or(j, |p| p[i].index(j));
                let entry = &cache_ro[slot];
                axpy128_f16(dst, a, &entry[1][base..base + 128]);
            }
            scale128(dst, 1. / total);
        }
    });
}

impl<const N: usize> ModelState<N> {
    pub fn encode_prompt(&mut self, data: &[u8], text: &[u8], out: &mut [u32; CTX]) -> usize {
        self.lex.init(data);
        self.lex.prompt(data, text, out)
    }

    pub fn clear(&mut self) {
        let offset = core::mem::offset_of!(Self, history);
        // The remainder consists solely of numbers, arrays and a bool, all-zero valid.
        unsafe {
            core::ptr::write_bytes(
                (self as *mut Self).cast::<u8>().add(offset),
                0,
                core::mem::size_of::<Self>() - offset,
            );
        }
    }
    fn forward(
        &mut self,
        backend: &mut impl Projector,
        data: &[u8],
        ids: &[u32],
        positions: Option<&[Position]>,
        progress: &mut impl FnMut(usize, usize) -> bool,
    ) -> bool {
        let count = ids.len();
        assert!(count <= B && (positions.is_some() || count + self.used <= CTX));
        let act = &mut self.act[..count];
        let x = &mut self.x[..count * H];
        embed(data, ids, x);
        if let Some(p) = positions {
            if backend.resident_forward(data, x, p, &self.freq) {
                return true;
            }
        }
        let mut tables = [Rotation::ZERO; B];
        for i in 0..count {
            let pos = positions.map_or(self.used + i, |p| p[i].pos);
            tables[i] = rotation_split(&self.freq, pos);
        }
        for (layer, offset, six, gate, down) in layers() {
            if !progress(layer, self.used) {
                return false;
            }

            let weights = |i, n| vector(data, offset + i, n);
            norm_quant_par(backend, x, weights(1475072, H), &mut self.hidden, act);
            if !backend.grouped(
                data,
                act,
                H,
                [
                    (offset + 7383552, Q, false),
                    (offset, KV, false),
                    (offset + 13282304, KV, six),
                ],
                [&mut self.q, &mut self.k, &mut self.v],
            ) {
                project::<false>(backend, data, offset + 7383552, H, Q, act, &mut self.q);
                project::<false>(backend, data, offset, H, KV, act, &mut self.k);
                if six {
                    project::<true>(backend, data, offset + 13282304, H, KV, act, &mut self.v);
                } else {
                    project::<false>(backend, data, offset + 13282304, H, KV, act, &mut self.v);
                }
            }
            rope_and_attend_par(
                backend,
                count,
                self.used,
                positions,
                &tables[..count],
                weights(13281792, 128),
                weights(1474560, 128),
                &mut self.q,
                &mut self.k,
                &self.v,
                &mut self.attn,
                &mut self.cache[layer],
            );
            quant_par(backend, act, &self.attn, Q);
            project::<false>(backend, data, offset + 1485312, Q, H, act, &mut self.y);
            add_norm_quant_par(
                backend,
                x,
                &self.y,
                weights(gate + 14008320, H),
                &mut self.hidden,
                act,
            );
            if !backend.fused_swiglu(
                data,
                act,
                H,
                F,
                offset + gate,
                offset + gate + 14018560,
                &mut self.gate[..count * F],
            ) {
                if !backend.grouped(
                    data,
                    act,
                    H,
                    [
                        (offset + gate, F, false),
                        (offset + gate + 14018560, F, false),
                    ],
                    [&mut self.gate, &mut self.up],
                ) {
                    project::<false>(backend, data, offset + gate, H, F, act, &mut self.gate);
                    project::<false>(
                        backend,
                        data,
                        offset + gate + 14018560,
                        H,
                        F,
                        act,
                        &mut self.up,
                    );
                }
                swiglu_slice(&mut self.gate[..count * F], &self.up[..count * F]);
            }
            quant_par(backend, act, &self.gate, F);
            if six {
                project::<true>(backend, data, offset + down, F, H, act, &mut self.y);
            } else {
                project::<false>(backend, data, offset + down, F, H, act, &mut self.y);
            }
            for (a, b) in x.iter_mut().zip(&self.y) {
                *a += b;
            }
        }

        if positions.is_none() {
            self.history[self.used..self.used + count].copy_from_slice(ids);
            self.used += count;
        }
        true
    }
    #[allow(unexpected_cfgs)]
    #[cfg(feature = "host")]
    fn forward_and_pick_wide(
        &mut self,
        backend: &mut impl Projector,
        data: &[u8],
        ids: &[u32],
        positions: &[Position],
        heads: &[usize],
    ) -> [u32; B] {
        let count = ids.len();
        assert!(count > B && count <= 64 && heads.len() <= B);
        let mut x = std::vec![0.0f32; count * H];
        let mut hidden = std::vec![0.0f32; count * H];
        let mut q = std::vec![0.0f32; count * Q];
        let mut k = std::vec![0.0f32; count * KV];
        let mut v = std::vec![0.0f32; count * KV];
        let mut attn = std::vec![0.0f32; count * Q];
        let mut y = std::vec![0.0f32; count * H];
        let mut gate_buf = std::vec![0.0f32; count * F];
        let mut act: std::vec::Vec<Activation> = (0..count)
            .map(|_| unsafe { core::mem::zeroed() })
            .collect();
        embed(data, ids, &mut x);
        let mut tables = std::vec![Rotation::ZERO; count];
        for i in 0..count {
            tables[i] = rotation_split(&self.freq, positions[i].pos);
        }
        for (layer, offset, six, gate, down) in layers() {
            let weights = |i, n| vector(data, offset + i, n);
            norm_quant_par(backend, &x, weights(1475072, H), &mut hidden, &mut act);
            if !backend.grouped(
                data,
                &act,
                H,
                [
                    (offset + 7383552, Q, false),
                    (offset, KV, false),
                    (offset + 13282304, KV, six),
                ],
                [&mut q, &mut k, &mut v],
            ) {
                project::<false>(backend, data, offset + 7383552, H, Q, &act, &mut q);
                project::<false>(backend, data, offset, H, KV, &act, &mut k);
                if six {
                    project::<true>(backend, data, offset + 13282304, H, KV, &act, &mut v);
                } else {
                    project::<false>(backend, data, offset + 13282304, H, KV, &act, &mut v);
                }
            }
            rope_and_attend_par(
                backend,
                count,
                0,
                Some(positions),
                &tables,
                weights(13281792, 128),
                weights(1474560, 128),
                &mut q,
                &mut k,
                &v,
                &mut attn,
                &mut self.cache[layer],
            );
            quant_par(backend, &mut act, &attn, Q);
            project::<false>(backend, data, offset + 1485312, Q, H, &act, &mut y);
            add_norm_quant_par(
                backend,
                &mut x,
                &y,
                weights(gate + 14008320, H),
                &mut hidden,
                &mut act,
            );
            if !backend.fused_swiglu(
                data,
                &act,
                H,
                F,
                offset + gate,
                offset + gate + 14018560,
                &mut gate_buf,
            ) {
                let mut up_buf = std::vec![0.0f32; count * F];
                if !backend.grouped(
                    data,
                    &act,
                    H,
                    [
                        (offset + gate, F, false),
                        (offset + gate + 14018560, F, false),
                    ],
                    [&mut gate_buf, &mut up_buf],
                ) {
                    project::<false>(backend, data, offset + gate, H, F, &act, &mut gate_buf);
                    project::<false>(
                        backend,
                        data,
                        offset + gate + 14018560,
                        H,
                        F,
                        &act,
                        &mut up_buf,
                    );
                }
                swiglu_slice(&mut gate_buf, &up_buf);
            }
            quant_par(backend, &mut act, &gate_buf, F);
            if six {
                project::<true>(backend, data, offset + down, F, H, &act, &mut y);
            } else {
                project::<false>(backend, data, offset + down, F, H, &act, &mut y);
            }
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
        }
        if heads.is_empty() {
            return [151645; B];
        }
        for (slot, &i) in heads.iter().enumerate() {
            head_activation(data, &mut x[i * H..][..H], &mut self.act[slot]);
        }
        if let Some(ids) = backend.device_pick(data, &self.act[..heads.len()]) {
            return ids;
        }
        let mut best = [(f32::NEG_INFINITY, 151645u32); B];
        for first in (0..151646).step_by(F) {
            let rows = (151646 - first).min(F);
            project::<true>(
                backend,
                data,
                EMB + first * EMB_STRIDE,
                H,
                rows,
                &self.act[..heads.len()],
                &mut self.gate,
            );
            for (b, logits) in best[..heads.len()]
                .iter_mut()
                .zip(self.gate.chunks_exact(rows))
            {
                for (i, &val) in logits.iter().enumerate() {
                    if first + i != 151644 && val > b.0 {
                        *b = (val, (first + i) as u32);
                    }
                }
            }
        }
        best.map(|t| t.1)
    }
    fn pick(&mut self, backend: &mut impl Projector, data: &[u8], indices: &[usize]) -> [u32; B] {
        let mut best = [(f32::NEG_INFINITY, 151645u32); B];
        if indices.is_empty() {
            return [151645; B];
        }
        for (slot, &i) in indices.iter().enumerate() {
            let x = &mut self.x[i * H..][..H];
            head_activation(data, x, &mut self.act[slot]);
        }
        if let Some(ids) = backend.device_pick(data, &self.act[..indices.len()]) {
            return ids;
        }
        // Keep the same head slices for all batch sizes so device weights are reusable.
        for first in (0..151646).step_by(F) {
            let rows = (151646 - first).min(F);
            project::<true>(
                backend,
                data,
                EMB + first * EMB_STRIDE,
                H,
                rows,
                &self.act[..indices.len()],
                &mut self.gate,
            );
            for (b, logits) in best[..indices.len()]
                .iter_mut()
                .zip(self.gate.chunks_exact(rows))
            {
                for (i, &val) in logits.iter().enumerate() {
                    if first + i != 151644 && val > b.0 {
                        *b = (val, (first + i) as u32);
                    }
                }
            }
        }
        best.map(|t| t.1)
    }
    pub fn respond(
        &mut self,
        data: &[u8],
        text: &[u8],
        limit: usize,
        progress: impl FnMut(usize, usize) -> bool,
        emit: impl FnMut(u32, &[u8]),
    ) -> usize {
        self.respond_with(&mut Cpu, data, text, limit, progress, emit)
    }
    pub fn respond_with(
        &mut self,
        backend: &mut impl Projector,
        data: &[u8],
        text: &[u8],
        limit: usize,
        mut progress: impl FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(u32, &[u8]),
    ) -> usize {
        self.lex.init(data);
        self.len = 0;
        for (i, f) in self.freq.iter_mut().enumerate() {
            *f = exp(-15.424948 * i as f32 / 64.);
        }
        let mut ids = [0; CTX];
        let mut n = self.lex.prompt(data, text, &mut ids);
        if n == 0 {
            return 0;
        }
        // Only reuse complete exchanges. Drop whole old turns, never a partial
        // role or an interrupted answer. Reserve room for at least 16 new tokens.
        if self.complete {
            let prev = &self.history[..self.used];
            if let Some(start) = prev.windows(3).enumerate().find_map(|(i, w)| {
                (w == [151644, 872, 198] && prev.len() - i + 2 + n + 16 <= CTX).then_some(i)
            }) {
                let k = prev.len() - start;
                ids.copy_within(..n, k + 2);
                ids[..k].copy_from_slice(&prev[start..]);
                ids[k..k + 2].copy_from_slice(&[151645, 198]);
                n += k + 2;
            }
        }
        self.complete = false;
        self.used = self.history[..self.used]
            .iter()
            .zip(&ids[..n - 1])
            .take_while(|(a, b)| a == b)
            .count();
        let mut count = 0;
        for chunk in ids[self.used..n].chunks(B) {
            if !self.forward(backend, data, chunk, None, &mut progress) {
                return 0;
            }
            count = chunk.len();
        }
        // Seed online lossless speculator from prompt tokens.
        for w in ids[..n].windows(3) {
            self.spec.observe(w[0], w[1], w[2]);
        }
        let mut generated = 0;
        let mut next = self.pick(backend, data, &[count - 1]);
        let mut proposed = [0u32; 4];
        let mut width = 1;
        let mut cooldown = 0u8;
        'answer: while generated < limit {
            // Consume only verified positions. The first disagreement is a correction.
            for i in 0..width {
                let id = next[i];
                if id == 151645 || id == 151643 {
                    self.complete = generated > 0;
                    break 'answer;
                }
                if !self.lex.emit(data, id, &mut self.output, &mut self.len) {
                    break 'answer;
                }
                self.last_token = id;
                let p1 = if self.used > 0 { self.history[self.used - 1] } else { 151645 };
                let p2 = if self.used > 1 { self.history[self.used - 2] } else { 151645 };
                self.spec.observe(p2, p1, id);
                generated += 1;
                emit(id, &self.output[..self.len]);
                if generated >= limit || self.used == CTX {
                    break 'answer;
                }
                if i + 1 < width && id == proposed[i + 1] {
                    self.used += 1;
                    cooldown = 0;
                    continue;
                }
                if i + 1 < width {
                    cooldown = 1;
                }
                proposed[0] = id;
                break;
            }
            let base = self.used;
            self.history[base] = proposed[0];
            let room = 3.min(CTX - base - 1).min(limit - generated - 1);
            let drafted = if cooldown == 0 && room > 0 {
                let d1 = draft(&self.history[..=base], &mut proposed[1..=room]);
                if d1 < room {
                    let prev1 = if d1 > 0 { proposed[d1] } else { proposed[0] };
                    let prev2 = if d1 > 1 {
                        proposed[d1 - 1]
                    } else if d1 == 1 {
                        proposed[0]
                    } else if base > 0 {
                        self.history[base - 1]
                    } else {
                        151645
                    };
                    d1 + self.spec.chain_predict(prev2, prev1, &mut proposed[1 + d1..=room])
                } else {
                    d1
                }
            } else {
                cooldown = cooldown.saturating_sub(1);
                0
            };
            width = 1 + drafted;
            if !self.forward(backend, data, &proposed[..width], None, &mut progress) {
                break;
            }
            let indices = [0, 1, 2, 3];
            next = self.pick(backend, data, &indices[..width]);
            // Unverified KV is never visible on the following turn.
            self.used = base + 1;
        }
        generated
    }

    /// Compute a compact 64-dim L2-normalized semantic vector from Qwen3-4B's real 2560-dim
    /// token embedding table (`EMB`). Pure table lookup + mean pooling (< 0.1 ms, zero layers).
    pub fn embed_semantic_64(&mut self, data: &[u8], text: &[u8], out: &mut [i8; 64]) -> bool {
        if text.is_empty() || text.len() > 128 {
            return false;
        }
        self.lex.init(data);
        let mut ids = [0u32; CTX];
        let n = self.lex.prompt(data, text, &mut ids);
        // Strip fixed chat prefix (3 tokens) and assistant suffix (3 tokens) to pool pure content tokens.
        if n <= 6 {
            return false;
        }
        let content = &ids[3..n - 3];
        if content.is_empty() {
            return false;
        }
        let mut pooled = [0.0f32; 64];
        let mut row = [0.0f32; H];
        for &id in content.iter().take(24) {
            if id >= 151643 {
                continue;
            }
            let start = EMB + id as usize * EMB_STRIDE;
            kernel::embedding(&data[start..start + EMB_STRIDE], &mut row);
            for b in 0..64 {
                let mut sum = 0.0f32;
                let base = b * 40;
                for j in 0..40 {
                    sum += row[base + j];
                }
                pooled[b] += sum;
            }
        }
        let mut norm2 = 1e-12f32;
        for &v in &pooled {
            norm2 += v * v;
        }
        // Fast Newton-Raphson inv_sqrt (no libm needed in no_std).
        let mut y = f32::from_bits(0x5f37_59df - (norm2.to_bits() >> 1));
        y = y * (1.5 - 0.5 * norm2 * y * y);
        y = y * (1.5 - 0.5 * norm2 * y * y);
        let scale = 127.0 * y;
        for b in 0..64 {
            let q = (pooled[b] * scale).clamp(-127.0, 127.0);
            out[b] = (q + if q >= 0.0 { 0.5 } else { -0.5 }) as i8;
        }
        true
    }

    pub fn is_complete(&self) -> bool {
        self.complete
    }

    /// Seamlessly continue an incomplete response when the fixed `CTX` KV window fills up.
    /// Compacts `[prompt_prefix + recent_tail]` into a fresh KV window while preserving
    /// `self.output[..self.len]` so streaming UTF-8 output continues unbroken.
    pub fn continue_rolling_with(
        &mut self,
        backend: &mut impl Projector,
        data: &[u8],
        prompt_text: &[u8],
        remaining: usize,
        mut progress: impl FnMut(usize, usize) -> bool,
        mut emit: impl FnMut(u32, &[u8]),
    ) -> usize {
        if self.complete || remaining == 0 || self.used < 16 {
            return 0;
        }
        let mut prompt_ids = [0u32; CTX];
        let prompt_n = self.lex.prompt(data, prompt_text, &mut prompt_ids).min(36);
        let tail_max = (CTX / 2).saturating_sub(prompt_n).max(24).min(self.used);
        let tail_start = self.used.saturating_sub(tail_max);
        let tail_n = self.used - tail_start;
        let mut compact = [0u32; CTX];
        compact[..prompt_n].copy_from_slice(&prompt_ids[..prompt_n]);
        compact[prompt_n..prompt_n + tail_n].copy_from_slice(&self.history[tail_start..self.used]);
        let mut n = (prompt_n + tail_n).min(CTX - 9);
        // Preserve the exact last emitted token that triggered the CTX boundary break
        // so rolling continuation never drops a token or splits a multi-byte UTF-8 character.
        if self.last_token != 0
            && self.last_token < 151643
            && (n == prompt_n || compact[n - 1] != self.last_token)
        {
            compact[n] = self.last_token;
            n += 1;
        }

        self.used = 0;
        self.complete = false;
        let mut count = 0;
        for chunk in compact[..n].chunks(B) {
            if !self.forward(backend, data, chunk, None, &mut progress) {
                return 0;
            }
            count = chunk.len();
        }
        let mut generated = 0;
        let mut next = self.pick(backend, data, &[count - 1]);
        let mut proposed = [0u32; 4];
        let mut width = 1;
        let mut misses = 0;
        'cont: while generated < remaining {
            for i in 0..width {
                let id = next[i];
                if id == 151645 || id == 151643 {
                    self.complete = true;
                    break 'cont;
                }
                if !self.lex.emit(data, id, &mut self.output, &mut self.len) {
                    break 'cont;
                }
                self.last_token = id;
                generated += 1;
                emit(id, &self.output[..self.len]);
                if generated >= remaining || self.used == CTX {
                    break 'cont;
                }
                if i + 1 < width && id == proposed[i + 1] {
                    self.used += 1;
                    continue;
                }
                if i + 1 < width {
                    misses += 1;
                }
                proposed[0] = id;
                break;
            }
            let base = self.used;
            self.history[base] = proposed[0];
            let room = 3.min(CTX - base - 1).min(remaining - generated - 1);
            width = 1 + if misses < 2 && room > 0 {
                draft(&self.history[..=base], &mut proposed[1..=room])
            } else {
                0
            };
            if !self.forward(backend, data, &proposed[..width], None, &mut progress) {
                break;
            }
            let indices = [0, 1, 2, 3];
            next = self.pick(backend, data, &indices[..width]);
            self.used = base + 1;
        }
        generated
    }
}
