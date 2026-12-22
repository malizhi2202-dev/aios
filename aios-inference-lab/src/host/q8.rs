use std::arch::x86_64::*;

pub fn bf(b: &[u8]) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)
}

// ggml Q8_0: FP16 scale followed by 32 signed bytes, ties away from zero.
pub fn pack(src: &[u8], dst: &mut [u8]) {
    assert!(is_x86_feature_detected!("f16c"));
    assert_eq!(src.len() % 64, 0);
    assert_eq!(dst.len(), src.len() / 64 * 34);
    for (s, d) in src.chunks_exact(64).zip(dst.chunks_exact_mut(34)) {
        let mut x = [0f32; 32];
        let mut peak = 0f32;
        for (z, v) in x.iter_mut().zip(s.chunks_exact(2)) {
            *z = bf(v);
            peak = peak.max(z.abs());
        }
        let scale = peak / 127.;
        let half = unsafe { _mm_cvtsi128_si32(_mm_cvtps_ph::<0>(_mm_set_ss(scale))) as u16 };
        d[..2].copy_from_slice(&half.to_le_bytes());
        let inv = if scale > 0. { 1. / scale } else { 0. };
        for (b, v) in d[2..].iter_mut().zip(x) {
            *b = (v * inv).round() as i8 as u8
        }
    }
}

// ggml Q4_0: FP16 scale followed by 16 nibble bytes (low = j, high = j+16, signed -8..7).
pub fn pack_q4(src: &[u8], dst: &mut [u8]) {
    assert!(is_x86_feature_detected!("f16c"));
    assert_eq!(src.len() % 64, 0);
    assert_eq!(dst.len(), src.len() / 64 * 18);
    for (s, d) in src.chunks_exact(64).zip(dst.chunks_exact_mut(18)) {
        let mut x = [0f32; 32];
        let mut peak = 0f32;
        for (z, v) in x.iter_mut().zip(s.chunks_exact(2)) {
            *z = bf(v);
            if z.abs() > peak.abs() {
                peak = *z;
            }
        }
        let scale = peak / -8.;
        let half = unsafe { _mm_cvtsi128_si32(_mm_cvtps_ph::<0>(_mm_set_ss(scale))) as u16 };
        d[..2].copy_from_slice(&half.to_le_bytes());
        let inv = if scale == 0. { 0. } else { 1. / scale };
        let nib = |j: usize| (x[j] * inv + 8.5).clamp(0., 15.) as u8;
        for i in 0..16 {
            d[2 + i] = nib(i) | (nib(i + 16) << 4);
        }
    }
}

use super::Pool;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU8, Ordering},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightFormat {
    Q8,
    Q4,
}

static WEIGHT_FMT: AtomicU8 = AtomicU8::new(0);
static Q4_STRIPE16: AtomicBool = AtomicBool::new(false);

pub fn set_q4_stripe16(on: bool) {
    Q4_STRIPE16.store(on, Ordering::Relaxed);
}

#[inline]
pub fn q4_stripe16_enabled() -> bool {
    cfg!(target_feature = "avx512vnni")
        && weight_format() == WeightFormat::Q4
        && Q4_STRIPE16.load(Ordering::Relaxed)
}

#[inline]
pub fn q4_stripe16_mat(rows: usize) -> bool {
    q4_stripe16_enabled() && rows >= 16 && rows % 16 == 0
}

pub fn set_weight_format(fmt: WeightFormat) {
    WEIGHT_FMT.store(
        match fmt {
            WeightFormat::Q8 => 0,
            WeightFormat::Q4 => 1,
        },
        Ordering::Relaxed,
    );
}

#[inline]
pub fn weight_format() -> WeightFormat {
    if WEIGHT_FMT.load(Ordering::Relaxed) == 1 {
        WeightFormat::Q4
    } else {
        WeightFormat::Q8
    }
}

#[inline]
pub fn block_bytes() -> usize {
    match weight_format() {
        WeightFormat::Q8 => 34,
        WeightFormat::Q4 => 18,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VnniMode {
    Off,
    Q16,
    Q8,
}

static DEFAULT_VNNI: AtomicU8 = AtomicU8::new(0);

/// Set the default VNNI mode used when `AIOS_CPU_Q8_VNNI` is unset.
/// Must be called before the first `vnni_mode()` call.
pub fn set_default_vnni(mode: VnniMode) {
    let v = match mode {
        VnniMode::Off => 0,
        VnniMode::Q16 => 1,
        VnniMode::Q8 => 2,
    };
    DEFAULT_VNNI.store(v, Ordering::Relaxed);
}

pub fn vnni_mode() -> VnniMode {
    static MODE: OnceLock<VnniMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("AIOS_CPU_Q8_VNNI").as_deref() {
        Ok("q16") | Ok("1") => VnniMode::Q16,
        Ok("q8") => VnniMode::Q8,
        Ok("off") | Ok("0") => VnniMode::Off,
        Err(_) => match DEFAULT_VNNI.load(Ordering::Relaxed) {
            1 => VnniMode::Q16,
            2 => VnniMode::Q8,
            _ => VnniMode::Off,
        },
        Ok(other) => panic!("AIOS_CPU_Q8_VNNI must be off|0|1|q16|q8, got {other}"),
    })
}

pub fn vnni_available() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
        && is_x86_feature_detected!("f16c")
}

#[cfg(target_feature = "avx512vnni")]
struct ActQ16 {
    q: Vec<i16>,
    d: Vec<f32>,
}

#[cfg(target_feature = "avx512vnni")]
impl ActQ16 {
    fn quantize_into(&mut self, x: &[f32]) {
        let blocks = x.len() / 32;
        if self.q.len() != x.len() {
            self.q.resize(x.len(), 0);
            self.d.resize(blocks, 0.0);
        }
        unsafe {
            let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
            let limit_lo = _mm512_set1_ps(-32767.0);
            let limit_hi = _mm512_set1_ps(32767.0);
            for b in 0..blocks {
                let ptr = x.as_ptr().add(b * 32);
                let v0 = _mm512_loadu_ps(ptr);
                let v1 = _mm512_loadu_ps(ptr.add(16));
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
                let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
                let peak = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
                let scale = peak * (1.0 / 32767.0);
                *self.d.get_unchecked_mut(b) = scale;
                let inv = if scale > 0.0 {
                    _mm512_set1_ps(1.0 / scale)
                } else {
                    _mm512_setzero_ps()
                };
                let s0 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(v0, inv), limit_lo),
                    limit_hi,
                ));
                let s1 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(v1, inv), limit_lo),
                    limit_hi,
                ));
                let p0 = _mm512_cvtepi32_epi16(s0);
                let p1 = _mm512_cvtepi32_epi16(s1);
                let dst = self.q.as_mut_ptr().add(b * 32);
                _mm256_storeu_si256(dst.cast(), p0);
                _mm256_storeu_si256(dst.add(16).cast(), p1);
            }
        }
    }
    fn quantize(x: &[f32]) -> Self {
        let mut s = Self {
            q: Vec::new(),
            d: Vec::new(),
        };
        s.quantize_into(x);
        s
    }
}

#[cfg(target_feature = "avx512vnni")]
fn with_acts_q16<const N: usize, R>(xs: [&[f32]; N], f: impl FnOnce(&[ActQ16]) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static BUF: RefCell<Vec<ActQ16>> = const { RefCell::new(Vec::new()) };
    }
    BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        while buf.len() < N {
            buf.push(ActQ16 {
                q: Vec::new(),
                d: Vec::new(),
            });
        }
        for i in 0..N {
            buf[i].quantize_into(xs[i]);
        }
        f(&buf[..N])
    })
}

#[cfg(target_feature = "avx512vnni")]
struct ActQ8 {
    q: Vec<i8>,
    d: Vec<f32>,
    bias_scaled: Vec<f32>,
}

/// Match the CPU Q8_0 × Q15 projection exactly. One word packs two i16s.
#[cfg(target_feature = "avx512vnni")]
pub(super) fn head_record_q16(x: &[f32], dst: &mut Vec<u32>) {
    assert!(matches!(x.len(), 512 | 2048));
    with_acts_q16([x], |a| {
        let v = &a[0];
        dst.extend(v.q.chunks_exact(2).map(|p| p[0] as u16 as u32 | ((p[1] as u16 as u32) << 16)));
        dst.extend(v.d.iter().map(|d| d.to_bits()));
    });
}

/// One activation record for the Stripe16 D3D12 kernel, in native word order.
#[cfg(target_feature = "avx512vnni")]
pub(super) fn head_record(x: &[f32], dst: &mut Vec<u32>) {
    assert!(x.len() % 32 == 0 && (32..=8192).contains(&x.len()));
    with_acts_q8([x], |a| {
        let v = &a[0];
        dst.extend(v.q.chunks_exact(4).map(|q| {
            u32::from_le_bytes([q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8])
        }));
        dst.extend(v.d.iter().chain(&v.bias_scaled).map(|x| x.to_bits()));
    });
}

#[cfg(target_feature = "avx512vnni")]
impl ActQ8 {
    fn quantize_into(&mut self, x: &[f32]) {
        let blocks = x.len() / 32;
        if self.q.len() != x.len() {
            self.q.resize(x.len(), 0);
            self.d.resize(blocks, 0.0);
            self.bias_scaled.resize(blocks, 0.0);
        }
        unsafe {
            let abs_mask = _mm512_set1_epi32(0x7fff_ffffu32 as i32);
            let limit_lo = _mm512_set1_ps(-127.0);
            let limit_hi = _mm512_set1_ps(127.0);
            for b in 0..blocks {
                let ptr = x.as_ptr().add(b * 32);
                let v0 = _mm512_loadu_ps(ptr);
                let v1 = _mm512_loadu_ps(ptr.add(16));
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), abs_mask));
                let a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), abs_mask));
                let peak = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
                let scale = peak * (1.0 / 127.0);
                *self.d.get_unchecked_mut(b) = scale;
                let inv = if scale > 0.0 {
                    _mm512_set1_ps(1.0 / scale)
                } else {
                    _mm512_setzero_ps()
                };
                let s0 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(v0, inv), limit_lo),
                    limit_hi,
                ));
                let s1 = _mm512_cvtps_epi32(_mm512_min_ps(
                    _mm512_max_ps(_mm512_mul_ps(v1, inv), limit_lo),
                    limit_hi,
                ));
                let sum = _mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1));
                *self.bias_scaled.get_unchecked_mut(b) = (128 * sum) as f32 * scale;
                let p0 = _mm512_cvtepi32_epi8(s0);
                let p1 = _mm512_cvtepi32_epi8(s1);
                let dst = self.q.as_mut_ptr().add(b * 32);
                _mm_storeu_si128(dst.cast(), p0);
                _mm_storeu_si128(dst.add(16).cast(), p1);
            }
        }
    }
    fn quantize(x: &[f32]) -> Self {
        let mut s = Self {
            q: Vec::new(),
            d: Vec::new(),
            bias_scaled: Vec::new(),
        };
        s.quantize_into(x);
        s
    }
}

#[cfg(target_feature = "avx512vnni")]
fn with_acts_q8<const N: usize, R>(xs: [&[f32]; N], f: impl FnOnce(&[ActQ8]) -> R) -> R {
    use std::cell::RefCell;
    thread_local! {
        static BUF: RefCell<Vec<ActQ8>> = const { RefCell::new(Vec::new()) };
    }
    BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        while buf.len() < N {
            buf.push(ActQ8 {
                q: Vec::new(),
                d: Vec::new(),
                bias_scaled: Vec::new(),
            });
        }
        for i in 0..N {
            buf[i].quantize_into(xs[i]);
        }
        f(&buf[..N])
    })
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn vnni_q16_dot<const N: usize>(w: &[u8], xs: &[ActQ16]) -> [f32; N] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut acc = [_mm512_setzero_ps(); N];
        for (block, b) in w.chunks_exact(34).enumerate() {
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            )));
            let w_i16 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b.as_ptr().add(2).cast()));
            let off = block * 32;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let p = _mm512_dpwssd_epi32(zero, w_i16, xv);
                let s = _mm512_set1_ps(dw * xs[i].d[block]);
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[i]);
            }
        }
        std::array::from_fn(|i| _mm512_reduce_add_ps(acc[i]))
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn vnni_q16_dot2<const N: usize>(w0: &[u8], w1: &[u8], xs: &[ActQ16]) -> ([f32; N], [f32; N]) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mut acc0 = [_mm512_setzero_ps(); N];
        let mut acc1 = [_mm512_setzero_ps(); N];
        for (block, (b0, b1)) in w0.chunks_exact(34).zip(w1.chunks_exact(34)).enumerate() {
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b0[0], b0[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b1[0], b1[1]]) as i32,
            )));
            let wi0 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b0.as_ptr().add(2).cast()));
            let wi1 = _mm512_cvtepi8_epi16(_mm256_loadu_si256(b1.as_ptr().add(2).cast()));
            let off = block * 32;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let dx = xs[i].d[block];
                let p0 = _mm512_dpwssd_epi32(zero, wi0, xv);
                let p1 = _mm512_dpwssd_epi32(zero, wi1, xv);
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_set1_ps(dw0 * dx), acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_set1_ps(dw1 * dx), acc1[i]);
            }
        }
        (
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc0[i])),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc1[i])),
        )
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn vnni_q8_dot<const N: usize>(w: &[u8], xs: &[ActQ8]) -> [f32; N] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let sign80 = _mm512_set1_epi8(-128i8);
        let mut acc = [_mm512_setzero_ps(); N];
        let mut bias = [0f32; N];
        let mut chunks = w.chunks_exact(68);
        for (pair, b) in (&mut chunks).enumerate() {
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[34], b[35]]) as i32,
            )));
            let w0 = _mm256_loadu_si256(b.as_ptr().add(2).cast());
            let w1 = _mm256_loadu_si256(b.as_ptr().add(36).cast());
            let w_u8 = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w0), w1),
                sign80,
            );
            let b0 = pair * 2;
            let b1 = b0 + 1;
            let off = pair * 64;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let p = _mm512_dpbusd_epi32(zero, w_u8, xv);
                let s = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw0 * xs[i].d[b0])),
                    _mm256_set1_ps(dw1 * xs[i].d[b1]),
                );
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[i]);
                bias[i] += dw0 * xs[i].bias_scaled[b0] + dw1 * xs[i].bias_scaled[b1];
            }
        }
        let rem = chunks.remainder();
        if rem.len() == 34 {
            let block = w.len() / 34 - 1;
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem[0], rem[1]]) as i32,
            )));
            let w0 = _mm256_loadu_si256(rem.as_ptr().add(2).cast());
            let w_u8 = _mm512_xor_si512(_mm512_castsi256_si512(w0), sign80);
            let off = block * 32;
            for i in 0..N {
                let x0 = _mm256_loadu_si256(xs[i].q.as_ptr().add(off).cast());
                let xv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0), _mm256_setzero_si256());
                let p = _mm512_dpbusd_epi32(zero, w_u8, xv);
                let s = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw * xs[i].d[block])),
                    _mm256_setzero_ps(),
                );
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[i]);
                bias[i] += dw * xs[i].bias_scaled[block];
            }
        }
        std::array::from_fn(|i| _mm512_reduce_add_ps(acc[i]) - bias[i])
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn vnni_q8_dot2<const N: usize>(w0: &[u8], w1: &[u8], xs: &[ActQ8]) -> ([f32; N], [f32; N]) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let sign80 = _mm512_set1_epi8(-128i8);
        let mut acc0 = [_mm512_setzero_ps(); N];
        let mut acc1 = [_mm512_setzero_ps(); N];
        let mut bias0 = [0f32; N];
        let mut bias1 = [0f32; N];
        let mut c0 = w0.chunks_exact(68);
        let mut c1 = w1.chunks_exact(68);
        for (pair, (r0, r1)) in (&mut c0).zip(&mut c1).enumerate() {
            let dw00 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r0[0], r0[1]]) as i32,
            )));
            let dw01 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r0[34], r0[35]]) as i32,
            )));
            let dw10 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r1[0], r1[1]]) as i32,
            )));
            let dw11 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r1[34], r1[35]]) as i32,
            )));
            let wu0 = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(r0.as_ptr().add(2).cast())),
                    _mm256_loadu_si256(r0.as_ptr().add(36).cast()),
                ),
                sign80,
            );
            let wu1 = _mm512_xor_si512(
                _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_loadu_si256(r1.as_ptr().add(2).cast())),
                    _mm256_loadu_si256(r1.as_ptr().add(36).cast()),
                ),
                sign80,
            );
            let b0 = pair * 2;
            let b1 = b0 + 1;
            let off = pair * 64;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let dx0 = xs[i].d[b0];
                let dx1 = xs[i].d[b1];
                let p0 = _mm512_dpbusd_epi32(zero, wu0, xv);
                let p1 = _mm512_dpbusd_epi32(zero, wu1, xv);
                let s0 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw00 * dx0)),
                    _mm256_set1_ps(dw01 * dx1),
                );
                let s1 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw10 * dx0)),
                    _mm256_set1_ps(dw11 * dx1),
                );
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), s0, acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), s1, acc1[i]);
                let bs0 = xs[i].bias_scaled[b0];
                let bs1 = xs[i].bias_scaled[b1];
                bias0[i] += dw00 * bs0 + dw01 * bs1;
                bias1[i] += dw10 * bs0 + dw11 * bs1;
            }
        }
        let rem0 = c0.remainder();
        let rem1 = c1.remainder();
        if rem0.len() == 34 {
            let block = w0.len() / 34 - 1;
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem0[0], rem0[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem1[0], rem1[1]]) as i32,
            )));
            let wu0 = _mm512_xor_si512(
                _mm512_castsi256_si512(_mm256_loadu_si256(rem0.as_ptr().add(2).cast())),
                sign80,
            );
            let wu1 = _mm512_xor_si512(
                _mm512_castsi256_si512(_mm256_loadu_si256(rem1.as_ptr().add(2).cast())),
                sign80,
            );
            let off = block * 32;
            for i in 0..N {
                let x0 = _mm256_loadu_si256(xs[i].q.as_ptr().add(off).cast());
                let xv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0), _mm256_setzero_si256());
                let dx = xs[i].d[block];
                let p0 = _mm512_dpbusd_epi32(zero, wu0, xv);
                let p1 = _mm512_dpbusd_epi32(zero, wu1, xv);
                let s0 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw0 * dx)),
                    _mm256_setzero_ps(),
                );
                let s1 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw1 * dx)),
                    _mm256_setzero_ps(),
                );
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), s0, acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), s1, acc1[i]);
                let bs = xs[i].bias_scaled[block];
                bias0[i] += dw0 * bs;
                bias1[i] += dw1 * bs;
            }
        }
        (
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc0[i]) - bias0[i]),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc1[i]) - bias1[i]),
        )
    }
}

static QUAD_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(super) fn quad_calls() -> usize {
    QUAD_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

// Reuse each activation load across four Q8 rows. Keep the order of
// block FMAs and the final horizontal reduction identical to dot2.
#[cfg(target_feature = "avx512vnni")]
fn project_quad<const N: usize>(w: &[u8], xs: &[ActQ16], out: &mut [&mut [f32]; N]) {
    let width = xs[0].q.len();
    assert!(width != 0 && width % 32 == 0 && xs.len() >= N);
    let blocks = width / 32;
    let stride = blocks * 34;
    assert_eq!(w.len() % stride, 0);
    assert!(xs[..N].iter().all(|x| x.q.len() == width && x.d.len() >= blocks));
    let rows = w.len() / stride;
    let end = rows / 4 * 4;
    for j in (0..end).step_by(4) {
        // Each 34-byte block contains a little-endian half and 32 bytes.
        // The bounds above cover all four complete rows and all activations.
        unsafe {
            let mut acc = [[_mm512_setzero_ps(); 4]; N];
            for b in 0..blocks {
                let base = w.as_ptr().add(j * stride + b * 34);
                let weights: [_; 4] = std::array::from_fn(|r| {
                    _mm512_cvtepi8_epi16(_mm256_loadu_si256(base.add(r * stride + 2).cast()))
                });
                let scales: [i16; 4] = std::array::from_fn(|r| {
                    base.add(r * stride).cast::<i16>().read_unaligned()
                });
                let dw = _mm_cvtph_ps(_mm_setr_epi16(scales[0], scales[1], scales[2], scales[3], 0, 0, 0, 0));
                for t in 0..N {
                    let xv = _mm512_loadu_si512(xs[t].q.as_ptr().add(b * 32).cast());
                    let mut scale = [0f32; 4];
                    _mm_storeu_ps(scale.as_mut_ptr(), _mm_mul_ps(dw, _mm_set1_ps(xs[t].d[b])));
                    for r in 0..4 {
                        let p = _mm512_dpwssd_epi32(_mm512_setzero_si512(), weights[r], xv);
                        acc[t][r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p),
                            _mm512_set1_ps(scale[r]), acc[t][r]);
                    }
                }
            }
            for t in 0..N {
                for r in 0..4 {
                    out[t][j + r] = _mm512_reduce_add_ps(acc[t][r]);
                }
            }
        }
    }
    if end < rows {
        let mut tail = out.each_mut().map(|v| &mut v[end..]);
        project_many_vnni_q16(&w[end * stride..], xs, &mut tail);
    }
}

#[cfg(target_feature = "avx512vnni")]
fn project_many_vnni_q16<const N: usize>(w: &[u8], xs: &[ActQ16], out: &mut [&mut [f32]; N]) {
    let stride = xs[0].q.len() / 32 * 34;
    let rows = w.len() / stride;
    let mut j = 0;
    if N <= 8 {
        while j + 1 < rows {
            let (r0, r1) = unsafe {
                vnni_q16_dot2::<N>(
                    &w[j * stride..(j + 1) * stride],
                    &w[(j + 1) * stride..(j + 2) * stride],
                    xs,
                )
            };
            for t in 0..N {
                out[t][j] = r0[t];
                out[t][j + 1] = r1[t];
            }
            j += 2;
        }
    }
    while j < rows {
        let r = unsafe { vnni_q16_dot::<N>(&w[j * stride..(j + 1) * stride], xs) };
        for t in 0..N {
            out[t][j] = r[t];
        }
        j += 1;
    }
}

#[cfg(target_feature = "avx512vnni")]
fn project_many_vnni_q8<const N: usize>(w: &[u8], xs: &[ActQ8], out: &mut [&mut [f32]; N]) {
    let stride = xs[0].q.len() / 32 * 34;
    let rows = w.len() / stride;
    let mut j = 0;
    if N <= 8 {
        while j + 1 < rows {
            let (r0, r1) = unsafe {
                vnni_q8_dot2::<N>(
                    &w[j * stride..(j + 1) * stride],
                    &w[(j + 1) * stride..(j + 2) * stride],
                    xs,
                )
            };
            for t in 0..N {
                out[t][j] = r0[t];
                out[t][j + 1] = r1[t];
            }
            j += 2;
        }
    }
    while j < rows {
        let r = unsafe { vnni_q8_dot::<N>(&w[j * stride..(j + 1) * stride], xs) };
        for t in 0..N {
            out[t][j] = r[t];
        }
        j += 1;
    }
}

#[cfg(any(test, not(target_feature = "avx512f")))]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn dot(w: &[u8], x: &[f32]) -> f32 {
    // Each iteration reads four groups of 8 int8 weights and 32 f32 inputs.
    unsafe {
        let mut sums = [_mm256_setzero_ps(); 4];
        for (b, v) in w.chunks_exact(34).zip(x.chunks_exact(32)) {
            let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            ))));
            for (j, sum) in sums.iter_mut().enumerate() {
                let q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                    b.as_ptr().add(2 + 8 * j).cast(),
                )));
                *sum = _mm256_fmadd_ps(
                    _mm256_mul_ps(q, d),
                    _mm256_loadu_ps(v.as_ptr().add(8 * j)),
                    *sum,
                );
            }
        }
        let both = _mm256_add_ps(
            _mm256_add_ps(sums[0], sums[1]),
            _mm256_add_ps(sums[2], sums[3]),
        );
        let mut tmp = [0.; 8];
        _mm256_storeu_ps(tmp.as_mut_ptr(), both);
        tmp.iter().sum()
    }
}

// Keep the four AVX2 accumulation chains and final sum order unchanged.
#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn wide_dot<const N: usize>(w: &[u8], xs: [&[f32]; N]) -> [f32; N] {
    unsafe {
        let mut lo = [_mm512_setzero_ps(); N];
        let mut hi = lo;
        for (block, b) in w.chunks_exact(34).enumerate() {
            let scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            ))));
            let q = |i: usize| {
                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                    b.as_ptr().add(i).cast(),
                )))
            };
            let a = _mm512_mul_ps(q(2), scale);
            let b = _mm512_mul_ps(q(18), scale);
            for i in 0..N {
                // Both callers check every input width against the row stride.
                let v = xs[i].as_ptr().add(block * 32);
                lo[i] = _mm512_fmadd_ps(a, _mm512_loadu_ps(v), lo[i]);
                hi[i] = _mm512_fmadd_ps(b, _mm512_loadu_ps(v.add(16)), hi[i]);
            }
        }
        let fold = |v| {
            _mm256_add_ps(
                _mm512_castps512_ps256(v),
                _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v))),
            )
        };
        std::array::from_fn(|i| {
            let mut sums = [0.; 8];
            _mm256_storeu_ps(sums.as_mut_ptr(), _mm256_add_ps(fold(lo[i]), fold(hi[i])));
            sums.iter().sum()
        })
    }
}
#[cfg(any(test, not(target_feature = "avx512vnni")))]
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn q4_dot_avx2<const N: usize>(row: &[u8], xs: [&[f32]; N]) -> [f32; N] {
    unsafe {
        let mut sums = [[_mm256_setzero_ps(); 4]; N];
        let mask = _mm_set1_epi8(15);
        let bias = _mm_set1_epi8(8);
        for (block, b) in row.chunks_exact(18).enumerate() {
            let d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            ))));
            let codes = _mm_loadu_si128(b.as_ptr().add(2).cast());
            for (half, raw) in [codes, _mm_srli_epi16::<4>(codes)].into_iter().enumerate() {
                let signed = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
                for (lane, q) in [signed, _mm_srli_si128::<8>(signed)]
                    .into_iter()
                    .enumerate()
                {
                    let k = half * 2 + lane;
                    let w = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d);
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
        sums.map(|s| {
            let sum = _mm256_add_ps(_mm256_add_ps(s[0], s[1]), _mm256_add_ps(s[2], s[3]));
            let mut v = [0.; 8];
            _mm256_storeu_ps(v.as_mut_ptr(), sum);
            v.iter().sum()
        })
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_vnni_dot<const N: usize>(w: &[u8], xs: &[ActQ16]) -> [f32; N] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask = _mm_set1_epi8(0x0f);
        let bias = _mm_set1_epi8(8);
        let mut acc = [_mm512_setzero_ps(); N];
        for (block, b) in w.chunks_exact(18).enumerate() {
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            )));
            let codes = _mm_loadu_si128(b.as_ptr().add(2).cast());
            let lo = _mm_sub_epi8(_mm_and_si128(codes, mask), bias);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(codes), mask), bias);
            let w_i16 = _mm512_cvtepi8_epi16(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(lo),
                hi,
            ));
            let off = block * 32;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let p = _mm512_dpwssd_epi32(zero, w_i16, xv);
                acc[i] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(p),
                    _mm512_set1_ps(dw * xs[i].d[block]),
                    acc[i],
                );
            }
        }
        std::array::from_fn(|i| _mm512_reduce_add_ps(acc[i]))
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_vnni_dot2<const N: usize>(
    w0: &[u8],
    w1: &[u8],
    xs: &[ActQ16],
) -> ([f32; N], [f32; N]) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask = _mm_set1_epi8(0x0f);
        let bias = _mm_set1_epi8(8);
        let mut acc0 = [_mm512_setzero_ps(); N];
        let mut acc1 = [_mm512_setzero_ps(); N];
        for (block, (b0, b1)) in w0.chunks_exact(18).zip(w1.chunks_exact(18)).enumerate() {
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b0[0], b0[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b1[0], b1[1]]) as i32,
            )));
            let c0 = _mm_loadu_si128(b0.as_ptr().add(2).cast());
            let c1 = _mm_loadu_si128(b1.as_ptr().add(2).cast());
            let wi0 = _mm512_cvtepi8_epi16(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_sub_epi8(_mm_and_si128(c0, mask), bias)),
                _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(c0), mask), bias),
            ));
            let wi1 = _mm512_cvtepi8_epi16(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_sub_epi8(_mm_and_si128(c1, mask), bias)),
                _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(c1), mask), bias),
            ));
            let off = block * 32;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let dx = xs[i].d[block];
                let p0 = _mm512_dpwssd_epi32(zero, wi0, xv);
                let p1 = _mm512_dpwssd_epi32(zero, wi1, xv);
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), _mm512_set1_ps(dw0 * dx), acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), _mm512_set1_ps(dw1 * dx), acc1[i]);
            }
        }
        (
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc0[i])),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc1[i])),
        )
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_vnni_dot4<const N: usize>(
    w0: &[u8],
    w1: &[u8],
    w2: &[u8],
    w3: &[u8],
    xs: &[ActQ16],
) -> [[f32; N]; 4] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask = _mm_set1_epi8(0x0f);
        let bias = _mm_set1_epi8(8);
        let mut acc0 = [_mm512_setzero_ps(); N];
        let mut acc1 = [_mm512_setzero_ps(); N];
        let mut acc2 = [_mm512_setzero_ps(); N];
        let mut acc3 = [_mm512_setzero_ps(); N];
        let blocks = w0.len() / 18;
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let p2 = w2.as_ptr();
        let p3 = w3.as_ptr();
        for block in 0..blocks {
            let bo = block * 18;
            let f16 = |p: *const u8| {
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                    u16::from_le_bytes([*p, *p.add(1)]) as i32,
                )))
            };
            let unpack = |p: *const u8| {
                let c = _mm_loadu_si128(p.add(2).cast());
                _mm512_cvtepi8_epi16(_mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_sub_epi8(_mm_and_si128(c, mask), bias)),
                    _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(c), mask), bias),
                ))
            };
            let dw0 = f16(p0.add(bo));
            let dw1 = f16(p1.add(bo));
            let dw2 = f16(p2.add(bo));
            let dw3 = f16(p3.add(bo));
            let wi0 = unpack(p0.add(bo));
            let wi1 = unpack(p1.add(bo));
            let wi2 = unpack(p2.add(bo));
            let wi3 = unpack(p3.add(bo));
            let off = block * 32;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let dx = *xs[i].d.get_unchecked(block);
                acc0[i] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpwssd_epi32(zero, wi0, xv)),
                    _mm512_set1_ps(dw0 * dx),
                    acc0[i],
                );
                acc1[i] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpwssd_epi32(zero, wi1, xv)),
                    _mm512_set1_ps(dw1 * dx),
                    acc1[i],
                );
                acc2[i] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpwssd_epi32(zero, wi2, xv)),
                    _mm512_set1_ps(dw2 * dx),
                    acc2[i],
                );
                acc3[i] = _mm512_fmadd_ps(
                    _mm512_cvtepi32_ps(_mm512_dpwssd_epi32(zero, wi3, xv)),
                    _mm512_set1_ps(dw3 * dx),
                    acc3[i],
                );
            }
        }
        [
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc0[i])),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc1[i])),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc2[i])),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc3[i])),
        ]
    }
}

#[cfg(target_feature = "avx512vnni")]
fn project_many_q4_vnni<const N: usize>(w: &[u8], xs: &[ActQ16], out: &mut [&mut [f32]; N]) {
    let stride = xs[0].q.len() / 32 * 18;
    let rows = w.len() / stride;
    let mut j = 0;
    if N <= 4 {
        while j + 3 < rows {
            let r = unsafe {
                q4_vnni_dot4::<N>(
                    &w[j * stride..(j + 1) * stride],
                    &w[(j + 1) * stride..(j + 2) * stride],
                    &w[(j + 2) * stride..(j + 3) * stride],
                    &w[(j + 3) * stride..(j + 4) * stride],
                    xs,
                )
            };
            for t in 0..N {
                out[t][j] = r[0][t];
                out[t][j + 1] = r[1][t];
                out[t][j + 2] = r[2][t];
                out[t][j + 3] = r[3][t];
            }
            j += 4;
        }
    }
    if N <= 8 {
        while j + 1 < rows {
            let (r0, r1) = unsafe {
                q4_vnni_dot2::<N>(
                    &w[j * stride..(j + 1) * stride],
                    &w[(j + 1) * stride..(j + 2) * stride],
                    xs,
                )
            };
            for t in 0..N {
                out[t][j] = r0[t];
                out[t][j + 1] = r1[t];
            }
            j += 2;
        }
    }
    while j < rows {
        let r = unsafe { q4_vnni_dot::<N>(&w[j * stride..(j + 1) * stride], xs) };
        for t in 0..N {
            out[t][j] = r[t];
        }
        j += 1;
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_dpbusd_dot<const N: usize>(w: &[u8], xs: &[ActQ8]) -> [f32; N] {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask = _mm_set1_epi8(0x0f);
        let mut acc = [_mm512_setzero_ps(); N];
        let mut bias = [0f32; N];
        let mut chunks = w.chunks_exact(36);
        for (pair, b) in (&mut chunks).enumerate() {
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[0], b[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([b[18], b[19]]) as i32,
            )));
            let c0 = _mm_loadu_si128(b.as_ptr().add(2).cast());
            let c1 = _mm_loadu_si128(b.as_ptr().add(20).cast());
            let u0 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_and_si128(c0, mask)),
                _mm_and_si128(_mm_srli_epi16::<4>(c0), mask),
            );
            let u1 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_and_si128(c1, mask)),
                _mm_and_si128(_mm_srli_epi16::<4>(c1), mask),
            );
            let w_u8 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u0), u1);
            let b0 = pair * 2;
            let b1 = b0 + 1;
            let off = pair * 64;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let p = _mm512_dpbusd_epi32(zero, w_u8, xv);
                let s = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw0 * xs[i].d[b0])),
                    _mm256_set1_ps(dw1 * xs[i].d[b1]),
                );
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[i]);
                bias[i] += dw0 * xs[i].bias_scaled[b0] + dw1 * xs[i].bias_scaled[b1];
            }
        }
        let rem = chunks.remainder();
        if rem.len() == 18 {
            let block = w.len() / 18 - 1;
            let dw = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem[0], rem[1]]) as i32,
            )));
            let c0 = _mm_loadu_si128(rem.as_ptr().add(2).cast());
            let u0 = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_and_si128(c0, mask)),
                _mm_and_si128(_mm_srli_epi16::<4>(c0), mask),
            );
            let w_u8 = _mm512_castsi256_si512(u0);
            let off = block * 32;
            for i in 0..N {
                let x0 = _mm256_loadu_si256(xs[i].q.as_ptr().add(off).cast());
                let xv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0), _mm256_setzero_si256());
                let p = _mm512_dpbusd_epi32(zero, w_u8, xv);
                let s = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw * xs[i].d[block])),
                    _mm256_setzero_ps(),
                );
                acc[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), s, acc[i]);
                bias[i] += dw * xs[i].bias_scaled[block];
            }
        }
        std::array::from_fn(|i| _mm512_reduce_add_ps(acc[i]) - bias[i] * 0.0625)
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_dpbusd_dot2<const N: usize>(
    w0: &[u8],
    w1: &[u8],
    xs: &[ActQ8],
) -> ([f32; N], [f32; N]) {
    unsafe {
        let zero = _mm512_setzero_si512();
        let mask = _mm_set1_epi8(0x0f);
        let mut acc0 = [_mm512_setzero_ps(); N];
        let mut acc1 = [_mm512_setzero_ps(); N];
        let mut bias0 = [0f32; N];
        let mut bias1 = [0f32; N];
        let mut c0 = w0.chunks_exact(36);
        let mut c1 = w1.chunks_exact(36);
        for (pair, (r0, r1)) in (&mut c0).zip(&mut c1).enumerate() {
            let dw00 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r0[0], r0[1]]) as i32,
            )));
            let dw01 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r0[18], r0[19]]) as i32,
            )));
            let dw10 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r1[0], r1[1]]) as i32,
            )));
            let dw11 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([r1[18], r1[19]]) as i32,
            )));
            let unpack = |p: *const u8| {
                let a = _mm_loadu_si128(p.add(2).cast());
                let b = _mm_loadu_si128(p.add(20).cast());
                let u0 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_and_si128(a, mask)),
                    _mm_and_si128(_mm_srli_epi16::<4>(a), mask),
                );
                let u1 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_and_si128(b, mask)),
                    _mm_and_si128(_mm_srli_epi16::<4>(b), mask),
                );
                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(u0), u1)
            };
            let wu0 = unpack(r0.as_ptr());
            let wu1 = unpack(r1.as_ptr());
            let b0 = pair * 2;
            let b1 = b0 + 1;
            let off = pair * 64;
            for i in 0..N {
                let xv = _mm512_loadu_si512(xs[i].q.as_ptr().add(off).cast());
                let dx0 = xs[i].d[b0];
                let dx1 = xs[i].d[b1];
                let p0 = _mm512_dpbusd_epi32(zero, wu0, xv);
                let p1 = _mm512_dpbusd_epi32(zero, wu1, xv);
                let s0 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw00 * dx0)),
                    _mm256_set1_ps(dw01 * dx1),
                );
                let s1 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw10 * dx0)),
                    _mm256_set1_ps(dw11 * dx1),
                );
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), s0, acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), s1, acc1[i]);
                let bs0 = xs[i].bias_scaled[b0];
                let bs1 = xs[i].bias_scaled[b1];
                bias0[i] += dw00 * bs0 + dw01 * bs1;
                bias1[i] += dw10 * bs0 + dw11 * bs1;
            }
        }
        let rem0 = c0.remainder();
        let rem1 = c1.remainder();
        if rem0.len() == 18 {
            let block = w0.len() / 18 - 1;
            let dw0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem0[0], rem0[1]]) as i32,
            )));
            let dw1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
                u16::from_le_bytes([rem1[0], rem1[1]]) as i32,
            )));
            let a0 = _mm_loadu_si128(rem0.as_ptr().add(2).cast());
            let a1 = _mm_loadu_si128(rem1.as_ptr().add(2).cast());
            let wu0 = _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_and_si128(a0, mask)),
                _mm_and_si128(_mm_srli_epi16::<4>(a0), mask),
            ));
            let wu1 = _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_and_si128(a1, mask)),
                _mm_and_si128(_mm_srli_epi16::<4>(a1), mask),
            ));
            let off = block * 32;
            for i in 0..N {
                let x0 = _mm256_loadu_si256(xs[i].q.as_ptr().add(off).cast());
                let xv = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(x0), _mm256_setzero_si256());
                let dx = xs[i].d[block];
                let p0 = _mm512_dpbusd_epi32(zero, wu0, xv);
                let p1 = _mm512_dpbusd_epi32(zero, wu1, xv);
                let s0 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw0 * dx)),
                    _mm256_setzero_ps(),
                );
                let s1 = _mm512_insertf32x8::<1>(
                    _mm512_castps256_ps512(_mm256_set1_ps(dw1 * dx)),
                    _mm256_setzero_ps(),
                );
                acc0[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p0), s0, acc0[i]);
                acc1[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p1), s1, acc1[i]);
                let bs = xs[i].bias_scaled[block];
                bias0[i] += dw0 * bs;
                bias1[i] += dw1 * bs;
            }
        }
        (
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc0[i]) - bias0[i] * 0.0625),
            std::array::from_fn(|i| _mm512_reduce_add_ps(acc1[i]) - bias1[i] * 0.0625),
        )
    }
}

#[cfg(target_feature = "avx512vnni")]
fn project_many_q4_dpbusd<const N: usize>(w: &[u8], xs: &[ActQ8], out: &mut [&mut [f32]; N]) {
    let stride = xs[0].q.len() / 32 * 18;
    let rows = w.len() / stride;
    let mut j = 0;
    if N <= 8 {
        while j + 1 < rows {
            let (r0, r1) = unsafe {
                q4_dpbusd_dot2::<N>(
                    &w[j * stride..(j + 1) * stride],
                    &w[(j + 1) * stride..(j + 2) * stride],
                    xs,
                )
            };
            for t in 0..N {
                out[t][j] = r0[t];
                out[t][j + 1] = r1[t];
            }
            j += 2;
        }
    }
    while j < rows {
        let r = unsafe { q4_dpbusd_dot::<N>(&w[j * stride..(j + 1) * stride], xs) };
        for t in 0..N {
            out[t][j] = r[t];
        }
        j += 1;
    }
}

fn project(w: &[u8], x: &[f32], out: &mut [f32]) {
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    );
    assert!(!x.is_empty() && x.len() % 32 == 0);
    let stride = x.len() / 32 * block_bytes();
    assert_eq!(w.len(), stride * out.len());
    if weight_format() == WeightFormat::Q4 {
        #[cfg(target_feature = "avx512vnni")]
        {
            if q4_stripe16_mat(out.len()) {
                with_acts_q8([x], |act| project_many_q4_stripe16(w, act, &mut [out]));
            } else if vnni_mode() == VnniMode::Q8 {
                with_acts_q8([x], |act| project_many_q4_dpbusd(w, act, &mut [out]));
            } else {
                with_acts_q16([x], |act| project_many_q4_vnni(w, act, &mut [out]));
            }
            return;
        }
        #[cfg(not(target_feature = "avx512vnni"))]
        {
            for (y, row) in out.iter_mut().zip(w.chunks_exact(stride)) {
                *y = unsafe { q4_dot_avx2(row, [x])[0] };
            }
            return;
        }
    }
    #[cfg(target_feature = "avx512vnni")]
    match vnni_mode() {
        VnniMode::Q16 => {
            with_acts_q16([x], |act| project_many_vnni_q16(w, act, &mut [out]));
            return;
        }
        VnniMode::Q8 => {
            with_acts_q8([x], |act| project_many_vnni_q8(w, act, &mut [out]));
            return;
        }
        VnniMode::Off => {}
    }
    for (y, row) in out.iter_mut().zip(w.chunks_exact(stride)) {
        #[cfg(target_feature = "avx512f")]
        {
            *y = unsafe { wide_dot(row, [x])[0] };
        }
        #[cfg(not(target_feature = "avx512f"))]
        {
            *y = unsafe { dot(row, x) };
        }
    }
}
pub fn rows(w: &[u8], x: &[f32]) -> Vec<f32> {
    assert!(!x.is_empty() && x.len() % 32 == 0);
    let stride = x.len() / 32 * block_bytes();
    assert_eq!(w.len() % stride, 0);
    let mut out = vec![0.; w.len() / stride];
    project(w, x, &mut out);
    out
}
pub fn mv(pool: &mut Pool, w: &[u8], x: &[f32]) -> Vec<f32> {
    mv_post(pool, w, x, |_, _| {})
}
#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}
impl SendMutPtr {
    #[inline]
    unsafe fn slice<'a>(self, start: usize, len: usize) -> &'a mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

pub fn mv_post(
    pool: &mut Pool,
    w: &[u8],
    x: &[f32],
    post: impl Fn(usize, &mut [f32]) + Sync,
) -> Vec<f32> {
    assert!(!x.is_empty() && x.len() % 32 == 0);
    let stride = x.len() / 32 * block_bytes();
    let count = w.len() / stride;
    assert_eq!(count * stride, w.len());
    if count < 128 {
        let mut out = rows(w, x);
        post(0, &mut out);
        return out;
    }
    let mut out = vec![0.; count];
    let _tune = super::adaptive::ProjectionTrial::begin(pool, w, x.len(), 1);
    let step = count.div_ceil(_tune.workers);
    let n_parts = count.div_ceil(step);
    let base_ptr = SendMutPtr(out.as_mut_ptr());
    #[cfg(target_feature = "avx512vnni")]
    if weight_format() == WeightFormat::Q4 {
        if q4_stripe16_mat(count) {
            let s16 = (count / 16).div_ceil(_tune.workers) * 16;
            let p16 = count.div_ceil(s16);
            with_acts_q8([x], |act| {
                pool.scope(p16, |i, _| {
                    let start = s16 * i;
                    let end = (start + s16).min(count);
                    let part = unsafe { base_ptr.slice(start, end - start) };
                    project_many_q4_stripe16(&w[start * stride..end * stride], act, &mut [part]);
                    post(start, part);
                });
            });
            return out;
        }
        if vnni_mode() == VnniMode::Q8 {
            with_acts_q8([x], |act| {
                pool.scope(n_parts, |i, _| {
                    let start = step * i;
                    let end = (start + step).min(count);
                    let part = unsafe { base_ptr.slice(start, end - start) };
                    project_many_q4_dpbusd(&w[start * stride..end * stride], act, &mut [part]);
                    post(start, part);
                });
            });
        } else {
            with_acts_q16([x], |act| {
                pool.scope(n_parts, |i, _| {
                    let start = step * i;
                    let end = (start + step).min(count);
                    let part = unsafe { base_ptr.slice(start, end - start) };
                    project_many_q4_vnni(&w[start * stride..end * stride], act, &mut [part]);
                    post(start, part);
                });
            });
        }
        return out;
    }
    #[cfg(target_feature = "avx512vnni")]
    match vnni_mode() {
        VnniMode::Q16 => {
            with_acts_q16([x], |act| {
                pool.scope(n_parts, |i, _| {
                    let start = step * i;
                    let end = (start + step).min(count);
                    let part = unsafe { base_ptr.slice(start, end - start) };
                    project_many_vnni_q16(&w[start * stride..end * stride], act, &mut [part]);
                    post(start, part);
                });
            });
            return out;
        }
        VnniMode::Q8 => {
            with_acts_q8([x], |act| {
                pool.scope(n_parts, |i, _| {
                    let start = step * i;
                    let end = (start + step).min(count);
                    let part = unsafe { base_ptr.slice(start, end - start) };
                    project_many_vnni_q8(&w[start * stride..end * stride], act, &mut [part]);
                    post(start, part);
                });
            });
            return out;
        }
        VnniMode::Off => {}
    }
    pool.scope(n_parts, |i, _| {
        let start = step * i;
        let end = (start + step).min(count);
        let part = unsafe { base_ptr.slice(start, end - start) };
        project(&w[start * stride..end * stride], x, part);
        post(start, part);
    });
    out
}

// Two positions, independent accumulators, identical reduction order.
pub fn pair(pool: &mut Pool, w: &[u8], x: [&[f32]; 2]) -> [Vec<f32>; 2] {
    pair_post(pool, w, x, |_, _, _| {})
}
pub fn pair_post(
    pool: &mut Pool,
    w: &[u8],
    x: [&[f32]; 2],
    post: impl Fn(usize, usize, &mut [f32]) + Sync,
) -> [Vec<f32>; 2] {
    batch_post(pool, w, x, post)
}
fn project_many<const N: usize>(w: &[u8], x: [&[f32]; N], out: &mut [&mut [f32]; N]) {
    if weight_format() == WeightFormat::Q4 {
        #[cfg(target_feature = "avx512vnni")]
        {
            if q4_stripe16_mat(out[0].len()) {
                with_acts_q8(x, |acts| project_many_q4_stripe16(w, acts, out));
            } else if vnni_mode() == VnniMode::Q8 {
                with_acts_q8(x, |acts| project_many_q4_dpbusd(w, acts, out));
            } else {
                with_acts_q16(x, |acts| project_many_q4_vnni(w, acts, out));
            }
            return;
        }
        #[cfg(not(target_feature = "avx512vnni"))]
        {
            let stride = x[0].len() / 32 * 18;
            for (j, row) in w.chunks_exact(stride).enumerate() {
                let result = unsafe { q4_dot_avx2(row, x) };
                for t in 0..N {
                    out[t][j] = result[t];
                }
            }
            return;
        }
    }
    #[cfg(target_feature = "avx512vnni")]
    match vnni_mode() {
        VnniMode::Q16 => {
            with_acts_q16(x, |acts| project_many_vnni_q16(w, acts, out));
            return;
        }
        VnniMode::Q8 => {
            with_acts_q8(x, |acts| project_many_vnni_q8(w, acts, out));
            return;
        }
        VnniMode::Off => {}
    }
    let stride = x[0].len() / 32 * 34;
    for (j, row) in w.chunks_exact(stride).enumerate() {
        #[cfg(target_feature = "avx512f")]
        let result = unsafe { wide_dot(row, x) };
        #[cfg(not(target_feature = "avx512f"))]
        let result = x.map(|input| unsafe { dot(row, input) });
        for t in 0..N {
            out[t][j] = result[t];
        }
    }
}
// Small full-Q8 expert batches only. Keep the pair kernel for wider batches.
#[cfg(target_feature = "avx512vnni")]
pub(super) fn expert_quad<const N: usize>(w: &[u8], x: [&[f32]; N]) -> [Vec<f32>; N] {
    assert!((1..=2).contains(&N) && weight_format() == WeightFormat::Q8 && vnni_mode() == VnniMode::Q16);
    let stride = x[0].len() / 32 * 34;
    let mut out: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.; w.len() / stride]);
    with_acts_q16(x, |acts| project_quad(w, acts, &mut out.each_mut().map(Vec::as_mut_slice)));
    out
}

pub(super) fn local_batch<const N: usize>(w: &[u8], x: [&[f32]; N]) -> [Vec<f32>; N] {
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    );
    assert!(
        N > 0
            && x.iter().all(|v| v.len() == x[0].len())
            && !x[0].is_empty()
            && x[0].len() % 32 == 0
    );
    let stride = x[0].len() / 32 * block_bytes();
    assert_eq!(w.len() % stride, 0);
    let mut out: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.; w.len() / stride]);
    project_many(w, x, &mut out.each_mut().map(Vec::as_mut_slice));
    out
}
pub fn batch_post<const N: usize>(
    pool: &mut Pool,
    w: &[u8],
    x: [&[f32]; N],
    post: impl Fn(usize, usize, &mut [f32]) + Sync,
) -> [Vec<f32>; N] {
    assert!(
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("fma")
    );
    assert!(N > 0 && x.iter().all(|v| v.len() == x[0].len()));
    assert!(!x[0].is_empty() && x[0].len() % 32 == 0);
    let stride = x[0].len() / 32 * block_bytes();
    let count = w.len() / stride;
    assert_eq!(count * stride, w.len());
    if count < 128 {
        return std::array::from_fn(|i| {
            let mut out = rows(w, x[i]);
            post(i, 0, &mut out);
            out
        });
    }
    let mut out: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.; count]);
    let tune = super::adaptive::ProjectionTrial::begin(pool, w, x[0].len(), N);
    let step = count.div_ceil(tune.workers);
    let n_parts = count.div_ceil(step);
    let ptrs: [SendMutPtr; N] = std::array::from_fn(|t| SendMutPtr(out[t].as_mut_ptr()));
    #[cfg(target_feature = "avx512vnni")]
    if weight_format() == WeightFormat::Q4 {
        if q4_stripe16_mat(count) {
            let s16 = (count / 16).div_ceil(tune.workers) * 16;
            let p16 = count.div_ceil(s16);
            with_acts_q8(x, |acts| {
                pool.scope(p16, |i, _| {
                    let start = i * s16;
                    let end = (start + s16).min(count);
                    let mut part: [&mut [f32]; N] =
                        std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
                    project_many_q4_stripe16(&w[start * stride..end * stride], acts, &mut part);
                    for (t, chunk) in part.iter_mut().enumerate() {
                        post(t, start, chunk);
                    }
                });
            });
            return out;
        }
        if vnni_mode() == VnniMode::Q8 {
            with_acts_q8(x, |acts| {
                pool.scope(n_parts, |i, _| {
                    let start = i * step;
                    let end = (start + step).min(count);
                    let mut part: [&mut [f32]; N] =
                        std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
                    project_many_q4_dpbusd(&w[start * stride..end * stride], acts, &mut part);
                    for (t, chunk) in part.iter_mut().enumerate() {
                        post(t, start, chunk);
                    }
                });
            });
        } else {
            with_acts_q16(x, |acts| {
                pool.scope(n_parts, |i, _| {
                    let start = i * step;
                    let end = (start + step).min(count);
                    let mut part: [&mut [f32]; N] =
                        std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
                    project_many_q4_vnni(&w[start * stride..end * stride], acts, &mut part);
                    for (t, chunk) in part.iter_mut().enumerate() {
                        post(t, start, chunk);
                    }
                });
            });
        }
        return out;
    }
    #[cfg(target_feature = "avx512vnni")]
    match vnni_mode() {
        VnniMode::Q16 => {
            with_acts_q16(x, |acts| {
                pool.scope(n_parts, |i, _| {
                    let start = i * step;
                    let end = (start + step).min(count);
                    let mut part: [&mut [f32]; N] =
                        std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
                    project_many_vnni_q16(&w[start * stride..end * stride], acts, &mut part);
                    for (t, chunk) in part.iter_mut().enumerate() {
                        post(t, start, chunk);
                    }
                });
            });
            return out;
        }
        VnniMode::Q8 => {
            with_acts_q8(x, |acts| {
                pool.scope(n_parts, |i, _| {
                    let start = i * step;
                    let end = (start + step).min(count);
                    let mut part: [&mut [f32]; N] =
                        std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
                    project_many_vnni_q8(&w[start * stride..end * stride], acts, &mut part);
                    for (t, chunk) in part.iter_mut().enumerate() {
                        post(t, start, chunk);
                    }
                });
            });
            return out;
        }
        VnniMode::Off => {}
    }
    pool.scope(n_parts, |i, _| {
        let start = i * step;
        let end = (start + step).min(count);
        let mut part: [&mut [f32]; N] =
            std::array::from_fn(|t| unsafe { ptrs[t].slice(start, end - start) });
        project_many(&w[start * stride..end * stride], x, &mut part);
        for (t, chunk) in part.iter_mut().enumerate() {
            post(t, start, chunk);
        }
    });
    out
}

/// Fused multi-matrix projection sharing the same input `x` in a single thread-pool barrier.
pub fn batch_fused<const N: usize, const M: usize>(
    pool: &mut Pool,
    ws: [&[u8]; M],
    x: [&[f32]; N],
    linear_input: bool,
) -> [[Vec<f32>; N]; M] {
    assert!(N > 0 && M > 0 && x.iter().all(|v| v.len() == x[0].len()));
    assert!(!x[0].is_empty() && x[0].len() % 32 == 0);
    let stride = x[0].len() / 32 * block_bytes();
    let counts: [usize; M] = ws.map(|w| {
        assert_eq!(w.len() % stride, 0);
        w.len() / stride
    });
    let total: usize = counts.iter().sum();
    let mut outs: [[Vec<f32>; N]; M] =
        std::array::from_fn(|m| std::array::from_fn(|_| vec![0.; counts[m]]));
    let workers = pool.threads().min(total.max(1));
    let step = total.div_ceil(workers);
    let n_parts = total.div_ceil(step);
    let ptrs: [[SendMutPtr; N]; M] =
        std::array::from_fn(|m| std::array::from_fn(|t| SendMutPtr(outs[m][t].as_mut_ptr())));
    let mut offsets = [0usize; M];
    let mut acc_off = 0usize;
    for m in 0..M {
        offsets[m] = acc_off;
        acc_off += counts[m];
    }
    let run_slice = |m: usize, s: usize, e: usize, run: &dyn Fn(&[u8], &mut [&mut [f32]; N])| {
        let mut part: [&mut [f32]; N] =
            std::array::from_fn(|t| unsafe { ptrs[m][t].slice(s, e - s) });
        run(&ws[m][s * stride..e * stride], &mut part);
    };
    let mut dispatch = |run: &(dyn Fn(&[u8], &mut [&mut [f32]; N]) + Sync)| {
        pool.scope(n_parts, |i, _| {
            let g_start = i * step;
            let g_end = (g_start + step).min(total);
            for m in 0..M {
                let m_start = offsets[m];
                let m_end = m_start + counts[m];
                let lo = g_start.max(m_start);
                let hi = g_end.min(m_end);
                if lo < hi {
                    run_slice(m, lo - m_start, hi - m_start, run);
                }
            }
        });
    };
    #[cfg(target_feature = "avx512vnni")]
    if weight_format() == WeightFormat::Q4 {
        if q4_stripe16_enabled() {
            let units: [usize; M] =
                counts.map(|c| if c >= 16 && c % 16 == 0 { c / 16 } else { 1 });
            let total_units: usize = units.iter().sum();
            let u_workers = pool.threads().min(total_units.max(1));
            let u_step = total_units.div_ceil(u_workers);
            let u_parts = total_units.div_ceil(u_step);
            let mut u_off = [0usize; M];
            let mut u_acc = 0usize;
            for m in 0..M {
                u_off[m] = u_acc;
                u_acc += units[m];
            }
            with_acts_q8(x, |acts| {
                pool.scope(u_parts, |i, _| {
                    let g0 = i * u_step;
                    let g1 = (g0 + u_step).min(total_units);
                    for m in 0..M {
                        let lo = g0.max(u_off[m]);
                        let hi = g1.min(u_off[m] + units[m]);
                        if lo < hi {
                            if counts[m] >= 16 && counts[m] % 16 == 0 {
                                let s = (lo - u_off[m]) * 16;
                                let e = (hi - u_off[m]) * 16;
                                let mut part: [&mut [f32]; N] =
                                    std::array::from_fn(|t| unsafe { ptrs[m][t].slice(s, e - s) });
                                project_many_q4_stripe16(
                                    &ws[m][s * stride..e * stride],
                                    acts,
                                    &mut part,
                                );
                            } else {
                                let mut part: [&mut [f32]; N] = std::array::from_fn(|t| unsafe {
                                    ptrs[m][t].slice(0, counts[m])
                                });
                                project_many_q4_dpbusd(ws[m], acts, &mut part);
                            }
                        }
                    }
                });
            });
            return outs;
        }
        if vnni_mode() == VnniMode::Q8 {
            with_acts_q8(x, |acts| {
                dispatch(&|w, out| project_many_q4_dpbusd(w, acts, out));
            });
        } else {
            with_acts_q16(x, |acts| {
                dispatch(&|w, out| project_many_q4_vnni(w, acts, out));
            });
        }
        return outs;
    }
    #[cfg(target_feature = "avx512vnni")]
    match vnni_mode() {
        VnniMode::Q16 => {
            with_acts_q16(x, |acts| {
                static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if linear_input && N <= 5 && *ENABLED.get_or_init(||
                    std::env::var("AIOS_LAB_LINEAR_QUAD").as_deref() == Ok("1"))
                {
                    dispatch(&|w, out| project_quad(w, acts, out));
                    QUAD_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    dispatch(&|w, out| project_many_vnni_q16(w, acts, out));
                }
            });
            return outs;
        }
        VnniMode::Q8 => {
            with_acts_q8(x, |acts| {
                dispatch(&|w, out| project_many_vnni_q8(w, acts, out));
            });
            return outs;
        }
        VnniMode::Off => {}
    }
    dispatch(&|w, out| project_many(w, x, out));
    outs
}

pub fn benchmark(dir: &std::path::Path) {
    let mut pool = Pool::new(8).unwrap();
    println!(
        "threads={} wide={}",
        pool.threads(),
        cfg!(target_feature = "avx512f")
    );
    for (name, width, files) in [
        (
            "qkv",
            2048,
            (0..12)
                .filter(|i| i % 4 != 3)
                .map(|i| format!("layers.{i}.linear_attn.in_proj_qkv.weight"))
                .collect::<Vec<_>>(),
        ),
        ("head", 2048, vec!["lm_head.weight".into()]),
        (
            "mix",
            8192,
            (0..40)
                .map(|i| format!("layers.{i}.mlp_hyper_connection.input_mix_weight_down.weight"))
                .collect(),
        ),
    ] {
        let ws: Vec<_> = files
            .iter()
            .map(|f| std::fs::read(dir.join(f)).unwrap())
            .collect();
        let inputs: [Vec<_>; 2] = std::array::from_fn(|i| {
            (0..width)
                .map(|j| (j as f32 * 0.013 + i as f32).cos())
                .collect()
        });
        let xs = inputs.each_ref().map(Vec::as_slice);
        let mut run = |shared| {
            let start = std::time::Instant::now();
            let results: Vec<_> = ws
                .iter()
                .map(|w| {
                    if shared {
                        pair(&mut pool, w, xs)
                    } else {
                        xs.map(|x| mv(&mut pool, w, x))
                    }
                })
                .collect();
            (start.elapsed().as_secs_f64() * 1000., results)
        };
        for r in 0..13 {
            let (t1, one) = run(r % 2 == 1);
            let (t2, two) = run(r % 2 == 0);
            let mut checked = 0;
            for (a, b) in one
                .iter()
                .flatten()
                .flatten()
                .zip(two.iter().flatten().flatten())
            {
                assert_eq!(a.to_bits(), b.to_bits());
                checked += 1;
            }
            let (serial, shared) = if r % 2 == 1 { (t2, t1) } else { (t1, t2) };
            println!(
                "matrix={name} round={r} serial_ms={serial:.5} shared_ms={shared:.5} checked={checked}"
            );
        }
    }
}
/// Repack row-major Q4_0 weights (`rows % 16 == 0`, `cols % 32 == 0`) in-place into
/// 16-row-interleaved Stripe16Q4 layout (identical byte length: 288 B per 16x32 tile).
pub fn repack_q4_16row_in_place(buf: &mut [u8], cols: usize) {
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    let stride = blocks * 18;
    let group_bytes = blocks * 288;
    assert_eq!(buf.len() % group_bytes, 0);
    let mut tmp = vec![0u8; group_bytes];
    for group in buf.chunks_exact_mut(group_bytes) {
        tmp.fill(0);
        for b in 0..blocks {
            let dst = &mut tmp[b * 288..(b + 1) * 288];
            for lane in 0..16 {
                let blk = &group[lane * stride + b * 18..][..18];
                dst[lane * 2] = blk[0];
                dst[lane * 2 + 1] = blk[1];
                let mut u = [0u8; 32];
                for i in 0..16 {
                    u[i] = blk[2 + i] & 0x0f;
                    u[i + 16] = blk[2 + i] >> 4;
                }
                let hi_shift = if lane >= 8 { 4 } else { 0 };
                let r_off = (lane & 7) * 4;
                for k in 0..8 {
                    let nib = &mut dst[32 + k * 32..64 + k * 32];
                    for c in 0..4 {
                        nib[r_off + c] |= u[k * 4 + c] << hi_shift;
                    }
                }
            }
        }
        group.copy_from_slice(&tmp);
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
fn project_many_q4_stripe16<const N: usize>(w: &[u8], xs: &[ActQ8], out: &mut [&mut [f32]; N]) {
    let blocks = xs[0].d.len();
    let group_bytes = blocks * 288;
    let rows = out[0].len();
    debug_assert_eq!(rows % 16, 0);
    debug_assert_eq!(w.len(), (rows / 16) * group_bytes);
    for (g, group) in w.chunks_exact(group_bytes).enumerate() {
        unsafe {
            q4_16row_dot_bytes(group, blocks, xs, out, g * 16);
        }
    }
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_16row_dot_bytes<const N: usize>(
    group: &[u8],
    blocks: usize,
    xs: &[ActQ8],
    out: &mut [&mut [f32]; N],
    row_off: usize,
) {
    unsafe {
        let mask = _mm256_set1_epi8(0x0f);
        let mut total = [_mm512_setzero_ps(); N];
        let base = group.as_ptr();
        for b in 0..blocks {
            let st_ptr = base.add(b * 288);
            let mut acc = [_mm512_setzero_si512(); N];
            let x_base = b * 32;
            for k in 0..8 {
                let raw = _mm256_loadu_si256(st_ptr.add(32 + k * 32).cast());
                let lo = _mm256_and_si256(raw, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
                let w_u8 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                let off = x_base + k * 4;
                for i in 0..N {
                    let q4 = (xs[i].q.as_ptr().add(off) as *const i32).read_unaligned();
                    acc[i] = _mm512_dpbusd_epi32(acc[i], w_u8, _mm512_set1_epi32(q4));
                }
            }
            let sw = _mm512_cvtph_ps(_mm256_loadu_si256(st_ptr.cast()));
            for i in 0..N {
                let dx = *xs[i].d.get_unchecked(b);
                let bias = *xs[i].bias_scaled.get_unchecked(b) * 0.0625;
                let prod = _mm512_mul_ps(_mm512_cvtepi32_ps(acc[i]), _mm512_set1_ps(dx));
                let corrected = _mm512_sub_ps(prod, _mm512_set1_ps(bias));
                total[i] = _mm512_fmadd_ps(corrected, sw, total[i]);
            }
        }
        for i in 0..N {
            _mm512_storeu_ps(out[i].as_mut_ptr().add(row_off), total[i]);
        }
    }
}

#[cfg(target_feature = "avx512vnni")]
#[repr(C, align(32))]
struct Stripe16Q4 {
    scale: [u16; 16],
    nibbles: [[u8; 32]; 8],
}

#[cfg(target_feature = "avx512vnni")]
fn repack_q4_16row(raw: &[u8], cols: usize) -> Vec<Stripe16Q4> {
    assert_eq!(cols % 32, 0);
    let blocks = cols / 32;
    let stride = blocks * 18;
    let rows = raw.len() / stride;
    assert_eq!(rows * stride, raw.len());
    let groups = rows.div_ceil(16);
    let mut out = Vec::with_capacity(groups * blocks);
    for g in 0..groups {
        for b in 0..blocks {
            let mut st = Stripe16Q4 {
                scale: [0; 16],
                nibbles: [[0; 32]; 8],
            };
            for lane in 0..16 {
                let r = g * 16 + lane;
                if r >= rows {
                    break;
                }
                let blk = &raw[r * stride + b * 18..][..18];
                st.scale[lane] = u16::from_le_bytes([blk[0], blk[1]]);
                let mut u = [0u8; 32];
                for i in 0..16 {
                    u[i] = blk[2 + i] & 0x0f;
                    u[i + 16] = blk[2 + i] >> 4;
                }
                let hi_shift = if lane >= 8 { 4 } else { 0 };
                let r_off = (lane & 7) * 4;
                for k in 0..8 {
                    for c in 0..4 {
                        st.nibbles[k][r_off + c] |= u[k * 4 + c] << hi_shift;
                    }
                }
            }
            out.push(st);
        }
    }
    out
}

#[cfg(target_feature = "avx512vnni")]
#[inline]
unsafe fn q4_16row_dot<const N: usize>(
    stripes: &[Stripe16Q4],
    xs: &[ActQ8],
    out: &mut [&mut [f32]; N],
    row_off: usize,
) {
    unsafe {
        let mask = _mm256_set1_epi8(0x0f);
        let mut total = [_mm512_setzero_ps(); N];
        for (b, st) in stripes.iter().enumerate() {
            let mut acc = [_mm512_setzero_si512(); N];
            let x_base = b * 32;
            for k in 0..8 {
                let raw = _mm256_loadu_si256(st.nibbles[k].as_ptr().cast());
                let lo = _mm256_and_si256(raw, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask);
                let w_u8 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi);
                let off = x_base + k * 4;
                for i in 0..N {
                    let q4 = (xs[i].q.as_ptr().add(off) as *const i32).read_unaligned();
                    acc[i] = _mm512_dpbusd_epi32(acc[i], w_u8, _mm512_set1_epi32(q4));
                }
            }
            let sw = _mm512_cvtph_ps(_mm256_loadu_si256(st.scale.as_ptr().cast()));
            for i in 0..N {
                let dx = *xs[i].d.get_unchecked(b);
                let bias = *xs[i].bias_scaled.get_unchecked(b) * 0.0625;
                let prod = _mm512_mul_ps(_mm512_cvtepi32_ps(acc[i]), _mm512_set1_ps(dx));
                let corrected = _mm512_sub_ps(prod, _mm512_set1_ps(bias));
                total[i] = _mm512_fmadd_ps(corrected, sw, total[i]);
            }
        }
        let rem = out[0].len() - row_off;
        if rem >= 16 {
            for i in 0..N {
                _mm512_storeu_ps(out[i].as_mut_ptr().add(row_off), total[i]);
            }
        } else {
            let mut tmp = [0f32; 16];
            for i in 0..N {
                _mm512_storeu_ps(tmp.as_mut_ptr(), total[i]);
                out[i][row_off..row_off + rem].copy_from_slice(&tmp[..rem]);
            }
        }
    }
}

pub fn q4_16row_benchmark(dir: &std::path::Path) {
    #[cfg(not(target_feature = "avx512vnni"))]
    {
        let _ = dir;
        println!("compiled without avx512vnni");
        return;
    }
    #[cfg(target_feature = "avx512vnni")]
    {
        let mut pool = Pool::new(8).unwrap();
        let head = std::fs::read(dir.join("lm_head.weight")).unwrap();
        let qkv = std::fs::read(dir.join("layers.0.linear_attn.in_proj_qkv.weight")).unwrap();
        let exp_gate = {
            let mut f = std::fs::File::open(dir.join("layers.0.mlp.experts.gate_up_proj")).unwrap();
            let mut buf = vec![0u8; 1024 * (2048 / 32 * 18)];
            std::io::Read::read_exact(&mut f, &mut buf).unwrap();
            buf
        };
        let exp_down = {
            let mut f = std::fs::File::open(dir.join("layers.0.mlp.experts.down_proj")).unwrap();
            let mut buf = vec![0u8; 2048 * (512 / 32 * 18)];
            std::io::Read::read_exact(&mut f, &mut buf).unwrap();
            buf
        };
        macro_rules! bench {
            ($name:expr, $raw:expr, $cols:expr, $threaded:expr, $n:literal, $iters:expr) => {{
                let stripes = repack_q4_16row($raw, $cols);
                let blocks = $cols / 32;
                let rows = $raw.len() / (blocks * 18);
                let groups = rows.div_ceil(16);
                let inputs: [Vec<f32>; $n] = std::array::from_fn(|i| {
                    (0..$cols)
                        .map(|j| ((j as f32 * 0.017 + i as f32 * 0.37).sin()) * 0.75)
                        .collect()
                });
                let xs: [&[f32]; $n] = inputs.each_ref().map(Vec::as_slice);
                let run_old = |pool: &mut Pool| -> [Vec<f32>; $n] {
                    set_weight_format(WeightFormat::Q4);
                    if $threaded {
                        batch_post(pool, $raw, xs, |_, _, _| {})
                    } else {
                        local_batch($raw, xs)
                    }
                };
                let run_16 = |pool: &mut Pool| -> [Vec<f32>; $n] {
                    let mut out: [Vec<f32>; $n] = std::array::from_fn(|_| vec![0.; rows]);
                    let ptrs: [SendMutPtr; $n] =
                        std::array::from_fn(|t| SendMutPtr(out[t].as_mut_ptr()));
                    with_acts_q8(xs, |acts| {
                        if $threaded {
                            let step = groups.div_ceil(8);
                            let parts = groups.div_ceil(step);
                            pool.scope(parts, |tid, _| {
                                let g0 = tid * step;
                                let g1 = (g0 + step).min(groups);
                                let mut sl: [&mut [f32]; $n] =
                                    std::array::from_fn(|t| unsafe { ptrs[t].slice(0, rows) });
                                for g in g0..g1 {
                                    unsafe {
                                        q4_16row_dot(
                                            &stripes[g * blocks..(g + 1) * blocks],
                                            acts,
                                            &mut sl,
                                            g * 16,
                                        );
                                    }
                                }
                            });
                        } else {
                            let mut sl: [&mut [f32]; $n] = out.each_mut().map(Vec::as_mut_slice);
                            for g in 0..groups {
                                unsafe {
                                    q4_16row_dot(
                                        &stripes[g * blocks..(g + 1) * blocks],
                                        acts,
                                        &mut sl,
                                        g * 16,
                                    );
                                }
                            }
                        }
                    });
                    out
                };
                let r_old = run_old(&mut pool);
                let r_16 = run_16(&mut pool);
                let (mut num, mut den) = (0f64, 0f64);
                for t in 0..$n {
                    for (&a, &b) in r_old[t].iter().zip(&r_16[t]) {
                        let d = (a - b) as f64;
                        num += d * d;
                        den += (a as f64) * (a as f64);
                    }
                }
                let l2 = (num / den.max(1e-30)).sqrt();
                let (mut t_old, mut t_16) = (0f64, 0f64);
                for _ in 0..$iters {
                    let s = std::time::Instant::now();
                    std::hint::black_box(run_old(&mut pool));
                    t_old += s.elapsed().as_secs_f64() * 1000.;
                    let s = std::time::Instant::now();
                    std::hint::black_box(run_16(&mut pool));
                    t_16 += s.elapsed().as_secs_f64() * 1000.;
                }
                let (mo, m16) = (t_old / $iters as f64, t_16 / $iters as f64);
                println!(
                    "mat={:<8} N={:<2} old_q4={:6.3}ms row16={:6.3}ms ({:+.1}%) l2={:.2e}",
                    $name,
                    $n,
                    mo,
                    m16,
                    (mo / m16 - 1.0) * 100.0,
                    l2
                );
            }};
        }
        for (name, w, cols, threaded, iters) in [
            ("exp_gate", &exp_gate, 2048usize, false, 60usize),
            ("exp_down", &exp_down, 512usize, false, 80usize),
            ("qkv", &qkv, 2048usize, true, 40usize),
            ("lm_head", &head, 2048usize, true, 6usize),
        ] {
            bench!(name, w, cols, threaded, 1, iters);
            bench!(name, w, cols, threaded, 2, iters);
            bench!(name, w, cols, threaded, 4, iters);
            bench!(name, w, cols, threaded, 8, iters);
        }
    }
}

pub fn vnni_benchmark(dir: &std::path::Path) {
    #[allow(unused_mut)]
    let mut pool = Pool::new(8).unwrap();
    println!(
        "threads={} avx512f={} avx512vnni={}",
        pool.threads(),
        cfg!(target_feature = "avx512f"),
        cfg!(target_feature = "avx512vnni")
    );
    #[cfg(not(target_feature = "avx512vnni"))]
    {
        let _ = dir;
        println!("compiled without target_feature=avx512vnni");
        return;
    }
    #[cfg(target_feature = "avx512vnni")]
    {
        let head = std::fs::read(dir.join("lm_head.weight")).unwrap();
        let qkv = std::fs::read(dir.join("layers.0.linear_attn.in_proj_qkv.weight")).unwrap();
        let exp_gate = {
            let mut f = std::fs::File::open(dir.join("layers.0.mlp.experts.gate_up_proj")).unwrap();
            let mut buf = vec![0u8; 1024 * (2048 / 32 * 34)];
            std::io::Read::read_exact(&mut f, &mut buf).unwrap();
            buf
        };
        let exp_down = {
            let mut f = std::fs::File::open(dir.join("layers.0.mlp.experts.down_proj")).unwrap();
            let mut buf = vec![0u8; 2048 * (512 / 32 * 34)];
            std::io::Read::read_exact(&mut f, &mut buf).unwrap();
            buf
        };

        macro_rules! bench_n {
            ($name:expr, $w:expr, $cols:expr, $threaded:expr, $n:literal, $iters:expr) => {{
                let inputs: [Vec<f32>; $n] = std::array::from_fn(|i| {
                    (0..$cols)
                        .map(|j| ((j as f32 * 0.017 + i as f32 * 0.37).sin()) * 0.75)
                        .collect()
                });
                let xs: [&[f32]; $n] = inputs.each_ref().map(Vec::as_slice);
                let stride = $cols / 32 * 34;
                let rows = $w.len() / stride;

                let run_fp32 = |pool: &mut Pool| -> [Vec<f32>; $n] {
                    let mut out: [Vec<f32>; $n] = std::array::from_fn(|_| vec![0.; rows]);
                    if $threaded {
                        let step = rows.div_ceil(8);
                        let mut chunks = out.each_mut().map(|v| v.chunks_mut(step));
                        let parts: Vec<_> = (0..rows.div_ceil(step))
                            .map(|_| Mutex::new(chunks.each_mut().map(|c| c.next().unwrap())))
                            .collect();
                        pool.scope(parts.len(), |i, _| {
                            let mut part = parts[i].lock().unwrap();
                            let start = i * step;
                            let w_slice = &$w[start * stride..(start + step).min(rows) * stride];
                            for (j, row) in w_slice.chunks_exact(stride).enumerate() {
                                let r = unsafe { wide_dot(row, xs) };
                                for t in 0..$n {
                                    part[t][j] = r[t];
                                }
                            }
                        });
                    } else {
                        for (j, row) in $w.chunks_exact(stride).enumerate() {
                            let r = unsafe { wide_dot(row, xs) };
                            for t in 0..$n {
                                out[t][j] = r[t];
                            }
                        }
                    }
                    out
                };

                let run_q16 = |pool: &mut Pool| -> [Vec<f32>; $n] {
                    let acts = xs.map(ActQ16::quantize);
                    let mut out: [Vec<f32>; $n] = std::array::from_fn(|_| vec![0.; rows]);
                    if $threaded {
                        let step = rows.div_ceil(8);
                        let mut chunks = out.each_mut().map(|v| v.chunks_mut(step));
                        let parts: Vec<_> = (0..rows.div_ceil(step))
                            .map(|_| Mutex::new(chunks.each_mut().map(|c| c.next().unwrap())))
                            .collect();
                        pool.scope(parts.len(), |i, _| {
                            let mut part = parts[i].lock().unwrap();
                            let start = i * step;
                            project_many_vnni_q16(
                                &$w[start * stride..(start + step).min(rows) * stride],
                                &acts,
                                &mut *part,
                            );
                        });
                    } else {
                        project_many_vnni_q16($w, &acts, &mut out.each_mut().map(Vec::as_mut_slice));
                    }
                    out
                };

                let run_q8 = |pool: &mut Pool| -> [Vec<f32>; $n] {
                    let acts = xs.map(ActQ8::quantize);
                    let mut out: [Vec<f32>; $n] = std::array::from_fn(|_| vec![0.; rows]);
                    if $threaded {
                        let step = rows.div_ceil(8);
                        let mut chunks = out.each_mut().map(|v| v.chunks_mut(step));
                        let parts: Vec<_> = (0..rows.div_ceil(step))
                            .map(|_| Mutex::new(chunks.each_mut().map(|c| c.next().unwrap())))
                            .collect();
                        pool.scope(parts.len(), |i, _| {
                            let mut part = parts[i].lock().unwrap();
                            let start = i * step;
                            project_many_vnni_q8(
                                &$w[start * stride..(start + step).min(rows) * stride],
                                &acts,
                                &mut *part,
                            );
                        });
                    } else {
                        project_many_vnni_q8($w, &acts, &mut out.each_mut().map(Vec::as_mut_slice));
                    }
                    out
                };

                // Warmup and accuracy check
                let ref_out = run_fp32(&mut pool);
                let q16_out = run_q16(&mut pool);
                let q8_out = run_q8(&mut pool);
                let rel_l2 = |a: &[Vec<f32>; $n], b: &[Vec<f32>; $n]| -> f64 {
                    let mut num = 0f64;
                    let mut den = 0f64;
                    for t in 0..$n {
                        for (&x, &y) in a[t].iter().zip(&b[t]) {
                            let d = (x - y) as f64;
                            num += d * d;
                            den += (x as f64) * (x as f64);
                        }
                    }
                    (num / den.max(1e-30)).sqrt()
                };
                let err_q16 = rel_l2(&ref_out, &q16_out);
                let err_q8 = rel_l2(&ref_out, &q8_out);

                let mut t_fp = 0f64;
                let mut t_16 = 0f64;
                let mut t_8 = 0f64;
                for _ in 0..$iters {
                    let s = std::time::Instant::now();
                    std::hint::black_box(run_fp32(&mut pool));
                    t_fp += s.elapsed().as_secs_f64() * 1000.;
                    let s = std::time::Instant::now();
                    std::hint::black_box(run_q16(&mut pool));
                    t_16 += s.elapsed().as_secs_f64() * 1000.;
                    let s = std::time::Instant::now();
                    std::hint::black_box(run_q8(&mut pool));
                    t_8 += s.elapsed().as_secs_f64() * 1000.;
                }
                let (m_fp, m_16, m_8) = (t_fp / $iters as f64, t_16 / $iters as f64, t_8 / $iters as f64);
                println!(
                    "mat={:<8} N={:<2} fp32={:7.3}ms q16={:7.3}ms ({:+.1}%) q8={:7.3}ms ({:+.1}%) l2_q16={:.2e} l2_q8={:.2e}",
                    $name,
                    $n,
                    m_fp,
                    m_16,
                    (m_fp / m_16 - 1.0) * 100.0,
                    m_8,
                    (m_fp / m_8 - 1.0) * 100.0,
                    err_q16,
                    err_q8
                );
            }};
        }

        for (name, w, cols, threaded, iters) in [
            ("exp_gate", &exp_gate, 2048usize, false, 40usize),
            ("exp_down", &exp_down, 512usize, false, 60usize),
            ("qkv", &qkv, 2048usize, true, 30usize),
            ("lm_head", &head, 2048usize, true, 4usize),
        ] {
            bench_n!(name, w, cols, threaded, 1, iters);
            bench_n!(name, w, cols, threaded, 2, iters);
            bench_n!(name, w, cols, threaded, 4, iters);
            bench_n!(name, w, cols, threaded, 8, iters);
            bench_n!(name, w, cols, threaded, 16, iters);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::gguf::{GgmlType, dequantize_row};

    #[test]
    fn block_layout_zero_scale_and_signed_extremes() {
        if !is_x86_feature_detected!("f16c") {
            return;
        }
        let mut src = [0; 128];
        for (i, x) in [127f32, -127., 0.5, -0.5].into_iter().enumerate() {
            src[64 + i * 2..66 + i * 2]
                .copy_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut out = [0xff; 68];
        pack(&src, &mut out);
        assert_eq!(out[..34], [0; 34]);
        assert_eq!(out[34..40], [0, 0x3c, 127, 129, 1, 255]);
    }

    #[test]
    fn projections_agree_with_independent_gguf_unpack() {
        if !(is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma"))
        {
            return;
        }
        let mut pool = Pool::new(3).unwrap();
        for cols in [256, 512, 2048] {
            let src: Vec<u8> = (0..cols * 131)
                .flat_map(|i| {
                    let v = ((i * 79 % 257) as f32 - 128.) * ((i / 32 % 9 + 1) as f32 / 1024.);
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            let mut w = vec![0; src.len() / 64 * 34];
            pack(&src, &mut w);
            let x: Vec<_> = (0..cols).map(|i| (i as f32 * 0.012).cos()).collect();
            let result = mv(&mut pool, &w, &x);
            assert_eq!(result.len(), 131);
            let z: Vec<_> = x.iter().rev().copied().collect();
            let both = pair(&mut pool, &w, [&x, &z]);
            assert_eq!(local_batch(&w, [&x, &z]), both);
            for (i, row) in local_batch(&w, [&x, &z, &x, &z, &x]).iter().enumerate() {
                assert_eq!(row, &both[i % 2]);
            }
            let triple = batch_post(&mut pool, &w, [&x, &z, &x], |_, _, _| {});
            assert_eq!(triple, [both[0].clone(), both[1].clone(), both[0].clone()]);
            for (actual, expected) in both.iter().zip([&result, &mv(&mut pool, &w, &z)]) {
                assert!(
                    actual
                        .iter()
                        .zip(expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
            }
            for (row, &actual) in w.chunks_exact(cols / 32 * 34).zip(&result) {
                assert_eq!(actual.to_bits(), unsafe { dot(row, &x) }.to_bits());
                let mut decoded = vec![0.; cols];
                dequantize_row(GgmlType::Q8_0, row, &mut decoded).unwrap();
                let expected: f64 = x
                    .iter()
                    .zip(decoded)
                    .map(|(a, b)| *a as f64 * b as f64)
                    .sum();
                assert!((actual as f64 - expected).abs() < 0.0001);
            }
        }
    }

    #[cfg(target_feature = "avx512vnni")]
    #[test]
    fn quad_matches_pairs_for_linear_inputs_and_tails() {
        fn check<const N: usize>(rows: usize) {
            let src: Vec<_> = (0..rows * 2048).flat_map(|i| {
                let x = ((i * 73 % 257) as f32 - 128.) * ((i / 32 % 11 + 1) as f32 / 1024.);
                ((x.to_bits() >> 16) as u16).to_le_bytes()
            }).collect();
            let mut w = vec![0; rows * 64 * 34];
            pack(&src, &mut w);
            let acts: [_; N] = std::array::from_fn(|k| {
                let input: Vec<_> = (0..2048).map(|i| (i as f32 * 0.071 + k as f32).cos()).collect();
                ActQ16::quantize(&input)
            });
            let mut a: [_; N] = std::array::from_fn(|_| vec![0.; rows]);
            let mut b = a.clone();
            project_many_vnni_q16(&w, &acts, &mut a.each_mut().map(Vec::as_mut_slice));
            project_quad(&w, &acts, &mut b.each_mut().map(Vec::as_mut_slice));
            assert_eq!(a.map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>()),
                       b.map(|v| v.into_iter().map(f32::to_bits).collect::<Vec<_>>()));
        }
        for n in [1, 2, 3, 4, 9, 10, 11, 32, 1236] {
            check::<1>(n); check::<2>(n); check::<3>(n); check::<4>(n); check::<5>(n);
        }
    }

    #[cfg(target_feature = "avx512vnni")]
    #[test]
    fn vnni_q16_and_q8_match_fp32_across_widths() {
        for cols in [32, 96, 256, 512] {
            let rows = 37;
            let src: Vec<u8> = (0..cols * rows)
                .flat_map(|i| {
                    let v = ((i * 79 % 257) as f32 - 128.) * ((i / 32 % 9 + 1) as f32 / 1024.);
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            let mut w = vec![0; src.len() / 64 * 34];
            pack(&src, &mut w);
            let inputs: [Vec<f32>; 3] = std::array::from_fn(|k| {
                (0..cols)
                    .map(|i| (i as f32 * 0.019 + k as f32 * 0.7).cos())
                    .collect()
            });
            let xs = inputs.each_ref().map(Vec::as_slice);
            let stride = cols / 32 * 34;
            let mut ref_out: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
            for (j, row) in w.chunks_exact(stride).enumerate() {
                let r = unsafe { wide_dot(row, xs) };
                for t in 0..3 {
                    ref_out[t][j] = r[t];
                }
            }
            let a16 = xs.map(ActQ16::quantize);
            let mut out16: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
            project_many_vnni_q16(&w, &a16, &mut out16.each_mut().map(Vec::as_mut_slice));

            let a8 = xs.map(ActQ8::quantize);
            let mut out8: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
            project_many_vnni_q8(&w, &a8, &mut out8.each_mut().map(Vec::as_mut_slice));

            for t in 0..3 {
                for j in 0..rows {
                    let r = ref_out[t][j];
                    let e16 = (out16[t][j] - r).abs();
                    let e8 = (out8[t][j] - r).abs();
                    assert!(e16 < 0.005 * r.abs().max(1.0), "q16 err {e16} vs {r}");
                    assert!(e8 < 0.05 * r.abs().max(1.0), "q8 err {e8} vs {r}");
                }
            }
        }
    }

    #[test]
    fn q4_pack_and_kernels_match_gguf_unpack() {
        if !(is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma"))
        {
            return;
        }
        for cols in [32, 96, 256, 512] {
            let rows = 37;
            let src: Vec<u8> = (0..cols * rows)
                .flat_map(|i| {
                    let v = ((i * 79 % 257) as f32 - 128.) * ((i / 32 % 9 + 1) as f32 / 1024.);
                    ((v.to_bits() >> 16) as u16).to_le_bytes()
                })
                .collect();
            let mut w = vec![0; src.len() / 64 * 18];
            pack_q4(&src, &mut w);
            let inputs: [Vec<f32>; 3] = std::array::from_fn(|k| {
                (0..cols)
                    .map(|i| (i as f32 * 0.019 + k as f32 * 0.7).cos())
                    .collect()
            });
            let xs = inputs.each_ref().map(Vec::as_slice);
            let stride = cols / 32 * 18;
            let mut ref_out: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
            for (j, row) in w.chunks_exact(stride).enumerate() {
                let mut decoded = vec![0.; cols];
                dequantize_row(GgmlType::Q4_0, row, &mut decoded).unwrap();
                let avx2 = unsafe { q4_dot_avx2(row, xs) };
                for t in 0..3 {
                    let expected: f64 = xs[t]
                        .iter()
                        .zip(&decoded)
                        .map(|(&a, &b)| a as f64 * b as f64)
                        .sum();
                    assert!((avx2[t] as f64 - expected).abs() < 1e-3);
                    ref_out[t][j] = expected as f32;
                }
            }
            #[cfg(target_feature = "avx512vnni")]
            {
                let a16 = xs.map(ActQ16::quantize);
                let mut out_v: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
                project_many_q4_vnni(&w, &a16, &mut out_v.each_mut().map(Vec::as_mut_slice));
                let a8 = xs.map(ActQ8::quantize);
                let mut out_d: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
                project_many_q4_dpbusd(&w, &a8, &mut out_d.each_mut().map(Vec::as_mut_slice));
                let mut w16 = w.clone();
                if rows >= 16 && rows % 16 == 0 {
                    repack_q4_16row_in_place(&mut w16, cols);
                    let mut out_s16: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; rows]);
                    project_many_q4_stripe16(
                        &w16,
                        &a8,
                        &mut out_s16.each_mut().map(Vec::as_mut_slice),
                    );
                    for t in 0..3 {
                        for j in 0..rows {
                            let es = (out_s16[t][j] - out_d[t][j]).abs();
                            assert!(
                                es < 1e-4 * out_d[t][j].abs().max(1.0),
                                "q4 stripe16 vs dpbusd err {es}"
                            );
                        }
                    }
                }
                for t in 0..3 {
                    for j in 0..rows {
                        let r = ref_out[t][j];
                        let e = (out_v[t][j] - r).abs();
                        let ed = (out_d[t][j] - r).abs();
                        assert!(e < 0.005 * r.abs().max(1.0), "q4 vnni err {e} vs {r}");
                        assert!(ed < 0.05 * r.abs().max(1.0), "q4 dpbusd err {ed} vs {r}");
                    }
                }
            }
        }
    }
}
