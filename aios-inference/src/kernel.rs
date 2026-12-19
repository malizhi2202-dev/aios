//! CPU projection for pinned GGUF Q4_K / Q6_K rows. SSE2 by default.
//! Wide variants require a build target that saves YMM/ZMM state.
//! Quantize each activation vector once to signed 13-bit magnitude.
//! 64 lanes at 8191 * 15 * 63 per i32 accumulator fit without overflow.
#[cfg(not(target_feature = "avx2"))]
use core::arch::x86_64::*;
#[cfg(target_feature = "avx2")]
#[path = "kernel/wide.rs"]
mod wide;
#[cfg(all(target_feature = "avx2", not(all(target_feature = "avx512bw", target_feature = "avx512vnni"))))]
pub(crate) use wide::{cpu_block_vnni, detect_avx512_tier};

#[inline(always)]
fn fp16(x: &[u8]) -> f32 {
    let b = u16::from_le_bytes([x[0], x[1]]) as u32;
    let m = b & 0x7fff;
    let v = if m < 1024 {
        m as f32 * (1. / 16777216.)
    } else {
        f32::from_bits((m << 13) + (112 << 23))
    };
    if b < 32768 { v } else { -v }
}

#[inline(always)]
#[cfg(any(not(target_feature = "avx2"), test))]
fn scales(b: &[u8], g: usize) -> (i32, i32) {
    let s = &b[4..16];
    let (d, m) = if g < 4 {
        (s[g] & 63, s[g + 4] & 63)
    } else {
        (
            (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4),
            (s[g + 4] >> 4) | ((s[g] >> 6) << 4),
        )
    };
    (d as i32, m as i32)
}

pub fn embedding(row: &[u8], x: &mut [f32]) {
    for (b, y) in row.chunks_exact(210).zip(x.chunks_exact_mut(256)) {
        let d = fp16(&b[208..]);
        for j in 0..256 {
            let lo = (b[j / 128 * 64 + j % 64] >> (j / 64 % 2 * 4)) & 15;
            let hi = (b[128 + j / 128 * 32 + j % 32] >> (j / 32 % 4 * 2)) & 3;
            y[j] = d * (b[192 + j / 16] as i8 as f32) * ((lo + hi * 16) as f32 - 32.);
        }
    }
}

#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
unsafe fn horizontal(v: __m128i) -> i32 {
    unsafe {
        let s = _mm_add_epi32(v, _mm_srli_si128::<8>(v));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128::<4>(s)))
    }
}
#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
unsafe fn dot16(x: *const i16, w: __m128i, scale: i16, negative: bool) -> __m128i {
    unsafe {
        let zero = _mm_setzero_si128();
        let s = _mm_set1_epi16(scale);
        let products = |a: __m128i, p: *const i16| {
            let a = if negative {
                _mm_sub_epi16(a, _mm_set1_epi16(32))
            } else {
                a
            };
            _mm_madd_epi16(_mm_mullo_epi16(a, s), _mm_loadu_si128(p.cast()))
        };
        _mm_add_epi32(
            products(_mm_unpacklo_epi8(w, zero), x),
            products(_mm_unpackhi_epi8(w, zero), x.add(8)),
        )
    }
}
#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
unsafe fn q4(b: &[u8], x: *const i16, sums: &[i32]) -> f32 {
    unsafe {
        let mask = _mm_set1_epi8(15);
        let mut acc = _mm_setzero_si128();
        let mut bias = 0;
        for i in 0..4 {
            let (lo, lm) = scales(b, 2 * i);
            let (hi, hm) = scales(b, 2 * i + 1);
            bias += lm * sums[2 * i] + hm * sums[2 * i + 1];
            for j in [0, 16] {
                let v = _mm_loadu_si128(b.as_ptr().add(16 + i * 32 + j).cast());
                let p = x.add(i * 64 + j);
                acc = _mm_add_epi32(acc, dot16(p, _mm_and_si128(v, mask), lo as i16, false));
                acc = _mm_add_epi32(
                    acc,
                    dot16(
                        p.add(32),
                        _mm_and_si128(_mm_srli_epi16::<4>(v), mask),
                        hi as i16,
                        false,
                    ),
                );
            }
        }
        horizontal(acc) as f32 * fp16(b) - bias as f32 * fp16(&b[2..])
    }
}
#[cfg(not(target_feature = "avx2"))]
#[inline(always)]
unsafe fn q6(b: &[u8], x: *const i16) -> f32 {
    unsafe {
        let mut acc = _mm_setzero_si128();
        for half in 0..2 {
            for j in [0, 16] {
                let p = b.as_ptr().add(half * 64 + j);
                let a = _mm_loadu_si128(p.cast());
                let c = _mm_loadu_si128(p.add(32).cast());
                let mut h = _mm_loadu_si128(b.as_ptr().add(128 + half * 32 + j).cast());
                for (idx, v) in [a, c, _mm_srli_epi16::<4>(a), _mm_srli_epi16::<4>(c)]
                    .into_iter()
                    .enumerate()
                {
                    let off = half * 128 + idx * 32 + j;
                    let w = _mm_or_si128(
                        _mm_and_si128(v, _mm_set1_epi8(15)),
                        _mm_slli_epi16::<4>(_mm_and_si128(h, _mm_set1_epi8(3))),
                    );
                    acc = _mm_add_epi32(
                        acc,
                        dot16(x.add(off), w, b[192 + off / 16] as i8 as i16, true),
                    );
                    h = _mm_srli_epi16::<2>(h);
                }
            }
        }
        // Each lane fits i32 (64 * 4096 * 8191), but adding the four
        // lanes can reach 8,588,886,016. Widen before reducing, not after.
        let lanes: [i32; 4] = core::mem::transmute(acc);
        lanes.into_iter().map(i64::from).sum::<i64>() as f32 * fp16(&b[208..])
    }
}

#[repr(C, align(64))]
#[derive(Clone)]
pub struct Activation {
    pub(crate) q: [i16; 9728],
    pub(crate) sums: [i32; 304],
    pub(crate) step: f32,
}
impl Activation {
    pub fn unpack(&self, dst: &mut [f32]) {
        let input = &self.q[..dst.len()];
        for (v, &q) in dst.iter_mut().zip(input) {
            *v = q as f32 * self.step;
        }
    }
    pub fn quantize(&mut self, x: &[f32]) {
        #[cfg(target_feature = "avx2")]
        {
            assert!(x.len() <= self.q.len() && x.len() % 32 == 0);
            unsafe { self.quantize_avx2(x) };
            return;
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            let peak = x.iter().fold(1e-16f32, |a, v| a.max(v.abs()));
            self.step = peak / 8191.;
            let scale = 8191. / peak;
            for (i, g) in x.chunks_exact(32).enumerate() {
                let mut s = 0;
                for (j, v) in g.iter().enumerate() {
                    let a = *v * scale;
                    let q = (a + if a >= 0. { 0.5 } else { -0.5 }) as i16;
                    self.q[i * 32 + j] = q;
                    s += q as i32;
                }
                self.sums[i] = s;
            }
        }
    }
    #[cfg(target_feature = "avx2")]
    unsafe fn quantize_avx2(&mut self, x: &[f32]) {
        use core::arch::x86_64::*;
        unsafe {
            let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
            let mut vmax = _mm256_set1_ps(1e-16);
            let mut p = x.as_ptr();
            let end = p.add(x.len());
            while p < end {
                let v0 = _mm256_and_ps(_mm256_loadu_ps(p), abs_mask);
                let v1 = _mm256_and_ps(_mm256_loadu_ps(p.add(8)), abs_mask);
                let v2 = _mm256_and_ps(_mm256_loadu_ps(p.add(16)), abs_mask);
                let v3 = _mm256_and_ps(_mm256_loadu_ps(p.add(24)), abs_mask);
                vmax = _mm256_max_ps(vmax, _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3)));
                p = p.add(32);
            }
            let hi = _mm256_extractf128_ps::<1>(vmax);
            let m = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
            let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            let m = _mm_max_ss(m, _mm_shuffle_ps::<1>(m, m));
            let peak = _mm_cvtss_f32(m);
            self.quantize_peak(x, peak);
        }
    }

    #[cfg(target_feature = "avx2")]
    pub(crate) unsafe fn quantize_peak(&mut self, x: &[f32], peak: f32) {
        assert!(x.len() <= self.q.len() && x.len() % 32 == 0);
        use core::arch::x86_64::*;
        unsafe {
            self.step = peak / 8191.;
            let vscale = _mm256_set1_ps(8191. / peak);
            let zero = _mm256_setzero_ps();
            let pos_half = _mm256_set1_ps(0.5);
            let neg_half = _mm256_set1_ps(-0.5);
            let groups = x.len() / 32;
            let qp = self.q.as_mut_ptr();
            let sp = self.sums.as_mut_ptr();
            let xp = x.as_ptr();
            for i in 0..groups {
                let base = xp.add(i * 32);
                let mut sum = _mm256_setzero_si256();
                macro_rules! cvt8 {
                    ($off:expr) => {{
                        let a = _mm256_mul_ps(_mm256_loadu_ps(base.add($off)), vscale);
                        let lt = _mm256_cmp_ps::<_CMP_LT_OQ>(a, zero);
                        let bias = _mm256_blendv_ps(pos_half, neg_half, lt);
                        let qi = _mm256_cvttps_epi32(_mm256_add_ps(a, bias));
                        sum = _mm256_add_epi32(sum, qi);
                        qi
                    }};
                }
                let q0 = cvt8!(0);
                let q1 = cvt8!(8);
                let q2 = cvt8!(16);
                let q3 = cvt8!(24);
                let p01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1));
                let p23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q2, q3));
                _mm256_storeu_si256(qp.add(i * 32).cast(), p01);
                _mm256_storeu_si256(qp.add(i * 32 + 16).cast(), p23);
                let a = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
                let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
                *sp.add(i) = _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0xb1>(b)));
            }
        }
    }
    #[cfg(target_feature = "avx2")]
    pub fn row<const SIX: bool>(&self, bytes: &[u8]) -> f32 {
        Self::rows::<SIX, 1>(core::slice::from_ref(self), bytes)[0]
    }
    #[cfg(not(target_feature = "avx2"))]
    pub fn row<const SIX: bool>(&self, bytes: &[u8]) -> f32 {
        let mut sum = 0.;
        let block = if SIX { 210 } else { 144 };
        for (i, b) in bytes.chunks_exact(block).enumerate() {
            let x = &self.q[i * 256..][..256];
            // Each block and its input slice cover exactly 256 coefficients.
            sum += unsafe {
                if SIX {
                    q6(b, x.as_ptr())
                } else {
                    q4(b, x.as_ptr(), &self.sums[i * 8..][..8])
                }
            };
        }
        sum * self.step
    }
}
