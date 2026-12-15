//! Zero-allocation, `no_std`-compatible 11-precision mixed codec and SIMD dot/AXPY/GEMV engine.
//!
//! Supported formats (all group-32 aligned, matching [`Precision::group_bytes`]):
//! - Floating-point: `f32` (128 B), `f16` (64 B), `bf16` (64 B), `f8` E4M3 (36 B),
//!   `f4` E2M1 (20 B), `f2` signed log `{-2, -0.5, +0.5, +2}` (12 B).
//! - Integer: `int32` (132 B), `int16` (68 B), `int8` (36 B), `int4` (20 B), `int2` affine (12 B).

use crate::precision::Precision;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

/// Report the active hardware SIMD backend compiled/detected for this CPU.
pub fn active_simd_backend() -> &'static str {
    #[cfg(all(target_arch = "x86_64", feature = "host"))]
    {
        if std::env::var_os("AIOS_CPU_AVX2_ONLY").is_none()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return "x86_64-avx512-vnni";
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c")
        {
            return "x86_64-avx2-f16c";
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64-avx2";
        }
        return "x86_64-sse2";
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host"), target_feature = "avx2"))]
    {
        return "x86_64-avx2-nostd";
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "host"), not(target_feature = "avx2")))]
    {
        return "x86_64-sse2-nostd";
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "aarch64-neon";
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return "scalar";
    }
}

/// Exact IEEE-754 binary16 -> f32 conversion (handles normals, subnormals, zero, inf, NaN).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        let bits = sign | (e << 23) | ((m & 0x03FF) << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        let bits = sign | 0x7F80_0000 | (mant << 13);
        f32::from_bits(bits)
    } else {
        let bits = sign | ((exp + 112) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

/// IEEE-754 f32 -> binary16 conversion with round-to-nearest-even and saturation of finite overflow to ±65504.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7BFF; // Saturate finite overflow to max f16 (65504)
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        let round = (m >> 12) & 1;
        let sticky = ((m & 0x0FFF) != 0) as u32;
        let half = (m >> 13) + (round & (sticky | ((m >> 13) & 1)));
        return sign | (half as u16);
    }
    let round_bit = (mant >> 12) & 1;
    let sticky = ((mant & 0x0FFF) != 0) as u32;
    let lsb = (mant >> 13) & 1;
    let mut half_mant = (mant >> 13) + (round_bit & (sticky | lsb));
    let mut half_exp = e as u32;
    if half_mant == 0x0400 {
        half_mant = 0;
        half_exp += 1;
        if half_exp >= 31 {
            return sign | 0x7BFF;
        }
    }
    sign | ((half_exp as u16) << 10) | (half_mant as u16)
}

#[inline]
pub const fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040; // Preserve NaN
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Precomputed FP8 E4M3 (bias 7, no inf, 0x7F/0xFF = NaN -> 0.0) decode lookup table.
pub const FP8_E4M3_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let sign = if (i & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let code = i & 0x7F;
        let val = if code == 0x7F {
            0.0f32
        } else if code < 8 {
            // Subnormal: m / 512.0
            (code as f32) * (1.0 / 512.0)
        } else {
            let exp = (code >> 3) as i32; // 1..=15
            let mant = (code & 7) as f32;
            let shift = exp - 10; // -9..=5
            let base = 8.0 + mant;
            let pow = if shift >= 0 {
                (1u32 << (shift as u32)) as f32
            } else {
                1.0 / ((1u32 << ((-shift) as u32)) as f32)
            };
            base * pow
        };
        lut[i] = sign * val;
        i += 1;
    }
    lut
};

/// FP4 E2M1 decode table (16 entries). Every value * 2 is an exact integer in [-12, 12].
pub const FP4_E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
const FP4_E2M1_X2_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// FP2 signed logarithmic table: `{-2.0, -0.5, +0.5, +2.0}`. Every value * 2 is exact `i8`.
pub const FP2_LOG_LUT: [f32; 4] = [-2.0, -0.5, 0.5, 2.0];

#[inline]
fn f32_to_fp8_e4m3_unit(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0);
    if a < (0.5 / 512.0) {
        return sign;
    }
    // Binary search over monotonic magnitudes in FP8_E4M3_LUT[0..127]
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if FP8_E4M3_LUT[mid] < a {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    let idx = if lo > 0 && (a - FP8_E4M3_LUT[lo - 1]) <= (FP8_E4M3_LUT[lo] - a) {
        lo - 1
    } else {
        lo
    };
    sign | (idx as u8)
}

#[inline]
fn f32_to_fp4_e2m1_unit(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 8u8 } else { 0u8 };
    let a = v.abs();
    // Midpoints between [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    // 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
    let mag = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | mag
}

#[inline]
fn f32_to_fp2_log_unit(v: f32) -> u8 {
    // Levels: -2.0 (0), -0.5 (1), +0.5 (2), +2.0 (3). Midpoints: -1.25, 0.0, +1.25.
    if v < -1.25 {
        0
    } else if v < 0.0 {
        1
    } else if v < 1.25 {
        2
    } else {
        3
    }
}

#[inline]
fn round_f32_to_i32(x: f32) -> i32 {
    if x >= 0.0 {
        (x + 0.5) as i32
    } else {
        (x - 0.5) as i32
    }
}

#[inline]
fn group_max_abs(src: &[f32; 32]) -> f32 {
    let mut m = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Encode 32 `f32` values into `dst` (length must be `>= p.group_bytes()`).
pub fn encode_group(p: Precision, src: &[f32; 32], dst: &mut [u8]) {
    debug_assert!(dst.len() >= p.group_bytes());
    match p {
        Precision::Fp32 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        Precision::Fp16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        Precision::Bf16 => {
            for (i, &v) in src.iter().enumerate() {
                dst[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        Precision::Fp8 => {
            let max = group_max_abs(src);
            let scale = max / 448.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..36].fill(0);
            } else {
                let inv = 1.0 / scale;
                for (i, &v) in src.iter().enumerate() {
                    dst[4 + i] = f32_to_fp8_e4m3_unit(v * inv);
                }
            }
        }
        Precision::Fp4 => {
            let max = group_max_abs(src);
            let scale = max / 6.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..20].fill(0);
            } else {
                let inv = 1.0 / scale;
                for i in 0..16 {
                    let lo = f32_to_fp4_e2m1_unit(src[2 * i] * inv);
                    let hi = f32_to_fp4_e2m1_unit(src[2 * i + 1] * inv);
                    dst[4 + i] = (lo & 0x0F) | (hi << 4);
                }
            }
        }
        Precision::Fp2 => {
            let max = group_max_abs(src);
            let scale = max / 2.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..12].fill(0);
            } else {
                let inv = 1.0 / scale;
                for i in 0..8 {
                    let c0 = f32_to_fp2_log_unit(src[4 * i] * inv);
                    let c1 = f32_to_fp2_log_unit(src[4 * i + 1] * inv);
                    let c2 = f32_to_fp2_log_unit(src[4 * i + 2] * inv);
                    let c3 = f32_to_fp2_log_unit(src[4 * i + 3] * inv);
                    dst[4 + i] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                }
            }
        }
        Precision::Int32 => {
            let max = group_max_abs(src);
            let scale = if max == 0.0 {
                0.0f32
            } else {
                ((max as f64) / 2_147_483_647.0f64) as f32
            };
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..132].fill(0);
            } else {
                let inv = 1.0f64 / (scale as f64);
                for (i, &v) in src.iter().enumerate() {
                    let scaled = (v as f64) * inv;
                    let clamped = scaled.clamp(-2_147_483_647.0, 2_147_483_647.0);
                    let q = if clamped >= 0.0 {
                        (clamped + 0.5) as i32
                    } else {
                        (clamped - 0.5) as i32
                    };
                    dst[4 + i * 4..8 + i * 4].copy_from_slice(&q.to_le_bytes());
                }
            }
        }
        Precision::Int16 => {
            let max = group_max_abs(src);
            let scale = max / 32767.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..68].fill(0);
            } else {
                let inv = 1.0 / scale;
                for (i, &v) in src.iter().enumerate() {
                    let q = round_f32_to_i32((v * inv).clamp(-32767.0, 32767.0)) as i16;
                    dst[4 + i * 2..6 + i * 2].copy_from_slice(&q.to_le_bytes());
                }
            }
        }
        Precision::Int8 => {
            let max = group_max_abs(src);
            let scale = max / 127.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..36].fill(0);
            } else {
                let inv = 1.0 / scale;
                for (i, &v) in src.iter().enumerate() {
                    let q = round_f32_to_i32((v * inv).clamp(-127.0, 127.0)) as i8;
                    dst[4 + i] = q as u8;
                }
            }
        }
        Precision::Int4 => {
            let max = group_max_abs(src);
            let scale = max / 7.0;
            dst[0..4].copy_from_slice(&scale.to_le_bytes());
            if scale == 0.0 {
                dst[4..20].fill(0x88);
            } else {
                let inv = 1.0 / scale;
                for i in 0..16 {
                    let q0 = (round_f32_to_i32((src[2 * i] * inv).clamp(-7.0, 7.0)) + 8) as u8;
                    let q1 = (round_f32_to_i32((src[2 * i + 1] * inv).clamp(-7.0, 7.0)) + 8) as u8;
                    dst[4 + i] = (q0 & 0x0F) | (q1 << 4);
                }
            }
        }
        Precision::Int2 => {
            let mut min = src[0];
            let mut max = src[0];
            for &v in &src[1..] {
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            let scale = (max - min) / 3.0;
            let scale_h = f32_to_f16(scale);
            let min_h = f32_to_f16(min);
            dst[0..2].copy_from_slice(&scale_h.to_le_bytes());
            dst[2..4].copy_from_slice(&min_h.to_le_bytes());
            let eff_scale = f16_to_f32(scale_h);
            let eff_min = f16_to_f32(min_h);
            if eff_scale <= 0.0 {
                dst[4..12].fill(0);
            } else {
                let inv = 1.0 / eff_scale;
                for i in 0..8 {
                    let q = |x: f32| -> u8 {
                        let t = ((x - eff_min) * inv).clamp(0.0, 3.0);
                        (t + 0.5) as u8
                    };
                    let q0 = q(src[4 * i]);
                    let q1 = q(src[4 * i + 1]);
                    let q2 = q(src[4 * i + 2]);
                    let q3 = q(src[4 * i + 3]);
                    dst[4 + i] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
                }
            }
        }
    }
}

/// Decode one group-32 from `src` into `dst`.
pub fn decode_group(p: Precision, src: &[u8], dst: &mut [f32; 32]) {
    debug_assert!(src.len() >= p.group_bytes());
    match p {
        Precision::Fp32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = f32::from_le_bytes([
                    src[i * 4],
                    src[i * 4 + 1],
                    src[i * 4 + 2],
                    src[i * 4 + 3],
                ]);
            }
        }
        Precision::Fp16 => {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2", feature = "host"))]
            if std::arch::is_x86_feature_detected!("f16c") {
                unsafe {
                    decode32_f16_f16c(src.as_ptr(), dst.as_mut_ptr());
                }
                return;
            }
            for (i, d) in dst.iter_mut().enumerate() {
                let h = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *d = f16_to_f32(h);
            }
        }
        Precision::Bf16 => {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let bp = src.as_ptr() as *const __m128i;
                let dp = dst.as_mut_ptr();
                for k in 0..4 {
                    let v = _mm256_castsi256_ps(_mm256_slli_epi32(
                        _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(k))),
                        16,
                    ));
                    _mm256_storeu_ps(dp.add(k * 8), v);
                }
                return;
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for (i, d) in dst.iter_mut().enumerate() {
                let b = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
                *d = bf16_to_f32(b);
            }
        }
        Precision::Fp8 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            for (i, d) in dst.iter_mut().enumerate() {
                *d = FP8_E4M3_LUT[src[4 + i] as usize] * scale;
            }
        }
        Precision::Fp4 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            for i in 0..16 {
                let b = src[4 + i];
                dst[2 * i] = FP4_E2M1_LUT[(b & 0x0F) as usize] * scale;
                dst[2 * i + 1] = FP4_E2M1_LUT[(b >> 4) as usize] * scale;
            }
        }
        Precision::Fp2 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            for i in 0..8 {
                let b = src[4 + i];
                dst[4 * i] = FP2_LOG_LUT[(b & 3) as usize] * scale;
                dst[4 * i + 1] = FP2_LOG_LUT[((b >> 2) & 3) as usize] * scale;
                dst[4 * i + 2] = FP2_LOG_LUT[((b >> 4) & 3) as usize] * scale;
                dst[4 * i + 3] = FP2_LOG_LUT[((b >> 6) & 3) as usize] * scale;
            }
        }
        Precision::Int32 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            for (i, d) in dst.iter_mut().enumerate() {
                let q = i32::from_le_bytes([
                    src[4 + i * 4],
                    src[5 + i * 4],
                    src[6 + i * 4],
                    src[7 + i * 4],
                ]);
                *d = (q as f32) * scale;
            }
        }
        Precision::Int16 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            for (i, d) in dst.iter_mut().enumerate() {
                let q = i16::from_le_bytes([src[4 + i * 2], src[5 + i * 2]]);
                *d = (q as f32) * scale;
            }
        }
        Precision::Int8 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let vs = _mm256_set1_ps(scale);
                let qp = src.as_ptr().add(4);
                let dp = dst.as_mut_ptr();
                for k in 0..4 {
                    let q8 = _mm_loadl_epi64(qp.add(k * 8) as *const __m128i);
                    let vf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8)), vs);
                    _mm256_storeu_ps(dp.add(k * 8), vf);
                }
                return;
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for (i, d) in dst.iter_mut().enumerate() {
                *d = (src[4 + i] as i8 as f32) * scale;
            }
        }
        Precision::Int4 => {
            let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let vs = _mm256_set1_ps(scale);
                let raw = _mm_loadu_si128(src.as_ptr().add(4) as *const __m128i);
                let mask = _mm_set1_epi8(0x0F);
                let bias = _mm_set1_epi8(8);
                let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
                let eo0 = _mm_unpacklo_epi8(lo, hi);
                let eo1 = _mm_unpackhi_epi8(lo, hi);
                let dp = dst.as_mut_ptr();
                _mm256_storeu_ps(dp, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eo0)), vs));
                _mm256_storeu_ps(
                    dp.add(8),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(eo0))), vs),
                );
                _mm256_storeu_ps(
                    dp.add(16),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(eo1)), vs),
                );
                _mm256_storeu_ps(
                    dp.add(24),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(eo1))), vs),
                );
                return;
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            for i in 0..16 {
                let b = src[4 + i];
                let q0 = ((b & 0x0F) as i32) - 8;
                let q1 = ((b >> 4) as i32) - 8;
                dst[2 * i] = (q0 as f32) * scale;
                dst[2 * i + 1] = (q1 as f32) * scale;
            }
        }
        Precision::Int2 => {
            let scale = f16_to_f32(u16::from_le_bytes([src[0], src[1]]));
            let min = f16_to_f32(u16::from_le_bytes([src[2], src[3]]));
            for i in 0..8 {
                let b = src[4 + i];
                dst[4 * i] = min + ((b & 3) as f32) * scale;
                dst[4 * i + 1] = min + (((b >> 2) & 3) as f32) * scale;
                dst[4 * i + 2] = min + (((b >> 4) & 3) as f32) * scale;
                dst[4 * i + 3] = min + (((b >> 6) & 3) as f32) * scale;
            }
        }
    }
}

/// Encode a slice of length `n` (multiple of 32) into `dst` (length `(n / 32) * p.group_bytes()`).
pub fn encode_slice(p: Precision, src: &[f32], dst: &mut [u8]) {
    let gb = p.group_bytes();
    debug_assert_eq!(src.len() % 32, 0);
    debug_assert_eq!(dst.len(), (src.len() / 32) * gb);
    for (g, chunk) in src.chunks_exact(32).enumerate() {
        let arr: &[f32; 32] = chunk.try_into().unwrap();
        encode_group(p, arr, &mut dst[g * gb..(g + 1) * gb]);
    }
}

/// Decode a slice encoded with `encode_slice` back into `dst`.
pub fn decode_slice(p: Precision, src: &[u8], dst: &mut [f32]) {
    let gb = p.group_bytes();
    debug_assert_eq!(dst.len() % 32, 0);
    debug_assert_eq!(src.len(), (dst.len() / 32) * gb);
    for (g, chunk) in dst.chunks_exact_mut(32).enumerate() {
        let arr: &mut [f32; 32] = chunk.try_into().unwrap();
        decode_group(p, &src[g * gb..(g + 1) * gb], arr);
    }
}

/// Scalar reference dot product for a single group-32.
#[inline]
pub fn dot_group_scalar(p: Precision, encoded: &[u8], x: &[f32; 32]) -> f32 {
    let mut tmp = [0.0f32; 32];
    decode_group(p, encoded, &mut tmp);
    let mut sum = 0.0f32;
    for i in 0..32 {
        sum += tmp[i] * x[i];
    }
    sum
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    unsafe {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let sum = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum);
        let sum = _mm_add_ps(sum, shuf);
        let shuf = _mm_movehl_ps(shuf, sum);
        let sum = _mm_add_ss(sum, shuf);
        _mm_cvtss_f32(sum)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn dot32_f32_avx2(a: *const f32, b: *const f32) -> f32 {
    unsafe {
        let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(a), _mm256_loadu_ps(b));
        let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(a.add(8)), _mm256_loadu_ps(b.add(8)));
        acc0 = _mm256_add_ps(
            acc0,
            _mm256_mul_ps(_mm256_loadu_ps(a.add(16)), _mm256_loadu_ps(b.add(16))),
        );
        acc1 = _mm256_add_ps(
            acc1,
            _mm256_mul_ps(_mm256_loadu_ps(a.add(24)), _mm256_loadu_ps(b.add(24))),
        );
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn dot32_i8_x_f32_avx2(q: *const i8, x: *const f32) -> f32 {
    unsafe {
        let v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q as *const __m128i)));
        let v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            q.add(8) as *const __m128i
        )));
        let v2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            q.add(16) as *const __m128i
        )));
        let v3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            q.add(24) as *const __m128i
        )));
        let mut acc0 = _mm256_mul_ps(v0, _mm256_loadu_ps(x));
        let mut acc1 = _mm256_mul_ps(v1, _mm256_loadu_ps(x.add(8)));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(v2, _mm256_loadu_ps(x.add(16))));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(v3, _mm256_loadu_ps(x.add(24))));
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", feature = "host"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot32_f16_f16c(encoded: *const u8, xp: *const f32) -> f32 {
    unsafe {
        let hp = encoded as *const __m128i;
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(hp));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(hp.add(1)));
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(hp.add(2)));
        let w3 = _mm256_cvtph_ps(_mm_loadu_si128(hp.add(3)));
        let mut acc0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
        let mut acc1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w3, _mm256_loadu_ps(xp.add(24))));
        hsum256_ps(_mm256_add_ps(acc0, acc1))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", feature = "host"))]
#[target_feature(enable = "avx2,f16c")]
unsafe fn decode32_f16_f16c(encoded: *const u8, dst: *mut f32) {
    unsafe {
        let hp = encoded as *const __m128i;
        _mm256_storeu_ps(dst, _mm256_cvtph_ps(_mm_loadu_si128(hp)));
        _mm256_storeu_ps(dst.add(8), _mm256_cvtph_ps(_mm_loadu_si128(hp.add(1))));
        _mm256_storeu_ps(dst.add(16), _mm256_cvtph_ps(_mm_loadu_si128(hp.add(2))));
        _mm256_storeu_ps(dst.add(24), _mm256_cvtph_ps(_mm_loadu_si128(hp.add(3))));
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn unpack32_2bit_avx2(packed8: *const u8) -> (__m128i, __m128i) {
    unsafe {
        // Load 8 packed bytes into low 64 bits: b[0..8], each byte holds 4 x 2-bit codes (c0, c1, c2, c3).
        let raw = _mm_loadl_epi64(packed8 as *const __m128i);
        let m3 = _mm_set1_epi8(0x03);
        let c0 = _mm_and_si128(raw, m3);
        let c1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
        let c2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
        let c3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
        // Interleave: (c0,c1) and (c2,c3), then interleave 16-bit pairs -> (c0,c1,c2,c3) for each byte!
        let p01 = _mm_unpacklo_epi8(c0, c1);
        let p23 = _mm_unpacklo_epi8(c2, c3);
        let lo16 = _mm_unpacklo_epi16(p01, p23);
        let hi16 = _mm_unpackhi_epi16(p01, p23);
        (lo16, hi16)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot32_f32_neon(a: *const f32, b: *const f32) -> f32 {
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i < 32 {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
            i += 8;
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot32_i8_x_f32_neon(q: *const i8, x: *const f32) -> f32 {
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        for chunk in 0..4 {
            let q8 = vld1_s8(q.add(chunk * 8));
            let q16 = vmovl_s8(q8);
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            acc0 = vfmaq_f32(acc0, lo, vld1q_f32(x.add(chunk * 8)));
            acc1 = vfmaq_f32(acc1, hi, vld1q_f32(x.add(chunk * 8 + 4)));
        }
        vaddvq_f32(vaddq_f32(acc0, acc1))
    }
}

/// Fast SIMD dot product for a single group-32 of any of the 11 formats against `x: &[f32; 32]`.
#[inline]
pub fn dot_group(p: Precision, encoded: &[u8], x: &[f32; 32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        let xp = x.as_ptr();
        match p {
            Precision::Fp32 => return dot32_f32_avx2(encoded.as_ptr() as *const f32, xp),
            Precision::Bf16 => {
                let bp = encoded.as_ptr() as *const __m128i;
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(bp)),
                    16,
                ));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(1))),
                    16,
                ));
                let w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(2))),
                    16,
                ));
                let w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(bp.add(3))),
                    16,
                ));
                let mut acc0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
                let mut acc1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w3, _mm256_loadu_ps(xp.add(24))));
                return hsum256_ps(_mm256_add_ps(acc0, acc1));
            }
            Precision::Int32 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                let qp = encoded.as_ptr().add(4) as *const __m256i;
                let w0 = _mm256_cvtepi32_ps(_mm256_loadu_si256(qp));
                let w1 = _mm256_cvtepi32_ps(_mm256_loadu_si256(qp.add(1)));
                let w2 = _mm256_cvtepi32_ps(_mm256_loadu_si256(qp.add(2)));
                let w3 = _mm256_cvtepi32_ps(_mm256_loadu_si256(qp.add(3)));
                let mut acc0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
                let mut acc1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w3, _mm256_loadu_ps(xp.add(24))));
                return hsum256_ps(_mm256_add_ps(acc0, acc1)) * scale;
            }
            Precision::Int16 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                let qp = encoded.as_ptr().add(4) as *const __m128i;
                let w0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(qp)));
                let w1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(qp.add(1))));
                let w2 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(qp.add(2))));
                let w3 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(qp.add(3))));
                let mut acc0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
                let mut acc1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
                acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16))));
                acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(w3, _mm256_loadu_ps(xp.add(24))));
                return hsum256_ps(_mm256_add_ps(acc0, acc1)) * scale;
            }
            Precision::Int8 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                return dot32_i8_x_f32_avx2(encoded.as_ptr().add(4) as *const i8, xp) * scale;
            }
            Precision::Int4 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                let raw = _mm_loadu_si128(encoded.as_ptr().add(4) as *const __m128i);
                let mask = _mm_set1_epi8(0x0F);
                let bias = _mm_set1_epi8(8);
                let lo = _mm_sub_epi8(_mm_and_si128(raw, mask), bias);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), bias);
                let even_odd_0 = _mm_unpacklo_epi8(lo, hi);
                let even_odd_1 = _mm_unpackhi_epi8(lo, hi);
                let mut buf = [0i8; 32];
                _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, even_odd_0);
                _mm_storeu_si128(buf.as_mut_ptr().add(16) as *mut __m128i, even_odd_1);
                return dot32_i8_x_f32_avx2(buf.as_ptr(), xp) * scale;
            }
            Precision::Fp4 => {
                // E2M1 * 2 is exact i8, decoded in-register via PSHUFB.
                let scale =
                    f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) * 0.5;
                let raw = _mm_loadu_si128(encoded.as_ptr().add(4) as *const __m128i);
                let mask = _mm_set1_epi8(0x0F);
                let lut = _mm_loadu_si128(FP4_E2M1_X2_I8.as_ptr() as *const __m128i);
                let lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
                let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
                let even_odd_0 = _mm_unpacklo_epi8(lo, hi);
                let even_odd_1 = _mm_unpackhi_epi8(lo, hi);
                let mut buf = [0i8; 32];
                _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, even_odd_0);
                _mm_storeu_si128(buf.as_mut_ptr().add(16) as *mut __m128i, even_odd_1);
                return dot32_i8_x_f32_avx2(buf.as_ptr(), xp) * scale;
            }
            Precision::Fp2 => {
                // FP2 * 2 is exact i8 {-4, -1, +1, +4}, unpacked and LUT-mapped in AVX2.
                let scale =
                    f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]) * 0.5;
                let (lo16, hi16) = unpack32_2bit_avx2(encoded.as_ptr().add(4));
                let lut = _mm_setr_epi8(-4, -1, 1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                let mut buf = [0i8; 32];
                _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(lut, lo16));
                _mm_storeu_si128(
                    buf.as_mut_ptr().add(16) as *mut __m128i,
                    _mm_shuffle_epi8(lut, hi16),
                );
                return dot32_i8_x_f32_avx2(buf.as_ptr(), xp) * scale;
            }
            Precision::Int2 => {
                let scale = f16_to_f32(u16::from_le_bytes([encoded[0], encoded[1]]));
                let min = f16_to_f32(u16::from_le_bytes([encoded[2], encoded[3]]));
                let (lo16, hi16) = unpack32_2bit_avx2(encoded.as_ptr().add(4));
                let mut qbuf = [0i8; 32];
                _mm_storeu_si128(qbuf.as_mut_ptr() as *mut __m128i, lo16);
                _mm_storeu_si128(qbuf.as_mut_ptr().add(16) as *mut __m128i, hi16);
                let qdot = dot32_i8_x_f32_avx2(qbuf.as_ptr(), xp);
                let sum_x = hsum256_ps(_mm256_add_ps(
                    _mm256_add_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(xp.add(8))),
                    _mm256_add_ps(_mm256_loadu_ps(xp.add(16)), _mm256_loadu_ps(xp.add(24))),
                ));
                return min * sum_x + scale * qdot;
            }
            Precision::Fp8 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                let mut tmp = [0.0f32; 32];
                for i in 0..32 {
                    tmp[i] = FP8_E4M3_LUT[encoded[4 + i] as usize];
                }
                return dot32_f32_avx2(tmp.as_ptr(), xp) * scale;
            }
            Precision::Fp16 => {
                #[cfg(feature = "host")]
                if std::arch::is_x86_feature_detected!("f16c") {
                    return dot32_f16_f16c(encoded.as_ptr(), xp);
                }
                let mut tmp = [0.0f32; 32];
                for i in 0..32 {
                    let h = u16::from_le_bytes([encoded[2 * i], encoded[2 * i + 1]]);
                    tmp[i] = f16_to_f32(h);
                }
                return dot32_f32_avx2(tmp.as_ptr(), xp);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let xp = x.as_ptr();
        match p {
            Precision::Fp32 => return dot32_f32_neon(encoded.as_ptr() as *const f32, xp),
            Precision::Int8 => {
                let scale = f32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
                return dot32_i8_x_f32_neon(encoded.as_ptr().add(4) as *const i8, xp) * scale;
            }
            _ => {
                let mut tmp = [0.0f32; 32];
                decode_group(p, encoded, &mut tmp);
                return dot32_f32_neon(tmp.as_ptr(), xp);
            }
        }
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    dot_group_scalar(p, encoded, x)
}

/// Dot product of an encoded vector (`len / 32` groups) with `x: &[f32]`.
pub fn dot_encoded(p: Precision, encoded: &[u8], x: &[f32]) -> f32 {
    let gb = p.group_bytes();
    debug_assert_eq!(x.len() % 32, 0);
    debug_assert_eq!(encoded.len(), (x.len() / 32) * gb);
    let mut sum = 0.0f32;
    for (g, chunk) in x.chunks_exact(32).enumerate() {
        let arr: &[f32; 32] = chunk.try_into().unwrap();
        sum += dot_group(p, &encoded[g * gb..(g + 1) * gb], arr);
    }
    sum
}

/// Fused `y[i] += alpha * decode(encoded)[i]` without heap allocation (used by FlashAttention V accumulation).
pub fn axpy_encoded(p: Precision, alpha: f32, encoded: &[u8], y: &mut [f32]) {
    if alpha == 0.0 {
        return;
    }
    let gb = p.group_bytes();
    debug_assert_eq!(y.len() % 32, 0);
    debug_assert_eq!(encoded.len(), (y.len() / 32) * gb);
    let mut tmp = [0.0f32; 32];
    for (g, ychunk) in y.chunks_exact_mut(32).enumerate() {
        decode_group(p, &encoded[g * gb..(g + 1) * gb], &mut tmp);
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            let va = _mm256_set1_ps(alpha);
            let yp = ychunk.as_mut_ptr();
            let tp = tmp.as_ptr();
            for k in 0..4 {
                let off = k * 8;
                let yv = _mm256_loadu_ps(yp.add(off));
                let tv = _mm256_loadu_ps(tp.add(off));
                _mm256_storeu_ps(yp.add(off), _mm256_add_ps(yv, _mm256_mul_ps(va, tv)));
            }
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        for i in 0..32 {
            ychunk[i] += alpha * tmp[i];
        }
    }
}

/// Row-major GEMV `y[r] = dot(W[r], x)` for an encoded weight matrix of shape `(rows, cols)`.
pub fn gemv_encoded(
    p: Precision,
    weights: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
) {
    let row_bytes = (cols / 32) * p.group_bytes();
    debug_assert_eq!(cols % 32, 0);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(y.len(), rows);
    debug_assert_eq!(weights.len(), rows * row_bytes);
    for (r, out) in y.iter_mut().enumerate() {
        *out = dot_encoded(p, &weights[r * row_bytes..(r + 1) * row_bytes], x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vec(seed_init: u32) -> [f32; 32] {
        let mut s = seed_init;
        let mut out = [0.0f32; 32];
        for v in &mut out {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = ((s >> 16) as i16 as f32) / 16384.0;
        }
        out
    }

    #[test]
    fn all_11_precisions_roundtrip_and_simd_dot_matches_scalar() {
        let w = test_vec(12345);
        let x = test_vec(67890);
        let mut buf = [0u8; 132];
        let mut dec = [0.0f32; 32];

        // Expected relative RMSE upper bounds per format on uniform [-2, 2] data.
        let max_rel_err: [(Precision, f32); 11] = [
            (Precision::Fp32, 1e-7),
            (Precision::Fp16, 1e-3),
            (Precision::Bf16, 1e-2),
            (Precision::Fp8, 0.05),
            (Precision::Fp4, 0.20),
            (Precision::Fp2, 0.45),
            (Precision::Int32, 1e-6),
            (Precision::Int16, 1e-4),
            (Precision::Int8, 0.01),
            (Precision::Int4, 0.12),
            (Precision::Int2, 0.36),
        ];

        let norm_w: f32 = w.iter().map(|v| v * v).sum::<f32>().sqrt();
        for (p, bound) in max_rel_err {
            let gb = p.group_bytes();
            encode_group(p, &w, &mut buf[..gb]);
            decode_group(p, &buf[..gb], &mut dec);
            let rmse = w
                .iter()
                .zip(dec.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt()
                / norm_w;
            assert!(
                rmse <= bound,
                "{:?}: rel_rmse={rmse:.6} exceeded bound={bound}",
                p
            );

            let scalar_dot = dot_group_scalar(p, &buf[..gb], &x);
            let simd_dot = dot_group(p, &buf[..gb], &x);
            assert!(
                (scalar_dot - simd_dot).abs() < 1e-4,
                "{:?}: simd={simd_dot} scalar={scalar_dot}",
                p
            );

            let mut y = [1.0f32; 32];
            axpy_encoded(p, 0.5, &buf[..gb], &mut y);
            for i in 0..32 {
                let want = 1.0 + 0.5 * dec[i];
                assert!((y[i] - want).abs() < 1e-5, "{:?}[{i}]", p);
            }
        }
    }

    #[test]
    fn zero_group_encodes_and_decodes_cleanly_for_all_11() {
        let z = [0.0f32; 32];
        let x = test_vec(42);
        let mut buf = [0u8; 132];
        let mut dec = [99.0f32; 32];
        for p in Precision::ALL {
            let gb = p.group_bytes();
            encode_group(p, &z, &mut buf[..gb]);
            decode_group(p, &buf[..gb], &mut dec);
            for &v in &dec {
                assert_eq!(v, 0.0, "{:?}", p);
            }
            assert_eq!(dot_group(p, &buf[..gb], &x), 0.0, "{:?}", p);
        }
    }
}
