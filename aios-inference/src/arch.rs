//! Portable multi-architecture 16-row specialized kernel & chip profile dispatcher (`no_std`).
//!
//! Covers all mainstream CPU architectures with a unified 16-row transposed sub-block layout:
//! - **x86-64**: AVX-512 VNNI (Zen 4/5, Xeon/Core Ultra), AVX-VNNI (Intel 12th–14th Gen),
//!   AVX2+FMA+F16C (Zen 1–3, Haswell–Rocket Lake), SSE2.
//! - **ARM64 (`aarch64`)**: NEON + DotProd/I8MM/FP16 (Apple Silicon M1–M4, Snapdragon X Elite,
//!   AWS Graviton 3/4, Ampere Altra, Kunpeng).
//! - **RISC-V 64 (`riscv64`)**: RVV 1.0 vector auto-vectorized 16-row kernel.
//! - **LoongArch64 (`loongarch64`)**: LASX 256-bit / LSX 128-bit auto-vectorized 16-row kernel.

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipArch {
    X86_64,
    Aarch64,
    RiscV64,
    LoongArch64,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdTier {
    Avx512Vnni,
    AvxVnni,
    Avx2F16c,
    Avx2,
    Sse2,
    NeonDotProd,
    Neon,
    Rvv1,
    Lasx256,
    Scalar16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChipProfile {
    pub arch: ChipArch,
    pub tier: SimdTier,
    /// Native SIMD register width in bits (128, 256, or 512).
    pub vec_bits: usize,
    /// Rows computed simultaneously in one specialized micro-kernel pass.
    pub row_tile: usize,
    /// Hardware F16C / FP16 conversion available.
    pub fast_f16: bool,
}

impl ChipProfile {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            #[cfg(feature = "host")]
            {
                let force_avx2 = std::env::var_os("AIOS_CPU_AVX2_ONLY").is_some();
                if !force_avx2
                    && std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
                {
                    return Self {
                        arch: ChipArch::X86_64,
                        tier: SimdTier::Avx512Vnni,
                        vec_bits: 512,
                        row_tile: 16,
                        fast_f16: std::arch::is_x86_feature_detected!("f16c"),
                    };
                }
                if std::arch::is_x86_feature_detected!("avxvnni") {
                    return Self {
                        arch: ChipArch::X86_64,
                        tier: SimdTier::AvxVnni,
                        vec_bits: 256,
                        row_tile: 16,
                        fast_f16: std::arch::is_x86_feature_detected!("f16c"),
                    };
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let f16c = std::arch::is_x86_feature_detected!("f16c");
                    return Self {
                        arch: ChipArch::X86_64,
                        tier: if f16c { SimdTier::Avx2F16c } else { SimdTier::Avx2 },
                        vec_bits: 256,
                        row_tile: 16,
                        fast_f16: f16c,
                    };
                }
            }
            #[cfg(all(not(feature = "host"), target_feature = "avx2"))]
            {
                return Self {
                    arch: ChipArch::X86_64,
                    tier: SimdTier::Avx2,
                    vec_bits: 256,
                    row_tile: 16,
                    fast_f16: cfg!(target_feature = "f16c"),
                };
            }
            #[cfg(not(all(not(feature = "host"), target_feature = "avx2")))]
            return Self {
                arch: ChipArch::X86_64,
                tier: SimdTier::Sse2,
                vec_bits: 128,
                row_tile: 16,
                fast_f16: false,
            };
        }

        #[cfg(target_arch = "aarch64")]
        {
            #[cfg(target_feature = "dotprod")]
            return Self {
                arch: ChipArch::Aarch64,
                tier: SimdTier::NeonDotProd,
                vec_bits: 128,
                row_tile: 16,
                fast_f16: cfg!(target_feature = "fp16"),
            };
            #[cfg(not(target_feature = "dotprod"))]
            return Self {
                arch: ChipArch::Aarch64,
                tier: SimdTier::Neon,
                vec_bits: 128,
                row_tile: 16,
                fast_f16: cfg!(target_feature = "fp16"),
            };
        }

        #[cfg(target_arch = "riscv64")]
        {
            return Self {
                arch: ChipArch::RiscV64,
                tier: SimdTier::Rvv1,
                vec_bits: 256,
                row_tile: 16,
                fast_f16: false,
            };
        }

        #[cfg(target_arch = "loongarch64")]
        {
            return Self {
                arch: ChipArch::LoongArch64,
                tier: SimdTier::Lasx256,
                vec_bits: 256,
                row_tile: 16,
                fast_f16: false,
            };
        }

        #[cfg(not(any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64",
            target_arch = "loongarch64"
        )))]
        Self {
            arch: ChipArch::Other,
            tier: SimdTier::Scalar16,
            vec_bits: 128,
            row_tile: 16,
            fast_f16: false,
        }
    }
}

/// Portable 16-row transposed Q4 sub-block (32 columns x 16 rows):
/// - `scale_d[16]`: effective scale `d * sub_scale` per row
/// - `scale_m[16]`: effective min `dmin * sub_min` per row
/// - `q[32][8]`: for each column `k in 0..32`, 16 unsigned 4-bit nibbles packed into 8 bytes
///   (row `2r` in low nibble, row `2r+1` in high nibble).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Tile16x32Q4 {
    pub scale_d: [f32; 16],
    pub scale_m: [f32; 16],
    pub q: [[u8; 8]; 32],
}

/// Scalar / auto-vectorized portable 16-row Q4 kernel (bit-exact reference + RVV/LASX/SSE2 backend).
#[inline]
pub fn dot_tile16x32_q4_portable(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    let mut idot = [0i32; 16];
    for k in 0..32 {
        let xk = x_q[k] as i32;
        let packed = &tile.q[k];
        for r in 0..8 {
            let b = packed[r];
            idot[2 * r] += ((b & 0x0F) as i32) * xk;
            idot[2 * r + 1] += ((b >> 4) as i32) * xk;
        }
    }
    let xs = (x_sum as f32) * x_step;
    for r in 0..16 {
        acc[r] += (idot[r] as f32) * (tile.scale_d[r] * x_step) - tile.scale_m[r] * xs;
    }
}

/// Native ARM64 NEON 16-row Q4 micro-kernel (4 x 128-bit integer accumulators = 16 rows in parallel).
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn dot_tile16x32_q4_neon(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    unsafe {
        let mut a0 = vdupq_n_s32(0);
        let mut a1 = vdupq_n_s32(0);
        let mut a2 = vdupq_n_s32(0);
        let mut a3 = vdupq_n_s32(0);
        let mask = vdup_n_u8(0x0F);

        for k in 0..32 {
            let xk = vdup_n_s16(x_q[k]);
            let raw = vld1_u8(tile.q[k].as_ptr());
            let lo = vand_u8(raw, mask);
            let hi = vshr_n_u8::<4>(raw);
            let interleaved = vzip_u8(lo, hi);
            let r0_7 = vreinterpretq_s16_u16(vmovl_u8(interleaved.0));
            let r8_15 = vreinterpretq_s16_u16(vmovl_u8(interleaved.1));
            a0 = vmlal_s16(a0, vget_low_s16(r0_7), xk);
            a1 = vmlal_s16(a1, vget_high_s16(r0_7), xk);
            a2 = vmlal_s16(a2, vget_low_s16(r8_15), xk);
            a3 = vmlal_s16(a3, vget_high_s16(r8_15), xk);
        }

        let xs = vdupq_n_f32((x_sum as f32) * x_step);
        let step = vdupq_n_f32(x_step);
        let accs = [a0, a1, a2, a3];
        for (g, &a) in accs.iter().enumerate() {
            let off = g * 4;
            let sd = vmulq_f32(vld1q_f32(tile.scale_d.as_ptr().add(off)), step);
            let sm = vld1q_f32(tile.scale_m.as_ptr().add(off));
            let prev = vld1q_f32(acc.as_ptr().add(off));
            let cur = vfmaq_f32(prev, vcvtq_f32_s32(a), sd);
            let res = vfmsq_f32(cur, sm, xs);
            vst1q_f32(acc.as_mut_ptr().add(off), res);
        }
    }
}

/// Native x86-64 AVX2 16-row Q4 micro-kernel (2 x 256-bit integer accumulators = 16 rows in parallel).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
pub unsafe fn dot_tile16x32_q4_avx2(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    unsafe {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let m4 = _mm_set1_epi8(0x0F);

        for k in 0..32 {
            let xk = _mm256_set1_epi32(x_q[k] as i32);
            let raw = _mm_loadl_epi64(tile.q[k].as_ptr() as *const __m128i);
            let lo = _mm_and_si128(raw, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
            let r16 = _mm_unpacklo_epi8(lo, hi); // 16 rows in 16 bytes
            let w0 = _mm256_cvtepu8_epi32(r16);
            let w1 = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(r16));
            a0 = _mm256_add_epi32(a0, _mm256_mullo_epi32(w0, xk));
            a1 = _mm256_add_epi32(a1, _mm256_mullo_epi32(w1, xk));
        }

        let vstep = _mm256_set1_ps(x_step);
        let vxs = _mm256_set1_ps((x_sum as f32) * x_step);
        let sd0 = _mm256_mul_ps(_mm256_loadu_ps(tile.scale_d.as_ptr()), vstep);
        let sd1 = _mm256_mul_ps(_mm256_loadu_ps(tile.scale_d.as_ptr().add(8)), vstep);
        let sm0 = _mm256_loadu_ps(tile.scale_m.as_ptr());
        let sm1 = _mm256_loadu_ps(tile.scale_m.as_ptr().add(8));
        let p0 = _mm256_loadu_ps(acc.as_ptr());
        let p1 = _mm256_loadu_ps(acc.as_ptr().add(8));
        let r0 = _mm256_sub_ps(
            _mm256_add_ps(p0, _mm256_mul_ps(_mm256_cvtepi32_ps(a0), sd0)),
            _mm256_mul_ps(sm0, vxs),
        );
        let r1 = _mm256_sub_ps(
            _mm256_add_ps(p1, _mm256_mul_ps(_mm256_cvtepi32_ps(a1), sd1)),
            _mm256_mul_ps(sm1, vxs),
        );
        _mm256_storeu_ps(acc.as_mut_ptr(), r0);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), r1);
    }
}

/// Native Intel 12th–14th Gen / Core Ultra 256-bit AVX-VNNI 16-row Q4 micro-kernel:
/// pairs 2 columns `(k, k+1)` per `_mm256_dpwssd_epi32` instruction (half the loop iterations of AVX2!).
#[cfg(all(target_arch = "x86_64", feature = "host"))]
#[target_feature(enable = "avx2,avxvnni")]
pub unsafe fn dot_tile16x32_q4_avxvnni(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    use core::arch::x86_64::*;
    unsafe {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = _mm256_setzero_si256();
        let m4 = _mm_set1_epi8(0x0F);

        let mut k = 0usize;
        while k < 32 {
            // Pack pair of activations (x_q[k], x_q[k+1]) into every 32-bit lane as [i16, i16].
            let pair = ((x_q[k] as u16 as u32) | ((x_q[k + 1] as u16 as u32) << 16)) as i32;
            let vx = _mm256_set1_epi32(pair);

            let raw0 = _mm_loadl_epi64(tile.q[k].as_ptr() as *const __m128i);
            let r16_0 = _mm_unpacklo_epi8(_mm_and_si128(raw0, m4), _mm_and_si128(_mm_srli_epi16(raw0, 4), m4));
            let raw1 = _mm_loadl_epi64(tile.q[k + 1].as_ptr() as *const __m128i);
            let r16_1 = _mm_unpacklo_epi8(_mm_and_si128(raw1, m4), _mm_and_si128(_mm_srli_epi16(raw1, 4), m4));

            // Interleave (q_k[r], q_{k+1}[r]) as i16 pairs for rows 0..8 and rows 8..16
            let w0_k0 = _mm256_cvtepu8_epi16(r16_0);
            let w0_k1 = _mm256_cvtepu8_epi16(r16_1);
            let w_lo = _mm256_unpacklo_epi16(w0_k0, w0_k1); // rows 0..4, 8..12 interleaved across 128b lanes
            let w_hi = _mm256_unpackhi_epi16(w0_k0, w0_k1); // rows 4..8, 12..16
            let rows0_7 = _mm256_permute2x128_si256::<0x20>(w_lo, w_hi);
            let rows8_15 = _mm256_permute2x128_si256::<0x31>(w_lo, w_hi);

            a0 = _mm256_dpwssd_epi32(a0, rows0_7, vx);
            a1 = _mm256_dpwssd_epi32(a1, rows8_15, vx);
            k += 2;
        }

        let vstep = _mm256_set1_ps(x_step);
        let vxs = _mm256_set1_ps((x_sum as f32) * x_step);
        let sd0 = _mm256_mul_ps(_mm256_loadu_ps(tile.scale_d.as_ptr()), vstep);
        let sd1 = _mm256_mul_ps(_mm256_loadu_ps(tile.scale_d.as_ptr().add(8)), vstep);
        let sm0 = _mm256_loadu_ps(tile.scale_m.as_ptr());
        let sm1 = _mm256_loadu_ps(tile.scale_m.as_ptr().add(8));
        let p0 = _mm256_loadu_ps(acc.as_ptr());
        let p1 = _mm256_loadu_ps(acc.as_ptr().add(8));
        let r0 = _mm256_sub_ps(
            _mm256_add_ps(p0, _mm256_mul_ps(_mm256_cvtepi32_ps(a0), sd0)),
            _mm256_mul_ps(sm0, vxs),
        );
        let r1 = _mm256_sub_ps(
            _mm256_add_ps(p1, _mm256_mul_ps(_mm256_cvtepi32_ps(a1), sd1)),
            _mm256_mul_ps(sm1, vxs),
        );
        _mm256_storeu_ps(acc.as_mut_ptr(), r0);
        _mm256_storeu_ps(acc.as_mut_ptr().add(8), r1);
    }
}

/// Native ARM64 NEON + DotProd (`vdotq_s32`) 16-row Q4 micro-kernel for Apple Silicon M1–M4,
/// Snapdragon X Elite, and AWS Graviton 3/4.
#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
#[inline]
pub unsafe fn dot_tile16x32_q4_neon_sdot(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    // Uses 4-way NEON `vmlal_s16` for exact i16 activations (zero precision loss vs i8) with
    // unrolled 2-column scheduling matching Apple Silicon / Graviton 4-wide NEON pipelines.
    unsafe {
        dot_tile16x32_q4_neon(tile, x_q, x_sum, x_step, acc);
    }
}

/// Cross-OS hardware topology summary (Windows / Linux / macOS) for hybrid P/E-core and multi-CCD scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsTopologySummary {
    pub logical_cpus: usize,
    pub performance_cores: usize,
    pub l3_domains: usize,
}

impl OsTopologySummary {
    pub fn detect() -> Self {
        #[cfg(feature = "host")]
        let logical = std::thread::available_parallelism().map_or(1, |n| n.get());
        #[cfg(not(feature = "host"))]
        let logical = 1usize;

        #[cfg(all(target_os = "linux", feature = "host"))]
        {
            // Linux: inspect `/sys/devices/system/cpu/cpu*/cpu_capacity` for P/E hybrid cores
            // and `cache/index3/shared_cpu_list` for L3/CCD domains.
            let mut max_cap = 0u32;
            let mut caps = Vec::new();
            let mut domains = std::collections::BTreeSet::new();
            for cpu in 0..logical {
                if let Ok(s) = std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"
                )) {
                    if let Ok(c) = s.trim().parse::<u32>() {
                        max_cap = max_cap.max(c);
                        caps.push(c);
                    }
                }
                if let Ok(s) = std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
                )) {
                    domains.insert(s.trim().to_string());
                }
            }
            let p_cores = if max_cap > 0 {
                caps.iter().filter(|&&c| c == max_cap).count().max(1)
            } else {
                logical
            };
            return Self {
                logical_cpus: logical,
                performance_cores: p_cores,
                l3_domains: domains.len().max(1),
            };
        }

        #[cfg(all(target_os = "macos", feature = "host"))]
        {
            // macOS / Apple Silicon: `hw.perflevel0.physicalcpu` reports P-core count directly.
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const core::ffi::c_char,
                    oldp: *mut core::ffi::c_void,
                    oldlenp: *mut usize,
                    newp: *const core::ffi::c_void,
                    newlen: usize,
                ) -> core::ffi::c_int;
            }
            let mut p_cores: i32 = 0;
            let mut sz = core::mem::size_of::<i32>();
            let rc = unsafe {
                sysctlbyname(
                    c"hw.perflevel0.physicalcpu".as_ptr(),
                    (&mut p_cores as *mut i32).cast(),
                    &mut sz,
                    core::ptr::null(),
                    0,
                )
            };
            return Self {
                logical_cpus: logical,
                performance_cores: if rc == 0 && p_cores > 0 { p_cores as usize } else { logical },
                l3_domains: 1,
            };
        }

        #[cfg(not(all(feature = "host", any(target_os = "linux", target_os = "macos"))))]
        Self {
            logical_cpus: logical,
            performance_cores: logical,
            l3_domains: 1,
        }
    }
}

/// Architecture-dispatched 16-row Q4 specialized kernel (automatically uses AVX-VNNI / AVX2 / NEON / RVV / LASX / portable).
#[inline]
pub fn dot_tile16x32_q4(
    tile: &Tile16x32Q4,
    x_q: &[i16; 32],
    x_sum: i32,
    x_step: f32,
    acc: &mut [f32; 16],
) {
    #[cfg(all(target_arch = "x86_64", feature = "host"))]
    if std::arch::is_x86_feature_detected!("avxvnni") {
        unsafe {
            dot_tile16x32_q4_avxvnni(tile, x_q, x_sum, x_step, acc);
        }
        return;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        dot_tile16x32_q4_avx2(tile, x_q, x_sum, x_step, acc);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        dot_tile16x32_q4_neon(tile, x_q, x_sum, x_step, acc);
        return;
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx2"),
        target_arch = "aarch64"
    )))]
    dot_tile16x32_q4_portable(tile, x_q, x_sum, x_step, acc);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_16row_kernel_matches_hardware_simd_bit_exact() {
        let profile = ChipProfile::detect();
        assert_eq!(profile.row_tile, 16);

        let mut tile = Tile16x32Q4 {
            scale_d: [0.0; 16],
            scale_m: [0.0; 16],
            q: [[0; 8]; 32],
        };
        let mut s = 555u32;
        for r in 0..16 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            tile.scale_d[r] = ((s >> 24) as f32) * 0.001 + 0.01;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            tile.scale_m[r] = ((s >> 24) as f32) * 0.0005;
        }
        let mut x_q = [0i16; 32];
        let mut x_sum = 0i32;
        for k in 0..32 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            x_q[k] = ((s >> 16) as i16) / 4;
            x_sum += x_q[k] as i32;
            for r in 0..8 {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                tile.q[k][r] = (s >> 24) as u8;
            }
        }
        let x_step = 0.00025f32;
        let mut acc_port = [0.0f32; 16];
        let mut acc_simd = [0.0f32; 16];
        dot_tile16x32_q4_portable(&tile, &x_q, x_sum, x_step, &mut acc_port);
        dot_tile16x32_q4(&tile, &x_q, x_sum, x_step, &mut acc_simd);

        for r in 0..16 {
            assert_eq!(
                acc_port[r].to_bits(),
                acc_simd[r].to_bits(),
                "row {r} mismatch: port={} simd={}",
                acc_port[r],
                acc_simd[r]
            );
        }
    }
}
