//! Block order, signed scales and FP32 accumulation order must match SSE2.
use super::fp16;
use core::arch::x86_64::*;

#[cfg(all(target_feature = "avx512bw", target_feature = "avx512vnni"))]
mod lanes {
    use super::*;
    pub type Acc = __m512i;
    pub type Prepared = __m512i;

    #[inline(always)]
    pub unsafe fn prepare<const SIX: bool>(bytes: __m256i, lo: i16, hi: i16) -> Prepared {
        unsafe {
            let mut w = _mm512_cvtepu8_epi16(bytes);
            if SIX {
                w = _mm512_sub_epi16(w, _mm512_set1_epi16(32));
            }
            let scale = if SIX {
                _mm512_mask_set1_epi16(_mm512_set1_epi16(lo), 0xffff0000, hi)
            } else {
                _mm512_set1_epi16(lo)
            };
            _mm512_mullo_epi16(w, scale)
        }
    }

    #[inline(always)]
    pub unsafe fn dot_prepared(acc: Acc, w: Prepared, x: *const i16) -> Acc {
        unsafe { _mm512_dpwssd_epi32(acc, w, _mm512_loadu_si512(x.cast())) }
    }

    #[inline(always)]
    pub unsafe fn reduce(acc: Acc) -> i64 {
        unsafe {
            let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc));
            let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc));
            _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi))
        }
    }

    #[inline(always)]
    pub unsafe fn reduce_q4(acc: Acc) -> i32 {
        unsafe { _mm512_reduce_add_epi32(acc) }
    }
}

#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
mod lanes {
    use super::*;
    pub type Acc = __m256i;
    pub type Prepared = (__m256i, __m256i);

    #[inline(always)]
    pub unsafe fn prepare<const SIX: bool>(bytes: __m256i, lo: i16, hi: i16) -> Prepared {
        unsafe {
            let mut w0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(bytes));
            let mut w1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(bytes));
            if SIX {
                let c32 = _mm256_set1_epi16(32);
                w0 = _mm256_sub_epi16(w0, c32);
                w1 = _mm256_sub_epi16(w1, c32);
                (
                    _mm256_mullo_epi16(w0, _mm256_set1_epi16(lo)),
                    _mm256_mullo_epi16(w1, _mm256_set1_epi16(hi)),
                )
            } else {
                let s = _mm256_set1_epi16(lo);
                (_mm256_mullo_epi16(w0, s), _mm256_mullo_epi16(w1, s))
            }
        }
    }

    #[inline(always)]
    pub unsafe fn dot_prepared(acc: Acc, w: Prepared, x: *const i16) -> Acc {
        unsafe {
            let a = _mm256_madd_epi16(w.0, _mm256_loadu_si256(x.cast()));
            let b = _mm256_madd_epi16(w.1, _mm256_loadu_si256(x.add(16).cast()));
            _mm256_add_epi32(acc, _mm256_add_epi32(a, b))
        }
    }

    #[inline(always)]
    pub unsafe fn reduce(acc: Acc) -> i64 {
        unsafe {
            let lo = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc));
            let hi = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(acc));
            let s = _mm256_add_epi64(lo, hi);
            let a = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
            _mm_cvtsi128_si64(_mm_add_epi64(a, _mm_srli_si128::<8>(a)))
        }
    }

    #[inline(always)]
    pub unsafe fn reduce_q4(acc: Acc) -> i32 {
        unsafe {
            let a = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
            _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0xb1>(b)))
        }
    }
}

// Four byte lanes at once. The low six bits are already contiguous
// for groups 0..4. The upper two bits supply groups 4..8.
#[inline(always)]
fn coefficients(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let d = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let m = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let extra = u32::from_le_bytes(b[12..16].try_into().unwrap());
    let unpack = |base: u32, low: u32| {
        let high = (low & 0x0f0f0f0f) | ((base >> 2) & 0x30303030);
        ((base & 0x3f3f3f3f) as u64 | ((high as u64) << 32)).to_le_bytes()
    };
    (unpack(d, extra), unpack(m, extra >> 4))
}

#[inline(always)]
unsafe fn bias(coeff: __m256i, sums: &[i32]) -> i32 {
    // Eight signed group sums times a six-bit minimum fit in i32,
    // even at 256 * 8191 * 63.
    unsafe {
        let x = _mm256_loadu_si256(sums.as_ptr().cast());
        let v = _mm256_mullo_epi32(x, coeff);
        let a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
        _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0xb1>(b)))
    }
}

// A group of N positions shares ONE unpack + scale multiply of each 256-weight block.
// The sum for each position still visits blocks in GGUF order.
#[inline(always)]
unsafe fn q4<const N: usize>(b: &[u8], act: &[super::Activation; N], block: usize) -> [f32; N] {
    unsafe {
        let mut acc: [lanes::Acc; N] = core::mem::zeroed();
        let mask = _mm256_set1_epi8(15);
        let (scales, mins) = coefficients(b);
        let coeff = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(mins)));
        for i in 0..4 {
            let lo = scales[2 * i] as i16;
            let hi = scales[2 * i + 1] as i16;
            let raw = _mm256_loadu_si256(b.as_ptr().add(16 + i * 32).cast());
            let wa = lanes::prepare::<false>(_mm256_and_si256(raw, mask), lo, lo);
            for t in 0..N {
                let p = act[t].q.as_ptr().add(block * 256 + i * 64);
                acc[t] = lanes::dot_prepared(acc[t], wa, p);
            }
            let wc = lanes::prepare::<false>(
                _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask),
                hi,
                hi,
            );
            for t in 0..N {
                let p = act[t].q.as_ptr().add(block * 256 + i * 64 + 32);
                acc[t] = lanes::dot_prepared(acc[t], wc, p);
            }
        }
        let d = fp16(b);
        let dmin = fp16(&b[2..]);
        core::array::from_fn(|t| {
            let correction = bias(coeff, &act[t].sums[block * 8..][..8]);
            lanes::reduce_q4(acc[t]) as f32 * d - correction as f32 * dmin
        })
    }
}

// Each half stores 128 weights in 64 low-nibble and 32 high-bit bytes.
#[inline(always)]
unsafe fn q6<const N: usize>(b: &[u8], act: &[super::Activation; N], block: usize) -> [f32; N] {
    unsafe {
        let mut acc: [lanes::Acc; N] = core::mem::zeroed();
        let mask4 = _mm256_set1_epi8(15);
        let mask2 = _mm256_set1_epi8(3);
        for half in 0..2 {
            let p = b.as_ptr().add(half * 64);
            let mut h = _mm256_loadu_si256(b.as_ptr().add(128 + half * 32).cast());
            for i in 0..4 {
                let v = match i {
                    0 => _mm256_loadu_si256(p.cast()),
                    1 => _mm256_loadu_si256(p.add(32).cast()),
                    2 => _mm256_srli_epi16::<4>(_mm256_loadu_si256(p.cast())),
                    _ => _mm256_srli_epi16::<4>(_mm256_loadu_si256(p.add(32).cast())),
                };
                let off = half * 128 + i * 32;
                let low = _mm256_and_si256(v, mask4);
                let high = _mm256_slli_epi16::<4>(_mm256_and_si256(h, mask2));
                let w = _mm256_or_si256(low, high);
                let lo = b[192 + off / 16] as i8 as i16;
                let hi = b[193 + off / 16] as i8 as i16;
                let wp = lanes::prepare::<true>(w, lo, hi);
                for t in 0..N {
                    let x = act[t].q.as_ptr().add(block * 256 + off);
                    acc[t] = lanes::dot_prepared(acc[t], wp, x);
                }
                h = _mm256_srli_epi16::<2>(h);
            }
        }
        let d = fp16(&b[208..]);
        core::array::from_fn(|t| lanes::reduce(acc[t]) as f32 * d)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn packed_coefficients_match_all_q4_scale_minimum_pairs() {
        for pair in 0u32..4096 {
            let mut block = [0u8; 16];
            for i in 0..4 {
                let first = (pair + 71 * i) & 4095;
                let second = (pair + 123 * (i + 4)) & 4095;
                block[4 + i as usize] = (first & 63) as u8 | ((second & 48) << 2) as u8;
                block[8 + i as usize] = (first >> 6) as u8 | ((second >> 10) << 6) as u8;
                block[12 + i as usize] = (second & 15) as u8 | ((second >> 6) << 4) as u8;
            }
            let (scales, mins) = super::coefficients(&block);
            for i in 0..8 {
                assert_eq!(
                    (scales[i] as i32, mins[i] as i32),
                    super::super::scales(&block, i)
                );
            }
        }
    }
}

/// Returns 0 = AVX2+FMA, 1 = AVX-512BW+FMA (unused on VMware/Zen4), 2 = AVX-512VNNI+FMA.
#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
#[inline]
pub(crate) fn detect_avx512_tier() -> u8 {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0xFF);
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0xFF {
        return v;
    }
    let tier = unsafe {
        let leaf0 = __cpuid(0);
        let leaf1 = __cpuid(1);
        let osxsave = (leaf1.ecx & (1 << 27)) != 0;
        if !osxsave || leaf0.eax < 7 {
            0
        } else {
            let xcr0 = _xgetbv(0);
            let leaf7 = __cpuid_count(7, 0);
            let has_512f = (leaf7.ebx & (1 << 16)) != 0;
            let has_512bw = (leaf7.ebx & (1 << 30)) != 0;
            let has_512vl = (leaf7.ebx & (1 << 31)) != 0;
            let has_vnni = (leaf7.ecx & (1 << 11)) != 0;
            if (xcr0 & 0xE7) == 0xE7 && has_512f && has_512bw && has_512vl {
                if has_vnni { 2 } else { 1 }
            } else {
                0
            }
        }
    };
    CACHED.store(tier, Ordering::Relaxed);
    tier
}

#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
#[allow(x86_softfloat_sse, unknown_lints)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn q4_vnni<const N: usize>(b: &[u8], act: &[super::Activation; N], block: usize) -> [f32; N] {
    unsafe {
        let mut acc: [__m512i; N] = core::mem::zeroed();
        let mask = _mm256_set1_epi8(15);
        let (scales, mins) = coefficients(b);
        let coeff = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(mins)));
        for i in 0..4 {
            let lo = _mm512_set1_epi16(scales[2 * i] as i16);
            let hi = _mm512_set1_epi16(scales[2 * i + 1] as i16);
            let raw = _mm256_loadu_si256(b.as_ptr().add(16 + i * 32).cast());
            let wa = _mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm256_and_si256(raw, mask)), lo);
            for t in 0..N {
                let p = act[t].q.as_ptr().add(block * 256 + i * 64);
                acc[t] = _mm512_dpwssd_epi32(acc[t], wa, _mm512_loadu_si512(p.cast()));
            }
            let wc = _mm512_mullo_epi16(
                _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask)),
                hi,
            );
            for t in 0..N {
                let p = act[t].q.as_ptr().add(block * 256 + i * 64 + 32);
                acc[t] = _mm512_dpwssd_epi32(acc[t], wc, _mm512_loadu_si512(p.cast()));
            }
        }
        let d = fp16(b);
        let dmin = fp16(&b[2..]);
        core::array::from_fn(|t| {
            let correction = bias(coeff, &act[t].sums[block * 8..][..8]);
            _mm512_reduce_add_epi32(acc[t]) as f32 * d - correction as f32 * dmin
        })
    }
}

#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
#[allow(x86_softfloat_sse, unknown_lints)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn q6_vnni<const N: usize>(b: &[u8], act: &[super::Activation; N], block: usize) -> [f32; N] {
    unsafe {
        let mut acc: [__m512i; N] = core::mem::zeroed();
        let mask4 = _mm256_set1_epi8(15);
        let mask2 = _mm256_set1_epi8(3);
        let c32 = _mm512_set1_epi16(32);
        for half in 0..2 {
            let p = b.as_ptr().add(half * 64);
            let mut h = _mm256_loadu_si256(b.as_ptr().add(128 + half * 32).cast());
            for i in 0..4 {
                let v = match i {
                    0 => _mm256_loadu_si256(p.cast()),
                    1 => _mm256_loadu_si256(p.add(32).cast()),
                    2 => _mm256_srli_epi16::<4>(_mm256_loadu_si256(p.cast())),
                    _ => _mm256_srli_epi16::<4>(_mm256_loadu_si256(p.add(32).cast())),
                };
                let off = half * 128 + i * 32;
                let low = _mm256_and_si256(v, mask4);
                let high = _mm256_slli_epi16::<4>(_mm256_and_si256(h, mask2));
                let w = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_or_si256(low, high)), c32);
                let lo = b[192 + off / 16] as i8 as i16;
                let hi = b[193 + off / 16] as i8 as i16;
                let scale = _mm512_mask_set1_epi16(_mm512_set1_epi16(lo), 0xffff0000, hi);
                let wp = _mm512_mullo_epi16(w, scale);
                for t in 0..N {
                    let x = act[t].q.as_ptr().add(block * 256 + off);
                    acc[t] = _mm512_dpwssd_epi32(acc[t], wp, _mm512_loadu_si512(x.cast()));
                }
                h = _mm256_srli_epi16::<2>(h);
            }
        }
        let d = fp16(&b[208..]);
        core::array::from_fn(|t| {
            let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc[t]));
            let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc[t]));
            _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi)) as f32 * d
        })
    }
}

#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
#[allow(x86_softfloat_sse, unknown_lints)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
#[inline]
unsafe fn rows_vnni<const SIX: bool, const N: usize>(act: &[super::Activation; N], bytes: &[u8]) -> [f32; N] {
    let width = if SIX { 210 } else { 144 };
    let mut total = [0.; N];
    for (i, b) in bytes.chunks_exact(width).enumerate() {
        let v = unsafe { if SIX { q6_vnni(b, act, i) } else { q4_vnni(b, act, i) } };
        for t in 0..N {
            total[t] += v[t];
        }
    }
    core::array::from_fn(|t| total[t] * act[t].step)
}

#[cfg(not(all(target_feature = "avx512bw", target_feature = "avx512vnni")))]
#[allow(x86_softfloat_sse, unknown_lints)]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
pub(crate) unsafe fn cpu_block_vnni<const SIX: bool>(
    act: &[super::Activation],
    rows: usize,
    first: usize,
    weights: &[u8],
    stride: usize,
    out: &mut [f32],
) {
    let width = if SIX { 210 } else { 144 };
    assert!(stride / width <= 9728 / 256);
    let batch = act.len();
    if batch == 1 {
        let a: &[super::Activation; 1] = act.try_into().unwrap();
        for (i, row) in weights.chunks_exact(stride).enumerate() {
            out[first + i] = unsafe { rows_vnni::<SIX, 1>(a, row)[0] };
        }
        return;
    }
    for (i, row) in weights.chunks_exact(stride).enumerate() {
        let mut pos = 0;
        while pos < batch {
            match batch - pos {
                4.. => {
                    let a: &[super::Activation; 4] = act[pos..pos + 4].try_into().unwrap();
                    let v = unsafe { rows_vnni::<SIX, 4>(a, row) };
                    for t in 0..4 {
                        out[(pos + t) * rows + first + i] = v[t];
                    }
                    pos += 4;
                }
                3 => {
                    let a: &[super::Activation; 3] = act[pos..pos + 3].try_into().unwrap();
                    let v = unsafe { rows_vnni::<SIX, 3>(a, row) };
                    for t in 0..3 {
                        out[(pos + t) * rows + first + i] = v[t];
                    }
                    pos += 3;
                }
                2 => {
                    let a: &[super::Activation; 2] = act[pos..pos + 2].try_into().unwrap();
                    let v = unsafe { rows_vnni::<SIX, 2>(a, row) };
                    for t in 0..2 {
                        out[(pos + t) * rows + first + i] = v[t];
                    }
                    pos += 2;
                }
                _ => {
                    let a: &[super::Activation; 1] = act[pos..pos + 1].try_into().unwrap();
                    out[pos * rows + first + i] = unsafe { rows_vnni::<SIX, 1>(a, row)[0] };
                    pos += 1;
                }
            }
        }
    }
}

impl super::Activation {
    #[inline]
    pub(crate) fn rows<const SIX: bool, const N: usize>(act: &[Self], bytes: &[u8]) -> [f32; N] {
        let act: &[Self; N] = act.try_into().unwrap();
        let width = if SIX { 210 } else { 144 };
        // Bound all pointer reads in q4/q6, including calls through the
        // public single-row API. The last incomplete block is ignored.
        assert!(bytes.len() / width <= 9728 / 256);
        let mut total = [0.; N];
        for (i, b) in bytes.chunks_exact(width).enumerate() {
            let v = unsafe { if SIX { q6(b, act, i) } else { q4(b, act, i) } };
            for t in 0..N {
                total[t] += v[t];
            }
        }
        core::array::from_fn(|t| total[t] * act[t].step)
    }
}
