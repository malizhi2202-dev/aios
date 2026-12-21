//! Reduce the vocabulary in vector groups and choose the last winning index.
//! Signed zeros and ties follow f32::total_cmp and Iterator::max_by.
pub(super) fn top_id(scores: &[f32]) -> usize {
    #[cfg(target_feature = "avx512f")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ENABLED.get_or_init(|| std::env::var("AIOS_CPU_VECTOR_TOP").as_deref() == Ok("1")) {
            return vector(scores);
        }
    }
    scalar(scores)
}

fn scalar(scores: &[f32]) -> usize {
    assert!(scores.iter().all(|v| v.is_finite()));
    scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

#[cfg(target_feature = "avx512f")]
fn vector(scores: &[f32]) -> usize {
    use std::arch::x86_64::*;
    if scores.len() < 16 || scores.len() % 16 != 0 {
        return scalar(scores);
    }
    // SAFETY: complete groups of 16 floats, unaligned loads, native AVX-512F build.
    unsafe {
        let mut best = _mm512_set1_epi32(i32::MIN);
        let mask = _mm512_set1_epi32(i32::MAX);
        let mut greatest_abs = _mm512_setzero_si512();
        for group in scores.chunks_exact(16) {
            let bits = _mm512_loadu_si512(group.as_ptr().cast());
            greatest_abs = _mm512_max_epi32(greatest_abs, _mm512_and_si512(bits, mask));
            let flip = _mm512_srli_epi32::<1>(_mm512_srai_epi32::<31>(bits));
            best = _mm512_max_epi32(best, _mm512_xor_si512(bits, flip));
        }
        assert!(_mm512_reduce_max_epi32(greatest_abs) < 0x7f800000);
        let key = _mm512_reduce_max_epi32(best);
        let bits = key ^ (((key >> 31) as u32 >> 1) as i32);
        let target = _mm512_set1_epi32(bits);
        for (i, group) in scores.chunks_exact(16).enumerate().rev() {
            let hits = _mm512_cmpeq_epi32_mask(_mm512_loadu_si512(group.as_ptr().cast()), target);
            if hits != 0 {
                return i * 16 + 15 - hits.leading_zeros() as usize;
            }
        }
        unreachable!()
    }
}

#[cfg(all(test, target_feature = "avx512f"))]
mod tests {
    use super::*;
    #[test]
    fn same_order_including_ties_and_signed_zero() {
        for n in [3, 16, 32, 128, 248320] {
            let mut v: Vec<_> = (0..n).map(|i| -((i % 13 + 1) as f32)).collect();
            assert_eq!(vector(&v), scalar(&v));
            v[0] = 0.;
            v[n - 1] = -0.;
            assert_eq!(vector(&v), 0);
            v[0] = 42.;
            v[n - 1] = 42.;
            assert_eq!(vector(&v), n - 1);
        }
    }
    #[test]
    #[should_panic]
    fn rejects_nonfinite_even_if_it_does_not_win() {
        let mut scores = [1.; 32];
        scores[5] = f32::NEG_INFINITY;
        vector(&scores);
    }
}
