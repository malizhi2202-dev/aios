#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn exp_ps_512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    unsafe {
        use std::arch::x86_64::*;
        let hi = _mm512_set1_ps(88.3762626647949);
        let lo = _mm512_set1_ps(-88.3762626647949);
        let x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
        let n = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634)));
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4), r);
        let mut p = _mm512_set1_ps(1.9875691500e-4);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1));
        p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
        p = _mm512_add_ps(p, _mm512_set1_ps(1.0));
        let ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
        let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(ni));
        _mm512_mul_ps(p, pow2n)
    }
}
#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn sigmoid_ps_512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    unsafe {
        use std::arch::x86_64::*;
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
        _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_512(neg)))
    }
}
#[inline]
fn mix_gate_post(part: &mut [f32], hs: &[f32]) {
    assert_eq!(part.len(), hs.len());
    #[cfg(target_feature = "avx512f")]
    {
        unsafe {
            use std::arch::x86_64::*;
            let q = _mm512_set1_ps(0.25);
            let n16 = part.len() & !15;
            let mut idx = 0;
            while idx < n16 {
                let vv = _mm512_loadu_ps(part.as_ptr().add(idx));
                let vh = _mm512_loadu_ps(hs.as_ptr().add(idx));
                let res = _mm512_mul_ps(_mm512_mul_ps(sigmoid_ps_512(vv), vh), q);
                _mm512_storeu_ps(part.as_mut_ptr().add(idx), res);
                idx += 16;
            }
            // Projection workers may split a gate at any lane. Keep the tail
            // on the same sigmoid approximation as all complete vectors.
            if n16 < part.len() {
                let mask = ((1u32 << (part.len() - n16)) - 1) as u16;
                let vv = _mm512_maskz_loadu_ps(mask, part.as_ptr().add(n16));
                let vh = _mm512_maskz_loadu_ps(mask, hs.as_ptr().add(n16));
                let res = _mm512_mul_ps(_mm512_mul_ps(sigmoid_ps_512(vv), vh), q);
                _mm512_mask_storeu_ps(part.as_mut_ptr().add(n16), mask, res);
            }
        }
        return;
    }
    #[cfg(not(target_feature = "avx512f"))]
    for (v, &h) in part.iter_mut().zip(hs) {
        *v = sigmoid(*v) * h * 0.25
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
    #[test]
    fn mix_gate_bits_ignore_worker_boundaries() {
        let values: Vec<_> = (0..2048).map(|i| (i as f32 - 1024.) / 71.).collect();
        let h: Vec<_> = (0..2048).map(|i| (i % 31) as f32 / 11. - 1.).collect();
        let mut expected = values.clone();
        mix_gate_post(&mut expected, &h);
        for size in (1..=33).chain([128, 171, 205, 256, 342]) {
            let mut actual = values.clone();
            for (part, hs) in actual.chunks_mut(size).zip(h.chunks(size)) {
                mix_gate_post(part, hs);
            }
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "worker slice {size}");
            }
        }
    }

