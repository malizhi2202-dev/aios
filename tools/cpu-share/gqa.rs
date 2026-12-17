// One KV vector is consumed by four queries. Keep each query's original
// dot-product reduction, softmax, and value accumulation order.
#[inline(always)]
fn expand_shared(src:&[u16],dst:&mut [f32;128]){
    assert_eq!(src.len(),128);
    #[cfg(all(target_arch="x86_64",target_feature="avx2",target_feature="f16c"))]
    unsafe {
        use core::arch::x86_64::*;
        let mut bad=_mm256_setzero_si256();
        let mask=_mm256_set1_epi16(0x7c00);
        for j in (0..128).step_by(16) {
            let x=_mm256_loadu_si256(src.as_ptr().add(j).cast());
            bad=_mm256_or_si256(bad,_mm256_cmpeq_epi16(_mm256_and_si256(x,mask),mask));
        }
        // The existing converter defines its own exponent-31 behavior.
        if _mm256_movemask_epi8(bad)==0 {
            for j in (0..128).step_by(8){
                let h=_mm_loadu_si128(src.as_ptr().add(j).cast());
                _mm256_storeu_ps(dst.as_mut_ptr().add(j),_mm256_cvtph_ps(h));
            }
            return;
        }
    }
    for (o,&h) in dst.iter_mut().zip(src){*o=f16_to_f32(h);}
}
#[cfg(test)]
#[test]
fn exact_shared_conversions(){
    let mut dst=[0.;128];
    for base in (0..65536usize).step_by(128){
        let src:[u16;128]=core::array::from_fn(|j|(base+j) as u16);
        expand_shared(&src,&mut dst);
        for (d,h) in dst.iter().zip(src){assert_eq!(d.to_bits(),f16_to_f32(h).to_bits());}
    }
}
