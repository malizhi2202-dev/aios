// One scaled unpack per Q6 pair for the whole tile. 64 products per
// i32 lane are bounded by 64*8191*32*128. Widen before adding the
// next 64, and keep the reference order of all floating operations.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn scaled<const N:usize>(group:&[Q6_16x2], a:&[&Activation;N])->[__m512;N] {
    let mut tot=[_mm512_setzero_ps();N];
    let mask=_mm256_set1_epi8(15);
    let high=_mm256_set1_epi8(48);
    let zero=_mm512_set1_epi16(32);
    for (bi,blk) in group.iter().enumerate() {
        let mut lo=[_mm512_setzero_si512();N];
        let mut hi=lo;
        for half in 0..2 {
            for sub in 0..2 {
                let mut acc=[_mm512_setzero_si512();N];
                let scale=|j:usize| unsafe {
                    let p=blk.scales[half*8+sub+2*j].as_ptr();
                    let x=_mm512_cvtepi8_epi32(_mm_load_si128(p.cast()));
                    _mm512_mask_blend_epi16(0xaaaaaaaa,x,_mm512_slli_epi32::<16>(x))
                };
                let (s0,s1,s2,s3)=(scale(0),scale(1),scale(2),scale(3));
                for dp in 0..8 {
                    let pair=&blk.q[half][sub][dp];
                    let u=unsafe{_mm256_load_si256(pair[0].as_ptr().cast())};
                    let v=unsafe{_mm256_load_si256(pair[1].as_ptr().cast())};
                    let h=unsafe{_mm256_load_si256(pair[2].as_ptr().cast())};
                    let base=bi*256+half*128+sub*16+2*dp;
                    macro_rules! dot {
                        ($x:expr,$y:expr,$s:expr,$d:expr) => {{
                            let q=_mm256_or_si256(_mm256_and_si256($x,mask),_mm256_and_si256($y,high));
                            let w=_mm512_mullo_epi16(_mm512_sub_epi16(_mm512_cvtepu8_epi16(q),zero),$s);
                            for t in 0..N {
                                let x=unsafe{a[t].q.as_ptr().add(base+$d).cast::<i32>().read_unaligned()};
                                acc[t]=_mm512_dpwssd_epi32(acc[t],w,_mm512_set1_epi32(x));
                            }
                        }};
                    }
                    dot!(u,_mm256_slli_epi16::<4>(h),s0,0);
                    dot!(v,_mm256_slli_epi16::<2>(h),s1,32);
                    dot!(_mm256_srli_epi16::<4>(u),h,s2,64);
                    dot!(_mm256_srli_epi16::<4>(v),_mm256_srli_epi16::<2>(h),s3,96);
                }
                for i in 0..N {
                    lo[i]=_mm512_add_epi64(lo[i],_mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc[i])));
                    hi[i]=_mm512_add_epi64(hi[i],_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc[i])));
                }
            }
        }
        let d=_mm512_cvtph_ps(unsafe{_mm256_load_si256(blk.d_f16.as_ptr().cast())});
        for i in 0..N {
            let v=_mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtepi64_ps(lo[i])),_mm512_cvtepi64_ps(hi[i]),1);
            tot[i]=_mm512_add_ps(tot[i],_mm512_mul_ps(v,d));
        }
    }
    for i in 0..N {tot[i]=_mm512_mul_ps(tot[i],_mm512_set1_ps(a[i].step));}
    tot
}
