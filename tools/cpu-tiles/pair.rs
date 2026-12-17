// A pair of consecutive subtiles consumes the same unpacked 16-row stripe.
// Keep only the current 64-column stripe (2 KiB) on the worker stack.
// For the first half use the decoded vectors immediately. The second half
// reuses those vectors without touching the packed nibbles a second time.
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn paired_block<const W:usize>(blk:&Q4_16x2,bi:usize,a:&[Activation],tot:&mut [__m512]){
    let mask=_mm256_set1_epi8(15);
    let z=_mm512_setzero_si512();
    let mut dot=[[z;W];2];let mut bias=dot;
    let mut tmp=[[z;2];16];
    for c in 0..4{
        let mut lo=[z;W];let mut hi=lo;
        let base=256*bi+64*c;
        for p in 0..16{
            let q=unsafe{_mm256_load_si256(blk.qs[c][p].as_ptr().cast())};
            let l=_mm512_cvtepu8_epi16(_mm256_and_si256(q,mask));
            let h=_mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(q),mask));
            tmp[p]=[l,h];
            for t in 0..W{
                let x=unsafe{a.get_unchecked(t).q.as_ptr().add(base+2*p)};
                lo[t]=_mm512_dpwssd_epi32(lo[t],l,_mm512_set1_epi32(unsafe{x.cast::<i32>().read_unaligned()}));
                hi[t]=_mm512_dpwssd_epi32(hi[t],h,_mm512_set1_epi32(unsafe{x.add(32).cast::<i32>().read_unaligned()}));
            }
        }
        for side in 0..2{
            if side==1{
                lo=[z;W];hi=[z;W];
                for p in 0..16{
                    let [l,h]=tmp[p];
                    for t in 0..W{
                        let x=unsafe{a.get_unchecked(W+t).q.as_ptr().add(base+2*p)};
                        lo[t]=_mm512_dpwssd_epi32(lo[t],l,_mm512_set1_epi32(unsafe{x.cast::<i32>().read_unaligned()}));
                        hi[t]=_mm512_dpwssd_epi32(hi[t],h,_mm512_set1_epi32(unsafe{x.add(32).cast::<i32>().read_unaligned()}));
                    }
                }
            }
            let sl=_mm512_cvtepu8_epi32(unsafe{_mm_load_si128(blk.scales[2*c].as_ptr().cast())});
            let sh=_mm512_cvtepu8_epi32(unsafe{_mm_load_si128(blk.scales[2*c+1].as_ptr().cast())});
            let ml=_mm512_cvtepu8_epi32(unsafe{_mm_load_si128(blk.mins[2*c].as_ptr().cast())});
            let mh=_mm512_cvtepu8_epi32(unsafe{_mm_load_si128(blk.mins[2*c+1].as_ptr().cast())});
            for t in 0..W{
                let sums=&unsafe{a.get_unchecked(side*W+t)}.sums;
                let s=_mm512_set1_epi32(unsafe{*sums.get_unchecked(8*bi+2*c)});
                let u=_mm512_set1_epi32(unsafe{*sums.get_unchecked(8*bi+2*c+1)});
                dot[side][t]=_mm512_add_epi32(dot[side][t],_mm512_add_epi32(_mm512_mullo_epi32(sl,lo[t]),_mm512_mullo_epi32(sh,hi[t])));
                bias[side][t]=_mm512_add_epi32(bias[side][t],_mm512_add_epi32(_mm512_mullo_epi32(ml,s),_mm512_mullo_epi32(mh,u)));
            }
        }
    }
    let d=_mm512_cvtph_ps(unsafe{_mm256_load_si256(blk.d_f16.as_ptr().cast())});
    let m=_mm512_cvtph_ps(unsafe{_mm256_load_si256(blk.dm_f16.as_ptr().cast())});
    for side in 0..2{for t in 0..W{
        let x=_mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dot[side][t]),d),_mm512_mul_ps(_mm512_cvtepi32_ps(bias[side][t]),m));
        let r=&mut tot[side*W+t];*r=_mm512_add_ps(*r,x);
    }}
}

#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn paired_tile<const W:usize>(group:&[Q4_16x2],a:&[Activation],dst:&mut [__m512;64]){
    let mut pos=0;
    while pos+2*W<=a.len(){
        let part=&a[pos..pos+2*W];
        let y=&mut dst[pos..pos+2*W];
        y.fill(_mm512_setzero_ps());
        for (bi,b) in group.iter().enumerate(){unsafe{paired_block::<W>(b,bi,part,y);}}
        for i in 0..2*W{y[i]=_mm512_mul_ps(y[i],_mm512_set1_ps(part[i].step));}
        pos+=2*W;
    }
    if pos<a.len(){
        let rest=&a[pos..];
        let mut y=[_mm512_setzero_ps();64];
        if rest.len()>8{unsafe{q4_group_wide(group,rest,&mut y)}}
        else{unsafe{split_tile(group,rest,8,&mut y)}}
        dst[pos..a.len()].copy_from_slice(&y[..rest.len()]);
    }
}
