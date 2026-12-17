// Each worker owns the same disjoint 16-row groups for Gate and Up.
// Only post-SwiGLU values leave the worker. The scale of a Down input
// depends on all 9728 entries, so keep the barrier before quantization.
#[cfg(target_feature="avx2")]
#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn stream_rows(gate:&Transposed,up:&Transposed,g0:usize,g1:usize,act:&[Activation],
                      out:*mut f32,peaks:&mut [f32;64],w:usize){
    let mut g=[_mm512_setzero_ps();64];
    let mut u=g;
    let mut mx=[_mm256_set1_ps(1e-16);64];
    let abs=_mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    let one=_mm256_set1_ps(1.);
    for rg in g0..g1 {
        unsafe {
            project_tile(gate,rg,act,w,&mut g);
            project_tile(up,rg,act,w,&mut u);
        }
        for i in 0..act.len(){
            let ptr=unsafe{out.add(i*9728+16*rg)};
            for part in 0..2{
                let x=if part==0{_mm512_castps512_ps256(g[i])}else{_mm512_extractf32x8_ps::<1>(g[i])};
                let y=if part==0{_mm512_castps512_ps256(u[i])}else{_mm512_extractf32x8_ps::<1>(u[i])};
                let e=unsafe{crate::shared::exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(),x))};
                let v=_mm256_mul_ps(_mm256_div_ps(x,_mm256_add_ps(one,e)),y);
                mx[i]=_mm256_max_ps(mx[i],_mm256_and_ps(abs,v));
                unsafe{_mm256_storeu_ps(ptr.add(8*part),v);}
            }
        }
    }
    for i in 0..act.len(){
        let mut a=[0f32;8];
        unsafe{_mm256_storeu_ps(a.as_mut_ptr(),mx[i]);}
        peaks[i]=a.into_iter().fold(1e-16f32,f32::max);
    }
}
#[cfg(target_feature="avx2")]
pub(super) fn stream(pool:&mut Pool,gate:&Transposed,up:&Transposed,act:&mut [Activation],out:&mut [f32]){
    let n=act.len();
    assert!(shared_pick_supported()&&(1..=64).contains(&n));
    assert_eq!((gate.rows(),up.rows(),out.len()),(9728,9728,9728*n));
    let workers=pool.dispatch_threads(n);
    let w=width(n,false,pipe_mode()&2!=0);
    let mut peaks=[[0f32;64];64];
    let p=peaks.as_mut_ptr() as usize;
    let o=out.as_mut_ptr() as usize;
    pool.scope(workers,|id,nt|{
        let (a,b)=(608*id/nt,608*(id+1)/nt);
        unsafe{stream_rows(gate,up,a,b,act,o as *mut f32,&mut *(p as *mut [f32;64]).add(id),w);}
    });
    let qp=act.as_mut_ptr() as usize;
    let finish=|id:usize,nt:usize|{
        for i in n*id/nt..n*(id+1)/nt{
            let peak=peaks[..workers].iter().map(|a|a[i]).fold(1e-16f32,f32::max);
            unsafe{(&mut *(qp as *mut Activation).add(i)).quantize_peak(&out[i*9728..(i+1)*9728],peak);}
        }
    };
    if n==1{finish(0,1);}else{pool.scope(n,finish);}
}
