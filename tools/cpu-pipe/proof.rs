#[cfg(all(test,target_feature="avx2"))]
#[test]
fn pipe_exact(){
    assert!(shared_pick_supported());
    let mut pool=Pool::new(4).unwrap();
    let flags=pipe_mode();
    let mut seed=191067u32;
    let mut next=||{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);(seed>>24)as u8};
    let mut weights=||{
        let mut buf:Vec<u8>=(0..9728*10*144).map(|_|next()).collect();
        for b in buf.chunks_exact_mut(144){b[..4].copy_from_slice(&[0,0x29,0,0x24]);}
        buf
    };
    let mut pair=|r,c|{
        let raw=weights();
        let src=Transposed::from_q4(&mut pool,&raw,r,c);
        let mut dst=Transposed::from_q4(&mut pool,&raw,r,c);
        if flags&1!=0{dst.expand();}
        (src,dst)
    };
    let (g,g1)=pair(9728,2560);
    let (u,u1)=pair(9728,2560);
    let (d,d1)=pair(2560,9728);
    let a:Vec<Activation>=(0..64).map(|i|{
        let mut v:Activation=unsafe{std::mem::zeroed()};
        v.quantize(&(0..2560).map(|_|if i==0{0.}else{next()as f32-128.}).collect::<Vec<_>>());
        v
    }).collect();
    for n in 1..=64 {
        let mut gold=vec![0f32;n*9728];
        let mut y=gold.clone();
        let mut t=a[..n].to_vec();let mut b=t.clone();
        // Use unmodified narrow and wide paths directly, even for dynamic mode.
        if let (Transposed::Q4{blocks:gb,..},Transposed::Q4{blocks:ub,..})=(&g,&u){
            if n<=8{run_swiglu_groups_avx512(&g,&u,0,608,&t,&mut gold);}
            else if n<=32{unsafe{run_swiglu_wide8(gb,ub,10,9728,0,608,&t,&mut gold)}}
            else{unsafe{run_swiglu_wide(gb,ub,10,9728,0,608,&t,&mut gold)}}
        }
        if flags&4!=0{stream(&mut pool,&g1,&u1,&mut b,&mut y);}
        else{pool.run_swiglu_transposed(&b,&g1,&u1,&mut y);}
        for i in 0..n{
            let r=i*9728..(i+1)*9728;
            t[i].quantize(&gold[r.clone()]);
            if flags&4==0{b[i].quantize(&y[r]);}
            assert_eq!(t[i].step.to_bits(),b[i].step.to_bits(),"step at {n}/{i}");
            assert_eq!(t[i].q,b[i].q);assert_eq!(t[i].sums,b[i].sums);
        }
        assert!(gold.iter().zip(&y).all(|(a,b)|a.to_bits()==b.to_bits()),"SwiGLU {n}");
        let mut z=vec![0f32;2560*n];let mut ref_z=z.clone();
        if let Transposed::Q4{blocks,..}=&d{
            if n<=8{run_groups_avx512(&d,0,160,&t,&mut ref_z,2560);}
            else if n<=32{unsafe{run_q4_wide8(blocks,38,2560,0,160,&t,&mut ref_z,2560)}}
            else{unsafe{run_q4_wide(blocks,38,2560,0,160,&t,&mut ref_z,2560)}}
        }
        pool.run_transposed(&d1,&b,&mut z);
        assert!(z.iter().zip(&ref_z).all(|(a,b)|a.to_bits()==b.to_bits()),"Down {n}");
    }
    eprintln!("checked flags={flags} seed=191067 widths=1..64");
}
