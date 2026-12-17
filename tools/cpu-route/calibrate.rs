// Timed full matrix products on actual repacked weights. Never look at benchmark prompts.
pub(super) fn calibrate(pool:&mut Pool,data:&[u8]){
    use std::time::Instant;
    assert!(shared_pick_supported() && pipe_mode()==0);
    let mut seed=29101993u32;
    let mut make=|cols:usize|->Vec<Activation>{
        (0..64).map(|i|{
            let mut a:Activation=unsafe{std::mem::zeroed()};
            let x:Vec<f32>=(0..cols).map(|_|{
                seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i==3 {0.}else{(seed>>23) as f32-256.}
            }).collect();
            a.quantize(&x);a
        }).collect()
    };
    let h=make(2560);let q=make(4096);let f=make(9728);
    let mut total=0usize;
    for (layer,offset,six,gate,down) in crate::shared::layers(){
        let mut pair=Vec::new();
        for (m,(rel,r,c,s)) in [(7383552,4096,2560,false),(0,1024,2560,false),(13282304,1024,2560,six),
            (1485312,2560,4096,false),(gate,9728,2560,false),(gate+14018560,9728,2560,false),(down,2560,9728,six)].into_iter().enumerate(){
            let start=offset+rel;
            let raw=&data[start..start+r*c/256*if s{210}else{144}];
            let mut mat=if s{Transposed::from_q6(pool,raw,r,c)}else{Transposed::from_q4(pool,raw,r,c)};
            let id=layer*7+m;
            let a=match c{2560=>&h,4096=>&q,_=>&f};
            let mut y=vec![0f32;r*64];let mut gold=y.clone();
            for n in 9..=64 {
                let measured=matches!(n,10|12|16|20|24|32|40|48|56|64);
                if !measured && layer!=0 && layer!=4{continue}
                let default_tile=matches!(m,4|5)&&n<=32;
                let modes:&[u8]=if s{&[0,16]}else if default_tile||(m==6&&n<=32){&[0,6]}else{&[0,6,8]};
                for k in 0..if measured{5}else{1}{
                    for j in 0..modes.len(){
                        let code=modes[if k%2==1{modes.len()-1-j}else{j}];
                        mat.table_mut()[n]=if default_tile&&code==0{8}else{code};
                        let now=Instant::now();
                        pool.run_transposed(&mat,&a[..n],&mut y[..r*n]);
                        let ns=now.elapsed().as_nanos();
                        if k==0&&code==0{gold[..r*n].copy_from_slice(&y[..r*n]);}
                        else{
                            assert!(gold[..r*n].iter().zip(&y).all(|(x,y)|x.to_bits()==y.to_bits()),"mismatch {id} {n} {code}");
                            total+=r*n;
                        }
                        if k>0{println!("{id} {n} {code} {k} {ns}");}
                    }
                }
                mat.table_mut()[n]=0;
            }
            if m==4||m==5{pair.push(mat);}
        }
        let (g,u)=(&pair[0],&pair[1]);
        // Include activation quantization in both timings.
        for n in 1..=8{
            let mut y=vec![0f32;n*9728];let mut gold=y.clone();
            let mut reference=h[..n].to_vec();
            for k in 0..7{
                for j in 0..2{
                    let code=if (j+k)%2==0{0}else{32};
                    let mut a=h[..n].to_vec();
                    let t=Instant::now();
                    if code==0{
                        pool.run_swiglu_transposed(&a,g,u,&mut y);
                        let ptr=a.as_mut_ptr() as usize;
                        let work=|i:usize,p:usize|for b in n*i/p..n*(i+1)/p{
                            unsafe{(&mut *(ptr as *mut Activation).add(b)).quantize(&y[9728*b..9728*(b+1)]);}
                        };
                        if n==1{work(0,1)}else{pool.scope(n,work);}
                    }else{stream(pool,g,u,&mut a,&mut y);}
                    let ns=t.elapsed().as_nanos();
                    if k==0&&code==0{gold.copy_from_slice(&y);reference=a;}
                    else{
                        assert!(gold.iter().zip(&y).all(|(x,y)|x.to_bits()==y.to_bits()));
                        for (x,y) in a.iter().zip(&reference){
                            assert_eq!(x.step.to_bits(),y.step.to_bits());assert_eq!(x.q,y.q);assert_eq!(x.sums,y.sums);
                        }
                        total+=n*9728;
                    }
                    if k>0{println!("{} {n} {code} {k} {ns}",layer*7+4);}
                }
            }
        }
        // Check mixed Gate and Up paths together, including tail tiles.
        if layer==0{
            for n in 9..=64{
                let mut gold=vec![0f32;n*9728];let mut y=gold.clone();
                pool.run_swiglu_transposed(&h[..n],&pair[0],&pair[1],&mut gold);
                for (x,z) in [(6,0),(0,8),(6,8),(8,6)]{
                    pair[0].table_mut()[n]=x;pair[1].table_mut()[n]=z;
                    pool.run_swiglu_transposed(&h[..n],&pair[0],&pair[1],&mut y);
                    assert!(gold.iter().zip(&y).all(|(x,y)|x.to_bits()==y.to_bits()));total+=y.len();
                }
            }
        }
        eprintln!("calibrated layer={layer} cumulative_exact={total}");
    }
}
