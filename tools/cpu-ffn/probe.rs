#[test]
#[ignore]
fn ffn_tiles() {
    use std::{env,io::{Read,Seek,SeekFrom},time::Instant};
    assert!(has_avx512_vnni_hw());
    let mut model=File::open(env::var("FFN_FILE").unwrap()).unwrap();
    let mut pool=Pool::new(12).unwrap();
    let mut seed=86813u32;
    let mut next=||{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed>>24) as f32-128.};
    let mut load=|off:usize,n:usize|{let mut b=vec![0;n];model.seek(SeekFrom::Start(off as u64)).unwrap(); model.read_exact(&mut b).unwrap();b};
    let layers=crate::shared::layers().collect::<Vec<_>>();
    for kind in ["down6","gates","down4","vocab"] {
        let gate=kind=="gates";
        let vocab=kind=="vocab";
        let six=vocab||kind=="down6";
        let (_,offset,_,g,d)=layers[if six||gate{0}else{4}];
        let (rows,cols)=if gate {(9728,2560)} else if vocab {(12288,2560)} else {(2560,9728)};
        let bytes=rows*cols/256*if six{210}else{144};
        let buf=load(if vocab{crate::shared::EMB}else{offset+if gate{g}else{d}},bytes);
        let m=if six{Transposed::from_q6(&mut pool,&buf,rows,cols)}else{Transposed::from_q4(&mut pool,&buf,rows,cols)};
        let up=if gate{Some(Transposed::from_q4(&mut pool,&load(offset+g+14018560,bytes),rows,cols))}else{None};
        let acts:Vec<Activation>=(0..64).map(|_|{
            let mut a:Activation=unsafe{std::mem::zeroed()};
            a.quantize(&(0..cols).map(|_|next()).collect::<Vec<_>>());a
        }).collect();
        for &n in if six{&[8,5,6,7][..]}else{&[8,12,15,16,24,48,64][..]} {
            let mut out=vec![0f32;n*rows];
            let mut gold=Vec::new();
            let modes=if six{3}else{if n==8{2}else{3}};
            for round in 0..7 {
                for i in 0..modes {
                    let k=if round%2==0{i}else{modes-1-i};
                    TEST_MODE.store(k,std::sync::atomic::Ordering::Relaxed);
                    let start=Instant::now();
                    for _ in 0..4{
                        if let Some(ref u)=up{pool.run_swiglu_transposed(&acts[..n],&m,u,&mut out);}
                        else {pool.run_transposed(&m,&acts[..n],&mut out);}
                        std::hint::black_box(&out);
                    }
                    let us=start.elapsed().as_micros();
                    if gold.is_empty(){gold=out.clone();}
                    for (a,b) in out.iter().zip(&gold){assert_eq!(a.to_bits(),b.to_bits());}
                    println!("TILE {kind} {n} {k} {round} {us}");
                }
            }
        }
    }
}
