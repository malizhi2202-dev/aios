#[cfg(test)]
#[test]
fn pair_exact(){
    assert!(shared_pick_supported());
    let mut pool=Pool::new(4).unwrap();
    let mut seed=34051233u32;
    let mut rng=||{seed=seed.wrapping_mul(1664525).wrapping_add(1013904223);(seed>>24) as u8};
    let mut compared=0;
    for (rows,cols) in [(48,256),(256,1024),(512,2048),(1024,3072),(2560,9728),(9728,2560),(4096,2560),(2560,4096)]{
        let mut raw:Vec<u8>=(0..rows*cols/256*144).map(|_|rng()).collect();
        for chunk in raw.chunks_exact_mut(144){chunk[..4].copy_from_slice(&[3,0x22,4,0x23]);}
        let mat=Transposed::from_q4(&mut pool,&raw,rows,cols);
        let a:Vec<Activation>=(0..64).map(|i|{
            let mut v:Activation=unsafe{std::mem::zeroed()};
            v.quantize(&(0..cols).map(|_|if i==0{0.}else{rng()as f32-128.}).collect::<Vec<_>>());v
        }).collect();
        for n in 1..=64{
            let mut gold=vec![0.;n*rows];let mut y=gold.clone();
            let groups=mat.groups().min(5);
            run_groups(&mat,0,groups,&a[..n],&mut gold,rows);
            for w in [6,8,38,40]{
                y.fill(f32::NAN);dispatch(&mat,0,groups,&a[..n],&mut y,rows,w);
                for i in 0..n{
                    let r=i*rows..i*rows+16*groups;
                    assert!(gold[r.clone()].iter().zip(&y[r]).all(|(x,y)|x.to_bits()==y.to_bits()),"{rows} {cols} {n} {w}");
                    compared+=16*groups;
                }
            }
        }
    }
    eprintln!("shared outputs={compared} seed=34051233 widths=1..64");
}
