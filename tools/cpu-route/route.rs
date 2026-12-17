// Codes 0, 6, 8, 16, 32 denote baseline, Q4 tile, Q4 tile, Q6 alternate and fused peak.
impl Transposed {
    fn table(&self)->&[u8;65] {
        match self {Self::Q4{route,..}|Self::Q6{route,..}=>route}
    }
    fn table_mut(&mut self)->&mut [u8;65] {
        match self {Self::Q4{route,..}|Self::Q6{route,..}=>route}
    }
    pub(super) fn attach(&mut self,offset:usize) {
        static MAP:OnceLock<Vec<u8>>=OnceLock::new();
        let map=MAP.get_or_init(||{
            let Some(file)=std::env::var_os("ROUTE_MAP") else{return vec![]};
            let x=std::fs::read(file).unwrap();
            assert_eq!(x.len(),252*65);
            assert!(shared_pick_supported() && cfg!(target_feature="avx2") && pipe_mode()==0);
            eprintln!("route_enabled entries={}",x.iter().filter(|&&v|v>0).count());
            x
        });
        if map.is_empty()||offset==crate::shared::EMB{return;}
        for (l,base,_,gate,down) in crate::shared::layers(){
            for (m,rel) in [7383552,0,13282304,1485312,gate,gate+14018560,down].into_iter().enumerate(){
                if base+rel!=offset{continue}
                let id=7*l+m;
                let six=matches!(self,Self::Q6{..});
                for (n,&v) in map[id*65..(id+1)*65].iter().enumerate(){
                    assert!(v==0 || (v==32 && m==4 && n>0 && n<=8) ||
                        (n>8 && if six {v==16} else {v==6||v==8}));
                    self.table_mut()[n]=v;
                }
                return
            }
        }
        panic!("unknown projection {offset}")
    }
    pub(super) fn use_stream(&self,n:usize)->bool{self.table()[n]==32}
}

#[inline]
fn try_route(mat:&Transposed,g0:usize,g1:usize,a:&[Activation],out:&mut [f32],stride:usize)->bool{
    let v=mat.table()[a.len()];
    if v==0{return false;}
    unsafe{
        match mat{
            Transposed::Q4{rows,..}=>{
                debug_assert!(v==6||v==8);
                pipe_down(mat,v as usize,*rows,g0,g1,a,out,stride);
            }
            Transposed::Q6{blocks,nb,rows,..}=>{
                debug_assert_eq!(v,16);
                if *nb==38 && a.len()<=32{run_q6_wide(blocks,*nb,*rows,g0,g1,a,out,stride)}
                else{mul8(blocks,*nb,*rows,g0,g1,a,out,stride)}
            }
        }
    }
    true
}
