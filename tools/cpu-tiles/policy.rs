// One decision for a synchronized projection or fused group. No shared mutable state on workers.
use std::collections::HashMap as Map;
use std::time::Instant;
type Shape=(usize,usize,u8);
type Key=(u8,usize,[Shape;3]);

#[derive(Default)]
struct Trial {
    seen:usize, winner:usize, wins:[u64;3], samples:[[u64;6];3], commits:u64,
}
impl Trial{
    fn pick(&self,k:usize)->usize{
        let p=self.seen%384;
        if p>=k*6{return self.winner;}
        // Three normal and three reversed blocks cancel first/last order.
        if p/k%2==0{p%k}else{k-1-p%k}
    }
    fn observe(&mut self,k:usize,i:usize,ns:u64){
        let p=self.seen%384;
        self.seen+=1;
        self.wins[i]+=1;
        if p>=k*6{return}
        self.samples[i][p/k]=ns;
        if p+1==k*6{
            let mean=|mut a:[u64;6]|{a.sort_unstable();a[1..5].iter().sum::<u64>()};
            let times=self.samples.map(mean);
            let best=(0..k).min_by_key(|&x|times[x]).unwrap();
            self.winner=if times[best]*100<times[0]*97{best}else{0};
            self.commits+=1;
        }
    }
}
thread_local!{
    static LEARN:RefCell<Map<Key,Trial>>=RefCell::new(Map::new());
    static FFN:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static COUNTS:RefCell<[u64;9]>=const{RefCell::new([0;9])};
}
pub(super) fn reset_stats(){
    LEARN.with(|v|v.borrow_mut().clear());COUNTS.with(|v|v.replace([0;9]));FFN.with(|v|v.set(false));
}
pub(super) fn print_stats(){
    LEARN.with(|v|{
        let map=v.borrow();let mut freq=[0u64;3];let mut picked=[0usize;3];let mut completed=0;
        for r in map.values(){
            for i in 0..3{freq[i]+=r.wins[i];}
            if r.commits>0{picked[r.winner]+=1;}
            completed+=r.commits;
        }
        COUNTS.with(|c|eprintln!("TUNE {} {:?} {:?} {} {:?}",map.len(),freq,picked,completed,c.borrow()));
    });
}
pub(super) fn variant()->u8{
    static MODE:OnceLock<u8>=OnceLock::new();
    *MODE.get_or_init(||{
        let name=std::env::var("TILE_MODE").unwrap_or_else(|_|"off".into());
        let mode=match name.as_str(){
            "off"=>0,"att"=>1,"ffn"=>2,"shape"=>3,"learn"=>4,"share"=>5,"joint"=>6,_=>panic!("unknown mode"),
        };
        if mode!=0{assert!(shared_pick_supported() && cfg!(target_feature="avx2") && pipe_mode()==0);}
        eprintln!("TILE_MODE={name}");mode
    })
}
fn profile(mat:&Transposed)->Shape{
    match mat{
        Transposed::Q4{rows,nb,tiled:false,..}=>(*rows,nb*256,4),
        Transposed::Q6{rows,nb,..}=>(*rows,nb*256,6),
        _=>(0,0,0),
    }
}
pub(super) struct Session {
    pub codes:[u8;3], key:Key, sample:Option<(usize,usize,Instant)>,
}
impl Session {
    pub(super) fn start(mats:&[&Transposed],n:usize,kind:u8)->Self{
        let is_ffn=FFN.with(|x|{if kind!=0{x.set(kind==2);}x.get()});
        let mode=variant();
        let mut s=Self{codes:[0;3],key:(kind,n,[(0,0,0);3]),sample:None};
        if n<=8||mode==0||mats.len()>3||mode==1&&is_ffn||mode==2&&!is_ffn{return s}
        for (i,mat) in mats.iter().enumerate(){
            let shape=profile(mat);
            s.key.2[i]=shape;
            s.codes[i]=base(shape,n);
        }
        let mut choice=if mode==5{2}else{0};
        let k=if mode==6{3}else{2};
        if mode==4||mode==6{
            choice=LEARN.with(|v|v.borrow_mut().entry(s.key).or_default().pick(k));
        }
        COUNTS.with(|v|{
            let mut a=v.borrow_mut();
            for (i,w) in s.codes[..mats.len()].iter_mut().enumerate(){
                let bits=s.key.2[i].2;
                if choice==1{
                    *w=match (bits,*w){(4,6)=>8,(4,8)=>6,(4,0)=>6,(6,0)=>16,_=>0};
                }else if choice==2 && bits==4 && (*w==6||*w==8){
                    *w+=32;
                }
                a[is_ffn as usize]+=1;
                if *w!=0{a[2+is_ffn as usize]+=1;}
                if *w==38||*w==40{a[4+is_ffn as usize]+=1;}
                if *w==16{a[6]+=1;}
                if *w==6||*w==8{a[7]+=1;}
                if bits==4{a[8]+=1;}
            }
        });
        if mode==4||mode==6{s.sample=Some((k,choice,Instant::now()));}
        s
    }
}
impl Drop for Session{
    fn drop(&mut self){
        if let Some((k,i,t))=self.sample{
            let ns=t.elapsed().as_nanos() as u64;
            LEARN.with(|v|v.borrow_mut().get_mut(&self.key).unwrap().observe(k,i,ns));
        }
    }
}
pub(super) fn dispatch(mat:&Transposed,g0:usize,g1:usize,a:&[Activation],out:&mut [f32],stride:usize,code:u8){
    if code==0{return run_groups(mat,g0,g1,a,out,stride)}
    unsafe{match mat{
        Transposed::Q4{rows,..}=>pipe_down(mat,code as usize,*rows,g0,g1,a,out,stride),
        Transposed::Q6{blocks,nb,rows,..}=>{
            if *nb==38 && a.len()<=32{run_q6_wide(blocks,*nb,*rows,g0,g1,a,out,stride)}
            else{mul8(blocks,*nb,*rows,g0,g1,a,out,stride)}
        }
    }}
}
pub(super) fn dispatch_pair(g:&Transposed,u:&Transposed,g0:usize,g1:usize,a:&[Activation],out:&mut [f32],w:u8){
    if w==0{return run_swiglu_groups(g,u,g0,g1,a,out)}
    unsafe{pipe_gate(g,u,w as usize,w as usize,g.rows(),g0,g1,a,out)}
}
