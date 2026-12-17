// Immutable for the lifetime of the benchmark process.
pub(super) fn pipe_mode() -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let f=std::env::var("FFN_PIPE").unwrap_or_default();
        let flags=match f.as_str(){
            ""|"base"=>0,"cache"=>1,"dynamic"=>2,"stream"=>4,"all"=>7,"lean"=>6,
            _=>panic!("unexpected FFN_PIPE value"),
        };
        if flags!=0 {assert!(shared_pick_supported() && cfg!(target_feature="avx2"));}
        eprintln!("FFN_PIPE={f} flags={flags}");
        flags
    })
}

#[derive(Clone)]
#[repr(C,align(64))]
pub(crate) struct Expanded {
    pairs:[[[[u8;32];2];16];4],
    scales:[[u8;16];8],mins:[[u8;16];8], d_f16:[u16;16], dm_f16:[u16;16],
}
impl From<&Q4_16x2> for Expanded {
    fn from(b:&Q4_16x2)->Self {
        let mut x=Self{pairs:[[[[0;32];2];16];4],scales:b.scales,mins:b.mins,d_f16:b.d_f16,dm_f16:b.dm_f16};
        for c in 0..4{for p in 0..16{for j in 0..32{
            x.pairs[c][p][0][j]=b.qs[c][p][j]&15;
            x.pairs[c][p][1][j]=b.qs[c][p][j]>>4;
        }}}
        x
    }
}
pub(super) fn expand_needed(rows:usize,cols:usize,six:bool)->bool{
    !six && matches!((rows,cols),(9728,2560)|(2560,9728)) && pipe_mode()&1!=0
}
impl Transposed {
    pub(super) fn expand(&mut self){
        let Self::Q4{blocks,cached,tiled:false,..}=self else{unreachable!()};
        assert!(cached.is_empty()&&!blocks.is_empty());
        *cached=blocks.iter().map(Expanded::from).collect();
        *blocks=Vec::new();
    }
}
// A width of zero denotes the original wide, unpack-once loop.
// Reuse the measured six-position Gate/Up tile at 24 and large widths.
// Avoid the six-position path on the long Down rows at 24.
fn width(n:usize,down:bool,adaptive:bool)->usize{
    if n<=8{return n;}
    if !adaptive{return if n<=32{8}else{0}}
    if down {
        if n>32 && n!=64{return 0}
        if n==9 || n==10 || n==17 || n==18 || n==32{return 6}
    } else if n>=22 && (n%6==0 || n>32){return 6}
    8
}

#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn project_tile(mat:&Transposed,rg:usize,a:&[Activation],w:usize,dst:&mut [__m512;64]){
    let Transposed::Q4{blocks,cached,nb,tiled:false,..}=mat else{unreachable!()};
    let range=rg*nb..(rg+1)*nb;
    if cached.is_empty(){
        unsafe {split_tile(&blocks[range],a,w,dst);}
    }else{
        unsafe {expanded_split_tile(&cached[range],a,w,dst);}
    }
}

#[target_feature(enable="avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn split_tile(group:&[Q4_16x2],a:&[Activation],w:usize,dst:&mut [__m512;64]){
    if w==0{unsafe{q4_group_wide(group,a,dst)};return;}
    let mut at=0;
    while at<a.len(){
        let left=a.len()-at;
        // Balance short remainders at 6-wide boundaries.
        let take=if w==6 && left==8{8}else if w==6 && left==7{7}else{w.min(left)};
        let part=&a[at..at+take];
        macro_rules! go{
            ($n:expr)=>{dst[at..at+take].copy_from_slice(&unsafe{q4_group_n::<$n>(group,&core::array::from_fn(|t|&part[t]))})}
        }
        match take{1=>go!(1),2=>go!(2),3=>go!(3),4=>go!(4),5=>go!(5),6=>go!(6),7=>go!(7),8=>go!(8),_=>unreachable!()}
        at+=take;
    }
}
