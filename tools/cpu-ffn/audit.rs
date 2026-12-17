// Only one controlling service thread is used in this diagnostic binary.
static NEW_PATH: std::sync::atomic::AtomicBool=std::sync::atomic::AtomicBool::new(true);
std::thread_local!{static TIMES: std::cell::RefCell<[[[u64;5];33];4]>=const{std::cell::RefCell::new([[[0;5];33];4])};}
fn compare_ffn<T:Copy+Default+IntoBits>(kind:usize,n:usize,out:&mut [T],mut kernel:impl FnMut(&mut [T])){
    let first=TIMES.with(|a|a.borrow()[kind][n][0]%2==0);
    let mut other=vec![T::default();out.len()];
    let mut run=|new:bool,y:&mut[T]|{
        NEW_PATH.store(new,std::sync::atomic::Ordering::SeqCst);
        let t=std::time::Instant::now();
        kernel(y);
        t.elapsed().as_nanos() as u64
    };
    let (old,new)=if first{(run(false,&mut other),run(true,out))}
        else{let ns=run(true,out);(run(false,&mut other),ns)};
    NEW_PATH.store(true,std::sync::atomic::Ordering::SeqCst);
    for (i,(x,y)) in other.iter().zip(out.iter()).enumerate(){
        assert_eq!(x.bits(),y.bits(),"kind {kind} batch {n} lane {i}");
    }
    TIMES.with(|a|{
        let r=&mut a.borrow_mut()[kind][n];
        let off=if first{1}else{3};
        r[0]+=1;r[off]+=old;r[off+1]+=new;
    });
}
trait IntoBits{fn bits(&self)->u32;}
impl IntoBits for f32{fn bits(&self)->u32{self.to_bits()}}
impl IntoBits for u32{fn bits(&self)->u32{*self}}
pub fn flush_ffn(){
    TIMES.with(|a|{
        for (k,rows) in a.borrow().iter().enumerate(){
            for (n,r) in rows.iter().enumerate(){
                if r[0]!=0{eprintln!("PAIR {k} {n} {r:?}");}
            }
        }
        eprintln!("PAIRS_END");
        *a.borrow_mut()=[[[0;5];33];4];
    });
}
