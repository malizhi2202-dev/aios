thread_local!{
 static TRACE:std::cell::RefCell<Option<(usize,std::time::Instant,Vec<Vec<u64>>)>>=const{std::cell::RefCell::new(None)};
}
pub fn begin_trace(cap:usize,n:usize){
    assert!((1..=64).contains(&cap));
    TRACE.with(|t|{let v=(0..n).map(|_|Vec::with_capacity(65)).collect();t.replace(Some((cap,std::time::Instant::now(),v)));});
}
fn mark(id:usize){
    TRACE.with(|t|if let Some((_,start,rows))=t.borrow_mut().as_mut(){rows[id].push(start.elapsed().as_micros()as u64);});
}
pub fn finish_trace()->Vec<Vec<u64>>{TRACE.with(|t|t.take().unwrap().2)}
