use aios_inference::host::{generic::GenericModel,KvStorage};
use std::time::Instant;
fn main(){
 std::thread::Builder::new().stack_size(32<<20).spawn(run).unwrap().join().unwrap()
}
fn run(){
 let a:Vec<_>=std::env::args().collect();
 let rows:Vec<Vec<u32>>=std::fs::read_to_string(&a[1]).unwrap().lines().map(|l|l.split_whitespace().map(|s|s.parse().unwrap()).collect()).collect();
 let open=|path:&str| {
 let mut m=GenericModel::open(std::path::Path::new(path),KvStorage::Fp16,None,8).unwrap();
 m.repack_fast();
 m
 };
 let mut m=open("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
 let mut d=open("models/Qwen3-0.6B-Q4_K_M.gguf");
 let h=&[151644,872,198];
 assert!(rows.iter().all(|r|r.starts_with(h)));
 m.generate_draft_verified(&mut d,&rows[0],4,3).unwrap();
 for (round,cache) in [false,true,true,false].into_iter().enumerate(){
 let p:&[u32]=if cache{h}else{&[]};
 let start=Instant::now();
 m.cache_prefix(p).unwrap();
 d.cache_prefix(p).unwrap();
 println!("round={round} prefix={} setup={}",p.len(),start.elapsed().as_secs_f64());
 for (i,r) in rows.iter().enumerate(){
 let t=Instant::now();
 let (ids,fwd,_,acc)=m.generate_draft_verified(&mut d,r,16,3).unwrap();
 println!("{round} {i} {} {} {fwd} {acc} {ids:?}",r.len(),t.elapsed().as_secs_f64());
 }
 }
}
