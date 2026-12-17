// Timing calibration only. No generated output is used by the chain predictor.
use aios_inference::{host::{Policy,Runtime,server_state},service::Service};
use std::{env,fs,path::Path,time::Instant};
fn main(){
 let args: Vec<_>=env::args().collect();
 let (model,mut rt)=Runtime::open(Path::new(&args[1]),Policy::Cpu,4096,3072,3).unwrap();
 let set=fs::read_to_string(&args[2]).unwrap();
 let q=set.lines().nth(2).unwrap().split('\t').nth(6).unwrap().as_bytes();
 let mut state=server_state();
 for (pass,n) in [3,1,2,3,4,5,6,7,8,8,7,6,5,4,3,2,1].into_iter().enumerate(){
  let mut s=Service::new(&mut state,model.bytes());
  s.speculative=false;
  for j in 0..n {s.submit(1+j as u64,j as u64,q,24).unwrap();}
  let mut samples=Vec::new();
  loop {
   let before=(s.stats.forwards,s.stats.evaluated_positions);
   let start=Instant::now();
   let active=s.step(&mut rt,|_|{});
   let us=start.elapsed().as_micros();
   if s.stats.forwards==before.0+1 && s.stats.evaluated_positions==before.1+n {samples.push(us);}
   if !active || samples.len()>=16 {break;}
  }
  assert!(samples.len()>=5);
  println!("WIDTH\t{pass}\t{n}\t{samples:?}");
 }
 rt.report();
}
