use aios_inference::{host::{Policy,Runtime},service::Service};
use std::{env,fs,io::{self,BufRead,Write},path::Path,time::Instant};
include!("questions.inc");
#[derive(Default)]
struct Row {input:usize,hit:usize,ws:u64,start:u64,end:u64,ids:Vec<u32>,ts:Vec<u64>,eos:bool}
fn run(){
 let args:Vec<_>=env::args().collect();
 let (m,mut rt)=Runtime::open(Path::new(&args[1]),Policy::Cpu,4096,3072,3).unwrap();
 // STATE
 let input=io::stdin();
 println!("READY");io::stdout().flush().unwrap();
 for cmd in input.lock().lines(){
  let cmd=cmd.unwrap();
  if cmd=="done"{break;}
  let a:Vec<_>=cmd.split(' ').collect();
  let kind=a[0];let c:usize=a[1].parse().unwrap();let n:usize=a[2].parse().unwrap();
  let source=if kind=="set"{fs::read_to_string("set.tsv").unwrap()}else{String::new()};
  let qs:Vec<_>=source.lines().skip(1).map(|l|l.split('\t').collect::<Vec<_>>()).collect();
  // INIT
  let mut rows:Vec<Row>=(0..n).map(|_|Row{ids:Vec::with_capacity(64),ts:Vec::with_capacity(64),..Row::default()}).collect();
  let mut sent=0;let mut finished=0;
  let mut steps=Vec::with_capacity(4096);
  let cpu0=rt.stats.cpu_rows;
  let start=Instant::now();
  while finished<n{
    while sent<n && sent-finished<c{
        let i=sent;let r=&mut rows[i];
        let (q,limit,ws)=match kind{
          "set"=>{let t=&qs[i%32];(t[6],t[3].parse().unwrap(),t[2].parse::<u64>().unwrap()+1000*(i/32) as u64)},
          "warm"=>(PROMPTS[i%8],8,100+i as u64),
          _=>(PROMPTS[i%8],64,1+i as u64),
        };
        let prev=(s.stats.input_tokens,s.stats.shared_tokens);
        r.start=start.elapsed().as_micros() as u64;r.ws=ws;
        s.submit(ws,i as u64,q.as_bytes(),limit).unwrap();
        r.input=s.stats.input_tokens-prev.0;r.hit=s.stats.shared_tokens-prev.1;sent+=1;
    }
    let st=&s.stats;let old=(st.evaluated_positions,st.proposed,st.accepted,st.forwards,st.mixed);
    let active=sent-finished;
    let t0=start.elapsed().as_micros() as u64;
    let ok=s.step(&mut rt,|e|{
        let t=start.elapsed().as_micros() as u64;
        let r=&mut rows[e.id as usize];assert_eq!(r.end,0);
        if let Some(token)=e.token{r.ids.push(token);r.ts.push(t);}
        if e.done{r.end=t;r.eos=e.token.is_none();finished+=1;}
    });assert!(ok);
    let t1=start.elapsed().as_micros() as u64;
    let st=&s.stats;
    steps.push([active as u64,(st.evaluated_positions-old.0)as u64,(st.proposed-old.1)as u64,(st.accepted-old.2)as u64,(st.forwards-old.3)as u64,(st.mixed-old.4)as u64,t0,t1]);
  }
  let us=start.elapsed().as_micros();
  let st=&s.stats;
  let mut log=format!("CASE\t{cmd}\t{us}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",st.forwards,st.evaluated_positions,st.proposed,st.accepted,rt.stats.cpu_rows-cpu0,st.peak,st.shared_tokens);
  // EXTRA
  use std::fmt::Write as _;
  for step in steps{writeln!(log,"STEP\t{step:?}").unwrap();}
  for (i,r) in rows.iter().enumerate(){
    let mut bytes=Vec::new();
    for id in &r.ids{let mut piece=[0;256];let k=s.decode(&[*id],&mut piece).unwrap();bytes.extend_from_slice(&piece[..k]);}
    writeln!(log,"ROW\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}",r.ws,r.input,r.hit,r.start,r.end,r.eos,r.ids,r.ts,String::from_utf8_lossy(&bytes)).unwrap();
  }
  println!("{log}END");io::stdout().flush().unwrap();
 }
 rt.report();
}
fn main(){std::thread::Builder::new().stack_size(16*1024*1024).spawn(run).unwrap().join().unwrap();}
