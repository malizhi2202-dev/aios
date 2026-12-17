//! Rolling CPU admission. Times include submission, prefill, verification and emission.
use aios_inference::{
    host::{Policy,Runtime,allocate_state}, service::{Admission,Service}, ModelState, look
};
use std::{env,fs,path::Path,time::Instant,fmt::Write};
struct Question<'a>{ws:u64,limit:usize,text:&'a [u8]}
#[derive(Clone,Copy,Debug)]
struct Job { c:usize, w:usize, d:usize, priced:bool, n:usize }
fn plan()->Vec<Job>{
    let mut jobs=vec![Job{c:1,w:8,d:7,priced:true,n:32}];
    for c in [8,12,16]{
        jobs.push(Job{c,w:c,d:7,priced:true,n:32});
        for w in match c { 8=>vec![12,16,24],12=>vec![16,24],_=>vec![24,32] } {
            for d in [1,3,7]{ jobs.push(Job{c,w,d,priced:false,n:32}); }
        }
        jobs.push(Job{c,w:if c==16{32}else{24},d:7,priced:true,n:32});
    }
    // The long run uses the same four cycles and isolated workspaces at all loads.
    let mut load=vec![];
    for c in [8,12,16,24,32,48,64]{
        load.push(Job{c,w:c,d:7,priced:true,n:128});
        if matches!(c,8|12|16|24|32|48){
            load.push(Job{c,w:(2*c).min(64),d:7,priced:true,n:128});
        }
    }
    // Interleave the two panels. Mirror the entire sequence on the second pass.
    for (i,j) in load.into_iter().enumerate(){jobs.insert(1+i*3,j);}
    jobs
}
#[derive(Default)]
struct Record {
    ws:u64,start:u128,inputs:usize,hits:usize,ids:Vec<u32>,times:Vec<u128>,finish:Option<u128>,
}
fn measure(state:&mut ModelState<8192>, data:&[u8], rt:&mut Runtime, qs:&[Question], job:Job)->String{
    let Job{c,w,d,priced,n}=job;
    assert!(c<=w && w<=64 && n>=c && d<=7);
    let mut s=Service::<8192,64,2048>::cpu_load(state,data,c);
    s.decode_cap=w;
    s.depth=d;
    s.priced=priced;
    let mut rows:Vec<_>=(0..n).map(|_|Record{ids:Vec::with_capacity(64),times:Vec::with_capacity(64),..Record::default()}).collect();
    let mut steps=Vec::with_capacity(8192);
    let mut sent=0;
    let mut done=0;
    let mut tokens=0;
    let cpu0=rt.stats.cpu_rows;
    let start=Instant::now();
    while done<n {
        let t0=start.elapsed().as_micros();
        while sent<n && sent-done<c {
            let q=&qs[sent%32];
            let r=&mut rows[sent];
            r.ws=q.ws+1000*(sent/32) as u64;
            let old=(s.stats.input_tokens,s.stats.shared_tokens);
            r.start=start.elapsed().as_micros();
            s.submit(r.ws,sent as u64,q.text,q.limit).unwrap();
            r.inputs=s.stats.input_tokens-old.0;
            r.hits=s.stats.shared_tokens-old.1;
            sent+=1;
        }
        let prev=(done,tokens,s.stats.evaluated_positions,s.stats.proposed,s.stats.accepted,s.stats.offered,s.stats.verified,s.stats.forwards,s.stats.mixed);
        let busy=s.step(rt,|e|{
            let t=start.elapsed().as_micros();
            let r=&mut rows[e.id as usize];assert!(r.finish.is_none());
            if let Some(id)=e.token{r.ids.push(id);r.times.push(t);tokens+=1;}
            if e.done{r.finish=Some(t);done+=1;}
        });
        assert!(busy);
        let st=&s.stats;
        steps.push([t0 as u64,start.elapsed().as_micros() as u64,sent as u64,prev.0 as u64,done as u64,
            (tokens-prev.1) as u64,(st.evaluated_positions-prev.2) as u64,(st.proposed-prev.3) as u64,
            (st.accepted-prev.4) as u64,(st.offered-prev.5) as u64,(st.verified-prev.6) as u64,
            (st.forwards-prev.7) as u64,(st.mixed-prev.8) as u64]);
    }
    let us=start.elapsed().as_micros();
    let st=&s.stats;
    assert_eq!(st.peak,c);
    let mut log=format!("CASE\t{c}\t{w}\t{d}\t{}\t{n}\t{tokens}\t{us}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}\n",
        usize::from(priced),st.forwards,st.evaluated_positions,st.proposed,st.accepted,st.offered,st.verified,
        st.head_ns,rt.stats.cpu_rows-cpu0,st.max_positions,st.depths);
    for step in steps {writeln!(log,"STEP\t{step:?}").unwrap();}
    for (i,r) in rows.iter().enumerate(){
        let stop=if r.ids.len()==qs[i%32].limit{"limit"}else{"eos"};
        let mut bytes=Vec::new();
        for &id in &r.ids {
            let mut part=[0;256];
            let k=s.decode(&[id],&mut part).unwrap();bytes.extend_from_slice(&part[..k]);
        }
        writeln!(log,"ROW\t{i}\t{}\t{}\t{}\t{}\t{}\t{stop}\t{:?}\t{:?}\t{:?}",
            r.ws,r.inputs,r.hits,r.start,r.finish.unwrap(),r.ids,r.times,String::from_utf8_lossy(&bytes)).unwrap();
    }
    log
}
// Cancellation, rejection, and KV checks under actual full occupancy.
fn stress(state:&mut ModelState<8192>, data:&[u8],rt:&mut Runtime,qs:&[Question]){
    let mut s=Service::<8192,64,2048>::cpu_load(state,data,64);
    s.decode_cap=64;
    for i in 0..64 {s.submit(i+100,i,qs[1].text,12).unwrap();}
    assert_eq!(s.submit(999,64,qs[3].text,8),Err(Admission::Busy));
    let mut outputs:Vec<Vec<u32>>=vec![vec![];65];
    while outputs[0].len()<3 {
        assert!(s.step(rt,|e|{
            assert!(!e.done);
            if let Some(id)=e.token{outputs[e.id as usize].push(id);}
        }));
    }
    assert!(!s.cancel(101,0));
    assert!(s.cancel(100,0));
    assert!(!s.cancel(100,0));
    s.submit(999,64,qs[1].text,12).unwrap();
    assert_eq!(s.stats.shared_tokens,0);
    let mut done=0;
    while s.step(rt,|e|{
        assert_ne!(e.id,0);
        if let Some(id)=e.token{outputs[e.id as usize].push(id);}
        if e.done{done+=1;}
    }){}
    assert_eq!(done,64);
    assert!(outputs[1..].iter().all(|ids|ids==&outputs[1]));
    assert!(outputs[1].starts_with(&outputs[0]));
    s.submit(999,65,qs[1].text,12).unwrap();
    let hits=s.stats.shared_tokens;
    assert!(hits>0);
    let mut replay=Vec::new();
    while s.step(rt,|e|{assert_eq!(e.id,65);if let Some(id)=e.token{replay.push(id);}}){}
    assert_eq!(outputs[1],replay);
    println!("STRESS busy=1 cancelled={:?} completed={done} cross=0 same={hits} replay={replay:?}",outputs[0]);
}
fn execute(){
    let args:Vec<_>=env::args().collect();
    let source=fs::read_to_string(&args[3]).unwrap();
    let qs:Vec<_>=source.lines().skip(1).enumerate().map(|(i,line)|{
        let v:Vec<_>=line.split('\t').collect();assert_eq!(v.len(),7);
        assert_eq!(v[1].parse::<usize>().unwrap(),i);
        Question{ws:v[2].parse().unwrap(),limit:v[3].parse().unwrap(),text:v[6].as_bytes()}
    }).collect();
    assert_eq!(qs.len(),32);
    look::init();look::switch(true);
    let (model,mut rt)=Runtime::open(Path::new(&args[1]),Policy::Cpu,4096,3072,3).unwrap();
    let mut state=allocate_state::<8192>();
    let reverse=env::var_os("REVERSE_ORDER").is_some();
    let stage=if reverse{"reverse"}else{"first"};
    let mut jobs=plan().into_iter().enumerate().collect::<Vec<_>>();
    if reverse{jobs.reverse();}
    // Pay model initialization and first-touch KV before starting any cell.
    stress(&mut state,model.bytes(),&mut rt,&qs);
    if env::var_os("SMOKE").is_some(){
        jobs=vec![(0,Job{c:8,w:16,d:7,priced:false,n:12}),(1,Job{c:12,w:24,d:3,priced:true,n:16})];
    }
    for (i,job) in jobs{
        let log=measure(&mut state,model.bytes(),&mut rt,&qs,job);
        let mut f=fs::OpenOptions::new().write(true).create_new(true).open(format!("{stage}-{i:02}.txt")).unwrap();
        std::io::Write::write_all(&mut f,log.as_bytes()).unwrap();
        println!("{i:02}\t{}",log.lines().next().unwrap());
    }
    rt.report();
}
fn main(){std::thread::Builder::new().stack_size(16*1024*1024).spawn(execute).unwrap().join().unwrap();}
