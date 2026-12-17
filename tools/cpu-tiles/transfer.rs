use aios_inference::{host::{self,generic::GenericModel},precision::KvStorage};
use std::{env,fs,path::Path,time::Instant,io::{BufRead,Write}};
fn run(){
    let args:Vec<_>=env::args().collect();
    let mut model=GenericModel::open(Path::new(&args[1]),KvStorage::Fp16,None,12).unwrap();
    let mats=model.repack_fast();
    let cfg=&model.config;
    eprintln!("gguf {} layers={} hidden={} ffn={} repacked={mats}",cfg.arch,cfg.num_layers,cfg.hidden_size,cfg.ffn_size);
    assert!(mats>0);
    let src=fs::read_to_string("prompts.tsv").unwrap();
    let qs:Vec<Vec<u32>>=src.lines().map(|line|line.split_whitespace().map(|x|x.parse().unwrap()).collect()).collect();
    let limits:Vec<usize>=fs::read_to_string("set.tsv").unwrap().lines().skip(1).map(|l|l.split('\t').nth(3).unwrap().parse().unwrap()).collect();
    println!("READY");std::io::stdout().flush().unwrap();
    for cmd in std::io::stdin().lock().lines(){
        let cmd=cmd.unwrap();if cmd=="done"{break}
        let p:Vec<_>=cmd.split_whitespace().collect();
        let slots:usize=p[1].parse().unwrap();let count:usize=p[2].parse().unwrap();
        let input:Vec<&[u32]>=(0..count).map(|i|qs[i%32].as_slice()).collect();
        let lim:Vec<usize>=(0..count).map(|i|if p[0]=="warm"{4}else{limits[i%32]}).collect();
        model.reset();host::reset_policy();
        host::generic::begin_trace(slots,count);
        let start=Instant::now();
        let (out,steps)=model.generate_batch_concurrent(&input,&lim).unwrap();
        let us=start.elapsed().as_micros();
        let stamps=host::generic::finish_trace();
        host::policy_stats();
        println!("CASE\t{cmd}\t{us}\t{steps}");
        for (i,ids) in out.iter().enumerate(){
            assert_eq!(ids.len(),lim[i]);assert_eq!(stamps[i].len(),ids.len()+1);
            println!("ROW\t{i}\t{}\t{ids:?}\t{:?}",input[i].len(),stamps[i]);
        }
        println!("END");std::io::stdout().flush().unwrap();
    }
}
fn main(){std::thread::Builder::new().stack_size(32*1024*1024).spawn(run).unwrap().join().unwrap();}
