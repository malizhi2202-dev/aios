mod split;
use std::{os::windows::fs::{OpenOptionsExt,FileExt},fs::File,sync::{Arc,mpsc::sync_channel},thread,time::Instant};
const LO:usize=2048*544;
fn open(layer:usize,down:bool)->Arc<File>{
    let key=if down{"down_proj"}else{"gate_up_proj"};
    Arc::new(File::options().read(true).custom_flags(0x20000000)
        .open(format!("output/qwen4-q8-v1/layers.{layer}.mlp.experts.{key}")).unwrap())
}
fn main(){
    let mut lanes=Vec::new();
    for i in 0..8 {
        let (tx,rx)=sync_channel::<(usize,usize,usize,bool)>(1);
        let (done,result)=sync_channel(1);
        thread::spawn(move||{
            let files:Vec<_>=(0..40).map(|l|open(l,i%2==1)).collect();
            let mut rd=split::Reader::default();
            let size=if i%2==1{LO}else{LO*2};
            let mut raw=vec![0u8;size+4095];
            let start=raw.as_ptr().align_offset(4096);
            let buf=&mut raw[start..start+size];
            while let Ok((layer,id,depth,check))=rx.recv(){
                let file=&files[layer];let off=(id*size) as u64;
                let p=if i%2==0{depth}else{(depth/2).max(1)};
                if p==1 {assert_eq!(file.seek_read(buf,off).unwrap(),size);}
                else{assert!(rd.read(file,off,buf,p));}
                if check{
                    let mut bytes=vec![0u8;size+4095];
                    let a=bytes.as_ptr().align_offset(4096);
                    let gold=&mut bytes[a..a+size];
                    assert_eq!(file.seek_read(gold,off).unwrap(),size);
                    assert_eq!(buf[..]==gold[..],true);
                }
                done.send(()).unwrap();
            }
        });
        lanes.push((tx,result));
    }
    for w in [1,2,4] {
        let run=|step:usize,d:usize,check:bool|{
            let t=Instant::now();
            for (i,(tx,_)) in lanes.iter().take(w*2).enumerate(){
                tx.send((step%40,(step*137+i/2*71+11)%256,d,check)).unwrap();
            }
            for (_,rx) in lanes.iter().take(w*2){rx.recv().unwrap();}
            t.elapsed().as_secs_f64()*1e3
        };
        for d in [1,2,4,8,16]{run(41,d,true);}
        println!("checked=all width={w}");
        for (repeat,order) in [[1,2,4,8,16],[16,8,4,2,1]].iter().enumerate(){
            for d in *order {
                let mut t:Vec<_>=(0..96).map(|i|run(i,d,false)).collect();
                let avg=t.iter().sum::<f64>()/96.;
                t.sort_by(f64::total_cmp);
                println!("width={w} round={repeat} depth={d} avg_ms={avg:.4} p50={:.4} p95={:.4} max={:.4}",t[47],t[91],t[95]);
            }
        }
    }
}
