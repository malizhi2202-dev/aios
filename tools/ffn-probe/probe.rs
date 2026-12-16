use super::{Activation,F,H,L,layers};
use std::{cell::RefCell,fs::File,io::{BufWriter,Write}};
use crate::host::gguf::{GgmlType,dequantize_row};

#[derive(Default)]
struct Trace {
    batch:usize, drop:Option<usize>, out:Option<BufWriter<File>>, samples:Vec<Vec<u8>>,
}
thread_local! { static STATE:RefCell<Trace>=RefCell::default(); }

pub fn init(data:&[u8]){
    if let Ok(v)=std::env::var("FFN_DROP"){
        let n:usize=v.parse().unwrap(); assert!(n<=L);
        STATE.with_borrow_mut(|t| t.drop=Some(n));
        return
    }
    let mut norm_file=BufWriter::new(File::create_new("norms.bin").unwrap());
    for (_,base,six,_,down) in layers(){
        let (kind,stride)=if six{(GgmlType::Q6K,210)}else{(GgmlType::Q4K,144)};
        let width=F/256*stride;
        let mut row=vec![0f32;F]; let mut ss=vec![0f64;F];
        for r in 0..H{
            let first=base+down+r*width;
            dequantize_row(kind,&data[first..first+width],&mut row).unwrap();
            for (s,v) in ss.iter_mut().zip(&row){*s+=(*v as f64).powi(2)}
        }
        for s in ss{assert!(s.is_finite() && s>0.);norm_file.write_all(&(s.sqrt() as f32).to_le_bytes()).unwrap()}
    }
    norm_file.flush().unwrap();
    STATE.with_borrow_mut(|t| t.out=Some(BufWriter::new(File::create_new("trace.bin").unwrap())));
}
pub fn batch(n:usize){STATE.with_borrow_mut(|t|{
    if let Some(o)=&mut t.out{o.flush().unwrap()}
    t.batch=n;
})}
fn norm(x:&[f32])->f32{x.iter().map(|&v|(v as f64).powi(2)).sum::<f64>().sqrt() as f32}
pub fn observe(layer:usize,act:&[Activation],x:&[f32],y:&mut [f32]){
    STATE.with_borrow_mut(|t|{
        if let Some(d)=t.drop{
            if layer==d{y[..act.len()*H].fill(0.)}
            return
        }
        if !(1..=10).contains(&t.batch){return}
        if layer==0{t.samples.resize_with(act.len(),Vec::new);for s in &mut t.samples{s.clear()}}
        for (i,a) in act.iter().enumerate(){
            let s=&mut t.samples[i];
            let range=i*H..(i+1)*H;
            for v in [norm(&x[range.clone()]),norm(&y[range]),a.step]{s.extend_from_slice(&v.to_le_bytes())}
            for q in a.q{s.extend_from_slice(&q.to_le_bytes())}
        }
    })
}
// A forward may contain rejected drafts. Only emit the position that produced a verified token.
pub fn commit(id:u64,index:usize,token:u32){
    STATE.with_borrow_mut(|t|{
        if t.drop.is_some()||!(1..=10).contains(&t.batch)||matches!(token,151645|151643){return}
        let s=&t.samples[index]; assert_eq!(s.len(),L*(12+2*F));
        let out=t.out.as_mut().unwrap();
        for v in [id as u32,token]{out.write_all(&v.to_le_bytes()).unwrap()}
        out.write_all(s).unwrap();
    })
}
