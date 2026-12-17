use std::{cell::RefCell,io::{BufWriter,Write},fs::File};
thread_local!{static REC:RefCell<(usize,BufWriter<File>)>=RefCell::new((0,BufWriter::new(File::create_new(std::env::var("HIDDEN_OUT").unwrap()).unwrap())));}
pub fn batch(n:usize){
    REC.with_borrow_mut(|(b,f)|{f.flush().unwrap();*b=n;})
}
pub fn push(backend:&impl super::Projector,row:usize,id:u64,pos:usize,token:u32){
    REC.with_borrow_mut(|(b,f)|{
        if !(1..=10).contains(b){return}
        let mut h=[0f32;2560];
        backend.hidden_row(row,&mut h);
        for x in [id as u32,pos as u32,token]{f.write_all(&x.to_le_bytes()).unwrap()}
        for v in h{assert!(v.is_finite());f.write_all(&v.to_le_bytes()).unwrap()}
    })
}
