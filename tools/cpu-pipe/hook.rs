#[cfg(target_feature="avx2")]
fn stream_ffn(&mut self,data:&[u8],act:&mut [crate::Activation],offset:usize,out:&mut [f32])->bool{
    if self.cpu.is_none()||!self.cpu_repack||self.device.is_some()||transposed::pipe_mode()&4==0{return false;}
    assert_eq!(data.as_ptr() as usize,self.base);
    let bytes=9728*10*144;
    let up=offset+14018560;
    for at in [offset,up]{self.place_matrix(at,9728,2560,false,&data[at..at+bytes]);}
    if let (Home::Transposed(g),Home::Transposed(u))=(&self.home[&(offset,bytes)],&self.home[&(up,bytes)]){
        transposed::stream(self.cpu.as_mut().unwrap(),g,u,act,out);
        self.stats.cpu_rows+=act.len()*9728*2;
        true
    }else{false}
}
