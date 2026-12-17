fn wide_pick(&mut self,data:&[u8],act:&[crate::Activation])->Option<[u32;64]>{
        if self.cpu.is_none() || !transposed::shared_pick_supported() || self.device.is_some(){return None}
        assert_eq!(data.as_ptr() as usize,self.base);
        const VOCAB:usize=151646;
        const BYTES:usize=VOCAB*2100;
        let offset=crate::shared::EMB;
        self.place_matrix(offset,VOCAB,2560,true,&data[offset..offset+BYTES]);
        let Home::Transposed(t)=&self.home[&(offset,BYTES)] else{return None};
        let cpu=self.cpu.as_mut().unwrap();
        let result=cpu.shared_pick(act,t);
        self.stats.cpu_rows+=act.len()*VOCAB;
        self.stats.choices[4]+=1;
        self.shared_heads+=act.len();self.shared_calls+=1;
        self.tile_passes_saved+=act.len().div_ceil(8)-1;
        if self.audit_tiles{
            for (i,chunk) in act.chunks(8).enumerate(){
                let old=cpu.run_pick_transposed(chunk,t);
                assert_eq!(&result[i*8..][..chunk.len()],&old[..chunk.len()]);
            }
        }
        Some(result)
    }
