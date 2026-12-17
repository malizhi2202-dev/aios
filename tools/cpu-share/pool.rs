pub(super) fn shared_pick(&mut self,act:&[Activation],emb:&super::transposed::Transposed)->[u32;64]{
        let groups=emb.groups();
        let n=self.dispatch_threads(act.len()).min(groups.div_ceil(16));
        assert!(n>0 && n<=64 && act.len()<=64);
        // Each worker owns one local top-1 per output. Reduce only after scope joins.
        let mut local=vec![[(f32::NEG_INFINITY,151645u32);64];n];
        let ptr=local.as_mut_ptr() as usize;
        self.scope(n,|tid,nt|{
            let best=unsafe{&mut *(ptr as *mut [(f32,u32);64]).add(tid)};
            super::transposed::shared_pick(emb,groups*tid/nt,groups*(tid+1)/nt,act,best);
        });
        let mut out=[(f32::NEG_INFINITY,151645u32);64];
        for part in local{
            for (b,&(val,id)) in out.iter_mut().zip(&part).take(act.len()){
                if val>b.0 || (val==b.0 && id<b.1){*b=(val,id);}
            }
        }
        out.map(|b|b.1)
    }
