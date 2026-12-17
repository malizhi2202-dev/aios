fn trace_rows(&mut self,layer:usize,ids:&[u32],act:&[crate::Activation],pos:Option<&[crate::Position]>){
    if !self.audit_tiles{return;}
    let Some(p)=pos else{return};
    let stats=&mut self.counts[layer];
    // Count exact reusable projections for different absolute positions only.
    // Different positions imply distinct prefix lengths. No data exchanged.
    for (i,a) in act.iter().enumerate(){
        stats[0]+=1;
        if p[i].pos<3{continue}
        stats[1]+=1;
        let mut any=false;
        let mut other=false;
        for (j,b) in act[..i].iter().enumerate(){
            if p[j].pos<3 || (layer==0 && ids[j]!=ids[i]){continue}
            if a.step.to_bits()==b.step.to_bits() && a.q[..2560]==b.q[..2560] && a.sums[..80]==b.sums[..80]{
                any=true;
                if p[i].pos!=p[j].pos {other=true;break;}
            }
        }
        stats[2]+=usize::from(any);
        stats[3]+=usize::from(other);
    }
}
