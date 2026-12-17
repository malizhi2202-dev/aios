let used=required+counts.iter().sum::<usize>();
if used<=8 {
    let start=std::time::Instant::now();
    let mut offers=[super::look::Offer::default();8];
    let mut n=0;
    for (i,r) in self.slots.iter().enumerate(){
        let Some(r)=r.as_ref() else {continue};
        if r.len==r.prompt_len || r.limit-r.len<=1 || (used==8 && counts[i]==0){continue;}
        offers[n]=super::look::offer(backend,r.last_hidden,r.tokens[r.len-1],i,
          counts[i],r.limit-r.len-1,r.look_misses,&mut self.stats);
        n+=1;
    }
    if n>0 {
        let lens=super::look::choose(&offers[..n],active,used);
        for (o,&k) in offers[..n].iter().zip(lens.iter()){
            if k==0 {continue;}
            let i=o.slot;
            attempts[i]=Some(super::look::apply(o,k as usize,&mut drafts[i],&mut self.stats));
            counts[i]=o.old.max(k as usize);
            sources[i]=Proposal::Forecast;
        }
    }
    self.stats.head_ns+=start.elapsed().as_nanos() as u64;
}
