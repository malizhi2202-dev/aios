if let Some((j,id,primary))=partial {
    self.stats.short_hit+=usize::from(id==picks[j]);
    self.stats.primary_hit+=usize::from(primary==picks[j]);
    self.stats.distinct_hit+=usize::from(id==picks[j] && primary!=id && id<151643);
}
if let Some(i)=fork {
    let (_,head,end,stop)=plans[i];
    assert_eq!(end-head,counts[i]+1);
    if picks[head]==ids[stop-1] {
        // This path consists of the verified sibling and its full-model
        // successor. Leave sibling KV uncommitted until the next forward
        // recomputes these real inputs in their canonical slots.
        ids[heads[head]+1]=ids[stop-1];
        picks[head+1]=picks[end-1];
        counts[i]=1;
        plans[i].2=head+2;
        plans[i].3=heads[head]+2;
        self.stats.branch_hit+=1;
        replay=Some(i);
    }else{
        // An unselected sibling must never enter the linear proposal cache.
        counts[i]-=1;
        plans[i].2-=1;
        plans[i].3-=1;
    }
}
