// Only one live decoder. The sibling takes the last tentative column and
// owns a separate physical slot, but attends at the FIRST guess's position.
let mut fork = None;
let mut partial = None;
if wide && active == 1 && self.experiment >= 2 {
    let (i,r) = self.slots.iter().enumerate()
        .find_map(|(i,r)|r.as_ref().map(|r|(i,r))).unwrap();
    let (take,head,end,stop)=plans[i];
    if sources[i]==Proposal::Forecast && counts[i]>=3 && take==1 {
        assert_eq!(n,stop);
        assert_eq!(end,h);
        let root=heads[head];
        let primary=ids[root+1];
        assert_eq!(locations[root].pos+1,r.len);
        let alt = if self.experiment==2 {
            r.forecast.sibling(&r.tokens[..r.len],primary)
        } else {
            let id=backend.short_probe(ids[root],locations[root],&self.engine.freq);
            self.stats.trials+=1;
            partial=Some((head,id,primary));
            if self.experiment==3 {
                if id<151643 {ids[root+1]=id}
                None
            }else{
                (id<151643 && id!=primary).then_some(id)
            }
        };
        if let Some(alt)=alt {
            let last=stop-1;
            let temp=locations[last].index(locations[last].pos);
            assert!(temp<=u16::MAX as usize);
            assert!(locations[last].pos < r.limit);
            assert!((0..=r.len).all(|p|locations[last].index(p)!=temp));
            locations[last].pos=r.len;
            locations[last].sibling=Some(temp as u16);
            ids[last]=alt;
            fork=Some(i);
            self.stats.branches+=1;
        }
    }
}
