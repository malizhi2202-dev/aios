// Keep the existing higher-priority drafts. Share only spare positions
// in a pure decode pass. No existing forecast is dropped to create space.
#[cfg(feature="host")]
if self.speculative && required==active && super::look::enabled()
    && (0..S).all(|i|counts[i]==0 || sources[i]==Proposal::Forecast) {
    let width:usize=if wide && active==1 {16} else {8};
    let spare=width.saturating_sub(required + counts.iter().sum::<usize>());
    let live=self.slots.iter_mut().enumerate().filter_map(|(i,r)|Some((i,r.as_mut()?)));
    for (rank,(i,r)) in live.enumerate() {
        if r.len==r.prompt_len {continue}
        let grant=spare/active+usize::from((rank+self.stats.steps%active)%active < spare%active);
        let old=counts[i];
        let available=(old+grant).min(r.limit-r.len-1);
        if available==0 {continue}
        let a=super::look::propose(backend,r.last_hidden,r.tokens[r.len-1],
            &mut drafts[i][..available],old,r.look_misses,&mut self.stats);
        if let Some(a)=a {
            counts[i]=old.max(a.used);
            sources[i]=Proposal::Forecast;
            attempts[i]=Some(a);
        }
    }
}
