// The old nearest record is the only eligible winner. The vote can only replace
// an already budgeted ordinary first draft, never allocate another position.
#[derive(Default)]
struct Peers {
    entries: [(usize, u32); 5],
    used: usize,
}
impl Peers {
    fn push(&mut self, distance: usize, next: u32) {
        let p = self.entries[..self.used].partition_point(|e| e.0 <= distance);
        if p == 5 { return; }
        let last = self.used.min(4);
        self.entries.copy_within(p..last, p + 1);
        self.entries[p] = (distance, next);
        self.used = (self.used + 1).min(5);
    }
    fn supports(&self, original: u32) -> bool {
        if self.used < 2 {return false;}
        let (distance, first) = self.entries[0];
        if distance > 512 || first == original || first >= 151643 {return false;}
        let close = &self.entries[..self.used];
        let voters = close.iter().take_while(|r| r.0 <= distance + 48);
        let n = voters.clone().count();
        let agree = voters.filter(|r| r.1 == first).count();
        agree >= 2 && agree * 2 > n
    }
}
#[cfg(test)]
mod vote_tests {
    use super::*;
    #[test]
    fn tied_or_distant_or_unchanged_are_rejected(){
        let mut p=Peers::default();
        assert!(!p.supports(0));
        for e in [(480,5),(500,5),(499,6),(520,6)] {p.push(e.0,e.1);}
        assert!(!p.supports(0));
        p.push(528,5);
        assert!(p.supports(0));assert!(!p.supports(5));
        p.push(472,6);
        assert!(p.supports(5));assert!(!p.supports(6));
    }
    #[test]
    fn stable_ties_and_boundaries(){
        let mut p=Peers::default();
        for d in [561,512] {p.push(d,1);}
        assert!(!p.supports(0));
        p.push(560,1);assert!(p.supports(0));
        let mut q=Peers::default();
        for id in [1,2,1,2,1,2] {q.push(513,id);}
        assert!(!q.supports(0));
        assert_eq!(q.entries.map(|e|e.1),[1,2,1,2,1]);
        let mut r=Peers::default();
        r.push(360,151643);r.push(361,151643);
        assert!(!r.supports(1));
    }
}
