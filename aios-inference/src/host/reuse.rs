//! Model-local LRU stack-distance profiling. No hidden states or token IDs
//! are stored here. A fixed total number of expert buffers is redistributed.
struct History {
    recent: Vec<usize>,
    hits: Vec<u32>,
}
pub struct Allocation {
    history: Vec<History>,
    caps: Vec<usize>,
    slots: usize,
    group: usize,
    seen: usize,
    moves: usize,
}
impl Allocation {
    pub fn new(layers: usize, experts: usize, slots: usize, group: usize) -> Self {
        assert!(
            layers > 0 && slots >= group && slots <= experts && group > 0 && slots % group == 0
        );
        Self {
            history: (0..layers)
                .map(|_| History {
                    recent: Vec::with_capacity(experts),
                    hits: vec![0; experts],
                })
                .collect(),
            caps: vec![slots; layers],
            slots,
            group,
            seen: 0,
            moves: 0,
        }
    }
    pub fn observe(&mut self, layer: usize, route: &[usize]) {
        let h = &mut self.history[layer];
        // Count hits against the same pre-route snapshot as the actual LRU.
        for &id in route {
            assert!(id < h.hits.len());
            if let Some(rank) = h.recent.iter().position(|&x| x == id) {
                h.hits[rank] += 1;
            }
        }
        for &id in route {
            if let Some(i) = h.recent.iter().position(|&x| x == id) {
                h.recent.remove(i);
            }
            h.recent.insert(0, id);
        }
        if layer == 0 {
            self.seen += 1;
        }
    }
    pub fn caps(&self) -> &[usize] {
        &self.caps
    }
    pub fn moved(&self) -> usize {
        self.moves
    }
    pub fn rebalance(&mut self) -> bool {
        if self.seen < 128 {
            return false;
        }
        self.seen = 0;
        let width = self.group;
        let budget = self.history.len() * (self.slots / width);
        let mut scores = vec![i64::MIN; budget + 1];
        scores[0] = 0;
        let mut choices = Vec::new();
        for (h, &old) in self.history.iter().zip(&self.caps) {
            let mut next = vec![i64::MIN; budget + 1];
            let mut take = vec![0usize; budget + 1];
            let mut saved = 0i64;
            for (k, chunk) in h.hits.chunks_exact(width).enumerate() {
                let units = k + 1;
                saved += chunk.iter().map(|&v| v as i64).sum::<i64>();
                if units > budget {
                    break;
                }
                // Charge one cold read per newly allocated slot and require a
                // margin before moving buffers away from the previous layout.
                let score = saved - (units * width).abs_diff(old) as i64;
                for (used, &prior) in scores[..=budget - units].iter().enumerate() {
                    if prior != i64::MIN && prior + score > next[used + units] {
                        next[used + units] = prior + score;
                        take[used + units] = units;
                    }
                }
            }
            scores = next;
            choices.push(take);
        }
        let mut left = budget;
        let mut changed = false;
        for ((cap, take), h) in self
            .caps
            .iter_mut()
            .zip(choices)
            .zip(&mut self.history)
            .rev()
        {
            let units = take[left];
            assert!(units > 0);
            let slots = units * width;
            self.moves += slots.saturating_sub(*cap);
            changed |= *cap != slots;
            *cap = slots;
            left -= units;
            for v in &mut h.hits {
                *v /= 2;
            }
        }
        assert_eq!(left, 0);
        changed
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn redistributes_without_growing() {
        let mut p = Allocation::new(3, 32, 12, 4);
        for i in 0..128 {
            p.observe(0, &[0, 1, 2, 3]);
            p.observe(1, &[i % 16]);
            p.observe(2, &[i % 12]);
        }
        assert!(p.rebalance());
        assert_eq!(p.caps().iter().sum::<usize>(), 36);
        assert!(p.caps()[1] >= 16 && p.caps()[0] >= 4);
        assert!(!p.rebalance());
    }
}
