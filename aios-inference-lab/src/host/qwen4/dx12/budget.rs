//! Split a fixed number of slots by marginal demand. GPU placements stay
//! immutable while the queue runs. Only CPU quotas change between forwards.
use std::cmp::Reverse;

fn allocate(mut freq: Vec<[u64; 256]>, target: usize, lo: usize, hi: usize) -> [usize; 40] {
    assert_eq!(freq.len(), 40);
    assert!(lo <= target && target <= hi && hi <= 255);
    let mut sizes = [lo; 40];
    let mut extra = Vec::with_capacity(40 * (hi - lo));
    for (layer, row) in freq.iter_mut().enumerate() {
        row.sort_unstable_by(|a, b| b.cmp(a));
        for rank in lo..hi {
            extra.push((Reverse(row[rank]), rank, layer));
        }
    }
    extra.sort_unstable();
    for (_, _, l) in extra.into_iter().take(40 * (target - lo)) {
        sizes[l] += 1;
    }
    assert_eq!(sizes.iter().sum::<usize>(), 40 * target);
    sizes
}
pub(super) fn gpu(data: &str, k: usize) -> [usize; 40] {
    let counts = data
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect::<Vec<_>>()
                .try_into()
                .unwrap()
        })
        .collect();
    allocate(counts, k, k.div_ceil(2), 2 * k)
}

pub(super) struct Window {
    count: Vec<[u64; 256]>,
    steps: usize,
    moves: usize,
}
impl Window {
    pub(super) fn new() -> Self {
        Self {
            count: vec![[0; 256]; 40],
            steps: 0,
            moves: 0,
        }
    }
    pub(super) fn observe(&mut self, layer: usize, jobs: impl Iterator<Item = (usize, usize)>) {
        // A grouped CPU job fetches weights once regardless of batch width.
        for (id, _) in jobs {
            self.count[layer][id] += 1;
        }
        if layer == 39 {
            self.steps += 1;
        }
    }
    pub(super) fn update(&mut self, limits: &mut [usize; 40]) -> bool {
        if self.steps == 0 || self.steps % 64 != 0 {
            return false;
        }
        let goal = allocate(self.count.clone(), 96, 64, 128);
        for row in &mut self.count {
            for c in row {
                *c /= 2;
            }
        }
        // Bound churn, match all donations before growing any layer.
        let mut give = vec![];
        let mut take = vec![];
        for l in 0..40 {
            for _ in 0..limits[l].saturating_sub(goal[l]).min(4) {
                give.push(l);
            }
            for _ in 0..goal[l].saturating_sub(limits[l]).min(4) {
                take.push(l);
            }
        }
        let moved = give.len().min(take.len());
        for (from, to) in give.into_iter().zip(take) {
            limits[from] -= 1;
            limits[to] += 1;
        }
        self.moves += moved;
        assert_eq!(limits.iter().sum::<usize>(), 3840);
        moved > 0
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        eprintln!("global_steps={} cpu_slot_moves={}", self.steps, self.moves);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn global_hot_budget_is_bounded_and_deterministic() {
        let mut f = vec![[2; 256]; 40];
        assert_eq!(allocate(f.clone(), 36, 18, 72), [36; 40]);
        f[39] = [10; 256];
        let s = allocate(f, 36, 18, 72);
        assert_eq!(s[39], 72);
        assert_eq!(s.iter().sum::<usize>(), 1440);
        assert!(s.iter().all(|&n| (18..=72).contains(&n)));
    }
    #[test]
    fn cpu_window_moves_only_between_complete_forwards() {
        let mut w = Window::new();
        let mut caps = [96; 40];
        for i in 0..64 {
            assert!(!w.update(&mut caps));
            for l in 0..40 {
                w.observe(
                    l,
                    (0..if l == 39 { 128 } else { 64 }).map(|j| ((j + i) % 128, 1)),
                );
            }
        }
        assert!(w.update(&mut caps));
        assert_eq!(caps[39], 100);
        assert_eq!(caps.iter().sum::<usize>(), 3840);
    }
}
