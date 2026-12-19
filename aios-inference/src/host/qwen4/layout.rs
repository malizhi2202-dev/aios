//! Choose one layout on a miss. Never evict an expert just to change layouts.
#[derive(Clone, Copy, Default)]
struct Mean {
    n: u32,
    us: f32,
}
impl Mean {
    fn add(&mut self, x: f32) {
        self.n = self.n.saturating_add(1);
        self.us += (x - self.us) / self.n.min(16) as f32;
    }
    fn blend(self, fallback: f32) -> f32 {
        let weight = self.n.min(8) as f32;
        (weight * self.us + 4. * fallback) / (weight + 4.)
    }
}
#[derive(Clone, Copy, Default)]
struct Cost {
    down_read: Mean,
    compute: Mean,
}
impl Cost {
    fn estimate(self, prior: Self) -> f32 {
        // Only a fraction of I/O stalls the caller. Do not treat all
        // overlapping read lanes as consecutive delays.
        self.compute.blend(prior.compute.us) + 0.25 * self.down_read.blend(prior.down_read.us)
    }
}
#[derive(Default)]
struct Bucket {
    prior: [Cost; 2],
    experts: Vec<[Cost; 2]>,
    decisions: usize,
}
pub(super) struct LayoutTuner {
    widths: usize,
    buckets: Vec<Bucket>,
    current: usize,
}
impl LayoutTuner {
    pub fn new(layers: usize, experts: usize, widths: usize) -> Self {
        assert!(widths > 0 && experts > 0 && layers > 0);
        Self {
            widths,
            current: 0,
            buckets: (0..layers * widths)
                .map(|_| Bucket {
                    experts: vec![[Cost::default(); 2]; experts],
                    ..Default::default()
                })
                .collect(),
        }
    }
    pub fn begin(&mut self, layer: usize, width: usize) {
        assert!((1..=self.widths).contains(&width));
        self.current = layer * self.widths + width - 1;
    }
    pub fn choose(&mut self, id: usize) -> bool {
        let bucket = &mut self.buckets[self.current];
        let n = bucket.decisions;
        bucket.decisions += 1;
        // Interleave initial samples, then occasionally take the alternative.
        if n < 16 || bucket.prior.iter().any(|c| c.compute.n == 0) {
            return n % 2 == 0;
        }
        let [row, col] = bucket.experts[id];
        let r = row.estimate(bucket.prior[0]);
        let c = col.estimate(bucket.prior[1]);
        // Allow the lower-traffic row layout to win near ties at wider batches.
        let prefer_column = if self.current % self.widths == 0 {
            c <= r * 1.02
        } else {
            c < r * 0.98
        };
        prefer_column ^ (n % 32 == 31)
    }
    pub fn read(&mut self, id: usize, column: bool, us: f32) {
        let b = &mut self.buckets[self.current];
        b.prior[column as usize].down_read.add(us);
        b.experts[id][column as usize].down_read.add(us);
    }
    pub fn compute(&mut self, id: usize, column: bool, us: f32) {
        let b = &mut self.buckets[self.current];
        b.prior[column as usize].compute.add(us);
        b.experts[id][column as usize].compute.add(us);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decisions_depend_on_layer_expert_and_width() {
        let mut t = LayoutTuner::new(2, 3, 2);
        for (layer, width, col) in [(0, 1, true), (0, 2, false), (1, 1, false)] {
            t.begin(layer, width);
            for i in 0..16 {
                let flag = t.choose(0);
                assert_eq!(flag, i % 2 == 0);
                t.read(0, flag, 20.);
                t.compute(0, flag, if flag == col { 80. } else { 130. });
            }
            assert_eq!(t.choose(0), col);
        }
        t.begin(0, 1);
        for _ in 0..8 {
            t.compute(1, true, 220.);
            t.compute(1, false, 55.);
        }
        assert!(t.choose(0));
        assert!(!t.choose(1));
        t.begin(1, 1);
        assert!(!t.choose(0));
        t.begin(0, 2);
        assert!(!t.choose(0));
    }
}
