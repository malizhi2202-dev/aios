//! Time real steps, independently per matrix shape and batch size.
pub const RATIOS: [usize; 5] = [100, 95, 99, 90, 0];
#[derive(Default, Debug)]
pub struct Tune {
    samples: [[u64; 3]; 5],
    round: usize,
    best: usize,
    pub rounds: usize,
}
impl Tune {
    pub fn choice(&self) -> usize {
        if self.round < 15 {
            self.round % 5
        } else {
            self.best
        }
    }
    pub fn record(&mut self, ns: u64) {
        if self.round < 15 {
            self.samples[self.round % 5][self.round / 5] = ns
        }
        self.round += 1;
        if self.round == 15 {
            self.best = (0..5)
                .min_by_key(|&i| {
                    let mut s = self.samples[i];
                    s.sort_unstable();
                    s[1]
                })
                .unwrap();
            self.rounds += 1;
        }
        if self.round == 1024 {
            self.round = 0;
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn responds_to_reversed_costs_and_ignores_one_spike() {
        let mut t = Tune::default();
        for i in 0..1024 {
            let j = t.choice();
            t.record(if i == 1 {
                1000
            } else if j == 1 {
                1
            } else {
                10
            })
        }
        assert_eq!(t.best, 1);
        for _ in 0..15 {
            let j = t.choice();
            t.record(if j == 4 { 2 } else { 15 })
        }
        assert_eq!(t.choice(), 4);
    }
}
