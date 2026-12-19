//! Local, output-normalized policy selection. Never stores prompt data.
//! Probe only modes whose adapters can switch at a committed token boundary.
use std::time::Duration;

#[derive(Default, Clone, Copy, Debug)]
pub struct Cost {
    pub calls: u64,
    pub tokens: u64,
    pub nanos: u128,
}
impl Cost {
    fn add(&mut self, elapsed: Duration, tokens: usize) {
        self.calls += 1;
        self.tokens += tokens as u64;
        self.nanos += elapsed.as_nanos();
    }
    fn per_token(self) -> u128 {
        self.nanos / self.tokens.max(1) as u128
    }
}
pub const BLOCK: usize = 3;
pub const PASSES: usize = 2;
pub const HOLD: usize = 384;
mod history;
pub struct Scheduler<P> {
    target: Duration,
    history: Option<history::History>,
    modes: Vec<P>,
    total: Vec<Cost>,
    window: Vec<Cost>,
    winner: usize,
    cursor: usize,
    epochs: usize,
    changes: usize,
}
impl<P: Copy> Scheduler<P> {
    /// The first entry is the conservative baseline. Feedback is sequential.
    pub fn new(modes: Vec<P>) -> Self {
        assert!(!modes.is_empty());
        let costs = vec![Cost::default(); modes.len()];
        Self {
            target: Duration::ZERO,
            history: None,
            modes,
            total: costs.clone(),
            window: costs,
            winner: 0,
            cursor: 0,
            epochs: 0,
            changes: 0,
        }
    }
    pub fn set_latency_target(&mut self, target: Duration) {
        self.target = target;
    }
    pub fn probing(&self) -> bool {
        self.cursor < self.modes.len() * BLOCK * PASSES
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    fn index(&self) -> usize {
        let k = self.modes.len();
        if self.cursor >= k * PASSES * BLOCK {
            return self.winner;
        }
        let b = self.cursor / BLOCK;
        // Reverse adjacent passes to limit systematic warm-up bias.
        if (b / k) % 2 == 0 {
            b % k
        } else {
            k - 1 - b % k
        }
    }
    pub fn current(&self) -> P {
        self.modes[self.index()]
    }
    pub fn winner(&self) -> P {
        self.modes[self.winner]
    }
    pub fn epochs(&self) -> usize {
        self.epochs
    }
    pub fn changes(&self) -> usize {
        self.changes
    }
    pub fn costs(&self) -> impl Iterator<Item = (P, Cost)> + '_ {
        self.modes.iter().copied().zip(self.total.iter().copied())
    }
    /// Supply the entire draft + target + rollback duration and only IDs
    /// confirmed by the target. Omit forced final steps and prefill.
    pub fn observe(&mut self, elapsed: Duration, confirmed: usize) {
        assert!(confirmed > 0);
        let i = self.index();
        self.total[i].add(elapsed, confirmed);
        let end = self.modes.len() * BLOCK * PASSES;
        if self.cursor < end {
            // A multi-ID verification blocks the stream until the whole call returns.
            // Charge half the excess wait in the ranking only. Keep raw totals intact.
            let penalty = if self.target.is_zero() {
                Duration::ZERO
            } else {
                elapsed.saturating_sub(self.target) / 2
            };
            self.window[i].add(elapsed.saturating_add(penalty), confirmed);
        }
        self.cursor += 1;
        if self.cursor == end {
            let cost = |i: usize| self.window[i].per_token();
            let best = (0..self.modes.len()).min_by_key(|&i| cost(i)).unwrap();
            // Require 3% against the reference, then 2% to change a
            // non-baseline incumbent. Drop it if it loses to the reference.
            let next = if cost(best) * 100 >= cost(0) * 97 {
                0
            } else if cost(self.winner) <= cost(0) && cost(best) * 100 >= cost(self.winner) * 98 {
                self.winner
            } else {
                best
            };
            self.epochs += 1;
            self.changes += usize::from(next != self.winner);
            self.winner = next;
        }
        if self.cursor == end + HOLD {
            self.cursor = 0;
            self.window.fill(Cost::default());
        }
    }
}
/// Short feedback loop within a retained policy. Each decision applies only
/// to subsequent calls. Full scheduler probes always run their original depth.
#[derive(Default)]
pub struct ChainReview {
    override_chain: Option<bool>,
    baseline: Option<u128>,
    cost: Cost,
    attempts: usize,
    accepted: usize,
    late: usize,
    paused: u8,
}
impl ChainReview {
    pub fn enabled(&self, policy_chain: bool) -> bool {
        self.override_chain.unwrap_or(policy_chain)
    }

    /// Observe complete draft verifications only. A single prediction window
    /// supplies a recent cost reference without adding any extra probe calls.
    pub fn observe(
        &mut self,
        policy_chain: bool,
        attempted: usize,
        accepted: usize,
        elapsed: Duration,
        target: Duration,
    ) {
        assert!(accepted <= attempted);
        if attempted == 0 {
            return;
        }
        self.cost.add(elapsed, accepted + 1);
        self.attempts += attempted;
        self.accepted += accepted;
        self.late += usize::from(!target.is_zero() && elapsed > target);
        if self.cost.calls < 8 {
            return;
        }

        let cost = self.cost.per_token();
        if self.enabled(policy_chain) {
            let slower = self.baseline.is_some_and(|base| cost * 100 > base * 105);
            let waste = self.accepted * 3 < self.attempts * 2;
            if waste || self.late >= 3 || (slower && self.accepted < self.attempts) {
                self.override_chain = Some(false);
                self.paused = 0;
            }
        } else {
            self.baseline = Some(self.baseline.map_or(cost, |old| (old + cost) / 2));
            self.paused = self.paused.saturating_add(1);
            let strong = self.accepted >= 7 && self.late <= 1;
            if strong || (policy_chain && self.paused >= 3) {
                self.override_chain = Some(true);
                self.paused = 0;
            }
        }
        self.cost = Cost::default();
        self.attempts = 0;
        self.accepted = 0;
        self.late = 0;
    }
}

/// Conditional draft hit rates and measured cost by verification width.
/// Shared between requests on one decoder. Never records token or prompt data.
pub struct DepthBudget {
    hit: [f32; 4],
    millis: [Option<f32>; 4],
    skips: [usize; 4],
    target_ms: u64,
}
impl DepthBudget {
    pub fn new(target_ms: u64) -> Self {
        Self {
            hit: [0.8; 4],
            millis: [None; 4],
            skips: [0; 4],
            target_ms,
        }
    }
    pub fn observe(&mut self, attempted: usize, accepted: usize, elapsed: Duration) {
        assert!(accepted <= attempted && attempted <= self.hit.len());
        if attempted == 0 {
            return;
        }
        // Positions after the first mismatch were conditioned on an invalid prefix.
        for i in 0..attempted.min(accepted + 1) {
            self.hit[i] += (u8::from(i < accepted) as f32 - self.hit[i]) * 0.125;
        }
        let ms = elapsed.as_secs_f32() * 1000.;
        let mean = self.millis[attempted - 1].get_or_insert(ms);
        *mean += (ms - *mean) * 0.25;
    }
    /// Return the reason for stopping before spending another draft forward.
    pub fn stop(&mut self, prefix: usize, margin: f32) -> Option<Stop> {
        let chance = self.hit[..=prefix].iter().product::<f32>();
        let reason = if prefix >= 2
            && self.target_ms > 0
            && self.millis[prefix].is_some_and(|ms| ms > self.target_ms as f32)
        {
            Stop::Latency
        } else if chance < (if margin >= 5. { 0.26 } else { 0.4 }) {
            Stop::Confidence
        } else {
            self.skips[prefix] = 0;
            return None;
        };
        // Re-test suppressed widths so a workload change can restore them.
        self.skips[prefix] += 1;
        if self.skips[prefix] % 8 == 0 {
            None
        } else {
            Some(reason)
        }
    }
}
#[derive(Debug, PartialEq, Eq)]
pub enum Stop {
    Confidence,
    Latency,
}

pub fn enabled() -> bool {
    std::env::var("AIOS_CPU_AUTO").as_deref() == Ok("1")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retained_depth_reacts_to_waste_and_recovers_without_extra_probes() {
        let mut r = ChainReview::default();
        let target = Duration::from_millis(240);
        let window = |r: &mut ChainReview, policy, n, accepted, ms| {
            for _ in 0..8 {
                r.observe(policy, n, accepted, Duration::from_millis(ms), target);
            }
        };
        for _ in 0..7 {
            r.observe(true, 3, 1, Duration::from_millis(200), target);
        }
        for _ in 0..20 {
            r.observe(true, 0, 0, Duration::from_secs(1), target);
        }
        assert!(r.enabled(true));
        r.observe(true, 3, 1, Duration::from_millis(200), target);
        assert!(!r.enabled(true));
        window(&mut r, true, 1, 1, 140);
        assert!(r.enabled(true));
        window(&mut r, true, 2, 2, 260);
        assert!(!r.enabled(true));
        for _ in 0..2 {
            window(&mut r, true, 1, 0, 160);
        }
        assert!(!r.enabled(true));
        window(&mut r, true, 1, 0, 160);
        assert!(r.enabled(true));
    }
    #[test]
    fn promoted_chain_reverts_on_high_cost_and_reset_restores_policy() {
        let mut r = ChainReview::default();
        for _ in 0..8 {
            r.observe(false, 1, 1, Duration::from_millis(120), Duration::ZERO);
        }
        assert!(r.enabled(false));
        for _ in 0..8 {
            r.observe(false, 3, 2, Duration::from_millis(300), Duration::ZERO);
        }
        assert!(!r.enabled(false));
        r = ChainReview::default();
        assert!(!r.enabled(false));
        assert!(r.enabled(true));
    }
    #[test]
    fn accounts_for_bonus_and_relearns_when_cost_changes() {
        let mut s = Scheduler::new(vec![0, 1, 2]);
        for _ in 0..3 * BLOCK * PASSES + HOLD {
            let i = s.current();
            s.observe(Duration::from_millis([100, 140, 95][i]), [1, 2, 1][i]);
        }
        assert_eq!(s.winner(), 1);
        assert_eq!(
            s.costs().nth(1).unwrap().1.tokens,
            (BLOCK * PASSES + HOLD) as u64 * 2
        );
        for _ in 0..3 * BLOCK * PASSES {
            let i = s.current();
            s.observe(Duration::from_millis([100, 199, 99][i]), 1);
        }
        assert_eq!((s.winner(), s.epochs(), s.changes()), (0, 2, 2));
    }
    #[test]
    fn budget_counts_only_valid_prefixes_and_retries() {
        let mut b = DepthBudget::new(240);
        assert_eq!(b.stop(3, 2.), None);
        b.observe(4, 1, Duration::from_millis(300));
        assert!(b.hit[0] > 0.8 && b.hit[1] < 0.8);
        assert_eq!(b.hit[2..], [0.8, 0.8]);
        for _ in 0..7 {
            assert_eq!(b.stop(3, 6.), Some(Stop::Latency));
        }
        assert_eq!(b.stop(3, 6.), None);
        for _ in 0..20 {
            b.observe(4, 4, Duration::from_millis(200));
        }
        assert_eq!(b.stop(3, 2.), None);
        for _ in 0..20 {
            b.observe(2, 0, Duration::from_millis(100));
        }
        assert_eq!(b.stop(1, 6.), Some(Stop::Confidence));
    }
    #[test]
    fn late_bursts_pay_a_penalty_but_raw_cost_is_unchanged() {
        for (budget, winner) in [(0, 1), (240, 0)] {
            let mut s = Scheduler::new(vec![0, 1]);
            s.set_latency_target(Duration::from_millis(budget));
            for _ in 0..2 * BLOCK * PASSES {
                let i = s.current();
                s.observe(Duration::from_millis([100, 360][i]), [1, 4][i]);
            }
            assert_eq!(s.winner(), winner);
            assert_eq!(s.costs().nth(1).unwrap().1.per_token(), 90_000_000);
        }
    }
    #[test]
    fn single_mode_is_stable() {
        let mut s = Scheduler::new(vec!["plain"]);
        for _ in 0..500 {
            s.observe(Duration::ZERO, 1);
        }
        assert_eq!(s.current(), "plain");
        assert_eq!(s.changes(), 0);
    }
}
