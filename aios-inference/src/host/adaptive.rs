//! Architecture-neutral state, precision, and speculation helpers.
use crate::{
    mixed::{decode_slice, encode_slice},
    precision::Precision,
};
use std::borrow::Cow;
#[derive(Clone)]
pub enum Vector {
    Float(Vec<f32>),
    Packed(Precision, Vec<u8>, usize),
}
impl Vector {
    pub fn pack(v: Vec<f32>, p: Precision) -> Self {
        if p == Precision::Fp32 {
            return Self::Float(v);
        }
        assert_eq!(v.len() % 32, 0);
        let mut bytes = vec![0; v.len() / 32 * p.group_bytes()];
        encode_slice(p, &v, &mut bytes);
        Self::Packed(p, bytes, v.len())
    }
    pub fn values(&self) -> Cow<'_, [f32]> {
        match self {
            Self::Float(x) => Cow::Borrowed(x),
            Self::Packed(p, b, n) => {
                let mut v = vec![0.; *n];
                decode_slice(*p, b, &mut v);
                Cow::Owned(v)
            }
        }
    }
}
/// Owned by one engine instance. Only a trusted, public template may populate it.
/// A shifted draft may consume the next token, so validate lookahead too.
pub struct Prefix<T> {
    key: Vec<usize>,
    consumed: usize,
    snapshot: Option<T>,
}
impl<T: Clone> Prefix<T> {
    pub fn new(key: Vec<usize>, lookahead: usize) -> Self {
        assert!(key.len() > lookahead);
        Self {
            consumed: key.len() - lookahead,
            key,
            snapshot: None,
        }
    }
    pub fn capture(&mut self, ids: &[usize], processed: usize, snapshot: impl FnOnce() -> T) {
        if self.snapshot.is_none()
            && processed == self.consumed
            && ids.len() > self.key.len()
            && ids.starts_with(&self.key)
        {
            self.snapshot = Some(snapshot())
        }
    }
    pub fn restore(&self, ids: &[usize]) -> Option<(usize, T)> {
        if ids.len() <= self.key.len() || !ids.starts_with(&self.key) {
            return None;
        }
        Some((self.consumed, self.snapshot.as_ref()?.clone()))
    }
}
/// Conservative one-step speculation policy. Maintain separate feedback for
/// each proposal source. Only a verified result updates this state.
#[derive(Default, Clone)]
pub struct Budget {
    attempts: u32,
    hits: u32,
    single_us: f64,
    pair_us: f64,
}
impl Budget {
    pub fn threshold(&self, base: f32) -> f32 {
        if self.attempts < 6 || self.single_us == 0. {
            return base;
        }
        let observed = (self.hits + 1) as f64 / (self.attempts + 2) as f64;
        let required = self.pair_us / self.single_us - 1.;
        if observed < required {
            base * 1.3
        } else if observed > required + 0.15 {
            base * 0.85
        } else {
            base
        }
    }
    pub fn observe(&mut self, accepted: Option<bool>, us: f64) {
        let cell = if let Some(ok) = accepted {
            self.attempts += 1;
            self.hits += ok as u32;
            &mut self.pair_us
        } else {
            &mut self.single_us
        };
        *cell = if *cell == 0. {
            us
        } else {
            0.875 * *cell + 0.125 * us
        };
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shifted_prefix_checks_future_token_and_copies_state() {
        let mut p = Prefix::new(vec![3, 4, 5], 1);
        p.capture(&[3, 4, 5, 9], 2, || vec![1, 2]);
        assert!(p.restore(&[3, 4, 7, 9]).is_none());
        let (n, mut v) = p.restore(&[3, 4, 5, 8]).unwrap();
        assert_eq!(n, 2);
        v.push(3);
        assert_eq!(p.restore(&[3, 4, 5, 1]).unwrap().1, [1, 2]);
    }
    #[test]
    fn mixed_state_roundtrip() {
        for p in [Precision::Fp16, Precision::Bf16, Precision::Fp32] {
            let v = Vector::pack(vec![0.5; 512], p);
            assert_eq!(&*v.values(), &[0.5; 512]);
        }
    }
    #[test]
    fn miss_cost_raises_threshold() {
        let mut b = Budget::default();
        b.observe(None, 100.);
        for _ in 0..8 {
            b.observe(Some(false), 180.);
        }
        assert!(b.threshold(1.) > 1.);
    }
}

#[derive(Default)]
pub(super) struct Trial {
    seen: usize,
    pub(super) winner: usize,
    pub(super) wins: [u64; 3],
    samples: [[u64; 6]; 3],
    pub(super) commits: u64,
}
impl Trial {
    pub(super) fn pick(&self, k: usize) -> usize {
        let p = self.seen % 384;
        if p >= k * 6 {
            return self.winner;
        }
        // Three normal and three reversed blocks cancel first/last order.
        if p / k % 2 == 0 { p % k } else { k - 1 - p % k }
    }
    pub(super) fn observe(&mut self, k: usize, i: usize, ns: u64) {
        let p = self.seen % 384;
        self.seen += 1;
        self.wins[i] += 1;
        if p >= k * 6 {
            return;
        }
        self.samples[i][p / k] = ns;
        if p + 1 == k * 6 {
            let mean = |mut a: [u64; 6]| {
                a.sort_unstable();
                a[1..5].iter().sum::<u64>()
            };
            let times = self.samples.map(mean);
            let best = (0..k).min_by_key(|&x| times[x]).unwrap();
            self.winner = if times[best] * 100 < times[0] * 97 {
                best
            } else {
                0
            };
            self.commits += 1;
        }
    }
}

// Reuse the Q4/Q6 trimmed timing policy for Q8. The optional tuner changes
// the number of row workers, never the arithmetic or the accumulator order.
use std::{cell::RefCell, collections::HashMap, sync::OnceLock, time::Instant};
type ProjectionKey = (usize, usize, usize, usize, usize);
thread_local! {
    static Q8:RefCell<HashMap<ProjectionKey,Trial>>=RefCell::new(HashMap::new());
}
pub fn reset_projection_stats() {
    Q8.with(|map| map.borrow_mut().clear());
}
pub fn projection_stats() -> (usize, u64, usize) {
    Q8.with(|map| {
        let m = map.borrow();
        (
            m.len(),
            m.values().map(|t| t.commits).sum(),
            m.values().filter(|t| t.winner != 0).count(),
        )
    })
}
pub(super) struct ProjectionTrial {
    pub workers: usize,
    sample: Option<(ProjectionKey, usize, Instant)>,
}
impl ProjectionTrial {
    pub fn begin(pool: &super::Pool, w: &[u8], cols: usize, n: usize) -> Self {
        static MODE: OnceLock<u8> = OnceLock::new();
        let mode = *MODE.get_or_init(|| match std::env::var("AIOS_CPU_TILE_MODE").as_deref() {
            Ok("matrix") => 2,
            Ok("learn" | "joint") => 1,
            _ => 0,
        });
        let mut workers = pool.dispatch_threads(n);
        let mut sample = None;
        if mode > 0 && workers >= 4 && w.len() >= 256 * 1024 {
            // Only fixed dense matrices have a persistent address. Recycled
            // expert buffers share their shape's decision.
            let fixed = mode == 2 && w.len() >= 4 * 1024 * 1024;
            let key = (
                if fixed { w.as_ptr() as usize } else { 0 },
                w.len(),
                cols,
                n,
                workers,
            );
            let choice = Q8.with(|v| {
                let mut map = v.borrow_mut();
                if map.len() > 8192 {
                    map.clear()
                }
                map.entry(key).or_default().pick(2)
            });
            if choice == 1 {
                workers = workers * 3 / 4;
            }
            sample = Some((key, choice, Instant::now()));
        }
        Self { workers, sample }
    }
}
impl Drop for ProjectionTrial {
    fn drop(&mut self) {
        if let Some((key, i, start)) = self.sample {
            let ns = start.elapsed().as_nanos() as u64;
            Q8.with(|m| m.borrow_mut().entry(key).or_default().observe(2, i, ns));
        }
    }
}
/// Parameter-derived layout. The budget is for expert payload only, leaving
/// the caller in control of the separate KV, dense and speculative allocations.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub layers: usize,
    pub hidden: usize,
    pub streams: usize,
    pub vocabulary: usize,
    pub experts: usize,
    pub expert_bytes: usize,
}
impl Layout {
    pub fn guide_width(self) -> usize {
        self.hidden.checked_mul(self.streams).unwrap()
    }
    pub fn slots(self, budget: usize) -> usize {
        if self.experts == 0 || self.expert_bytes == 0 || self.layers == 0 {
            return 0;
        }
        (budget / self.layers / self.expert_bytes).min(self.experts)
    }
    pub fn from_gguf(c: &super::gguf::ModelConfig, expert_bytes: usize) -> Self {
        Self {
            layers: c.num_layers,
            hidden: c.hidden_size,
            streams: 1,
            vocabulary: c.vocab_size,
            experts: c.expert_count,
            expert_bytes,
        }
    }
}
