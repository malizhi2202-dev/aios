//! Choose a prefix of Z to append to QKV, without moving weights at runtime.
pub(super) const ROWS: usize = 1536;
pub(super) const STRIDE: usize = 64 * 34;

#[derive(Default, Clone, Copy)]
struct Timings {
    calls: [usize; 2],
    mean_ns: [f64; 2],
    use_gpu: bool,
    switches: usize,
}

impl Timings {
    fn choose(&self) -> bool {
        let n = self.calls[0] + self.calls[1];
        // ABBA instead of simple alternation to avoid coupling the samples
        // to the three linear attention layers per full attention layer.
        if n < 16 {
            return matches!(n % 4, 1 | 2);
        }
        self.use_gpu ^ (n % 32 == 31)
    }
    fn observe(&mut self, gpu: bool, ns: f64) {
        let i = usize::from(gpu);
        let prev = self.mean_ns[i];
        self.calls[i] += 1;
        let alpha = 1.0 / self.calls[i].min(16) as f64;
        let sample = if self.calls[i] > 4 {
            ns.min(prev * 3.)
        } else {
            ns
        };
        self.mean_ns[i] += alpha * (sample - prev);
        if self.calls.iter().all(|&n| n >= 8) {
            let cur = usize::from(self.use_gpu);
            if self.mean_ns[1 - cur] < self.mean_ns[cur] * 0.96 {
                self.use_gpu = !self.use_gpu;
                self.switches += 1;
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Split {
    pub enabled: bool,
    pub auto: bool,
    buckets: [Timings; 16],
    checked: usize,
}
impl Split {
    pub fn from_env() -> Self {
        let mode = std::env::var("AIOS_LAB_Q8_Z_SPLIT").unwrap_or_else(|_| "0".into());
        Self {
            enabled: mode != "0",
            auto: mode == "auto",
            ..Self::default()
        }
    }
    pub fn choose(&self, width: usize) -> bool {
        self.enabled && (!self.auto || self.buckets[width - 1].choose())
    }
    pub fn observe(&mut self, width: usize, gpu: bool, ns: f64) {
        self.buckets[width - 1].observe(gpu, ns);
    }
    pub fn verified(&mut self, n: usize) {
        self.checked += n;
    }
    pub fn report(&self) {
        let (mut cpu, mut gpu, mut switches) = (0, 0, 0);
        for (i, b) in self.buckets.iter().enumerate() {
            cpu += b.calls[0];
            gpu += b.calls[1];
            switches += b.switches;
            if b.calls != [0, 0] {
                eprintln!(
                    "z_width={} cpu={} split={} avg_cpu_ns={:.0} avg_split_ns={:.0} switches={}",
                    i + 1,
                    b.calls[0],
                    b.calls[1],
                    b.mean_ns[0],
                    b.mean_ns[1],
                    b.switches
                );
            }
        }
        eprintln!(
            "z_auto={} cpu={cpu} split={gpu} switches={switches} z_checked={}",
            self.auto, self.checked
        );
    }
}

#[test]
fn manual_split_never_uses_timing_decisions() {
    let mut policy = Split::default();
    assert!(!policy.choose(1));
    policy.enabled = true;
    for _ in 0..128 {
        assert!(policy.choose(16));
        policy.observe(16, true, 1000.);
    }
}
#[test]
fn learns_by_width_and_recovers_after_a_slowdown() {
    let mut policy = Split {
        enabled: true,
        auto: true,
        ..Split::default()
    };
    for _ in 0..128 {
        for w in [1, 8, 16] {
            let gpu = policy.choose(w);
            let cost = if !gpu {
                100.
            } else if w == 1 {
                60.
            } else if w == 8 {
                140.
            } else {
                98.
            };
            policy.observe(w, gpu, cost);
        }
    }
    assert!(policy.choose(1));
    assert!(!policy.choose(8));
    assert!(!policy.choose(16));
    for _ in 0..128 {
        let gpu = policy.choose(1);
        policy.observe(1, gpu, if gpu { 200. } else { 100. });
    }
    assert!(!policy.choose(1));
    assert_eq!(policy.buckets[0].switches, 2);
}
