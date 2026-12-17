// Both heads see the same completed row. No future draft row is an input.
pub const D: usize = 1280;
pub const C: usize = 128;
pub const WORDS: usize = D / 64;
pub const NONE: u32 = u32::MAX;
pub struct Heads {
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub vocab: Vec<u32>,
    pub w: Vec<f32>,
    pub bias: Vec<f32>,
    pub keys: Vec<Key>,
}
#[derive(Clone)]
pub struct Key {
    pub bits: [u64; WORDS],
    pub next: [u32; 2],
}
#[derive(Clone, Copy, Default)]
pub struct Guess {
    pub ids: [u32; 2],
    pub score: [f32; 2],
}
pub fn row(h: &[f32]) -> [f32; D] {
    assert_eq!(h.len(), 2560);
    let rms = (h
        .chunks_exact(16)
        .map(|c| c.iter().map(|v| v * v).sum::<f32>())
        .sum::<f32>()
        / 2560.)
        .sqrt();
    let inv = 1. / rms.max(1e-12);
    core::array::from_fn(|i| h[i * 2] * inv)
}
pub fn bits(x: &[f32; D]) -> [u64; WORDS] {
    core::array::from_fn(|j| {
        let mut v = 0;
        for i in 0..64 {
            v |= ((x[j * 64 + i] >= 0.) as u64) << i;
        }
        v
    })
}
impl Heads {
    pub fn features(&self, h: &[f32]) -> [f32; D] {
        let mut x = row(h);
        for i in 0..D {
            x[i] = (x[i] - self.mean[i]) * self.scale[i]
        }
        x
    }
    pub fn linear(&self, x: &[f32; D]) -> Guess {
        let mut y = [0f32; 2 * C];
        y.copy_from_slice(&self.bias);
        for (w, &v) in self.w.chunks_exact(2 * C).zip(x) {
            for j in 0..2 * C {
                y[j] += v * w[j];
            }
        }
        let mut g = Guess::default();
        for k in 0..2 {
            let mut best = k * C;
            for j in k * C + 1..(k + 1) * C {
                if y[j] > y[best] {
                    best = j
                }
            }
            g.ids[k] = self.vocab[best % C];
            g.score[k] = y[best];
        }
        g
    }
    pub fn retrieve(&self, x: &[f32; D]) -> Guess {
        let b = bits(x);
        let mut best = u32::MAX;
        let mut ids = [NONE; 2];
        for key in &self.keys {
            let mut d = 0;
            for i in 0..WORDS {
                d += (key.bits[i] ^ b[i]).count_ones()
            }
            if d < best {
                best = d;
                ids = key.next;
            }
        }
        Guess {
            ids,
            score: [1. - best as f32 / D as f32; 2],
        }
    }
    pub fn load(path: &str) -> Self {
        let b = std::fs::read(path).unwrap();
        let mut words = b
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()));
        assert_eq!(words.next(), Some(0x48443031));
        let n = words.next().unwrap() as usize;
        assert!((1..=50000).contains(&n));
        assert_eq!(
            b.len(),
            4 * (2 + D * 2 + C * 3 + D * 2 * C + n * (2 + WORDS * 2))
        );
        let vocab = words.by_ref().take(C).collect();
        let mut floats = |n| words.by_ref().take(n).map(f32::from_bits).collect();
        let mean = floats(D);
        let scale = floats(D);
        let bias = floats(2 * C);
        let w = floats(D * 2 * C);
        let mut keys = Vec::with_capacity(n);
        for _ in 0..n {
            let next = [words.next().unwrap(), words.next().unwrap()];
            let bits = core::array::from_fn(|_| {
                words.next().unwrap() as u64 | ((words.next().unwrap() as u64) << 32)
            });
            keys.push(Key { bits, next });
        }
        Self {
            mean,
            scale,
            vocab,
            w,
            bias,
            keys,
        }
    }
}
