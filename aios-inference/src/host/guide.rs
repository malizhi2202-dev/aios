//! Offline, target-conditioned binary prototype classifier. A training sample
//! is (teacher hidden at t, emitted ID at t+1, emitted ID at t+2). No request
//! history is written at inference. The caller must verify every proposal.
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Write},
    path::Path,
};
const D: usize = 1024;
const WORDS: usize = D / 64;
const LIMIT: usize = 65536;
const VERSION: &[u8; 8] = b"AIOG0001";
type Bits = [u64; WORDS];
type Id = [u8; 32];

/// Bind files in a stable caller-supplied order. Include the weight manifest,
/// tokenizer, and the architecture/feature extraction parameters.
pub fn fingerprint(paths: &[&Path], signature: &[u8]) -> io::Result<Id> {
    let mut hasher = Sha256::new();
    hasher.update(VERSION);
    hasher.update(Sha256::digest(signature));
    for p in paths {
        let mut file = File::open(p)?;
        let mut h = Sha256::new();
        let mut buf = [0; 65536];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        hasher.update(h.finalize());
    }
    Ok(hasher.finalize().into())
}
// Signed feature hashing folds any hidden width into the same 128-byte key.
fn features(h: &[f32]) -> [f32; D] {
    let mut v = [0.; D];
    for (i, &x) in h.iter().enumerate() {
        let hash = (i as u32).wrapping_mul(0x9e3779b9);
        v[(hash >> 22) as usize] += if hash & 0x10000 == 0 { x } else { -x };
    }
    v
}
fn bits(v: &[f32; D]) -> Bits {
    std::array::from_fn(|i| (0..64).fold(0, |a, j| a | (((v[64 * i + j] > 0.) as u64) << j)))
}
struct Prototype {
    label: u32,
    support: u32,
    weights: Bits,
}
pub struct Trainer {
    id: Id,
    width: usize,
    vocab: usize,
    sums: BTreeMap<(u32, u32), (u32, Box<[f32; D]>)>,
}
impl Trainer {
    pub fn new(id: Id, width: usize, vocab: usize) -> Self {
        assert!(width > 0 && width <= u32::MAX as usize && vocab > 0 && vocab <= u32::MAX as usize);
        Self {
            id,
            width,
            vocab,
            sums: BTreeMap::new(),
        }
    }
    pub fn observe(&mut self, h: &[f32], current: usize, next: usize) {
        assert_eq!(h.len(), self.width);
        assert!(current < self.vocab && next < self.vocab && h.iter().all(|v| v.is_finite()));
        let k = (current as u32, next as u32);
        if self.sums.len() >= LIMIT && !self.sums.contains_key(&k) {
            return;
        }
        let (n, sum) = self.sums.entry(k).or_insert_with(|| (0, Box::new([0.; D])));
        *n += 1;
        let v = features(h);
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
        for (a, x) in sum.iter_mut().zip(v) {
            *a += x / norm
        }
    }
    pub fn finish(self) -> Guide {
        let mut model = Guide {
            id: self.id,
            width: self.width,
            vocab: self.vocab,
            classes: BTreeMap::new(),
            policy_id: Default::default(),
        };
        for ((prev, label), (support, sum)) in self.sums {
            model.classes.entry(prev).or_default().push(Prototype {
                label,
                support,
                weights: bits(&sum),
            });
        }
        model
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Proposal {
    pub id: usize,
    pub similarity: f32,
    pub support: u32,
    pub margin: f32,
}
pub struct Guide {
    policy_id: std::sync::OnceLock<Id>,
    id: Id,
    width: usize,
    vocab: usize,
    classes: BTreeMap<u32, Vec<Prototype>>,
}
fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "guide integrity, shape or model binding mismatch",
    )
}
impl Guide {
    pub fn classes(&self) -> usize {
        self.classes.values().map(Vec::len).sum()
    }
    /// Extend a high-confidence draft using only teacher class counts.
    /// Unknown and ambiguous transitions terminate the chain.
    pub fn successor(&self, token: usize) -> Option<usize> {
        if token >= self.vocab {
            return None;
        }
        let classes = self.classes.get(&(token as u32))?;
        let best = classes.iter().max_by_key(|p| p.support)?;
        let total: u64 = classes.iter().map(|p| p.support as u64).sum();
        (best.support >= 2 && best.support as u64 * 4 >= total * 3).then_some(best.label as usize)
    }
    pub fn predict(&self, h: &[f32], current: usize) -> Option<Proposal> {
        if current >= self.vocab || h.len() != self.width {
            return None;
        }
        let bank = self.classes.get(&(current as u32))?;
        let x = bits(&features(h));
        let mut scores = bank.iter().map(|p| {
            let dist: u32 = x
                .iter()
                .zip(p.weights)
                .map(|(&a, b)| (a ^ b).count_ones())
                .sum();
            (D as u32 - dist, p)
        });
        let mut best = scores.next()?;
        let mut second = D as u32 / 2;
        for s in scores {
            if s.0 > best.0 || (s.0 == best.0 && s.1.support > best.1.support) {
                second = second.max(best.0);
                best = s;
            } else {
                second = second.max(s.0)
            }
        }
        Some(Proposal {
            id: best.1.label as usize,
            similarity: best.0 as f32 / D as f32,
            support: best.1.support,
            margin: best.0.saturating_sub(second) as f32 / D as f32,
        })
    }
    fn payload(&self) -> Vec<u8> {
        let mut data = Vec::from(*VERSION);
        data.extend(self.id);
        for v in [self.width, self.vocab, self.classes()] {
            data.extend((v as u32).to_le_bytes());
        }
        for (prev, bank) in &self.classes {
            for p in bank {
                for v in [*prev, p.label, p.support] {
                    data.extend(v.to_le_bytes());
                }
                for w in p.weights {
                    data.extend(w.to_le_bytes());
                }
            }
        }
        data
    }
    pub(super) fn policy_id(&self) -> [u8; 32] {
        *self
            .policy_id
            .get_or_init(|| Sha256::digest(self.payload()).into())
    }
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if self.classes() == 0 {
            return Err(invalid());
        }
        let mut data = self.payload();
        data.extend(Sha256::digest(&data));
        let mut file = File::create_new(path)?;
        file.write_all(&data)?;
        file.sync_all()
    }
    pub fn load(path: &Path, id: Id, width: usize, vocab: usize) -> io::Result<Self> {
        let mut data = Vec::new();
        File::open(path)?
            .take((LIMIT * 140 + 85) as u64)
            .read_to_end(&mut data)?;
        if data.len() < 84 || &data[..8] != VERSION || data[8..40] != id {
            return Err(invalid());
        }
        let (payload, check) = data.split_at(data.len() - 32);
        if &Sha256::digest(payload)[..] != check {
            return Err(invalid());
        }
        let number = |p: &[u8]| u32::from_le_bytes(p[..4].try_into().unwrap());
        let n = number(&payload[48..]) as usize;
        if width == 0
            || vocab == 0
            || number(&payload[40..]) as usize != width
            || number(&payload[44..]) as usize != vocab
            || n == 0
            || n > LIMIT
            || payload.len() != 52 + n * 140
        {
            return Err(invalid());
        }
        let mut model = Self {
            id,
            width,
            vocab,
            classes: BTreeMap::new(),
            policy_id: Default::default(),
        };
        for row in payload[52..].chunks_exact(140) {
            let (prev, label, support) = (number(row), number(&row[4..]), number(&row[8..]));
            if prev as usize >= vocab || label as usize >= vocab || support == 0 {
                return Err(invalid());
            }
            let weights = std::array::from_fn(|i| {
                u64::from_le_bytes(row[12 + 8 * i..20 + 8 * i].try_into().unwrap())
            });
            model.classes.entry(prev).or_default().push(Prototype {
                label,
                support,
                weights,
            });
        }
        Ok(model)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn classifier_is_conditioned_and_bound() {
        let mut t = Trainer::new([7; 32], 17, 99);
        for _ in 0..2 {
            t.observe(&[1.; 17], 3, 42);
        }
        t.observe(&[-1.; 17], 3, 33);
        let file = std::env::temp_dir().join(format!(
            "aios-guide-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        t.finish().save(&file).unwrap();
        let g = Guide::load(&file, [7; 32], 17, 99).unwrap();
        assert_eq!(g.predict(&[1.; 17], 3).unwrap().id, 42);
        assert_eq!(g.predict(&[-1.; 17], 3).unwrap().id, 33);
        assert!(g.predict(&[1.; 17], 4).is_none());
        assert!(Guide::load(&file, [6; 32], 17, 99).is_err());
        assert!(Guide::load(&file, [7; 32], 18, 99).is_err());
        let mut d = std::fs::read(&file).unwrap();
        d[54] ^= 1;
        std::fs::write(&file, d).unwrap();
        assert!(Guide::load(&file, [7; 32], 17, 99).is_err());
        std::fs::remove_file(file).unwrap();
    }
}
