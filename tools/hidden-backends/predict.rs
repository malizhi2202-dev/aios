use super::{
    Projector,
    heads::{Heads, NONE, WORDS, bits},
    service::Stats,
};
use std::{collections::HashMap, sync::OnceLock, time::Instant};

struct Bank {
    heads: Heads,
    records: Vec<[u32; 16]>,
    buckets: HashMap<u32, Vec<usize>>,
    cap: usize,
}
static BANK: OnceLock<Bank> = OnceLock::new();
#[derive(Clone, Copy)]
pub(crate) struct Attempt {
    pub before: [u32; 2],
    pub used: usize,
}
pub fn init() {
    let cap = match std::env::var("HEAD_MODE").unwrap().as_str() {
        "base" => 0,
        "adaptive" => 15,
        "cap1" => 1,
        "cap2" => 2,
        "cap3" => 3,
        "cap7" => 7,
        _ => panic!("unknown configuration"),
    };
    let heads = Heads::load("heads.bin");
    let raw = std::fs::read("tails.bin").unwrap();
    assert_eq!(raw.len(), heads.keys.len() * 64);
    let mut buckets = HashMap::new();
    let mut records = Vec::new();
    for (i, chunk) in raw.chunks_exact(64).enumerate() {
        let r: [u32; 16] =
            core::array::from_fn(|j| u32::from_le_bytes(chunk[4 * j..][..4].try_into().unwrap()));
        assert_eq!(heads.keys[i].next, [r[1], r[2]]);
        buckets.entry(r[0]).or_insert_with(Vec::new).push(i);
        records.push(r);
    }
    assert!(
        BANK.set(Bank {
            heads,
            records,
            buckets,
            cap
        })
        .is_ok()
    );
}
pub(crate) fn enabled() -> bool {
    BANK.get().is_some_and(|b| b.cap > 0)
}

// Number of equal sign bits out of 1280. Integer thresholds avoid FP ties.
// A set of consecutive misses shortens the next attempt for that request.
fn length(same: usize, misses: u8) -> usize {
    let n = match same {
        1152.. => 15,
        1024.. => 7,
        999.. => 3,
        973.. => 2,
        948.. => 1,
        _ => 0,
    };
    if misses >= 2 { n.min(1) } else { n }
}
pub(crate) fn propose(
    backend: &impl Projector,
    previous: Option<usize>,
    token: u32,
    dst: &mut [u32],
    old: usize,
    misses: u8,
    stats: &mut Stats,
) -> Option<Attempt> {
    let row = previous?;
    let bank = BANK.get()?;
    assert!(bank.cap > 0 && !dst.is_empty() && old <= dst.len());
    let begin = Instant::now();
    stats.opps += 1;
    let attempt = bank.buckets.get(&token).and_then(|bucket| {
        let mut h = [0f32; 2560];
        let start = Instant::now();
        backend.hidden_row(row, &mut h);
        stats.copy_ns += start.elapsed().as_nanos() as u64;
        stats.reads += 1;
        let b = bits(&bank.heads.features(&h));
        let mut best = (usize::MAX, 0);
        for &id in bucket {
            let v = &bank.heads.keys[id].bits;
            let mut distance = 0;
            for j in 0..WORDS {
                distance += (v[j] ^ b[j]).count_ones() as usize;
            }
            if distance < best.0 {
                best = (distance, id);
            }
        }
        let bound = length(WORDS * 64 - best.0, misses)
            .min(bank.cap)
            .min(dst.len());
        let next = &bank.records[best.1][1..=bound];
        let used = next.iter().take_while(|&&id| id < 151643).count();
        if used == 0 {
            return None;
        }
        let before = core::array::from_fn(|i| if i < old { dst[i] } else { NONE });
        stats.hints += 1;
        stats.offered += used;
        stats.changed += usize::from(before[0] != next[0]);
        stats.twos += usize::from(used >= 2);
        stats.extra += used.saturating_sub(old);
        stats.depths[used] += 1;
        dst[..used].copy_from_slice(&next[..used]);
        Some(Attempt { before, used })
    });
    stats.head_ns += begin.elapsed().as_nanos() as u64;
    attempt
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn decision_boundaries_and_backoff() {
        for (hits, slots) in [
            (947, 0),
            (948, 1),
            (972, 1),
            (973, 2),
            (998, 2),
            (999, 3),
            (1023, 3),
            (1024, 7),
            (1151, 7),
            (1152, 15),
            (1280, 15),
        ] {
            assert_eq!(length(hits, 0), slots);
            assert_eq!(length(hits, 2), slots.min(1));
        }
    }
}
