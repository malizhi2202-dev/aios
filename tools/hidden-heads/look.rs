use super::{
    Projector,
    heads::{D, Heads, NONE, WORDS, bits},
};
use std::{collections::HashMap, sync::OnceLock, time::Instant};

struct Group {
    rows: Vec<usize>,
    common: [u32; 2],
}
struct Data {
    mode: String,
    heads: Heads,
    suffix: Vec<[u32; 8]>,
    index: HashMap<u32, Group>,
}
static DATA: OnceLock<Data> = OnceLock::new();
#[derive(Clone, Copy, Default)]
pub(crate) struct Attempt {
    pub before: [u32; 2],
    pub used: usize,
}
pub fn init() {
    let mode = std::env::var("HEAD_MODE").unwrap();
    assert!(matches!(
        mode.as_str(),
        "base" | "freq" | "linear" | "near" | "span" | "one" | "ngram"
    ));
    let heads = Heads::load("heads.bin");
    let buf = std::fs::read("suffix.bin").unwrap();
    assert_eq!(buf.len(), heads.keys.len() * 32);
    let suffix: Vec<[u32; 8]> = buf
        .chunks_exact(32)
        .map(|b| core::array::from_fn(|i| u32::from_le_bytes(b[i * 4..][..4].try_into().unwrap())))
        .collect();
    let mut index = HashMap::new();
    for (i, s) in suffix.iter().enumerate() {
        assert_eq!(heads.keys[i].next, [s[1], s[2]]);
        index
            .entry(s[0])
            .or_insert_with(|| Group {
                rows: vec![],
                common: [NONE; 2],
            })
            .rows
            .push(i);
    }
    for group in index.values_mut() {
        let n = group.rows.len();
        if n < 4 {
            continue;
        }
        for step in 1..=2 {
            let mut counts = std::collections::BTreeMap::new();
            for &j in &group.rows {
                let row = suffix[j];
                if step == 1 || row[1] == group.common[0] {
                    *counts.entry(row[step]).or_insert(0usize) += 1
                }
            }
            if let Some((id, count)) = counts.into_iter().max_by_key(|p| p.1) {
                if count * 100 >= n * if step == 1 { 45 } else { 30 } {
                    group.common[step - 1] = id;
                } else {
                    break;
                }
            }
        }
    }
    assert!(
        DATA.set(Data {
            mode,
            heads,
            suffix,
            index
        })
        .is_ok()
    );
}
pub(crate) fn propose(
    backend: &impl Projector,
    previous: Option<usize>,
    context: &[u32],
    dst: &mut [u32],
    stats: &mut super::service::Stats,
) -> Option<Attempt> {
    let data = DATA.get()?;
    if data.mode == "base" || dst.is_empty() {
        return None;
    }
    let row = previous?;
    let start = Instant::now();
    stats.opps += 1;
    let bucket = data.index.get(context.last().unwrap());
    let mut out = [NONE; 7];
    if data.mode == "freq" {
        if let Some(b) = bucket {
            out[..2].copy_from_slice(&b.common)
        }
    } else if data.mode == "ngram" {
        if let Some(b) = bucket {
            let mut longest = 1;
            for &i in &b.rows {
                let mut n = 1;
                // Only positions with at least two future ids are indexed.
                // A missing third id identifies the last row of a sequence.
                while n < context.len().min(8)
                    && i >= n
                    && data.suffix[i - n][3] != NONE
                    && data.suffix[i - n][0] == context[context.len() - n - 1]
                {
                    n += 1;
                }
                if n > longest {
                    longest = n;
                    out.copy_from_slice(&data.suffix[i][1..]);
                }
            }
        }
    } else if data.mode == "linear" || bucket.is_some() {
        let mut h = [0f32; 2560];
        let copy = Instant::now();
        backend.hidden_row(row, &mut h);
        stats.copy_ns += copy.elapsed().as_nanos() as u64;
        stats.reads += 1;
        let x = data.heads.features(&h);
        if data.mode == "linear" {
            let pred = data.heads.linear(&x);
            if pred.score[0] >= 0.20 {
                out[0] = pred.ids[0];
                if pred.score[1] >= 0.20 {
                    out[1] = pred.ids[1]
                }
            }
        } else {
            let b = bits(&x);
            let mut best = (u32::MAX, 0);
            for &id in &bucket.unwrap().rows {
                let v = &data.heads.keys[id].bits;
                let mut distance = 0;
                for j in 0..WORDS {
                    distance += (v[j] ^ b[j]).count_ones();
                }
                if distance < best.0 {
                    best = (distance, id)
                }
            }
            let similarity = 1. - best.0 as f32 / D as f32;
            if similarity >= 0.74 {
                let length = if data.mode == "one" {
                    1
                } else if data.mode == "span" && similarity >= 0.80 {
                    7
                } else {
                    2
                };
                out[..length].copy_from_slice(&data.suffix[best.1][1..=length]);
            }
        }
    }
    let used = out
        .iter()
        .take(dst.len())
        .take_while(|&&id| id < 151643)
        .count();
    let attempt = if used > 0 {
        let before = [dst[0], dst.get(1).copied().unwrap_or(NONE)];
        stats.hints += 1;
        stats.offered += used;
        stats.changed += usize::from(out[0] != before[0]);
        stats.twos += usize::from(used >= 2);
        dst[..used].copy_from_slice(&out[..used]);
        Some(Attempt { before, used })
    } else {
        None
    };
    stats.head_ns += start.elapsed().as_nanos() as u64;
    attempt
}
