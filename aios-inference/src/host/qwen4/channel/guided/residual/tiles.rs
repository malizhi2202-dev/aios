use super::*;
use std::sync::mpsc::{SyncSender, sync_channel};

// Each slot carries its own storage, never a borrowed pointer into a recyclable reader.
pub(crate) struct Async {
    workers: Vec<SyncSender<(Resident, usize)>>,
    next: usize,
}
impl Async {
    pub(crate) fn new() -> Self {
        let workers = (0..4)
            .map(|_| {
                let (tx, rx) = sync_channel::<(Resident, usize)>(32);
                std::thread::spawn(move || {
                    for (r, id) in rx {
                        r.load(id);
                    }
                });
                tx
            })
            .collect();
        Self { workers, next: 0 }
    }
}
impl Resident {
    pub(super) fn needs(&self, id: usize, v: &[f32]) -> bool {
        let start = PROJECTION + id * RECORD;
        let (head, threshold) = self.policy.data[start..start + RECORD].split_at(HEAD);
        risk(head, v) >= f32::from_le_bytes(threshold.try_into().unwrap())
    }
    pub(super) fn load(&self, id: usize) -> &Buffer {
        self.diff.get_or_init(|| {
            let mut buf = Buffer::empty(CORRECTION);
            buf.fill(self.policy.diff.as_ref().unwrap(), id);
            self.policy.counters.loads.fetch_add(1, Ordering::Relaxed);
            buf
        })
    }
    pub(crate) fn ready(&self) -> bool {
        self.diff.get().is_some()
    }
    pub(crate) fn submit<'a>(
        &self,
        q: &mut Async,
        id: usize,
        mut inputs: impl Iterator<Item = &'a [f32]>,
    ) -> bool {
        if self.policy.diff.is_none() || self.ready() || !inputs.any(|v| self.needs(id, v)) {
            return false;
        }
        q.workers[q.next].send((self.clone(), id)).unwrap();
        q.next = (q.next + 1) % q.workers.len();
        true
    }
}

// Pair gate/up tiles before advancing to the next channels. Within a tile
// each vector dot product consumes one weight row for all matching positions.
pub(crate) fn tiled<const N: usize>(
    g: &[u8],
    d: &[u8],
    xs: [&[f32]; N],
    q4: bool,
    delta: Option<(&[u8], [bool; N])>,
) -> [Vec<f32>; N] {
    if !q4 && delta.is_none() {
        let half = g.len() / 2;
        let all = q8::local_batch(g, xs);
        let rows = half / (DIM / 32 * q8::block_bytes());
        let mid: [Vec<f32>; N] = all.map(|v| {
            (0..rows)
                .map(|i| silu(v[i]) * v[rows + i])
                .collect()
        });
        return q8::local_batch(d, mid.each_ref().map(Vec::as_slice));
    }
    let proj = |w: &[u8], v: [&[f32]; N]| {
        if q4 {
            many4(w, v)
        } else {
            q8::local_batch(w, v)
        }
    };
    let block = if q4 { 18 } else { 34 };
    let row = DIM / 32 * block;
    let (gate, up) = g.split_at(g.len() / 2);
    let mut mid: [Vec<f32>; N] = std::array::from_fn(|_| Vec::with_capacity(gate.len() / row));
    for (a, b) in gate.chunks(64 * row).zip(up.chunks(64 * row)) {
        let mut l = proj(a, xs);
        let mut h = proj(b, xs);
        if let Some((diff, high)) = delta {
            assert_eq!(a.len(), MID);
            add_selected(&diff[..MID], xs, high, &mut l);
            add_selected(&diff[MID..2 * MID], xs, high, &mut h);
        }
        for i in 0..N {
            mid[i].extend(l[i].iter().zip(&h[i]).map(|(&x, &y)| silu(x) * y))
        }
    }
    let z = mid.each_ref().map(Vec::as_slice);
    let stride = mid[0].len() / 32 * block;
    let mut out: [Vec<f32>; N] = std::array::from_fn(|_| Vec::with_capacity(DIM));
    for (k, w) in d.chunks(256 * stride).enumerate() {
        let mut y = proj(w, z);
        if let Some((diff, high)) = delta {
            let off = 2 * MID + k * 256 * stride;
            add_selected(&diff[off..off + w.len()], z, high, &mut y);
        }
        for (o, v) in out.iter_mut().zip(y) {
            o.extend(v)
        }
    }
    out
}

#[test]
fn tiles_match_full_group_with_partial_correction() {
    if !(is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("f16c")
        && is_x86_feature_detected!("fma"))
    {
        return;
    }
    let x: Vec<f32> = (0..DIM).map(|i| (i % 11) as f32 - 4.).collect();
    let z: Vec<f32> = x.iter().rev().copied().collect();
    let xs = [x.as_slice(), z.as_slice()];
    for q4 in [false, true] {
        let n = if q4 { MID } else { CORE };
        let block = if q4 { 18 } else { 34 };
        let mut w = vec![0; 3 * n];
        for (i, b) in w.chunks_exact_mut(block).enumerate() {
            b[1] = 0x20;
            for (j, t) in b[2..].iter_mut().enumerate() {
                *t = (i * 5 + j * 13) as u8
            }
        }
        let diff = q4.then_some((w.as_slice(), [true, false]));
        let (g, d) = w.split_at(2 * n);
        assert_eq!(tiled(g, d, xs, q4, diff), eval_group(g, d, xs, q4, diff));
    }
}
