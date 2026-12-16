use super::{
    Pool,
    transposed::{self, Transposed},
};
use crate::Activation;
use std::{cell::RefCell, sync::OnceLock, time::Instant};

pub(super) const GROUPS: usize = 608;
pub(super) const HOT: usize = 304;
pub(super) const STOPS: [usize; 5] = [0, 2, 5, 8, 9];
const F: usize = 9728;
const BLOCK: usize = 2368;
const GATE: usize = 5957216 + 319075840 + 2 * 63888384 + 35861504;
const UP: usize = GATE + 14018560;

#[derive(Default, Copy, Clone)]
pub(super) struct Counts {
    pub direct: usize,
    pub fallback: usize,
    pub ends: [usize; 5],
}
impl Counts {
    pub fn add(&mut self, r: Self) {
        self.direct += r.direct;
        self.fallback += r.fallback;
        for i in 0..5 {
            self.ends[i] += r.ends[i]
        }
    }
}
struct Record {
    n: usize,
    ns: u128,
    c: Counts,
    saved: usize,
    verified: usize,
}
#[repr(align(64))]
pub(super) struct Bound {
    pub tail: [[f32; 16]; 5],
}
struct Plan {
    mode: String,
    order: Vec<usize>,
    prior: Vec<f32>,
}
static PLAN: OnceLock<Plan> = OnceLock::new();
static BOUNDS: OnceLock<Vec<Bound>> = OnceLock::new();
thread_local! {
    static RECORDS:RefCell<Vec<Record>>=const{RefCell::new(Vec::new())};
    static OTHER:RefCell<usize>=const{RefCell::new(0)};
    static SCRATCH:RefCell<Vec<f32>>=const{RefCell::new(Vec::new())};
}
pub fn init() {
    let mode = std::env::var("FFN_ROUTE").unwrap();
    assert!(matches!(mode.as_str(), "base" | "route" | "audit"));
    let (_, o, _, g, _) = crate::shared::layers().nth(2).unwrap();
    assert_eq!(o + g, GATE);
    let b = std::fs::read("plan.bin").unwrap();
    assert_eq!(b.len(), 6 * F);
    let order: Vec<_> = b[..2 * F]
        .chunks_exact(2)
        .map(|v| u16::from_le_bytes(v.try_into().unwrap()) as usize)
        .collect();
    let mut check = order.clone();
    check.sort_unstable();
    assert!(check.into_iter().eq(0..F));
    let prior: Vec<_> = b[2 * F..]
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    assert!(prior.iter().all(|x| x.is_finite() && *x >= 0.0));
    assert!(PLAN.set(Plan { mode, order, prior }).is_ok());
}
fn bounds(up: &Transposed) -> Vec<Bound> {
    let blocks = transposed::route_blocks(up);
    (HOT..GROUPS)
        .map(|g| {
            let mut tail = [[0f32; 16]; 5];
            for r in 0..16 {
                let (mut ss, mut err) = (0f64, 0f64);
                for b in (0..10).rev() {
                    let q = &blocks[g * 10 + b];
                    let d = crate::mixed::f16_to_f32(q.d_f16[r]) as f64;
                    let m = crate::mixed::f16_to_f32(q.dm_f16[r]) as f64;
                    for h in 0..8 {
                        let scale = d * q.scales[h][r] as f64;
                        let bias = m * q.mins[h][r] as f64;
                        for j in 0..32 {
                            let raw = q.qs[h / 2][j / 2][2 * r + j % 2];
                            let v = ((raw >> (4 * (h % 2))) & 15) as f64 * scale;
                            ss += (v - bias).powi(2);
                            err += (v.abs() + bias.abs()).powi(2);
                        }
                    }
                    // Integer dot products fit i32 (256*8191*15*63 < i32::MAX).
                    // Cushion for f32 conversion, multiplications and subtraction
                    // before accumulation. Norms use the physically packed Q4 bytes.
                    if let Some(k) = STOPS.iter().position(|&s| s == b) {
                        tail[k][r] = (ss.sqrt() + 0.0001 * err.sqrt()) as f32;
                        assert!(tail[k][r].is_finite());
                    }
                }
            }
            Bound { tail }
        })
        .collect()
}
pub(super) fn pack(pool: &mut Pool, offset: usize, w: &[u8]) -> Option<Transposed> {
    let plan = PLAN.get().unwrap();
    if plan.mode == "base" || !matches!(offset, GATE | UP) {
        return None;
    }
    assert_eq!(w.len(), F * 1440);
    let mut bytes = Vec::with_capacity(w.len());
    for &r in &plan.order {
        bytes.extend_from_slice(&w[r * 1440..][..1440]);
    }
    let mat = Transposed::from_q4(pool, &bytes, F, 2560);
    if offset == UP {
        assert!(BOUNDS.set(bounds(&mat)).is_ok());
    }
    Some(mat)
}
pub(super) fn other(n: usize) {
    OTHER.with_borrow_mut(|v| *v += n)
}
pub fn report(batch: usize) {
    let other = OTHER.with_borrow_mut(std::mem::take);
    eprintln!("OTHER {batch} {other}");
    RECORDS.with_borrow_mut(|v| {
        for r in v.drain(..) {
            let [a, b, c, d, e] = r.c.ends;
            eprintln!(
                "ROUTE {batch} {} {} {} {} {a} {b} {c} {d} {e} {} {}",
                r.n, r.ns, r.c.direct, r.c.fallback, r.saved, r.verified
            );
        }
    });
}
pub(super) fn run(
    pool: &mut Pool,
    offset: usize,
    g: &Transposed,
    u: &Transposed,
    act: &[Activation],
    out: &mut [f32],
) {
    if offset != GATE {
        other(g.byte_len() + u.byte_len());
        pool.run_swiglu_transposed(act, g, u, out);
        return;
    }
    let plan = PLAN.get().unwrap();
    let n = act.len();
    assert_eq!(out.len(), F * n);
    assert_eq!(g.byte_len() + u.byte_len(), 2 * BLOCK * GROUPS * 10);
    let now = Instant::now();
    let mut c = Counts {
        direct: HOT,
        ..Counts::default()
    };
    if plan.mode == "base" {
        pool.run_swiglu_transposed(act, g, u, out);
    } else {
        SCRATCH.with_borrow_mut(|tmp| {
            tmp.resize(n * F, 0.);
            if n > 8 {
                pool.run_swiglu_transposed(act, g, u, tmp);
                for (src, dst) in tmp.chunks_exact(F).zip(out.chunks_exact_mut(F)) {
                    for (i, &k) in plan.order.iter().enumerate() {
                        dst[k] = src[i]
                    }
                }
            } else {
                c = transposed::routed(pool, g, u, act, tmp, BOUNDS.get().unwrap(), &plan.prior);
                for (t, dst) in out.chunks_exact_mut(F).enumerate() {
                    for (i, row) in tmp.chunks_exact(n * 16).enumerate() {
                        for r in 0..16 {
                            dst[plan.order[i * 16 + r]] = row[t * 16 + r]
                        }
                    }
                }
            }
        });
    }
    let ns = now.elapsed().as_nanos();
    let mut verified = 0;
    if plan.mode == "audit" {
        let mut reference = vec![0.; n * F];
        pool.run_swiglu_transposed(act, g, u, &mut reference);
        let mut dense = vec![0.; F];
        let mut a = act[0].clone();
        let mut b = a.clone();
        for (src, dst) in reference.chunks_exact(F).zip(out.chunks_exact(F)) {
            for (i, &k) in plan.order.iter().enumerate() {
                dense[k] = src[i]
            }
            a.quantize(&dense);
            b.quantize(dst);
            assert_eq!(a.step.to_bits(), b.step.to_bits(), "scale mismatch");
            assert!(a.q == b.q && a.sums == b.sums, "activation mismatch");
            verified += 1;
        }
    }
    assert_eq!(c.direct + c.fallback + c.ends.iter().sum::<usize>(), HOT);
    let saved = STOPS
        .iter()
        .zip(c.ends)
        .map(|(&k, count)| (10 - k) * BLOCK * count)
        .sum();
    RECORDS.with_borrow_mut(|v| {
        v.push(Record {
            n,
            ns,
            c,
            saved,
            verified,
        })
    });
}
