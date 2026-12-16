use super::{Pool, transposed::Transposed};
use crate::Activation;
use std::{cell::RefCell, sync::OnceLock};
const F: usize = 9728;
const STRIDE: usize = 1440;
struct Layer {
    base: usize,
    order: Vec<usize>,
    keep: usize,
}
struct Plan {
    layers: Vec<Layer>,
    mode: String,
}
static PLAN: OnceLock<Plan> = OnceLock::new();
thread_local! {
    static TMP:RefCell<Vec<f32>>=const {RefCell::new(Vec::new())};
    static BYTES:RefCell<[u64;4]>=const {RefCell::new([0;4])};
}
pub fn charge(kind: usize, bytes: usize) {
    BYTES.with_borrow_mut(|b| b[kind] += bytes as u64)
}
pub fn report(batch: usize) {
    let b = BYTES.with_borrow_mut(std::mem::take);
    eprintln!("TRAFFIC {batch} {} {} {} {}", b[0], b[1], b[2], b[3]);
}
pub fn init() {
    let mode = std::env::var("FFN_MODE").unwrap();
    assert!(matches!(
        mode.as_str(),
        "base" | "full" | "safe" | "fast" | "mask" | "safe_mask" | "heat"
    ));
    let raw = std::fs::read(if mode == "heat" {
        "hot.bin"
    } else {
        "cluster.bin"
    })
    .unwrap();
    let sizes = std::fs::read_to_string("sizes.txt")
        .unwrap()
        .split_whitespace()
        .map(|x| x.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(sizes.len(), 72);
    assert_eq!(raw.len(), 36 * F * 2);
    let layers = crate::shared::layers()
        .map(|(l, o, _, g, _)| {
            let order = raw[2 * l * F..][..2 * F]
                .chunks_exact(2)
                .map(|x| u16::from_le_bytes([x[0], x[1]]) as usize)
                .collect::<Vec<_>>();
            let mut test = order.clone();
            test.sort_unstable();
            assert!(test.into_iter().eq(0..F));
            let keep = match mode.as_str() {
                "base" | "full" => F,
                "safe" | "safe_mask" => sizes[2 * l],
                _ => sizes[2 * l + 1],
            };
            assert!(keep > 0 && keep <= F && keep % 16 == 0);
            Layer {
                base: o + g,
                order,
                keep,
            }
        })
        .collect();
    assert!(PLAN.set(Plan { layers, mode }).is_ok());
}
fn layer(offset: usize) -> (&'static Layer, bool) {
    let p = PLAN.get().unwrap();
    let l = p
        .layers
        .iter()
        .find(|l| offset == l.base || offset == l.base + 14018560)
        .unwrap();
    let rearrange = p.mode == "full" || (!p.mode.ends_with("mask") && l.keep < F);
    (l, rearrange)
}
// Repack complete quantized rows. Never requantize a scale or move a Down column.
pub(super) fn pack(pool: &mut Pool, offset: usize, w: &[u8]) -> Option<Transposed> {
    let (l, reorder) = layer(offset);
    if !reorder {
        return None;
    }
    assert_eq!(w.len(), F * STRIDE);
    let mut buf = Vec::with_capacity(l.keep * STRIDE);
    for &i in &l.order[..l.keep] {
        buf.extend_from_slice(&w[i * STRIDE..][..STRIDE]);
    }
    Some(Transposed::from_q4(pool, &buf, l.keep, 2560))
}
pub(super) fn run(
    pool: &mut Pool,
    offset: usize,
    g: &Transposed,
    u: &Transposed,
    act: &[Activation],
    out: &mut [f32],
) {
    let (l, reorder) = layer(offset);
    let n = g.rows();
    assert_eq!(n, u.rows());
    assert_eq!(n, if reorder { l.keep } else { F });
    charge(0, g.byte_len() + u.byte_len());
    if !reorder {
        pool.run_swiglu_transposed(act, g, u, out);
        if l.keep < F {
            for row in out.chunks_exact_mut(F) {
                for &i in &l.order[l.keep..] {
                    row[i] = 0.;
                }
            }
        }
        return;
    }
    TMP.with_borrow_mut(|tmp| {
        tmp.resize(n * act.len(), 0.);
        pool.run_swiglu_transposed(act, g, u, tmp);
        for (src, dst) in tmp.chunks_exact(n).zip(out.chunks_exact_mut(F)) {
            if n < F {
                dst.fill(0.)
            }
            for (&v, &i) in src.iter().zip(&l.order) {
                dst[i] = v
            }
        }
    })
}
