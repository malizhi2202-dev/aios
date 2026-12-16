// Compile in the isolated run folder. Reuse the pinned engine's original GGUF CPU kernel.
#![allow(unused_imports, dead_code)]
#[path = "engine/src/kernel.rs"]
mod kernel;
use kernel::Activation;
use std::{
    fs::{File, read},
    io::{Read, Seek, SeekFrom},
};
const F: usize = 9728;
const L: usize = 36;
const REC: usize = 12 + 2 * F;
include!("layout.inc");
fn f(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}
fn q(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[12 + i * 2], b[13 + i * 2]])
}
fn main() {
    let norms = read("norms.bin").unwrap();
    let mut model = File::open(std::env::args().nth(1).unwrap()).unwrap();
    assert_eq!(model.metadata().unwrap().len(), LEN as u64);
    let mut src = File::open("trace.bin").unwrap();
    let mut tags = vec![vec![]; 32];
    let mut offset = 0u64;
    while offset < src.metadata().unwrap().len() {
        src.seek(SeekFrom::Start(offset)).unwrap();
        let mut h = [0u8; 8];
        src.read_exact(&mut h).unwrap();
        tags[u32::from_le_bytes(h[..4].try_into().unwrap()) as usize].push(offset + 8);
        offset += (8 + REC * L) as u64;
    }
    println!("layer,id,pos,norm_diff,err10,err25,err50,prev50");
    for (l, base, six, _, down) in layers() {
        model.seek(SeekFrom::Start((base + down) as u64)).unwrap();
        let width = 38 * if six { 210 } else { 144 };
        let mut w = vec![0; 2560 * width];
        model.read_exact(&mut w).unwrap();
        for (id, seq) in tags.iter().enumerate() {
            let p = seq.len() / 2;
            assert!(p >= 2);
            let mut b = vec![0; REC];
            let mut acts = Vec::new();
            let mut keep = vec![true; F];
            let mut full = Activation {
                q: [0; F],
                sums: [0; 304],
                step: 0.,
            };
            let mut target = 0.;
            for (at, cuts) in [(p, &[F, 973, F / 4, F / 2][..]), (p - 1, &[F / 2][..])] {
                src.seek(SeekFrom::Start(seq[at] + (l * REC) as u64))
                    .unwrap();
                src.read_exact(&mut b).unwrap();
                if at == p {
                    target = f(&b[4..]);
                    full.step = f(&b[8..]);
                    for i in 0..F {
                        full.q[i] = q(&b, i)
                    }
                }
                let value =
                    |i: usize| q(&b, i).unsigned_abs() as f32 * f(&norms[(l * F + i) * 4..]);
                let mut rank: Vec<_> = (0..F).collect();
                rank.sort_unstable_by(|&i, &j| value(j).total_cmp(&value(i)).then(i.cmp(&j)));
                for &cut in cuts {
                    keep.fill(false);
                    for &i in &rank[..cut] {
                        keep[i] = true
                    }
                    let mut a = full.clone();
                    for i in 0..F {
                        if !keep[i] {
                            a.q[i] = 0
                        }
                    }
                    for (s, v) in a.sums.iter_mut().zip(a.q.chunks_exact(32)) {
                        *s = v.iter().map(|&q| q as i32).sum()
                    }
                    acts.push(a);
                }
            }
            let mut ss = [0f64; 5];
            for row in w.chunks_exact(width) {
                let v = if six {
                    Activation::rows::<true, 5>(&acts, row)
                } else {
                    Activation::rows::<false, 5>(&acts, row)
                };
                ss[0] += (v[0] as f64).powi(2);
                for j in 1..5 {
                    ss[j] += ((v[j] - v[0]) as f64).powi(2)
                }
            }
            let check = (ss[0].sqrt() / target as f64 - 1.).abs();
            assert!(check < 0.0001, "{l} {id} {check}");
            let e = |j: usize| (ss[j] / ss[0]).sqrt();
            println!("{l},{id},{p},{check},{},{},{},{}", e(1), e(2), e(3), e(4))
        }
    }
}
