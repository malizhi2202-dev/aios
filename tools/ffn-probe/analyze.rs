// Analyze verified, generated positions only. Run inside the run directory.
use std::{
    fs,
    io::{BufReader, BufWriter, Read, Write},
};
const L: usize = 36;
const F: usize = 9728;
const K: usize = 973;
const W: usize = F / 64;
const RECORD: usize = 12 + 2 * F;
type Mask = [u64; W];
fn f(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}
fn dot(a: &Mask, b: &Mask) -> usize {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x & y).count_ones() as usize)
        .sum()
}
fn mask(rank: &[usize]) -> Mask {
    let mut m = [0; W];
    for &i in &rank[..K] {
        m[i / 64] |= 1 << (i % 64)
    }
    m
}
fn vote(m: &Mask, v: &mut [u16]) {
    for (i, &word) in m.iter().enumerate() {
        let mut w = word;
        while w != 0 {
            v[i * 64 + w.trailing_zeros() as usize] += 1;
            w &= w - 1
        }
    }
}
fn popular(v: &[u16]) -> Mask {
    let mut r: Vec<_> = (0..F).collect();
    r.select_nth_unstable_by(K, |&i, &j| v[j].cmp(&v[i]).then(i.cmp(&j)));
    mask(&r)
}
fn main() {
    let norm = fs::read("norms.bin").unwrap();
    assert_eq!(norm.len(), L * F * 4);
    let mut input = BufReader::new(fs::File::open("trace.bin").unwrap());
    let mut rows = BufWriter::new(fs::File::create("positions.csv").unwrap());
    writeln!(rows,"id,pos,token,layer,residual_ratio,top10_energy,top25_energy,top50_energy,nonzero,blocks256,raw_overlap").unwrap();
    let mut total = vec![vec![0f64; F]; L];
    let mut hit = vec![vec![0usize; F]; L];
    let mut tags = Vec::new();
    let mut pos = [0; 32];
    let mut masks = vec![Vec::<Mask>::new(); L];
    let mut rec = vec![0; RECORD];
    let mut score = vec![0f32; F];
    let mut raw = vec![0u16; F];
    let size = input.get_ref().metadata().unwrap().len() as usize;
    assert_eq!(size % (8 + L * RECORD), 0);
    for _ in 0..size / (8 + L * RECORD) {
        let mut hdr = [0u8; 8];
        input.read_exact(&mut hdr).unwrap();
        let id = u32::from_le_bytes(hdr[..4].try_into().unwrap()) as usize;
        let token = u32::from_le_bytes(hdr[4..].try_into().unwrap());
        let p = pos[id];
        pos[id] += 1;
        if p != 0 {
            tags.push((id, p))
        }
        for layer in 0..L {
            input.read_exact(&mut rec).unwrap();
            let ratio = f(&rec[4..]) / f(&rec);
            assert!(ratio.is_finite() && f(&rec[8..]) > 0.);
            // The activation step is shared by all channels, so cancels in ranks and shares.
            for i in 0..F {
                let a = 12 + 2 * i;
                raw[i] = i16::from_le_bytes([rec[a], rec[a + 1]]).unsigned_abs();
                score[i] = (raw[i] as f32 * f(&norm[(layer * F + i) * 4..])).powi(2);
            }
            let mut rank: Vec<_> = (0..F).collect();
            rank.sort_unstable_by(|&i, &j| score[j].total_cmp(&score[i]).then(i.cmp(&j)));
            let energy = |k: usize| rank[..k].iter().map(|&i| score[i] as f64).sum::<f64>();
            let e = energy(F);
            assert!(e > 0. && e.is_finite());
            if p > 0 {
                for i in 0..F {
                    total[layer][i] += score[i] as f64 / e
                }
                for &i in &rank[..K] {
                    hit[layer][i] += 1
                }
            }
            let top = mask(&rank);
            let blocks = top
                .chunks_exact(4)
                .filter(|c| c.iter().any(|&w| w != 0))
                .count();
            let nz = raw.iter().filter(|&&v| v > 0).count();
            let shares = [energy(K) / e, energy(F / 4) / e, energy(F / 2) / e];
            rank.select_nth_unstable_by(K, |&i, &j| raw[j].cmp(&raw[i]).then(i.cmp(&j)));
            let agree = dot(&top, &mask(&rank));
            writeln!(
                rows,
                "{id},{p},{token},{layer},{ratio},{},{},{},{nz},{blocks},{agree}",
                shares[0], shares[1], shares[2]
            )
            .unwrap();
            if p != 0 {
                masks[layer].push(top)
            }
        }
    }
    rows.flush().unwrap();
    let mut detail = BufWriter::new(fs::File::create("channels.csv").unwrap());
    writeln!(detail, "layer,rank,channel,mean_energy_share,top10_rate").unwrap();
    for l in 0..L {
        let mut order: Vec<_> = (0..F).collect();
        order.sort_by(|&i, &j| total[l][j].total_cmp(&total[l][i]));
        assert!((total[l].iter().sum::<f64>() - tags.len() as f64).abs() < 1e-5);
        for (r, i) in order.into_iter().enumerate() {
            writeln!(
                detail,
                "{l},{},{i},{},{}",
                r + 1,
                total[l][i] / tags.len() as f64,
                hit[l][i] as f64 / tags.len() as f64
            )
            .unwrap()
        }
    }
    detail.flush().unwrap();
    println!("tokens={pos:?}, decode={}", tags.len());
    let mut out = BufWriter::new(fs::File::create("links.csv").unwrap());
    writeln!(
        out,
        "id,pos,layer,prev,far,other,static_top,from_layer,neighbor"
    )
    .unwrap();
    // Train on the first 16 questions only. Never use later positions of the test question as features.
    let train: Vec<usize> = (0..tags.len()).filter(|&i| tags[i].0 < 16).collect();
    for l in 0..L {
        let m = &masks[l];
        let mut v = vec![0u16; F];
        for &j in &train {
            vote(&m[j], &mut v)
        }
        let fixed = popular(&v);
        let mut last = [None; 32];
        let mut indices = vec![Vec::new(); 32];
        for (i, &(id, _)) in tags.iter().enumerate() {
            indices[id].push(i)
        }
        for (i, &(id, p)) in tags.iter().enumerate() {
            let prev = last[id];
            last[id] = Some(i);
            if p == 1 {
                continue;
            }
            let a = dot(&m[i], &m[prev.unwrap()]);
            // Same question, order-independent expected overlap with a random other position.
            let far = indices[id]
                .iter()
                .filter(|&&j| j != i)
                .map(|&j| dot(&m[i], &m[j]))
                .sum::<usize>() as f64
                / (indices[id].len() - 1) as f64;
            let other: Vec<_> = indices
                .iter()
                .enumerate()
                .filter(|(k, _)| *k != id)
                .filter_map(|(_, xs)| xs.get(p - 1))
                .collect();
            let cross = other.iter().map(|&&j| dot(&m[i], &m[j])).sum::<usize>() as f64
                / other.len().max(1) as f64;
            let mut pred = -1;
            let mut nn = 0;
            if id >= 16 && l > 0 {
                let src = &masks[l - 1];
                let mut near: Vec<_> = train.iter().map(|&j| (dot(&src[i], &src[j]), j)).collect();
                near.select_nth_unstable_by(16, |a, b| b.cmp(a));
                v.fill(0);
                for &(_, j) in &near[..16] {
                    vote(&m[j], &mut v)
                }
                pred = dot(&m[i], &popular(&v)) as i32;
                nn = near[..16].iter().map(|x| x.0).max().unwrap();
            }
            writeln!(
                out,
                "{id},{p},{l},{a},{far},{cross},{},{pred},{nn}",
                dot(&m[i], &fixed)
            )
            .unwrap();
        }
    }
}
