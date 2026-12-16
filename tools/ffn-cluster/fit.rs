// Build 16-wide Gate/Up groups from weighted FFN top-decile co-activation.
// Each 1216-channel band limits the range of mean channel energy in a cluster.
use std::{
    fs,
    io::{BufReader, Read, Write},
};
const F: usize = 9728;
const L: usize = 36;
const RECORD: usize = 12 + F * 2;
const K: usize = 973;
fn float(s: &[u8]) -> f32 {
    f32::from_le_bytes(s[..4].try_into().unwrap())
}
fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().unwrap();
    let train = args.next().unwrap() == "fit";
    let norm = fs::read(format!("{dir}/norms.bin")).unwrap();
    let mut file = BufReader::new(fs::File::open(format!("{dir}/trace.bin")).unwrap());
    let size = file.get_ref().metadata().unwrap().len() as usize;
    assert_eq!(size % (8 + L * RECORD), 0);
    let mut seen = [0; 32];
    let mut pos = 0;
    let mut rec = vec![0; RECORD];
    let mut weights = vec![0.; L * F];
    let mut active = vec![[0u64; 32]; L * F];
    let mut scores = vec![0f32; F];
    let orders = if train {
        vec![]
    } else {
        ["hot", "cluster"]
            .map(|name| {
                let b = fs::read(format!("{name}.bin")).unwrap();
                b.chunks_exact(2)
                    .map(|x| u16::from_le_bytes([x[0], x[1]]) as usize)
                    .collect::<Vec<_>>()
            })
            .to_vec()
    };
    let sizes: Vec<usize> = if train {
        vec![]
    } else {
        fs::read_to_string("sizes.txt")
            .unwrap()
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    };
    let mut counts = vec![[[0u64; 7]; 3]; L];
    for _ in 0..size / (8 + L * RECORD) {
        let mut h = [0u8; 8];
        file.read_exact(&mut h).unwrap();
        let id = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
        seen[id] += 1;
        for l in 0..L {
            file.read_exact(&mut rec).unwrap();
            if seen[id] == 1 {
                continue;
            }
            for (i, s) in scores.iter_mut().enumerate() {
                let j = 12 + i * 2;
                let q = i16::from_le_bytes([rec[j], rec[j + 1]]);
                *s = (q as f32 * float(&norm[4 * (l * F + i)..])).powi(2)
            }
            let mut rank: Vec<_> = (0..F).collect();
            rank.select_nth_unstable_by(K, |&a, &b| {
                scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
            });
            let den = scores.iter().map(|&s| s as f64).sum::<f64>();
            assert!(den > 0. && den.is_finite());
            if train {
                for i in 0..F {
                    weights[l * F + i] += scores[i] as f64 / den
                }
                for &i in &rank[..K] {
                    active[l * F + i][pos / 64] |= 1u64 << (pos % 64)
                }
            } else {
                let mut hits = [false; F];
                for &i in &rank[..K] {
                    hits[i] = true
                }
                for o in 0..3 {
                    let mut sum = [0.; 2];
                    let mut active256 = 0u64;
                    let mut nonzero16 = 0;
                    let mut nonzero256 = 0u64;
                    for g in 0..F / 16 {
                        let mut touched = false;
                        let mut nz = false;
                        for j in g * 16..g * 16 + 16 {
                            let i = if o == 0 { j } else { orders[o - 1][l * F + j] };
                            touched |= hits[i];
                            nz |= scores[i] > 0.;
                            for k in 0..2 {
                                if j >= sizes[l * 2 + k] {
                                    sum[k] += scores[i] as f64
                                }
                            }
                        }
                        if touched {
                            active256 |= 1 << (g / 16)
                        }
                        if nz {
                            nonzero16 += 1;
                            nonzero256 |= 1 << (g / 16)
                        }
                        counts[l][o][0] += touched as u64;
                    }
                    counts[l][o][1] += active256.count_ones() as u64;
                    counts[l][o][2] += 1;
                    counts[l][o][3] += nonzero16;
                    counts[l][o][4] += nonzero256.count_ones() as u64;
                    for k in 0..2 {
                        counts[l][o][5 + k] += (sum[k] / den * 1e12).round() as u64
                    }
                }
            }
        }
        if seen[id] > 1 {
            pos += 1
        }
    }
    assert!(seen.iter().all(|&x| x > 0));
    eprintln!("decoded positions {pos}");
    if !train {
        println!(
            "layer,layout,positions,blocks16_top10,blocks256_top10,blocks16_nonzero,blocks256_nonzero,omitted_safe,omitted_fast"
        );
        for (l, c) in counts.iter().enumerate() {
            for (o, t) in c.iter().enumerate() {
                println!(
                    "{l},{},{},{},{},{},{},{},{}",
                    ["original", "hot", "cluster"][o],
                    t[2],
                    t[0] as f64 / pos as f64,
                    t[1] as f64 / pos as f64,
                    t[3] as f64 / pos as f64,
                    t[4] as f64 / pos as f64,
                    t[5] as f64 / 1e12 / pos as f64,
                    t[6] as f64 / 1e12 / pos as f64
                )
            }
        }
        return;
    }
    let mut hot = fs::File::create_new("hot.bin").unwrap();
    let mut grouped = fs::File::create_new("cluster.bin").unwrap();
    let words = (pos + 63) / 64;
    for l in 0..L {
        let w = &weights[l * F..][..F];
        let a = &active[l * F..][..F];
        let mut order: Vec<_> = (0..F).collect();
        order.sort_by(|&i, &j| w[j].total_cmp(&w[i]).then(i.cmp(&j)));
        for &i in &order {
            hot.write_all(&(i as u16).to_le_bytes()).unwrap()
        }
        let mut groups = Vec::new();
        for band in order.chunks(1216) {
            let mut pool = band.to_vec();
            while !pool.is_empty() {
                let seed = pool[0];
                // Greedy nearest-neighbor clustering, Jaccard distance on token masks.
                let similarity = |i: usize| {
                    let (mut n, mut d) = (0u32, 0u32);
                    for j in 0..words {
                        n += (a[i][j] & a[seed][j]).count_ones();
                        d += (a[i][j] | a[seed][j]).count_ones()
                    }
                    if d == 0 { 1.0 } else { n as f32 / d as f32 }
                };
                let mut scored: Vec<_> = pool.iter().skip(1).map(|&i| (similarity(i), i)).collect();
                if scored.len() > 15 {
                    scored
                        .select_nth_unstable_by(15, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                }
                let mut g = vec![seed];
                g.extend(scored[..15].iter().map(|x| x.1));
                pool.retain(|i| !g.contains(i));
                groups.push((g.iter().map(|&i| w[i]).sum::<f64>(), g));
            }
        }
        groups.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (_, g) in groups {
            for i in g {
                grouped.write_all(&(i as u16).to_le_bytes()).unwrap()
            }
        }
    }
}
