mod heads;
use heads::*;
use std::{
    fs,
    io::{BufWriter, Write},
    thread,
};

struct Sample {
    h: Vec<f32>,
    next: [u32; 2],
    cur: u32,
}
fn read_set(id: usize) -> Vec<Sample> {
    let raw = fs::read(format!("{id:04}.bin")).unwrap();
    assert_eq!(raw.len() % 10252, 0);
    let word = |p: &[u8]| u32::from_le_bytes(p[..4].try_into().unwrap());
    let mut items: Vec<Vec<(u32, Vec<f32>)>> = (0..32).map(|_| Vec::new()).collect();
    for rec in raw.chunks_exact(10252) {
        let q = &mut items[word(rec) as usize];
        assert_eq!(word(&rec[4..]) as usize, q.len());
        q.push((
            word(&rec[8..]),
            rec[12..]
                .chunks_exact(4)
                .map(|b| f32::from_bits(word(b)))
                .collect(),
        ));
    }
    let text = fs::read_to_string(format!("{id:04}.txt")).unwrap();
    let mut count = 0;
    for line in text.lines().filter(|x| x.starts_with("ROW\t")).take(32) {
        let v: Vec<_> = line.split('\t').collect();
        let seq: Vec<u32> = v[12]
            .trim_matches(['[', ']'])
            .split(',')
            .map(|s| s.trim().parse().unwrap())
            .collect();
        assert_eq!(v[3].parse::<usize>().unwrap(), count);
        assert!(items[count].iter().map(|t| t.0).eq(seq));
        count += 1;
    }
    assert_eq!(count, 32);
    let mut result = vec![];
    for seq in items {
        for s in seq.windows(3) {
            result.push(Sample {
                h: s[0].1.clone(),
                cur: s[0].0,
                next: [s[1].0, s[2].0],
            })
        }
    }
    result
}
fn fit(rows: &[Sample]) -> Heads {
    let n = rows.len();
    let mut freq = vec![0usize; 151646];
    let mut mean = vec![0f32; D];
    let mut scale = vec![0f32; D];
    let mut x: Vec<_> = rows.iter().map(|r| row(&r.h)).collect();
    for (r, ex) in rows.iter().zip(&x) {
        for &id in &r.next {
            freq[id as usize] += 1
        }
        for i in 0..D {
            mean[i] += ex[i]
        }
    }
    for m in &mut mean {
        *m /= n as f32
    }
    for u in &mut x {
        for j in 0..D {
            u[j] -= mean[j];
            scale[j] += u[j] * u[j]
        }
    }
    for v in &mut scale {
        *v = 1. / (*v / n as f32).sqrt().max(0.0001)
    }
    for u in &mut x {
        for j in 0..D {
            u[j] *= scale[j]
        }
    }
    let mut vocab: Vec<u32> = (0..151643).collect();
    vocab.sort_by_key(|&k| std::cmp::Reverse(freq[k as usize]));
    vocab.truncate(C);
    let mut tag = vec![C; 151646];
    for (j, &k) in vocab.iter().enumerate() {
        tag[k as usize] = j
    }
    let labels: Vec<_> = rows
        .iter()
        .map(|r| r.next.map(|id| tag[id as usize]))
        .collect();
    let mut bias = vec![0f32; 2 * C];
    for y in &labels {
        for k in 0..2 {
            if y[k] < C {
                bias[k * C + y[k]] += 1.
            }
        }
    }
    for v in &mut bias {
        *v /= n as f32
    }
    let keys = rows
        .iter()
        .zip(&x)
        .map(|(r, x)| Key {
            bits: bits(x),
            next: r.next,
        })
        .collect();
    let mut g = vec![[0f32; D]; D];
    let mut w = vec![0f32; D * C * 2];
    // Normal equations with ridge regularization on standardized features.
    thread::scope(|s| {
        let slice = 80;
        for (block, (mat, out)) in g
            .chunks_mut(slice)
            .zip(w.chunks_mut(slice * C * 2))
            .enumerate()
        {
            let x = &x;
            let labels = &labels;
            s.spawn(move || {
                for (i, (dst, rhs)) in mat.iter_mut().zip(out.chunks_exact_mut(C * 2)).enumerate() {
                    let k = block * slice + i;
                    for (u, y) in x.iter().zip(labels) {
                        let a = u[k];
                        for j in 0..=k {
                            dst[j] += a * u[j];
                        }
                        if y[0] < C {
                            rhs[y[0]] += a
                        }
                        if y[1] < C {
                            rhs[C + y[1]] += a
                        }
                    }
                    dst[k] += 0.15 * n as f32;
                }
            });
        }
    });
    // Cholesky solve for both horizons.
    for i in 0..D {
        for j in 0..=i {
            let mut v = g[i][j] as f64;
            for p in 0..j {
                v -= g[i][p] as f64 * g[j][p] as f64
            }
            if i == j {
                assert!(v > 0.);
                g[i][i] = v.sqrt() as f32
            } else {
                g[i][j] = v as f32 / g[j][j]
            }
        }
    }
    for step in 0..2 * D {
        let i = if step < D { step } else { 2 * D - 1 - step };
        let mut tmp = [0f32; 2 * C];
        tmp.copy_from_slice(&w[i * 2 * C..][..2 * C]);
        let range = if step < D { 0..i } else { i + 1..D };
        for j in range {
            let coef = if step < D { g[i][j] } else { g[j][i] };
            for k in 0..2 * C {
                tmp[k] -= coef * w[j * 2 * C + k]
            }
        }
        for k in 0..2 * C {
            w[i * 2 * C + k] = tmp[k] / g[i][i]
        }
    }
    assert!(w.iter().all(|v| v.is_finite()));
    Heads {
        mean,
        scale,
        w,
        bias,
        vocab,
        keys,
    }
}
fn main() {
    let rows: Vec<_> = (1..=10).flat_map(read_set).collect();
    let h = fit(&rows);
    let mut file = BufWriter::new(fs::File::create_new("heads.bin").unwrap());
    for t in [0x48443031u32, rows.len() as u32]
        .into_iter()
        .chain(h.vocab.iter().copied())
    {
        file.write_all(&t.to_le_bytes()).unwrap();
    }
    for v in h.mean.iter().chain(&h.scale).chain(&h.bias).chain(&h.w) {
        file.write_all(&v.to_le_bytes()).unwrap();
    }
    for r in &h.keys {
        for t in r.next {
            file.write_all(&t.to_le_bytes()).unwrap()
        }
        for b in r.bits {
            file.write_all(&b.to_le_bytes()).unwrap()
        }
    }
    file.flush().unwrap();
    let h = Heads::load("heads.bin");
    println!(
        "train {} samples, {} classes, {} features",
        rows.len(),
        h.vocab.len(),
        D
    );
    let mut log = BufWriter::new(fs::File::create_new("holdout.csv").unwrap());
    writeln!(
        log,
        "set,cur,next1,next2,linear1,linear2,score1,score2,near1,near2,similarity"
    )
    .unwrap();
    for n in 11..=12 {
        let val = read_set(n);
        for r in &val {
            let x = h.features(&r.h);
            let p = h.linear(&x);
            let q = h.retrieve(&x);
            writeln!(
                log,
                "{n},{},{},{},{},{},{},{},{},{},{}",
                r.cur,
                r.next[0],
                r.next[1],
                p.ids[0],
                p.ids[1],
                p.score[0],
                p.score[1],
                q.ids[0],
                q.ids[1],
                q.score[0]
            )
            .unwrap();
        }
        println!("holdout {n} {}", val.len());
    }
    log.flush().unwrap();
}
