//! Optional immutable column cache for the backbone expert down projection.
//! Each expert holds signed bytes grouped by input channel, then one expanded
//! scale per 32 channels and output row. All single-expert offsets are 4K aligned.
use super::{Pool, expert::DOWN, weights::Weights};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    os::windows::fs::OpenOptionsExt,
    path::Path,
    sync::{Arc, Mutex},
};

const ROWS: usize = 2048;
const WIDTH: usize = 512;
const CODES: usize = WIDTH * ROWS;
pub(super) const BYTES: usize = CODES + CODES / 32 * 4;
const LAYER_BYTES: u64 = 256 * BYTES as u64;

fn transpose(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), DOWN);
    assert_eq!(dst.len(), BYTES);
    let (codes, scales) = dst.split_at_mut(CODES);
    for j in 0..WIDTH / 32 {
        for (row, line) in src.chunks_exact(WIDTH / 32 * 34).enumerate() {
            let b = &line[j * 34..][..34];
            let scale = crate::mixed::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            assert!(scale.is_finite());
            let p = (j * ROWS + row) * 4;
            scales[p..p + 4].copy_from_slice(&scale.to_le_bytes());
            for i in 0..32 {
                codes[(j * 32 + i) * ROWS + row] = b[2 + i];
            }
        }
    }
}

fn file_name(l: usize) -> String {
    format!("layers.{l}.mlp.experts.down_proj")
}
fn identity(base: &Path) -> String {
    format!(
        "q8-down-f32-columns-v1\t{:x}",
        Sha256::digest(fs::read(base.join("hashes.tsv")).unwrap())
    )
}
pub(super) fn pack(base: &Path, dir: &Path) {
    fs::create_dir(dir).expect("choose an unused directory for the column cache");
    let hashes = fs::read_to_string(base.join("hashes.tsv")).unwrap();
    let mut manifest = format!("{}\n", identity(base));
    let mut src = vec![0; DOWN];
    let mut dst = vec![0; BYTES];
    for l in 0..40 {
        let name = file_name(l);
        let mut input = File::open(base.join(&name)).unwrap();
        assert_eq!(input.metadata().unwrap().len(), 256 * DOWN as u64);
        let mut out = File::create_new(dir.join(&name)).unwrap();
        let mut before = Sha256::new();
        let mut after = Sha256::new();
        for _ in 0..256 {
            input.read_exact(&mut src).unwrap();
            before.update(&src);
            transpose(&src, &mut dst);
            after.update(&dst);
            out.write_all(&dst).unwrap();
        }
        let expected = format!("{:x}\t{name}", before.finalize());
        assert!(
            hashes.lines().any(|v| v == expected),
            "source digest mismatch: {name}"
        );
        out.sync_all().unwrap();
        manifest.push_str(&format!("{:x}\t{name}\n", after.finalize()));
        println!("packed_layer={l} bytes={LAYER_BYTES}");
    }
    File::create_new(dir.join("manifest.tsv"))
        .unwrap()
        .write_all(manifest.as_bytes())
        .unwrap();
}

pub(super) fn validate(base: &Path, dir: &Path, full: bool) {
    let manifest =
        fs::read_to_string(dir.join("manifest.tsv")).expect("missing completed column cache");
    let mut lines = manifest.lines();
    assert_eq!(
        lines.next(),
        Some(identity(base).as_str()),
        "wrong Q8 cache or column format"
    );
    let mut buf = vec![0; 1 << 20];
    for l in 0..40 {
        let (hash, key) = lines.next().unwrap().split_once('\t').unwrap();
        assert_eq!(key, file_name(l));
        assert!(hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()));
        let mut file = File::open(dir.join(key)).unwrap();
        assert_eq!(file.metadata().unwrap().len(), LAYER_BYTES);
        if full {
            let mut digest = Sha256::new();
            loop {
                let n = file.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                digest.update(&buf[..n]);
            }
            assert_eq!(hash, format!("{:x}", digest.finalize()), "{key}");
            println!("verified_layer={l}");
        }
    }
    assert!(lines.next().is_none());
}
pub(super) fn install(weights: &mut Weights, base: &Path, dir: &Path, adaptive: bool) {
    validate(base, dir, false);
    assert_eq!(weights.experts.len(), 40);
    let flags = if std::env::var_os("AIOS_Q4_BUFFERED").is_some() {
        0
    } else {
        0x20000000
    };
    for (l, lanes) in weights.experts.iter_mut().enumerate() {
        let path = dir.join(file_name(l));
        for pair in lanes {
            let column_file = Arc::new(
                File::options()
                    .read(true)
                    .custom_flags(flags)
                    .open(&path)
                    .unwrap(),
            );
            if adaptive {
                pair.alternate = Some(column_file);
            } else {
                pair.files[1] = column_file;
                pair.columns = true;
            }
        }
    }
}

fn project<const N: usize>(w: &[u8], x: [&[f32]; N], start: usize, mut out: [&mut [f32]; N]) {
    assert!(N > 0 && x.iter().all(|v| v.len() == WIDTH));
    assert_eq!(w.len(), BYTES);
    let len = out[0].len();
    assert!(start + len <= ROWS && out.iter().all(|v| v.len() == len));
    let (codes, scales) = w.split_at(CODES);
    let (scales, tail) = scales.as_chunks::<4>();
    assert!(tail.is_empty());
    for j in 0..WIDTH {
        let code = &codes[j * ROWS + start..][..len];
        let scale = &scales[j / 32 * ROWS + start..][..len];
        for (row, input) in out.iter_mut().zip(x) {
            let z = input[j];
            for ((y, &q), &d) in row.iter_mut().zip(code).zip(scale) {
                *y += (q as i8 as f32 * f32::from_le_bytes(d)) * z;
            }
        }
    }
}
pub(super) fn batch<const N: usize>(w: &[u8], x: [&[f32]; N]) -> [Vec<f32>; N] {
    let mut out = std::array::from_fn(|_| vec![0.; ROWS]);
    project(w, x, 0, out.each_mut().map(Vec::as_mut_slice));
    out
}
pub(super) fn parallel(pool: &mut Pool, w: &[u8], x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.; ROWS];
    let step = ROWS.div_ceil(pool.threads());
    let parts: Vec<_> = out.chunks_mut(step).map(Mutex::new).collect();
    pool.scope(parts.len(), |i, _| {
        let mut part = parts[i].lock().unwrap();
        project(w, [x], i * step, [&mut part]);
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn columns_match_scalar_reference_for_all_dispatches() {
        assert_eq!(BYTES % 4096, 0);
        let mut src = vec![0; DOWN];
        for (j, b) in src.chunks_exact_mut(34).enumerate() {
            b[..2].copy_from_slice(&(0x2000u16 + (j % 127) as u16).to_le_bytes());
            for i in 0..32 {
                b[2 + i] = ((j * 79 + i * 19) % 255) as u8;
            }
        }
        let mut packed = vec![0; BYTES];
        transpose(&src, &mut packed);
        let x: Vec<f32> = (0..WIDTH).map(|j| (j as f32 * 0.3).sin()).collect();
        let z: Vec<_> = x.iter().rev().copied().collect();
        let reference = |v: &[f32]| {
            src.chunks_exact(DOWN / ROWS)
                .map(|row| {
                    let mut sum = 0.;
                    for (b, xx) in row.chunks_exact(34).zip(v.chunks_exact(32)) {
                        let d = crate::mixed::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                        for i in 0..32 {
                            sum += (b[i + 2] as i8 as f32 * d) * xx[i];
                        }
                    }
                    sum
                })
                .collect::<Vec<f32>>()
        };
        let a = reference(&x);
        let b = reference(&z);
        assert_eq!(batch(&packed, [&x])[0], a);
        assert_eq!(
            batch(&packed, [&x, &z, &x, &z, &x]),
            [a.clone(), b.clone(), a.clone(), b, a.clone()]
        );
        assert_eq!(parallel(&mut Pool::new(3).unwrap(), &packed, &x), a);
    }
}
