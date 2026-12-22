//! GGUF types 18 and 21. No floating-point weight cache.
mod s;
use crate::mixed::f16_to_f32;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const BLOCK: usize = 98;

// Format data only. Membership of the 256 permitted 4-tuples in the 8^4
// lattice, in ascending base-8 order (GGML iq3xxs_grid, MIT, see NOTICE).
const LATTICE: [u64; 64] = [
    0x2800000402058a15,
    0x010010020522050a,
    0x200082008a050215,
    0x0100000000200582,
    0x2800801080000800,
    0x0000040004000082,
    0x0010000020000000,
    0x0002000800005100,
    0x00000180150a050a,
    0x0000000000050205,
    0x040000000102050a,
    0x0040004002010005,
    0x0000010000000022,
    0x0200004000110000,
    0x0000000000000020,
    0x0000000100040000,
    0x0000000402450a05,
    0x018800000102052a,
    0x0000200180058205,
    0x1100000000001102,
    0x0000080020000000,
    0x1000000200800008,
    0x0000000000000000,
    0x000000200000400a,
    0x04200100000a0502,
    0x0000005002010005,
    0x040004000020010a,
    0x0000000008000200,
    0x0400008001000000,
    0x0000200000040041,
    0x0008000040001000,
    0x0001000008000000,
    0x00008800a0008010,
    0x1000000000000000,
    0x0041000180010000,
    0x0000002000000080,
    0x0010020000000010,
    0x0100000800200000,
    0x0000000000000000,
    0x0000000001000520,
    0x0100000200000400,
    0x0000200000400041,
    0x0400000004001000,
    0x0000080000000004,
    0x0400000000880100,
    0x0000000002000004,
    0x0000010000000000,
    0x0000000400100000,
    0x0010005000100000,
    0x0002000000020000,
    0x0010000000008000,
    0x0000000041000000,
    0x0000001000000000,
    0x0000040000000020,
    0x0000000008000000,
    0x0000000000020008,
    0x00000400040001a8,
    0x0000000100400000,
    0x0000042000000400,
    0x0001000008002001,
    0x0000000200020000,
    0x0000000000100005,
    0x0000000001000000,
    0x0000000000000000,
];
const fn grid() -> [[i8; 4]; 256] {
    let mut table = [[0; 4]; 256];
    let mut code = 0;
    let mut index = 0;
    while code < 4096 {
        if LATTICE[code / 64] & (1 << (code % 64)) != 0 {
            let mut i = 0;
            while i < 4 {
                table[index][i] = [4, 12, 20, 28, 36, 44, 52, 62][(code >> (3 * i)) & 7];
                i += 1;
            }
            index += 1;
        }
        code += 1;
    }
    assert!(index == 256);
    table
}
static GRID: [[i8; 4]; 256] = grid();

// A 7-bit sign code fixes the last sign by even parity.
const fn signs() -> [[i8; 8]; 128] {
    let mut table = [[1; 8]; 128];
    let mut code = 0usize;
    while code < 128 {
        let bits = code | ((code.count_ones() as usize & 1) << 7);
        let mut k = 0;
        while k < 8 {
            if bits & (1 << k) != 0 {
                table[code][k] = -1;
            }
            k += 1;
        }
        code += 1;
    }
    table
}
static SIGNS: [[i8; 8]; 128] = signs();

fn dot(row: &[u8], x: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    for (b, values) in row.chunks_exact(BLOCK).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * 0.25;
        for group in 0..8 {
            let pos = 66 + group * 4;
            let tag = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap());
            let scale = d * ((tag >> 28) * 2 + 1) as f32;
            for j in 0..4 {
                let at = 2 + group * 8 + j * 2;
                let a = GRID[b[at] as usize];
                let c = GRID[b[at + 1] as usize];
                let s = SIGNS[((tag >> (j * 7)) & 127) as usize];
                let start = group * 32 + j * 8;
                for i in 0..8 {
                    let w = if i < 4 { a[i] } else { c[i - 4] };
                    sums[i] += (w * s[i]) as f32 * scale * values[start + i];
                }
            }
        }
    }
    sums.into_iter().sum()
}

struct Projection {
    bytes: Vec<u8>,
    block: usize,
}
impl Projection {
    fn project(&self, id: usize, x: &[f32]) -> Vec<f32> {
        assert!(matches!(x.len(), 512 | 2048) && id < 256);
        let matrix = 4096 * self.block;
        let rows =
            self.bytes[id * matrix..(id + 1) * matrix].chunks_exact(x.len() / 256 * self.block);
        match self.block {
            BLOCK => rows.map(|row| dot(row, x)).collect(),
            s::BLOCK => rows.map(|row| s::dot(row, x)).collect(),
            _ => unreachable!(),
        }
    }
}

pub(super) struct Experts {
    gate: Projection,
    up: Projection,
    down: Projection,
    calls: std::sync::atomic::AtomicU64,
    layer: usize,
}
// gate, up, down, in the pinned GSQ-RCO revision only.
fn formats(layer: usize) -> [usize; 3] {
    match layer {
        7 | 15 | 16 | 19 | 20 | 21 | 23 | 24 | 25 | 27 | 29 | 30 | 31 | 32 | 36 | 38 | 39 => {
            [s::BLOCK; 3]
        }
        13 | 34 => [BLOCK, BLOCK, s::BLOCK],
        37 => [BLOCK; 3],
        _ => panic!("unsupported GSQ layer {layer}, requires an additional quantization format"),
    }
}
impl Experts {
    #[cfg(target_feature = "avx512vnni")]
    fn projection(&self, part: usize) -> &Projection {
        [&self.gate, &self.up, &self.down][part]
    }
    #[cfg(target_feature = "avx512vnni")]
    pub(super) fn reference(&self, part: usize, id: usize, x: &[f32]) -> Vec<f32> {
        self.projection(part).project(id, x)
    }
    #[cfg(target_feature = "avx512vnni")]
    pub(super) fn stripe(&self, part: usize) -> (u32, Vec<u8>) {
        let p = self.projection(part);
        let blocks = if part == 2 { 2 } else { 8 };
        let stride = p.block + 2;
        let mut out = vec![0; 2048 + (stride << 20)];
        let kind = if p.block == BLOCK {
            for (slot, v) in out.chunks_exact_mut(4).zip(GRID.iter()) {
                slot.copy_from_slice(&v.map(|i| i as u8));
            }
            18
        } else {
            for (slot, v) in out.chunks_exact_mut(4).zip(s::GRID.iter()) {
                slot.copy_from_slice(v);
            }
            21
        };
        // Interleave corresponding words across rows. Move the FP16 scale
        // to a dedicated word so the indices and signs stay 4-byte aligned.
        for (src, dst) in p
            .bytes
            .chunks_exact(32 * blocks * p.block)
            .zip(out[2048..].chunks_exact_mut(32 * blocks * stride))
        {
            for (i, b) in src.chunks_exact(p.block).enumerate() {
                let mut off = (i % blocks) * 32 * stride + (i / blocks) * 4;
                for word in b[2..].chunks_exact(4) {
                    dst[off..off + 4].copy_from_slice(word);
                    off += 128;
                }
                dst[off..off + 2].copy_from_slice(&b[..2]);
            }
        }
        (kind, out)
    }
    pub(super) fn load(dir: &Path, layer: usize) -> Self {
        let blocks = formats(layer);
        let load = |name: &str, block: usize| {
            let path = dir.join(format!("gsq-{layer}-{name}.bin"));
            assert_eq!(fs::metadata(&path).unwrap().len(), (block << 20) as u64);
            let w = fs::read(&path).unwrap();
            let expected = fs::read_to_string(path.with_extension("sha256")).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&w)),
                expected.trim(),
                "{name}"
            );
            assert!(
                w.chunks_exact(block).all(|b| b[1] & 0x7c != 0x7c),
                "invalid IQ3 scale"
            );
            Projection { bytes: w, block }
        };
        Self {
            gate: load("gate", blocks[0]),
            up: load("up", blocks[1]),
            down: load("down", blocks[2]),
            calls: Default::default(),
            layer,
        }
    }
    pub(super) fn run(&self, id: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), 2048);
        self.calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut mid = self.gate.project(id, x);
        for (a, b) in mid.iter_mut().zip(self.up.project(id, x)) {
            *a = super::model::silu(*a) * b;
        }
        self.down.project(id, &mid)
    }
}
impl Drop for Experts {
    fn drop(&mut self) {
        eprintln!(
            "gsq_layer={} gate_up_down_bytes={},{},{} expert_calls={}",
            self.layer,
            self.gate.block,
            self.up.block,
            self.down.block,
            self.calls.get_mut()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_projection_layout() {
        assert_eq!(formats(13), [98, 98, 110]);
        assert_eq!(formats(7), [110; 3]);
        assert_eq!(formats(37), [98; 3]);
    }
    #[test]
    #[should_panic(expected = "additional quantization format")]
    fn reject_partial_layer() {
        formats(8);
    }
    #[test]
    fn block_and_sign_order() {
        let mut b = [0; BLOCK];
        b[1] = 0x3c;
        b[2] = 1;
        b[66] = 1;
        b[69] = 0xf0;
        let mut x = [0.; 256];
        for (i, expected) in [
            (0, -155.),
            (1, 31.),
            (7, -31.),
            (8, 31.),
            (32, 1.),
            (255, 1.),
        ] {
            x[i] = 1.;
            assert_eq!(dot(&b, &x), expected);
            x[i] = 0.;
        }
        for (n, row) in SIGNS.iter().enumerate() {
            assert_eq!(row.iter().product::<i8>(), 1);
            for (i, &s) in row[..7].iter().enumerate() {
                assert_eq!(s < 0, n & (1 << i) != 0);
            }
        }
    }
    #[test]
    fn all_codes_against_unpacked() {
        let mut b = [0u8; BLOCK * 4];
        for (i, v) in b.chunks_exact_mut(BLOCK).enumerate() {
            v[1] = 0x3c;
            for (k, q) in v[2..66].iter_mut().enumerate() {
                *q = (64 * i + k) as u8;
            }
            for (k, t) in v[66..].chunks_mut(4).enumerate() {
                let g = i * 8 + k;
                let tag = (0..4).fold(((g % 16) as u32) << 28, |v, j| {
                    v | (((g * 4 + j) as u32) << (7 * j))
                });
                t.copy_from_slice(&tag.to_le_bytes());
            }
        }
        let x: Vec<_> = (0..1024).map(|i| (i % 7) as f32 - 3.).collect();
        let mut direct = 0.;
        for (i, &value) in x.iter().enumerate() {
            let code = i / 8;
            let neg = if i % 8 == 7 {
                code.count_ones() % 2 == 1
            } else {
                code & (1 << (i % 8)) != 0
            };
            let level = GRID[i / 4][i % 4] as f32;
            direct +=
                value * level * (2 * ((i / 32) % 16) + 1) as f32 * if neg { -0.25 } else { 0.25 };
        }
        assert_eq!(dot(&b, &x), direct);
    }
}
