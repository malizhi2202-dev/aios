//! GGUF type 21. Each 32-value group has 8 nine-bit indices, 32 independent
//! sign bits and a 4-bit local scale. See NOTICE for the fixed codebook.
use super::f16_to_f32;
pub(super) const BLOCK: usize = 110;
const MASK: [u64; 64] = [
    0x92050aa5082357a7,
    0x0422001022892317,
    0x09000aa4112249a3,
    0x228005104a052208,
    0x0100020904128801,
    0x084000a208450014,
    0x0200040002000a40,
    0x0000110008450015,
    0x040250005205ab17,
    0x410005020902114b,
    0x040120090411a401,
    0x0104000211820992,
    0x000011440a001428,
    0x0000020005020902,
    0x0000005000910000,
    0x010400022002050a,
    0x2980052a058a55ab,
    0x0000020412248905,
    0x12008802810a0092,
    0x004001040a140225,
    0x2400000224090082,
    0x0100080180040210,
    0x0002200000020085,
    0x0000010801400220,
    0x020802942a04aa04,
    0x44010001000a102a,
    0x0000010014010401,
    0x0800208a018a1102,
    0x0011040002044208,
    0x0800401004200502,
    0x0000000200004000,
    0x000000002005000a,
    0x0100010204910411,
    0x0000220821040a84,
    0x010480010802210a,
    0x0000000022050a10,
    0x0200000180100005,
    0x00040000000200a0,
    0x0001000010000800,
    0x0000020801002100,
    0x1040049100041104,
    0x040000000402042a,
    0x0000080041080201,
    0x0820021000800184,
    0x0000004004010012,
    0x00000a0000400400,
    0x0000000400000000,
    0x0000000000040014,
    0x000100000a002a00,
    0x0010000000810001,
    0x0104200410000400,
    0x0000000100021001,
    0x0004000800200000,
    0x0001000010000009,
    0x0000000100000020,
    0x0000000000000a00,
    0x0004100140050091,
    0x0000002800100204,
    0x0000020001024112,
    0x0000080024000004,
    0x0000010000010822,
    0x0000000400040000,
    0x0000000002000004,
    0x0000000000000001,
];
const fn build() -> [[u8; 4]; 512] {
    let mut table = [[0; 4]; 512];
    let mut i = 0;
    let mut n = 0;
    while i < 4096 {
        if MASK[i / 64] & (1 << (i % 64)) != 0 {
            let mut j = 0;
            while j < 4 {
                table[n][j] = 1 + 2 * ((i >> (3 * j)) & 7) as u8;
                j += 1
            }
            n += 1;
        }
        i += 1;
    }
    assert!(n == 512);
    table
}
pub(super) static GRID: [[u8; 4]; 512] = build();
const fn signs() -> [[i8; 8]; 256] {
    let mut t = [[1; 8]; 256];
    let mut i = 0;
    while i < 256 {
        let mut j = 0;
        while j < 8 {
            if i & (1 << j) != 0 {
                t[i][j] = -1
            }
            j += 1
        }
        i += 1;
    }
    t
}
static SIGNS: [[i8; 8]; 256] = signs();
pub(super) fn dot(row: &[u8], x: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    for (b, v) in row.chunks_exact(BLOCK).zip(x.chunks_exact(256)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for group in 0..8 {
            let nibble = (b[106 + group / 2] >> (4 * (group % 2))) & 15;
            let factor = d * (2 * nibble + 1) as f32;
            let high = b[66 + group];
            for pair in 0..4 {
                let idx = 8 * group + 2 * pair;
                let upper = (high >> (pair * 2)) as usize;
                let a = GRID[b[2 + idx] as usize + ((upper & 1) << 8)];
                let c = GRID[b[3 + idx] as usize + ((upper & 2) << 7)];
                let signs = SIGNS[b[74 + idx / 2] as usize];
                let inputs = &v[idx * 4..idx * 4 + 8];
                for i in 0..8 {
                    let magnitude = if i < 4 { a[i] } else { c[i - 4] };
                    sums[i] += (magnitude as i8 * signs[i]) as f32 * factor * inputs[i];
                }
            }
        }
    }
    sums.into_iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_grid_indices_and_scale_nibbles() {
        let mut bytes = [0; BLOCK * 8];
        let mut x = [0.; 2048];
        let mut expected = 0.;
        for (block, b) in bytes.chunks_exact_mut(BLOCK).enumerate() {
            b[1] = 0x3c;
            for j in 0..64 {
                let id = block * 64 + j;
                b[j + 2] = id as u8;
                b[66 + j / 8] |= ((id >> 8) as u8) << (j % 8);
                let scale = (id / 8) % 16;
                b[106 + j / 16] |= (scale as u8) << ((j / 8 % 2) * 4);
                for k in 0..4 {
                    let i = id * 4 + k;
                    let neg = (i * 37 + i / 3) % 5 < 2;
                    if neg {
                        b[74 + (i % 256) / 8] |= 1 << (i % 8);
                    }
                    x[i] = (i % 11) as f32 - 5.;
                    expected += x[i]
                        * GRID[id][k] as f32
                        * (2 * scale + 1) as f32
                        * if neg { -1. } else { 1. };
                }
            }
        }
        assert_eq!(dot(&bytes, &x), expected);
    }
    #[test]
    fn independent_signs_and_zero_scale() {
        let mut b = [0; BLOCK];
        b[74] = 0x80;
        assert_eq!(dot(&b, &[1.; 256]), 0.);
        b[1] = 0x3c;
        assert_eq!(dot(&b, &[1.; 256]), 254.);
    }
}
