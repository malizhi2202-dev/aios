#![cfg(target_arch = "x86_64")]
#[path = "../../aios-inference/src/kernel.rs"]
mod kernel;

fn activation(x: &[f32; 256]) -> kernel::Activation {
    // The guest starts with a zeroed arena containing integer and f32 arrays.
    let mut a: kernel::Activation = unsafe { core::mem::zeroed() };
    a.quantize(x);
    a
}

#[test]
fn q6_reduction_handles_aligned_extremes() {
    let mut row = [0u8; 210];
    row[208..].copy_from_slice(&0x3c00u16.to_le_bytes()); // fp16 one
    for scale in [-128i8, 127] {
        row[192..208].fill(scale as u8);
        for x in [-1., 1.] {
            let expected = 256. * -32. * scale as f32 * x;
            let actual = activation(&[x; 256]).row::<true>(&row);
            assert!(
                (actual - expected).abs() <= 0.125,
                "got {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn q6_matches_scalar_embedding_dot() {
    for seed in 0..20 {
        let mut row = [0u8; 210];
        for (i, b) in row.iter_mut().enumerate() {
            *b = (i * 159 + seed * 103 + i * i * 23) as u8;
        }
        row[208..].copy_from_slice(&0x3800u16.to_le_bytes());
        let mut y = [0.; 256];
        kernel::embedding(&row, &mut y);
        let x = core::array::from_fn(|i| if (i * 21 + seed) % 13 < 8 { 1. } else { -1. });
        let expected: f32 = x.iter().zip(y).map(|(x, y)| x * y).sum();
        let actual = activation(&x).row::<true>(&row);
        assert!((actual - expected).abs() <= 0.125);
    }
}

#[test]
fn q4_matches_scalar_scales_and_minima() {
    let mut row = [0u8; 144];
    row[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]);
    let scales = [1, 2, 6, 63, 23, 39, 60, 14];
    let mins = [9, 61, 3, 22, 34, 15, 57, 32];
    for i in 0..4 {
        row[4 + i] = scales[i] | ((scales[i + 4] >> 4) << 6);
        row[8 + i] = mins[i] | ((mins[i + 4] >> 4) << 6);
        row[12 + i] = (scales[i + 4] & 15) | (mins[i + 4] << 4);
    }
    let x = core::array::from_fn(|i| if i % 7 < 2 { 1. } else { -1. });
    let mut expected = 0.;
    for i in 0..256 {
        let q = ((i * 3 + i / 15) % 16) as u8;
        row[16 + (i / 64) * 32 + i % 32] |= q << ((i / 32 % 2) * 4);
        expected += x[i] * (q as f32 * scales[i / 32] as f32 - 0.5 * mins[i / 32] as f32);
    }
    assert!((activation(&x).row::<false>(&row) - expected).abs() <= 0.125);
}
