//! Per-matrix Q8_0 draft projection. Repack once on load. Only the proposal
//! path may use integer activations. The target verifier stays FP32.
use super::Pool;
use std::{arch::x86_64::*, ops::Range, sync::Mutex};
#[repr(C, align(32))]
struct Stripe {
    scale: [u16; 16],
    // Each dword dot product consumes two signed i16 activations.
    pairs: [[i8; 32]; 16],
}
pub struct PackedHead {
    cols: usize,
    ids: Vec<usize>,
    stripes: Vec<Stripe>,
}
impl PackedHead {
    pub fn available() -> bool {
        is_x86_feature_detected!("avx512vnni")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("f16c")
    }
    pub fn pack(weights: &[u8], cols: usize, ranges: &[Range<usize>]) -> Option<Self> {
        if !Self::available() || cols == 0 || cols % 32 != 0 {
            return None;
        }
        let stride = cols / 32 * 34;
        let rows = weights.len() / stride;
        if weights.len() % stride != 0 || ranges.iter().any(|r| r.start >= r.end || r.end > rows) {
            return None;
        }
        let ids: Vec<_> = ranges.iter().cloned().flatten().collect();
        if ids.is_empty() {
            return None;
        }
        let mut stripes = Vec::with_capacity(ids.len().div_ceil(16) * (cols / 32));
        for chunk in ids.chunks(16) {
            for b in 0..cols / 32 {
                let mut stripe = Stripe {
                    scale: [0; 16],
                    pairs: [[0; 32]; 16],
                };
                for (lane, &id) in chunk.iter().enumerate() {
                    let w = &weights[id * stride + 34 * b..][..34];
                    stripe.scale[lane] = u16::from_le_bytes([w[0], w[1]]);
                    for i in 0..16 {
                        stripe.pairs[i][2 * lane] = w[2 + 2 * i] as i8;
                        stripe.pairs[i][2 * lane + 1] = w[3 + 2 * i] as i8;
                    }
                }
                stripes.push(stripe);
            }
        }
        Some(Self { cols, ids, stripes })
    }
    pub fn pack_q4(weights: &[u8], cols: usize, ranges: &[Range<usize>]) -> Option<Self> {
        if !Self::available() || cols == 0 || cols % 32 != 0 {
            return None;
        }
        let stride = cols / 32 * 18;
        let rows = weights.len() / stride;
        if weights.len() % stride != 0 || ranges.iter().any(|r| r.start >= r.end || r.end > rows) {
            return None;
        }
        let ids: Vec<_> = ranges.iter().cloned().flatten().collect();
        if ids.is_empty() {
            return None;
        }
        let mut stripes = Vec::with_capacity(ids.len().div_ceil(16) * (cols / 32));
        for chunk in ids.chunks(16) {
            for b in 0..cols / 32 {
                let mut stripe = Stripe {
                    scale: [0; 16],
                    pairs: [[0; 32]; 16],
                };
                for (lane, &id) in chunk.iter().enumerate() {
                    let w = &weights[id * stride + 18 * b..][..18];
                    stripe.scale[lane] = u16::from_le_bytes([w[0], w[1]]);
                    let mut vals = [0i8; 32];
                    for i in 0..16 {
                        vals[i] = (w[2 + i] & 0x0f) as i8 - 8;
                        vals[i + 16] = (w[2 + i] >> 4) as i8 - 8;
                    }
                    for i in 0..16 {
                        stripe.pairs[i][2 * lane] = vals[2 * i];
                        stripe.pairs[i][2 * lane + 1] = vals[2 * i + 1];
                    }
                }
                stripes.push(stripe);
            }
        }
        Some(Self { cols, ids, stripes })
    }
    pub fn rows(&self) -> usize {
        self.ids.len()
    }
    pub fn project(&self, pool: &mut Pool, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        let step = x.iter().fold(1e-16f32, |a, v| a.max(v.abs())) / 8191.;
        let act: Vec<i32> = x
            .chunks_exact(2)
            .map(|v| {
                let q = |f: f32| (f / step).round() as i16 as u16 as u32;
                (q(v[0]) | q(v[1]) << 16) as i32
            })
            .collect();
        let groups = self.ids.len().div_ceil(16);
        let mut dst = vec![0.; groups * 16];
        let per = groups.div_ceil(pool.dispatch_threads(1));
        let parts: Vec<_> = dst.chunks_mut(per * 16).map(Mutex::new).collect();
        pool.scope(parts.len(), |i, _| {
            let mut part = parts[i].lock().unwrap();
            let offset = i * per * (self.cols / 32);
            let w = &self.stripes[offset..];
            for (y, stripes) in part
                .chunks_exact_mut(16)
                .zip(w.chunks_exact(self.cols / 32))
            {
                // The only constructor checks ISA, all dimensions and stripe lengths.
                unsafe { dot(stripes, &act, step, y) }
            }
        });
        dst.truncate(self.rows());
        dst
    }
    pub fn id(&self, row: usize) -> usize {
        self.ids[row]
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c")]
unsafe fn dot(w: &[Stripe], x: &[i32], step: f32, out: &mut [f32]) {
    let mut total = _mm512_setzero_ps();
    for (stripe, act) in w.iter().zip(x.chunks_exact(16)) {
        let mut acc = _mm512_setzero_si512();
        for (pair, &q) in stripe.pairs.iter().zip(act) {
            let a = unsafe { _mm256_loadu_si256(pair.as_ptr().cast()) };
            acc = _mm512_dpwssd_epi32(acc, _mm512_cvtepi8_epi16(a), _mm512_set1_epi32(q));
        }
        let d = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(stripe.scale.as_ptr().cast()) });
        total = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), d, total);
    }
    unsafe { _mm512_storeu_ps(out.as_mut_ptr(), _mm512_mul_ps(total, _mm512_set1_ps(step))) }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn row_mapping_tail_and_signed_pairs() {
        if !PackedHead::available() {
            return;
        }
        let mut w = vec![0; 68 * 37];
        for (i, b) in w.chunks_exact_mut(34).enumerate() {
            b[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            for j in 0..32 {
                b[j + 2] = ((i * 7 + j * 3) % 255) as u8
            }
        }
        let p = PackedHead::pack(&w, 64, &[2..19, 25..37]).unwrap();
        let mut pool = Pool::new(3).unwrap();
        let x: Vec<_> = (0..64).map(|i| (i as f32 * 0.15).cos()).collect();
        let actual = p.project(&mut pool, &x);
        let reference = super::super::q8::rows(&w, &x);
        assert_eq!(actual.len(), 29);
        for (i, a) in actual.iter().enumerate() {
            assert!((a - reference[p.id(i)]).abs() < 0.55);
        }
        assert!(PackedHead::pack(&w, 64, &[0..38]).is_none());
    }
}
