//! Only the application-owned seed is sealed. Speculation never writes a shared page.
use super::{Precision, Vector};
use std::sync::Arc;
type Pair = (Vector, Vector);
const PAGE: usize = 8;

#[derive(Default, Clone)]
pub(crate) struct History {
    pages: Vec<Arc<[Pair]>>,
    frozen: usize,
    tail: Vec<Pair>,
    pub(crate) direct: bool,
}
impl History {
    pub(crate) fn seal(&mut self) -> usize {
        assert_eq!(self.frozen, 0);
        self.frozen = self.tail.len();
        let mut rows = std::mem::take(&mut self.tail).into_iter();
        while rows.len() > 0 {
            self.pages.push(rows.by_ref().take(PAGE).collect());
        }
        self.pages.len()
    }
    pub(crate) fn len(&self) -> usize {
        self.frozen + self.tail.len()
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn push(&mut self, row: Pair) {
        self.tail.push(row);
    }
    pub(crate) fn truncate(&mut self, n: usize) {
        assert!(n >= self.frozen);
        self.tail.truncate(n - self.frozen);
    }
    pub(crate) fn pop(&mut self) {
        self.tail.pop().expect("cannot rollback a sealed prefix");
    }
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Pair> {
        self.pages.iter().flat_map(|p| p.iter()).chain(&self.tail)
    }
}
#[cfg(target_feature = "avx512f")]
pub(super) fn half(row: &Vector, offset: usize) -> &[u8] {
    let Vector::Packed(Precision::Fp16, bytes, n) = row else {
        panic!("expected FP16 KV")
    };
    assert!(offset + 256 <= *n);
    &bytes[offset * 2..offset * 2 + 512]
}

#[cfg(target_feature = "avx512f")]
pub(super) fn attend(h: &History, offset: usize, q: &[f32], y: &mut [f32]) {
    use std::arch::x86_64::*;
    assert_eq!((q.len(), y.len()), (256, 256));
    let mut scores = Vec::with_capacity(h.len());
    // Each input slice holds exactly sixteen groups of 16 elements.
    // Match dot() and the original value loop's FMA and reduction order.
    unsafe {
        for (k, _) in h.iter() {
            let src = half(k, offset);
            let mut sum = _mm512_setzero_ps();
            for c in 0..16 {
                let w = _mm512_cvtph_ps(_mm256_loadu_si256(src.as_ptr().add(c * 32).cast()));
                sum = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(c * 16)), w, sum);
            }
            scores.push(_mm512_reduce_add_ps(sum) / 16.);
        }
        super::softmax(&mut scores);
        let mut sums = [_mm512_setzero_ps(); 16];
        for (p, (_, v)) in scores.iter().zip(h.iter()) {
            let src = half(v, offset);
            let prob = _mm512_set1_ps(*p);
            for (c, sum) in sums.iter_mut().enumerate() {
                let w = _mm512_cvtph_ps(_mm256_loadu_si256(src.as_ptr().add(c * 32).cast()));
                *sum = _mm512_fmadd_ps(prob, w, *sum);
            }
        }
        for (c, sum) in sums.into_iter().enumerate() {
            _mm512_storeu_ps(y.as_mut_ptr().add(c * 16), sum);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(i: usize) -> Pair {
        let k: Vec<_> = (0..512)
            .map(|j| ((i * 17 + j) % 37) as f32 / 19. - 1.)
            .collect();
        (
            Vector::pack(k.clone(), Precision::Fp16),
            Vector::pack(k.into_iter().rev().collect(), Precision::Fp16),
        )
    }
    #[test]
    fn pages_share_storage_and_isolate_rollback() {
        let mut seed = History::default();
        for i in 0..17 {
            seed.push(row(i))
        }
        assert_eq!(seed.seal(), 3);
        let mut a = seed.clone();
        let mut b = seed.clone();
        assert!(a.pages.iter().zip(&b.pages).all(|(x, y)| Arc::ptr_eq(x, y)));
        a.push(row(18));
        b.push(row(19));
        assert_ne!(
            a.iter().last().unwrap().0.values(),
            b.iter().last().unwrap().0.values()
        );
        a.truncate(17);
        assert_eq!((a.len(), b.len(), seed.len()), (17, 18, 17));
        b.pop();
        assert_eq!(b.len(), 17);
    }
    #[test]
    #[cfg(target_feature = "avx512f")]
    fn direct_matches_unpacked_bits_across_pages() {
        let mut h = History::default();
        for i in 0..15 {
            h.push(row(i))
        }
        h.seal();
        h.push(row(15));
        for off in [0, 256] {
            let q: Vec<_> = (0..256).map(|i| i as f32 / 233. - 0.5).collect();
            let mut scores: Vec<_> = h
                .iter()
                .map(|(k, _)| super::super::dot(&q, &k.values()[off..off + 256]) / 16.)
                .collect();
            super::super::softmax(&mut scores);
            let mut expected = [0f32; 256];
            for (p, (_, v)) in scores.into_iter().zip(h.iter()) {
                for (a, &w) in expected.iter_mut().zip(&v.values()[off..off + 256]) {
                    *a = p.mul_add(w, *a);
                }
            }
            let mut got = [0f32; 256];
            attend(&h, off, &q, &mut got);
            assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}
