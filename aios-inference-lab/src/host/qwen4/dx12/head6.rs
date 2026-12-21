//! Qwen3 tied Q6_K vocabulary. CPU owns embeddings and transformer layers.
//! Expand the lossless signed six-bit weights once, in coalesced 32-row tiles.
use super::{Engine, GetProcAddress, Ptr};
use crate::{
    Activation,
    host::{
        Pool,
        transposed::{Q6_16x2, Transposed},
    },
};
use std::time::Instant;
const ROWS: usize = 151936;
type Run6 = unsafe extern "C" fn(Ptr, i32, *const u32, u32, u32, u32, u32, *mut u32) -> i32;

fn pack(blocks: &[Q6_16x2], nb: usize) -> Vec<u32> {
    let mut words = vec![0; ROWS * nb * 69];
    for (tile, dst) in words.chunks_exact_mut(nb * 69 * 32).enumerate() {
        for b in 0..nb {
            for lane in 0..32 {
                let row = lane % 16;
                let src = &blocks[(tile * 2 + lane / 16) * nb + b];
                let out = &mut dst[b * 69 * 32 + lane..];
                for half in 0..2 {
                    for sub in 0..2 {
                        for j in 0..4 {
                            let mut w = [0u32; 4];
                            for k in 0..4 {
                                let q = &src.q[half][sub][2 * j + k / 2];
                                let i = 2 * row + k % 2;
                                for g in 0..4 {
                                    let lo = (q[g % 2][i] >> (4 * (g / 2))) & 15;
                                    let hi = (q[2][i] >> (2 * g)) & 3;
                                    let signed = ((lo | (hi << 4)) as i8) - 32;
                                    w[g] |= (signed as u8 as u32) << (8 * k);
                                }
                            }
                            for g in 0..4 {
                                out[(32 * half + 8 * g + 4 * sub + j) * 32] = w[g];
                            }
                        }
                    }
                }
                for s in 0..4 {
                    out[(64 + s) * 32] = u32::from_le_bytes(std::array::from_fn(|j| {
                        src.scales[s * 4 + j][row] as u8
                    }));
                }
                out[68 * 32] = src.d_f16[row] as u32;
            }
        }
    }
    words
}

// q = signed(low) + 256 * signed(high), including negative q and low byte >= 128.
fn split(q: i16) -> (u8, u8) {
    let lo = q as i8;
    (lo as u8, ((q - lo as i16) >> 8) as u8)
}

pub(crate) struct Head {
    engine: Engine,
    run: Run6,
    key: i32,
    nb: usize,
    verify: bool,
    calls: usize,
    vectors: usize,
    checked: usize,
    ms: f64,
}
impl Head {
    pub(crate) fn new(mat: &Transposed, hidden: usize, verify: bool) -> Result<Self, String> {
        let Transposed::Q6 { blocks, rows, nb } = mat else {
            return Err("expected Q6_K vocabulary".into());
        };
        let nb = *nb;
        if *rows != ROWS
            || !matches!(nb, 4 | 10)
            || hidden != nb * 256
            || blocks.len() != ROWS / 16 * nb
        {
            return Err("unsupported Q6_K vocabulary shape".into());
        }
        let start = Instant::now();
        let (engine, cache) = Engine::open("worker");
        let ptr = unsafe { GetProcAddress(engine.lib, c"dx_run_q6".as_ptr().cast()) };
        if ptr.is_null() {
            return Err("rebuild aios_dx12.dll with Q6 support".into());
        }
        let run = unsafe { std::mem::transmute::<Ptr, Run6>(ptr) };
        let bytes = ROWS * nb * 276;
        if unsafe { (engine.room)(engine.ctx) } < bytes {
            return Err("insufficient DX12 memory budget for Q6 head".into());
        }
        let packed = pack(blocks, nb);
        assert_eq!(packed.len() * 4, bytes);
        let key = unsafe { cache(engine.ctx, packed.as_ptr().cast(), bytes) };
        if key < 0 {
            return Err("uploading Q6_K vocabulary failed".into());
        }
        unsafe { (engine.seal)(engine.ctx) };
        eprintln!(
            "dx6_ready rows={ROWS} hidden={hidden} bytes={bytes} verify={verify} init_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(Self {
            engine,
            run,
            key,
            nb,
            verify,
            calls: 0,
            vectors: 0,
            checked: 0,
            ms: 0.,
        })
    }
    fn project(&self, x: &[u32], batch: usize, reduce: bool) -> Result<Vec<u32>, String> {
        assert!((1..=8).contains(&batch) && x.len() == (1 + self.nb * 128) * batch);
        let mut out = vec![0; batch * ROWS / if reduce { 64 } else { 1 }];
        // Matching shape and buffer sizes are checked on both sides of this synchronous call.
        let rc = unsafe {
            (self.run)(
                self.engine.ctx,
                self.key,
                x.as_ptr(),
                batch as u32,
                ROWS as u32,
                self.nb as u32,
                reduce as u32,
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err("DX12 Q6_K dispatch failed".into());
        }
        Ok(out)
    }
    pub(crate) fn pick(
        &mut self,
        acts: &[Activation],
        mat: &Transposed,
        pool: &mut Pool,
    ) -> Result<Vec<u32>, String> {
        let mut result = Vec::with_capacity(acts.len());
        for batch in acts.chunks(8) {
            let start = Instant::now();
            let n = batch.len();
            let mut x = Vec::with_capacity((1 + 128 * self.nb) * n);
            for a in batch {
                x.push(a.step.to_bits());
                for group in a.q[..self.nb * 256].chunks_exact(4) {
                    let p: [_; 4] = std::array::from_fn(|i| split(group[i]));
                    x.push(u32::from_le_bytes(p.map(|t| t.0)));
                    x.push(u32::from_le_bytes(p.map(|t| t.1)));
                }
            }
            let reduced = self.project(&x, n, true)?;
            let mut picks = Vec::with_capacity(n);
            for groups in reduced.chunks_exact(ROWS / 64) {
                let mut best = (f32::NEG_INFINITY, u32::MAX);
                for pair in groups.chunks_exact(2) {
                    let (score, id) = (f32::from_bits(pair[0]), pair[1]);
                    if !score.is_finite() || id as usize >= ROWS || id == 151644 {
                        return Err(format!("invalid DX12 Q6 result {score} {id}"));
                    }
                    if score > best.0 || (score == best.0 && id < best.1) {
                        best = (score, id);
                    }
                }
                picks.push(best.1);
            }
            self.ms += start.elapsed().as_secs_f64() * 1000.;
            self.calls += 1;
            self.vectors += n;
            if self.verify {
                let raw = self.project(&x, n, false)?;
                let mut reference = vec![0f32; ROWS * n];
                pool.run_transposed(mat, batch, &mut reference);
                for (i, (&gpu, &cpu)) in raw.iter().zip(&reference).enumerate() {
                    if gpu != cpu.to_bits() {
                        return Err(format!(
                            "Q6 mismatch call={} lane={} row={} gpu={:08x} cpu={:08x}",
                            self.calls,
                            i / ROWS,
                            i % ROWS,
                            gpu,
                            cpu.to_bits()
                        ));
                    }
                }
                let ids = pool.run_pick_transposed(batch, mat);
                if picks != ids[..n] {
                    return Err(format!(
                        "Q6 argmax mismatch gpu={picks:?} cpu={:?}",
                        &ids[..n]
                    ));
                }
                self.checked += raw.len();
            }
            result.extend(picks);
        }
        Ok(result)
    }
}
impl Drop for Head {
    fn drop(&mut self) {
        eprintln!(
            "dx6_calls={} vectors={} checked_logits={} projection_ms={:.3}",
            self.calls, self.vectors, self.checked, self.ms
        );
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_byte_split_preserves_every_activation() {
        for q in -8191i16..=8191 {
            let (a, b) = split(q);
            assert_eq!(a as i8 as i16 + 256 * (b as i8 as i16), q);
        }
    }
}
