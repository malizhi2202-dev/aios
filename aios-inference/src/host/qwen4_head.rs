//! Optional device copy of the 35B verifier head. The CPU retains the same
//! weights for shortlist drafts and for the explicit cross-check mode.
use super::{CString, Device, Handle, M};
use std::{ptr::null_mut, time::Instant};

const ROWS: usize = 248320;
const MAX_BATCH: usize = 16;

pub(crate) struct Head {
    device: Device,
    kernel: Handle,
    weights: u64,
    pub(crate) verify: bool,
    calls: usize,
    positions: usize,
}

impl Head {
    pub(crate) fn new(bytes: &[u8], verify: bool) -> Result<Self, String> {
        if bytes.len() != ROWS * 64 * 18 {
            return Err("expected Q4_0 248320 x 2048 head".into());
        }
        let start = Instant::now();
        let mut d = Device::new(512 * M, ROWS * MAX_BATCH * 4)?;
        if bytes.len() > d.remaining {
            return Err("insufficient GPU budget for Q4 head".into());
        }
        let source = CString::new(include_str!("qwen4_head.ptx")).unwrap();
        check!((d.driver.cuModuleLoadData)(
            &mut d.extra,
            source.as_ptr().cast()
        ));
        let mut kernel = null_mut();
        check!((d.driver.cuModuleGetFunction)(
            &mut kernel,
            d.extra,
            c"stripe_head".as_ptr()
        ));
        let weights = d.cache(bytes)?;
        eprintln!(
            "cuda_head_bytes={} verify={verify} init_ms={:.3}",
            bytes.len(),
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(Self {
            device: d,
            kernel,
            weights,
            verify,
            calls: 0,
            positions: 0,
        })
    }

    pub(crate) fn project<const N: usize>(
        &mut self,
        h: &[Vec<f32>; N],
    ) -> Result<[Vec<f32>; N], String> {
        assert!((1..=MAX_BATCH).contains(&N));
        let d = &self.device;
        let mut packed = Vec::with_capacity(N * 640);
        for x in h {
            crate::host::q8::head_record(x, &mut packed);
        }
        assert_eq!(packed.len(), N * 640);
        check!((d.driver.cuMemcpyHtoD_v2)(
            d.x,
            packed.as_ptr().cast(),
            packed.len() * 4
        ));
        // ROWS is exactly divisible by 128. Each thread emits one score.
        d.launch(
            self.kernel,
            N * ROWS / 128,
            128,
            &mut [self.weights, d.x, d.scratch],
        )?;
        let mut out: [Vec<f32>; N] = std::array::from_fn(|_| vec![0.; ROWS]);
        for (i, row) in out.iter_mut().enumerate() {
            check!((d.driver.cuMemcpyDtoH_v2)(
                row.as_mut_ptr().cast(),
                d.scratch + (i * ROWS * 4) as u64,
                ROWS * 4
            ));
        }
        self.calls += 1;
        self.positions += N;
        Ok(out)
    }
}

impl Drop for Head {
    fn drop(&mut self) {
        eprintln!(
            "cuda_head_calls={} positions={} verify={}",
            self.calls, self.positions, self.verify
        );
    }
}
