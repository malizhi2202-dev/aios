//! Diagnostic build only. Save one single-stream prefill block, never a
//! speculative tail. The caller must explicitly provide a new output path.
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};

const LAYERS: [usize; 5] = [20, 24, 28, 32, 36];

pub(super) struct Capture {
    rows: Vec<Vec<f32>>,
    path: std::ffi::OsString,
    next: usize,
}
impl Capture {
    pub fn first<const N: usize>(eligible: bool) -> Option<Self> {
        static CLAIMED: AtomicBool = AtomicBool::new(false);
        if !eligible {
            return None;
        }
        let path = std::env::var_os("AIOS_LAB_DFLASH_CAPTURE")?;
        if CLAIMED.swap(true, Ordering::Relaxed) {
            return None;
        }
        let rows = (0..N).map(|_| Vec::with_capacity(10240)).collect();
        Some(Self {
            rows,
            path,
            next: 0,
        })
    }
    pub fn record(&mut self, layer: usize, xs: &[Vec<f32>]) {
        if LAYERS.get(self.next) != Some(&layer) {
            return;
        }
        assert_eq!(xs.len(), self.rows.len());
        for (dst, src) in self.rows.iter_mut().zip(xs) {
            assert_eq!(src.len(), 2048);
            assert!(src.iter().all(|x| x.is_finite()));
            dst.extend_from_slice(src);
        }
        self.next += 1;
        if self.next == LAYERS.len() {
            let mut out = std::io::BufWriter::new(
                std::fs::File::create_new(&self.path).expect("new probe path"),
            );
            for row in &self.rows {
                assert_eq!(row.len(), 10240);
                for x in row {
                    out.write_all(&x.to_le_bytes()).unwrap();
                }
            }
            out.flush().unwrap();
            eprintln!(
                "draft_probe={} dim=10240 inputs={LAYERS:?}",
                self.rows.len()
            );
        }
    }
}
