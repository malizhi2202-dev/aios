//! Windows adapter for the exact Qwen engine used by the guest.
//! The caller verifies the pinned file before launch. One model per process.
#[path = "../../aios-inference/src/host/gpu.rs"]
#[allow(dead_code)]
mod gpu;
#[path = "../user/qwen/mod.rs"]
#[allow(dead_code)]
mod qwen;
use qwen::{Projection, Projector};
use std::{
    collections::HashMap,
    io::{self, BufRead},
    time::Instant,
};
#[derive(Default)]
struct Counts {
    cpu: usize,
    gpu: usize,
    split: usize,
    checked: usize,
    before: usize,
    after: usize,
}
struct Hybrid {
    device: Option<gpu::Device>,
    percent: usize,
    // (byte offset, length) identifies a fixed tensor prefix in this GGUF.
    pointers: HashMap<(usize, usize), u64>,
    staged: Vec<f32>,
    resident: usize,
    counts: Counts,
}
impl Hybrid {
    fn new(percent: usize, budget: usize) -> Self {
        assert!(percent <= 100 && budget <= 8192);
        let device = if percent == 0 {
            None
        } else {
            Some(gpu::Device::new(budget << 20, 1 << 20).expect("CUDA initialization"))
        };
        Self {
            device,
            percent,
            pointers: HashMap::new(),
            staged: Vec::new(),
            resident: 0,
            counts: Counts::default(),
        }
    }
}
impl Projector for Hybrid {
    fn run<const SIX: bool>(&mut self, job: Projection<'_, SIX>, out: &mut [f32]) {
        let batch = out.len() / job.rows;
        let rows = job.rows * self.percent / 100;
        let bytes = rows * (job.weights.len() / job.rows);
        let key = (job.offset, bytes);
        let ptr = self.device.as_mut().filter(|_| rows > 0).and_then(|dev| {
            if let Some(p) = self.pointers.get(&key) {
                return Some(*p);
            }
            if bytes > dev.remaining {
                return None;
            }
            let p = dev
                .cache(&job.weights[..bytes])
                .expect("CUDA weight upload");
            self.pointers.insert(key, p);
            self.resident += bytes;
            Some(p)
        });
        let c = &mut self.counts;
        let Some(ptr) = ptr else {
            c.cpu += out.len();
            job.cpu_from(0, out);
            return;
        };
        let dev = self.device.as_ref().unwrap();
        self.staged.resize(job.cols * batch, 0.);
        job.unpack_input(&mut self.staged);
        let result = dev
            .run_with(
                ptr,
                &[],
                &self.staged,
                job.cols,
                rows,
                if SIX { 14 } else { 12 },
                || {
                    if rows < job.rows {
                        c.split += 1;
                        c.checked += 1;
                        c.before += dev.pending().unwrap() as usize;
                        job.cpu_from(rows, out);
                        c.after += dev.pending().unwrap() as usize;
                    }
                },
            )
            .expect("CUDA projection");
        for (dst, src) in out
            .chunks_exact_mut(job.rows)
            .zip(result.chunks_exact(rows))
        {
            dst[..rows].copy_from_slice(src);
        }
        c.cpu += (job.rows - rows) * batch;
        c.gpu += rows * batch;
    }
}
fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().unwrap()).unwrap();
    assert_eq!(data.len(), 2_497_281_120);
    let pct = args.next().unwrap().parse().unwrap();
    let budget = args.next().map(|x| x.parse().unwrap()).unwrap_or(3000);
    let mut backend = Hybrid::new(pct, budget);
    let mut arena = vec![0u64; std::mem::size_of::<qwen::Engine>().div_ceil(8)];
    // Same zero-initialized, aligned layout as the guest's scratch mapping.
    assert!(std::mem::align_of::<qwen::Engine>() <= 8);
    println!("ready");
    for request in io::stdin().lock().lines() {
        let s = request.unwrap();
        let (n, text) = s.split_once(' ').unwrap();
        let limit: usize = n.parse().unwrap();
        assert!((1..=64).contains(&limit) && (1..=128).contains(&text.len()));
        arena.fill(0);
        let e = unsafe { &mut *arena.as_mut_ptr().cast::<qwen::Engine>() };
        backend.counts = Counts::default();
        let mut ids = Vec::with_capacity(64);
        let mut us = Vec::with_capacity(64);
        let mut answer = Vec::with_capacity(256);
        let t = Instant::now();
        let n = e.respond_with(
            &mut backend,
            &data,
            text.as_bytes(),
            limit,
            |_, _| true,
            |id, bytes| {
                us.push(t.elapsed().as_micros());
                ids.push(id);
                answer.clear();
                answer.extend_from_slice(bytes);
            },
        );
        let elapsed = t.elapsed().as_micros();
        assert_eq!(n, ids.len());
        let c = &backend.counts;
        println!(
            r#"{{"gpu_percent":{},"resident":{},"cpu_rows":{},"gpu_rows":{},"split_calls":{},"overlap_checks":{},"pending_at_cpu_start":{},"pending_at_cpu_end":{},"elapsed_us":{},"ids":{:?},"us":{:?},"bytes":{:?}}}"#,
            pct,
            backend.resident,
            c.cpu,
            c.gpu,
            c.split,
            c.checked,
            c.before,
            c.after,
            elapsed,
            ids,
            us,
            answer
        );
    }
}
