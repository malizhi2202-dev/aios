//! Bounded, reusable expert storage. A read owns its buffer until completion.
//! Eight demand lanes and two speculative lanes per position. Only the router chooses outputs.
use super::{
    channel::guided,
    channel::guided::residual,
    columns, q8,
    weights::{ExpertFiles, read_at},
};
use std::{
    fs::File,
    sync::{
        Arc,
        mpsc::{self, Receiver, SyncSender},
    },
    thread,
    time::Instant,
};
pub const GATE: usize = 1024 * 2176;
pub const DOWN: usize = 2048 * 544;
pub const GATE_Q4: usize = 1024 * (2048 / 32 * 18);
pub const DOWN_Q4: usize = 2048 * (512 / 32 * 18);
const PAGE: usize = 4096;

pub(crate) struct Buffer(Vec<u8>);
impl Buffer {
    pub(crate) fn empty(size: usize) -> Self {
        Self(vec![0; size + PAGE - 1])
    }
    pub(crate) fn slice(&self) -> &[u8] {
        let offset = self.0.as_ptr().align_offset(PAGE);
        &self.0[offset..offset + self.0.len() + 1 - PAGE]
    }
    pub(crate) fn fill(&mut self, file: &File, id: usize) {
        let offset = self.0.as_ptr().align_offset(PAGE);
        let size = self.0.len() + 1 - PAGE;
        read_at(file, (id * size) as u64, &mut self.0[offset..offset + size]);
    }
}

pub struct Expert {
    pub(super) residual: Option<residual::Resident>,
    guided: Option<Arc<guided::Layer>>,
    pub id: usize,
    gate: Buffer,
    down: Buffer,
}
impl Expert {
    pub(super) fn tiled<const N: usize>(&self, x: [&[f32]; N], z: [&[f32]; N]) -> [Vec<f32>; N] {
        assert!(self.guided.is_none() && !self.is_column());
        let (g, d) = (self.gate.slice(), self.down.slice());
        match &self.residual {
            Some(r) => r.compute::<N, true>(self.id, g, d, x, z),
            None => residual::tiled(g, d, x, false, None),
        }
    }
    pub(super) fn grouped<const N: usize>(&self, x: [&[f32]; N], z: [&[f32]; N]) -> [Vec<f32>; N] {
        if let Some(r) = &self.residual {
            r.batch(self.id, self.gate.slice(), self.down.slice(), x, z)
        } else if N == 1 {
            x.map(|v| self.run(v))
        } else {
            self.batch(x)
        }
    }
    pub fn is_column(&self) -> bool {
        self.down.slice().len() == columns::BYTES
    }
    // Run inside one expert worker. Never dispatch a nested pool task.
    pub fn batch<const N: usize>(&self, inputs: [&[f32]; N]) -> [Vec<f32>; N] {
        assert!(
            self.residual.is_none(),
            "residual experts need projected inputs"
        );
        if self.guided.is_some() {
            return inputs.map(|x| self.run(x));
        }
        let mid = q8::local_batch(self.gate.slice(), inputs).map(|v| {
            (0..512)
                .map(|i| super::model::silu(v[i]) * v[512 + i])
                .collect::<Vec<_>>()
        });
        let x = mid.each_ref().map(Vec::as_slice);
        let w = self.down.slice();
        if w.len() == columns::BYTES {
            columns::batch(w, x)
        } else {
            q8::local_batch(w, x)
        }
    }
    pub fn parallel(&self, x: &[f32], pool: &mut super::Pool) -> Vec<f32> {
        assert!(
            self.residual.is_none(),
            "residual experts need projected inputs"
        );
        if let Some(layer) = &self.guided {
            return layer.run(self.id, self.gate.slice(), self.down.slice(), x, Some(pool));
        }
        #[cfg(test)]
        super::sparse::capture(self.id, x);
        let a = q8::mv(pool, self.gate.slice(), x);
        let mut mid = [0.; 512];
        for j in 0..512 {
            mid[j] = super::model::silu(a[j]) * a[j + 512]
        }
        let w = self.down.slice();
        if w.len() == columns::BYTES {
            columns::parallel(pool, w, &mid)
        } else {
            q8::mv(pool, w, &mid)
        }
    }
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        assert!(
            self.residual.is_none(),
            "residual experts need projected inputs"
        );
        if let Some(layer) = &self.guided {
            return layer.run(self.id, self.gate.slice(), self.down.slice(), x, None);
        }
        #[cfg(test)]
        super::sparse::capture(self.id, x);
        let a = q8::rows(self.gate.slice(), x);
        let mut mid = [0.; 512];
        for j in 0..512 {
            mid[j] = super::model::silu(a[j]) * a[j + 512]
        }
        let w = self.down.slice();
        if w.len() == columns::BYTES {
            let [y] = columns::batch(w, [&mid]);
            y
        } else {
            q8::rows(w, &mid)
        }
    }
}

struct Job {
    file: Arc<File>,
    id: usize,
    buf: Buffer,
}
struct Lane {
    tx: SyncSender<Job>,
    rx: Receiver<(Buffer, f64)>,
}
impl Lane {
    fn new() -> Self {
        let (tx, jobs) = mpsc::sync_channel::<Job>(1);
        let (done, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            while let Ok(mut job) = jobs.recv() {
                let start = Instant::now();
                job.buf.fill(&job.file, job.id);
                if done
                    .send((job.buf, start.elapsed().as_secs_f64() * 1000.))
                    .is_err()
                {
                    break;
                }
            }
        });
        Self { tx, rx }
    }
}
pub struct Readers {
    pub(super) corrections: Option<residual::Async>,
    residual: [Option<Arc<residual::Policy>>; 12],
    guided: [Option<Arc<guided::Layer>>; 12],
    lanes: [[Lane; 2]; 12],
    pub spare: Vec<Expert>,
    pub(super) tuner: Option<super::layout::LayoutTuner>,
    pub column_reads: usize,
    pub row_reads: usize,
    tracking: [bool; 12],
}
impl Readers {
    pub fn new() -> Self {
        Self {
            residual: std::array::from_fn(|_| None),
            corrections: None,
            guided: std::array::from_fn(|_| None),
            lanes: std::array::from_fn(|_| std::array::from_fn(|_| Lane::new())),
            spare: Vec::new(),
            tracking: [false; 12],
            tuner: None,
            column_reads: 0,
            row_reads: 0,
        }
    }
    pub fn start(&mut self, i: usize, files: &ExpertFiles, id: usize, old: Option<Expert>) {
        // A spare buffer may come from the row-major MTP cache.
        self.tracking[i] = files.alternate.is_some();
        let column =
            files.columns || (files.alternate.is_some() && self.tuner.as_mut().unwrap().choose(id));
        self.guided[i] = files.guided.clone();
        self.residual[i] = files.residual.clone();
        let (gate, down) = if files.residual.is_some() {
            (residual::BASE_GATE, residual::BASE_DOWN)
        } else if files.guided.is_some() {
            (guided::GATE, guided::DOWN)
        } else if q8::weight_format() == q8::WeightFormat::Q4 {
            (GATE_Q4, DOWN_Q4)
        } else {
            (GATE, if column { columns::BYTES } else { DOWN })
        };
        if files.alternate.is_some() {
            if column {
                self.column_reads += 1;
            } else {
                self.row_reads += 1;
            }
        }
        let mut buffers = match old {
            Some(e) => [e.gate, e.down],
            None => [Buffer::empty(gate), Buffer::empty(down)],
        };
        buffers[0].0.resize(gate + PAGE - 1, 0);
        buffers[1].0.resize(down + PAGE - 1, 0);
        for (k, buf) in buffers.into_iter().enumerate() {
            self.lanes[i][k]
                .tx
                .send(Job {
                    file: if k == 1 && column {
                        files.alternate.as_ref().unwrap_or(&files.files[1]).clone()
                    } else {
                        files.files[k].clone()
                    },
                    id,
                    buf,
                })
                .unwrap();
        }
    }
    pub fn finish(&mut self, i: usize, id: usize) -> (Expert, f64) {
        let (gate, t1) = self.lanes[i][0].rx.recv().unwrap();
        let (down, t2) = self.lanes[i][1].rx.recv().unwrap();
        let e = Expert {
            residual: self.residual[i].take().map(residual::Resident::new),
            id,
            gate,
            down,
            guided: self.guided[i].take(),
        };
        if self.tracking[i]
            && let Some(t) = self.tuner.as_mut()
        {
            t.read(id, e.is_column(), (t2 * 1000.) as f32);
        }
        (e, t1.max(t2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn direct_reads_are_page_aligned() {
        for n in [GATE, DOWN, guided::GATE, guided::DOWN] {
            let b = Buffer::empty(n);
            assert_eq!(b.slice().len(), n);
            assert_eq!(n % PAGE, 0);
            assert_eq!(b.slice().as_ptr().align_offset(PAGE), 0);
        }
    }
}
