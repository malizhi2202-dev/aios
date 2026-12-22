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
    pub(super) fn q8_projections(&self) -> (&[u8], &[u8], &[u8]) {
        assert!(self.guided.is_none() && self.residual.is_none());
        let gate = self.gate.slice();
        let down = self.down.slice();
        assert_eq!((gate.len(), down.len()), (GATE, DOWN));
        let (gate, up) = gate.split_at(GATE / 2);
        (gate, up, down)
    }
    #[cfg(target_feature = "avx512vnni")]
    pub(super) fn quad<const N: usize>(&self, x: [&[f32]; N]) -> [Vec<f32>; N] {
        let (_, _, down) = self.q8_projections();
        let mut mid = q8::expert_quad(self.gate.slice(), x);
        for row in &mut mid {
            let (gate, up) = row.split_at_mut(512);
            for (a, b) in gate.iter_mut().zip(up) {
                *a = super::model::silu(*a) * *b;
            }
            row.truncate(512);
        }
        q8::expert_quad(down, mid.each_ref().map(Vec::as_slice))
    }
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
    // Only the lab hot/cold route hands off completed reads. Other consumers
    // still receive their original buffer and elapsed time via Lane::rx.
    after: Option<Box<dyn FnOnce(Buffer) + Send>>,
}
struct Lane {
    tx: SyncSender<Job>,
    rx: Receiver<(Buffer, f64, Instant)>,
}
impl Lane {
    fn new() -> Self {
        let (tx, jobs) = mpsc::sync_channel::<Job>(1);
        let (done, rx) = mpsc::sync_channel(1);
        thread::spawn(move || {
            while let Ok(mut job) = jobs.recv() {
                let start = Instant::now();
                job.buf.fill(&job.file, job.id);
                if let Some(after) = job.after {
                    after(job.buf);
                    continue;
                }
                let end = Instant::now();
                if done
                    .send((job.buf, (end - start).as_secs_f64() * 1000., end))
                    .is_err()
                {
                    break;
                }
            }
        });
        Self { tx, rx }
    }
}
#[derive(Default)]
pub(super) struct ColdStats {
    pub enabled: bool,
    decode_only: bool,
    pub jobs: usize,
    pub rows: usize,
    pub joins: usize,
    pub join_ms: f64,
    pub compute_ms: f64,
}
impl ColdStats {
    pub(super) fn configure(&mut self, enabled: bool, decode_only: bool) {
        self.enabled = enabled;
        self.decode_only = decode_only;
    }
    pub(super) fn active(&self, after_first: bool) -> bool {
        self.enabled && (!self.decode_only || after_first)
    }
}
impl Drop for ColdStats {
    fn drop(&mut self) {
        if self.jobs > 0 {
            eprintln!(
                "cold_jobs={} cold_rows={} cold_joins={} cold_join_ms={:.3} cold_compute_ms={:.3}",
                self.jobs, self.rows, self.joins, self.join_ms, self.compute_ms
            );
        }
    }
}

pub struct Readers {
    pub(super) cold: ColdStats,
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
            cold: {
                let mut stats = ColdStats::default();
                let mode = std::env::var("AIOS_LAB_COLD_FUSE");
                stats.decode_only = mode.as_deref() == Ok("decode");
                stats.enabled = stats.decode_only || mode.as_deref() == Ok("1");
                stats
            },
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
    // The down reader only sends; it never waits on the gate reader.
    // Each call owns its channels, buffers and captures until the result is
    // consumed. A reader panic disconnects the dependent receiver.
    pub(super) fn cold_q8<R: Send + 'static>(
        &mut self,
        i: usize,
        files: &ExpertFiles,
        id: usize,
        old: Option<Expert>,
        compute: impl FnOnce(&Expert) -> R + Send + 'static,
    ) -> Receiver<(Expert, R, f64)> {
        assert!(self.cold.enabled && q8::weight_format() == q8::WeightFormat::Q8);
        assert!(
            files.residual.is_none()
                && files.guided.is_none()
                && !files.columns
                && files.alternate.is_none()
                && files.mmap.is_none()
        );
        let (mut gate, mut down) = match old {
            Some(e) => (e.gate, e.down),
            None => (Buffer::empty(GATE), Buffer::empty(DOWN)),
        };
        gate.0.resize(GATE + PAGE - 1, 0);
        down.0.resize(DOWN + PAGE - 1, 0);
        let (down_tx, down_rx) = mpsc::sync_channel(1);
        let (result, rx) = mpsc::sync_channel(1);
        self.lanes[i][0]
            .tx
            .send(Job {
                file: files.files[0].clone(),
                id,
                buf: gate,
                after: Some(Box::new(move |gate| {
                    let Ok(down) = down_rx.recv() else { return };
                    let expert = Expert {
                        id,
                        gate,
                        down,
                        residual: None,
                        guided: None,
                    };
                    let start = Instant::now();
                    let values = compute(&expert);
                    let _ = result.send((expert, values, start.elapsed().as_secs_f64() * 1e3));
                })),
            })
            .unwrap();
        self.lanes[i][1]
            .tx
            .send(Job {
                file: files.files[1].clone(),
                id,
                buf: down,
                after: Some(Box::new(move |down| {
                    let _ = down_tx.send(down);
                })),
            })
            .unwrap();
        self.cold.jobs += 1;
        rx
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
                    after: None,
                })
                .unwrap();
        }
    }
    pub fn finish(&mut self, i: usize, id: usize) -> (Expert, f64) {
        let (expert, ms, _) = self.finish_timed(i, id);
        (expert, ms)
    }
    pub(super) fn finish_timed(&mut self, i: usize, id: usize) -> (Expert, f64, Instant) {
        let (gate, t1, gate_end) = self.lanes[i][0].rx.recv().unwrap();
        let (down, t2, down_end) = self.lanes[i][1].rx.recv().unwrap();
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
        (e, t1.max(t2), gate_end.max(down_end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cold_policy_switches_only_after_first_token() {
        let mut policy = ColdStats::default();
        assert!(!policy.active(false) && !policy.active(true));
        policy.enabled = true;
        assert!(policy.active(false) && policy.active(true));
        policy.decode_only = true;
        assert!(!policy.active(false) && policy.active(true));
    }
    #[test]
    fn reader_callbacks_preserve_ids_and_leave_the_normal_queue_empty() {
        use std::io::Write;
        // Exercise a normal read after two callback reads using the same lane.
        let path = std::env::temp_dir().join(format!("aios-cold-lane-{}.bin", std::process::id()));
        let mut temp = File::create_new(&path).unwrap();
        temp.write_all(&[11; PAGE]).unwrap();
        temp.write_all(&[23; PAGE]).unwrap();
        drop(temp);
        let file = Arc::new(File::open(&path).unwrap());
        let lane = Lane::new();
        let (tx, rx) = mpsc::sync_channel(2);
        for id in [1, 0] {
            let tx = tx.clone();
            lane.tx
                .send(Job {
                    file: file.clone(),
                    id,
                    buf: Buffer::empty(PAGE),
                    after: Some(Box::new(move |b| tx.send((id, b.slice()[0])).unwrap())),
                })
                .unwrap();
        }
        drop(tx);
        assert_eq!(rx.recv().unwrap(), (1, 23));
        assert_eq!(rx.recv().unwrap(), (0, 11));
        lane.tx
            .send(Job {
                file,
                id: 1,
                buf: Buffer::empty(PAGE),
                after: None,
            })
            .unwrap();
        let (normal, _, _) = lane.rx.recv().unwrap();
        assert_eq!(normal.slice(), &[23; PAGE]);
        drop(lane);
        std::fs::remove_file(path).unwrap();
    }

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
