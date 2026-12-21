//! One owner thread for the D3D12 expert queue. Never share a raw device pointer
//! across threads. The main thread may read and compute cold experts concurrently.
use super::super::expert::{Buffer, DOWN, GATE};
use super::{Engine, Weights, q8, silu, transpose_q8};
use std::{
    fs::File,
    sync::{
        Arc,
        mpsc::{Receiver, SyncSender, sync_channel},
    },
    thread,
    time::Instant,
};

struct Request {
    layer: usize,
    slots: Vec<u8>,
    activations: Vec<u32>,
    inputs: Vec<Vec<f32>>,
}
type Files = [Arc<File>; 2];
type Rows = Vec<(usize, usize)>;

pub(in crate::host::qwen4) struct Worker {
    map: Vec<[u8; 256]>,
    send: Option<SyncSender<Request>>,
    receive: Receiver<Vec<u32>>,
    handle: Option<thread::JoinHandle<()>>,
    verify: bool,
    calls: usize,
    vectors: usize,
    wait: f64,
}
fn plan(data: &str, k: usize) -> Vec<[u8; 256]> {
    assert!((1..=42).contains(&k));
    let layers: Vec<_> = data
        .lines()
        .map(|line| {
            let counts: Vec<u64> = line
                .split_whitespace()
                .map(|v| v.parse().expect("route count"))
                .collect();
            assert_eq!(counts.len(), 256);
            let mut order: Vec<_> = (0..256).collect();
            order.sort_by_key(|&id| (std::cmp::Reverse(counts[id]), id));
            let mut slots = [u8::MAX; 256];
            for (slot, &id) in order.iter().take(k).enumerate() {
                assert!(counts[id] > 0, "empty calibration layer");
                slots[id] = slot as u8;
            }
            slots
        })
        .collect();
    assert_eq!(layers.len(), 40);
    layers
}
impl Worker {
    pub(super) fn new(w: &Weights, profile: &str, verify: bool) -> Self {
        let k =
            std::env::var("AIOS_LAB_HOT_K").map_or(24, |v| v.parse().expect("experts per layer"));
        let map = plan(
            &std::fs::read_to_string(profile).expect("Q8 calibration profile"),
            k,
        );
        let files: Vec<Files> = w
            .experts
            .iter()
            .map(|f| {
                let f = &f[0];
                assert!(
                    f.residual.is_none()
                        && f.guided.is_none()
                        && !f.columns
                        && f.alternate.is_none()
                        && f.mmap.is_none()
                );
                f.files.clone()
            })
            .collect();
        assert_eq!(files.len(), 40);
        let (send, rx) = sync_channel::<Request>(1);
        let (tx, receive) = sync_channel(1);
        let (ready, wait) = sync_channel(0);
        let layout = map.clone();
        let handle = thread::Builder::new()
            .name("q8-hot".into())
            .spawn(move || {
                let start = Instant::now();
                let (mut engine, cache) = Engine::open("worker");
                let room = unsafe { (engine.room)(engine.ctx) };
                eprintln!("hot_room_mib={}", room >> 20);
                assert!(
                    room >= (135 * k + 128) << 20,
                    "insufficient local D3D12 memory budget"
                );
                let keys: Vec<[i32; 2]> = files
                    .iter()
                    .zip(&layout)
                    .map(|(f, m)| {
                        std::array::from_fn(|part| {
                            let size = [GATE, DOWN][part];
                            let stride = size / 34 * 36;
                            let mut dst = vec![0u8; stride * k];
                            let mut tmp = Buffer::empty(size);
                            for (id, &slot) in m.iter().enumerate() {
                                if slot == u8::MAX {
                                    continue;
                                }
                                tmp.fill(&f[part], id);
                                let at = stride * slot as usize;
                                dst[at..at + stride]
                                    .copy_from_slice(&transpose_q8(tmp.slice(), [64, 16][part]));
                            }
                            let key = unsafe { cache(engine.ctx, dst.as_ptr(), dst.len()) };
                            assert!(key >= 0, "hot expert upload");
                            key
                        })
                    })
                    .collect();
                eprintln!(
                    "hot_k={k} hot_mib={} upload_ms={:.3}",
                    135 * k,
                    start.elapsed().as_secs_f64() * 1e3
                );
                unsafe { (engine.seal)(engine.ctx) };
                ready.send(()).unwrap();
                let mut busy = 0.0;
                for request in rx {
                    let begin = Instant::now();
                    let Request {
                        layer,
                        slots,
                        activations,
                        inputs,
                    } = request;
                    let n = slots.len();
                    let up = engine.dispatch(keys[layer][0], &[], &activations, n, 1024, 64, false);
                    let mut packed = Vec::with_capacity(n * 273);
                    let mut mid = [0f32; 512];
                    for (&slot, row) in slots.iter().zip(up.chunks_exact(1024)) {
                        for j in 0..512 {
                            mid[j] = silu(f32::from_bits(row[j])) * f32::from_bits(row[j + 512]);
                        }
                        packed.push(slot as u32);
                        q8::head_record_q16(&mid, &mut packed);
                    }
                    let down = engine.dispatch(keys[layer][1], &[], &packed, n, 2048, 16, false);
                    if verify {
                        for (i, &slot) in slots.iter().enumerate() {
                            let id = layout[layer].iter().position(|&v| v == slot).unwrap();
                            let mut g = Buffer::empty(GATE);
                            let mut d = Buffer::empty(DOWN);
                            g.fill(&files[layer][0], id);
                            d.fill(&files[layer][1], id);
                            let [expected] = q8::local_batch(g.slice(), [inputs[i].as_slice()]);
                            engine.check(&up[i * 1024..(i + 1) * 1024], &expected, "hot up");
                            let x: Vec<_> = (0..512)
                                .map(|j| silu(expected[j]) * expected[j + 512])
                                .collect();
                            let [expected] = q8::local_batch(d.slice(), [x.as_slice()]);
                            engine.check(&down[i * 2048..(i + 1) * 2048], &expected, "hot down");
                        }
                    }
                    busy += begin.elapsed().as_secs_f64() * 1e3;
                    tx.send(down).unwrap();
                }
                eprintln!(
                    "hot_dispatches={} hot_checked={} hot_busy_ms={busy:.3}",
                    engine.calls, engine.checked
                );
            })
            .expect("Q8 GPU queue");
        wait.recv().expect("GPU setup");
        Self {
            map,
            send: Some(send),
            receive,
            handle: Some(handle),
            verify,
            calls: 0,
            vectors: 0,
            wait: 0.,
        }
    }
    pub(in crate::host::qwen4) fn contains(&self, layer: usize, id: usize) -> bool {
        self.map[layer][id] != u8::MAX
    }
    pub(in crate::host::qwen4) fn start(
        &mut self,
        layer: usize,
        x: &[Vec<f32>],
        routes: &[Vec<usize>],
    ) -> Rows {
        let mut req = Request {
            layer,
            slots: vec![],
            activations: vec![],
            inputs: vec![],
        };
        let mut rows = Vec::new();
        for (row, ids) in routes.iter().enumerate() {
            let mut packed = Vec::new();
            for (rank, &id) in ids.iter().enumerate() {
                let slot = self.map[layer][id];
                if slot == u8::MAX {
                    continue;
                }
                if packed.is_empty() {
                    q8::head_record_q16(&x[row], &mut packed);
                }
                req.slots.push(slot);
                req.activations.push(slot as u32);
                req.activations.extend_from_slice(&packed);
                if self.verify {
                    req.inputs.push(x[row].clone());
                }
                rows.push((row, rank));
            }
        }
        if !rows.is_empty() {
            self.vectors += rows.len();
            self.calls += 1;
            self.send.as_ref().unwrap().send(req).unwrap();
        }
        rows
    }
    pub(in crate::host::qwen4) fn finish(&mut self) -> Vec<u32> {
        let t = Instant::now();
        let y = self.receive.recv().expect("hot expert completion");
        self.wait += t.elapsed().as_secs_f64() * 1e3;
        y
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.send.take();
        if let Some(handle) = self.handle.take() {
            handle.join().unwrap();
        }
        eprintln!(
            "hot_batches={} hot_vectors={} hot_wait_ms={:.3}",
            self.calls, self.vectors, self.wait
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[should_panic(expected = "empty calibration layer")]
    fn rejects_empty_layer() {
        let row = vec!["0"; 256].join(" ");
        plan(&vec![row; 40].join("\n"), 24);
    }

    #[test]
    #[should_panic]
    fn rejects_wrong_layer_count() {
        let row = vec!["1"; 256].join(" ");
        plan(&vec![row; 39].join("\n"), 24);
    }

    #[test]
    fn capacity_is_per_layer() {
        let mut rows = Vec::new();
        for layer in 0..40 {
            let mut row = vec!["1"; 256];
            row[255 - layer] = "8";
            rows.push(row.join(" "));
        }
        for (layer, map) in plan(&rows.join("\n"), 42).iter().enumerate() {
            assert_eq!(map[255 - layer], 0);
            assert_eq!(map.iter().filter(|&&slot| slot != u8::MAX).count(), 42);
        }
    }

    #[test]
    fn stable_ranking_preserves_global_expert_ids() {
        let mut counts = vec!["1"; 256];
        counts[255] = "3";
        counts[0] = "2";
        counts[128] = "3";
        let m = plan(&vec![counts.join(" "); 40].join("\n"), 3);
        for row in m {
            assert_eq!((row[128], row[255], row[0]), (0, 1, 2));
            assert_eq!(row.iter().filter(|&&v| v == u8::MAX).count(), 253);
        }
    }
}
