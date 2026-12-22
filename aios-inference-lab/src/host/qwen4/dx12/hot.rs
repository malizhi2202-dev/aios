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

// CPU-only route order after grouping and GPU filtering. The trace holds
// neither prompts nor activations. Only calibration writes one file on exit.
struct StageCache {
    protected: Vec<[bool; 256]>,
    counts: [usize; 2],
    skipped: [usize; 2],
}
impl StageCache {
    fn parse(data: &str, map: &[[u8; 256]]) -> Self {
        let mut rows = data.lines();
        assert_eq!(rows.next(), Some("q8-stage-v1"));
        let mut protected = Vec::with_capacity(80);
        let mut counts = [0; 2];
        for (phase, count) in counts.iter_mut().enumerate() {
            for (layer, gpu) in map.iter().enumerate() {
                let mut row = [false; 256];
                let mut fields = rows.next().expect("missing stage layer")
                    .split_whitespace().map(|v| v.parse::<usize>().expect("stage field"));
                assert_eq!((fields.next(), fields.next()), (Some(phase), Some(layer)));
                for id in fields {
                    assert!(id < 256 && !row[id] && gpu[id] == u8::MAX, "invalid CPU expert");
                    row[id] = true;
                }
                let n = row.iter().filter(|&&v| v).count();
                assert!(n <= 64);
                if layer == 0 { *count = n; }
                assert_eq!(n, *count);
                protected.push(row);
            }
        }
        assert!(protected.len() == 80 && rows.next().is_none());
        Self { protected, counts, skipped: [0; 2] }
    }
    fn victim(&mut self, layer: usize, phase: usize,
        mut ids: impl ExactSizeIterator<Item=usize> + DoubleEndedIterator) -> Option<usize> {
        let last = ids.len().checked_sub(1)?;
        let keep = &self.protected[phase * 40 + layer];
        let idx = ids.rposition(|id| !keep[id]).unwrap_or(last);
        self.skipped[phase] += usize::from(idx != last);
        Some(idx)
    }
}
type Rows = Vec<(usize, usize)>;

pub(in crate::host::qwen4) struct Worker {
    window: Option<super::budget::Window>,
    stage: Option<StageCache>,
    trace: Option<(File, Vec<u8>, usize)>,
    pub(in crate::host::qwen4) limits: Option<[usize; 40]>,
    pub(in crate::host::qwen4) peak: [usize; 40],
    map: Vec<[u8; 256]>,
    send: Option<SyncSender<Request>>,
    receive: Receiver<Vec<u32>>,
    handle: Option<thread::JoinHandle<()>>,
    verify: bool,
    calls: usize,
    vectors: usize,
    shared_slot: Option<u8>,
    shared_vectors: usize,
    wait: f64,
}
const MAX_K: usize = 45;
const fn slot_bytes(compact: bool) -> usize {
    40 * ((GATE + DOWN) / 34) * if compact { 34 } else { 36 }
}
const RESERVE_MIB: usize = 128;

// One 32-lane group per 32 rows. Adjacent blocks share a single scale
// plane. All 16 data planes remain aligned and contain the original bytes.
fn compact_q8(src: &[u8], blocks: usize) -> Vec<u8> {
    assert!(blocks > 0 && blocks % 2 == 0 && src.len() % (32 * blocks * 34) == 0);
    let group = 32 * blocks * 34;
    let mut dst = vec![0; src.len()];
    for (rows, target) in src.chunks_exact(group).zip(dst.chunks_exact_mut(group)) {
        for (i, block) in rows.chunks_exact(34).enumerate() {
            let b = i % blocks;
            let base = (b / 2) * 2176 + (i / blocks) * 4;
            let scale = base + (b % 2) * 2;
            target[scale..scale+2].copy_from_slice(&block[..2]);
            for (j, word) in block[2..].chunks_exact(4).enumerate() {
                let at = base + (1 + 8 * (b % 2) + j) * 128;
                target[at..at+4].copy_from_slice(word);
            }
        }
    }
    dst
}

// Query after both D3D12 queues and the vocabulary are allocated. Only auto
// can shrink. A requested fixed size must either load exactly or fail.
fn capacity(request: &str, room_bytes: usize, compact: bool) -> Option<usize> {
    let limit = (room_bytes.saturating_sub(RESERVE_MIB << 20) / slot_bytes(compact)).min(MAX_K);
    let k = match request {
        "auto" => limit,
        n => n.parse::<usize>().ok()?,
    };
    (1..=limit).contains(&k).then_some(k)
}

fn plan(data: &str, k: usize) -> Vec<[u8; 256]> {
    assert!((1..=MAX_K).contains(&k));
    layout_for(data,[k;40])
}
fn layout_for(data:&str,sizes:[usize;40])->Vec<[u8;256]> {
    let layers: Vec<_> = data
        .lines()
        .enumerate()
        .map(|(layer,line)| {
            let k=sizes[layer];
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
// Distribute the same 40 * 96 slots by historical marginal count after
// removing the GPU ranks. Prefer shallower ranks on ties, then layer ID.
fn cpu_limits(data: &str) -> [usize; 40] {
    const K: usize = 42;
    const MIN: usize = 64;
    const MAX: usize = 128;
    let mut limits = [MIN; 40];
    let mut extra = Vec::with_capacity(40 * (MAX - MIN));
    for (layer, row) in data.lines().enumerate() {
        let mut counts: Vec<u64> = row.split_whitespace().map(|v| v.parse().unwrap()).collect();
        assert_eq!(counts.len(), 256);
        counts.sort_unstable_by(|a, b| b.cmp(a));
        for rank in MIN..MAX {
            extra.push((std::cmp::Reverse(counts[K + rank]), rank, layer));
        }
    }
    assert_eq!(extra.len(), 40 * (MAX - MIN));
    extra.sort_unstable();
    for (_, _, layer) in extra.into_iter().take(40 * (96 - MIN)) {
        limits[layer] += 1;
    }
    assert_eq!(limits.iter().sum::<usize>(), 3840);
    limits
}
impl Worker {
    pub(super) fn new(w: &Weights, profile: &str, verify: bool) -> Self {
        let request = std::env::var("AIOS_LAB_HOT_K").unwrap_or_else(|_| "24".into());
        let counts = std::fs::read_to_string(profile).expect("Q8 calibration profile");
        let global=std::env::var("AIOS_LAB_Q8_GLOBAL").as_deref()==Ok("1");
        let limits = if global { Some([96;40]) } else {
            (std::env::var("AIOS_LAB_LAYER_SLOTS").as_deref() == Ok("1")).then(|| cpu_limits(&counts))
        };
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
        let gsq = w.iq3.each_ref().map(Option::is_some);
        // Reserve the final slot in each layer for the always-active shared
        // expert. Its gate/up and down have the same geometry as routed Q8.
        let shared_slot = (std::env::var("AIOS_LAB_Q8_SHARED").as_deref() == Ok("1")).then_some(38u8);
        let shared = shared_slot.map(|_| (0..40).map(|l| {
            let matrix = |name: &str| &w.matrices[&format!("layers.{l}.mlp.shared_expert.{name}_proj.weight")];
            let mut gate = matrix("gate").clone();
            gate.extend_from_slice(matrix("up"));
            let down = matrix("down").clone();
            assert_eq!((gate.len(), down.len()), (GATE, DOWN));
            [gate, down]
        }).collect::<Vec<_>>());
        let (send, rx) = sync_channel::<Request>(1);
        let (tx, receive) = sync_channel(1);
        let (ready, wait) = sync_channel(0);
        let handle = thread::Builder::new()
            .name("q8-hot".into())
            .spawn(move || {
                let start = Instant::now();
                let (mut engine, cache) = Engine::open("worker");
                let room = unsafe { (engine.room)(engine.ctx) };
                eprintln!("hot_room_mib={} requested_k={request}", room >> 20);
                let compact = engine.compact;
                let pack = if compact { compact_q8 } else { transpose_q8 };
                let k = capacity(&request, room, compact)
                    .expect("invalid hot K or insufficient local D3D12 memory budget");
                let mut layout = if global {
                    let sizes=super::budget::gpu(&counts,k);
                    eprintln!("global_gpu_slots={sizes:?}");
                    layout_for(&counts,sizes)
                } else {plan(&counts,k - usize::from(shared.is_some()))};
                for (slots, skip) in layout.iter_mut().zip(gsq) {
                    if skip { slots.fill(u8::MAX); }
                }
                let keys: Vec<[i32; 2]> = files
                    .iter()
                    .zip(&layout)
                    .enumerate()
                    .map(|(layer, (f, m))| {
                        if m.iter().all(|&slot| slot == u8::MAX) { return [-1;2]; }
                        std::array::from_fn(|part| {
                            let size = [GATE, DOWN][part];
                            let stride = if compact { size } else { size / 34 * 36 };
                            let slots = m.iter().filter(|&&s|s!=u8::MAX).count();
                            let mut dst = vec![0u8; stride * (slots + usize::from(shared.is_some()))];
                            if let Some(weights) = &shared {
                                assert_eq!(Some(slots as u8), shared_slot);
                                dst[slots*stride..].copy_from_slice(
                                    &pack(&weights[layer][part], [64, 16][part]));
                            }
                            let mut tmp = Buffer::empty(size);
                            for (id, &slot) in m.iter().enumerate() {
                                if slot == u8::MAX {
                                    continue;
                                }
                                tmp.fill(&f[part], id);
                                let at = stride * slot as usize;
                                dst[at..at + stride]
                                    .copy_from_slice(&pack(tmp.slice(), [64, 16][part]));
                            }
                            let key = unsafe { cache(engine.ctx, dst.as_ptr(), dst.len()) };
                            assert!(key >= 0, "hot expert upload");
                            key
                        })
                    })
                    .collect();
                eprintln!(
                    "hot_k={k} hot_mib={} upload_ms={:.3} compact={compact}",
                    (slot_bytes(compact) / 40 * k * gsq.iter().filter(|&&skip| !skip).count()) as f64 / 1048576.,
                    start.elapsed().as_secs_f64() * 1e3,
                );
                unsafe { (engine.seal)(engine.ctx) };
                let reference = if verify { shared } else { None };
                ready.send(layout.clone()).unwrap();
                let mut busy = 0.0;
                let chain = std::env::var("AIOS_LAB_Q8_CHAIN").as_deref()==Ok("1");
                let mut compared=0usize;
                let mut changed=0usize;
                let mut max_abs=0f32;
                let mut batches=0usize;
                for request in rx {
                    let begin = Instant::now();
                    let Request {
                        layer,
                        slots,
                        activations,
                        inputs,
                    } = request;
                    let n = slots.len();
                    batches+=1;
                    let mut fused=Vec::new();
                    if chain {
                        assert!((1..=128).contains(&n) && activations.len()==n*1089);
                        fused.resize(n*2048,0u32);
                        let [g,d]=keys[layer];
                        assert_eq!(unsafe{(engine.chain)(engine.ctx,g,d,activations.as_ptr(),n as u32,fused.as_mut_ptr())},0,"hot chain");
                        engine.calls+=1;
                        if !verify {
                            busy+=begin.elapsed().as_secs_f64()*1e3;
                            tx.send(fused).unwrap();
                            continue;
                        }
                    }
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
                            if Some(slot) == shared_slot {
                                let [g, d] = &reference.as_ref().unwrap()[layer];
                                let [expected] = q8::local_batch(g, [inputs[i].as_slice()]);
                                engine.check(&up[i * 1024..(i + 1) * 1024], &expected, "shared up");
                                let x: Vec<_> = (0..512).map(|j| silu(expected[j]) * expected[j+512]).collect();
                                let [expected] = q8::local_batch(d, [x.as_slice()]);
                                engine.check(&down[i * 2048..(i + 1) * 2048], &expected, "shared down");
                                continue;
                            }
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
                    if chain {
                        // Above, both reference dispatches must still match the CPU bit for bit.
                        for (&got,&reference) in fused.iter().zip(&down) {
                            let delta=(f32::from_bits(got)-f32::from_bits(reference)).abs();
                            assert!(delta.is_finite() && delta<0.001,"hot chain absolute error {delta}");
                            compared+=1;
                            changed+=usize::from(got!=reference);
                            max_abs=max_abs.max(delta);
                        }
                        tx.send(fused).unwrap();
                    } else {
                        tx.send(down).unwrap();
                    }
                }
                eprintln!("q8_chain={chain} batches={batches} compared={compared} changed={changed} max_abs={max_abs:e}");
                eprintln!(
                    "hot_dispatches={} hot_checked={} hot_busy_ms={busy:.3}",
                    engine.calls, engine.checked
                );
            })
            .expect("Q8 GPU queue");
        let map = wait.recv().expect("GPU setup");
        let stage = std::env::var_os("AIOS_LAB_STAGE_CACHE").map(|path| {
            StageCache::parse(&std::fs::read_to_string(path).expect("stage plan"), &map)
        });
        let trace = std::env::var_os("AIOS_LAB_STAGE_TRACE").map(|path| {
            (File::create_new(path).expect("new stage trace"), b"Q8T2".to_vec(), 0)
        });
        assert!(stage.is_none() || trace.is_none(), "calibrate without a policy");
        Self {
            window:global.then(super::budget::Window::new),
            stage,
            trace,
            limits,
            peak: [0; 40],
            map,
            send: Some(send),
            receive,
            handle: Some(handle),
            verify,
            calls: 0,
            vectors: 0,
            shared_slot,
            shared_vectors: 0,
            wait: 0.,
        }
    }
    pub(in crate::host::qwen4) fn rebalance(&mut self)->Option<[usize;40]>{
        let limits=self.limits.as_mut()?;
        self.window.as_mut()?.update(limits).then_some(*limits)
    }
    pub(in crate::host::qwen4) fn record(&mut self, layer: usize, after_first: bool,
        initial: impl ExactSizeIterator<Item=usize>,
        jobs: impl ExactSizeIterator<Item=(usize, usize)>) {
        if let Some(w)=self.window.as_mut() {
            w.observe(layer,jobs);
        } else if let Some((_, bytes, seeded)) = self.trace.as_mut() {
            // The common header has already populated the CPU LRU via forward().
            if *seeded < 40 {
                assert_eq!(layer, *seeded);
                bytes.push(u8::try_from(initial.len()).unwrap());
                bytes.extend(initial.map(|id| u8::try_from(id).unwrap()));
                *seeded += 1;
            }
            bytes.extend([after_first as u8, layer as u8, u8::try_from(jobs.len()).unwrap()]);
            for (id, n) in jobs {
                bytes.extend([id as u8, u8::try_from(n).unwrap()]);
            }
        }
    }
    pub(in crate::host::qwen4) fn victim(&mut self, layer: usize, phase: usize,
        ids: impl ExactSizeIterator<Item=usize> + DoubleEndedIterator) -> Option<usize> {
        self.stage.as_mut()?.victim(layer, phase, ids)
    }
    pub(in crate::host::qwen4) fn contains(&self, layer: usize, id: usize) -> bool {
        self.map[layer][id] != u8::MAX
    }
    pub(in crate::host::qwen4) fn include_shared(&self, layer: usize, routes: &[Vec<usize>]) -> bool {
        self.shared_slot.is_some()
            && routes.len() + routes.iter().flatten().filter(|&&id| self.contains(layer, id)).count() <= 128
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
        let shared = self.shared_slot.filter(|_| self.include_shared(layer, routes));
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
            if let Some(slot) = shared {
                if packed.is_empty() {
                    q8::head_record_q16(&x[row], &mut packed);
                }
                req.slots.push(slot);
                req.activations.push(slot as u32);
                req.activations.extend_from_slice(&packed);
                if self.verify { req.inputs.push(x[row].clone()); }
                rows.push((row, 8));
                self.shared_vectors += 1;
            }
        }
        if !rows.is_empty() {
            self.vectors += rows.len();
            self.calls += 1;
            self.send.as_ref().unwrap().send(req).unwrap();
        }
        rows
    }
    pub(in crate::host::qwen4) fn finish(&mut self, wait_ms: &mut f64) -> Vec<u32> {
        let t = Instant::now();
        let y = self.receive.recv().expect("hot expert completion");
        let elapsed = t.elapsed().as_secs_f64() * 1e3;
        self.wait += elapsed;
        *wait_ms += elapsed;
        y
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(slot) = self.shared_slot {
            eprintln!("shared_slot={slot} shared_vectors={} verify={}", self.shared_vectors, self.verify);
        }
        if let Some((mut file, bytes, _)) = self.trace.take() {
            use std::io::Write;
            file.write_all(&bytes).expect("write stage trace");
            eprintln!("stage_trace_bytes={}", bytes.len());
        }
        if let Some(s) = &self.stage {
            eprintln!("stage_pre={} stage_gen={} pre_skip={} gen_skip={}",
                s.counts[0], s.counts[1], s.skipped[0], s.skipped[1]);
        }
        if let Some(limits) = self.limits {
            eprintln!("cpu_limits={limits:?} peak_slots={:?}", self.peak);
        }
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
    fn stage_protection_changes_without_moving_cached_weights() {
        let mut text = String::from("q8-stage-v1\n");
        for phase in 0..2 {
            for layer in 0..40 {
                text.push_str(&format!("{phase} {layer} {}\n", phase + 3));
            }
        }
        let mut policy = StageCache::parse(&text, &[[u8::MAX; 256]; 40]);
        assert_eq!(policy.victim(0, 0, [2, 4, 3].into_iter()), Some(1));
        assert_eq!(policy.victim(0, 1, [2, 4, 3].into_iter()), Some(2));
        assert_eq!(policy.victim(0, 1, [4].into_iter()), Some(0));
        assert_eq!(policy.victim(0, 0, [].into_iter()), None);
        assert_eq!(policy.skipped, [1, 0]);
    }
    #[test]
    #[should_panic(expected = "invalid CPU expert")]
    fn stage_rejects_gpu_experts() {
        StageCache::parse("q8-stage-v1\n0 0 7\n", &[[0; 256]; 40]);
    }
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
    fn select_capacity_from_remaining_budget() {
        let capacity = |q, bytes| capacity(q, bytes, false);
        let per_slot_mib = slot_bytes(false) >> 20;
        assert_eq!(per_slot_mib, 135);
        assert_eq!(capacity("auto", 6237 << 20), Some(45));
        assert_eq!(capacity("auto", 8192 << 20), Some(45));
        assert_eq!(capacity("42", 6237 << 20), Some(42));
        let exact = (RESERVE_MIB + 42 * per_slot_mib) << 20;
        assert_eq!(capacity("auto", exact), Some(42));
        assert_eq!(capacity("auto", exact - 1), Some(41));
        assert_eq!(capacity("42", exact - 1), None);
        assert_eq!(capacity("auto", 0), None);
        assert_eq!(capacity("auto", (RESERVE_MIB + per_slot_mib - 1) << 20), None);
        for bad in ["0", "46", "-1", "unknown", ""] {
            assert_eq!(capacity(bad, 8192 << 20), None);
        }
    }

    #[test]
    fn compact_capacity_and_lane_addresses() {
        let exact = (RESERVE_MIB << 20) + 42 * slot_bytes(true);
        assert_eq!(capacity("auto", 5517 << 20, false), Some(39));
        assert_eq!(capacity("auto", 5517 << 20, true), Some(42));
        assert_eq!(capacity("42", exact, true), Some(42));
        assert_eq!(capacity("42", exact-1, true), None);
        for blocks in [16, 64] {
            let raw: Vec<u8> = (0..96 * blocks * 34).map(|i| (i ^ (i >> 7)) as u8).collect();
            let packed = compact_q8(&raw, blocks);
            assert_eq!(packed.len(), raw.len());
            for row in 0..96 {
                for b in 0..blocks {
                    let addr = ((row / 32) * (blocks / 2) + b / 2) * 2176 + (row % 32) * 4;
                    let at = (row * blocks + b) * 34;
                    let scale = u32::from_le_bytes(packed[addr..addr+4].try_into().unwrap()) >> (16 * (b % 2));
                    assert_eq!(&scale.to_le_bytes()[..2], &raw[at..at+2]);
                    for j in 0..32 {
                        let data = addr + (b % 2) * 1024 + (1 + j/4)*128 + j%4;
                        assert_eq!(packed[data], raw[at+2+j]);
                    }
                }
            }
        }
    }

    #[test]
    fn cpu_limits_keep_budget_and_break_ties_by_rank() {
        let uniform = vec![vec!["1"; 256].join(" "); 40];
        assert_eq!(cpu_limits(&uniform.join("\n")), [96; 40]);
        let mut rows = uniform;
        for row in &mut rows[..20] {
            *row = vec!["2"; 256].join(" ");
        }
        let limits = cpu_limits(&rows.join("\n"));
        assert_eq!(&limits[..20], &[128; 20]);
        assert_eq!(&limits[20..], &[64; 20]);
    }
    #[test]
    fn capacity_is_per_layer() {
        let mut rows = Vec::new();
        for layer in 0..40 {
            let mut row = vec!["1"; 256];
            row[255 - layer] = "8";
            rows.push(row.join(" "));
        }
        for (layer, map) in plan(&rows.join("\n"), MAX_K).iter().enumerate() {
            assert_eq!(map[255 - layer], 0);
            assert_eq!(map.iter().filter(|&&slot| slot != u8::MAX).count(), MAX_K);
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
