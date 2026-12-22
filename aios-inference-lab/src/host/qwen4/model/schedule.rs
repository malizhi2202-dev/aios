//! Build one work list per layer across requests and provisional positions.
use super::super::channel::guided::residual::{Async, Resident};
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Job {
    id: usize,
    slots: Vec<(usize, usize)>,
    expert: Option<Expert>,
    pending: Option<Resident>,
    queued: bool,
}

// Count wall time only once for concurrent gate/down and expert reads.
// The tail stops at reader completion, before channel wakeup on the caller.
fn record_window(p: &mut MoeParts, issued: Instant, drain: Instant, last: Instant) {
    p.read_groups += 1;
    p.fully_hidden += usize::from(last <= drain);
    p.span_ns += last.saturating_duration_since(issued).as_nanos() as u64;
    p.tail_ns += last.saturating_duration_since(drain).as_nanos() as u64;
}

#[test]
fn reader_window_counts_only_the_exposed_tail() {
    use std::time::Duration;
    let t = Instant::now();
    let at = |n| t + Duration::from_nanos(n);
    let mut p = MoeParts::default();
    record_window(&mut p, t, at(60), at(80));
    record_window(&mut p, t, at(60), at(40));
    record_window(&mut p, t, at(60), at(60));
    assert_eq!((p.read_groups, p.fully_hidden), (3, 2));
    assert_eq!((p.span_ns, p.tail_ns), (180, 20));
}

// Only equal input bits and the same ordered expert IDs may alias.
// Owners always refer to an earlier, non-aliased row of this exact layer.
fn canonical<const N: usize>(x: &[V; N], routes: &[Vec<usize>; N]) -> [usize; N] {
    std::array::from_fn(|i| {
        (0..i).find(|&j| routes[i] == routes[j] && x[i].len() == x[j].len()
            && x[i].iter().zip(&x[j]).all(|(a,b)| a.to_bits()==b.to_bits())).unwrap_or(i)
    })
}
#[test]
fn aliases_require_identical_bits_and_routes() {
    let x = [vec![0.],vec![0.],vec![-0.],vec![0.],vec![0.]];
    let routes = [vec![1,2],vec![1,2],vec![1,2],vec![2,1],vec![1,2]];
    assert_eq!(canonical(&x,&routes),[0,0,2,3,0]);
}

fn group(routes: &[Vec<usize>]) -> Vec<Job> {
    let mut index = [usize::MAX; 256];
    let mut jobs = Vec::new();
    for (row, ids) in routes.iter().enumerate() {
        for (rank, &id) in ids.iter().enumerate() {
            if index[id] == usize::MAX {
                index[id] = jobs.len();
                jobs.push(Job {
                    id,
                    slots: vec![],
                    expert: None,
                    pending: None,
                    queued: false,
                })
            }
            jobs[index[id]].slots.push((row, rank))
        }
    }
    jobs.sort_by_key(|j| std::cmp::Reverse(j.slots.len()));
    jobs
}
// A reader never borrows a caller's tensor. Its full-Q8 tile arithmetic and
// row order must match Inputs::run even when an expert serves >8 positions.
fn cold_tiles(e: &Expert, rows: &[V]) -> Vec<V> {
    fn tile<const N: usize>(e: &Expert, x: &[V], dst: &mut Vec<V>) {
        dst.extend(e.tiled::<N>(std::array::from_fn(|k| x[k].as_slice()), [&[]; N]));
    }
    let mut values = Vec::with_capacity(rows.len());
    for x in rows.chunks(8) {
        match x.len() {
            1 => tile::<1>(e, x, &mut values),
            2 => tile::<2>(e, x, &mut values),
            3 => tile::<3>(e, x, &mut values),
            4 => tile::<4>(e, x, &mut values),
            5 => tile::<5>(e, x, &mut values),
            6 => tile::<6>(e, x, &mut values),
            7 => tile::<7>(e, x, &mut values),
            8 => tile::<8>(e, x, &mut values),
            _ => unreachable!(),
        }
    }
    values
}

struct Inputs<'a> {
    x: &'a [V],
    z: Vec<V>,
    values: Vec<[OnceLock<V>; 8]>,
}
fn single_cold(jobs: &[Job], cold: bool) -> bool {
    cold && jobs.len() == 1 && jobs[0].slots.len() == 1
}
fn fits_pairs(jobs: &[Job], workers: usize) -> bool {
    !jobs.is_empty() && jobs.len() <= workers / 2
        && jobs.iter().all(|j| (1..=8).contains(&j.slots.len()))
}

// The first producer leaves its vectors and returns. The other always
// evaluates SiLU(gate) * up in the original order, regardless of who won.
fn combine(first: &OnceLock<Vec<V>>, own: Vec<V>, up: bool) -> Option<Vec<V>> {
    let mut mid = first.set(own).err()?;
    let other = first.get().unwrap();
    assert_eq!(other.len(), mid.len());
    for (a, b) in mid.iter_mut().zip(other) {
        assert_eq!(a.len(), b.len());
        for (x, &y) in a.iter_mut().zip(b) {
            *x = if up { silu(y) * *x } else { silu(*x) * y };
        }
    }
    Some(mid)
}
impl Inputs<'_> {
    fn half<const N: usize>(&self, job: &Job, first: &OnceLock<Vec<V>>, up: bool, verify: bool) {
        let e = job.expert.as_ref().unwrap();
        let (g, u, d) = e.q8_projections();
        let x: [&[f32]; N] = std::array::from_fn(|i| self.x[job.slots[i].0].as_slice());
        let own = q8::local_batch(if up { u } else { g }, x);
        let Some(mid) = combine(first, Vec::from(own), up) else {
            return;
        };
        let y = q8::local_batch::<N>(d, std::array::from_fn(|i| mid[i].as_slice()));
        if verify {
            let expected = e.tiled(x, [&[]; N]);
            for (a, b) in y.iter().zip(&expected) {
                assert_eq!(a.len(), b.len());
                assert!(a.iter().zip(b).all(|(l,r)| l.to_bits() == r.to_bits()),
                        "paired hit mismatch for expert {}", e.id);
            }
        }
        for (&(row, rank), v) in job.slots.iter().zip(y) {
            self.values[row][rank].set(v).unwrap();
        }
    }
    fn paired(&self, pool: &mut Pool, jobs: &[Job], verify: bool) {
        let first: Vec<_> = jobs.iter().map(|_| OnceLock::new()).collect();
        pool.scope(2 * jobs.len(), |tid, _| {
            let i = tid / 2;
            let job = &jobs[i];
            macro_rules! run {
                ($n:literal) => { self.half::<$n>(job, &first[i], tid % 2 == 1, verify) };
            }
            match job.slots.len() {
                1 => run!(1),
                2 => run!(2),
                3 => run!(3),
                4 => run!(4),
                5 => run!(5),
                6 => run!(6),
                7 => run!(7),
                8 => run!(8),
                _ => unreachable!(),
            }
        });
    }
    fn tile<const N: usize>(&self, e: &Expert, s: &[(usize, usize)], quad: bool, check: bool) {
        let x = std::array::from_fn(|k| self.x[s[k].0].as_slice());
        let reference = || e.tiled::<N>(x, std::array::from_fn(|k| self.z[s[k].0].as_slice()));
        #[cfg(target_feature = "avx512vnni")]
        let y = if quad && N <= 2 {
            let y = e.quad(x);
            if check {
                for (row, expected) in y.iter().zip(reference()) {
                    assert_eq!(row.len(), expected.len());
                    assert!(row.iter().zip(expected).all(|(a,b)| a.to_bits() == b.to_bits()),
                        "quad expert {} projection mismatch", e.id);
                }
            }
            y
        } else { reference() };
        #[cfg(not(target_feature = "avx512vnni"))]
        let y = { let _ = (quad, check); reference() };
        for ((row, rank), v) in s.iter().zip(y) {
            self.values[*row][*rank].set(v).unwrap();
        }
    }
    // Called outside Pool::scope. Never submit a nested projection from a worker.
    fn cpu_batch(&self, pool: &mut Pool, jobs: &[Job], stats: &mut Stats, cold: bool, hot_q8: bool) {
        if jobs.is_empty() {
            return;
        }
        let timer = stats.moe_parts.as_ref().map(|_| Instant::now());
        let single = single_cold(jobs, cold);
        let parallel = single && hot_q8 && stats.cold_rows;
        let small = !cold && hot_q8 && fits_pairs(jobs, pool.dispatch_threads(1));
        if small && stats.pair_hits {
            self.paired(pool, jobs, stats.verify_hits);
        } else if parallel {
            let (row, rank) = jobs[0].slots[0];
            let expert = jobs[0].expert.as_ref().unwrap();
            let y = expert.parallel(&self.x[row], pool);
            if stats.check_rows {
                let [serial] = expert.tiled([self.x[row].as_slice()], [&[]]);
                assert_eq!(y.len(), serial.len());
                assert!(y.iter().zip(&serial).all(|(a,b)| a.to_bits() == b.to_bits()),
                        "cold expert {} projection mismatch", expert.id);
            }
            self.values[row][rank].set(y).unwrap();
        } else {
            self.run(pool, jobs, stats, !cold && stats.quad_hits && stats.after_first);
        }
        if let Some(t) = timer {
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let p = &mut stats.moe_parts.as_mut().unwrap()[stats.after_first as usize];
            if cold {
                p.cold += jobs.len();
                p.cold_ms += ms;
                if single {
                    p.singles += 1;
                    p.single_ms += ms;
                    p.parallel += usize::from(parallel);
                    p.checked += usize::from(parallel && stats.check_rows);
                }
            } else {
                p.hits += jobs.len();
                p.hit_ms += ms;
                if small {
                    let vectors: usize = jobs.iter().map(|j| j.slots.len()).sum();
                    p.small_hits += jobs.len();
                    p.small_vectors += vectors;
                    p.small_ms += ms;
                    if stats.pair_hits {
                        p.paired_vectors += vectors;
                        if stats.verify_hits {
                            p.verified_vectors += vectors;
                        }
                    }
                }
            }
        }
    }
    fn run(&self, pool: &mut Pool, jobs: &[Job], stats: &mut Stats, quad: bool) {
        if jobs.is_empty() {
            return;
        }
        let check = stats.check_quad;
        if quad {
            stats.quad_vectors += jobs.iter().map(|j| j.slots.len() % 8)
                .filter(|&n| n <= 2).sum::<usize>();
        }
        let next = AtomicUsize::new(0);
        let ready = AtomicUsize::new(0);
        pool.scope(jobs.len(), |_, _| {
            while let Some(j) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                let e = j.expert.as_ref().unwrap();
                if j.queued && e.residual.as_ref().unwrap().ready() {
                    ready.fetch_add(1, Ordering::Relaxed);
                }
                for s in j.slots.chunks(8) {
                    match s.len() {
                        1 => self.tile::<1>(e, s, quad, check),
                        2 => self.tile::<2>(e, s, quad, check),
                        3 => self.tile::<3>(e, s, quad, check),
                        4 => self.tile::<4>(e, s, quad, check),
                        5 => self.tile::<5>(e, s, quad, check),
                        6 => self.tile::<6>(e, s, quad, check),
                        7 => self.tile::<7>(e, s, quad, check),
                        8 => self.tile::<8>(e, s, quad, check),
                        _ => unreachable!(),
                    }
                }
            }
        });
        stats.ready += ready.into_inner();
    }
}
impl Layer<'_> {
    // One independent shared-expert task fills a spare worker. Its inputs
    // are immutable; no worker enters a nested pool or changes router order.
    fn shared_with_hits<const N: usize>(
        &mut self, inputs: &Inputs<'_>, hits: &[Job], x: &[V; N], verify: bool,
    ) -> [V; N] {
        debug_assert!(N <= 2 && hits.len() < self.pool.threads());
        let w = |key: &str| self.w.matrices[&format!("{}{}.weight", self.prefix, key)].as_slice();
        let gate = w("mlp.shared_expert.gate_proj");
        let up = w("mlp.shared_expert.up_proj");
        let down = w("mlp.shared_expert.down_proj");
        let scale = w("mlp.shared_expert_gate");
        let output = OnceLock::new();
        self.pool.scope(hits.len() + 1, |tid, _| {
            if tid == 0 {
                let rows = x.each_ref().map(Vec::as_slice);
                let mut mid = q8::local_batch(gate, rows);
                let up = q8::local_batch(up, rows);
                let factors = q8::local_batch(scale, rows);
                for (g, u) in mid.iter_mut().flatten().zip(up.iter().flatten()) {
                    *g = silu(*g) * *u;
                }
                let mut y = q8::local_batch(down, mid.each_ref().map(Vec::as_slice));
                for (row, p) in y.iter_mut().zip(factors) {
                    let factor = sigmoid(p[0]);
                    for v in row { *v *= factor; }
                }
                output.set(y).unwrap();
            } else {
                let job = &hits[tid - 1];
                let e = job.expert.as_ref().unwrap();
                match job.slots.len() {
                    1 => inputs.tile::<1>(e, &job.slots, false, false),
                    2 => inputs.tile::<2>(e, &job.slots, false, false),
                    _ => unreachable!(),
                }
            }
        });
        let y = output.into_inner().unwrap();
        if verify {
            let expected = self.dense_shared(x);
            assert!(expected.iter().flatten().map(|v| v.to_bits())
                .eq(y.iter().flatten().map(|v| v.to_bits())), "CPU shared expert mismatch");
        }
        y
    }

    pub(super) fn scheduled<const N: usize>(
        &mut self,
        layer: usize,
        x: &[V; N],
        logits: &[V; N],
        cache: &mut Cache,
        readers: &mut Readers,
        cap: usize,
        stats: &mut Stats,
    ) -> [V; N] {
        let files = &self.w.experts[layer];
        #[cfg(target_feature = "avx512vnni")]
        let cap = self.dx.as_deref().and_then(|dx| dx.hot.as_ref())
            .and_then(|hot| hot.limits.as_ref()).map_or(cap, |limits| limits[layer]);
        let policy = files[0].residual.as_ref();
        let inputs = Inputs {
            x,
            z: x.iter()
                .map(|v| policy.map_or_else(Vec::new, |p| p.project(v)))
                .collect(),
            values: (0..N).map(|_| Default::default()).collect(),
        };
        let routes = logits.each_ref().map(|v| route(v));
        let scores: [V; N] = std::array::from_fn(|i| {
            let mut v: V = routes[i].iter().map(|&id| logits[i][id]).collect();
            softmax(&mut v);
            v
        });
        super::super::observe_routes(layer, &routes);
        if let Some(iq) = &self.w.iq3[layer] {
            let mut out = self.dense_shared(x);
            #[cfg(target_feature = "avx512vnni")]
            if let Some(gpu) = self.dx.as_deref_mut().and_then(|dx|dx.gsq.as_mut()) {
                stats.jobs += 8*N;
                stats.dense_reused += N-1;
                gpu.add(layer,iq,x,&routes,&scores,&mut out);
                return out;
            }
            // Preserve router rank when summing, regardless of worker completion order.
            let jobs = group(&routes);
            stats.jobs += jobs.len();
            stats.shared += 8 * N - jobs.len();
            stats.dense_reused += N - 1;
            let next = AtomicUsize::new(0);
            self.pool.scope(jobs.len(), |_, _| {
                while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    for &(row, rank) in &job.slots {
                        inputs.values[row][rank].set(iq.run(job.id, &x[row])).unwrap();
                    }
                }
            });
            for (row, values) in inputs.values.into_iter().enumerate() {
                for (weight, slot) in scores[row].iter().zip(values) {
                    for (y, v) in out[row].iter_mut().zip(slot.into_inner().unwrap()) {
                        *y += weight * v;
                    }
                }
            }
            return out;
        }
        let mut owners: [usize; N] = std::array::from_fn(|i| i);
        #[cfg(target_feature = "avx512vnni")]
        let routes = if stats.reuse_rows && N > 1 && policy.is_none() && files[0].mmap.is_none()
            && q8::weight_format() == q8::WeightFormat::Q8
            && let Some(hot) = self.dx.as_deref().and_then(|dx| dx.hot.as_ref())
        {
            owners = canonical(x, &routes);
            let mut unique = routes;
            for (i, ids) in unique.iter_mut().enumerate() {
                if owners[i] == i { continue; }
                let gpu = ids.iter().filter(|&&id| hot.contains(layer,id)).count();
                stats.reused_gpu += gpu;
                stats.reused_cpu += ids.len() - gpu;
                ids.clear();
            }
            unique
        } else { routes };
        let mut jobs = group(&routes);
        stats.jobs += jobs.len();
        stats.shared += 8 * N - jobs.len();
        stats.dense_reused += N - 1;
        #[cfg(target_feature = "avx512vnni")]
        let mut pending_hot = stats.cold_first && stats.after_first
            && policy.is_none() && files[0].mmap.is_none()
            && !readers.cold.active(true) && q8::weight_format() == q8::WeightFormat::Q8
            && self.dx.as_deref().is_some_and(|dx| dx.hot.is_some());
        #[cfg(target_feature = "avx512vnni")]
        let mut hot_rows = if let Some(hot) = self.dx.as_deref_mut().and_then(|dx| dx.hot.as_mut()) {
            let rows = if pending_hot { vec![] } else { hot.start(layer, x, &routes) };
            jobs.retain(|job| !hot.contains(layer, job.id));
            hot.record(layer, stats.after_first, cache.lru.iter().map(|e| e.id),
                       jobs.iter().map(|j| (j.id, j.slots.len())));
            rows
        } else {
            vec![]
        };
        if let Some(mmap) = &files[0].mmap {
            // Retain the same per-channel decisions and correction queue as the
            // buffered route. Only the two base matrices change placement.
            if let Some(p) = policy {
                for job in &mut jobs {
                    let r = Resident::scheduled(p.clone(), job.id);
                    job.queued = r.submit(
                        readers.corrections.get_or_insert_with(Async::new),
                        job.id,
                        job.slots.iter().map(|&(i, _)| inputs.z[i].as_slice()),
                    );
                    stats.queued += usize::from(job.queued);
                    job.pending = Some(r);
                }
            }
            let mut out = self.dense_shared(x);
            let next = AtomicUsize::new(0);
            let g_all = mmap[0].as_slice();
            let d_all = mmap[1].as_slice();
            #[cfg(target_feature = "avx512vnni")]
            if let Some(engine) = self.dx.as_mut().filter(|engine| engine.handles(layer)) {
                let values = engine.experts(layer, x, &routes, g_all, d_all);
                for (i, v) in values.chunks_exact(2048).enumerate() {
                    let weight = scores[i / 8][i % 8];
                    for (a, b) in out[i / 8].iter_mut().zip(v) {
                        *a += f32::from_bits(*b) * weight;
                    }
                }
                return out;
            }
            let (gs, ds) = (g_all.len() / 256, d_all.len() / 256);
            self.pool.scope(jobs.len(), |_, _| {
                while let Some(j) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let g = &g_all[j.id * gs..(j.id + 1) * gs];
                    let d = &d_all[j.id * ds..(j.id + 1) * ds];
                    for s in j.slots.chunks(8) {
                        macro_rules! run_n {
                            ($k:literal) => {{
                                let xs: [&[f32]; $k] =
                                    std::array::from_fn(|t| inputs.x[s[t].0].as_slice());
                                let y = if let Some(r) = &j.pending {
                                    let z = std::array::from_fn(|t| inputs.z[s[t].0].as_slice());
                                    r.compute::<$k, true>(j.id, g, d, xs, z)
                                } else {
                                    super::super::channel::guided::residual::tiled(
                                        g, d, xs, false, None,
                                    )
                                };
                                for ((row, rank), v) in s.iter().zip(y) {
                                    inputs.values[*row][*rank].set(v).unwrap();
                                }
                            }};
                        }
                        match s.len() {
                            1 => run_n!(1),
                            2 => run_n!(2),
                            3 => run_n!(3),
                            4 => run_n!(4),
                            5 => run_n!(5),
                            6 => run_n!(6),
                            7 => run_n!(7),
                            8 => run_n!(8),
                            _ => unreachable!(),
                        }
                    }
                }
            });
            for (i, values) in inputs.values.into_iter().enumerate() {
                for (w, v) in scores[i].iter().zip(values) {
                    for (a, b) in out[i].iter_mut().zip(v.into_inner().unwrap()) {
                        *a += b * w
                    }
                }
            }
            return out;
        }
        // Resolve all hits before evicting anything. Start corrections even
        // for misses, while the base matrices are still in flight.
        for j in &mut jobs {
            j.expert = cache
                .lru
                .iter()
                .position(|e| e.id == j.id)
                .and_then(|k| cache.lru.remove(k));
            if let Some(p) = policy {
                if j.expert.is_none() {
                    j.pending = Some(Resident::scheduled(p.clone(), j.id))
                }
                let r = j
                    .expert
                    .as_ref()
                    .and_then(|e| e.residual.as_ref())
                    .or(j.pending.as_ref())
                    .unwrap();
                j.queued = r.submit(
                    readers.corrections.get_or_insert_with(Async::new),
                    j.id,
                    j.slots.iter().map(|&(i, _)| inputs.z[i].as_slice()),
                );
                stats.queued += usize::from(j.queued);
            }
            // 512/64 paired channel tiles and 2048/256 output tiles per precision group.
            let tiles = 8 + if policy.is_some() { 24 } else { 8 };
            let groups = j.slots.len().div_ceil(8);
            stats.tiles += tiles * groups;
            stats.tile_reuse += tiles * (j.slots.len() - groups);
        }
        jobs.sort_by_key(|j| j.expert.is_none());
        let count = jobs.partition_point(|j| j.expert.is_some());
        let mut free = cap.saturating_sub(cache.lru.len() + count);
        let (hits, misses) = jobs.split_at_mut(count);
        stats.misses += misses.len();
        let mut output = None;
        #[cfg(target_feature = "avx512vnni")]
        let fuse = readers.cold.active(stats.after_first)
            && self.dx.as_deref().is_some_and(|dx| dx.hot.is_some());
        #[cfg(not(target_feature = "avx512vnni"))]
        let fuse = false;
        #[cfg(target_feature = "avx512vnni")]
        let hot_q8 = (stats.cold_rows || stats.pair_hits || stats.moe_parts.is_some())
            && stats.after_first && !fuse && policy.is_none()
            && self.dx.as_deref().is_some_and(|dx| dx.hot.is_some())
            && q8::weight_format() == q8::WeightFormat::Q8;
        #[cfg(not(target_feature = "avx512vnni"))]
        let hot_q8 = false;
        let phase = stats.after_first as usize;
        #[cfg(target_feature = "avx512vnni")]
        let shared = self.dx.as_deref().and_then(|dx| dx.hot.as_ref())
            .is_some_and(|hot| hot.include_shared(layer, &routes));
        #[cfg(not(target_feature = "avx512vnni"))]
        let shared = false;
        let dense = |stats: &mut Stats, layer: &mut Self| {
            let t = stats.moe_parts.as_ref().map(|_| Instant::now());
            // Only the scalar shared gate remains on the CPU while the GPU
            // evaluates the shared MLP and all routed hot experts together.
            let values = if shared {
                layer.batch("mlp.shared_expert_gate", x)
            } else {
                layer.dense_shared(x)
            };
            if let Some(start) = t {
                let p = &mut stats.moe_parts.as_mut().unwrap()[phase];
                p.dense_ms += start.elapsed().as_secs_f64() * 1e3;
                p.layers += 1;
            }
            values
        };
        let mut previous_cold = false;
        let mut previous: &[Job] = hits;
        #[cfg(target_feature = "avx512vnni")]
        if pending_hot && misses.is_empty() {
            hot_rows = self.dx.as_deref_mut().unwrap().hot.as_mut().unwrap().start(layer, x, &routes);
            pending_hot = false;
        }
        let all_resident = misses.is_empty();
        for chunk in misses.chunks_mut(12) {
            let mut tasks = Vec::new();
            let issued = stats.moe_parts.as_ref().filter(|_| !fuse).map(|_| Instant::now());
            for (k, j) in chunk.iter().enumerate() {
                let old = if free > 0 {
                    free -= 1;
                    readers.spare.pop()
                } else {
                    #[cfg(target_feature = "avx512vnni")]
                    let victim = self.dx.as_deref_mut().and_then(|dx| dx.hot.as_mut())
                        .and_then(|hot| hot.victim(layer, phase, cache.lru.iter().map(|e| e.id)));
                    #[cfg(not(target_feature = "avx512vnni"))]
                    let victim: Option<usize> = None;
                    match victim {
                        Some(k) => cache.lru.remove(k),
                        None => cache.lru.pop_back(),
                    }
                };
                if fuse {
                    let rows: Vec<_> = j.slots.iter().map(|&(row, _)| x[row].clone()).collect();
                    readers.cold.rows += rows.len();
                    tasks.push(readers.cold_q8(k, &files[k], j.id, old, move |expert| {
                        cold_tiles(expert, &rows)
                    }));
                } else {
                    readers.start(k, &files[k], j.id, old);
                }
            }
            // At most one GPU batch per layer, including when misses span several chunks.
            #[cfg(target_feature = "avx512vnni")]
            if pending_hot {
                hot_rows = self.dx.as_deref_mut().unwrap().hot.as_mut().unwrap().start(layer, x, &routes);
                pending_hot = false;
                if !hot_rows.is_empty() && let Some(p) = &mut stats.moe_parts {
                    p[phase].delayed_gpu += 1;
                }
            }
            output.get_or_insert_with(|| dense(stats, self));
            inputs.cpu_batch(self.pool, previous, stats, previous_cold, hot_q8);
            let wait = Instant::now();
            if fuse {
                assert_eq!(tasks.len(), chunk.len());
                stats.fused_jobs += tasks.len();
                for (j, rx) in chunk.iter_mut().zip(tasks) {
                    let (expert, values, compute_ms) = rx.recv().expect("cold expert evaluation");
                    readers.cold.compute_ms += compute_ms;
                    assert_eq!(expert.id, j.id);
                    assert_eq!(j.slots.len(), values.len());
                    for (&(row, rank), value) in j.slots.iter().zip(values) {
                        inputs.values[row][rank].set(value).unwrap();
                    }
                    j.expert = Some(expert);
                }
                readers.cold.joins += 1;
                let joined = wait.elapsed().as_secs_f64() * 1e3;
                readers.cold.join_ms += joined;
                stats.wait_ms += joined;
                previous = &[];
                continue;
            }
            let mut last = issued;
            for (k, j) in chunk.iter_mut().enumerate() {
                let (mut e, read_ms, end) = readers.finish_timed(k, j.id);
                if let Some(parts) = &mut stats.moe_parts {
                    last = last.map(|prior| prior.max(end));
                    // Slower of gate/down per expert. Reads overlap each other and CPU work.
                    parts[phase].read_ms += read_ms;
                }
                e.residual = j.pending.take();
                j.expert = Some(e);
            }
            stats.wait_ms += wait.elapsed().as_secs_f64() * 1000.;
            if let (Some(t), Some(end), Some(p)) = (issued, last, &mut stats.moe_parts) {
                record_window(&mut p[phase], t, wait, end);
            }
            previous = chunk;
            previous_cold = true;
        }
        if let Some(verify) = stats.together
            && stats.after_first && !shared && !fuse && policy.is_none()
            && !stats.pair_hits && !stats.quad_hits && N <= 2
            && all_resident && !hits.is_empty()
            && hits.len() < self.pool.dispatch_threads(N)
        {
            let timer = Instant::now();
            output = Some(self.shared_with_hits(&inputs, hits, x, verify));
            stats.joint_shared_ms += timer.elapsed().as_secs_f64() * 1000.;
            stats.joint_shared += 1;
            if let Some(parts) = &mut stats.moe_parts {
                parts[phase].layers += 1;
                parts[phase].hits += hits.len();
            }
            previous = &[];
        }
        let mut out = output.unwrap_or_else(|| dense(stats, self));
        inputs.cpu_batch(self.pool, previous, stats, previous_cold, hot_q8);
        for j in jobs.into_iter().rev() {
            cache.lru.push_front(j.expert.unwrap())
        }
        // A prefetched hit can temporarily exceed cap by at most two.
        while cache.lru.len() > cap {
            readers.spare.push(cache.lru.pop_back().unwrap());
        }
        #[cfg(target_feature = "avx512vnni")]
        if let Some(hot) = self.dx.as_deref_mut().and_then(|dx| dx.hot.as_mut())
            && hot.limits.is_some()
        {
            hot.peak[layer] = hot.peak[layer].max(cache.lru.len());
        }
        #[cfg(target_feature = "avx512vnni")]
        if !hot_rows.is_empty() {
            let result = self
                .dx
                .as_deref_mut()
                .unwrap()
                .hot
                .as_mut()
                .unwrap()
                .finish(&mut stats.hot_wait_ms);
            assert_eq!(result.len(), hot_rows.len() * 2048);
            for ((row, rank), v) in hot_rows.into_iter().zip(result.chunks_exact(2048)) {
                if rank == 8 {
                    assert!(shared && out[row].len() == 1);
                    let scale = sigmoid(out[row][0]);
                    out[row] = v.iter().map(|&bits| f32::from_bits(bits) * scale).collect();
                    continue;
                }
                inputs.values[row][rank]
                    .set(v.iter().copied().map(f32::from_bits).collect())
                    .unwrap();
            }
        }
        // Maintain router summation order independently of I/O or task completion.
        for (i, &owner) in owners.iter().enumerate() {
            let values = &inputs.values[owner];
            for (w, v) in scores[i].iter().zip(values) {
                for (a, b) in out[i].iter_mut().zip(v.get().unwrap()) {
                    *a += b * w
                }
            }
        }
        out
    }
}
#[test]
fn hit_pairs_fit_one_tile_per_expert_and_never_oversubscribe() {
    assert!(!fits_pairs(&[], 8));
    assert!(fits_pairs(&group(&[vec![2, 3, 4, 5]]), 8));
    assert!(!fits_pairs(&group(&[vec![2, 3, 4, 5]]), 7));
    assert!(fits_pairs(&group(&vec![vec![2]; 8]), 2));
    assert!(!fits_pairs(&group(&vec![vec![2]; 9]), 2));
}
#[test]
fn hit_pair_both_completion_orders_produce_identical_bits() {
    for up_first in [false, true] {
        let first = OnceLock::new();
        let values = |up| if up { vec![vec![0.25, -3.]] } else { vec![vec![-2., 0.5]] };
        assert!(combine(&first, values(up_first), up_first).is_none());
        let y = combine(&first, values(!up_first), !up_first).unwrap();
        assert_eq!(y[0][0].to_bits(), (silu(-2.) * 0.25).to_bits());
        assert_eq!(y[0][1].to_bits(), (silu(0.5) * -3.).to_bits());
    }
}
#[test]
fn row_split_excludes_hits_shared_positions_and_multi_expert_batches() {
    assert!(!single_cold(&[], true));
    let one = group(&[vec![23]]);
    assert!(single_cold(&one, true));
    assert!(!single_cold(&one, false));
    assert!(!single_cold(&group(&[vec![23], vec![23]]), true));
    assert!(!single_cold(&group(&[vec![23, 17]]), true));
}
#[test]
fn stable_rank_for_wide_joint_jobs() {
    let routes: Vec<_> = (0..16).map(|i| vec![i, 99, 100 + i]).collect();
    let jobs = group(&routes);
    assert_eq!(jobs.len(), 33);
    assert_eq!(jobs[0].slots, (0..16).map(|i| (i, 1)).collect::<Vec<_>>());
}
