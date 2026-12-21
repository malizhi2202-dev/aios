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
struct Inputs<'a> {
    x: &'a [V],
    z: Vec<V>,
    values: Vec<[OnceLock<V>; 8]>,
}
impl Inputs<'_> {
    fn tile<const N: usize>(&self, e: &Expert, s: &[(usize, usize)]) {
        let y = e.tiled::<N>(
            std::array::from_fn(|k| self.x[s[k].0].as_slice()),
            std::array::from_fn(|k| self.z[s[k].0].as_slice()),
        );
        for ((row, rank), v) in s.iter().zip(y) {
            self.values[*row][*rank].set(v).unwrap();
        }
    }
    fn run(&self, pool: &mut Pool, jobs: &[Job], stats: &mut Stats) {
        if jobs.is_empty() {
            return;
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
                        1 => self.tile::<1>(e, s),
                        2 => self.tile::<2>(e, s),
                        3 => self.tile::<3>(e, s),
                        4 => self.tile::<4>(e, s),
                        5 => self.tile::<5>(e, s),
                        6 => self.tile::<6>(e, s),
                        7 => self.tile::<7>(e, s),
                        8 => self.tile::<8>(e, s),
                        _ => unreachable!(),
                    }
                }
            }
        });
        stats.ready += ready.into_inner();
    }
}
impl Layer<'_> {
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
        let mut jobs = group(&routes);
        stats.jobs += jobs.len();
        stats.shared += 8 * N - jobs.len();
        stats.dense_reused += N - 1;
        #[cfg(target_feature = "avx512vnni")]
        let hot_rows = if let Some(hot) = self.dx.as_deref_mut().and_then(|dx| dx.hot.as_mut()) {
            let rows = hot.start(layer, x, &routes);
            jobs.retain(|job| !hot.contains(layer, job.id));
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
        let mut previous: &[Job] = hits;
        for chunk in misses.chunks_mut(12) {
            for (k, j) in chunk.iter().enumerate() {
                let old = if free > 0 {
                    free -= 1;
                    readers.spare.pop()
                } else {
                    cache.lru.pop_back()
                };
                readers.start(k, &files[k], j.id, old);
            }
            output.get_or_insert_with(|| self.dense_shared(x));
            inputs.run(self.pool, previous, stats);
            let wait = Instant::now();
            for (k, j) in chunk.iter_mut().enumerate() {
                let (mut e, _) = readers.finish(k, j.id);
                e.residual = j.pending.take();
                j.expert = Some(e);
            }
            stats.wait_ms += wait.elapsed().as_secs_f64() * 1000.;
            previous = chunk;
        }
        let mut out = output.unwrap_or_else(|| self.dense_shared(x));
        inputs.run(self.pool, previous, stats);
        for j in jobs.into_iter().rev() {
            cache.lru.push_front(j.expert.unwrap())
        }
        // A prefetched hit can temporarily exceed cap by at most two.
        while cache.lru.len() > cap {
            readers.spare.push(cache.lru.pop_back().unwrap());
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
                .finish();
            assert_eq!(result.len(), hot_rows.len() * 2048);
            for ((row, rank), v) in hot_rows.into_iter().zip(result.chunks_exact(2048)) {
                inputs.values[row][rank]
                    .set(v.iter().copied().map(f32::from_bits).collect())
                    .unwrap();
            }
        }
        // Maintain router summation order independently of I/O or task completion.
        for (i, values) in inputs.values.into_iter().enumerate() {
            for (w, v) in scores[i].iter().zip(values) {
                for (a, b) in out[i].iter_mut().zip(v.into_inner().unwrap()) {
                    *a += b * w
                }
            }
        }
        out
    }
}
#[test]
fn stable_rank_for_wide_joint_jobs() {
    let routes: Vec<_> = (0..16).map(|i| vec![i, 99, 100 + i]).collect();
    let jobs = group(&routes);
    assert_eq!(jobs.len(), 33);
    assert_eq!(jobs[0].slots, (0..16).map(|i| (i, 1)).collect::<Vec<_>>());
}
