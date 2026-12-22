// Inserted in the diagnostic copy of expert.rs only.
pub(in crate::host::qwen4) type Stamp = [Instant; 4];

#[derive(Default)]
struct Groups {
    totals: [u64; 5],
    samples: Vec<u64>,
    jobs: usize,
    hidden: usize,
    fused: usize,
    read_ns: u64,
    launch_ns: u64,
    full_ns: u64,
    gate: usize,
}

thread_local! {
    static TIMING: std::cell::RefCell<[Groups; 2]> = Default::default();
}

// Use only the task that finished last. All intervals are clipped to [wait, end].
// The wait includes only the unhidden portion of that task and result collection.
pub(super) fn trace_wait(
    stage: usize, jobs: usize, fuse: bool, issued: Instant, wait: Instant,
    critical: (Stamp, bool), end: Instant,
) {
    let (marks, gate) = critical;
    let [begin, read, _, ready] = marks;
    TIMING.with_borrow_mut(|all| {
        let g = &mut all[stage];
        g.jobs += jobs;
        g.fused += fuse as usize;
        g.hidden += (ready <= wait) as usize;
        g.gate += gate as usize;
        g.read_ns += (read - begin).as_nanos() as u64;
        g.launch_ns += (begin - issued).as_nanos() as u64;
        g.full_ns += (ready - issued).as_nanos() as u64;
        g.samples.push((end - wait).as_nanos() as u64);
        let mut cursor = wait;
        for (i, time) in marks.into_iter().chain([end]).enumerate() {
            let next = time.clamp(cursor, end);
            g.totals[i] += (next - cursor).as_nanos() as u64;
            cursor = next;
        }
    });
}

pub(super) fn trace_flush(wave: usize) {
    TIMING.with_borrow_mut(|all| {
        for (stage, g) in all.iter_mut().enumerate() {
            let n = g.samples.len();
            if n == 0 { continue; }
            g.samples.sort_unstable();
            let [launch, read, handoff, compute, collect] = g.totals;
            let sum: u64 = g.samples.iter().sum();
            assert_eq!(sum, g.totals.iter().sum::<u64>());
            let p = |q: usize| g.samples[(n*q).div_ceil(100)-1];
            let tail: u64 = g.samples.iter().filter(|&&t| t >= 1_000_000).sum();
            println!("cold_trace={wave} stage={stage} groups={n} jobs={} fused={} hidden={} gate={} total_ns={sum} launch_ns={launch} read_ns={read} handoff_ns={handoff} compute_ns={compute} collect_ns={collect} critical_read_ns={} issue_to_begin_ns={} issue_to_ready_ns={} p50_ns={} p95_ns={} max_ns={} over_1ms_ns={tail}",
                g.jobs, g.fused, g.hidden, g.gate, g.read_ns, g.launch_ns, g.full_ns, p(50), p(95), p(100));
            *g = Groups::default();
        }
    });
}
