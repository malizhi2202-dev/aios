use super::super::model::{Cache, Undo, SwapStats};
use super::*;

type Predictions = (Vec<usize>, Vec<Vec<f32>>);
// One controller per single-lane wave. Measure rollback and replay as part
// of the cost paid per committed token. The first proposal stays enabled.
struct DepthControl {
    cap: usize,
    mean: f64,
    changes: usize,
    steps: [usize; 4],
}
impl DepthControl {
    fn new() -> Self {
        Self { cap: 3, mean: 0., changes: 0, steps: [0; 4] }
    }
    fn observe(&mut self, proposed: usize, kept: usize, seconds: f64) {
        self.steps[self.cap - 1] += 1;
        let cost = seconds / (1 + kept) as f64;
        let old = self.cap;
        if proposed > kept && cost > self.mean * 1.1 && self.mean > 0. {
            self.cap = self.cap.min(kept + 1);
        } else if kept == self.cap && (self.mean == 0. || cost <= self.mean * 1.1) {
            self.cap = (self.cap + 1).min(4);
        }
        self.changes += usize::from(old != self.cap);
        self.mean = if self.mean == 0. { cost } else { 0.75 * self.mean + 0.25 * cost };
    }
}
#[test]
fn depth_uses_committed_cost_and_recovers_without_disabling_mtp() {
    let mut c = DepthControl::new();
    c.observe(0, 0, 0.08);
    c.observe(3, 3, 0.16);
    assert_eq!(c.cap, 4);
    c.observe(4, 2, 0.12);
    assert_eq!(c.cap, 4);
    c.observe(4, 0, 0.15);
    assert_eq!(c.cap, 1);
    for n in 1..=4 {
        c.observe(n, n, 0.06);
    }
    assert_eq!((c.cap, c.changes), (4, 5));
}
// Diagnostic only. Never put a stop token inside a speculative prefix.
fn propose(id: usize, margin: f32, gate: f32, probe: bool) -> bool {
    !matches!(id, 248044 | 248046) && (probe || margin >= gate)
}

#[test]
fn probe_preserves_stop_and_normal_confidence_gates() {
    for id in [248044, 248046] {
        assert!(!propose(id, 10., 1., true));
        assert!(!propose(id, 10., 1., false));
    }
    assert!(!propose(8, 0., 1., false));
    assert!(propose(8, 0., 1., true));
    assert!(propose(8, 1., 1., false));
}
fn confirmed(proposals: &[usize], first: usize, following: &[usize]) -> usize {
    assert_eq!(proposals.len(), following.len());
    proposals
        .iter()
        .copied()
        .zip(std::iter::once(first).chain(following.iter().copied()))
        .take_while(|(a, b)| a == b)
        .count()
}
#[test]
fn only_accept_consecutive_verified_ids() {
    assert_eq!(confirmed(&[], 9, &[]), 0);
    assert_eq!(confirmed(&[1, 2, 3, 4], 5, &[2, 3, 4, 5]), 0);
    assert_eq!(confirmed(&[1, 2, 3, 4], 1, &[2, 9, 4, 5]), 2);
    assert_eq!(confirmed(&[1, 2, 3, 4], 1, &[2, 3, 4, 248046]), 4);
}
fn forward(
    d: &mut Decoder,
    active: &mut [&mut Lane],
    extra: &[usize],
    score: bool,
    s: &mut Stats,
    undo: &mut [Vec<Undo>],
) -> Predictions {
    let mut ids: Vec<_> = Vec::new();
    let mut states = Vec::new();
    let mut future = Vec::new();
    for (i, v) in active.iter_mut().enumerate() {
        ids.push(&v.ids[..=v.pos]);
        states.push(v.state.as_mut_slice());
        for k in 1..=extra.iter().filter(|&&owner| owner == i).count() {
            future.push(&v.ids[..=v.pos + k]);
        }
    }
    ids.extend(future);
    macro_rules! run {
        ($n:literal) => {{
            let (y, h) =
                d.verify_wave::<$n>(&mut states, extra, ids.try_into().unwrap(), score, s, undo);
            (Vec::from(y), Vec::from(h))
        }};
    }
    match ids.len() {
        1 => run!(1),
        2 => run!(2),
        3 => run!(3),
        4 => run!(4),
        5 => run!(5),
        6 => run!(6),
        7 => run!(7),
        8 => run!(8),
        9 => run!(9),
        10 => run!(10),
        11 => run!(11),
        12 => run!(12),
        13 => run!(13),
        14 => run!(14),
        15 => run!(15),
        16 => run!(16),
        _ => unreachable!(),
    }
}

pub(super) fn execute(
    d: &mut Decoder,
    lanes: &mut [Lane],
    cache: &mut Cache,
    retained: bool,
    start: Instant,
    wave: usize,
) -> f64 {
    let mut s = Stats {
        joint: true,
        skip_prompt_undo: std::env::var("AIOS_LAB_SKIP_PROMPT_UNDO").as_deref() == Ok("1"),
        wave_weights: WaveWeights::All,
        ..Default::default()
    };
    let mut draft = Stats::default();
    let opt = |name: &str| match std::env::var(name).as_deref() {
        Ok("1") => Some(false),
        Ok("verify") => Some(true),
        _ => None,
    };
    s.together = opt("AIOS_LAB_Q8_TOGETHER");
    s.swap = opt("AIOS_LAB_Q8_SWAP").map(|verify| SwapStats { verify, saves: 0 });
    let order = std::env::var("AIOS_LAB_COLD_FIRST").unwrap_or_else(|_| "0".into());
    assert!(matches!(order.as_str(), "0" | "1"), "AIOS_LAB_COLD_FIRST must be 0 or 1");
    s.cold_first = order == "1";
    if std::env::var("AIOS_LAB_CORE_STATS").as_deref() == Ok("1") {
        s.core = Some(Box::default());
    }
    if std::env::var("AIOS_LAB_PLE_STATS").as_deref() == Ok("1") {
        s.ple_parts = Some(Box::default());
    }
    let mode = std::env::var("AIOS_LAB_COLD_ROWS").unwrap_or_else(|_| "0".into());
    assert!(matches!(mode.as_str(), "0" | "1" | "verify"));
    s.cold_rows = mode != "0";
    s.check_rows = mode == "verify";
    let hits = std::env::var("AIOS_LAB_PAIR_HITS").unwrap_or_else(|_| "0".into());
    assert!(matches!(hits.as_str(), "0" | "1" | "verify"));
    s.pair_hits = hits != "0";
    s.verify_hits = hits == "verify";
    let quad = std::env::var("AIOS_LAB_QUAD_HITS").unwrap_or_else(|_| "0".into());
    assert!(matches!(quad.as_str(), "0" | "1" | "verify"));
    s.quad_hits = quad != "0";
    s.check_quad = quad == "verify";
    if s.quad_hits {
        use crate::host::q8;
        assert!(cfg!(target_feature = "avx512vnni") && !s.pair_hits
            && q8::vnni_mode() == q8::VnniMode::Q16 && q8::weight_format() == q8::WeightFormat::Q8,
            "quad hits require Q8 VNNI Q16 and no paired hit workers");
    }
    s.draft_prefetch = super::enabled("AIOS_LAB_DRAFT_PREFETCH");
    if s.draft_prefetch {
        assert!(std::env::var("AIOS_LAB_Q8_LOOKAHEAD").map_or(true, |v| v == "0"),
            "choose either primary or draft prefetch");
    }
    if std::env::var("AIOS_LAB_MOE_STATS").as_deref() == Ok("1") || s.check_rows || s.verify_hits {
        s.moe_parts = Some(Default::default());
    }
    let first_margin = std::env::var("AIOS_CPU_MTP_MARGIN").map_or(1.5, |s| {
        let margin = s.parse::<f32>().expect("MTP confidence margin");
        assert!(margin.is_finite() && margin >= 0.);
        margin
    });
    s.reuse_rows = super::enabled("AIOS_LAB_REUSE_ROWS");
    let (depth_cap, auto_depth) = match std::env::var("AIOS_CPU_WAVE_DEPTH").as_deref() {
        Ok("auto") | Err(_) => (4usize, true),
        Ok(s) => (s.parse::<usize>().expect("wave depth 1..8 or auto"), false),
    };
    assert!((1..=8).contains(&depth_cap));
    let adaptive = super::enabled("AIOS_LAB_ADAPT_DEPTH") && auto_depth && lanes.len() == 1;
    let mut control = DepthControl::new();
    let probe = super::enabled("AIOS_LAB_VERIFY8");
    if probe {
        assert!(lanes.len() == 1 && depth_cap == 7 && !auto_depth,
                "VERIFY8 requires a single stream and AIOS_CPU_WAVE_DEPTH=7");
    }
    let mut proposed = [0usize; 8];
    let mut kept = [0usize; 8];
    // 0045 used one prompt position per lane. Keep this switch local to Qwen4 joint waves.
    let legacy = match std::env::var("AIOS_QWEN4_PREFILL").as_deref() {
        Ok("0045") => true,
        Ok("chunked") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("AIOS_QWEN4_PREFILL must be 0045 or chunked"),
    };
    let undo_depth = if legacy { depth_cap } else { depth_cap.max(4) };
    let reuse = std::env::var("AIOS_LAB_RECYCLE_UNDO").as_deref() == Ok("1");
    if reuse {
        assert!(s.skip_prompt_undo && lanes.len() == 1 && !legacy,
                "undo recycling requires single-stream chunked skip-prompt mode");
    }
    let depth = (undo_depth * lanes.len()).min(15);
    let mut undo = if reuse { cache.take_scratch(depth) } else { Vec::new() };
    let reused = !undo.is_empty();
    if !reused {
        undo = (0..40).map(|_| (0..depth).map(|_| Undo::default()).collect()).collect();
    }
    let quad_before = crate::host::q8::quad_calls();
    if legacy {
        loop {
            let mut active: Vec<_> = lanes.iter_mut().filter(|v| v.pos + 1 < v.prompt).collect();
            if active.is_empty() {
                break;
            }
            let (_, hidden) = forward(d, &mut active, &[], false, &mut s, &mut undo);
            for (v, h) in active.into_iter().zip(hidden) {
                v.pos += 1;
                d.draft(
                    &mut v.draft,
                    cache,
                    &h,
                    v.ids[v.pos],
                    false,
                    true,
                    &mut draft,
                );
            }
        }
    } else {
        // Chunked prefill: pack up to 5 prompt positions per lane (total <= 16)
        // into each forward pass so weights are read once across multiple prompt tokens.
        loop {
            let mut active: Vec<_> = lanes.iter_mut().filter(|v| v.pos + 1 < v.prompt).collect();
            if active.is_empty() {
                break;
            }
            let n_lanes = active.len();
            let max_extra_total = 16usize.saturating_sub(n_lanes);
            let per_lane_cap = (max_extra_total / n_lanes).min(4);
            let mut extra = Vec::with_capacity(max_extra_total);
            for (i, v) in active.iter().enumerate() {
                let rem = (v.prompt - 1 - v.pos).saturating_sub(1);
                for _ in 0..rem.min(per_lane_cap) {
                    extra.push(i);
                }
            }
            let (_, hidden) = forward(d, &mut active, &extra, false, &mut s, &mut undo);
            let mut per_lane: Vec<Vec<Vec<f32>>> = (0..n_lanes).map(|_| Vec::new()).collect();
            for (idx, h) in hidden.into_iter().enumerate() {
                let owner = if idx < n_lanes { idx } else { extra[idx - n_lanes] };
                per_lane[owner].push(h);
            }
            for (v, hs) in active.into_iter().zip(per_lane) {
                for h in hs {
                    v.pos += 1;
                    d.draft(
                        &mut v.draft,
                        cache,
                        &h,
                        v.ids[v.pos],
                        false,
                        true,
                        &mut draft,
                    );
                }
            }
        }
    }
    let (mut first, mut last, mut decoded) = (0., 0., 0usize);
    let mut dt = Vec::new();
    let mut before = 0;
    let mut at_first = (0, 0, 0., 0., 0., 0., 0.);
    let mut scored = 0;
    loop {
        let mut active: Vec<_> = lanes.iter_mut().filter(|v| v.running()).collect();
        if active.is_empty() {
            break;
        }
        let n = active.len();
        let t = Instant::now();
        // Give every lane its first proposal before spending the remaining
        // verification slots on high-confidence extensions.
        let mut tails: [Option<(usize, f32, Vec<f32>)>; 8] = Default::default();
        let mut base = [0; 8];
        let mut slots = 16 - n;
        for (i, v) in active.iter_mut().enumerate() {
            if v.hidden.is_empty() || v.ids.len() + 1 >= v.prompt + v.limit {
                continue;
            }
            let (id, margin, h) = d
                .draft(
                    &mut v.draft,
                    cache,
                    &v.hidden,
                    v.ids[v.pos],
                    true,
                    true,
                    &mut draft,
                )
                .unwrap();
            scored += 1;
            base[i] = v.draft.kv.len();
            if propose(id, margin, first_margin, probe) {
                v.ids.push(id);
                tails[i] = Some((id, margin, h));
                slots -= 1;
            }
        }
        let step_depth = if adaptive {
            control.cap
        } else if auto_depth {
            if n == 1 { depth_cap } else { 1 }
        } else {
            depth_cap
        };
        for step in 1..step_depth {
            if slots == 0 {
                break;
            }
            let mut order: Vec<_> = (0..n).filter(|&i| tails[i].is_some()).collect();
            order.sort_by(|&i, &j| {
                tails[j]
                    .as_ref()
                    .unwrap()
                    .1
                    .total_cmp(&tails[i].as_ref().unwrap().1)
            });
            for i in order {
                if slots == 0 {
                    break;
                }
                let v = &mut *active[i];
                let (id, margin, h) = tails[i].take().unwrap();
                if v.ids.len() + 1 >= v.prompt + v.limit
                    || (!probe && (margin < 2.5 + 0.5 * (step - 1).min(2) as f32
                        || (step < 4 && v.budget.stop(step, margin).is_some())))
                {
                    continue;
                }
                let (next, confidence, hidden) = d
                    .draft(&mut v.draft, cache, &h, id, true, true, &mut draft)
                    .unwrap();
                scored += 1;
                // A rejected suffix consumes target work without yielding tokens.
                let gate = if n >= 4 { 3.0 } else { 2.0 } + 0.5 * (step - 1).min(2) as f32;
                if propose(next, confidence, gate, probe) {
                    v.ids.push(next);
                    tails[i] = Some((next, confidence, hidden));
                    slots -= 1;
                }
            }
        }
        let mut extra = Vec::with_capacity(16 - n);
        for (i, v) in active.iter_mut().enumerate() {
            let count = v.ids.len() - v.pos - 1;
            if count > 0 {
                v.draft.kv.truncate(base[i]);
                extra.extend(std::iter::repeat_n(i, count));
                for x in &mut proposed[..count] {
                    *x += 1
                }
            }
        }
        s.draft_ms += t.elapsed().as_secs_f64() * 1000.;
        s.attempted += extra.len();
        let target_start = probe.then(Instant::now);
        let (tokens, mut h) = forward(d, &mut active, &extra, true, &mut s, &mut undo);
        let target_end = probe.then(Instant::now);
        let mut rollback_ns = 0;
        let mut accepted = 0;
        let mut offset = 0;
        let cost = t.elapsed();
        for (i, v) in active.iter_mut().enumerate() {
            let first = v.pos + 1;
            let count = v.ids.len() - first;
            let row = |k: usize| if k == 0 { i } else { n + offset + k - 1 };
            let matched = confirmed(
                &v.ids[first..],
                tokens[i],
                &tokens[n + offset..n + offset + count],
            );
            let restore = (matched < count && (probe || s.core.is_some())).then(Instant::now);
            for k in (matched..count).rev() {
                for (layer, st) in undo.iter_mut().zip(&mut v.state) {
                    layer[offset + k].rollback(st)
                }
            }
            if let Some(t) = restore {
                let ns = t.elapsed().as_nanos() as u64;
                rollback_ns += ns;
                if let Some(parts) = &mut s.core {
                    parts[s.after_first as usize].rollback += ns;
                }
            }
            if matched > 0 {
                let replay = Instant::now();
                for k in 0..matched {
                    kept[k] += 1;
                    d.draft(
                        &mut v.draft,
                        cache,
                        &h[row(k)],
                        tokens[row(k)],
                        false,
                        true,
                        &mut draft,
                    );
                }
                s.draft_ms += replay.elapsed().as_secs_f64() * 1000.;
            }
            if step_depth > 1 {
                // The existing adaptive budget only tracks the first four proposals.
                v.budget.observe(count.min(4), matched.min(4), cost);
            }
            v.ids.truncate(first + matched);
            v.hidden = std::mem::take(&mut h[row(matched)]);
            v.ids.push(tokens[row(matched)]);
            v.pos += 1 + matched;
            accepted += matched;
            offset += count;
            assert_eq!(v.ids.len(), v.pos + 1);
            assert!(v.ids.len() <= v.prompt + v.limit);
        }
        debug_assert_eq!(offset, extra.len());
        if adaptive && s.after_first {
            control.observe(extra.len(), accepted, t.elapsed().as_secs_f64());
        }
        if let (Some(begin), Some(end)) = (target_start, target_end) {
            println!("verify8={wave} step={} width={} accepted={accepted} draft_ns={} target_ns={} rollback_ns={rollback_ns} post_ns={}",
                dt.len(), n + extra.len(), begin.duration_since(t).as_nanos(),
                end.duration_since(begin).as_nanos(), end.elapsed().as_nanos());
        }
        let now = start.elapsed().as_secs_f64();
        for v in active {
            v.end = now;
        }
        s.accepted += accepted;
        if dt.is_empty() {
            first = now;
            before = s.shared;
            at_first = (s.misses, s.fused_jobs, s.wait_ms, s.hot_wait_ms,
                        s.moe_ms, s.head_ms, s.draft_ms);
            s.after_first = true;
        } else {
            decoded += n + accepted;
        }
        dt.push(((now - last) * 1000., n, extra.len(), accepted));
        last = now;
    }
    if s.quad_hits || adaptive || s.draft_prefetch {
        println!("experiment={wave} quad_vectors={} checked={} adaptive={} changes={} caps={:?} draft_probes={} predict_ms={:.4}",
            s.quad_vectors, s.check_quad, adaptive, control.changes, control.steps, s.draft_probes, s.predict_ms);
    }
    println!(
        "wave={wave} lanes={} first={first:.8} last={last:.8} decoded={decoded} shared={} decode_shared={} misses={} wait_ms={:.4} moe_ms={:.4} jobs={} tiles={} tile_reuse={} queued={} ready={} scored={scored} attempted={} accepted={} draft_ms={:.4} depth={depth_cap} auto_depth={auto_depth} cache={retained} proposed={},{},{},{} kept={},{},{},{} prefetch={} useful={} times={dt:?}",
        lanes.len(),
        s.shared,
        s.shared - before,
        s.misses,
        s.wait_ms,
        s.moe_ms,
        s.jobs,
        s.tiles,
        s.tile_reuse,
        s.queued,
        s.ready,
        s.attempted,
        s.accepted,
        s.draft_ms,
        proposed[0],
        proposed[1],
        proposed[2],
        proposed[3],
        kept[0],
        kept[1],
        kept[2],
        kept[3],
        s.guesses,
        s.correct
    );
    println!("reuse_wave={wave} cpu_saved={} gpu_saved={} extra5_8={:?} kept5_8={:?}",
             s.reused_cpu, s.reused_gpu, &proposed[4..], &kept[4..]);
    if let Some(swap) = &s.swap {
        println!("state_swap={wave} saves={} verify={}", swap.saves, swap.verify);
    }
    if let Some(verify) = s.together {
        println!("shared_cpu={wave} batches={} joint_ms={:.6} verify={verify}",
                 s.joint_shared, s.joint_shared_ms);
    }
    if std::env::var("AIOS_LAB_PHASE_STATS").as_deref() == Ok("1") {
        let (m, f, w, g, e, h, a) = at_first;
        println!(
            "phase={wave} pre_miss={m} pre_fuse={f} pre_wait={w:.5} pre_hot={g:.5} pre_moe={e:.5} pre_head={h:.5} pre_draft={a:.5} gen_miss={} gen_fuse={} gen_wait={:.5} gen_hot={:.5} gen_moe={:.5} gen_head={:.5} gen_draft={:.5}",
            s.misses-m, s.fused_jobs-f, s.wait_ms-w, s.hot_wait_ms-g,
            s.moe_ms-e, s.head_ms-h, s.draft_ms-a
        );
    }
    let quad_calls = crate::host::q8::quad_calls() - quad_before;
    if reuse {
        let bytes = cache.return_scratch(undo);
        println!("recycle={wave} reused={} depth={depth} rec_bytes={bytes}", reused as u8);
    }
    if quad_calls > 0 {
        println!("linear_quad={wave} calls={quad_calls}");
    }
    if let Some(parts) = s.core {
        parts[0].report(wave, "pre");
        parts[1].report(wave, "gen");
    }
    if let Some(parts) = s.ple_parts {
        parts[0].report(wave, "pre");
        parts[1].report(wave, "gen");
    }
    if let Some(parts) = s.moe_parts {
        for (stage, p) in ["pre", "gen"].into_iter().zip(parts) {
            println!(
                "overlap={wave} stage={stage} groups={} hidden={} delayed={} span_ns={} tail_ns={}",
                p.read_groups, p.fully_hidden, p.delayed_gpu, p.span_ns, p.tail_ns
            );
            println!(
                "hit_pair={wave} stage={stage} small={} vectors={} paired={} verified={} small_ms={:.6}",
                p.small_hits, p.small_vectors, p.paired_vectors, p.verified_vectors, p.small_ms
            );
            println!(
                "moe={wave} stage={stage} layers={} hits={} cold={} singles={} parallel={} checked={} dense_ms={:.6} hit_ms={:.6} cold_ms={:.6} single_ms={:.6} read_ms={:.6}",
                p.layers, p.hits, p.cold, p.singles, p.parallel, p.checked,
                p.dense_ms, p.hit_ms, p.cold_ms, p.single_ms, p.read_ms
            );
        }
    }
    first
}
