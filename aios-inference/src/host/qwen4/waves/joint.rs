use super::super::model::{Cache, Undo};
use super::*;

type Predictions = (Vec<usize>, Vec<Vec<f32>>);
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
        wave_weights: WaveWeights::All,
        ..Default::default()
    };
    let mut draft = Stats::default();
    let (depth_cap, auto_depth) = match std::env::var("AIOS_CPU_WAVE_DEPTH").as_deref() {
        Ok("auto") | Err(_) => (4usize, true),
        Ok(s) => (s.parse::<usize>().expect("wave depth 1..4 or auto"), false),
    };
    assert!((1..=4).contains(&depth_cap));
    let mut proposed = [0usize; 4];
    let mut kept = [0usize; 4];
    // 0045 used one prompt position per lane. Keep this switch local to Qwen4 joint waves.
    let legacy = match std::env::var("AIOS_QWEN4_PREFILL").as_deref() {
        Ok("0045") => true,
        Ok("chunked") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("AIOS_QWEN4_PREFILL must be 0045 or chunked"),
    };
    let undo_depth = if legacy { depth_cap } else { depth_cap.max(4) };
    let mut undo: Vec<Vec<Undo>> = (0..40)
        .map(|_| {
            (0..(undo_depth * lanes.len()).min(15))
                .map(|_| Undo::default())
                .collect()
        })
        .collect();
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
            if margin >= 1.5 && !matches!(id, 248044 | 248046) {
                v.ids.push(id);
                tails[i] = Some((id, margin, h));
                slots -= 1;
            }
        }
        let step_depth = if auto_depth {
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
                    || margin < 2.5 + 0.5 * (step - 1) as f32
                    || v.budget.stop(step, margin).is_some()
                {
                    continue;
                }
                let (next, confidence, hidden) = d
                    .draft(&mut v.draft, cache, &h, id, true, true, &mut draft)
                    .unwrap();
                scored += 1;
                // A rejected suffix consumes target work without yielding tokens.
                let gate = if n >= 4 { 3.0 } else { 2.0 } + 0.5 * (step - 1) as f32;
                if confidence >= gate && !matches!(next, 248044 | 248046) {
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
        let (tokens, mut h) = forward(d, &mut active, &extra, true, &mut s, &mut undo);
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
            for k in (matched..count).rev() {
                for (layer, st) in undo.iter_mut().zip(&mut v.state) {
                    layer[offset + k].rollback(st)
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
                v.budget.observe(count, matched, cost);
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
        let now = start.elapsed().as_secs_f64();
        for v in active {
            v.end = now;
        }
        s.accepted += accepted;
        if dt.is_empty() {
            first = now;
            before = s.shared;
        } else {
            decoded += n + accepted;
        }
        dt.push(((now - last) * 1000., n, extra.len(), accepted));
        last = now;
    }
    println!(
        "wave={wave} lanes={} first={first:.8} last={last:.8} decoded={decoded} shared={} decode_shared={} misses={} wait_ms={:.4} moe_ms={:.4} jobs={} tiles={} tile_reuse={} queued={} ready={} scored={scored} attempted={} accepted={} draft_ms={:.4} depth={depth_cap} auto_depth={auto_depth} cache={retained} proposed={},{},{},{} kept={},{},{},{} times={dt:?}",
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
        kept[3]
    );
    first
}
