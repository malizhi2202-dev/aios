//! Offline, bounded waves. All requests are available when their wave starts.
//! Finish the variable-length prompts before the synchronized decode phase.
use super::{
    Instant, Precision,
    channel::guided::residual::Counters,
    model::{Decoder, State, Stats, WaveWeights},
};
mod joint;
mod policy;
fn enabled(name: &str) -> bool {
    match std::env::var(name).as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("{name} must be 0 or 1"),
    }
}
struct Lane {
    budget: crate::host::scheduler::DepthBudget,
    draft: State,
    hidden: Vec<f32>,
    name: String,
    ids: Vec<usize>,
    pos: usize,
    state: Vec<State>,
    prompt: usize,
    limit: usize,
    end: f64,
}
impl Lane {
    fn running(&self) -> bool {
        self.ids.len() - self.prompt < self.limit
            && (self.ids.len() == self.prompt || !matches!(self.ids.last(), Some(248044 | 248046)))
    }
}
fn dispatch<const N: usize>(
    decoder: &mut Decoder,
    lanes: &mut [&mut Lane],
    score: bool,
    s: &mut Stats,
) -> Vec<usize> {
    let mut iter = lanes
        .iter_mut()
        .map(|lane| (lane.state.as_mut_slice(), &lane.ids[..=lane.pos]));
    let mut ids = [&[][..]; N];
    let states = std::array::from_fn(|i| {
        let (state, seq) = iter.next().unwrap();
        ids[i] = seq;
        state
    });
    decoder.wave::<N>(states, ids, score, s).to_vec()
}
fn advance(
    decoder: &mut Decoder,
    active: &mut [&mut Lane],
    score: bool,
    stats: &mut Stats,
) -> Vec<usize> {
    match active.len() {
        1 => dispatch::<1>(decoder, active, score, stats),
        2 => dispatch::<2>(decoder, active, score, stats),
        3 => dispatch::<3>(decoder, active, score, stats),
        4 => dispatch::<4>(decoder, active, score, stats),
        5 => dispatch::<5>(decoder, active, score, stats),
        6 => dispatch::<6>(decoder, active, score, stats),
        7 => dispatch::<7>(decoder, active, score, stats),
        8 => dispatch::<8>(decoder, active, score, stats),
        _ => unreachable!(),
    }
}

pub(super) fn run(
    decoder: &mut Decoder,
    width: usize,
    residual: Option<&Counters>,
    joint: bool,
    retained: bool,
    start: Instant,
) {
    assert!(matches!(width, 1 | 2 | 4 | 8) && decoder.cap >= 8);
    let weights = match std::env::var("AIOS_CPU_WEIGHT_SHARE").as_deref() {
        Ok("off") => WaveWeights::Off,
        Ok("ffn") => WaveWeights::Ffn,
        Ok("all") | Err(std::env::VarError::NotPresent) => WaveWeights::All,
        _ => panic!("AIOS_CPU_WEIGHT_SHARE must be off, ffn or all"),
    };
    let header: Vec<usize> = std::env::var("AIOS_CPU_PREFIX")
        .ok()
        .map(|s| s.split(',').map(|s| s.parse().unwrap()).collect())
        .unwrap_or_default();
    assert!(
        !joint || weights == WaveWeights::All,
        "joint waves require full weight sharing"
    );
    let mut draft_cache = super::model::Cache::default();
    let (precision, kv) = match std::env::var("AIOS_LAB_KV").as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("fp32" | "f32") => (Precision::Fp32, "fp32"),
        Ok("fp16" | "f16") => (Precision::Fp16, "fp16"),
        _ => panic!("AIOS_LAB_KV must be fp32 or fp16"),
    };
    let mut seed = vec![State::new(precision); 40];
    let mut seed_draft = State::new(precision);
    let direct = enabled("AIOS_LAB_KV_DIRECT");
    let pages = enabled("AIOS_LAB_KV_PAGES");
    assert!(!direct || (cfg!(target_feature="avx512f") && precision==Precision::Fp16),
            "direct KV requires FP16 and native AVX512F");
    for st in seed.iter_mut().chain(std::iter::once(&mut seed_draft)) {
        st.kv.direct = direct;
    }
    let mut seed_last_hidden = Vec::new();
    let mut ready = false;
    println!(
        "waves={width} weights={weights:?} wfmt={:?} threads={} cap={} residual={} prefix={} load_ms={:.3} direct={} mtp={joint} kv={kv} wide={} vnni={:?} depth={} joint={joint}",
        crate::host::q8::weight_format(),
        decoder.pool.threads(),
        decoder.cap,
        residual.is_some(),
        header.len(),
        start.elapsed().as_secs_f64() * 1000.,
        std::env::var_os("AIOS_Q4_BUFFERED").is_none(),
        cfg!(target_feature = "avx512f"),
        crate::host::q8::vnni_mode(),
        std::env::var("AIOS_CPU_WAVE_DEPTH").unwrap_or_else(|_| "auto".into())
    );
    let mode = std::env::var("AIOS_Q4_PRELOAD").unwrap_or_else(|_| "auto".into());
    let supported = joint
        && super::q8::q4_stripe16_enabled()
        && residual.is_none()
        && decoder.w.mapped_experts();
    let mut policy = crate::host::AutoPreload::default();
    let auto = mode == "auto" && supported;
    let sample = match mode.as_str() {
        "auto" if auto => {
            decoder.w.warm_core(&mut policy);
            std::env::var("AIOS_Q4_SAMPLE_WAVES")
                .map_or(0, |s| s.parse().expect("sampling interval"))
        }
        "auto" | "off" | "0" => 0,
        "full" | "q4" => {
            assert!(
                supported,
                "manual preload requires joint Stripe16 Q4 with mmap and no residual"
            );
            decoder.w.preload(&mode);
            std::env::var("AIOS_Q4_SAMPLE_WAVES")
                .map_or(32, |s| s.parse().expect("sampling interval"))
        }
        _ => panic!("AIOS_Q4_PRELOAD expects auto, off, 0, q4 or full"),
    };
    println!(
        "preload_ready pid={} requested={mode} supported={supported}",
        std::process::id()
    );
    let mut scheduler = policy::Policy::new(decoder, width, joint);
    let mut lines = std::io::stdin().lines();
    for wave in 0.. {
        let framed = scheduler.as_ref().is_some_and(|s| s.framed);
        let request = if framed {
            let Some(line) = lines.next() else { break };
            Some(policy::Request::parse(&line.expect("batch header"), width)
                .expect("expected @batch WIDTH POLICY WIDE_AT"))
        } else {
            scheduler.as_ref().map(|s| s.default)
        };
        let count = request.map_or(width, |r| r.width);
        let mut lanes: Vec<_> = lines
            .by_ref()
            .take(count)
            .map(|line| {
                let line = line.unwrap();
                let mut fields = line.split_whitespace();
                let name = fields.next().unwrap().to_owned();
                let limit = fields.next().unwrap().parse::<usize>().unwrap();
                let ids: Vec<usize> = fields.map(|s| s.parse().unwrap()).collect();
                assert!(
                    ids.len() > header.len()
                        && ids.starts_with(&header)
                        && ids.iter().all(|&i| i < 248320)
                );
                assert!((1..=2048).contains(&limit) && ids.len() + limit <= 2048);
                println!("request={name} limit={limit} ids={ids:?}");
                Lane {
                    budget: crate::host::scheduler::DepthBudget::new(0),
                    draft: State::new(precision),
                    hidden: Vec::new(),
                    name,
                    limit,
                    prompt: ids.len(),
                    ids,
                    pos: header.len(),
                    state: Vec::new(),
                    end: 0.,
                }
            })
            .collect();
        if framed {
            assert_eq!(lanes.len(), count, "truncated Q8 batch");
        }
        if lanes.is_empty() {
            break;
        }
        if auto && !policy.complete() {
            decoder.w.warm_core(&mut policy);
        }
        let start = Instant::now();
        if let (Some(policy), Some(req)) = (scheduler.as_mut(), request) {
            policy.apply(decoder, req, lanes.len(), wave);
        }
        let mut stats = Stats {
            wave_weights: weights,
            ..Stats::default()
        };
        if !ready {
            let mut draft_stats = Stats::default();
            for i in 1..=header.len() {
                if joint {
                    let h = decoder
                        .forward(&mut seed, [&header[..i]], false, &mut stats, None)
                        .1
                        .into_iter()
                        .next()
                        .unwrap();
                    if i < header.len() {
                        decoder.draft(
                            &mut seed_draft,
                            &mut draft_cache,
                            &h,
                            header[i],
                            false,
                            true,
                            &mut draft_stats,
                        );
                    } else {
                        seed_last_hidden = h;
                    }
                } else {
                    decoder.step(&mut seed, &header[..i], false, &mut stats);
                }
            }
            let mut count = 0;
            if pages {
                for st in seed.iter_mut().chain(std::iter::once(&mut seed_draft)) {
                    count += st.kv.seal();
                }
            }
            println!("kv_direct={direct} kv_pages={pages} sealed_pages={count}");
            ready = true;
        }
        let mut seed_draft_stats = Stats::default();
        for lane in &mut lanes {
            lane.state.clone_from(&seed);
            if joint && !header.is_empty() {
                lane.draft.clone_from(&seed_draft);
                decoder.draft(
                    &mut lane.draft,
                    &mut draft_cache,
                    &seed_last_hidden,
                    lane.ids[header.len()],
                    false,
                    true,
                    &mut seed_draft_stats,
                );
            }
        }
        let first = if joint {
            joint::execute(decoder, &mut lanes, &mut draft_cache, retained, start, wave)
        } else {
            loop {
                let mut active: Vec<_> =
                    lanes.iter_mut().filter(|v| v.pos + 1 < v.prompt).collect();
                if active.is_empty() {
                    break;
                }
                advance(decoder, &mut active, false, &mut stats);
                for lane in active {
                    lane.pos += 1;
                }
            }
            let mut first = 0.;
            let mut last = 0.;
            let mut decoded = 0;
            let mut round = 0;
            let mut reuse = 0;
            let mut decode_head = 0.;
            let mut decode_moe = 0.;
            let mut decode_wait = 0.;
            let mut dense_reuse = 0;
            let mut head_reuse = 0;
            let mut dt = Vec::new();
            loop {
                let mut active: Vec<_> = lanes.iter_mut().filter(|v| v.running()).collect();
                if active.is_empty() {
                    break;
                }
                let before = stats.shared;
                let (head, moe, wait, dense, saved) = (
                    stats.head_ms,
                    stats.moe_ms,
                    stats.wait_ms,
                    stats.dense_reused,
                    stats.head_reused,
                );
                let next = advance(decoder, &mut active, true, &mut stats);
                let t = start.elapsed().as_secs_f64();
                if round == 0 {
                    first = t;
                } else {
                    decoded += active.len();
                    reuse += stats.shared - before;
                    decode_head += stats.head_ms - head;
                    decode_moe += stats.moe_ms - moe;
                    decode_wait += stats.wait_ms - wait;
                    dense_reuse += stats.dense_reused - dense;
                    head_reuse += stats.head_reused - saved;
                }
                dt.push(((t - last) * 1000., active.len()));
                for (v, id) in active.into_iter().zip(next) {
                    v.ids.push(id);
                    v.pos += 1;
                    v.end = t;
                }
                last = t;
                round += 1;
            }
            println!(
                "wave={wave} lanes={} first={first:.8} last={last:.8} decoded={decoded} shared={} decode_shared={reuse} decode_head_ms={decode_head:.4} decode_moe_ms={decode_moe:.4} decode_wait_ms={decode_wait:.4} dense_reuse={dense_reuse} head_reuse={head_reuse} misses={} wait_ms={:.4} moe_ms={:.4} times={dt:?}",
                lanes.len(),
                stats.shared,
                stats.misses,
                stats.wait_ms,
                stats.moe_ms
            );
            first
        };
        if let Some(r) = residual {
            r.log();
        }
        super::resources();
        if sample > 0 && (wave + 1) % sample == 0 {
            decoder.w.report_pages(wave + 1);
        }
        for v in lanes {
            let tokens = &v.ids[v.prompt..];
            let stop = if matches!(tokens.last(), Some(248044 | 248046)) {
                "eos"
            } else {
                "limit"
            };
            println!(
                "done={} input={} output={} stop={stop} ttft={first:.8} total={:.8} tokens={tokens:?}",
                v.name,
                v.prompt,
                tokens.len(),
                v.end
            );
        }
    }
    if let Some(policy) = scheduler {
        policy.restore(decoder);
    }
    super::model::PROF.dump();
}
