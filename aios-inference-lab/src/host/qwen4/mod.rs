//! Single-stream and shared-batch Qwen4-35B-A3B text inference for trusted local weights.
//! The CPU workers and GGML row decoder come from the AIOS Windows host.
use crate::host::guide::{self, Guide, Trainer};
use crate::host::{
    Pool,
    safetensors::{JsonVal, parse_json},
};
use crate::host::{Precision, adaptive::Prefix};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};
pub mod channel;
mod columns;
#[cfg(target_feature = "avx512vnni")]
pub(crate) mod dx12;
pub mod expert;
mod layout;
pub mod model;
#[cfg(test)]
mod sparse;
use crate::host::q8;
pub mod spec;
mod waves;
pub mod weights;
pub fn run(args: Vec<String>) {
    assert!(
        args.len() >= 4,
        "qwen4 pack-columns|verify-columns|pack|verify|pack-mtp|verify-mtp|pair-bench|fit-guide|replay|decode SOURCE CACHE [EXPERTS_PER_LAYER|COLUMN_DIR]"
    );
    assert!(
        is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
    );
    let root = Path::new(&args[2]);
    let dest = Path::new(&args[3]);
    crate::host::reset_tile_stats();
    let start = Instant::now();
    let index = weights::index(
        root,
        matches!(
            args[1].as_str(),
            "pack-mtp" | "verify-mtp" | "pack-mtp-q4" | "verify-mtp-q4" | "repack-mtp-q4-16"
        ),
    );
    match args[1].as_str() {
        "pack-columns" => columns::pack(dest, Path::new(&args[4])),
        "verify-columns" => columns::validate(dest, Path::new(&args[4]), true),
        "pair-bench" => q8::benchmark(dest),
        "vnni-bench" => q8::vnni_benchmark(dest),
        "q4-16-bench" => q8::q4_16row_benchmark(dest),
        "pack" | "pack-mtp" => {
            q8::set_weight_format(q8::WeightFormat::Q8);
            weights::pack(root, dest, &index);
        }
        "pack-q4" | "pack-mtp-q4" => {
            q8::set_weight_format(q8::WeightFormat::Q4);
            weights::pack(root, dest, &index);
        }
        "verify" | "verify-mtp" => {
            q8::set_weight_format(q8::WeightFormat::Q8);
            weights::verify(dest, &index);
        }
        "verify-q4" | "verify-mtp-q4" => {
            q8::set_weight_format(q8::WeightFormat::Q4);
            weights::verify(dest, &index);
        }
        "repack-q4-16" | "repack-mtp-q4-16" => {
            weights::repack_q4_16(dest, &index);
        }
        "decode" | "waves" | "fit-guide" | "replay" => {
            let force_q4 = match std::env::var("AIOS_CPU_WEIGHTS").as_deref() {
                Ok("q4") => true,
                Ok("q8") | Err(_) => false,
                Ok(other) => panic!("AIOS_CPU_WEIGHTS must be q8 or q4, got {other}"),
            };
            q8::set_weight_format(if force_q4 {
                q8::WeightFormat::Q4
            } else {
                q8::WeightFormat::Q8
            });
            if matches!(args[1].as_str(), "decode" | "waves")
                && cfg!(target_feature = "avx512vnni")
                && q8::vnni_available()
            {
                q8::set_default_vnni(q8::VnniMode::Q16);
            }
            let waves = args[1] == "waves";
            let wave_width: usize = if waves {
                args[5].parse().expect("wave width")
            } else {
                0
            };
            let residual_dir = if force_q4 {
                None
            } else {
                match std::env::var_os("AIOS_CPU_RESIDUAL_DIR") {
                    Some(v) if v.is_empty() || v == "off" => None,
                    Some(v) if waves || args[1] == "decode" => Some(v),
                    Some(_) => None,
                    None if waves && wave_width >= 8 => {
                        let mut candidates = vec![dest.join("residual")];
                        if let Some(p) = dest.parent() {
                            candidates.push(p.join("cpu-0037/residual"));
                        }
                        candidates.push(Path::new("output/cpu-0037/residual").to_path_buf());
                        candidates
                            .into_iter()
                            .find(|dir| channel::guided::residual::matches_cache(root, dest, dir))
                            .map(|p| p.into_os_string())
                    }
                    None => None,
                }
            };
            if waves || residual_dir.is_some() {
                for key in [
                    "AIOS_CPU_MIXED_DIR",
                    "AIOS_CPU_CHANNEL_MODE",
                    "AIOS_CPU_DOWN_COLUMNS",
                ] {
                    assert!(std::env::var_os(key).is_none(), "incompatible {key}");
                }
                assert!(std::env::var("AIOS_CPU_LAYOUT_AUTO").as_deref() != Ok("1"));
            }
            let cap: usize = args.get(4).map_or(48, |s| s.parse().unwrap());
            let column_dir =
                std::env::var_os("AIOS_CPU_DOWN_COLUMNS").filter(|_| args[1] == "decode");
            let columns = column_dir.is_some();
            let hybrid =
                args[1] == "decode" && std::env::var("AIOS_CPU_LAYOUT_AUTO").as_deref() == Ok("1");
            assert!(
                !hybrid || columns,
                "AIOS_CPU_LAYOUT_AUTO requires AIOS_CPU_DOWN_COLUMNS"
            );
            let mut layout = weights::layout(&index);
            let mixed = std::env::var_os("AIOS_CPU_MIXED_DIR").filter(|_| args[1] == "decode");
            let mode = match (
                mixed.is_some(),
                std::env::var("AIOS_CPU_CHANNEL_MODE").as_deref(),
            ) {
                (true, Ok("fixed")) => "fixed",
                (true, Ok("guided")) => "guided",
                (false, _) if args[1] != "decode" => "off",
                (false, Err(std::env::VarError::NotPresent)) => "off",
                _ => panic!("set both AIOS_CPU_MIXED_DIR and AIOS_CPU_CHANNEL_MODE=fixed|guided"),
            };
            if mixed.is_some() {
                assert!(!columns, "mixed experts require row layout");
                layout.expert_bytes = channel::guided::GATE + channel::guided::DOWN;
            }
            if columns {
                layout.expert_bytes += columns::BYTES - expert::DOWN;
            }
            let cap = std::env::var("AIOS_CPU_EXPERT_MIB").ok().map_or(cap, |m| {
                layout
                    .slots(m.parse::<usize>().unwrap().checked_mul(1 << 20).unwrap())
                    .min(cap)
            });
            assert!(cap <= if force_q4 { 256 } else { 96 });
            let cap = if let Ok(request) = std::env::var("AIOS_LAB_Q8_SLOTS") {
                assert!(
                    waves && !force_q4 && residual_dir.is_none() && !columns && mixed.is_none()
                );
                assert!(
                    std::env::var_os("AIOS_CPU_EXPERT_MIB").is_none(),
                    "set either a slot count or an expert memory limit"
                );
                let requested = request.parse::<usize>().expect("expert slots");
                assert!((8..=144).contains(&requested));
                let available = crate::host::working_set::memory_status().unwrap().available;
                let budget = available.saturating_sub(7 << 30)
                    / (40 * (expert::GATE + expert::DOWN + 8192) as u64);
                eprintln!(
                    "requested_slots={requested} available_mib={} slot_budget={budget}",
                    available >> 20
                );
                assert!(
                    budget >= requested as u64,
                    "insufficient memory for requested CPU slots"
                );
                requested
            } else {
                cap
            };
            crate::host::adaptive::reset_projection_stats();
            let depth = std::env::var("AIOS_CPU_DRAFT_MAX")
                .map_or(4, |s| s.parse::<usize>().expect("draft depth"));
            assert!((1..=4).contains(&depth));
            let latency_ms = std::env::var("AIOS_CPU_LATENCY_MS")
                .map_or(240, |v| v.parse::<u64>().expect("latency ms"));
            let rolling = std::env::var("AIOS_CPU_ROLLING").as_deref() != Ok("0");
            let mut decoder = model::Decoder {
                #[cfg(target_feature = "avx512vnni")]
                dx: None,
                depth,
                budget: crate::host::scheduler::DepthBudget::new(latency_ms),
                rolling,
                allocation: (std::env::var("AIOS_CPU_REBALANCE").as_deref() == Ok("1")
                    && cap >= 8
                    && cap % 8 == 0)
                    .then(|| {
                        crate::host::reuse::Allocation::new(layout.layers, layout.experts, cap, 8)
                    }),
                draft_head: None,
                w: weights::Weights::load(root, dest, &index),
                pool: Pool::new(std::env::var("AIOS_Q4_THREADS").map_or(
                    if force_q4 {
                        if wave_width >= 8 {
                            16
                        } else if wave_width >= 4 {
                            12
                        } else {
                            8
                        }
                    } else {
                        8
                    },
                    |s| s.parse().unwrap(),
                ))
                .unwrap(),
                readers: expert::Readers::new(),
                cap,
                caches: std::array::from_fn(|_| Default::default()),
            };
            let joint_waves = waves
                && match std::env::var("AIOS_CPU_JOINT").as_deref() {
                    Ok("1") => true,
                    Ok("0") => false,
                    Err(_) => std::env::var_os("AIOS_Q4_MTP").is_some(),
                    Ok(other) => panic!("AIOS_CPU_JOINT must be 0 or 1, got {other}"),
                };
            let retain_corrections = joint_waves
                && residual_dir.is_some()
                && std::env::var("AIOS_CPU_CORRECTION_CACHE").as_deref() != Ok("0");
            let residual = residual_dir.as_ref().map(|dir| {
                channel::guided::residual::install(
                    &mut decoder.w,
                    root,
                    dest,
                    Path::new(dir),
                    retain_corrections,
                )
            });
            if std::env::var("AIOS_CPU_Q8_MMAP").as_deref() == Ok("1") {
                assert!(joint_waves && !force_q4, "Q8 mmap requires Q8 joint waves");
                decoder.w.map_main_experts();
            }
            let key = if force_q4 {
                "AIOS_Q4_DX12"
            } else {
                "AIOS_LAB_Q8_DX12"
            };
            let dx_mode = std::env::var(key).unwrap_or_else(|_| "off".into());
            if std::env::var("AIOS_LAB_Q8_DRAFT").as_deref() == Ok("1") {
                assert!(
                    joint_waves && !force_q4 && residual.is_none() && dx_mode == "head",
                    "GPU draft requires full Q8 and DX12 head"
                );
            }
            if std::env::var_os("AIOS_LAB_STAGE_CACHE").is_some()
                || std::env::var_os("AIOS_LAB_STAGE_TRACE").is_some()
            {
                assert!(std::env::var_os("AIOS_LAB_HOT_PROFILE").is_some()
                        && std::env::var("AIOS_LAB_HOT_K").as_deref() == Ok("42")
                        && cap == 96 && decoder.allocation.is_none()
                        && std::env::var("AIOS_LAB_LAYER_SLOTS").as_deref() != Ok("1")
                        && std::env::var("AIOS_LAB_Q8_LOOKAHEAD").unwrap_or_default().parse::<usize>().unwrap_or(0) == 0,
                        "stage cache requires fixed K42, 96 slots and no lookahead");
            }
            if std::env::var("AIOS_LAB_LAYER_SLOTS").as_deref() == Ok("1") {
                assert!(
                    std::env::var_os("AIOS_LAB_HOT_PROFILE").is_some()
                        && std::env::var("AIOS_LAB_HOT_K").as_deref() == Ok("42")
                        && cap == 96 && decoder.allocation.is_none(),
                    "layer slots require K42, 96 CPU slots and no other rebalancer"
                );
            }
            if std::env::var_os("AIOS_LAB_HOT_PROFILE").is_some() {
                assert!(joint_waves && !force_q4 && residual.is_none() && dx_mode == "head");
            }
            if !matches!(dx_mode.as_str(), "0" | "off") {
                assert!(
                    joint_waves && cfg!(target_feature = "avx512vnni"),
                    "DX12 requires native VNNI and joint waves"
                );
                if force_q4 {
                    assert!(
                        q8::q4_stripe16_enabled()
                            && decoder.w.mapped_experts()
                            && residual.is_none(),
                        "DX12 Q4 requires Stripe16, mmap, no residual"
                    );
                } else {
                    assert!(
                        dx_mode == "head" && q8::vnni_mode() == q8::VnniMode::Q16,
                        "Q8 DX12 requires head mode and Q16 activations"
                    );
                }
                #[cfg(target_feature = "avx512vnni")]
                {
                    decoder.dx = Some(dx12::Engine::new(&decoder.w, &dx_mode));
                }
            }
            if waves {
                let joint = joint_waves;
                if joint {
                    decoder.w.load_mtp(
                        root,
                        Path::new(
                            &std::env::var_os("AIOS_Q4_MTP")
                                .expect("joint waves require AIOS_Q4_MTP"),
                        ),
                    );
                    decoder.draft_head = if q8::q4_stripe16_enabled() {
                        None
                    } else if force_q4 {
                        crate::host::q8_packed::PackedHead::pack_q4(
                            &decoder.w.matrices["lm_head.weight"],
                            layout.hidden,
                            &[0..16384, 95000..119576],
                        )
                    } else {
                        crate::host::q8_packed::PackedHead::pack(
                            &decoder.w.matrices["lm_head.weight"],
                            layout.hidden,
                            &[0..16384, 95000..119576],
                        )
                    };
                    #[cfg(target_feature = "avx512vnni")]
                    if decoder.dx.as_ref().is_some_and(|dx| dx.gpu_draft) {
                        let head = decoder.draft_head.as_ref().expect("GPU draft requires PackedHead");
                        assert!((0..head.rows()).map(|i| head.id(i)).eq((0..16384).chain(95000..119576)));
                    }
                }
                waves::run(
                    &mut decoder,
                    wave_width,
                    residual.as_deref(),
                    joint,
                    retain_corrections,
                    start,
                );
                if let Some(path) = std::env::var_os("AIOS_LAB_ROUTES_OUT") {
                    let mut f = File::create_new(path).expect("new route profile path");
                    let counts = COUNTS.get().expect("empty calibration").lock().unwrap();
                    for row in counts.iter() {
                        writeln!(
                            f,
                            "{}",
                            row.iter().map(u64::to_string).collect::<Vec<_>>().join(" ")
                        )
                        .unwrap();
                    }
                }
                return;
            }
            let channel_counts = mixed.as_ref().map(|dir| {
                channel::guided::install(
                    &mut decoder.w,
                    root,
                    dest,
                    Path::new(dir),
                    mode == "guided",
                )
            });
            if let Some(path) = column_dir {
                columns::install(&mut decoder.w, dest, Path::new(&path), hybrid);
                if hybrid {
                    decoder.readers.tuner =
                        Some(layout::LayoutTuner::new(layout.layers, layout.experts, 5));
                }
            }
            let mut trainer = (args[1] == "fit-guide").then(|| {
                Trainer::new(binding(root, dest), layout.guide_width(), layout.vocabulary)
            });
            let use_mtp = args[1] == "decode" && std::env::var_os("AIOS_Q4_MTP").is_some();
            let guide = std::env::var_os("AIOS_CPU_GUIDE")
                .filter(|_| args[1] == "decode")
                .map(|p| {
                    Guide::load(
                        Path::new(&p),
                        binding(root, dest),
                        layout.guide_width(),
                        layout.vocabulary,
                    )
                    .expect("load model-specific guide")
                });
            let guide_classes = guide.as_ref().map_or(0, |g| g.classes());
            let auto = crate::host::scheduler::enabled() && args[1] == "decode";
            let adaptive = !auto && std::env::var("AIOS_CPU_ADAPT").as_deref() == Ok("1");
            let precision = std::env::var("AIOS_CPU_KV")
                .unwrap_or_else(|_| "fp32".into())
                .parse::<Precision>()
                .expect("KV precision");
            // Only the application-owned chat header can seed a shared snapshot.
            let mut prefix = std::env::var("AIOS_CPU_PREFIX")
                .ok()
                .filter(|_| args[1] == "decode")
                .map(|s| {
                    Prefix::<([model::State; 40], Option<model::State>)>::new(
                        s.split(',').map(|x| x.parse::<usize>().unwrap()).collect(),
                        usize::from(use_mtp),
                    )
                });
            let mut draft_cache = model::Cache::default();
            if use_mtp {
                decoder
                    .w
                    .load_mtp(root, Path::new(&std::env::var_os("AIOS_Q4_MTP").unwrap()));
            }
            if use_mtp
                && (force_q4 || auto || std::env::var("AIOS_CPU_PACK_DRAFT").as_deref() == Ok("1"))
            {
                decoder.draft_head = if q8::q4_stripe16_enabled() {
                    None
                } else if force_q4 {
                    crate::host::q8_packed::PackedHead::pack_q4(
                        &decoder.w.matrices["lm_head.weight"],
                        layout.hidden,
                        &[0..16384, 95000..119576],
                    )
                } else {
                    crate::host::q8_packed::PackedHead::pack(
                        &decoder.w.matrices["lm_head.weight"],
                        layout.hidden,
                        &[0..16384, 95000..119576],
                    )
                };
            }
            let vnni_rows = decoder.draft_head.as_ref().map_or(0, |p| p.rows());
            let mut review = crate::host::scheduler::ChainReview::default();
            let target = std::time::Duration::from_millis(latency_ms);
            let fast = auto && use_mtp && depth > 1;
            let mut scheduler = (auto && (use_mtp || guide.is_some())).then(|| {
                crate::host::scheduler::Scheduler::new(spec::Mode::available(
                    use_mtp,
                    guide.is_some(),
                    vnni_rows > 0,
                    cap,
                ))
            });
            if let Some(s) = &mut scheduler {
                let mut key = Sha256::new();
                key.update(binding(root, dest));
                if let Some(dir) = &residual_dir {
                    key.update(include_bytes!("channel/guided/residual.rs"));
                    key.update(fs::read(Path::new(dir).join("hashes.tsv")).unwrap());
                }
                if let Some(dir) = &mixed {
                    key.update(mode);
                    key.update(include_bytes!("channel/guided.rs"));
                    key.update(fs::read(Path::new(dir).join("hashes.tsv")).unwrap());
                }
                if columns {
                    key.update(include_bytes!("columns.rs"));
                    if hybrid {
                        key.update(include_bytes!("layout.rs"));
                    }
                }
                if let Some(g) = &guide {
                    key.update(g.policy_id());
                }
                if let Some(path) = std::env::var_os("AIOS_Q4_MTP") {
                    key.update(fs::read(Path::new(&path).join("hashes.tsv")).unwrap());
                }
                s.bind(
                    key.finalize().into(),
                    &format!(
                        "qwen4:{root:?}:{dest:?}:{precision:?}:{cap}:{depth}:{rolling}:{latency_ms}:{}:{}",
                        decoder.pool.threads(),
                        decoder.pool.dispatch_threads(1)
                    ),
                );
                s.set_latency_target(target);
            }
            let mut packed = if auto {
                decoder.draft_head.take()
            } else {
                None
            };
            println!(
                "loaded_ms={:.3} cap={cap} threads={} direct={} wide={} mtp={use_mtp} guide_classes={guide_classes} vnni_rows={vnni_rows} adaptive={adaptive} kv={precision:?} prefix={} auto={} depth={depth} rolling={rolling} latency_ms={latency_ms} fast={fast} columns={columns} hybrid={hybrid} channel_mode={mode} expert_bytes={} history={} cursor={} initial={:?} block={} passes={} hold={}",
                start.elapsed().as_secs_f64() * 1000.,
                decoder.pool.threads(),
                std::env::var_os("AIOS_Q4_BUFFERED").is_none(),
                cfg!(target_feature = "avx512f"),
                prefix.is_some(),
                scheduler.is_some(),
                layout.expert_bytes,
                scheduler.as_ref().is_some_and(|s| s.restored()),
                scheduler.as_ref().map_or(0, |s| s.cursor()),
                scheduler.as_ref().map_or(spec::Mode::Fixed, |s| s.winner()),
                crate::host::scheduler::BLOCK,
                crate::host::scheduler::PASSES,
                crate::host::scheduler::HOLD
            );
            for line in std::io::stdin().lines() {
                let line = line.unwrap();
                let mut fields = line.split_whitespace();
                let id = fields.next().unwrap();
                let limit: usize = fields.next().unwrap().parse().unwrap();
                let mut ids: Vec<usize> = fields.map(|v| v.parse().unwrap()).collect();
                if args[1] == "replay" {
                    if args[5] == "mtp" {
                        decoder.w.load_mtp(root, Path::new(&args[6]));
                        draft_trace(&mut decoder, &ids, limit);
                    } else {
                        replay(&mut decoder, &ids, limit, args[5].parse().unwrap());
                    }
                    continue;
                }
                assert!(
                    !ids.is_empty()
                        && ids.iter().all(|&x| x < 248320)
                        && limit > 0
                        && limit <= 2048
                        && ids.len() + limit <= 2048,
                    "prompt + output limit must fit in 2048 tokens"
                );
                if let Some(t) = trainer.as_mut() {
                    train(&mut decoder, t, &mut ids, limit, id);
                    continue;
                }
                println!("request={id} limit={limit} ids={ids:?}");
                let mut state: [model::State; 40] =
                    std::array::from_fn(|_| model::State::new(precision));
                let n = ids.len();
                let t = Instant::now();
                let mut first = None;
                let mut count = 0;
                let mut spec = (use_mtp || guide.is_some())
                    .then(|| spec::Session::new(use_mtp, guide.as_ref(), adaptive, state.len()));
                let mut pos = 0;
                if let Some((skip, (saved, mtp))) = prefix.as_ref().and_then(|p| p.restore(&ids)) {
                    state = saved;
                    if let (Some(s), Some(m)) = (spec.as_mut(), mtp) {
                        s.mtp = m;
                    }
                    for i in 0..skip {
                        println!("pos={i} ms=0 cached=1 next=0");
                    }
                    pos = skip;
                }
                while pos < n + limit - 1 {
                    decoder.readers.row_reads = 0;
                    decoder.readers.column_reads = 0;
                    let mut stats = model::Stats::default();
                    let before = Instant::now();
                    let measured = pos >= n && ids.len() + 1 < n + limit;
                    let probing =
                        usize::from(measured && scheduler.as_ref().is_some_and(|s| s.probing()));
                    let policy = if measured {
                        scheduler
                            .as_ref()
                            .map(|s| s.current())
                            .unwrap_or(spec::Mode::Fixed)
                    } else {
                        spec::Mode::Fixed
                    };
                    let chain = matches!(policy, spec::Mode::Chain | spec::Mode::Combined);
                    if probing != 0 {
                        review = Default::default();
                    }
                    let tracking = fast
                        && probing == 0
                        && !matches!(policy, spec::Mode::Fixed | spec::Mode::Plain);
                    let extend = if tracking {
                        review.enabled(chain)
                    } else {
                        chain
                    };
                    let mut shift = 0i8;
                    if matches!(policy, spec::Mode::Packed | spec::Mode::Combined) {
                        std::mem::swap(&mut decoder.draft_head, &mut packed);
                    }
                    let emitted = if let Some(session) = spec.as_mut() {
                        session.step(
                            &mut decoder,
                            &mut state,
                            &mut draft_cache,
                            &mut ids,
                            pos,
                            n,
                            limit,
                            &mut stats,
                            policy,
                            extend,
                        )
                    } else {
                        vec![decoder.step(&mut state, &ids[..=pos], pos + 1 >= n, &mut stats)]
                    };
                    if decoder.draft_head.is_some() && auto {
                        std::mem::swap(&mut decoder.draft_head, &mut packed);
                    }
                    let next = emitted[0];
                    if measured && let Some(s) = scheduler.as_mut() {
                        let elapsed = before.elapsed();
                        decoder
                            .budget
                            .observe(stats.attempted, stats.accepted, elapsed);
                        if tracking {
                            review.observe(chain, stats.attempted, stats.accepted, elapsed, target);
                            shift = i8::from(review.enabled(chain)) - i8::from(extend);
                        }
                        s.observe(elapsed, emitted.len());
                    }
                    if pos + 1 < n
                        && let Some(p) = prefix.as_mut()
                    {
                        p.capture(&ids, pos + 1, || {
                            (
                                state.clone(),
                                spec.as_ref().filter(|_| use_mtp).map(|s| s.mtp.clone()),
                            )
                        });
                    }
                    let elapsed = t.elapsed().as_secs_f64();
                    let dt = before.elapsed().as_secs_f64();
                    if pos >= n
                        && let Some(budget) = spec.as_mut().and_then(|s| s.budget.as_mut())
                    {
                        budget.observe(
                            (stats.attempted != 0).then_some(stats.accepted != 0),
                            dt * 1e6,
                        );
                    }
                    println!(
                        "pos={pos} ms={:.3} misses={} moe_ms={:.3} slow_reads_ms={:.3} head_ms={:.3} wait_ms={:.3} dispatch_ms={:.3} predict_ms={:.3} guesses={} correct={} draft_ms={:.3} attempted={} accepted={} guide_hit={} guide_used={} guide_correct={} policy={policy:?} shared={} lookahead={} probing={probing} depth_stop={} late_stop={} shared_later={} extend={} shift={shift} row_reads={} col_reads={} row_calls={} col_calls={} next={next}",
                        dt * 1000.,
                        stats.misses,
                        stats.moe_ms,
                        stats.io_ms,
                        stats.head_ms,
                        stats.wait_ms,
                        stats.dispatch_ms,
                        stats.predict_ms,
                        stats.guesses,
                        stats.correct,
                        stats.draft_ms,
                        stats.attempted,
                        stats.accepted,
                        stats.guide_hit,
                        stats.guide_used,
                        stats.guide_correct,
                        stats.shared,
                        stats.rolling_reads,
                        stats.depth_stop,
                        stats.late_stop,
                        stats.shared_later,
                        usize::from(extend),
                        decoder.readers.row_reads,
                        decoder.readers.column_reads,
                        stats.row_calls,
                        stats.column_calls
                    );
                    if pos + 1 >= n {
                        first.get_or_insert(elapsed);
                        count += 1;
                        ids.push(next);
                        for &extra in &emitted[1..] {
                            count += 1;
                            pos += 1;
                            ids.push(extra);
                            println!("pos={pos} ms=0 bonus=1 next={extra}");
                        }
                        if matches!(ids.last(), Some(248044 | 248046)) {
                            break;
                        }
                    }
                    pos += 1;
                }
                let total = t.elapsed().as_secs_f64();
                let ttft = first.unwrap();
                resources();
                let (tune_keys, tune_commits, tune_alternate) =
                    crate::host::adaptive::projection_stats();
                println!(
                    "tuner_keys={tune_keys} tuner_decisions={tune_commits} tuner_alternate={tune_alternate} moved_slots={}",
                    decoder.allocation.as_ref().map_or(0, |v| v.moved())
                );
                if let Some(s) = &mut scheduler {
                    if let Err(err) = s.checkpoint() {
                        eprintln!("CPU history write failed: {err}");
                    }
                    println!(
                        "tuner_keys={tune_keys} winner={:?} epochs={} changes={}",
                        s.winner(),
                        s.epochs(),
                        s.changes()
                    );
                }
                if let Some(c) = &residual {
                    c.log();
                }
                if let Some(counts) = &channel_counts {
                    let [lo, hi] = counts.take();
                    println!("switch_q4={lo} switch_q8={hi}");
                }
                let stop = if matches!(ids.last(), Some(248044 | 248046)) {
                    "eos"
                } else {
                    "limit"
                };
                println!(
                    "done={id} input={n} output={count} stop={stop} ttft={ttft:.6} total={total:.6} decode_tps={:.4} tokens={:?}",
                    (count - 1) as f64 / (total - ttft),
                    &ids[n..]
                );
            }
            if let Some(t) = trainer {
                let guide = t.finish();
                guide.save(Path::new(&args[5])).unwrap();
                println!(
                    "guide_classes={} guide_bytes={}",
                    guide.classes(),
                    fs::metadata(&args[5]).unwrap().len()
                );
            }
        }
        _ => panic!("invalid command"),
    }
    eprintln!("elapsed={:.3}s", start.elapsed().as_secs_f64());
}

// PROCESS_MEMORY_COUNTERS, followed by per-process kernel and user CPU times.
fn resources() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(h: isize, buf: *mut u32, size: u32) -> i32;
        fn GetProcessTimes(h: isize, c: *mut u64, e: *mut u64, k: *mut u64, u: *mut u64) -> i32;
    }
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak: usize,
        current: usize,
        other: [usize; 6],
    }
    let mut m = Counters::default();
    let size = std::mem::size_of::<Counters>() as u32;
    let (mut c, mut e, mut k, mut u) = (0, 0, 0, 0);
    // The pseudo handle is valid for this process. FILETIME has two DWORDs.
    unsafe {
        let process = GetCurrentProcess();
        if K32GetProcessMemoryInfo(process, (&raw mut m).cast(), size) != 0
            && GetProcessTimes(process, &mut c, &mut e, &mut k, &mut u) != 0
        {
            println!(
                "peak_bytes={} rss_bytes={} faults={} cpu_ms={}",
                m.peak,
                m.current,
                m.faults,
                (k + u) / 10000
            );
        }
    }
}
// Teacher-forced trace only. No speculative outputs enter the decode path.
fn replay(decoder: &mut model::Decoder, ids: &[usize], n: usize, width: usize) {
    assert!(
        matches!(width, 1 | 2)
            && n > 0
            && ids.len() >= n + 3
            && ids.len() <= 2048
            && ids.iter().all(|&i| i < 248320)
    );
    let mut state: [model::State; 40] = std::array::from_fn(|_| Default::default());
    for i in 0..n {
        let next = decoder.step(
            &mut state,
            &ids[..=i],
            i + 1 == n,
            &mut model::Stats::default(),
        );
        if i + 1 == n {
            assert_eq!(next, ids[n]);
        }
    }
    let mut elapsed = 0.;
    let mut pairs = 0;
    for i in (n..ids.len() - 1).step_by(2) {
        let mut stats = model::Stats::default();
        let t = Instant::now();
        if i + 2 == ids.len() {
            let last = decoder.step(&mut state, &ids[..=i], true, &mut stats);
            assert_eq!(last, ids[i + 1]);
            println!("tail={last} ms={:.3}", t.elapsed().as_secs_f64() * 1000.);
            break;
        }
        let input = [&ids[..=i], &ids[..=i + 1]];
        let out = if width == 2 {
            decoder.positions(&mut state, input, true, &mut stats)
        } else {
            input.map(|seq| decoder.step(&mut state, seq, true, &mut stats))
        };
        let dt = t.elapsed().as_secs_f64() * 1000.;
        assert_eq!(out, ids[i + 1..=i + 2], "position {i}");
        println!(
            "pos={i} ms={dt:.3} moe_ms={:.3} head_ms={:.3} wait_ms={:.3} predict_ms={:.3} misses={} guesses={} correct={} ids={out:?}",
            stats.moe_ms,
            stats.head_ms,
            stats.wait_ms,
            stats.predict_ms,
            stats.misses,
            stats.guesses,
            stats.correct
        );
        elapsed += dt;
        pairs += 1;
    }
    resources();
    println!(
        "replay_width={width} matched={} pairs={pairs} mean_pair_ms={:.3}",
        ids.len() - n,
        elapsed / pairs as f64
    );
}
fn draft_trace(decoder: &mut model::Decoder, ids: &[usize], n: usize) {
    assert!(n > 0 && ids.len() >= n + 3 && ids.len() <= 2048 && ids.iter().all(|&i| i < 248320));
    let mut states: [model::State; 40] = std::array::from_fn(|_| Default::default());
    let mut mtp = model::State::default();
    let mut cache = model::Cache::default();
    let mut matches = 0;
    let mut ms = 0.;
    for i in 0..ids.len() - 2 {
        let score = i + 1 >= n;
        let ([next], [x]) = decoder.forward(
            &mut states,
            [&ids[..=i]],
            score,
            &mut model::Stats::default(),
            None,
        );
        if score {
            assert_eq!(next, ids[i + 1]);
        }
        let mut stats = model::Stats::default();
        let t = Instant::now();
        if let Some((draft, margin, _)) = decoder.draft(
            &mut mtp,
            &mut cache,
            &x,
            ids[i + 1],
            score,
            false,
            &mut stats,
        ) {
            let dt = t.elapsed().as_secs_f64() * 1000.;
            let want = ids[i + 2];
            ms += dt;
            matches += usize::from(draft == want);
            println!(
                "pos={i} ms={dt:.3} head_ms={:.3} misses={} draft={draft} expected={want} margin={margin:.4}",
                stats.head_ms, stats.misses
            );
        }
    }
    resources();
    let count = ids.len() - n - 1;
    println!(
        "positions={count} matches={matches} mean_draft_ms={:.3}",
        ms / count as f64
    );
}
fn binding(root: &Path, cache: &Path) -> [u8; 32] {
    guide::fingerprint(
        &[
            &root.join("config.json"),
            &root.join("tiktoken.model"),
            &root.join("tokenizer_config.json"),
            &cache.join("hashes.tsv"),
        ],
        b"qwen4-text/q8_0/pre-mixer/shift1",
    )
    .unwrap()
}
fn train(d: &mut model::Decoder, t: &mut Trainer, ids: &mut Vec<usize>, limit: usize, id: &str) {
    let n = ids.len();
    let mut states: [model::State; 40] = std::array::from_fn(|_| Default::default());
    let mut last: Option<(Vec<f32>, usize)> = None;
    for i in 0..n + limit - 1 {
        let score = i + 1 >= n;
        let ([token], [x]) = d.forward(
            &mut states,
            [&ids[..=i]],
            score,
            &mut model::Stats::default(),
            None,
        );
        if !score {
            continue;
        }
        if matches!(token, 248044 | 248046) {
            break;
        }
        if let Some((prior, prev)) = last.take() {
            t.observe(&prior, prev, token);
        }
        last = Some((x, token));
        ids.push(token);
    }
    println!(
        "calibration={id} input={n} generated={} examples={}",
        ids.len() - n,
        (ids.len() - n).saturating_sub(1)
    );
}

static COUNTS: std::sync::OnceLock<std::sync::Mutex<Vec<[u64; 256]>>> = std::sync::OnceLock::new();
fn observe_routes(layer: usize, routes: &[Vec<usize>]) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ENABLED.get_or_init(|| std::env::var_os("AIOS_LAB_ROUTES_OUT").is_some()) {
        let mut counts = COUNTS
            .get_or_init(|| std::sync::Mutex::new(vec![[0; 256]; 40]))
            .lock()
            .unwrap();
        for &id in routes.iter().flatten() {
            counts[layer][id] += 1;
        }
    }
}
