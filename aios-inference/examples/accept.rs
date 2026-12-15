use aios_inference::{
    ServerEngine,
    host::{Policy, Runtime},
    service::{Admission, Service},
};
use std::{path::Path, time::Instant};
fn run(
    engine: &mut ServerEngine,
    data: &[u8],
    rt: &mut Runtime,
    text: &str,
    n: usize,
    speculative: bool,
) -> (Vec<u32>, usize) {
    let mut s = Service::new(engine, data);
    s.speculative = speculative;
    let mut out = Vec::new();
    s.submit(7, 1, text.as_bytes(), n).unwrap();
    let t = Instant::now();
    while s.step(rt, |e| out.extend(e.token)) {}
    println!(
        "case spec={speculative} count={} seconds={:.4} {:?}",
        out.len(),
        t.elapsed().as_secs_f64(),
        s.stats
    );
    (out, s.stats.accepted)
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let mode = &args[2];
    let (policy, vram, ram) = match mode.as_str() {
        "tensor" | "tensor-check" | "tensor-stress" => (Policy::Tensor, 3072, 0),
        "packed" | "packed-check" | "stress" => (Policy::Packed, 4096, 0),
        "resident" | "resident-check" => (Policy::Resident, 4096, 0),
        "cpu" => (Policy::Cpu, 0, 3000),
        "tier" => (Policy::Auto, 1536, 384),
        "gpu" => (Policy::Gpu, 3000, 512),
        "auto" | "check" => (Policy::Auto, 3000, 512),
        _ => panic!(
            "expected tensor, tensor-check, tensor-stress, cpu, gpu, resident, packed, tier, auto, stress, check, packed-check or resident-check"
        ),
    };
    let (model, mut rt) = if let Some(name) = args.get(4) {
        assert!(
            matches!(policy, Policy::Tensor),
            "KV format requires tensor mode"
        );
        let kv = name
            .parse::<aios_inference::precision::PrecisionPlan>()
            .unwrap();
        let pair = Runtime::open_tensor_with_precision(
            Path::new(&args[1]),
            aios_inference::MAX_CONCURRENT,
            if kv.has_override() { 6144 } else { vram },
            kv,
        )
        .unwrap();
        println!("plan={kv:?} kv_bytes={}", pair.1.resident_kv_bytes());
        pair
    } else {
        Runtime::open(Path::new(&args[1]), policy, vram, ram, 3).unwrap()
    };
    if mode != "cpu" {
        assert!(rt.has_cuda(), "CUDA unavailable; omit GPU result");
    }
    let data = model.bytes();
    let mut engine = aios_inference::host::server_state();
    if mode.ends_with("stress") {
        let dir = Path::new(&args[3]);
        let reference: Vec<Vec<u32>> = (0..8)
            .map(|i| {
                let line =
                    std::fs::read_to_string(dir.join(format!("llama-8-1-{i}.json"))).unwrap();
                line.split_once('[')
                    .unwrap()
                    .1
                    .split_once(']')
                    .unwrap()
                    .0
                    .split(',')
                    .map(|x| x.parse().unwrap())
                    .collect()
            })
            .collect();
        let mut s = Service::new(&mut engine, data);
        const TOTAL: usize = 128;
        let mut outputs = vec![Vec::new(); TOTAL];
        let (mut sent, mut done, mut active, mut full_steps) = (0, 0, 0, 0);
        let mut starts = [0u128; TOTAL];
        let mut first = [0u128; TOTAL];
        let mut last = [0u128; TOTAL];
        let mut complete = [false; TOTAL];
        let limit = |i: usize| 16 * (1 + (i + i / 8) % 4);
        let t = Instant::now();
        while done < TOTAL {
            while active < 8 && sent < TOTAL {
                let text = format!(
                    "Write the integers from {} to 100, separated by commas.",
                    1 + sent % 8
                );
                starts[sent] = t.elapsed().as_micros();
                s.submit(500 + sent as u64, sent as u64, text.as_bytes(), limit(sent))
                    .unwrap();
                sent += 1;
                active += 1;
            }
            if active == 8 {
                full_steps += 1
            }
            assert!(s.step(&mut rt, |e| {
                let i = e.id as usize;
                assert!(i < sent && !complete[i]);
                let dt = t.elapsed().as_micros() - starts[i];
                if outputs[i].is_empty() {
                    first[i] = dt;
                }
                outputs[i].extend(e.token);
                if e.done {
                    complete[i] = true;
                    done += 1;
                    active -= 1;
                    last[i] = dt;
                    assert_eq!(&outputs[i], &reference[i % 8][..limit(i)], "request {i}");
                }
            }));
        }
        let secs = t.elapsed().as_secs_f64();
        assert_eq!((s.stats.peak, s.stats.shared_tokens, active), (8, 0, 0));
        assert!(s.stats.mixed > 0);
        if mode == "tensor-stress" {
            assert_eq!(
                s.stats.steps, s.stats.forwards,
                "mixed batches launched extra model passes"
            );
        }
        let count = outputs.iter().map(Vec::len).sum::<usize>();
        first.sort_unstable();
        last.sort_unstable();
        println!(
            "PASS rolling requests={done} exact={done} full_steps={full_steps} tokens={count} seconds={secs:.3} tps={:.2} ttft_us_p50_p95_p99={:?} e2e_us_p50_p95_p99={:?} {:?}",
            count as f64 / secs,
            [first[63], first[121], first[126]],
            [last[63], last[121], last[126]],
            s.stats
        );
        rt.report();
        return;
    }
    if mode == "tier" || mode == "cpu" {
        let (ids, _) = run(
            &mut engine,
            data,
            &mut rt,
            "只回答数字，23乘以7等于几？",
            4,
            false,
        );
        assert_eq!(ids, [16, 21, 16]);
        rt.report();
        if mode == "tier" {
            assert!(rt.stats.gpu_bytes > 0 && rt.stats.gpu_bytes <= vram << 20);
            assert!(rt.stats.ram_bytes > 0 && rt.stats.ram_bytes <= ram << 20);
            assert!(rt.stats.file_bytes > 0 && rt.ready_reads() > 0 && rt.stats.staged > 0);
        }
        return;
    }
    if mode.ends_with("check") {
        let text = "Repeat exactly: red blue green red blue green red blue green red blue green red blue green";
        let (plain, _) = run(&mut engine, data, &mut rt, text, 36, false);
        let (spec, hits) = run(&mut engine, data, &mut rt, text, 36, true);
        assert_eq!(plain, spec);
        assert!(hits > 0, "draft never accepted");
        let q = "只回答数字，23乘以7等于几？".as_bytes();
        let mut s = Service::new(&mut engine, data);
        s.submit(7, 0, q, 4).unwrap();
        assert_eq!(s.submit(7, 0, q, 4), Err(Admission::Duplicate));
        let mut result: [Vec<u32>; 5] = Default::default();
        let mut receive =
            |e: aios_inference::service::Output| result[e.id as usize].extend(e.token);
        assert!(s.step(&mut rt, &mut receive));
        s.submit(7, 1, q, 4).unwrap();
        let hit = s.stats.shared_tokens;
        assert!(hit >= 8);
        s.submit(8, 2, q, 4).unwrap();
        assert_eq!(hit, s.stats.shared_tokens);
        s.submit(8, 3, q, 4).unwrap();
        assert!(!s.cancel(7, 3));
        assert!(s.cancel(8, 3));
        while s.step(&mut rt, &mut receive) {}
        for ids in &result[..3] {
            assert_eq!(ids, &[16, 21, 16]);
        }
        assert!(result[3].is_empty() && s.stats.peak == 3 && s.stats.mixed > 0);
        if mode == "tensor-check" {
            assert_eq!(
                s.stats.steps, s.stats.forwards,
                "mixed batches launched extra model passes"
            );
        }
        println!(
            "PASS admission, cancellation, sharing, mixed prefill/decode {:?}",
            s.stats
        );
        let mut s = Service::new(&mut engine, data);
        let mut reference = Vec::new();
        for (id, (ws, start)) in [(1, 1), (1, 1), (1, 2), (2, 1)].into_iter().enumerate() {
            let q = format!("Write the integers from {start} to 100, separated by commas.");
            let mut ids = Vec::new();
            let before = s.stats.shared_tokens;
            let clock = Instant::now();
            let mut first = None;
            s.submit(ws, id as u64, q.as_bytes(), 8).unwrap();
            while s.step(&mut rt, |e| {
                if e.token.is_some() {
                    first.get_or_insert_with(|| clock.elapsed().as_micros());
                }
                ids.extend(e.token);
            }) {}
            let hit = s.stats.shared_tokens - before;
            assert_eq!(ids.len(), 8);
            if id == 0 {
                reference = ids.clone()
            }
            if start == 1 {
                assert_eq!(ids, reference)
            }
            if id == 2 {
                assert!(hit > 0 && hit < 24)
            } else {
                assert_eq!(hit, if id == 1 { 24 } else { 0 })
            }
            println!(
                "cache id={id} reused={hit} ttft_us={} e2e_us={}",
                first.unwrap(),
                clock.elapsed().as_micros()
            );
        }
        assert_eq!(
            (
                s.stats.requests,
                s.stats.input_tokens,
                s.stats.prefix_hits,
                s.stats.full_hits
            ),
            (4, 96, 2, 1)
        );
        println!("PASS cache {:?}", s.stats);
        let mut s = Service::new(&mut engine, data);
        for id in 0..8 {
            s.submit(100 + id, id, q, 4).unwrap()
        }
        assert_eq!(s.submit(108, 8, q, 4), Err(Admission::Busy));
        let mut got: [Vec<u32>; 9] = Default::default();
        let mut rx = |e: aios_inference::service::Output| got[e.id as usize].extend(e.token);
        assert!(s.step(&mut rt, &mut rx));
        assert!(!s.cancel(100, 7));
        assert!(s.cancel(107, 7));
        s.submit(108, 8, q, 4).unwrap();
        while s.step(&mut rt, &mut rx) {}
        for (i, ids) in got.iter().enumerate() {
            if i == 7 {
                assert_eq!(
                    ids.as_slice(),
                    if mode == "tensor-check" {
                        &[16u32][..]
                    } else {
                        &[][..]
                    }
                )
            } else {
                assert_eq!(ids, &[16, 21, 16])
            }
        }
        assert_eq!(s.stats.peak, 8);
        println!(
            "PASS 8 active workspaces, 9th busy then admitted on release {:?}",
            s.stats
        );
    } else {
        let dir = Path::new(&args[3]);
        for n in [1usize, 2, 4, 8] {
            for trial in 0..4 {
                let limit = if trial == 0 { 8 } else { 64 };
                let mut s = Service::new(&mut engine, data);
                let mut outputs = vec![Vec::new(); n];
                let mut first = 0.;
                let mut stamps = vec![Vec::new(); n];
                let t = Instant::now();
                for i in 0..n {
                    let q = format!(
                        "Write the integers from {} to 100, separated by commas.",
                        i + 1
                    );
                    s.submit(7, i as u64, q.as_bytes(), limit).unwrap();
                }
                while s.step(&mut rt, |e| {
                    if first == 0. {
                        first = t.elapsed().as_secs_f64();
                    }
                    outputs[e.id as usize].extend(e.token);
                    if e.token.is_some() {
                        stamps[e.id as usize].push(t.elapsed().as_micros());
                    }
                }) {}
                let sec = t.elapsed().as_secs_f64();
                if mode == "tensor" {
                    assert_eq!(s.stats.template_saved, 3 * (n - 1));
                    assert_eq!(s.stats.first_positions + s.stats.template_saved, 24 * n);
                    assert!(s.stats.steps <= limit);
                }
                assert_eq!(
                    (s.stats.peak, s.stats.shared_tokens, s.stats.input_tokens),
                    (n, 0, 24 * n)
                );
                let mut equal = true;
                for (i, ids) in outputs.iter().enumerate() {
                    assert_eq!(ids.len(), limit);
                    if trial > 0 {
                        let log = std::fs::read_to_string(
                            dir.join(format!("llama-{n}-{trial}-{i}.json")),
                        )
                        .unwrap();
                        let expected = log
                            .split_once("\"tokens\":[")
                            .unwrap()
                            .1
                            .split_once(']')
                            .unwrap()
                            .0;
                        let actual = ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
                        if actual != expected {
                            equal = false;
                            println!("different output {i}: {actual}");
                        }
                    }
                }
                println!(
                    "trial={trial} n={n} seconds={sec:.6} tps={:.4} first={first:.4} exact={equal} {:?}",
                    (n * limit) as f64 / sec,
                    s.stats
                );
                if trial > 0 {
                    assert!(equal, "non-identical outputs cannot qualify");
                    for (i, series) in stamps.iter().enumerate() {
                        println!("timing {trial} {n} {i} {series:?}");
                    }
                }
            }
        }
    }
    rt.report();
}
