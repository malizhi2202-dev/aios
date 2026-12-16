//! The full-vocabulary readback only exists in this diagnostic.
use crate::host::{Policy, Runtime, server_state};
use crate::service::Service;
use std::{fs, path::PathBuf};
include!("../../examples/questions.inc");

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn packed_template_handles_full_first_pass_cancel_and_reuse() {
    use crate::host::tensor_state;
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Packed, 4096, 3072, 3).unwrap();
    let mut state = tensor_state();
    assert!(Service::<0>::new_tensor(&mut state, m.bytes(), &rt).is_none());
    let mut gold = [const { Vec::new() }; 8];
    for (i, prompt) in PROMPTS.iter().enumerate() {
        let mut s = Service::<0>::new_device(&mut state, m.bytes(), &rt).unwrap();
        s.submit(1, 0, prompt.as_bytes(), 12).unwrap();
        while s.step(&mut rt, |e| gold[i].extend(e.token)) {}
    }
    let mut s = Service::<0>::new_device(&mut state, m.bytes(), &rt).unwrap();
    let mut rows = [const { Vec::new() }; 11];
    for (i, prompt) in PROMPTS.iter().enumerate() {
        s.submit(i as u64 + 1, i as u64, prompt.as_bytes(), 12).unwrap();
    }
    assert!(s.step(&mut rt, |_| panic!("unexpected output on first pass")));
    assert_eq!((s.stats.first_positions, s.stats.template_saved), (8, 21));
    assert!(!s.cancel(1, 7));
    assert!(s.cancel(8, 7));
    s.submit(9, 8, PROMPTS[7].as_bytes(), 12).unwrap();
    while s.step(&mut rt, |e| rows[e.id as usize].extend(e.token)) {}
    assert_eq!(rows[..7], gold[..7]);
    assert!(rows[7].is_empty());
    assert_eq!(rows[8], gold[7]);
    assert_eq!(s.stats.shared_tokens, 0);
    // Only workspace 1 may find its own prompt. The public header is
    // available to both requests after the service has been idle.
    for (id, ws) in [(9, 1), (10, 10)] {
        s.submit(ws, id, PROMPTS[0].as_bytes(), 12).unwrap();
    }
    while s.step(&mut rt, |e| rows[e.id as usize].extend(e.token)) {}
    assert_eq!((s.stats.prefix_hits, s.stats.full_hits), (1, 1));
    assert_eq!((s.stats.shared_tokens, s.stats.template_saved), (16, 27));
    assert_eq!(rows[9], gold[0]);
    assert_eq!(rows[10], gold[0]);
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn fixed_template_preserves_private_pages_across_cancel_and_refill() {
    use crate::{host::tensor_state, service::TensorService};
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open_tensor(&path, 8, 3072).unwrap();
    let mut state = tensor_state();
    let mut gold = Vec::new();
    for prompt in &PROMPTS[..3] {
        let mut s = TensorService::new_tensor(&mut state, m.bytes(), &rt).unwrap();
        s.submit(1, 1, prompt.as_bytes(), 12).unwrap();
        let mut ids = Vec::new();
        while s.step(&mut rt, |e| ids.extend(e.token)) {}
        assert_eq!(s.stats.template_saved, 0);
        gold.push(ids);
    }
    let mut s = TensorService::new_tensor(&mut state, m.bytes(), &rt).unwrap();
    let mut rows = [const { Vec::new() }; 5];
    s.submit(1, 0, PROMPTS[0].as_bytes(), 12).unwrap();
    s.submit(2, 1, PROMPTS[1].as_bytes(), 12).unwrap();
    assert!(s.step(&mut rt, |e| rows[e.id as usize].extend(e.token)));
    assert_eq!(s.stats.first_positions + 3, s.stats.input_tokens);
    assert!(s.cancel(1, 0));
    s.submit(3, 2, PROMPTS[2].as_bytes(), 12).unwrap();
    while s.step(&mut rt, |e| rows[e.id as usize].extend(e.token)) {}
    assert_eq!((s.stats.shared_tokens, s.stats.template_saved), (0, 6));
    assert_eq!(rows[0], gold[0][..1]);
    assert_eq!(rows[1..3], gold[1..]);
    // Only the matching workspace can hit the first page (and the full prompt).
    for ws in [1, 4] {
        s.submit(ws, if ws == 1 { 3 } else { 4 }, PROMPTS[0].as_bytes(), 12)
            .unwrap();
    }
    while s.step(&mut rt, |e| rows[e.id as usize].extend(e.token)) {}
    assert_eq!((s.stats.prefix_hits, s.stats.full_hits), (1, 1));
    assert_eq!((s.stats.shared_tokens, s.stats.template_saved), (16, 9));
    assert_eq!(rows[3], gold[0]);
    assert_eq!(rows[4], gold[0]);
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn sequential_template_works_on_the_console_service_after_idle() {
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Tensor, 3072, 0, 3).unwrap();
    let mut state = server_state();
    let mut s = Service::new(&mut state, m.bytes());
    s.speculative = false;
    let mut gold = None;
    for ws in [1, 2, 3] {
        let before = s.stats.evaluated_positions;
        s.submit(ws, ws, PROMPTS[0].as_bytes(), 12).unwrap();
        let mut row = Vec::new();
        while s.step(&mut rt, |e| row.extend(e.token)) {}
        assert_eq!(*gold.get_or_insert_with(|| row.clone()), row);
        assert_eq!(
            s.stats.evaluated_positions - before,
            if ws == 1 { 27 } else { 24 }
        );
    }
    assert_eq!((s.stats.shared_tokens, s.stats.template_saved), (0, 6));
    assert_eq!(s.stats.input_tokens, 48);
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn console_and_tensor_service_share_cold_forecasts() {
    use crate::{host::tensor_state, service::TensorService};
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (model, mut rt) = Runtime::open_tensor(&path, 8, 3072).unwrap();
    let mut console = server_state();
    let mut tensor = tensor_state();
    for i in [0, 2, 4, 7] {
        let mut expected = None;
        for layout in 0..3 {
            let mut answer = Vec::new();
            let prompt = PROMPTS[i].as_bytes();
            let stats = if layout == 2 {
                let mut s = Service::<0>::new_tensor(&mut tensor, model.bytes(), &rt).unwrap();
                s.submit(1, 1, prompt, 64).unwrap();
                while s.step(&mut rt, |e| answer.extend(e.token)) {}
                s.stats
            } else if layout == 1 {
                let mut s = TensorService::new_tensor(&mut tensor, model.bytes(), &rt).unwrap();
                s.submit(1, 1, prompt, 64).unwrap();
                while s.step(&mut rt, |e| answer.extend(e.token)) {}
                s.stats
            } else {
                let mut s = Service::new(&mut console, model.bytes());
                s.submit(1, 1, prompt, 64).unwrap();
                while s.step(&mut rt, |e| answer.extend(e.token)) {}
                s.stats
            };
            assert!(stats.forecast_proposed > 0);
            let result = (
                answer,
                stats.forwards,
                stats.forecast_proposed,
                stats.forecast_accepted,
            );
            assert_eq!(
                *expected.get_or_insert_with(|| result.clone()),
                result,
                "prompt {i}"
            );
        }
    }
}

fn ids(text: &str) -> Vec<u32> {
    text.trim().split(',').map(|x| x.parse().unwrap()).collect()
}

#[test]
#[ignore = "local NVIDIA device, model, saved reference and tokenization required"]
fn audit_question_prefixes() -> Result<(), String> {
    let root = PathBuf::from(std::env::var_os("AIOS_AUDIT").unwrap());
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Tensor, 3072, 0, 3).unwrap();
    let mut engine = server_state();
    let mut svc = Service::new(&mut engine, m.bytes());
    svc.speculative = false;
    let mut reference = Vec::new();
    let mut tokens = 0;
    for (i, q) in PROMPTS.iter().enumerate() {
        svc.submit(20 + i as u64, i as u64, q.as_bytes(), 64)
            .unwrap();
        let source = fs::read_to_string(root.join(format!("probe/input-{i}.txt"))).unwrap();
        assert_eq!(svc.submitted_tokens(i as u64), ids(&source), "prompt {i}");
        tokens += svc.submitted_tokens(i as u64).len();
        let row = fs::read_to_string(root.join(format!("whole/llama-8-1-{i}.json"))).unwrap();
        reference.push(ids(row
            .split_once('[')
            .unwrap()
            .1
            .split_once(']')
            .unwrap()
            .0));
    }
    println!("prompt_ids_exact=8/8 input_tokens={tokens}");
    let mut seen = [false; 8];
    let mut pos = [0; 8];
    let mut same = [true; 8];
    let mut events = Vec::new();
    while svc.step(&mut rt, |ev| events.push(ev)) {
        let dev = rt.device.as_ref().unwrap();
        assert!(events.len() <= 8 && !events.is_empty());
        for (row, ev) in events.drain(..).enumerate() {
            let i = ev.id as usize;
            let gold = reference[i].get(pos[i]).copied();
            if same[i] && ev.token != gold {
                same[i] = false;
                rt.resident.as_ref().unwrap().audit_dense_head(dev)?;
                let mut scores = vec![0f32; 151646];
                check!((dev.driver.cuMemcpyDtoH_v2)(
                    scores.as_mut_ptr().cast(),
                    dev.y + (row * 151648 * 4) as u64,
                    scores.len() * 4
                ));
                scores[151644] = f32::NEG_INFINITY;
                let mut best = [(f32::NEG_INFINITY, 0u32); 3];
                for (id, v) in scores.iter().copied().enumerate() {
                    if v > best[2].0 {
                        best[2] = (v, id as u32);
                        best.sort_by(|a, b| b.0.total_cmp(&a.0));
                    }
                }
                assert_eq!(ev.token.unwrap_or(best[0].1), best[0].1);
                let expected = gold.unwrap_or(151645);
                // Recompute the leading scores directly from GGUF embeddings,
                // before either round of activation quantization at the head.
                let mut hidden = rt.resident.as_ref().unwrap().hidden_before_head(dev, row)?;
                let mut act: crate::Activation = unsafe { std::mem::zeroed() };
                crate::shared::head_activation(m.bytes(), &mut hidden, &mut act);
                let precise = best.map(|(_, id)| {
                    let mut w = [0f32; 2560];
                    crate::shared::embed(m.bytes(), &[id], &mut w);
                    hidden
                        .iter()
                        .zip(w)
                        .map(|(&x, y)| x as f64 * y as f64)
                        .sum::<f64>()
                });
                println!("unquantized_head slot={i} top3_in_device_order={precise:?}");
                let diff = best[0].0 - scores[expected as usize];
                let rank = 1 + scores
                    .iter()
                    .filter(|x| **x > scores[expected as usize])
                    .count();
                println!(
                    "first_difference slot={i} token={} expected={expected} rank={rank} gap={diff:.6} top={best:?}",
                    pos[i] + 1
                );
            }
            pos[i] += usize::from(ev.token.is_some());
            seen[i] |= ev.done;
        }
    }
    assert!(seen.iter().all(|x| *x));
    println!(
        "reference_outputs_equal={}/8",
        same.iter().filter(|x| **x).count()
    );
    Ok(())
}
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn graph_decode_matches_direct() {
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Tensor, 3072, 0, 3).unwrap();
    let mut engine = server_state();
    for n in [1, 8, 2, 3, 4, 5, 6, 7] {
        let timed = n == 1 || n == 8;
        let mut rates = [Vec::new(), Vec::new()];
        let mut expected = None;
        for trial in 0..=if timed { 5 } else { 1 } {
            for on in [trial % 2 == 1, trial % 2 == 0] {
                let graphs = rt
                    .device
                    .as_ref()
                    .unwrap()
                    .graphs
                    .as_ref()
                    .expect("graph support");
                graphs.enabled.set(on);
                let before = graphs.launches.get();
                let mut svc = Service::new(&mut engine, m.bytes());
                svc.speculative = false;
                let mut response = vec![Vec::new(); n];
                let timer = std::time::Instant::now();
                for i in 0..n {
                    // Change row identities and input embeddings across calls.
                    let slot = (i + trial) % n;
                    svc.submit(
                        i as u64,
                        slot as u64,
                        PROMPTS[slot].as_bytes(),
                        if timed { 64 } else { 8 },
                    )
                    .unwrap();
                }
                while svc.step(&mut rt, |e| response[e.id as usize].extend(e.token)) {}
                let seconds = timer.elapsed().as_secs_f64();
                let count: usize = response.iter().map(Vec::len).sum();
                let rate = count as f64 / seconds;
                let reference = expected.get_or_insert_with(|| response.clone());
                for (slot, (old, new)) in reference.iter().zip(&response).enumerate() {
                    assert_eq!(
                        old, new,
                        "changed result n={n} trial={trial} graphs={on} slot={slot}"
                    );
                }
                let after = rt
                    .device
                    .as_ref()
                    .unwrap()
                    .graphs
                    .as_ref()
                    .unwrap()
                    .launches
                    .get();
                assert_eq!(after > before, on);
                if trial > 0 {
                    rates[on as usize].push(rate);
                    println!(
                        "width={n} trial={trial} graphs={on} launches={} ids={count} tps={rate:.2}",
                        after - before
                    );
                }
            }
        }
        for values in &mut rates {
            values.sort_by(f64::total_cmp);
        }
        let mid = rates[0].len() / 2;
        println!(
            "PASS width={n} exact=true direct={:.2} replay={:.2} ratio={:.3}",
            rates[0][mid],
            rates[1][mid],
            rates[1][mid] / rates[0][mid]
        );
    }
}
#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn mixed_batches_match_independent_greedy_requests() {
    let file = std::env::var_os("AIOS_QWEN_FILE").unwrap();
    let (model, mut rt) = Runtime::open(&PathBuf::from(file), Policy::Tensor, 3072, 0, 3).unwrap();
    let mut engine = server_state();
    let mut reference = vec![Vec::new(); 8];
    for (i, prompt) in PROMPTS.iter().enumerate() {
        let mut s = Service::new(&mut engine, model.bytes());
        s.speculative = false;
        s.submit(100 + i as u64, i as u64, prompt.as_bytes(), 64)
            .unwrap();
        while s.step(&mut rt, |e| reference[i].extend(e.token)) {}
    }
    let mut actual = vec![Vec::new(); 8];
    let mut s = Service::new(&mut engine, model.bytes());
    for (i, prompt) in PROMPTS.iter().enumerate() {
        s.submit(100 + i as u64, i as u64, prompt.as_bytes(), 64)
            .unwrap();
        assert!(s.step(&mut rt, |e| actual[e.id as usize].extend(e.token)));
    }
    while s.step(&mut rt, |e| actual[e.id as usize].extend(e.token)) {}
    assert_eq!(s.stats.shared_tokens, 0);
    assert_eq!(s.stats.forwards, s.stats.steps);
    assert!(s.stats.mixed >= 7);
    for i in 0..8 {
        assert_eq!(actual[i], reference[i], "changed answer at slot {i}");
    }
    println!(
        "matched isolated requests=8 tokens={} mixed={} forwards={}",
        actual.iter().map(Vec::len).sum::<usize>(),
        s.stats.mixed,
        s.stats.forwards
    );
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn cold_questions_reuse_predictions_without_changing_greedy_ids() {
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Tensor, 3072, 0, 3).unwrap();
    let mut engine = server_state();
    let mut reduced = Vec::new();
    for n in [1, 8] {
        let mut plain = None;
        let mut steps = 0;
        for width in [0, 8, 16] {
            let on = width > 0;
            let mut s = Service::new(&mut engine, m.bytes());
            s.speculative = on;
            s.forecast_width = width;
            s.history_drafts = false;
            let mut answers = vec![Vec::new(); n];
            for (i, text) in PROMPTS[..n].iter().enumerate() {
                s.submit(i as u64, i as u64, text.as_bytes(), 64).unwrap();
            }
            let start = std::time::Instant::now();
            while s.step(&mut rt, |e| answers[e.id as usize].extend(e.token)) {}
            let elapsed = start.elapsed().as_secs_f64();
            let count: usize = answers.iter().map(Vec::len).sum();
            println!(
                "cold n={n} width={width} on={on} tokens={count} tps={:.2} {:?}",
                count as f64 / elapsed,
                s.stats
            );
            assert_eq!(s.stats.shared_tokens, 0);
            assert_eq!(s.stats.history_proposed, 0);
            assert_eq!(s.stats.forwards, s.stats.steps);
            assert_eq!(*plain.get_or_insert_with(|| answers.clone()), answers);
            if !on {
                steps = s.stats.forwards;
            } else if width > n {
                reduced.push(s.stats.forecast_accepted > 0 && s.stats.forwards < steps);
            } else {
                // No free columns while all eight streams are decoding.
                assert!(s.stats.forwards <= steps);
            }
        }
    }
    assert!(
        reduced.iter().all(|v| *v),
        "no cold savings at one or more widths: {reduced:?}"
    );
}

#[test]
#[ignore = "requires NVIDIA GPU and AIOS_QWEN_FILE"]
fn sixteen_position_graph_matches_direct() {
    let path = PathBuf::from(std::env::var_os("AIOS_QWEN_FILE").unwrap());
    let (m, mut rt) = Runtime::open(&path, Policy::Tensor, 3072, 0, 3).unwrap();
    let mut engine = server_state();
    let mut gold = None;
    for on in [false, true, true] {
        let mut s = Service::new(&mut engine, m.bytes());
        s.submit(1, 1, PROMPTS[0].as_bytes(), 1).unwrap();
        assert_eq!(s.stats.input_tokens, 16);
        let graphs = rt.device.as_ref().unwrap().graphs.as_ref().unwrap();
        graphs.enabled.set(on);
        let before = graphs.launches.get();
        let mut ids = Vec::new();
        while s.step(&mut rt, |e| ids.extend(e.token)) {}
        let after = rt
            .device
            .as_ref()
            .unwrap()
            .graphs
            .as_ref()
            .unwrap()
            .launches
            .get();
        assert_eq!(after - before, usize::from(on));
        assert_eq!(ids.len(), 1);
        assert_eq!(*gold.get_or_insert_with(|| ids.clone()), ids);
    }
}
