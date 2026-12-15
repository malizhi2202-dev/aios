//! One engine. Compare history off/on with the same warm KV policy and model.
use aios_inference::{
    host::{Policy, Runtime, server_state},
    service::Service,
};
use std::{path::Path, time::Instant};
include!("questions.inc");

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let (m, mut rt) = Runtime::open(Path::new(&path), Policy::Tensor, 3072, 0, 3).unwrap();
    let mut state = server_state();
    let base = "Copy exactly: The small blue boat crossed the quiet lake before sunrise. The crew took a photo.";
    let edit = "Copy exactly: The small blue boat crossed the quiet lake before noon. The crew took a photo.";
    let mut original = PROMPTS;
    original[..4].fill(base);
    let mut revised = original;
    revised[..4].fill(edit);
    for (case, a, b, isolated) in [
        ("repeat", &PROMPTS[..1], &PROMPTS[..1], false),
        ("edit", &[base], &[edit], false),
        ("unrelated", &[base], &PROMPTS[..1], false),
        ("isolated", &[base], &[base], true),
        ("repeat8", &PROMPTS[..], &PROMPTS[..], false),
        ("mixed8", &original[..], &revised[..], false),
        ("isolated8", &PROMPTS[..], &PROMPTS[..], true),
    ] {
        let mut rates = [[0.; 3]; 2];
        let mut first = None;
        let mut warm = None;
        for trial in 0..3 {
            for on in [trial % 2 == 1, trial % 2 == 0] {
                let mut svc = Service::new(&mut state, m.bytes());
                svc.history_drafts = on;
                let mut primed = vec![Vec::new(); a.len()];
                for (i, text) in a.iter().enumerate() {
                    svc.submit(i as u64, i as u64, text.as_bytes(), 64).unwrap();
                }
                while svc.step(&mut rt, |e| primed[e.id as usize].extend(e.token)) {}
                assert_eq!(svc.stats.history_proposed, 0);
                let prev = svc.stats.forwards;
                let shared = svc.stats.shared_tokens;
                let mut out = vec![Vec::new(); b.len()];
                let mut first_us = vec![None; b.len()];
                let start = Instant::now();
                for (i, text) in b.iter().enumerate() {
                    let ws = i as u64 + if isolated { 100 } else { 0 };
                    svc.submit(ws, i as u64, text.as_bytes(), 64).unwrap();
                }
                while svc.step(&mut rt, |e| {
                    let i = e.id as usize;
                    if e.token.is_some() && first_us[i].is_none() {
                        first_us[i] = Some(start.elapsed().as_micros());
                    }
                    out[i].extend(e.token);
                }) {}
                let sec = start.elapsed().as_secs_f64();
                assert!(out.iter().all(|x| !x.is_empty()));
                let output: usize = out.iter().map(Vec::len).sum();
                if a == b {
                    assert_eq!(out, primed);
                }
                assert_eq!(
                    first.get_or_insert_with(|| out.clone()),
                    &out,
                    "{case} trial {trial} history {on}"
                );
                let st = &svc.stats;
                let reused = (st.shared_tokens - shared, st.prefix_hits, st.full_hits);
                assert_eq!(*warm.get_or_insert(reused), reused);
                if isolated {
                    assert_eq!(reused, (0, 0, 0));
                }
                if !on || isolated || case == "unrelated" {
                    assert_eq!(st.history_proposed, 0);
                }
                if on && a == b && !isolated {
                    assert!(st.history_accepted > 0);
                }
                if on && matches!(case, "edit" | "mixed8") {
                    assert!(st.history_accepted > 0 && st.history_accepted < st.history_proposed);
                }
                let rate = output as f64 / sec;
                rates[on as usize][trial] = rate;
                println!(
                    "case={case} trial={trial} on={on} output={} forwards={} shared={} proposed={} accepted={} tps={rate:.2} prefix={} full={} first_us={:?} e2e_ms={:.2}",
                    output,
                    st.forwards - prev,
                    st.shared_tokens - shared,
                    st.history_proposed,
                    st.history_accepted,
                    st.prefix_hits,
                    st.full_hits,
                    first_us.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
                    sec * 1000.
                );
            }
        }
        for r in &mut rates {
            r.sort_by(f64::total_cmp);
        }
        println!(
            "PASS case={case} exact=true off={:.2} on={:.2} speedup={:.3}",
            rates[0][1],
            rates[1][1],
            rates[1][1] / rates[0][1]
        );
    }
}
