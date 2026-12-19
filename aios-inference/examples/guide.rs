//! CPU-only calibration and verified decoding for GGUF models.
//! Inputs are trusted model and tokenizer-specific prompt IDs, one request per line.
use aios_inference::host::{
    self, KvStorage,
    generic::GenericModel,
    guide::{Guide, fingerprint},
};
use std::{fs, path::Path, time::Instant};
#[path = "guide/resident.rs"]
mod resident;
fn run() {
    let a: Vec<_> = std::env::args().collect();
    if a.get(1).map(String::as_str) == Some("resident") {
        if let Err(error) = resident::run(&a) {
            eprintln!("{error}");
            std::process::exit(1);
        }
        return;
    }
    if a.get(1).map(String::as_str) == Some("bench") {
        assert!(
            a.len() >= 5,
            "guide bench MODEL.gguf PROMPTS.tsv MAX_NEW [THREADS] [DRAFT.gguf]"
        );
        let file = Path::new(&a[2]);
        let data = fs::read_to_string(&a[3]).unwrap();
        let max_new: usize = a[4].parse().unwrap();
        let threads: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(8);
        let draft_path = a.get(6).map(Path::new);
        let prompts: Vec<Vec<u32>> = data
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
            .collect();
        let rows: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let mut model = GenericModel::open(file, KvStorage::Fp16, None, threads).unwrap();
        let mats = model.repack_fast();
        println!(
            "model={} hidden={} layers={} repacked={} threads={} prompts={} max_new={}",
            a[2],
            model.config.hidden_size,
            model.config.num_layers,
            mats,
            threads,
            rows.len(),
            max_new
        );
        // Warmup 1 short step & auto-cache shared prompt prefix across requests
        let _ = model.generate_greedy(rows[0], 4, false).unwrap();
        let common_len = if rows.len() >= 2 {
            let min_l = rows.iter().map(|r| r.len()).min().unwrap_or(0);
            (0..min_l)
                .take_while(|&k| rows.iter().all(|r| r[k] == rows[0][k]))
                .count()
        } else {
            0
        };
        if common_len >= 2 {
            model.cache_prefix(&rows[0][..common_len]).unwrap();
        }

        // 1. Greedy baseline (no speculation)
        let t0 = Instant::now();
        let mut gold = Vec::with_capacity(rows.len());
        let mut g_tok = 0usize;
        let mut g_fwd = 0usize;
        for &p in &rows {
            let (ids, fwd, _) = model.generate_greedy(p, max_new, false).unwrap();
            g_tok += ids.len();
            g_fwd += fwd;
            gold.push(ids);
        }
        let g_sec = t0.elapsed().as_secs_f64();
        println!(
            "mode=greedy tokens={g_tok} forwards={g_fwd} sec={g_sec:.3} tps={:.2}",
            g_tok as f64 / g_sec
        );

        // 2. Standalone speculation (suffix + bigram/unigram)
        let t1 = Instant::now();
        let mut s_tok = 0usize;
        let mut s_fwd = 0usize;
        let mut s_acc = 0usize;
        for (i, &p) in rows.iter().enumerate() {
            let (ids, fwd, acc) = model.generate_greedy(p, max_new, true).unwrap();
            assert_eq!(ids, gold[i], "spec mismatch on prompt {i}");
            s_tok += ids.len();
            s_fwd += fwd;
            s_acc += acc;
        }
        let s_sec = t1.elapsed().as_secs_f64();
        println!(
            "mode=spec tokens={s_tok} forwards={s_fwd} accepted={s_acc} sec={s_sec:.3} tps={:.2} gain={:+.1}%",
            s_tok as f64 / s_sec,
            ((s_tok as f64 / s_sec) / (g_tok as f64 / g_sec) - 1.0) * 100.0
        );

        // 3. Optional draft-model lossless speculative decoding (e.g. 0.6B -> 4B)
        if let Some(dp) = draft_path {
            let mut draft_model = GenericModel::open(dp, KvStorage::Fp16, None, threads).unwrap();
            let dmats = draft_model.repack_fast();
            if common_len >= 2 {
                draft_model.cache_prefix(&rows[0][..common_len]).unwrap();
            }
            let max_draft: usize = std::env::var("AIOS_DRAFT_MAX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(3);
            let _ = model
                .generate_draft_verified(&mut draft_model, rows[0], 4, max_draft)
                .unwrap();
            let td = Instant::now();
            let mut d_tok = 0usize;
            let mut d_fwd = 0usize;
            let mut d_prop = 0usize;
            let mut d_acc = 0usize;
            for (i, &p) in rows.iter().enumerate() {
                let (ids, fwd, prop, acc) = model
                    .generate_draft_verified(&mut draft_model, p, max_new, max_draft)
                    .unwrap();
                assert_eq!(ids, gold[i], "draft mismatch on prompt {i}");
                d_tok += ids.len();
                d_fwd += fwd;
                d_prop += prop;
                d_acc += acc;
            }
            let d_sec = td.elapsed().as_secs_f64();
            println!(
                "mode=draft_verified draft={} dmats={dmats} tokens={d_tok} forwards={d_fwd} proposed={d_prop} accepted={d_acc} accept_rate={:.1}% sec={d_sec:.3} tps={:.2} gain={:+.1}%",
                dp.display(),
                if d_prop > 0 { d_acc as f64 * 100.0 / d_prop as f64 } else { 0.0 },
                d_tok as f64 / d_sec,
                ((d_tok as f64 / d_sec) / (g_tok as f64 / g_sec) - 1.0) * 100.0
            );
        }

        // 4. 8-way concurrent batch
        let tc = Instant::now();
        let (wide, w_fwd) = model
            .generate_batch_concurrent(&rows, &vec![max_new; rows.len()])
            .unwrap();
        let w_sec = tc.elapsed().as_secs_f64();
        assert_eq!(wide, gold, "batch concurrent mismatch");
        println!(
            "mode=concurrent_8way tokens={g_tok} forwards={w_fwd} sec={w_sec:.3} tps={:.2}",
            g_tok as f64 / w_sec
        );
        return;
    }
    assert!(
        a.len() == 5,
        "guide fit|check MODEL.gguf PROMPTS.tsv GUIDE.bin"
    );
    let file = Path::new(&a[2]);
    let data = fs::read_to_string(&a[3]).unwrap();
    let prompts: Vec<Vec<u32>> = data
        .lines()
        .map(|l| l.split_whitespace().map(|s| s.parse().unwrap()).collect())
        .collect();
    let rows: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
    let mut model = GenericModel::open(file, KvStorage::Fp16, None, 8).unwrap();
    let mats = model.repack_fast();
    let (w, v) = (model.config.hidden_size, model.config.vocab_size);
    let id = fingerprint(&[file], b"generic/gguf/repack/fp16/norm/shift1").unwrap();
    let path = Path::new(&a[4]);
    assert!(
        !rows.is_empty()
            && rows
                .iter()
                .all(|r| !r.is_empty() && r.iter().all(|&i| (i as usize) < v))
    );
    println!("hidden={w} vocab={v} repacked={mats} fingerprint={id:02x?}");
    if a[1] == "fit" {
        let g = model.fit_guide(id, &rows, 24).unwrap();
        g.save(path).unwrap();
        println!("classes={}", g.classes());
        return;
    }
    assert_eq!(a[1], "check");
    let guide = Guide::load(path, id, w, v).unwrap();
    let mut control = Vec::new();
    for (i, p) in rows.iter().enumerate() {
        let (gold, _, _) = model.generate_greedy(p, 8, false).unwrap();
        let (ids, n, k) = model.generate_guided(p, 8, &guide).unwrap();
        println!("id={i} proposed={n} accepted={k} greedy={gold:?} verified={ids:?}");
        assert_eq!(gold, ids);
        control.push(gold);
    }
    if let Some((epochs, changes, cap)) = model.guide_schedule() {
        println!(
            "scheduler_epochs={epochs} changes={changes} selected_depth_cap={cap} history={}",
            model.guide_restored()
        );
    }
    host::reset_tile_stats();
    let (wide, _) = model
        .generate_batch_concurrent(&rows, &vec![8; rows.len()])
        .unwrap();
    assert_eq!(wide, control);
    host::print_tile_stats();
    println!(
        "matched_requests={} matched_ids={}",
        rows.len(),
        rows.len() * 8
    );
}
fn main() {
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}
