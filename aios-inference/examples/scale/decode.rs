//! Compare different builds on identical questions. The saved greedy IDs
//! are used only after inference and are never supplied to the service.
use super::*;
use std::{fs::OpenOptions, io::Write};
pub(super) fn capture(model: &Path, dest: &Path) {
    let storage: aios_inference::precision::PrecisionPlan = std::env::args()
        .nth(4)
        .map(|name| name.parse().unwrap())
        .unwrap_or_default();
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dest)
        .unwrap();
    println!("storage={storage:?}");
    for ids in isolated(model, 128, storage) {
        writeln!(
            f,
            "{}",
            ids.iter().map(u32::to_string).collect::<Vec<_>>().join(" ")
        )
        .unwrap();
    }
}
#[derive(Default)]
struct Timing {
    tokens: usize,
    passes: usize,
    input: usize,
    saved: usize,
    rows: usize,
    matrix: u64,
    tiled: u64,
    proposed: usize,
    accepted: usize,
    forecast: usize,
    matched: usize,
    decoders: usize,
    exact: usize,
    prefix: usize,
    expected: usize,
    elapsed: f64,
    first: Vec<u64>,
    tpot: Vec<u64>,
    gaps: Vec<u64>,
}
impl Timing {
    fn run(
        &mut self,
        s: &mut TensorService<'_>,
        rt: &mut Runtime,
        refs: &[Vec<u32>],
        base: usize,
        slots: usize,
    ) {
        let mut ids = vec![Vec::with_capacity(64); slots];
        let mut arrivals = vec![Vec::with_capacity(64); slots];
        let initial = (rt.stats.projection_bytes, rt.stats.tiled_projection_bytes);
        let start = Instant::now();
        for i in 0..slots {
            s.submit(1 + (i + base) as u64, i as u64, prompt(i + base), 64)
                .unwrap();
        }
        while s.step(rt, |e| {
            if let Some(id) = e.token {
                let i = e.id as usize;
                arrivals[i].push(start.elapsed().as_micros() as u64);
                ids[i].push(id);
            }
        }) {}
        self.elapsed += start.elapsed().as_secs_f64();
        self.matrix += rt.stats.projection_bytes - initial.0;
        self.tiled += rt.stats.tiled_projection_bytes - initial.1;
        assert!(self.tiled >= self.matrix && self.matrix > 0);
        let t = &s.stats;
        assert_eq!(
            (
                t.peak,
                t.steps,
                t.prefix_hits,
                t.shared_tokens,
                t.history_proposed
            ),
            (slots, t.forwards, 0, 0, 0)
        );
        self.decoders = self.decoders.max(t.peak_decoders);
        self.passes += t.forwards;
        self.input += t.input_tokens;
        self.saved += t.template_saved;
        self.rows += t.evaluated_positions;
        assert_eq!(t.template_saved, 3 * (slots - 1));
        self.proposed += t.proposed;
        self.accepted += t.accepted;
        self.forecast += t.forecast_proposed;
        self.matched += t.forecast_accepted;
        for (i, row) in ids.iter().enumerate() {
            let r = &refs[base + i];
            self.expected += r.len();
            self.prefix += row.iter().zip(r).take_while(|(a, b)| a == b).count();
            if row != r {
                println!(
                    "mismatch prompt={} first_index={} generated={} expected={}",
                    base + i,
                    row.iter().zip(r).take_while(|(a, b)| a == b).count(),
                    row.len(),
                    r.len()
                );
            }
            self.exact += usize::from(row == r);
            self.tokens += row.len();
            let stamps = &arrivals[i];
            self.first.push(stamps[0]);
            if stamps.len() > 1 {
                self.tpot
                    .push((stamps.last().unwrap() - stamps[0]) / (stamps.len() - 1) as u64);
                self.gaps.extend(stamps.windows(2).map(|x| x[1] - x[0]));
            }
        }
    }
    fn report(&self, trial: usize, width: usize) {
        let rate = self.tokens as f64 / self.elapsed;
        println!(
            "decode={width} trial={trial} actual={} exact={} count={} prefix={} gold={} tokens={} passes={} sec={:.6} tps={rate:.2} slot={:.3} ttft50={:.3} ttft95={:.3} tpot50={:.3} tpot95={:.3} gap95={:.3} proposed={} accepted={} forecast={} matched={} matrix_bytes={} tiled_bytes={} input={} template_saved={} rows={}",
            self.decoders,
            self.exact,
            self.first.len(),
            self.prefix,
            self.expected,
            self.tokens,
            self.passes,
            self.elapsed,
            rate / width as f64,
            quantile(&self.first, 50),
            quantile(&self.first, 95),
            quantile(&self.tpot, 50),
            quantile(&self.tpot, 95),
            quantile(&self.gaps, 95),
            self.proposed,
            self.accepted,
            self.forecast,
            self.matched,
            self.matrix,
            self.tiled,
            self.input,
            self.saved,
            self.rows,
        );
    }
}
pub(super) fn bench(path: &Path, file: &Path) {
    let refs: Vec<Vec<u32>> = std::fs::read_to_string(file)
        .unwrap()
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|n| n.parse().unwrap())
                .collect()
        })
        .collect();
    assert_eq!(refs.len(), 128);
    assert!(refs.iter().all(|x| !x.is_empty() && x.len() <= 64));
    // Optional isolated forecast probe. The reference is consumed only after
    // generation. No state or KV is shared between questions or window sizes.
    if let Some(look) = std::env::args()
        .nth(4)
        .as_deref()
        .and_then(|s| s.strip_prefix("sweep-"))
    {
        let (m, mut rt) = Runtime::open_tensor(path, 8, 4096).unwrap();
        let mut st = tensor_state();
        let span: usize = std::env::args().nth(5).unwrap().parse().unwrap();
        let offset: usize = std::env::args().nth(6).unwrap().parse().unwrap();
        assert!((1..=refs.len()).contains(&span) && offset <= refs.len() - span);
        for width in look.split(',') {
            let width: usize = width.parse().expect("draft window in 0..=8");
            assert!(width <= aios_inference::MAX_CONCURRENT);
            let mut t = Timing::default();
            for base in offset..offset + span {
                let mut s = TensorService::new_tensor(&mut st, m.bytes(), &rt).unwrap();
                s.forecast_width = width;
                t.run(&mut s, &mut rt, &refs, base, 1);
            }
            assert_eq!(t.exact, span);
            println!("draft_window={width} offset={offset} span={span}");
            t.report(1, 1);
        }
        return;
    }
    let widths = std::env::args()
        .nth(4)
        .unwrap_or_else(|| "1,64,80,96,128".to_string());
    let trials: usize = std::env::args().nth(5).map_or(3, |n| n.parse().unwrap());
    assert!(trials > 0);
    let option = std::env::args()
        .nth(6)
        .unwrap_or_else(|| "fp32".to_string());
    let drift = option.ends_with("-drift");
    let storage: aios_inference::precision::PrecisionPlan = option
        .strip_suffix("-drift")
        .unwrap_or(&option)
        .parse()
        .unwrap();
    assert!(
        !drift || storage != Default::default(),
        "default reference requires strict equality"
    );
    println!("storage={storage:?} drift={drift}");
    let offset = std::env::args()
        .nth(7)
        .map_or(0, |s| s.parse::<usize>().unwrap());
    println!("offset={offset}");
    for n in widths.split(',') {
        let width: usize = n.parse().unwrap();
        assert!(matches!(width, 1 | 8 | 16 | 32 | 48 | 64 | 80 | 96 | 128));
        assert!(offset <= refs.len() - width.max(8));
        let (model, mut rt) =
            Runtime::open_tensor_with_precision(path, width.max(8), 6144, storage).unwrap();
        let mut state = tensor_state();
        println!(
            "start={width} ms={} kv_bytes={} weights={}",
            now(),
            rt.resident_kv_bytes(),
            rt.stats.gpu_bytes
        );
        for trial in 0..=trials {
            let mut t = Timing::default();
            for i in 0..if width == 1 && trial > 0 { 8 } else { 1 } {
                let mut s = TensorService::new_tensor(&mut state, model.bytes(), &rt).unwrap();
                t.run(&mut s, &mut rt, &refs, offset + i, width);
            }
            t.report(trial, width);
            if !drift {
                assert_eq!(t.exact, t.first.len());
            }
            assert_eq!(t.decoders, width);
        }
        println!("finish={width} ms={}", now());
    }
}
pub(super) fn shared_test(path: &Path) {
    use aios_inference::host::KvStorage;
    const TEXT:&[u8]=b"Why do the seasons change on Earth and why do trees lose their leaves in the fall? Explain the process step by step.";
    for storage in [KvStorage::Fp32, KvStorage::Fp16, KvStorage::Int8] {
        let (model, mut rt) = Runtime::open_tensor_with_kv(path, 128, 6144, storage).unwrap();
        let mut state = tensor_state();
        let mut expected = Vec::new();
        {
            let mut s = TensorService::new_tensor(&mut state, model.bytes(), &rt).unwrap();
            s.speculative = false;
            s.submit(1, 0, TEXT, 64).unwrap();
            while s.step(&mut rt, |e| expected.extend(e.token)) {}
        }
        for share in [false, true] {
            let mut s = TensorService::new_tensor(&mut state, model.bytes(), &rt).unwrap();
            let mut answers = vec![Vec::new(); 128];
            let mut receive =
                |e: aios_inference::service::Output| answers[e.id as usize].extend(e.token);
            s.submit(1, 0, TEXT, 64).unwrap();
            assert!(s.step(&mut rt, &mut receive));
            let mut count = 1;
            for i in 1..128 {
                let workspace = if share { 1 } else { i + 1 };
                match s.submit(workspace, i, TEXT, 64) {
                    Ok(()) => count += 1,
                    Err(Admission::Busy) => break,
                    e => panic!("unexpected result {e:?}"),
                }
            }
            let shared_tokens = s.stats.shared_tokens;
            let hits = s.stats.prefix_hits;
            if share {
                assert_eq!(count, 128);
                assert_eq!(hits, 127);
            } else {
                assert_eq!((hits, shared_tokens), (0, 0));
            }
            while s.step(&mut rt, &mut receive) {}
            assert!(answers[..count].iter().all(|row| row == &expected));
            assert_eq!(s.stats.peak_decoders, count);
            println!(
                "shared_probe storage={storage:?} shared={share} accepted={count} exact={count} decoders={} input={} prefix_hits={hits} shared_tokens={shared_tokens} saved_bytes={}",
                s.stats.peak_decoders,
                s.stats.input_tokens / count,
                shared_tokens * storage.bytes_per_token()
            );
        }
    }
}
