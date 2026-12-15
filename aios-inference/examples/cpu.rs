//! CPU-only sweep. The first measured answer is the reference for every
//! other count. No responses or prefix pages survive between requests.
use aios_inference::{
    host::{Policy, Runtime, server_state},
    service::Service,
};
use std::{path::Path, time::Instant};
include!("questions.inc");

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let schedule = args.get(2).map_or("auto", String::as_str);
    let number = |i: usize, default: usize| args.get(i).map_or(default, |s| s.parse().unwrap());
    let repeats = number(3, 3);
    let prompt = number(4, 0);
    let limit = number(5, 64);
    let ram = number(6, 3000);
    assert!((1..=64).contains(&limit) && repeats > 0 && prompt < PROMPTS.len());
    let (m, mut rt) = Runtime::open(Path::new(&args[1]), Policy::Cpu, 0, ram, 3).unwrap();
    assert!(!rt.has_cuda());
    let default = rt.cpu_threads();
    let mut state = server_state();
    let mut gold = None;
    println!(
        "prompt={prompt} default={default} ram_mib={ram} cuda=false avx2={} hardware_threads={:?}",
        cfg!(target_feature = "avx2"),
        std::thread::available_parallelism()
    );
    for count in schedule.split(',') {
        let threads = if count == "auto" {
            default
        } else {
            count.parse().unwrap()
        };
        rt.set_cpu_threads(threads).unwrap();
        assert_eq!(rt.cpu_threads(), threads);
        for trial in 0..=repeats {
            let mut s = Service::new(&mut state, m.bytes());
            let mut ids = Vec::with_capacity(limit);
            let mut stamps = Vec::with_capacity(limit);
            let before = rt.stats.cpu_rows;
            let start = Instant::now();
            s.submit(
                1,
                1,
                PROMPTS[prompt].as_bytes(),
                if trial == 0 { limit.min(8) } else { limit },
            )
            .unwrap();
            while s.step(&mut rt, |e| {
                if let Some(id) = e.token {
                    stamps.push(start.elapsed().as_secs_f64());
                    ids.push(id);
                }
            }) {}
            let total = start.elapsed().as_secs_f64();
            assert_eq!(
                (
                    s.stats.prefix_hits,
                    s.stats.shared_tokens,
                    rt.stats.gpu_rows,
                    rt.stats.gpu_bytes
                ),
                (0, 0, 0, 0)
            );
            let rows = rt.stats.cpu_rows - before;
            let n = ids.len();
            assert!(rows > 0 && n > 0);
            if trial > 0 {
                assert_eq!(&ids, gold.get_or_insert_with(|| ids.clone()));
            }
            let decode = if n > 1 {
                (n - 1) as f64 / (stamps[n - 1] - stamps[0])
            } else {
                0.
            };
            println!(
                "threads={threads} trial={trial} input={} output={n} first_s={:.6} total_s={total:.6} decode_tps={decode:.5} total_tps={:.5} cpu_rows={rows} gpu_rows={} gpu_bytes={} forwards={} accepted={}",
                s.stats.input_tokens,
                stamps[0],
                n as f64 / total,
                rt.stats.gpu_rows,
                rt.stats.gpu_bytes,
                s.stats.forwards,
                s.stats.accepted
            );
        }
    }
    println!("cpu_ids={:?}", gold.unwrap());
    rt.report();
}
