//! Compare greedy results with drafting off and on, using disjoint workspaces.
//! These prompts are deliberately separate from the numeric throughput benchmark.
use aios_inference::{
    host::{Runtime, server_state},
    service::Service,
};
use std::{path::Path, time::Instant};
include!("questions.inc");
const FRESH: [&str; 8] = [
    "钟表里的摆锤为什么会有规律地摆动？",
    "给朋友写一张祝贺搬家的短卡片。",
    "怎样把煮熟的鸡蛋剥得更完整？",
    "用简单的话解释云和雾的区别。",
    "Why does a wet towel dry faster in a breeze?",
    "Give a short description of a busy train station.",
    "What makes the seasons change on Earth?",
    "How can I keep notes organized during a meeting?",
];
#[derive(Default)]
struct Latency {
    ttft: Vec<u128>,
    end: Vec<u128>,
    gaps: Vec<u128>,
    tpot: Vec<u128>,
}

fn percentile(values: &[u128], p: usize) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[(p * sorted.len()).div_ceil(100) - 1] as f64 / 1_000.
}

impl Latency {
    fn record(&mut self, timestamps: &[u128]) {
        let last = *timestamps.last().expect("empty answer");
        self.ttft.push(timestamps[0]);
        self.end.push(last);
        self.gaps.extend(timestamps.windows(2).map(|p| p[1] - p[0]));
        if timestamps.len() > 1 {
            self.tpot
                .push((last - timestamps[0]) / (timestamps.len() - 1) as u128);
        }
    }
    fn report(&self, n: usize, flag: &str, on: bool) {
        println!(
            "latency_ms n={n} {flag}={on} requests={} ttft_p50={:.3} ttft_p95={:.3} tpot_p50={:.3} tpot_mean={:.3} itl_p95={:.3} e2e_p50={:.3} e2e_p95={:.3}",
            self.ttft.len(),
            percentile(&self.ttft, 50),
            percentile(&self.ttft, 95),
            percentile(&self.tpot, 50),
            self.tpot.iter().sum::<u128>() as f64 / (1000. * self.tpot.len() as f64),
            percentile(&self.gaps, 95),
            percentile(&self.end, 50),
            percentile(&self.end, 95)
        );
    }
}
#[derive(Default)]
struct Sequential {
    tokens: [usize; 3],
    seconds: [f64; 3],
}
impl Sequential {
    fn add(&mut self, trial: usize, tokens: usize, seconds: f64) {
        self.tokens[trial] += tokens;
        self.seconds[trial] += seconds;
    }
    fn median(&self) -> f64 {
        let mut rates: [f64; 3] = std::array::from_fn(|i| self.tokens[i] as f64 / self.seconds[i]);
        rates.sort_by(f64::total_cmp);
        rates[1]
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let kv: aios_inference::precision::PrecisionPlan =
        args.get(4).map(|v| v.parse().unwrap()).unwrap_or_default();
    let (model, mut rt) = Runtime::open_tensor_with_precision(
        Path::new(&args[1]),
        aios_inference::MAX_CONCURRENT,
        if kv.has_override() { 6144 } else { 3072 },
        kv,
    )
    .unwrap();
    println!("plan={kv:?} kv_bytes={}", rt.resident_kv_bytes());
    let mut state = server_state();
    let isolate = args.get(2).is_some_and(|v| v == "--forecast");
    let fresh = isolate || args.get(2).is_some_and(|v| v == "--fresh");
    let mut sequential = [Sequential::default(), Sequential::default()];
    let prompts = if fresh { &FRESH } else { &PROMPTS };
    let width: Option<usize> = args.get(3).map(|s| s.parse().expect("forecast width"));
    let flag = if isolate { "forecast" } else { "speculative" };
    println!(
        "toggle={flag} forecast_width={}",
        width.unwrap_or(aios_inference::MAX_CONCURRENT)
    );
    let singles = if fresh { prompts.len() } else { 1 };
    for index in 0..=singles + usize::from(isolate) {
        let mixed = index > singles;
        let (index, n) = if index >= singles {
            (0, prompts.len())
        } else {
            (index, 1)
        };
        println!(
            "case fresh={fresh} start={index} width={n} isolate_forecast={isolate} mixed={mixed}"
        );
        let mut baseline = None;
        let mut latency = [Latency::default(), Latency::default()];
        let mut same = 0;
        let mut matched_lengths = 0;
        let mut compared = 0;
        let mut tps = [[0.; 3]; 2];
        for trial in 0..=3 {
            for on in [trial % 2 == 1, trial % 2 == 0] {
                let mut stamps: Vec<_> = (0..n).map(|_| Vec::with_capacity(64)).collect();
                let mut out = vec![vec![]; n];
                let mut s = Service::new(&mut state, model.bytes());
                s.speculative = on || isolate;
                if isolate && !on {
                    s.forecast_width = 0;
                } else if let Some(w) = width {
                    s.forecast_width = w;
                }
                let start = Instant::now();
                let mut prompt_lengths = vec![];
                for (i, prompt) in prompts[index..index + n].iter().enumerate() {
                    let before = s.stats.input_tokens;
                    s.submit(
                        20 + i as u64,
                        i as u64,
                        prompt.as_bytes(),
                        if trial == 0 {
                            8
                        } else if mixed {
                            16 * (1 + i % 4)
                        } else {
                            64
                        },
                    )
                    .unwrap();
                    prompt_lengths.push(s.stats.input_tokens - before);
                }
                while s.step(&mut rt, |e| {
                    if e.token.is_some() {
                        stamps[e.id as usize].push(start.elapsed().as_micros());
                    }
                    out[e.id as usize].extend(e.token);
                }) {}
                let sec = start.elapsed().as_secs_f64();
                assert!(out.iter().all(|v| !v.is_empty()));
                assert_eq!(s.stats.shared_tokens, 0);
                assert_eq!(s.stats.history_proposed, 0);
                assert_eq!(s.stats.forwards, s.stats.steps);
                if trial == 0 {
                    continue;
                }
                for row in &stamps {
                    latency[on as usize].record(row);
                }
                let first: Vec<_> = stamps.iter().map(|r| r.first()).collect();
                let total = out.iter().map(Vec::len).sum::<usize>();
                if n == 1 {
                    sequential[on as usize].add(trial - 1, total, sec);
                }
                if isolate && !on {
                    assert_eq!(s.stats.forecast_proposed, 0);
                }
                if let Some(expected) = &baseline {
                    assert_eq!(&out, expected, "different tokens {trial} {n} {on}")
                } else {
                    baseline = Some(out.clone());
                }
                if let Some(dir) = args.get(2).filter(|_| on && !fresh) {
                    for (i, ids) in out.iter().enumerate() {
                        let row = std::fs::read_to_string(
                            Path::new(dir).join(format!("llama-{n}-{trial}-{i}.json")),
                        )
                        .unwrap();
                        assert!(
                            !row.contains("\"stream_only\""),
                            "use -Questions -WholeResponses for token checks"
                        );
                        let count: usize = row
                            .split_once("\"prompt_n\":")
                            .unwrap()
                            .1
                            .split_once(',')
                            .unwrap()
                            .0
                            .parse()
                            .unwrap();
                        let reference: Vec<u32> = row
                            .split_once('[')
                            .unwrap()
                            .1
                            .split_once(']')
                            .unwrap()
                            .0
                            .split(',')
                            .map(|v| v.parse().unwrap())
                            .collect();
                        compared += 1;
                        same += usize::from(*ids == reference);
                        matched_lengths += usize::from(count == prompt_lengths[i]);
                        let shared = ids
                            .iter()
                            .zip(&reference)
                            .take_while(|(a, b)| a == b)
                            .count();
                        println!(
                            "compare n={n} trial={trial} i={i} prompts={}/{count} generated={}/{} same_prefix={shared}",
                            prompt_lengths[i],
                            ids.len(),
                            reference.len()
                        );
                    }
                }
                let rate = total as f64 / sec;
                tps[on as usize][trial - 1] = rate;
                println!(
                    "trial={trial} n={n} {flag}={on} tokens={total} tps={rate:.2} first_us={first:?} {:?}",
                    s.stats
                );
            }
        }
        for on in [false, true] {
            latency[on as usize].report(n, flag, on);
        }
        for xs in &mut tps {
            xs.sort_by(f64::total_cmp);
        }
        let reference = if compared == 0 {
            "no_reference".to_string()
        } else {
            format!(
                "reference_outputs_equal={same}/{compared} prompt_lengths_equal={matched_lengths}/{compared}"
            )
        };
        println!(
            "draft_parity n={n} off={:.2} on={:.2} exact=true {reference}",
            tps[0][1], tps[1][1]
        );
    }
    if fresh {
        println!(
            "sequential cold questions={singles} tokens={:?} off={:.2} on={:.2} exact=true",
            sequential[0].tokens,
            sequential[0].median(),
            sequential[1].median()
        );
    }
}
#[test]
fn latency_uses_actual_output_lengths() {
    let mut latency = Latency::default();
    latency.record(&[5_000, 8_000, 9_000]);
    latency.record(&[6_000]);
    assert_eq!(latency.ttft, [5000, 6000]);
    assert_eq!(latency.end, [9000, 6000]);
    assert_eq!(latency.gaps, [3000, 1000]);
    assert_eq!(latency.tpot, [2000]);
    assert_eq!(percentile(&latency.gaps, 95), 3.);
}

#[test]
fn sequential_rate_uses_total_time_per_trial_before_taking_median() {
    let mut rate = Sequential::default();
    for (trial, seconds) in [2., 6., 3.].into_iter().enumerate() {
        rate.add(trial, 60, seconds);
        rate.add(trial, 20, 1.);
    }
    assert_eq!(rate.median(), 20.);
}
