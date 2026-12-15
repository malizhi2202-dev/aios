//! Fixed-work, cold, disjoint-workspace concurrency sweep. No external model.
use aios_inference::{
    host::{Runtime, server_state, tensor_state},
    service::{Admission, Service, TensorService},
};
use std::{
    path::Path,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
include!("questions.inc");
#[path = "scale/decode.rs"]
mod decode;

const MORE: [&str; 120] = [
    "钟表里的摆锤为什么会有规律地摆动？",
    "给朋友写一张祝贺搬家的短卡片。",
    "怎样把煮熟的鸡蛋剥得更完整？",
    "用简单的话解释云和雾的区别。",
    "Why does a wet towel dry faster in a breeze?",
    "Give a short description of a busy train station.",
    "What makes the seasons change on Earth?",
    "How can I keep notes organized during a meeting?",
    "如何辨别一幅画的冷暖色调？",
    "请解释声音在空气中怎样传播。",
    "为第一次参加读书会的人提几条建议。",
    "简述雨后出现彩虹的原因。",
    "How does a thermos keep tea warm?",
    "Write a short welcoming message to new students.",
    "Explain how a bicycle changes gears.",
    "Why do shadows change direction during the day?",
    "怎样给阳台上的薄荷浇水？",
    "给一座山上的图书馆取名并解释。",
    "讲讲火山岛是怎样形成的。",
    "介绍一种整理旧照片的方法。",
    "What is the purpose of a table of contents?",
    "Explain how bread gets a crisp crust.",
    "Write a paragraph about dawn in a small town.",
    "Why does a metal spoon feel cooler than wood?",
    "下雨天可以和朋友在室内玩什么游戏？",
    "向初学者解释什么是节奏。",
    "为什么有些鸟会迁徙？",
    "用简短的话说明剪纸的特点。",
    "What makes a good ending to a short story?",
    "How do bees communicate with each other?",
    "Why does the moon appear to change shape?",
    "Describe a quiet path through a forest.",
    "如何用手账安排周末的家务？",
    "请为校园音乐会写一句开场白。",
    "为什么夏天的白昼比冬天长？",
    "请讲讲蒸汽和水滴的区别。",
    "How does a camera focus light?",
    "What makes a melody easy to remember?",
    "Explain the difference between a map and a globe.",
    "Write a thank-you note to a helpful neighbor.",
    "种子怎样发芽？",
    "雪为什么是白的？",
    "雨水从哪里来？",
    "沙漠如何形成？",
    "Why do owls hoot?",
    "How do magnets work?",
    "Explain how a kite flies.",
    "Why does ice float?",
    "讲讲潮汐的成因。",
    "怎样写读书笔记？",
    "为什么会打雷？",
    "鱼怎样呼吸？",
    "How do snails move?",
    "Describe a windy beach.",
    "How do plants drink?",
    "Why is the ocean salty?",
    "如何收纳鞋子？",
    "讲讲陶瓷的制作。",
    "怎样烤红薯？",
    "给小猫写首诗。",
    "Explain the water cycle.",
    "How do boats float?",
    "Why do crickets chirp?",
    "What is an eclipse?",
    "怎样整理书架？",
    "解释冰川的形成。",
    "花朵为何有香味？",
    "怎样养护仙人掌？",
    "How are pencils made?",
    "Describe a winter market.",
    "Why do stars twinkle?",
    "How does a sundial work?",
    "怎么练习速写？",
    "讲讲毛笔的特点。",
    "如何制作书签？",
    "为什么会有风？",
    "What is a haiku?",
    "Describe an autumn garden.",
    "How do fans cool us?",
    "Why do apples brown?",
    "如何折纸船？",
    "解释茶叶的生产。",
    "如何为照片构图？",
    "为什么有闰年？",
    "How does a piano work?",
    "Why is grass green?",
    "Explain how a wheel turns.",
    "How do bats navigate?",
    "简述象棋的规则。",
    "怎么种向日葵？",
    "如何写一封家书？",
    "为什么海浪会响？",
    "What is a peninsula?",
    "How are raisins made?",
    "What makes glass clear?",
    "Describe a coral reef.",
    "解释镜子的原理。",
    "云朵为何会移动？",
    "什么是光合作用？",
    "怎样制作果酱？",
    "Why do leaves curl?",
    "How do rabbits dig?",
    "How does a flute work?",
    "Why does soap foam?",
    "怎样学会跳绳？",
    "讲讲稻米的种植。",
    "什么是对称图形？",
    "怎样清洗画笔？",
    "Explain how trains turn.",
    "What is a prime number?",
    "How are noodles made?",
    "Why are bubbles round?",
    "讲讲风筝的历史。",
    "什么是回声？",
    "如何保存鲜花？",
    "怎样观察星空？",
    "How do turtles swim?",
    "How does a pulley work?",
    "What is a sundew?",
    "Describe a spring meadow.",
];
const TOTAL: usize = 96;
fn prompt(i: usize) -> &'static [u8] {
    let k = i % 128;
    if k < 8 { PROMPTS[k] } else { MORE[k - 8] }.as_bytes()
}

fn reference(path: &Path, count: usize) -> Vec<Vec<u32>> {
    isolated(
        path,
        count,
        aios_inference::precision::PrecisionPlan::default(),
    )
}
fn isolated(
    path: &Path,
    count: usize,
    storage: aios_inference::precision::PrecisionPlan,
) -> Vec<Vec<u32>> {
    let (model, mut rt) = Runtime::open_tensor_with_precision(
        path,
        8,
        if storage.has_override() { 6144 } else { 3072 },
        storage,
    )
    .unwrap();
    let mut state = server_state();
    let mut gold = vec![Vec::new(); count];
    for (i, answer) in gold.iter_mut().enumerate() {
        if i % 32 == 0 {
            println!("reference progress={i}/{count}");
        }
        let mut s = Service::new(&mut state, model.bytes());
        s.speculative = false;
        s.submit(i as u64, i as u64, prompt(i), 64).unwrap();
        while s.step(&mut rt, |e| answer.extend(e.token)) {}
        assert!(!answer.is_empty());
    }
    println!(
        "reference isolated={count} greedy_tokens={} model=AIOS",
        gold.iter().map(Vec::len).sum::<usize>()
    );
    gold
}

fn submit(s: &mut TensorService<'_>, i: usize, unique: usize) -> Result<(), Admission> {
    s.submit(1000 + i as u64, i as u64, prompt(i % unique), 64)
}

#[derive(Default)]
struct Run {
    tokens: usize,
    seconds: f64,
    peak: usize,
    decoders: usize,
    retries: usize,
    passes: usize,
    full: usize,
    queue: Vec<u64>,
    ttft: Vec<u64>,
    first_step: Vec<u64>,
    e2e: Vec<u64>,
    gaps: Vec<u64>,
    input: usize,
    proposed: usize,
    accepted: usize,
}
fn quantile(a: &[u64], p: usize) -> f64 {
    percentile(a, p) as f64 / 1000.
}
fn percentile(a: &[u64], p: usize) -> u64 {
    let mut t = a.to_vec();
    t.sort_unstable();
    t[(t.len() * p).div_ceil(100) - 1]
}
impl Run {
    fn wave(
        &mut self,
        svc: &mut TensorService<'_>,
        rt: &mut Runtime,
        gold: &[Vec<u32>],
        width: usize,
        first: usize,
        n: usize,
    ) {
        let mut answers = vec![Vec::with_capacity(64); n];
        let mut done = vec![false; n];
        let mut stamps = vec![0u64; n];
        let mut sent = 0;
        let mut completed = 0;
        let mut filled = 0;
        let mut largest = 0;
        let t = Instant::now();
        while completed < n {
            while sent < n && sent - completed < width {
                let arrival = t.elapsed().as_micros() as u64;
                match submit(svc, first + sent, gold.len()) {
                    Ok(()) => self.queue.push(arrival),
                    Err(Admission::Busy) if sent > completed => {
                        self.retries += 1;
                        break;
                    }
                    e => panic!("could not admit request {sent}: {e:?}"),
                }
                sent += 1;
            }
            if sent - completed == width {
                filled += 1;
            }
            largest = largest.max(sent - completed);
            let step = svc.stats.forwards + 1;
            assert!(svc.step(rt, |e| {
                let i = e.id as usize - first;
                assert!(i < sent && !done[i]);
                let now = t.elapsed().as_micros() as u64;
                if let Some(id) = e.token {
                    if answers[i].is_empty() {
                        self.first_step.push(step as u64);
                        self.ttft.push(now)
                    } else {
                        self.gaps.push(now - stamps[i]);
                    }
                    stamps[i] = now;
                    answers[i].push(id);
                }
                if e.done {
                    done[i] = true;
                    completed += 1;
                    self.e2e.push(now);
                }
            }));
        }
        self.seconds += t.elapsed().as_secs_f64();
        for (i, row) in answers.iter().enumerate() {
            let k = (first + i) % gold.len();
            assert_eq!(row, &gold[k], "width={width} prompt={k}");
            self.tokens += row.len();
        }
        let s = &svc.stats;
        assert_eq!((s.peak, largest, s.requests), (width, width, n));
        assert_eq!(
            (s.prefix_hits, s.shared_tokens, s.history_proposed),
            (0, 0, 0)
        );
        assert_eq!(s.forwards, s.steps);
        assert!(s.first_positions >= width && s.max_positions <= 192);
        self.peak = self.peak.max(s.peak);
        if gold.len() == 128 {
            assert_eq!(
                s.peak_decoders, width,
                "expected a real full-width decode pass"
            );
        }
        self.decoders = self.decoders.max(s.peak_decoders);
        self.passes += s.forwards;
        self.full += filled;
        self.input += s.input_tokens;
        self.proposed += s.proposed;
        self.accepted += s.accepted;
    }
    fn tps(&self) -> f64 {
        self.tokens as f64 / self.seconds
    }
    fn report(&self, kind: &str, trial: usize) {
        assert_eq!(self.ttft.len(), self.e2e.len());
        println!(
            "case={kind} trial={trial} peak={} decoders={} retries={} exact={} input={} tokens={} seconds={:.6} tps={:.2} rps={:.3} forwards={} full_steps={} proposed={} accepted={} queue_p50={:.3} queue_p95={:.3} first_p50={} first_p95={} ttft_p50={:.3} ttft_p95={:.3} itl_p95={:.3} e2e_p50={:.3} e2e_p95={:.3}",
            self.peak,
            self.decoders,
            self.retries,
            self.e2e.len(),
            self.input,
            self.tokens,
            self.seconds,
            self.tps(),
            self.e2e.len() as f64 / self.seconds,
            self.passes,
            self.full,
            self.proposed,
            self.accepted,
            quantile(&self.queue, 50),
            quantile(&self.queue, 95),
            percentile(&self.first_step, 50),
            percentile(&self.first_step, 95),
            quantile(&self.ttft, 50),
            quantile(&self.ttft, 95),
            quantile(&self.gaps, 95),
            quantile(&self.e2e, 50),
            quantile(&self.e2e, 95)
        );
    }
}

fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}
fn stage(path: &Path, width: usize, gold: &[Vec<u32>], fixed: bool) {
    let wide = gold.len() == 128;
    let budget = if wide { 6144 } else { 5120 };
    let open = if fixed {
        Runtime::open_tensor_fixed
    } else {
        Runtime::open_tensor
    };
    let (model, mut rt) = open(path, width, budget).unwrap();
    let mut state = tensor_state();
    let label = if fixed { "control" } else { "stage" };
    println!(
        "{label}={width} start_ms={} kv_mib={} weight_bytes={}",
        now(),
        rt.resident_kv_bytes() >> 20,
        rt.stats.gpu_bytes
    );
    macro_rules! service {
        () => {{
            let mut s = TensorService::new_tensor(&mut state, model.bytes(), &rt).unwrap();
            s.adaptive_prefill = !fixed;
            s
        }};
    }
    {
        let mut svc = service!();
        for i in 0..width {
            submit(&mut svc, i, gold.len()).unwrap();
        }
        assert_eq!(submit(&mut svc, width, gold.len()), Err(Admission::Busy));
        assert!(!svc.cancel(42, 0));
        assert!(svc.cancel(1000, 0));
        submit(&mut svc, width, gold.len()).unwrap();
        assert!(svc.step(&mut rt, |_| {}));
        assert_eq!(svc.stats.peak, width);
        println!(
            "admission={width} extra=busy cancel_and_refill=ok first_positions={}",
            svc.stats.first_positions
        );
    }
    if wide && width == 128 {
        let mut svc = service!();
        let text=b"Why do the seasons change on Earth and why do trees lose their leaves in the fall? Explain the process step by step.";
        for i in 0..width as u64 {
            match svc.submit(i, i, text, 64) {
                Ok(()) => continue,
                Err(Admission::Busy) => {
                    assert!(i > 0 && svc.cancel(0, 0));
                    svc.submit(i, i, text, 64).unwrap();
                    println!("page_pressure={i} extra=busy cancel_and_refill=ok");
                    break;
                }
                e => panic!("reservation probe: {e:?}"),
            }
        }
    }
    let mut warm = Run::default();
    warm.wave(&mut service!(), &mut rt, gold, width, 0, width);
    let total = gold.len() * 2;
    let expected = gold.iter().map(Vec::len).sum::<usize>() * 2;
    for trial in 1..=3 {
        let mut batch = Run::default();
        for first in (0..if wide { width } else { TOTAL }).step_by(width) {
            batch.wave(&mut service!(), &mut rt, gold, width, first, width);
        }
        if wide {
            assert_eq!(
                batch.tokens,
                gold[..width].iter().map(Vec::len).sum::<usize>()
            );
        } else {
            assert_eq!(batch.tokens, expected);
        }
        batch.report(if fixed { "fixed" } else { "waves" }, trial);
        if fixed {
            continue;
        }
        let mut burst = Run::default();
        burst.wave(&mut service!(), &mut rt, gold, width, 0, total);
        assert_eq!(burst.tokens, expected);
        burst.report("burst", trial);
    }
    rt.report();
    println!("PASS {label}={width} end_ms={}", now());
}

fn main() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}
fn run() {
    let file = std::env::args().nth(1).expect("model");
    let path = Path::new(&file);
    let arg = std::env::args().nth(2);
    if arg.as_deref() == Some("--shared") {
        return decode::shared_test(path);
    }
    if matches!(arg.as_deref(), Some("--capture" | "--decode")) {
        let file = std::env::args().nth(3).expect("reference file");
        if arg.as_deref() == Some("--capture") {
            decode::capture(path, Path::new(&file));
        } else {
            decode::bench(path, Path::new(&file));
        }
        return;
    }
    let only = arg
        .as_deref()
        .filter(|&s| s != "--wide")
        .map(|s| s.parse::<usize>().expect("width"));
    let wide = arg.as_deref() == Some("--wide") || only.is_some_and(|n| n > 48);
    let widths = if wide {
        [64, 80, 96, 128]
    } else {
        [8, 16, 32, 48]
    };
    assert!(
        only.is_none_or(|n| widths.contains(&n)),
        "unsupported width"
    );
    let gold = reference(path, if wide { 128 } else { 48 });
    for width in widths {
        if only.is_none_or(|n| n == width) {
            if wide {
                stage(path, width, &gold, true);
            }
            stage(path, width, &gold, false);
        }
    }
}

#[test]
fn workload_is_balanced_and_has_distinct_prompts() {
    use std::collections::HashSet;
    assert_eq!((0..128).map(prompt).collect::<HashSet<_>>().len(), 128);
    for b in [8, 16, 32, 48] {
        assert_eq!(TOTAL % b, 0);
        for start in (0..TOTAL).step_by(b) {
            assert_eq!(
                (start..start + b).map(prompt).collect::<HashSet<_>>().len(),
                b
            );
        }
    }
    assert_eq!(quantile(&[10_000, 2_000, 1_000, 3_000], 50), 2.);
    assert_eq!(quantile(&[10_000, 2_000, 1_000, 3_000], 95), 10.);
}
