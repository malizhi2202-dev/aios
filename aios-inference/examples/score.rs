//! Summarize matched 24-in, 64-out samples. Missing data is never a pass.
use std::{fs, path::Path};
fn percentile(xs: &[f64], p: usize) -> f64 {
    let mut v = xs.to_vec();
    assert!(!v.is_empty());
    v.sort_by(f64::total_cmp);
    v[(v.len() * p).div_ceil(100) - 1]
}
fn report(log: &str, name: &str, n: usize, check: bool) -> f64 {
    let mut totals = vec![];
    let mut ttft = vec![];
    let mut itl = vec![];
    let mut tpot = vec![];
    let mut end = vec![];
    let mut per_request = vec![];
    for trial in 1..=3 {
        let prefix = format!("trial={trial} n={n} ");
        let mut rows = log.lines().filter(|l| l.starts_with(&prefix));
        let line = rows.next().expect("missing trial");
        assert!(rows.next().is_none());
        if check {
            assert!(
                line.contains("exact=true")
                    && line.contains("shared_tokens: 0,")
                    && line.contains(&format!("peak: {n},"))
            );
        }
        let sec: f64 = line
            .split_once("seconds=")
            .unwrap()
            .1
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap();
        totals.push(64. * n as f64 / sec);
        for j in 0..n {
            let tag = format!("timing {trial} {n} {j} [");
            let mut hits = log.lines().filter_map(|l| l.strip_prefix(&tag));
            let v: Vec<f64> = hits
                .next()
                .expect("missing timing")
                .strip_suffix(']')
                .unwrap()
                .split(", ")
                .map(|t| t.parse::<f64>().unwrap() / 1000.)
                .collect();
            assert!(
                hits.next().is_none() && v.len() == 64 && v[0] > 0. && v[63] <= 1000. * sec + 0.01
            );
            for pair in v.windows(2) {
                assert!(pair[1] >= pair[0]);
                itl.push(pair[1] - pair[0]);
            }
            ttft.push(v[0]);
            tpot.push((v[63] - v[0]) / 63.);
            end.push(v[63]);
            per_request.push(64000. / v[63]);
        }
    }
    let rate = percentile(&totals, 50);
    println!(
        "|{name}|{n}|{}|{rate:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|{:.2}|",
        end.len(),
        rate / 64.,
        percentile(&per_request, 50),
        percentile(&ttft, 50),
        percentile(&ttft, 95),
        percentile(&tpot, 50),
        tpot.iter().sum::<f64>() / tpot.len() as f64,
        percentile(&itl, 95),
        percentile(&end, 50),
        percentile(&end, 95),
        percentile(&end, 99)
    );
    rate
}
// Frozen inputs from docs/AIOS-Qwen-concurrency.md. This score tool only
// reads local files. An estimate never enters the local acceptance ratios.
fn weight_estimate(rate: f64) -> f64 {
    rate * (384.0 / 4800.0) * (8_044_936_192.0 / 2_491_323_904.0)
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let engine = fs::read_to_string(&args[1]).unwrap();
    let dir = Path::new(&args[2]);
    println!(
        "|引擎|并发|完成请求|总 token/s|请求/s|每路 token/s|首字 P50|首字 P95|TPOT P50|TPOT 均值|ITL P95|全程 P50|全程 P95|全程 P99|"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut rates = Vec::new();
    for n in [1, 2, 4, 8] {
        let base = fs::read_to_string(dir.join(format!("llama-trials-{n}.log"))).unwrap();
        let b = report(&base, "llama.cpp", n, false);
        let a = report(&engine, "AIOS", n, true);
        rates.push((n, a, b));
    }
    println!("\n各档吞吐对照和最低目标（token/s）\n");
    for (n, a, b) in rates {
        println!(
            "- {n} 路为 {:.3}×，2× 需 {:.2}，4× 需 {:.2}",
            a / b,
            2. * b,
            4. * b
        );
    }
    println!(
        "\n仅统计三轮流式短请求。延迟单位为毫秒，分位数按最近秩计算。首字指第一个输出 token。每路速度含等待。TPOT 排除首字。全程截至最后一个 token。样本量不足以估计稳定的尾延迟。"
    );
    println!("\n### 外部参照（固定估算，不参与同机验收）\n");
    println!("|引擎|H200 BF16 公开 token/s|仅按带宽折算|再按 Q4_K_M 权重大小折算|");
    println!("|---|---:|---:|---:|");
    for (name, base) in [("vLLM", 2076.00), ("SGLang", 2078.32), ("中点", 2077.16)] {
        println!(
            "|{name}|{base:.2}|{:.2}|{:.2}|",
            base * 384. / 4800.,
            weight_estimate(base)
        );
    }
    println!(
        "\n[原始对照](https://github.com/sgl-project/sglang/pull/43551) 采用 64 路、8192 输入和 1024 输出。估算假设吞吐受权重读取限制，带宽效率和每步产出相同，忽略 KV 流量及反量化开销。"
    );
    println!(
        "\nllama.cpp 取自存档的同机实测。外部折算值无法验证长上下文、并发、延迟或真实带宽，整体验收仍未通过。"
    );
}
#[test]
fn nearest_rank() {
    assert_eq!(percentile(&[1., 4., 2.], 50), 2.);
    assert_eq!(percentile(&[1., 4., 2.], 99), 4.);
}
#[test]
fn frozen_estimates_use_unrounded_weight_ratio() {
    for (source, expected) in [(2076., 536.30), (2078.32, 536.90), (2077.16, 536.60)] {
        assert!((weight_estimate(source) - expected).abs() < 0.005);
    }
}
