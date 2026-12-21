//! Model-independent token interface. One model per process, one request per line.
use aios_inference_lab::{host::generic::GenericModel, precision::KvStorage, run_qwen4};
use std::{
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

const USAGE: &str = "aios-lab generate MODEL MAX_NEW THREADS [STOP_ID,...]\n\
    One whitespace-separated token ID sequence per line. Separate fixed-length batch lanes with |.\n\
    AIOS_LAB_GGUF_DX12=off|head|verify. Use trusted local weights only.\n\
    aios-lab waves|decode SOURCE CACHE ...  (Qwen4 35B native path)";

fn bounded(s: &str, max: usize, name: &str) -> Result<usize, String> {
    s.parse()
        .ok()
        .filter(|n| (1..=max).contains(n))
        .ok_or_else(|| format!("{name} must be in 1..={max}"))
}

fn ids<'a>(parts: impl Iterator<Item = &'a str>, vocab: usize) -> Result<Vec<u32>, String> {
    parts
        .map(|p| {
            p.parse::<u32>()
                .ok()
                .filter(|&id| (id as usize) < vocab)
                .ok_or_else(|| format!("invalid token ID {p} for vocabulary {vocab}"))
        })
        .collect()
}

fn generate(args: &[String]) -> Result<(), String> {
    let [path, max, threads, rest @ ..] = args else {
        return Err(USAGE.into());
    };
    if rest.len() > 1 {
        return Err(USAGE.into());
    }
    let max = bounded(max, 131072, "MAX_NEW")?;
    let threads = bounded(threads, 64, "THREADS")?;
    let mode = std::env::var("AIOS_LAB_GGUF_DX12").unwrap_or_else(|_| "off".into());
    if !matches!(mode.as_str(), "off" | "head" | "verify") {
        return Err("AIOS_LAB_GGUF_DX12 must be off, head or verify".into());
    }
    let timed = std::env::var("AIOS_LAB_TIMING").as_deref() == Ok("1");
    let load = Instant::now();
    let mut model = GenericModel::open_auto(Path::new(path), KvStorage::Fp16, None, threads)?;
    let vocab = model.config.vocab_size;
    let context = model.config.context_length;
    let stops = match rest.first() {
        Some(s) => ids(s.split(','), vocab)?,
        None => vec![],
    };
    let packed = model.repack_fast();
    let backend = if mode == "off" {
        "cpu"
    } else {
        model.enable_dx_head(mode == "verify")?;
        "cpu+dx12"
    };
    if timed {
        eprintln!("load_ns={}", load.elapsed().as_nanos())
    }
    eprintln!(
        "ready backend={backend} format={:?} arch={} layers={} hidden={} vocab={vocab} context={context} threads={threads} kv=fp16 repacked={packed}",
        model.format, model.config.arch, model.config.num_layers, model.config.hidden_size
    );
    let mut out = io::stdout().lock();
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        if line.contains('|') {
            let lanes = line.split('|').count();
            if !(2..=8).contains(&lanes) || !stops.is_empty() {
                return Err("batch requires 2..8 lanes and no stop IDs".into());
            }
            let rows = line
                .split('|')
                .map(|s| ids(s.split_whitespace(), vocab))
                .collect::<Result<Vec<_>, _>>()?;
            if rows.iter().any(|r| r.is_empty() || r.len() + max > context) {
                return Err(format!(
                    "line {} empty lane or exceeds context {context}",
                    i + 1
                ));
            }
            let prompts: Vec<_> = rows.iter().map(Vec::as_slice).collect();
            let start = Instant::now();
            let (output, _) = model.generate_batch_concurrent(&prompts, &vec![max; lanes])?;
            if timed {
                eprintln!("batch={} total_ns={}", lanes, start.elapsed().as_nanos());
            }
            writeln!(
                out,
                "{{\"batch\":{lanes},\"stop\":\"limit\",\"ids\":{output:?}}}"
            )
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
            continue;
        }
        let prompt = ids(line.split_whitespace(), vocab)?;
        if prompt.len() + max > context {
            return Err(format!("line {} exceeds context {context}", i + 1));
        }
        let start = Instant::now();
        model.reset();
        let mut next = model.prefill_greedy(&prompt)?;
        let first = start.elapsed();
        let mut gaps = Vec::new();
        let mut last = first;
        let mut output = Vec::with_capacity(max);
        let stop = loop {
            output.push(next);
            if stops.contains(&next) {
                break "eos";
            }
            if output.len() == max {
                break "limit";
            }
            next = model.forward_batch_greedy(&[next], prompt.len() + output.len() - 1)?[0];
            if timed {
                let elapsed = start.elapsed();
                gaps.push((elapsed - last).as_nanos());
                last = elapsed;
            }
        };
        if timed {
            eprintln!("first_ns={} gaps_ns={gaps:?}", first.as_nanos());
        }
        writeln!(
            out,
            "{{\"input\":{},\"stop\":\"{stop}\",\"ids\":{output:?}}}",
            prompt.len()
        )
        .and_then(|_| out.flush())
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        None | Some("--help" | "-h") => println!("{USAGE}"),
        Some("generate") => return generate(&args[2..]),
        Some("waves") if args.len() == 6 && matches!(args[5].as_str(), "1" | "2" | "4" | "8") => {
            run_qwen4(args)
        }
        Some("decode") if (4..=5).contains(&args.len()) => run_qwen4(args),
        _ => return Err(USAGE.into()),
    }
    Ok(())
}

fn main() -> Result<(), String> {
    run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_limits_and_token_bounds() {
        assert!(bounded("0", 64, "threads").is_err());
        assert!(bounded("65", 64, "threads").is_err());
        assert_eq!(bounded("64", 64, "threads"), Ok(64));
        assert_eq!(ids("0 31".split_whitespace(), 32), Ok(vec![0, 31]));
        for s in ["-1", "32", "1,", "abc"] {
            assert!(ids(s.split(','), 32).is_err());
        }
    }
}
