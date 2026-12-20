use super::{GenericModel, Instant, KvStorage, Path};
use std::io::{self, BufRead, Write};

fn report(model: &GenericModel, role: &str, preload: bool) -> Result<(), String> {
    let (valid, total) = model.gguf_weight_pages(preload)?;
    println!(
        "pages pid={} role={role} valid={valid} total={total}",
        std::process::id()
    );
    Ok(())
}

fn open(path: &str, threads: usize, role: &str) -> Result<GenericModel, String> {
    let mut m = GenericModel::open(Path::new(path), KvStorage::Fp16, None, threads)?;
    let packed = m.repack_fast();
    m.cache_prefix(&[151644, 872, 198])?;
    println!("loaded role={role} packed={packed} threads={threads} prefix=3");
    Ok(m)
}

/// Trusted local Qwen3 GGUFs. One line is one independent request or a
/// pipe-separated batch. A blank line samples resident pages between batches.
pub fn run(args: &[String]) -> Result<(), String> {
    let started = Instant::now();
    let [_, _, path, limit, threads, rest @ ..] = args else {
        return Err("guide resident MODEL MAX_NEW THREADS [DRAFT]".into());
    };
    let limit: usize = limit.parse().map_err(|_| "invalid limit")?;
    let threads: usize = threads.parse().map_err(|_| "invalid thread count")?;
    if !(1..=2000).contains(&limit) || !(1..=64).contains(&threads) || rest.len() > 1 {
        return Err("invalid resident parameters".into());
    }
    let mut model = open(path, threads, "target")?;
    let mut draft = rest
        .first()
        .map(|p| open(p, threads, "draft"))
        .transpose()?;
    if draft
        .as_ref()
        .is_some_and(|d| d.config.vocab_size != model.config.vocab_size)
    {
        return Err("incompatible draft vocabulary".into());
    }
    let mut policy = crate::host::AutoPreload::default();
    let mode = std::env::var("AIOS_GGUF_PRELOAD").unwrap_or_else(|_| "auto".into());
    let preload = match mode.as_str() {
        "auto" => model.warm_gguf(draft.as_ref(), &mut policy)?,
        "0" | "off" => false,
        "1" | "on" => true,
        _ => return Err("AIOS_GGUF_PRELOAD expects auto, 0/off or 1/on".into()),
    };
    report(&model, "target", mode != "auto" && preload)?;
    if let Some(d) = &draft {
        report(d, "draft", mode != "auto" && preload)?;
    }
    println!(
        "ready pid={} preload={preload} seconds={:.6}",
        std::process::id(),
        started.elapsed().as_secs_f64()
    );
    io::stdout().flush().map_err(|e| e.to_string())?;
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            report(&model, "target", false)?;
            if let Some(d) = &draft {
                report(d, "draft", false)?;
            }
            continue;
        }
        let items: Vec<Vec<u32>> = line
            .split('|')
            .map(|s| s.split_whitespace().map(str::parse).collect())
            .collect::<Result<_, _>>()
            .map_err(|_| "invalid token ID")?;
        if items.len() > 8
            || items.iter().any(|p| {
                p.len() <= 3
                    || p.len() + limit > 2048
                    || !p.starts_with(&[151644, 872, 198])
                    || p.iter().any(|&t| t as usize >= model.config.vocab_size)
            })
        {
            return Err("invalid Qwen3 batch".into());
        }
        if mode == "auto" && !policy.complete() {
            model.warm_gguf(draft.as_ref(), &mut policy)?;
        }
        let rows: Vec<_> = items.iter().map(Vec::as_slice).collect();
        let start = Instant::now();
        let (mode, outputs) = if rows.len() > 1 {
            (
                "batch",
                model
                    .generate_batch_concurrent(&rows, &vec![limit; rows.len()])?
                    .0,
            )
        } else if let Some(d) = draft.as_mut() {
            (
                "draft",
                vec![model.generate_draft_verified(d, rows[0], limit, 3)?.0],
            )
        } else {
            ("spec", vec![model.generate_greedy(rows[0], limit, true)?.0])
        };
        println!(
            "result mode={mode} seconds={:.8} ids={outputs:?}",
            start.elapsed().as_secs_f64()
        );
        io::stdout().flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
