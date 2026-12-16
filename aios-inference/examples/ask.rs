//! Local console. One process, one trusted workspace. No prompt persistence.
use aios_inference::{
    host::{Policy, Runtime, server_state, tensor_state},
    service::Service,
};
use std::{
    io::{self, BufRead, IsTerminal, Write},
    path::Path,
    time::Instant,
};
fn main() -> io::Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    let stats = args.last().is_some_and(|s| s == "--stats");
    if stats {
        args.pop();
    }
    let policy = match args.get(2).map(String::as_str) {
        Some("cpu") => Policy::Cpu,
        Some("tensor") => Policy::Tensor,
        Some("packed") => Policy::Packed,
        Some("resident") => Policy::Resident,
        Some("auto") => Policy::Auto,
        _ => {
            return Err(io::Error::other(
                "ask MODEL.gguf cpu|auto|resident|packed|tensor [K[/V][+W/A[@start..end]]] [--stats]",
            ));
        }
    };
    let path = Path::new(&args[1]);
    let (model, rt) = if let Some(name) = args.get(3) {
        if !matches!(policy, Policy::Tensor) || args.len() != 4 {
            return Err(io::Error::other(
                "one precision plan is supported in tensor mode only",
            ));
        }
        let plan = name
            .parse::<aios_inference::precision::PrecisionPlan>()
            .map_err(io::Error::other)?;
        let pair =
            Runtime::open_tensor_with_precision(path, aios_inference::MAX_CONCURRENT, 6144, plan)?;
        eprintln!(
            "plan={plan:?} weight_bytes={} kv_bytes={}",
            pair.1.stats.gpu_bytes,
            pair.1.resident_kv_bytes()
        );
        pair
    } else {
        Runtime::open(path, policy, 4096, 3072, 3)?
    };
    let mode = args[2].as_str();
    if matches!(mode, "tensor" | "packed") {
        let mut state = tensor_state();
        let service = Service::<0>::new_device(&mut state, model.bytes(), &rt)
            .ok_or_else(|| io::Error::other("invalid console device KV capacity"))?;
        console(rt, service, path, mode, stats)
    } else {
        let mut state = server_state();
        console(rt, Service::new(&mut state, model.bytes()), path, mode, stats)
    }
}

fn console<const N: usize>(
    mut rt: Runtime,
    mut service: Service<'_, N>,
    path: &Path,
    mode: &str,
    stats: bool,
) -> io::Result<()> {
    let mut out = io::stdout().lock();
    let interactive = io::stdin().is_terminal();
    if stats {
        let backend = match mode {
            "cpu" => format!("CPU / {} threads", rt.cpu_threads()),
            "tensor" => "GPU / CUDA Tensor".to_owned(),
            "packed" => "GPU / CUDA Packed".to_owned(),
            _ => mode.to_owned(),
        };
        writeln!(
            out,
            "AIOS Inference  |  {}  |  {backend}",
            std::env::consts::OS
        )?;
        writeln!(
            out,
            "Model: {}  |  Output limit: 64 tokens",
            path.file_name().unwrap_or_default().to_string_lossy()
        )?;
    }
    let mut input = io::stdin().lock().lines().enumerate();
    loop {
        if stats && interactive {
            write!(out, "\nYou > ")?;
            out.flush()?;
        }
        let Some((id, line)) = input.next() else {
            break;
        };
        let line = line?;
        if line.is_empty() {
            continue;
        }
        if stats && !interactive {
            writeln!(out, "\nYou > {line}")?;
        }
        let before = (rt.stats.cpu_rows, rt.stats.gpu_rows);
        let mut first = None;
        let mut count = 0usize;
        let start = Instant::now();
        if let Err(e) = service.submit(1, id as u64, line.as_bytes(), 64) {
            eprintln!("request rejected: {e:?}");
            continue;
        }
        if stats {
            write!(out, "AI  > ")?;
            out.flush()?;
        }
        let mut utf8 = Vec::new();
        loop {
            let mut ids = Vec::new();
            if !service.step(&mut rt, |event| {
                if let Some(token) = event.token {
                    if stats && first.is_none() {
                        first = Some(start.elapsed());
                    }
                    ids.push(token);
                }
            }) {
                break;
            }
            count += ids.len();
            for id in ids {
                let mut bytes = [0u8; 256];
                let n = service
                    .decode(&[id], &mut bytes)
                    .ok_or_else(|| io::Error::other("token decode failed"))?;
                utf8.extend_from_slice(&bytes[..n]);
                let len = match std::str::from_utf8(&utf8) {
                    Ok(_) => utf8.len(),
                    Err(e) if e.error_len().is_none() => e.valid_up_to(),
                    Err(_) => {
                        out.write_all(String::from_utf8_lossy(&utf8).as_bytes())?;
                        utf8.clear();
                        0
                    }
                };
                out.write_all(&utf8[..len])?;
                utf8.drain(..len);
            }
            out.flush()?;
        }
        writeln!(out, "{}", String::from_utf8_lossy(&utf8))?;
        if stats {
            out.flush()?;
            let elapsed = start.elapsed().as_secs_f64();
            let ttft = first.map_or("n/a".to_owned(), |d| {
                format!("{:.1} ms", d.as_secs_f64() * 1000.0)
            });
            let stop = if count == 64 { "limit" } else { "done" };
            writeln!(
                out,
                "[{stop}]  {count} tokens  |  TTFT {ttft}  |  {elapsed:.3} s  |  {:.2} tok/s (overall)",
                count as f64 / elapsed
            )?;
            writeln!(
                out,
                "Projection rows: CPU {}  /  GPU {}",
                rt.stats.cpu_rows - before.0,
                rt.stats.gpu_rows - before.1
            )?;
        }
    }
    Ok(())
}
