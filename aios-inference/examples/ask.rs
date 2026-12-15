//! Local console. One process, one trusted workspace. No prompt persistence.
use aios_inference::{
    host::{Policy, Runtime, server_state},
    service::Service,
};
use std::{
    io::{self, BufRead, Write},
    path::Path,
};
fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let policy = match args.get(2).map(String::as_str) {
        Some("cpu") => Policy::Cpu,
        Some("tensor") => Policy::Tensor,
        Some("packed") => Policy::Packed,
        Some("resident") => Policy::Resident,
        Some("auto") => Policy::Auto,
        _ => {
            return Err(io::Error::other(
                "ask MODEL.gguf cpu|auto|resident|packed|tensor [K[/V][+W/A[@start..end]]]",
            ));
        }
    };
    let path = Path::new(&args[1]);
    let (model, mut rt) = if let Some(name) = args.get(3) {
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
    let mut state = server_state();
    let mut service = Service::new(&mut state, model.bytes());
    let mut out = io::stdout().lock();
    for (id, line) in io::stdin().lock().lines().enumerate() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        if let Err(e) = service.submit(1, id as u64, line.as_bytes(), 64) {
            eprintln!("request rejected: {e:?}");
            continue;
        }
        let mut utf8 = Vec::new();
        loop {
            let mut ids = Vec::new();
            if !service.step(&mut rt, |event| ids.extend(event.token)) {
                break;
            }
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
    }
    Ok(())
}
