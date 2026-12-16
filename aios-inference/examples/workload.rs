//! Run a saved tools/New-InferenceSet.cjs workload. Measurements exclude file I/O.
#[cfg(not(all(windows, feature = "host")))]
fn main() {}
#[cfg(all(windows, feature = "host"))]
fn main() {
    use aios_inference::{
        host::{Policy, Runtime, server_state, tensor_state},
        service::Service,
    };
    use std::{env, fs, path::Path, time::Instant};
    struct Case<'a> {
        batch: usize,
        id: usize,
        workspace: u64,
        limit: usize,
        text: &'a str,
    }

    fn measure<const N: usize>(
        rt: &mut Runtime,
        mut s: Service<'_, N>,
        rows: &[Case],
        round: usize,
    ) {
        let mut ids = vec![Vec::with_capacity(64); rows.len()];
        let mut stamps = vec![Vec::with_capacity(64); rows.len()];
        let mut finish = vec![None; rows.len()];
        let mut inputs = vec![0; rows.len()];
        let mut hits = vec![0; rows.len()];
        let mut logs = Vec::new();
        for batch in 0..=11 {
            let warm = batch == 0;
            let repeat = batch == 11;
            let group: Vec<_> = rows
                .iter()
                .filter(|r| {
                    if warm {
                        r.batch == 8
                    } else if repeat {
                        r.id == 1
                    } else {
                        r.batch + 1 == batch
                    }
                })
                .collect();
            assert!(!group.is_empty() && group.len() <= 8);
            let before = (
                s.stats.forwards,
                s.stats.evaluated_positions,
                s.stats.template_saved,
            );
            let start = Instant::now();
            for r in &group {
                let prior = (s.stats.input_tokens, s.stats.shared_tokens);
                s.submit(
                    if warm {
                        1000 + r.id as u64
                    } else {
                        r.workspace
                    },
                    r.id as u64,
                    r.text.as_bytes(),
                    if warm { 8 } else { r.limit },
                )
                .unwrap();
                inputs[r.id] = s.stats.input_tokens - prior.0;
                hits[r.id] = s.stats.shared_tokens - prior.1;
            }
            while s.step(rt, |e| {
                let i = e.id as usize;
                let t = start.elapsed().as_micros();
                assert!(finish[i].is_none());
                if let Some(token) = e.token {
                    stamps[i].push(t);
                    ids[i].push(token);
                }
                if e.done {
                    finish[i] = Some(t);
                }
            }) {}
            let micros = start.elapsed().as_micros();
            for r in group {
                let i = r.id;
                let end = finish[i].take().expect("unfinished request");
                if !warm {
                    let mut bytes = Vec::new();
                    for &token in &ids[i] {
                        let mut piece = [0; 256];
                        let k = s.decode(&[token], &mut piece).unwrap();
                        bytes.extend_from_slice(&piece[..k]);
                    }
                    let stop = if ids[i].len() == r.limit {
                        "limit"
                    } else {
                        "eos"
                    };
                    logs.push(format!(
                        "ROW\t{round}\t{batch}\t{i}\t{}\t{}\t{stop}\t{micros}\t{end}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}",
                        inputs[i],
                        hits[i],
                        s.stats.forwards - before.0,
                        s.stats.evaluated_positions - before.1,
                        s.stats.template_saved - before.2,
                        ids[i],
                        stamps[i],
                        String::from_utf8_lossy(&bytes)
                    ));
                }
                ids[i].clear();
                stamps[i].clear();
            }
        }
        println!("{}", logs.join("\n"));
    }
    let args: Vec<_> = env::args().collect();
    let mode = args[2].as_str();
    let policy = match mode {
        "cpu" => Policy::Cpu,
        "tensor" => Policy::Tensor,
        "packed" => Policy::Packed,
        _ => panic!("workload MODEL cpu|packed|tensor SET.tsv [rounds]"),
    };
    let source = fs::read_to_string(&args[3]).unwrap();
    let rows: Vec<_> = source
        .lines()
        .skip(1)
        .enumerate()
        .map(|(i, line)| {
            let v: Vec<_> = line.split('\t').collect();
            assert_eq!(v.len(), 7);
            assert_eq!(i, v[1].parse::<usize>().unwrap());
            Case {
                batch: v[0].parse().unwrap(),
                id: i,
                workspace: v[2].parse().unwrap(),
                limit: v[3].parse().unwrap(),
                text: v[6],
            }
        })
        .collect();
    assert_eq!(rows.len(), 32);
    let (model, mut rt) = Runtime::open(Path::new(&args[1]), policy, 4096, 3072, 3).unwrap();
    eprintln!("mode={mode} kv_bytes={}", rt.resident_kv_bytes());
    let rounds = args.get(4).map_or(1, |s| s.parse::<usize>().unwrap());
    if mode == "tensor" || mode == "packed" {
        let mut state = tensor_state();
        for round in 0..rounds {
            let s = Service::<0>::new_device(&mut state, model.bytes(), &rt).unwrap();
            measure(&mut rt, s, &rows, round);
        }
    } else {
        let mut state = server_state();
        for round in 0..rounds {
            measure(
                &mut rt,
                Service::new(&mut state, model.bytes()),
                &rows,
                round,
            );
        }
    }
    rt.report();
}
