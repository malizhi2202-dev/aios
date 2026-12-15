//! Single machine benchmark, one trusted workspace per independent request.
#[cfg(not(feature = "host"))]
fn main() {}
#[cfg(feature = "host")]
fn main() {
    use aios_inference::{
        host::{Policy, Runtime, server_state},
        service::Service,
    };
    use std::{path::Path, time::Instant};
    let args: Vec<_> = std::env::args().collect();
    let mode = &args[2];
    let policy = match mode.as_str() {
        "cpu" => Policy::Cpu,
        "tensor" => Policy::Tensor,
        "packed" => Policy::Packed,
        _ => panic!("report MODEL cpu|packed|tensor [1,2,4,8] [rounds]"),
    };
    let (model, mut rt) = Runtime::open(Path::new(&args[1]), policy, 4096, 3072, 3).unwrap();
    let mut state = server_state();
    let mut qs = [
        "为什么白天的天空是蓝色的？",
        "请写一段关于城市绿地如何缓解热岛效应的论文摘要，限四十字。",
        "请给小朋友讲一个关于月亮的故事。",
        "如何让一段文字读起来更清晰？",
        "Explain why bread rises when it is baked.",
        "What is the difference between a river and a lake?",
        "Write a brief invitation to a neighborhood picnic.",
        "How does a compass work?",
    ];
    let rounds: usize = args.get(4).map_or(3, |a| a.parse().unwrap());
    for width in args.get(3).map_or("1,2,4,8", String::as_str).split(',') {
        let n: usize = width.parse().unwrap();
        assert!((1..=8).contains(&n));
        if n > 1 {
            qs[1] = "用两句话解释为什么树叶会变黄。";
        } else {
            qs[1] = "请写一段关于城市绿地如何缓解热岛效应的论文摘要，限四十字。";
        }
        for round in 0..=rounds {
            for offset in 0..if n == 1 { 2 } else { 1 } {
                let mut service = Service::new(&mut state, model.bytes());
                let mut ids = vec![Vec::new(); n];
                let mut stamps = vec![Vec::new(); n];
                let before = (rt.stats.cpu_rows, rt.stats.gpu_rows);
                let start = Instant::now();
                for i in 0..n {
                    service
                        .submit(
                            i as u64 + 1,
                            i as u64,
                            qs[offset + i].as_bytes(),
                            if round == 0 { 8 } else { 64 },
                        )
                        .unwrap();
                }
                while service.step(&mut rt, |e| {
                    if let Some(token) = e.token {
                        stamps[e.id as usize].push(start.elapsed().as_micros());
                        ids[e.id as usize].push(token);
                    }
                }) {}
                let time = start.elapsed().as_micros();
                let cpu = rt.stats.cpu_rows - before.0;
                let gpu = rt.stats.gpu_rows - before.1;
                if mode == "cpu" {
                    assert!(cpu > 0 && gpu == 0)
                } else {
                    assert!(gpu > 0)
                }
                let s = &service.stats;
                assert_eq!(s.peak, n);
                assert_eq!(s.prefix_hits, 0);
                for i in 0..n {
                    let mut bytes = Vec::new();
                    for id in &ids[i] {
                        let mut piece = [0u8; 256];
                        let k = service.decode(&[*id], &mut piece).unwrap();
                        bytes.extend_from_slice(&piece[..k]);
                    }
                    let answer = String::from_utf8_lossy(&bytes);
                    println!(
                        "ROW\t{mode}\t{n}\t{round}\t{}\t{time}\t{}\t{cpu}\t{gpu}\t{}\t{}\t{:?}\t{:?}\t{}\t{}",
                        offset + i,
                        s.input_tokens,
                        s.forwards,
                        s.accepted,
                        ids[i],
                        stamps[i],
                        qs[offset + i],
                        answer
                            .replace('\\', "\\\\")
                            .replace('\n', "\\n")
                            .replace('\r', "\\r")
                            .replace('\t', "\\t")
                    );
                }
            }
        }
    }
    rt.report();
}
