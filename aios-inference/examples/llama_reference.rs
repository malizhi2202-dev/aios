//! Localhost-only comparison client. No model or prompt is sent off the machine.
include!("questions.inc");
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::Barrier,
    time::{Duration, Instant},
};
fn request(
    port: u16,
    start: usize,
    limit: usize,
    barrier: &Barrier,
    live: bool,
    general: bool,
) -> (String, Vec<u128>, usize) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(200)))
        .unwrap();
    // Both prompt sources are compile-time test fixtures.
    let prompt = if general {
        PROMPTS[start - 1].to_string()
    } else {
        format!("Write the integers from {start} to 100, separated by commas.")
    };
    assert!(!prompt.contains(['"', '\\', '\n']));
    let body = format!(
        r#"{{"prompt":"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n","n_predict":{limit},"return_tokens":true,"cache_prompt":false,"temperature":0,"top_k":1,"repeat_penalty":1.0,"seed":123,"stream":{live}}}"#
    );
    barrier.wait();
    let start_time = Instant::now();
    write!(stream,"POST /completion HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    if live {
        let mut input = BufReader::new(stream);
        let mut line = String::new();
        input.read_line(&mut line).unwrap();
        assert!(line.starts_with("HTTP/1.1 200"), "{line}");
        let mut chunked = false;
        loop {
            line.clear();
            assert!(input.read_line(&mut line).unwrap() > 0);
            if line.trim().is_empty() {
                break;
            }
            chunked |= line.to_lowercase().contains("transfer-encoding: chunked");
        }
        let mut buffer = String::new();
        let mut events = Vec::new();
        let mut ids = Vec::new();
        loop {
            line.clear();
            if input.read_line(&mut line).unwrap() == 0 {
                break;
            }
            if chunked {
                let size = usize::from_str_radix(line.trim(), 16).unwrap();
                if size == 0 {
                    break;
                }
                let mut data = vec![0; size + 2];
                input.read_exact(&mut data).unwrap();
                buffer.push_str(std::str::from_utf8(&data[..size]).unwrap());
            } else {
                buffer.push_str(&line)
            }
            while let Some(end) = buffer.find('\n') {
                let record = buffer.drain(..=end).collect::<String>().replace(' ', "");
                if !record.starts_with("data:") {
                    continue;
                }
                if let Some((_, tail)) = record.split_once("\"tokens\":[") {
                    let tokens = tail.split_once(']').unwrap().0;
                    if !tokens.is_empty() {
                        for id in tokens.split(',') {
                            ids.push(id.parse::<u32>().unwrap());
                            events.push(start_time.elapsed().as_micros());
                        }
                    }
                }
                if record.contains("\"stop\":true") {
                    assert!(
                        (general || record.contains("\"prompt_n\":24"))
                            && record.contains("\"cache_n\":0"),
                        "{record}"
                    );
                    if general {
                        if matches!(ids.last(), Some(151643 | 151645)) {
                            ids.pop();
                            events.pop();
                        }
                        assert!(!ids.is_empty() && ids.len() <= limit);
                        let n = record
                            .split_once("\"prompt_n\":")
                            .unwrap()
                            .1
                            .split(|c: char| !c.is_ascii_digit())
                            .next()
                            .unwrap();
                        return (
                            // A streamed event may finish a multi-token UTF-8 character
                            // and omit its initial token IDs. Never use this as the
                            // complete greedy reference, even when the counts agree.
                            format!(
                                "{{\"prompt_n\":{n},\"stream_only\":true,\"tokens\":{:?}}}",
                                ids
                            )
                            .replace(' ', ""),
                            events,
                            ids.len(),
                        );
                    }
                    assert_eq!(ids.len(), limit, "{record}");
                    return (
                        format!("{{\"tokens\":{:?}}}", ids).replace(' ', ""),
                        events,
                        ids.len(),
                    );
                }
            }
        }
        panic!("incomplete stream");
    }
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
    let result = reply.split_once("\r\n\r\n").unwrap().1;
    let compact = result.replace(' ', "");
    if general {
        assert!(compact.contains("\"cache_n\":0"));
        let number = |key: &str| -> usize {
            compact
                .split_once(key)
                .unwrap()
                .1
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap()
                .parse()
                .unwrap()
        };
        let count = number("\"prompt_n\":");
        let predicted = number("\"predicted_n\":");
        let mut ids: Vec<u32> = compact
            .split_once("\"tokens\":[")
            .unwrap()
            .1
            .split_once(']')
            .unwrap()
            .0
            .split(',')
            .map(|v| v.parse().unwrap())
            .collect();
        if matches!(ids.last(), Some(151643 | 151645)) {
            ids.pop();
        }
        assert!(!ids.is_empty() && ids.len() <= limit);
        assert!(
            ids.len() == predicted
                || (ids.len() + 1 == predicted && compact.contains("\"stop_type\":\"eos\"")),
            "{result}"
        );
        return (
            format!("{{\"prompt_n\":{count},\"tokens\":{:?}}}", ids).replace(' ', ""),
            vec![],
            ids.len(),
        );
    }
    assert!(
        compact.contains(&format!("\"predicted_n\":{limit}"))
            && compact.contains("\"prompt_n\":24")
            && compact.contains("\"cache_n\":0"),
        "{result}"
    );
    (result.to_string(), vec![], limit)
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    let port = args[1].parse().unwrap();
    let n: usize = args[2].parse().unwrap();
    let live = args.get(3).is_some_and(|v| v == "--stream");
    let general = args.iter().any(|s| s == "--questions");

    let ready = Barrier::new(n + 1);
    for trial in 0..4 {
        let limit = if trial == 0 { 4 } else { 64 };
        std::thread::scope(|scope| {
            let tasks: Vec<_> = (1..=n)
                .map(|i| {
                    let b = &ready;
                    scope.spawn(move || request(port, i, limit, b, live, general))
                })
                .collect();
            let t = Instant::now();
            ready.wait();
            let rows: Vec<_> = tasks.into_iter().map(|j| j.join().unwrap()).collect();
            let s = t.elapsed().as_secs_f64();
            println!(
                "trial={trial} n={n} seconds={s:.6} {}={:.4}",
                if general && live {
                    "stream_ids_per_second"
                } else {
                    "tps"
                },
                rows.iter().map(|r| r.2).sum::<usize>() as f64 / s
            );
            for (i, (response, times, _)) in rows.iter().enumerate() {
                if live && trial > 0 {
                    println!("timing {trial} {n} {i} {times:?}");
                }
                std::fs::write(format!("llama-{n}-{trial}-{i}.json"), response).unwrap();
            }
        });
    }
}
