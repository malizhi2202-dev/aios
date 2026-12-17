//! Functional checks only, run outside timed experiments.
use aios_inference::{
    host::{Policy, Runtime, server_state, tensor_state},
    service::Service,
};
use std::{env, fs, path::Path};

fn check<const N: usize>(mut svc: Service<'_, N>, rt: &mut Runtime, p: &[u8], q: &[u8]) {
    let mut out: [Vec<u32>; 5] = std::array::from_fn(|_| Vec::new());
    let mut done = [false; 5];
    // First schedule a single request, then join from a different workspace.
    svc.submit(1, 0, p, 32).unwrap();
    while out[0].len() < 4 {
        assert!(!done[0]);
        assert!(svc.step(rt, |e| {
            assert_eq!(e.id, 0);
            if let Some(id) = e.token {
                out[0].push(id)
            }
            done[0] = e.done;
        }));
    }
    assert!(!done[0]);
    let first = svc.stats.shared_tokens;
    svc.submit(2, 1, p, 24).unwrap();
    assert_eq!(svc.stats.shared_tokens, first);
    assert!(!svc.cancel(2, 0));
    assert!(svc.cancel(1, 0));
    assert!(!svc.cancel(1, 0));
    // Reuse the released slot immediately with an unrelated prompt.
    svc.submit(3, 2, q, 24).unwrap();
    assert_eq!(svc.stats.shared_tokens, first);
    while svc.step(rt, |e| {
        assert!((1..=2).contains(&e.id));
        let j = e.id as usize;
        assert!(!done[j]);
        if let Some(id) = e.token {
            out[j].push(id)
        }
        done[j] = e.done;
    }) {}
    assert!(done[1] && done[2]);
    let hits = svc.stats.shared_tokens;
    svc.submit(2, 3, p, 24).unwrap();
    assert!(svc.stats.shared_tokens > hits);
    let warm = svc.stats.shared_tokens - hits;
    let hits = svc.stats.shared_tokens;
    svc.submit(4, 4, q, 24).unwrap();
    assert_eq!(svc.stats.shared_tokens, hits);
    while svc.step(rt, |e| {
        assert!((3..=4).contains(&e.id));
        let j = e.id as usize;
        assert!(!done[j]);
        if let Some(id) = e.token {
            out[j].push(id)
        }
        done[j] = e.done;
    }) {}
    assert!(done[3] && done[4]);
    assert_eq!(out[1], out[3]);
    assert_eq!(out[2], out[4]);
    assert!(out[1].starts_with(&out[0]));
    println!(
        "cancelled_after={} same_workspace_hit={} cross_workspace_hits=0 opportunities={} hints={}",
        out[0].len(),
        warm,
        svc.stats.opps,
        svc.stats.hints
    );
    println!("confirmed={:?}", &out[1..3]);
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let source = fs::read_to_string(&args[3]).unwrap();
    let prompts: Vec<_> = source
        .lines()
        .skip(1)
        .map(|l| l.split('\t').nth(6).unwrap().as_bytes())
        .collect();
    let policy = match args[2].as_str() {
        "cpu" => Policy::Cpu,
        "packed" => Policy::Packed,
        "tensor" => Policy::Tensor,
        _ => panic!(),
    };
    aios_inference::look::init();
    let (model, mut rt) = Runtime::open(Path::new(&args[1]), policy, 4096, 3072, 3).unwrap();
    if args[2] == "cpu" {
        let mut state = server_state();
        check(
            Service::new(&mut state, model.bytes()),
            &mut rt,
            prompts[1],
            prompts[3],
        );
    } else {
        let mut state = tensor_state();
        check(
            Service::<0>::new_device(&mut state, model.bytes(), &rt).unwrap(),
            &mut rt,
            prompts[1],
            prompts[3],
        );
    }
}
