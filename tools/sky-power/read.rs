//! Local read-only bandwidth probe. Each worker operates on a private, initialized array.
use std::{
    arch::x86_64::*,
    hint::black_box,
    io::{self, Write},
    sync::{
        Arc, Barrier,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThread() -> *mut core::ffi::c_void;
    fn SetThreadAffinityMask(h: *mut core::ffi::c_void, mask: usize) -> usize;
}
fn now() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis()
}

#[inline(never)]
#[target_feature(enable = "avx512f")]
unsafe fn scan(buf: &[u64]) -> u64 {
    assert_eq!(buf.len() % 32, 0);
    let mut a = _mm512_setzero_si512();
    let (mut b, mut c, mut d) = (a, a, a);
    for part in buf.chunks_exact(32) {
        let p = part.as_ptr().cast::<__m512i>();
        unsafe {
            a = _mm512_add_epi64(a, _mm512_loadu_si512(p));
            b = _mm512_add_epi64(b, _mm512_loadu_si512(p.add(1)));
            c = _mm512_add_epi64(c, _mm512_loadu_si512(p.add(2)));
            d = _mm512_add_epi64(d, _mm512_loadu_si512(p.add(3)));
        }
    }
    _mm512_reduce_add_epi64(_mm512_add_epi64(
        _mm512_add_epi64(a, b),
        _mm512_add_epi64(c, d),
    )) as u64
}
fn main() {
    assert!(is_x86_feature_detected!("avx512f"));
    let args: Vec<_> = std::env::args().collect();
    let load = args[1] == "load";
    let kib = args[2].parse::<usize>().unwrap();
    assert!([512, 131072].contains(&kib));
    let ids: &[usize] = if load {
        &[12, 28]
    } else {
        &[0, 16, 2, 18, 4, 20, 6, 22]
    };
    let stop = Arc::new(AtomicBool::new(false));
    let sync = Arc::new(Barrier::new(ids.len() + 1));
    let mut handles = vec![];
    for &id in ids {
        let (ready, finish) = (sync.clone(), stop.clone());
        handles.push(thread::spawn(move || {
            assert_ne!(
                unsafe { SetThreadAffinityMask(GetCurrentThread(), 1usize << id) },
                0
            );
            let mut v = vec![0u64; kib * 128];
            let mut state = 0x1234_9876_a81b_u64 + id as u64;
            let mut check = 0u64;
            for elem in &mut v {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *elem = state;
                check = check.wrapping_add(state);
            }
            let read = || assert_eq!(unsafe { scan(black_box(&v)) }, check);
            read();
            let mut log = Vec::with_capacity(400);
            ready.wait();
            let start = Instant::now();
            let mut last = now();
            let mut count = 0u64;
            loop {
                for _ in 0..(4096 / kib).max(1) {
                    read();
                    count += 1;
                }
                let t = now();
                let end =
                    finish.load(Ordering::Relaxed) || start.elapsed() > Duration::from_secs(65);
                if t >= last + 250 || end {
                    if t > last {
                        log.push((id, last, t, count * kib as u64 * 1024));
                    }
                    last = t;
                    count = 0;
                }
                if end {
                    break;
                }
            }
            log
        }));
    }
    sync.wait();
    println!("READY\t{}\t{}\t{}\t{}", now(), args[1], kib, ids.len());
    io::stdout().flush().unwrap();
    if load {
        let mut line = String::new();
        io::stdin().read_line(&mut line).unwrap();
    } else {
        thread::sleep(Duration::from_millis(2800));
    }
    stop.store(true, Ordering::Relaxed);
    for h in handles {
        for (id, a, b, bytes) in h.join().unwrap() {
            println!("READ\t{id}\t{a}\t{b}\t{bytes}");
        }
    }
}
