// Build standalone so these deterministic interval tests cannot launch a model.
mod host {
    mod qwen4 {
        mod expert {
            use std::time::{Duration, Instant};
            include!("trace.rs");

            fn check(stage: usize, start: u64, marks: [u64;4], expected: [u64;5]) {
                let origin = Instant::now();
                let at = |ns: u64| origin + Duration::from_nanos(ns);
                trace_wait(stage, 3, marks[3] > marks[1], origin, at(start),
                           (marks.map(at), true), at(100));
                TIMING.with_borrow(|data| {
                    assert_eq!(data[stage].totals, expected);
                    assert_eq!(data[stage].hidden, usize::from(start >= marks[3]));
                    assert_eq!(data[1-stage].jobs, 0);
                });
                trace_flush(0);
                TIMING.with_borrow(|data| assert!(data[stage].samples.is_empty()));
            }

            #[test] fn read_outlasts_host() { check(0,45,[10,90,90,90],[0,45,0,0,10]); }
            #[test] fn fused_after_host() { check(1,10,[15,55,63,97],[5,40,8,34,3]); }
            #[test] fn fused_only_compute_exposed() { check(1,75,[15,55,63,97],[0,0,0,22,3]); }
            #[test] fn fully_hidden() { check(1,90,[10,30,35,40],[0,0,0,0,10]); }
            #[test] fn exact_boundary() { check(0,90,[5,90,90,90],[0,0,0,0,10]); }
        }
    }
}
