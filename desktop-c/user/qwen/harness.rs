//! AIOS Inference Harness: sits above the bare-metal `aios-inference` Engine to provide
//! dynamic output budgets, seamless rolling-window continuation for long-form writing,
//! cancellation propagation, and a clean boundary for future OS tool/agent orchestration.

use super::{Engine, Projector};

#[derive(Clone, Copy)]
pub struct HarnessConfig {
    pub max_tokens: usize,
    pub max_bytes: usize,
    pub max_continuations: usize,
}

impl HarnessConfig {
    pub const fn for_limit(limit: usize) -> Self {
        let max_tokens = if limit == 0 { 64 } else if limit > 512 { 512 } else { limit };
        Self {
            max_tokens,
            max_bytes: 2000,
            max_continuations: 8,
        }
    }
}

pub struct Harness;

impl Harness {
    pub fn run(
        engine: &mut Engine,
        backend: &mut impl Projector,
        data: &[u8],
        prompt: &[u8],
        cfg: HarnessConfig,
        tick: extern "C" fn(usize, usize) -> bool,
        emit: extern "C" fn(u32, *const u8, usize),
    ) -> usize {
        let mut cancelled = false;
        let mut last_bytes = 0usize;
        let mut total = engine.respond_with(
            backend,
            data,
            prompt,
            cfg.max_tokens,
            |layer, used| {
                let ok = tick(layer, used);
                if !ok {
                    cancelled = true;
                }
                ok
            },
            |id, b| {
                last_bytes = b.len();
                emit(id, b.as_ptr(), b.len());
            },
        );
        if total == 0 || cancelled || engine.is_complete() || last_bytes >= cfg.max_bytes {
            return total;
        }
        for _ in 0..cfg.max_continuations {
            if total >= cfg.max_tokens || last_bytes >= cfg.max_bytes || cancelled || engine.is_complete() {
                break;
            }
            let remaining = cfg.max_tokens - total;
            let added = engine.continue_rolling_with(
                backend,
                data,
                prompt,
                remaining,
                |layer, used| {
                    let ok = tick(layer, used);
                    if !ok {
                        cancelled = true;
                    }
                    ok
                },
                |id, b| {
                    last_bytes = b.len();
                    emit(id, b.as_ptr(), b.len());
                },
            );
            if added == 0 {
                break;
            }
            total += added;
        }
        total
    }
}
