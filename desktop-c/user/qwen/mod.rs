#![cfg_attr(target_os = "none", no_std)]
#[path="../../../aios-inference/src/core.rs"]
mod shared;
#[cfg(target_os = "none")]
#[path="../../../aios-inference/src/precision.rs"]
pub mod precision;
#[cfg(target_os = "none")]
#[path="../../../aios-inference/src/arch.rs"]
pub mod arch;
#[cfg(target_os = "none")]
#[path="../../../aios-inference/src/mixed.rs"]
pub mod mixed;
#[cfg(target_os = "none")]
mod harness;
pub use shared::*;

#[cfg(target_os = "none")]
#[repr(C)]
struct SmpDispatchDesc {
    worker_fn: u64,
    ctx: u64,
    max_threads: u64,
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
struct ProjCtx<'a, const SIX: bool> {
    job: &'a Projection<'a, SIX>,
    out_ptr: usize,
    out_len: usize,
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
extern "win64" fn proj_worker<const SIX: bool>(tid: usize, nthreads: usize, ctx_ptr: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const ProjCtx<'_, SIX>) };
    let rows = ctx.job.rows;
    let r0 = rows * tid / nthreads;
    let r1 = rows * (tid + 1) / nthreads;
    if r0 >= r1 {
        return;
    }
    let stride = ctx.job.weights.len() / rows;
    let out = unsafe { core::slice::from_raw_parts_mut(ctx.out_ptr as *mut f32, ctx.out_len) };
    ctx.job.cpu_block(r0, &ctx.job.weights[r0 * stride..r1 * stride], out);
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
struct ScopeCtx<'a> {
    f: &'a (dyn Fn(usize, usize) + Sync),
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
extern "win64" fn scope_worker(tid: usize, nthreads: usize, ctx_ptr: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const ScopeCtx<'_>) };
    (ctx.f)(tid, nthreads);
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
struct GroupedCtx<'a> {
    data: &'a [u8],
    act: &'a [Activation],
    cols: usize,
    matrices: &'a [(usize, usize, bool)],
    dest_ptrs: &'a [usize],
    dest_lens: &'a [usize],
    total_rows: usize,
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
extern "win64" fn grouped_worker(tid: usize, nthreads: usize, ctx_ptr: usize) {
    let ctx = unsafe { &*(ctx_ptr as *const GroupedCtx<'_>) };
    let g0 = ctx.total_rows * tid / nthreads;
    let g1 = ctx.total_rows * (tid + 1) / nthreads;
    if g0 >= g1 {
        return;
    }
    let mut base = 0usize;
    for m in 0..ctx.matrices.len() {
        let (offset, rows, six) = ctx.matrices[m];
        let end = base + rows;
        let lo = g0.max(base);
        let hi = g1.min(end);
        if lo < hi {
            let r0 = lo - base;
            let r1 = hi - base;
            let stride = (ctx.cols / 256) * if six { 210 } else { 144 };
            let weights = &ctx.data[offset..offset + rows * stride];
            let out = unsafe {
                core::slice::from_raw_parts_mut(ctx.dest_ptrs[m] as *mut f32, ctx.dest_lens[m])
            };
            if six {
                let job = Projection::<true> {
                    offset,
                    cols: ctx.cols,
                    rows,
                    weights,
                    act: ctx.act,
                };
                job.cpu_block(r0, &weights[r0 * stride..r1 * stride], out);
            } else {
                let job = Projection::<false> {
                    offset,
                    cols: ctx.cols,
                    rows,
                    weights,
                    act: ctx.act,
                };
                job.cpu_block(r0, &weights[r0 * stride..r1 * stride], out);
            }
        }
        base = end;
    }
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
struct SwigluCtx<'a> {
    data: &'a [u8],
    act: &'a [Activation],
    cols: usize,
    rows: usize,
    gate_offset: usize,
    up_offset: usize,
    out_ptr: usize,
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
extern "win64" fn swiglu_worker(tid: usize, nthreads: usize, ctx_ptr: usize) {
    const CHUNK: usize = 64;
    let ctx = unsafe { &*(ctx_ptr as *const SwigluCtx<'_>) };
    let count = ctx.act.len();
    let r0 = ctx.rows * tid / nthreads;
    let r1 = ctx.rows * (tid + 1) / nthreads;
    if r0 >= r1 || count == 0 || count > MAX_CONCURRENT {
        return;
    }
    let stride = (ctx.cols / 256) * 144;
    let mut gbuf = [0.0f32; CHUNK * MAX_CONCURRENT];
    let mut ubuf = [0.0f32; CHUNK * MAX_CONCURRENT];
    let mut r = r0;
    while r < r1 {
        let n = (r1 - r).min(CHUNK);
        let len = n * count;
        let g_off = ctx.gate_offset + r * stride;
        let u_off = ctx.up_offset + r * stride;
        let g_w = &ctx.data[g_off..g_off + n * stride];
        let u_w = &ctx.data[u_off..u_off + n * stride];
        let g_job = Projection::<false> {
            offset: g_off,
            cols: ctx.cols,
            rows: n,
            weights: g_w,
            act: ctx.act,
        };
        let u_job = Projection::<false> {
            offset: u_off,
            cols: ctx.cols,
            rows: n,
            weights: u_w,
            act: ctx.act,
        };
        g_job.cpu_block(0, g_w, &mut gbuf[..len]);
        u_job.cpu_block(0, u_w, &mut ubuf[..len]);
        shared::swiglu_slice(&mut gbuf[..len], &ubuf[..len]);
        for j in 0..count {
            let dst = unsafe {
                core::slice::from_raw_parts_mut(
                    (ctx.out_ptr as *mut f32).add(j * ctx.rows + r),
                    n,
                )
            };
            dst.copy_from_slice(&gbuf[j * n..(j + 1) * n]);
        }
        r += n;
    }
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
struct PickCtx<'a> {
    data: &'a [u8],
    act: &'a [Activation],
    results_ptr: usize,
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
extern "win64" fn pick_worker(tid: usize, nthreads: usize, ctx_ptr: usize) {
    const VOCAB: usize = 151_646;
    const STRIDE: usize = 2100;
    const CHUNK: usize = 64;
    let ctx = unsafe { &*(ctx_ptr as *const PickCtx<'_>) };
    let count = ctx.act.len();
    let mut best = [(f32::NEG_INFINITY, 151_645u32); MAX_CONCURRENT];
    let r0 = VOCAB * tid / nthreads;
    let r1 = VOCAB * (tid + 1) / nthreads;
    let mut logits = [0.0f32; CHUNK * MAX_CONCURRENT];
    let mut r = r0;
    while r < r1 {
        let n = (r1 - r).min(CHUNK);
        let off = shared::EMB + r * STRIDE;
        let w = &ctx.data[off..off + n * STRIDE];
        let job = Projection::<true> {
            offset: off,
            cols: 2560,
            rows: n,
            weights: w,
            act: ctx.act,
        };
        job.cpu_block(0, w, &mut logits[..n * count]);
        for b in 0..count {
            let row_logits = &logits[b * n..(b + 1) * n];
            let mut bval = best[b].0;
            let mut bid = best[b].1;
            for (i, &val) in row_logits.iter().enumerate() {
                let id = r + i;
                if id != 151_644 && val > bval {
                    bval = val;
                    bid = id as u32;
                }
            }
            best[b] = (bval, bid);
        }
        r += n;
    }
    unsafe {
        let dst = (ctx.results_ptr as *mut [(f32, u32); MAX_CONCURRENT]).add(tid);
        dst.write(best);
    }
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
pub(crate) struct SmpProjector {
    pub(crate) cpus: usize,
}

#[cfg(target_os = "none")]
impl SmpProjector {
    fn new() -> Self {
        let cpus: u64;
        unsafe {
            core::arch::asm!(
                "int 0x80",
                inout("rax") 75u64 => cpus,
                in("rdi") 0u64,
                options(nostack)
            );
        }
        Self { cpus: (cpus as usize).clamp(1, 16) }
    }

    #[inline]
    fn dispatch(
        &mut self,
        worker_fn: extern "win64" fn(usize, usize, usize),
        ctx: usize,
        max_threads: usize,
    ) -> usize {
        let max_t = self.cpus.min(max_threads).max(1);
        if max_t <= 1 {
            worker_fn(0, 1, ctx);
            return 1;
        }
        let desc = SmpDispatchDesc {
            worker_fn: worker_fn as *const () as usize as u64,
            ctx: ctx as u64,
            max_threads: max_t as u64,
        };
        let active: u64;
        unsafe {
            core::arch::asm!(
                "int 0x80",
                inout("rax") 75u64 => active,
                in("rdi") (&desc as *const SmpDispatchDesc) as usize as u64,
                options(nostack)
            );
        }
        let n = (active as usize).max(1);
        worker_fn(0, n, ctx);
        if n > 1 {
            let _wait: u64;
            unsafe {
                core::arch::asm!(
                    "int 0x80",
                    inout("rax") 76u64 => _wait,
                    options(nostack)
                );
            }
        }
        n
    }
}

#[cfg(any(target_os = "none",target_os = "uefi"))]
impl Projector for SmpProjector {
    fn cpu_scope(&mut self, max_threads: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        if self.cpus <= 1 || max_threads < 4 {
            f(0, 1);
            return;
        }
        let ctx = ScopeCtx { f };
        self.dispatch(scope_worker, (&ctx as *const ScopeCtx<'_>) as usize, max_threads);
    }

    fn grouped<const K: usize>(
        &mut self,
        data: &[u8],
        act: &[Activation],
        cols: usize,
        matrices: [(usize, usize, bool); K],
        dest: [&mut [f32]; K],
    ) -> bool {
        if self.cpus <= 1 {
            return false;
        }
        let mut total_rows = 0usize;
        let mut dest_ptrs = [0usize; K];
        let mut dest_lens = [0usize; K];
        for m in 0..K {
            total_rows += matrices[m].1;
            dest_ptrs[m] = dest[m].as_mut_ptr() as usize;
            dest_lens[m] = dest[m].len();
        }
        let ctx = GroupedCtx {
            data,
            act,
            cols,
            matrices: &matrices,
            dest_ptrs: &dest_ptrs,
            dest_lens: &dest_lens,
            total_rows,
        };
        self.dispatch(
            grouped_worker,
            (&ctx as *const GroupedCtx<'_>) as usize,
            total_rows.div_ceil(16),
        );
        true
    }

    fn fused_swiglu(
        &mut self,
        data: &[u8],
        act: &[Activation],
        cols: usize,
        rows: usize,
        gate_offset: usize,
        up_offset: usize,
        out: &mut [f32],
    ) -> bool {
        if self.cpus <= 1 || act.len() > MAX_CONCURRENT {
            return false;
        }
        let ctx = SwigluCtx {
            data,
            act,
            cols,
            rows,
            gate_offset,
            up_offset,
            out_ptr: out.as_mut_ptr() as usize,
        };
        self.dispatch(
            swiglu_worker,
            (&ctx as *const SwigluCtx<'_>) as usize,
            rows.div_ceil(32),
        );
        true
    }

    fn device_pick(&mut self, data: &[u8], act: &[Activation]) -> Option<[u32; MAX_CONCURRENT]> {
        if self.cpus <= 1 || act.is_empty() || act.len() > MAX_CONCURRENT {
            return None;
        }
        let mut results = [[(f32::NEG_INFINITY, 151_645u32); MAX_CONCURRENT]; 16];
        let ctx = PickCtx {
            data,
            act,
            results_ptr: results.as_mut_ptr() as usize,
        };
        let n = self.dispatch(pick_worker, (&ctx as *const PickCtx<'_>) as usize, self.cpus);
        let mut best = [(f32::NEG_INFINITY, 151_645u32); MAX_CONCURRENT];
        for tid in 0..n {
            for b in 0..act.len() {
                let (val, id) = results[tid][b];
                if val > best[b].0 {
                    best[b] = (val, id);
                }
            }
        }
        Some(best.map(|t| t.1))
    }

    fn run<const SIX: bool>(&mut self, job: Projection<'_, SIX>, out: &mut [f32]) {
        if self.cpus <= 1 || job.rows < 64 {
            job.cpu_from(0, out);
            return;
        }
        let ctx = ProjCtx {
            job: &job,
            out_ptr: out.as_mut_ptr() as usize,
            out_len: out.len(),
        };
        self.dispatch(
            proj_worker::<SIX>,
            (&ctx as *const ProjCtx<'_, SIX>) as usize,
            job.rows.div_ceil(16),
        );
    }
}

// The workbench is the sole owner of this fixed region. The kernel only
// publishes readiness after authenticating the complete GGUF and mapping it.
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qwen_infer(
    text: *const u8,
    len: usize,
    limit: usize,
    tick: extern "C" fn(usize, usize) -> bool,
    emit: extern "C" fn(u32, *const u8, usize),
) -> usize {
    if len == 0 || len > 128 {
        return 0;
    }
    unsafe {
        let engine = &mut *(0x80_0020_0000usize as *mut Engine);
        let data = core::slice::from_raw_parts(0x80_4000_0000usize as *const u8, LEN);
        let prompt = core::slice::from_raw_parts(text, len);
        let mut proj = SmpProjector::new();
        let cfg = harness::HarnessConfig::for_limit(limit);
        harness::Harness::run(engine, &mut proj, data, prompt, cfg, tick, emit)
    }
}
#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qwen_embed64(text: *const u8, len: usize, out: *mut i8) -> bool {
    if len == 0 || len > 128 || out.is_null() {
        return false;
    }
    unsafe {
        let engine = &mut *(0x80_0020_0000usize as *mut Engine);
        let data = core::slice::from_raw_parts(0x80_4000_0000usize as *const u8, LEN);
        let prompt = core::slice::from_raw_parts(text, len);
        let dst = &mut *(out as *mut [i8; 64]);
        engine.embed_semantic_64(data, prompt, dst)
    }
}

#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qwen_is_complete() -> bool {
    unsafe { (*(0x80_0020_0000usize as *const Engine)).is_complete() }
}

#[cfg(target_os = "none")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qwen_clear() {
    // Preserve the public vocabulary index only. Remove all user-dependent state.
    unsafe {
        let base = 0x80_0020_0000usize as *mut u8;
        (*base.cast::<Engine>()).clear();
    }
}
