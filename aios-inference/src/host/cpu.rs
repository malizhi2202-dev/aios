//! Persistent CPU projection workers using a cache-line-isolated dual-tier generation barrier
//! and physical-core topology pinning (CCD0 / Intel P-cores first, zero SMT sibling collisions).
//! Zero-copy dispatch: workers read immutable quantized activations and mapped/repacked
//! weights directly and write directly to disjoint output row slices.
use crate::{Activation, Projection};
use std::{
    cell::UnsafeCell,
    io,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle, ThreadId},
};

struct Topology {
    /// Physical-core single-CPU affinity masks ordered: highest EfficiencyClass (Intel P-cores)
    /// first, and within the same EfficiencyClass round-robin interleaved across L3 domains
    /// (e.g., CCD0/CCD1 alternating: 0, 16, 2, 18, ... to saturate BOTH GMI3 links!).
    core_masks: Vec<usize>,
    /// Optimal small-batch decode worker count (`batch <= 3`):
    /// - Intel hybrid P+E: P-core count (avoids slow E-core barrier stragglers).
    /// - Multi-CCD uniform (e.g., dual-CCD Ryzen 9): `4 * l3_domains` = 8 interleaved cores
    ///   (4 CCD0 + 4 CCD1), saturating BOTH GMI3 links with max boost & minimum barrier sync!
    /// - Single-L3 uniform: `0` (use all threads).
    decode_cores: usize,
}

#[cfg(target_os = "windows")]
fn detect_topology() -> &'static Topology {
    static TOPO: OnceLock<Topology> = OnceLock::new();
    TOPO.get_or_init(|| {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(
                relationship: u32,
                buffer: *mut u8,
                returned_length: *mut u32,
            ) -> i32;
        }
        fn query(rel: u32) -> Vec<u8> {
            let mut len = 0u32;
            unsafe { GetLogicalProcessorInformationEx(rel, std::ptr::null_mut(), &mut len) };
            if len == 0 {
                return Vec::new();
            }
            let mut buf = vec![0u8; len as usize];
            let ok = unsafe { GetLogicalProcessorInformationEx(rel, buf.as_mut_ptr(), &mut len) };
            if ok == 0 {
                return Vec::new();
            }
            buf.truncate(len as usize);
            buf
        }

        // 1. Collect physical cores (Group 0) with EfficiencyClass & first logical CPU bit.
        let core_buf = query(0); // RelationProcessorCore
        let mut cores: Vec<(u8, usize)> = Vec::new();
        let mut off = 0usize;
        while off + 48 <= core_buf.len() {
            let rel = u32::from_ne_bytes(core_buf[off..off + 4].try_into().unwrap());
            let size = u32::from_ne_bytes(core_buf[off + 4..off + 8].try_into().unwrap()) as usize;
            if size == 0 || off + size > core_buf.len() {
                break;
            }
            if rel == 0 {
                let eff = core_buf[off + 9];
                let gcount = u16::from_ne_bytes(core_buf[off + 30..off + 32].try_into().unwrap());
                let mask = usize::from_ne_bytes(core_buf[off + 32..off + 40].try_into().unwrap());
                let group = u16::from_ne_bytes(core_buf[off + 40..off + 42].try_into().unwrap());
                if gcount >= 1 && group == 0 && mask != 0 {
                    let first_bit = mask & mask.wrapping_neg();
                    cores.push((eff, first_bit));
                }
            }
            off += size;
        }
        if cores.is_empty() {
            return Topology {
                core_masks: Vec::new(),
                decode_cores: 0,
            };
        }
        let max_eff = cores.iter().map(|&(e, _)| e).max().unwrap_or(0);
        let min_eff = cores.iter().map(|&(e, _)| e).min().unwrap_or(0);

        // 2. Collect all Group-0 L3 cache domains (e.g. CCD0=0x0000ffff, CCD1=0xffff0000).
        let cache_buf = query(2); // RelationCache
        let mut l3_masks: Vec<usize> = Vec::new();
        let mut off = 0usize;
        while off + 56 <= cache_buf.len() {
            let rel = u32::from_ne_bytes(cache_buf[off..off + 4].try_into().unwrap());
            let size = u32::from_ne_bytes(cache_buf[off + 4..off + 8].try_into().unwrap()) as usize;
            if size == 0 || off + size > cache_buf.len() {
                break;
            }
            if rel == 2 {
                let level = cache_buf[off + 8];
                let mask = usize::from_ne_bytes(cache_buf[off + 40..off + 48].try_into().unwrap());
                let group = u16::from_ne_bytes(cache_buf[off + 48..off + 50].try_into().unwrap());
                if level == 3 && group == 0 && mask != 0 && !l3_masks.contains(&mask) {
                    l3_masks.push(mask);
                }
            }
            off += size;
        }
        if l3_masks.is_empty() {
            l3_masks.push(usize::MAX);
        }

        // Uniform single-L3 CPU: no pinning needed.
        if min_eff == max_eff && l3_masks.len() <= 1 {
            return Topology {
                core_masks: Vec::new(),
                decode_cores: 0,
            };
        }

        // 3. Highest EfficiencyClass first; within same EfficiencyClass round-robin across
        //    L3 domains (CCD0_0, CCD1_0, CCD0_1, CCD1_1, ...) so 4T/8T/12T saturate BOTH
        //    GMI3 memory links with ZERO SMT sibling collisions!
        let mut eff_levels: Vec<u8> = cores.iter().map(|&(e, _)| e).collect();
        eff_levels.sort_unstable_by(|a, b| b.cmp(a));
        eff_levels.dedup();

        let mut core_masks: Vec<usize> = Vec::with_capacity(cores.len());
        for eff in eff_levels {
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); l3_masks.len()];
            for &(e, bit) in &cores {
                if e == eff {
                    let dom = l3_masks
                        .iter()
                        .position(|&m| (m & bit) != 0)
                        .unwrap_or(0);
                    buckets[dom].push(bit);
                }
            }
            for b in &mut buckets {
                b.sort_unstable();
            }
            let max_len = buckets.iter().map(Vec::len).max().unwrap_or(0);
            for slot in 0..max_len {
                for b in &buckets {
                    if let Some(&bit) = b.get(slot) {
                        core_masks.push(bit);
                    }
                }
            }
        }
        let decode_cores = if min_eff < max_eff {
            cores.iter().filter(|&&(e, _)| e == max_eff).count()
        } else if l3_masks.len() > 1 {
            (4 * l3_masks.len()).min(core_masks.len())
        } else {
            0
        };
        Topology {
            core_masks,
            decode_cores,
        }
    })
}

#[cfg(target_os = "windows")]
fn pin_current_thread(mask: usize) -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }
    if mask == 0 {
        return 0;
    }
    unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) }
}

#[cfg(not(target_os = "windows"))]
fn detect_topology() -> &'static Topology {
    static TOPO: OnceLock<Topology> = OnceLock::new();
    TOPO.get_or_init(|| Topology {
        core_masks: Vec::new(),
        decode_cores: 0,
    })
}

#[cfg(not(target_os = "windows"))]
fn pin_current_thread(_mask: usize) -> usize {
    0
}

#[inline(always)]
fn has_vnni() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use crate::Activation;
    use std::arch::x86_64::*;

    #[inline(always)]
    fn coefficients(b: &[u8]) -> ([u8; 8], [u8; 8]) {
        let d = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let m = u32::from_le_bytes(b[8..12].try_into().unwrap());
        let extra = u32::from_le_bytes(b[12..16].try_into().unwrap());
        let unpack = |base: u32, low: u32| {
            let high = (low & 0x0f0f0f0f) | ((base >> 2) & 0x30303030);
            ((base & 0x3f3f3f3f) as u64 | ((high as u64) << 32)).to_le_bytes()
        };
        (unpack(d, extra), unpack(m, extra >> 4))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn hsum256_i32(v: __m256i) -> i32 {
        let a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let b = _mm_add_epi32(a, _mm_shuffle_epi32::<0x4e>(a));
        _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32::<0xb1>(b)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn reduce_q6(acc: __m512i) -> i64 {
        let lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc));
        let hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc));
        _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    #[inline]
    unsafe fn fp16(x: &[u8]) -> f32 {
        let h = u16::from_le_bytes([x[0], x[1]]) as i32;
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn block_q4<const N: usize>(
        act: &[Activation],
        total_rows: usize,
        stride: usize,
        first: usize,
        weights: &[u8],
        out: &mut [f32],
    ) {
        let act: &[Activation; N] = act.try_into().unwrap();
        let mask = _mm256_set1_epi8(15);
        for (row_idx, row) in weights.chunks_exact(stride).enumerate() {
            let mut total = [0.0f32; N];
            for (bi, b) in row.chunks_exact(144).enumerate() {
                let mut acc = [_mm512_setzero_si512(); N];
                let (scales, mins) = coefficients(b);
                let coeff = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(i64::from_le_bytes(mins)));
                for i in 0..4 {
                    let lo = _mm512_set1_epi16(scales[2 * i] as i16);
                    let hi = _mm512_set1_epi16(scales[2 * i + 1] as i16);
                    let raw = unsafe { _mm256_loadu_si256(b.as_ptr().add(16 + i * 32).cast()) };
                    let wlo = _mm512_mullo_epi16(_mm512_cvtepu8_epi16(_mm256_and_si256(raw, mask)), lo);
                    let whi = _mm512_mullo_epi16(
                        _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask)),
                        hi,
                    );
                    let xoff = bi * 256 + i * 64;
                    for t in 0..N {
                        let p = unsafe { act[t].q.as_ptr().add(xoff) };
                        acc[t] = _mm512_dpwssd_epi32(acc[t], wlo, unsafe { _mm512_loadu_si512(p.cast()) });
                        acc[t] = _mm512_dpwssd_epi32(acc[t], whi, unsafe { _mm512_loadu_si512(p.add(32).cast()) });
                    }
                }
                let d = unsafe { fp16(b) };
                let dmin = unsafe { fp16(&b[2..]) };
                for t in 0..N {
                    let sv = unsafe { _mm256_loadu_si256(act[t].sums.as_ptr().add(bi * 8).cast()) };
                    let corr = unsafe { hsum256_i32(_mm256_mullo_epi32(sv, coeff)) };
                    total[t] += _mm512_reduce_add_epi32(acc[t]) as f32 * d - corr as f32 * dmin;
                }
            }
            for t in 0..N {
                out[t * total_rows + first + row_idx] = total[t] * act[t].step;
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,f16c")]
    pub unsafe fn block_q6<const N: usize>(
        act: &[Activation],
        total_rows: usize,
        stride: usize,
        first: usize,
        weights: &[u8],
        out: &mut [f32],
    ) {
        let act: &[Activation; N] = act.try_into().unwrap();
        let mask4 = _mm256_set1_epi8(15);
        let mask2 = _mm256_set1_epi8(3);
        let c32 = _mm512_set1_epi16(32);
        for (row_idx, row) in weights.chunks_exact(stride).enumerate() {
            let mut total = [0.0f32; N];
            for (bi, b) in row.chunks_exact(210).enumerate() {
                let mut acc = [_mm512_setzero_si512(); N];
                for half in 0..2 {
                    let p = unsafe { b.as_ptr().add(half * 64) };
                    let a = unsafe { _mm256_loadu_si256(p.cast()) };
                    let c = unsafe { _mm256_loadu_si256(p.add(32).cast()) };
                    let mut h = unsafe { _mm256_loadu_si256(b.as_ptr().add(128 + half * 32).cast()) };
                    for (i, v) in [a, c, _mm256_srli_epi16::<4>(a), _mm256_srli_epi16::<4>(c)]
                        .into_iter()
                        .enumerate()
                    {
                        let off = half * 128 + i * 32;
                        let low = _mm256_and_si256(v, mask4);
                        let high = _mm256_slli_epi16::<4>(_mm256_and_si256(h, mask2));
                        let w = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(low, high)),
                            c32,
                        );
                        let lo = b[192 + off / 16] as i8 as i16;
                        let hi = b[193 + off / 16] as i8 as i16;
                        let sc = _mm512_mask_set1_epi16(_mm512_set1_epi16(lo), 0xffff0000, hi);
                        let ws = _mm512_mullo_epi16(w, sc);
                        let xoff = bi * 256 + off;
                        for t in 0..N {
                            let x = unsafe { _mm512_loadu_si512(act[t].q.as_ptr().add(xoff).cast()) };
                            acc[t] = _mm512_dpwssd_epi32(acc[t], ws, x);
                        }
                        h = _mm256_srli_epi16::<2>(h);
                    }
                }
                let d = unsafe { fp16(&b[208..]) };
                for t in 0..N {
                    total[t] += unsafe { reduce_q6(acc[t]) } as f32 * d;
                }
            }
            for t in 0..N {
                out[t * total_rows + first + row_idx] = total[t] * act[t].step;
            }
        }
    }
}

#[inline]
fn compute_block<const SIX: bool>(
    job: &Projection<'_, SIX>,
    first: usize,
    weights: &[u8],
    out: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if job.act.len() >= 2 && has_vnni() {
        let stride = job.weights.len() / job.rows;
        assert_eq!(weights.len() % stride, 0);
        assert!(first + weights.len() / stride <= job.rows);
        macro_rules! dispatch_vnni {
            ($n:expr) => {
                unsafe {
                    if SIX {
                        vnni::block_q6::<$n>(job.act, job.rows, stride, first, weights, out);
                    } else {
                        vnni::block_q4::<$n>(job.act, job.rows, stride, first, weights, out);
                    }
                }
            };
        }
        match job.act.len() {
            2 => dispatch_vnni!(2),
            3 => dispatch_vnni!(3),
            4 => dispatch_vnni!(4),
            5 => dispatch_vnni!(5),
            6 => dispatch_vnni!(6),
            7 => dispatch_vnni!(7),
            8 => dispatch_vnni!(8),
            _ => job.cpu_block(first, weights, out),
        }
        return;
    }
    job.cpu_block(first, weights, out);
}

#[derive(Clone)]
pub(super) enum Weights {
    Mapped(super::Model, std::ops::Range<usize>),
    Buffer(Arc<Vec<u8>>),
}
impl std::ops::Deref for Weights {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Mapped(model, range) => &model.bytes()[range.clone()],
            Self::Buffer(data) => data,
        }
    }
}

/// Type-erased scoped job descriptor executed by threads `0..active`.
/// Soundness: caller writes `task` while `remaining == 0` (no worker reading),
/// publishes via `generation.store(gen, Release)`, executes its own slice,
/// and spins/waits until `remaining == 0` (`Acquire`) before returning.
#[derive(Clone, Copy)]
struct ScopedTask {
    func: unsafe fn(*const (), usize, usize),
    ctx: *const (),
    active: usize,
}
unsafe impl Send for ScopedTask {}
unsafe impl Sync for ScopedTask {}

#[repr(C, align(64))]
struct Aligned<T>(T);

struct Tier {
    generation: Aligned<AtomicU64>,
    parked: Aligned<AtomicUsize>,
    park_lock: Mutex<()>,
    park_cv: Condvar,
}

impl Tier {
    fn new() -> Self {
        Self {
            generation: Aligned(AtomicU64::new(0)),
            parked: Aligned(AtomicUsize::new(0)),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
        }
    }

    #[inline]
    fn wake(&self, epoch: u64) {
        self.generation.0.store(epoch, Ordering::SeqCst);
        if self.parked.0.load(Ordering::SeqCst) > 0 {
            let _guard = self.park_lock.lock().unwrap();
            self.park_cv.notify_all();
        }
    }
}

struct Shared {
    tier0: Tier, // workers 1..primary_cap (CCD0 / Intel P-cores)
    tier1: Tier, // workers primary_cap..threads (CCD1 / E-cores)
    task: Aligned<UnsafeCell<ScopedTask>>,
    remaining: Aligned<AtomicUsize>,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

const SPIN_LIMIT: u32 = 8_000;

fn worker_loop(shared: Arc<Shared>, worker_id: usize, primary_cap: usize, pin_mask: usize) {
    if pin_mask != 0 {
        let _ = pin_current_thread(pin_mask);
    }
    let tier = if worker_id < primary_cap {
        &shared.tier0
    } else {
        &shared.tier1
    };
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        let epoch = loop {
            let g = tier.generation.0.load(Ordering::Acquire);
            if g != seen {
                break g;
            }
            if spins < SPIN_LIMIT {
                spins += 1;
                core::hint::spin_loop();
            } else {
                tier.parked.0.fetch_add(1, Ordering::SeqCst);
                let mut guard = tier.park_lock.lock().unwrap();
                let g = loop {
                    let g = tier.generation.0.load(Ordering::SeqCst);
                    if g != seen {
                        break g;
                    }
                    guard = tier.park_cv.wait(guard).unwrap();
                };
                drop(guard);
                tier.parked.0.fetch_sub(1, Ordering::Release);
                break g;
            }
        };
        if epoch == u64::MAX {
            break;
        }
        seen = epoch;
        let task = unsafe { *shared.task.0.get() };
        if worker_id < task.active {
            unsafe {
                (task.func)(task.ctx, worker_id, task.active);
            }
        }
        shared.remaining.0.fetch_sub(1, Ordering::Release);
    }
}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    primary_cap: usize,
    epoch0: u64,
    epoch1: u64,
    caller_id: ThreadId,
    prev_affinity: usize,
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.tier0.generation.0.store(u64::MAX, Ordering::SeqCst);
        self.shared.tier1.generation.0.store(u64::MAX, Ordering::SeqCst);
        {
            let _g0 = self.shared.tier0.park_lock.lock().unwrap();
            self.shared.tier0.park_cv.notify_all();
        }
        {
            let _g1 = self.shared.tier1.park_lock.lock().unwrap();
            self.shared.tier1.park_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        if self.prev_affinity != 0 && thread::current().id() == self.caller_id {
            let _ = pin_current_thread(self.prev_affinity);
        }
    }
}

impl Pool {
    pub fn new(threads: usize) -> io::Result<Self> {
        if !(1..=64).contains(&threads) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CPU thread count must be 1..=64",
            ));
        }
        let topo = detect_topology();
        let primary_cap = if topo.decode_cores >= 4 {
            topo.decode_cores.min(threads)
        } else {
            threads
        };
        // Pin to distinct physical cores (Dual-CCD interleaved / P-core first) ONLY when at
        // least 4 physical cores remain free for OS/IRQ threads (avoids 16/16 barrier stalls!).
        let pin_enabled = threads > 1
            && threads <= topo.core_masks.len().saturating_sub(4)
            && std::env::var_os("AIOS_CPU_NO_PIN").is_none_or(|v| v != "1");
        let prev_affinity = if pin_enabled {
            pin_current_thread(topo.core_masks[0])
        } else {
            0
        };
        let shared = Arc::new(Shared {
            tier0: Tier::new(),
            tier1: Tier::new(),
            task: Aligned(UnsafeCell::new(ScopedTask {
                func: |_, _, _| {},
                ctx: std::ptr::null(),
                active: 0,
            })),
            remaining: Aligned(AtomicUsize::new(0)),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        for id in 1..threads {
            let s = Arc::clone(&shared);
            let mask = if pin_enabled {
                topo.core_masks.get(id).copied().unwrap_or(0)
            } else {
                0
            };
            let h = thread::Builder::new()
                .name(format!("qwen-cpu-{id}"))
                .spawn(move || worker_loop(s, id, primary_cap, mask))?;
            workers.push(h);
        }
        Ok(Self {
            shared,
            workers,
            primary_cap,
            epoch0: 0,
            epoch1: 0,
            caller_id: thread::current().id(),
            prev_affinity,
        })
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub(super) fn report(&self) {
        eprintln!(
            "cpu_threads={} small_batch_cap={} caller_pinned={}",
            self.threads(),
            self.dispatch_threads(1),
            self.prev_affinity != 0
        );
    }

    /// Optimal worker count for a projection of `batch` tokens:
    /// - Memory-bandwidth-bound small-batch decode (`batch <= 3`) stays strictly inside the
    ///   primary L3 / P-core domain (`primary_cap`, e.g., 8 CCD0 physical cores on dual-CCD
    ///   Ryzen 9, or P-cores on Intel hybrid): ZERO cross-CCD sync, max boost, faster decode!
    /// - Compute-bound prefill & high-concurrency (`batch >= 4`) fires ALL configured cores!
    #[inline]
    pub(super) fn dispatch_threads(&self, batch: usize) -> usize {
        if batch <= 3 && self.primary_cap >= 4 && self.threads() > self.primary_cap {
            self.primary_cap
        } else {
            self.threads()
        }
    }

    /// Execute `f(tid, nthreads)` on `nthreads` threads (`0` is the calling thread).
    /// Blocks until all woken worker threads finish, so borrowed data in `f` is strictly scoped.
    #[inline]
    pub fn scope<F>(&mut self, max_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        let n = self.threads().min(max_threads).max(1);
        if n <= 1 {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *const (), tid: usize, n: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(tid, n);
        }
        let need_tier1 = n > self.primary_cap;
        let woken = if need_tier1 {
            self.workers.len()
        } else {
            self.primary_cap - 1
        };
        unsafe {
            *self.shared.task.0.get() = ScopedTask {
                func: trampoline::<F>,
                ctx: (&f as *const F).cast(),
                active: n,
            };
        }
        self.shared.remaining.0.store(woken, Ordering::Relaxed);
        if need_tier1 {
            self.epoch1 += 1;
            self.shared.tier1.wake(self.epoch1);
        }
        self.epoch0 += 1;
        self.shared.tier0.wake(self.epoch0);
        // Calling thread executes tid = 0.
        f(0, n);
        while self.shared.remaining.0.load(Ordering::Acquire) != 0 {
            core::hint::spin_loop();
        }
    }

    pub(super) fn run<const SIX: bool>(
        &mut self,
        job: &Projection<'_, SIX>,
        first: usize,
        bytes: &Weights,
        out: &mut [f32],
    ) {
        let stride = job.weights.len() / job.rows;
        let rows = bytes.len() / stride;
        assert_eq!(bytes.len(), rows * stride);
        assert!(first + rows <= job.rows);
        let n = self.threads().min(rows.div_ceil(64));
        if n <= 1 {
            compute_block(job, first, bytes, out);
            return;
        }
        let weight_slice: &[u8] = bytes;
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        let total_rows = job.rows;
        self.scope(n, |tid, nthreads| {
            let start = rows * tid / nthreads;
            let end = rows * (tid + 1) / nthreads;
            if start < end {
                let slice = &weight_slice[start * stride..end * stride];
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
                debug_assert_eq!(out_len % total_rows, 0);
                compute_block(job, first + start, slice, out_slice);
            }
        });
    }

    /// Execute K independent projections sharing `act` in ONE single thread-pool barrier.
    pub fn run_grouped<const K: usize>(
        &mut self,
        act: &[Activation],
        cols: usize,
        matrices: &[(&[u8], usize, bool); K],
        dest: &mut [&mut [f32]; K],
    ) {
        let total_rows: usize = matrices.iter().map(|m| m.1).sum();
        let batch = act.len();
        let n = self.threads().min(total_rows.div_ceil(64));
        let mut ptrs = [0usize; K];
        let mut lens = [0usize; K];
        for i in 0..K {
            ptrs[i] = dest[i].as_mut_ptr() as usize;
            lens[i] = matrices[i].1 * batch;
        }
        self.scope(n, |tid, nthreads| {
            let g_start = total_rows * tid / nthreads;
            let g_end = total_rows * (tid + 1) / nthreads;
            let mut base = 0usize;
            for k in 0..K {
                let (weights, rows, six) = matrices[k];
                let lo = g_start.max(base);
                let hi = g_end.min(base + rows);
                if lo < hi {
                    let r0 = lo - base;
                    let r1 = hi - base;
                    let stride = (cols / 256) * if six { 210 } else { 144 };
                    let w_slice = &weights[r0 * stride..r1 * stride];
                    let out_slice =
                        unsafe { std::slice::from_raw_parts_mut(ptrs[k] as *mut f32, lens[k]) };
                    if six {
                        let p = Projection::<true> {
                            offset: 0,
                            cols,
                            rows,
                            weights,
                            act,
                        };
                        compute_block(&p, r0, w_slice, out_slice);
                    } else {
                        let p = Projection::<false> {
                            offset: 0,
                            cols,
                            rows,
                            weights,
                            act,
                        };
                        compute_block(&p, r0, w_slice, out_slice);
                    }
                }
                base += rows;
            }
        });
    }

    /// Fused Gate + Up + SwiGLU in ONE thread-pool dispatch, avoiding intermediate `up` writes.
    pub fn run_swiglu(
        &mut self,
        act: &[Activation],
        cols: usize,
        rows: usize,
        gate_w: &[u8],
        up_w: &[u8],
        out: &mut [f32],
    ) {
        let batch = act.len();
        let stride = (cols / 256) * 144;
        let out_ptr = out.as_mut_ptr() as usize;
        let n = self.threads().min(rows.div_ceil(64));
        self.scope(n, |tid, nthreads| {
            let start = rows * tid / nthreads;
            let end = rows * (tid + 1) / nthreads;
            if start >= end {
                return;
            }
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, rows * batch) };
            let chunk = (512 / batch.max(1)).clamp(8, 64);
            let mut up_buf = [0.0f32; 512];
            let mut r = start;
            while r < end {
                let m = (end - r).min(chunk);
                let gw = &gate_w[r * stride..(r + m) * stride];
                let uw = &up_w[r * stride..(r + m) * stride];
                let gp = Projection::<false> {
                    offset: 0,
                    cols,
                    rows,
                    weights: gate_w,
                    act,
                };
                compute_block(&gp, r, gw, out_slice);
                let up_p = Projection::<false> {
                    offset: 0,
                    cols,
                    rows: m,
                    weights: uw,
                    act,
                };
                compute_block(&up_p, 0, uw, &mut up_buf[..m * batch]);
                for b in 0..batch {
                    let dst = &mut out_slice[b * rows + r..b * rows + r + m];
                    let up = &up_buf[b * m..(b + 1) * m];
                    crate::swiglu_slice(dst, up);
                }
                r += m;
            }
        });
    }

    /// Single-dispatch parallel fused LM Head + Argmax over all 151,646 Q6_K rows.
    /// Zero logit buffer writes; deterministic tie-breaking (smallest ID wins).
    pub fn run_pick(&mut self, act: &[Activation], emb_weights: &[u8]) -> [u32; 8] {
        const VOCAB: usize = 151_646;
        const SKIP: usize = 151_644;
        const COLS: usize = 2560;
        const STRIDE: usize = 2100;
        let batch = act.len();
        let n = self.threads().min(VOCAB.div_ceil(256));
        let mut locals = [[(f32::NEG_INFINITY, 151_645u32); 8]; 64];
        let locals_ptr = locals.as_mut_ptr() as usize;
        self.scope(n, |tid, nthreads| {
            let start = VOCAB * tid / nthreads;
            let end = VOCAB * (tid + 1) / nthreads;
            let mut best = [(f32::NEG_INFINITY, 151_645u32); 8];
            const CHUNK: usize = 64;
            let mut logits = [0.0f32; CHUNK * 8];
            let mut r = start;
            while r < end {
                let m = (end - r).min(CHUNK);
                let slice = &emb_weights[r * STRIDE..(r + m) * STRIDE];
                let p = Projection::<true> {
                    offset: 0,
                    cols: COLS,
                    rows: m,
                    weights: slice,
                    act,
                };
                compute_block(&p, 0, slice, &mut logits[..m * batch]);
                for b in 0..batch {
                    let row_logits = &logits[b * m..(b + 1) * m];
                    let (mut bv, mut bi) = best[b];
                    for (i, &val) in row_logits.iter().enumerate() {
                        let id = r + i;
                        if id != SKIP && val > bv {
                            bv = val;
                            bi = id as u32;
                        }
                    }
                    best[b] = (bv, bi);
                }
                r += m;
            }
            unsafe {
                *(locals_ptr as *mut [(f32, u32); 8]).add(tid) = best;
            }
        });
        let mut best = [(f32::NEG_INFINITY, 151_645u32); 8];
        for tid in 0..n {
            for b in 0..batch {
                let (val, id) = locals[tid][b];
                if val > best[b].0 || (val == best[b].0 && id < best[b].1) {
                    best[b] = (val, id);
                }
            }
        }
        best.map(|t| t.1)
    }

    pub(super) fn run_transposed(
        &mut self,
        mat: &super::transposed::Transposed,
        act: &[Activation],
        out: &mut [f32],
    ) {
        let session = super::transposed::Session::start(&[mat], act.len(), 0);
        let code = session.codes[0];
        let groups = mat.groups();
        let rows = mat.rows();
        let tile = mat.tile_size();
        let tiles = groups / tile;
        let n = self
            .dispatch_threads(act.len())
            .min(groups.div_ceil(4))
            .min(tiles.max(1));
        if n <= 1 {
            super::transposed::dispatch(mat, 0, groups, act, out, rows, code);
            return;
        }
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        self.scope(n, |tid, nthreads| {
            let g0 = (tiles * tid / nthreads) * tile;
            let g1 = (tiles * (tid + 1) / nthreads) * tile;
            if g0 < g1 {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
                super::transposed::dispatch(mat, g0, g1, act, out_slice, rows, code);
            }
        });
    }

    pub(super) fn run_grouped_transposed<const K: usize>(
        &mut self,
        act: &[Activation],
        matrices: [&super::transposed::Transposed; K],
        dest: &mut [&mut [f32]; K],
    ) {
        let batch = act.len();
        let session = super::transposed::Session::start(&matrices, batch, 1);
        let codes = session.codes;
        let total_groups: usize = matrices.iter().map(|m| m.groups()).sum();
        let n = self.dispatch_threads(batch).min(total_groups.div_ceil(4));
        let mut ptrs = [0usize; K];
        let mut lens = [0usize; K];
        for i in 0..K {
            ptrs[i] = dest[i].as_mut_ptr() as usize;
            lens[i] = matrices[i].rows() * batch;
        }
        self.scope(n, |tid, nthreads| {
            let g_start = total_groups * tid / nthreads;
            let g_end = total_groups * (tid + 1) / nthreads;
            let mut base = 0usize;
            for k in 0..K {
                let mat = matrices[k];
                let mg = mat.groups();
                let lo = g_start.max(base);
                let hi = g_end.min(base + mg);
                if lo < hi {
                    let out_slice =
                        unsafe { std::slice::from_raw_parts_mut(ptrs[k] as *mut f32, lens[k]) };
                    super::transposed::dispatch(
                        mat,
                        lo - base,
                        hi - base,
                        act,
                        out_slice,
                        mat.rows(),
                        codes.get(k).copied().unwrap_or(0),
                    );
                }
                base += mg;
            }
        });
    }

    pub(super) fn run_swiglu_transposed(
        &mut self,
        act: &[Activation],
        gate: &super::transposed::Transposed,
        up: &super::transposed::Transposed,
        out: &mut [f32],
    ) {
        let session = super::transposed::Session::start(&[gate, up], act.len(), 2);
        let code = session.codes[0];
        let groups = gate.groups();
        let n = self.dispatch_threads(act.len()).min(groups.div_ceil(4));
        if n <= 1 {
            super::transposed::dispatch_pair(gate, up, 0, groups, act, out, code);
            return;
        }
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        self.scope(n, |tid, nthreads| {
            let g0 = groups * tid / nthreads;
            let g1 = groups * (tid + 1) / nthreads;
            if g0 < g1 {
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len) };
                super::transposed::dispatch_pair(gate, up, g0, g1, act, out_slice, code);
            }
        });
    }

    pub(super) fn shared_pick(
        &mut self,
        act: &[Activation],
        emb: &super::transposed::Transposed,
    ) -> [u32; 64] {
        let groups = emb.groups();
        let n = self.dispatch_threads(act.len()).min(groups.div_ceil(16));
        assert!(n > 0 && n <= 64 && act.len() <= 64);
        // Each worker owns one local top-1 per output. Reduce only after scope joins.
        let mut local = vec![[(f32::NEG_INFINITY, u32::MAX); 64]; n];
        let ptr = local.as_mut_ptr() as usize;
        self.scope(n, |tid, nt| {
            let best = unsafe { &mut *(ptr as *mut [(f32, u32); 64]).add(tid) };
            super::transposed::shared_pick(
                emb,
                groups * tid / nt,
                groups * (tid + 1) / nt,
                act,
                best,
            );
        });
        let mut out = [(f32::NEG_INFINITY, u32::MAX); 64];
        for part in local {
            for (b, &(val, id)) in out.iter_mut().zip(&part).take(act.len()) {
                if val > b.0 || (val == b.0 && id < b.1) {
                    *b = (val, id);
                }
            }
        }
        out.map(|b| if b.1 == u32::MAX { 0 } else { b.1 })
    }
    pub(super) fn run_pick_transposed(
        &mut self,
        act: &[Activation],
        emb: &super::transposed::Transposed,
    ) -> [u32; 8] {
        let batch = act.len();
        let groups = emb.groups();
        let n = self.dispatch_threads(batch).min(groups.div_ceil(16));
        let mut locals = [[(f32::NEG_INFINITY, 151_645u32); 8]; 64];
        let locals_ptr = locals.as_mut_ptr() as usize;
        self.scope(n, |tid, nthreads| {
            let g0 = groups * tid / nthreads;
            let g1 = groups * (tid + 1) / nthreads;
            let mut best = [(f32::NEG_INFINITY, 151_645u32); 8];
            if g0 < g1 {
                super::transposed::run_pick_groups(emb, g0, g1, act, &mut best);
            }
            unsafe {
                *(locals_ptr as *mut [(f32, u32); 8]).add(tid) = best;
            }
        });
        let mut best = [(f32::NEG_INFINITY, 151_645u32); 8];
        for tid in 0..n {
            for b in 0..batch {
                let (val, id) = locals[tid][b];
                if val > best[b].0 || (val == best[b].0 && id < best[b].1) {
                    best[b] = (val, id);
                }
            }
        }
        best.map(|t| t.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn thread_limits_include_the_caller() {
        assert!(Pool::new(0).is_err());
        assert!(Pool::new(65).is_err());
        assert_eq!(Pool::new(1).unwrap().threads(), 1);
        assert_eq!(Pool::new(4).unwrap().threads(), 4);
        let mut p = Pool::new(12).unwrap();
        for &req in &[1, 4, 8, 9, 12, 8, 2, 12, 6] {
            let sum = AtomicUsize::new(0);
            p.scope(req, |tid, n| {
                assert_eq!(n, req);
                sum.fetch_add(tid + 1, Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), req * (req + 1) / 2);
        }
    }

    fn check<const SIX: bool>(pool: &mut Pool, cols: usize, batch: usize, first: usize, n: usize) {
        let rows = first + n + 5;
        let stride = (cols / 256) * if SIX { 210 } else { 144 };
        let mut seq = 123u32;
        let mut next = || {
            seq = seq.wrapping_mul(1664525).wrapping_add(1013904223);
            (seq >> 24) as u8
        };
        let mut w: Vec<_> = (0..rows * stride).map(|_| next()).collect();
        for b in w.chunks_exact_mut(if SIX { 210 } else { 144 }) {
            if SIX {
                b[208..].copy_from_slice(&[0, 0x28]);
            } else {
                b[..4].copy_from_slice(&[0, 0x29, 0, 0x24]);
            }
        }
        let act: Vec<_> = (0..batch)
            .map(|_| {
                let mut a: Activation = unsafe { std::mem::zeroed() };
                a.quantize(&(0..cols).map(|_| next() as f32 - 128.).collect::<Vec<_>>());
                a
            })
            .collect();
        let j = Projection::<SIX> {
            offset: 0,
            rows,
            cols,
            weights: &w,
            act: &act,
        };
        let bytes = Arc::new(w[first * stride..(first + n) * stride].to_vec());
        let mut gold = vec![-777.25; batch * rows];
        let mut actual = gold.clone();
        for (i, row) in bytes.chunks_exact(stride).enumerate() {
            for (pos, a) in act.iter().enumerate() {
                gold[pos * rows + first + i] = a.row::<SIX>(row);
            }
            #[cfg(target_feature = "avx2")]
            if i == 0 && batch == 8 {
                let values = Activation::rows::<SIX, 8>(&act, row);
                for (j, v) in values.iter().enumerate() {
                    assert_eq!(v.to_bits(), gold[j * rows + first].to_bits());
                }
            }
        }
        pool.run(&j, first, &Weights::Buffer(bytes.clone()), &mut actual);
        assert_eq!(Arc::strong_count(&bytes), 1, "workers kept a file block");
        assert!(
            gold.iter()
                .zip(actual)
                .all(|(x, y)| x.to_bits() == y.to_bits()),
            "Q{} {cols}x{rows} batch {batch}",
            if SIX { 6 } else { 4 }
        );
    }

    #[test]
    fn parallel_rows_match_serial_bits_and_preserve_the_rest_of_each_output() {
        for threads in [1, 3, 8] {
            let mut pool = Pool::new(threads).unwrap();
            for b in [1, 8, 4, 3, 1] {
                check::<false>(&mut pool, 2560, b, 7, 1031);
                check::<true>(&mut pool, 9728, b, 3, 509);
                check::<false>(&mut pool, 4096, b, 0, 2);
            }
        }
    }
}
