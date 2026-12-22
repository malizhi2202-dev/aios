use super::{
    Instant, Pool,
    expert::{Expert, Readers},
    q8,
    weights::Weights,
};
use crate::host::{Precision, adaptive::Vector};
use std::{collections::VecDeque, sync::OnceLock};
type V = Vec<f32>;
mod schedule;
mod history;
mod top;
#[cfg(feature = "dflash-probe")]
mod draft_probe;
use top::top_id;
fn dot(x: &[f32], y: &[f32]) -> f32 {
    #[cfg(target_feature = "avx512f")]
    if x.len() >= 16 {
        unsafe {
            use std::arch::x86_64::*;
            let mut acc = _mm512_setzero_ps();
            let n = x.len() & !15;
            let mut i = 0;
            while i < n {
                acc = _mm512_fmadd_ps(
                    _mm512_loadu_ps(x.as_ptr().add(i)),
                    _mm512_loadu_ps(y.as_ptr().add(i)),
                    acc,
                );
                i += 16;
            }
            let mut s = _mm512_reduce_add_ps(acc);
            for j in n..x.len() {
                s += x[j] * y[j];
            }
            return s;
        }
    }
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn exp_ps_512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    unsafe {
        use std::arch::x86_64::*;
        let hi = _mm512_set1_ps(88.3762626647949);
        let lo = _mm512_set1_ps(-88.3762626647949);
        let x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
        let n = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634)));
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375), x);
        let r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4), r);
        let mut p = _mm512_set1_ps(1.9875691500e-4);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1));
        p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), r);
        p = _mm512_add_ps(p, _mm512_set1_ps(1.0));
        let ni = _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127));
        let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(ni));
        _mm512_mul_ps(p, pow2n)
    }
}
#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn sigmoid_ps_512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    unsafe {
        use std::arch::x86_64::*;
        let one = _mm512_set1_ps(1.0);
        let neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
        _mm512_div_ps(one, _mm512_add_ps(one, exp_ps_512(neg)))
    }
}
#[inline]
fn mix_gate_post(part: &mut [f32], hs: &[f32]) {
    assert_eq!(part.len(), hs.len());
    #[cfg(target_feature = "avx512f")]
    {
        unsafe {
            use std::arch::x86_64::*;
            let q = _mm512_set1_ps(0.25);
            let n16 = part.len() & !15;
            let mut idx = 0;
            while idx < n16 {
                let vv = _mm512_loadu_ps(part.as_ptr().add(idx));
                let vh = _mm512_loadu_ps(hs.as_ptr().add(idx));
                let res = _mm512_mul_ps(_mm512_mul_ps(sigmoid_ps_512(vv), vh), q);
                _mm512_storeu_ps(part.as_mut_ptr().add(idx), res);
                idx += 16;
            }
            // Projection workers may split a gate at any lane. Keep the tail
            // on the same sigmoid approximation as all complete vectors.
            if n16 < part.len() {
                let mask = ((1u32 << (part.len() - n16)) - 1) as u16;
                let vv = _mm512_maskz_loadu_ps(mask, part.as_ptr().add(n16));
                let vh = _mm512_maskz_loadu_ps(mask, hs.as_ptr().add(n16));
                let res = _mm512_mul_ps(_mm512_mul_ps(sigmoid_ps_512(vv), vh), q);
                _mm512_mask_storeu_ps(part.as_mut_ptr().add(n16), mask, res);
            }
        }
        return;
    }
    #[cfg(not(target_feature = "avx512f"))]
    for (v, &h) in part.iter_mut().zip(hs) {
        *v = sigmoid(*v) * h * 0.25
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub(super) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
// Unlike the other RMSNorms, the delta output scale is stored directly.
// output_gate_type is sigmoid even though hidden_act is SiLU.
fn gate_delta(y: &mut [f32], w: &[f32], z: &[f32]) {
    let scale = (dot(y, y) / 128. + 1e-6).sqrt().recip();
    #[cfg(target_feature = "avx512f")]
    unsafe {
        use std::arch::x86_64::*;
        let vs = _mm512_set1_ps(scale);
        for c in 0..8 {
            let off = c * 16;
            let vy = _mm512_loadu_ps(y.as_ptr().add(off));
            let vw = _mm512_loadu_ps(w.as_ptr().add(off));
            let vz = _mm512_loadu_ps(z.as_ptr().add(off));
            let res = _mm512_mul_ps(_mm512_mul_ps(vy, _mm512_mul_ps(vs, vw)), sigmoid_ps_512(vz));
            _mm512_storeu_ps(y.as_mut_ptr().add(off), res);
        }
        return;
    }
    #[cfg(not(target_feature = "avx512f"))]
    for j in 0..128 {
        y[j] *= scale * w[j] * sigmoid(z[j])
    }
}
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v = (*v - max).exp()
    }
    let sum: f32 = x.iter().sum();
    for v in x {
        *v /= sum
    }
}
use std::sync::atomic::{AtomicU64, Ordering as AOrd};

pub(super) struct Prof {
    pub ple: AtomicU64,
    pub mix: AtomicU64,
    pub lin_proj: AtomicU64,
    pub lin_undo: AtomicU64,
    pub lin_delta: AtomicU64,
    pub full_attn: AtomicU64,
    pub moe: AtomicU64,
    pub head: AtomicU64,
    pub calls: AtomicU64,
}
impl Prof {
    const fn new() -> Self {
        Self {
            ple: AtomicU64::new(0),
            mix: AtomicU64::new(0),
            lin_proj: AtomicU64::new(0),
            lin_undo: AtomicU64::new(0),
            lin_delta: AtomicU64::new(0),
            full_attn: AtomicU64::new(0),
            moe: AtomicU64::new(0),
            head: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }
    pub fn dump(&self) {
        if !prof_enabled() {
            return;
        }
        let ms = |a: &AtomicU64| a.load(AOrd::Relaxed) as f64 / 1e6;
        let c = self.calls.load(AOrd::Relaxed);
        eprintln!(
            "PROF calls={c} ple={:.1}ms mix={:.1}ms lin_proj={:.1}ms lin_undo={:.1}ms lin_delta={:.1}ms full_attn={:.1}ms moe={:.1}ms head={:.1}ms",
            ms(&self.ple),
            ms(&self.mix),
            ms(&self.lin_proj),
            ms(&self.lin_undo),
            ms(&self.lin_delta),
            ms(&self.full_attn),
            ms(&self.moe),
            ms(&self.head),
        );
    }
}
pub(super) static PROF: Prof = Prof::new();
#[inline]
fn prof_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("AIOS_PROFILE").as_deref() == Ok("1"))
}
#[inline]
fn prof_add(slot: &AtomicU64, start: Option<Instant>) {
    if let Some(t) = start {
        slot.fetch_add(t.elapsed().as_nanos() as u64, AOrd::Relaxed);
    }
}

fn norm(x: &[f32], weight: &[f32], group: usize) -> V {
    assert_eq!(x.len(), weight.len());
    let mut y = vec![0f32; x.len()];
    #[cfg(target_feature = "avx512f")]
    if group % 16 == 0 {
        unsafe {
            use std::arch::x86_64::*;
            let one = _mm512_set1_ps(1.0);
            for (base, (xc, wc)) in x
                .chunks_exact(group)
                .zip(weight.chunks_exact(group))
                .enumerate()
            {
                let r = (dot(xc, xc) / group as f32 + 1e-6).sqrt().recip();
                let vr = _mm512_set1_ps(r);
                let yp = y.as_mut_ptr().add(base * group);
                let mut i = 0;
                while i < group {
                    let vx = _mm512_loadu_ps(xc.as_ptr().add(i));
                    let vw = _mm512_add_ps(one, _mm512_loadu_ps(wc.as_ptr().add(i)));
                    _mm512_storeu_ps(yp.add(i), _mm512_mul_ps(_mm512_mul_ps(vx, vr), vw));
                    i += 16;
                }
            }
            return y;
        }
    }
    y.copy_from_slice(x);
    for chunk in y.chunks_exact_mut(group) {
        let r = (dot(chunk, chunk) / group as f32 + 1e-6).sqrt().recip();
        for v in chunk {
            *v *= r
        }
    }
    for (v, w) in y.iter_mut().zip(weight) {
        *v *= 1. + w
    }
    y
}
fn conv(history: &mut VecDeque<V>, x: V, w: &[f32], d: usize) -> V {
    history.push_front(x);
    history.truncate(3 * d + 1);
    let len = history[0].len();
    let mut y = vec![0.; len];
    for (j, z) in history.iter().step_by(d).enumerate() {
        let tap = 3 - j;
        for i in 0..len {
            y[i] += z[i] * w[i * 4 + tap]
        }
    }
    #[cfg(target_feature = "avx512f")]
    if len % 16 == 0 {
        unsafe {
            use std::arch::x86_64::*;
            let mut i = 0;
            while i < len {
                let vy = _mm512_loadu_ps(y.as_ptr().add(i));
                _mm512_storeu_ps(y.as_mut_ptr().add(i), _mm512_mul_ps(vy, sigmoid_ps_512(vy)));
                i += 16;
            }
            return y;
        }
    }
    for v in &mut y {
        *v = silu(*v);
    }
    y
}

#[derive(Default, Clone)]
pub struct State {
    conv: VecDeque<V>,
    ple: VecDeque<V>,
    rec: V,
    pub(super) kv: history::History,
    pub precision: Precision,
}

// Reuse the backing buffers across verification rounds. Each speculative position has its own
// boundary. Restore discarded positions in reverse order. KV is append-only and needs no copy.
#[derive(Default)]
pub struct Undo {
    conv: VecDeque<V>,
    ple: VecDeque<V>,
    rec: V,
}
impl State {
    pub fn new(precision: Precision) -> Self {
        Self {
            precision,
            ..Self::default()
        }
    }
}
impl Undo {
    pub fn rollback(&mut self, st: &mut State) {
        if st.kv.is_empty() {
            std::mem::swap(&mut st.rec, &mut self.rec);
            std::mem::swap(&mut st.conv, &mut self.conv);
            std::mem::swap(&mut st.ple, &mut self.ple);
        } else {
            st.kv.pop();
        }
    }
}
#[derive(Default)]
pub struct Cache {
    lru: VecDeque<Expert>,
    // Only the draft cache of a single-stream joint session uses these.
    scratch: Vec<Vec<Undo>>,
}
impl Cache {
    pub(super) fn take_scratch(&mut self, depth: usize) -> Vec<Vec<Undo>> {
        let slots = std::mem::take(&mut self.scratch);
        if slots.len() == 40 && slots.iter().all(|layer| layer.len() == depth) {
            slots
        } else {
            Vec::new()
        }
    }
    pub(super) fn return_scratch(&mut self, mut slots: Vec<Vec<Undo>>) -> usize {
        let mut floats = 0;
        for save in slots.iter_mut().flatten() {
            // Retain capacity only. resize() initializes the logical range
            // before the next snapshot, even after a rollback swaps buffers.
            save.rec.clear();
            save.conv.clear();
            save.ple.clear();
            floats += save.rec.capacity();
        }
        self.scratch = slots;
        floats * std::mem::size_of::<f32>()
    }
}
#[test]
fn recycled_undo_has_capacity_but_no_prior_state() {
    let mut cache = Cache::default();
    let mut slots: Vec<_> = (0..40).map(|_| vec![Undo::default()]).collect();
    let mut prior = State::default();
    prior.rec = vec![7.; 32];
    prior.conv.push_back(vec![1.]);
    prior.ple.push_back(vec![2.]);
    slots[0][0].rollback(&mut prior);
    assert!(cache.return_scratch(slots) >= 128);
    let mut reuse = cache.take_scratch(1);
    let save = &mut reuse[0][0];
    assert!(save.rec.is_empty() && save.conv.is_empty() && save.ple.is_empty());
    assert!(save.rec.capacity() >= 32);
    save.rec.resize(32, 0.);
    assert_eq!(save.rec, vec![0.; 32]);
    cache.return_scratch(reuse);
    assert!(cache.take_scratch(2).is_empty());
}
/// Restrict the two optional weight-sharing sites independently of KV reuse.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum WaveWeights {
    Off,
    Ffn,
    #[default]
    All,
}
#[derive(Default, Clone, Copy)]
pub(super) struct MoeParts {
    pub small_hits: usize,
    pub small_vectors: usize,
    pub paired_vectors: usize,
    pub verified_vectors: usize,
    pub small_ms: f64,
    pub layers: usize,
    pub hits: usize,
    pub cold: usize,
    pub singles: usize,
    pub parallel: usize,
    pub checked: usize,
    pub dense_ms: f64,
    pub hit_ms: f64,
    pub cold_ms: f64,
    pub single_ms: f64,
    pub read_ms: f64,
    pub read_groups: usize,
    pub fully_hidden: usize,
    pub delayed_gpu: usize,
    pub span_ns: u64,
    pub tail_ns: u64,
}
// Owned by one joint wave. The draft and common prefix deliberately do not
// share this clock. Each lap charges one non-overlapping interval in ns.
#[derive(Default)]
pub(super) struct CoreParts {
    last: Option<Instant>,
    calls: usize,
    rows: usize,
    snapshots: usize,
    ple: u64,
    mix_att: u64,
    mix_ffn: u64,
    lin_in: u64,
    lin_out: u64,
    prep: u64,
    state: u64,
    save: u64,
    full_in: u64,
    full_out: u64,
    kv: u64,
    pub(super) rollback: u64,
    head_dx: u64,
}
impl CoreParts {
    fn start(&mut self) {
        self.last = Some(Instant::now());
    }
    #[inline]
    fn lap(&mut self) -> u64 {
        let now = Instant::now();
        now.duration_since(self.last.replace(now).expect("unstarted core timer")).as_nanos() as u64
    }
    pub(super) fn report(&self, wave: usize, stage: &str) {
        println!(
            "core={wave} stage={stage} calls={} rows={} snapshots={} ple={} mix_att={} mix_ffn={} lin_in={} lin_out={} prep={} state={} save={} full_in={} full_out={} kv={} rollback={} head_dx={}",
            self.calls, self.rows, self.snapshots, self.ple, self.mix_att, self.mix_ffn,
            self.lin_in, self.lin_out, self.prep, self.state, self.save,
            self.full_in, self.full_out, self.kv, self.rollback, self.head_dx
        );
    }
}
#[derive(Default)]
pub(super) struct PleParts {
    table: super::weights::TableTiming,
    lookup: u64,
    key: u64,
    value: u64,
    post: u64,
    positions: usize,
}
impl PleParts {
    pub(super) fn report(&self, wave: usize, stage: &str) {
        let t = &self.table;
        println!(
            "ple_split={wave} stage={stage} positions={} reads={} mapped={} access_ns={} slow={} slow_ns={} max_ns={} lookup_ns={} key_ns={} value_ns={} post_ns={}",
            self.positions, t.reads, t.mapped, t.ns, t.slow, t.slow_ns, t.max_ns,
            self.lookup, self.key, self.value, self.post
        );
    }
}
#[derive(Default)]
pub struct Stats {
    pub(super) ple_parts: Option<Box<[PleParts; 2]>>,
    pub(super) core: Option<Box<[CoreParts; 2]>>,
    pub(super) skip_prompt_undo: bool,
    pub(super) swap: Option<SwapStats>,
    pub(super) together: Option<bool>,
    pub(super) joint_shared: usize,
    pub(super) joint_shared_ms: f64,
    pub(super) cold_first: bool,
    pub(super) reuse_rows: bool,
    pub(super) reused_cpu: usize,
    pub(super) reused_gpu: usize,
    pub(super) pair_hits: bool,
    pub(super) quad_hits: bool,
    pub(super) check_quad: bool,
    pub(super) quad_vectors: usize,
    pub(super) draft_prefetch: bool,
    pub(super) draft_probes: usize,
    pub(super) verify_hits: bool,
    pub(super) moe_parts: Option<[MoeParts; 2]>,
    pub(super) cold_rows: bool,
    pub(super) check_rows: bool,
    pub joint: bool,
    pub after_first: bool,
    pub hot_wait_ms: f64,
    pub fused_jobs: usize,
    pub jobs: usize,
    pub tiles: usize,
    pub tile_reuse: usize,
    pub queued: usize,
    pub ready: usize,
    pub wave_weights: WaveWeights,
    pub dense_reused: usize,
    pub head_reused: usize,
    pub share: bool,
    pub shared: usize,
    pub row_calls: usize,
    pub column_calls: usize,
    pub shared_later: usize,
    pub depth_stop: usize,
    pub late_stop: usize,
    pub rolling_reads: usize,
    pub guide_hit: usize,
    pub guide_used: usize,
    pub guide_correct: usize,
    pub draft_ms: f64,
    pub attempted: usize,
    pub accepted: usize,
    pub misses: usize,
    pub moe_ms: f64,
    pub io_ms: f64,
    pub head_ms: f64,
    pub wait_ms: f64,
    pub dispatch_ms: f64,
    pub predict_ms: f64,
    pub guesses: usize,
    pub correct: usize,
}

// Positions run in order. Each expert occurs once per route, so only its
// first worker writes the corresponding slots of later positions.
struct Shared<'a> {
    inputs: &'a [V],
    projected: Vec<V>,
    routes: Vec<Vec<usize>>,
    values: Vec<[OnceLock<V>; 8]>,
}
impl Shared<'_> {
    fn evaluate(&self, expert: &Expert, pos: usize) -> V {
        let mut slots = [(pos, 0); 8];
        let mut n = 1;
        for j in pos + 1..self.routes.len() {
            if let Some(i) = self.routes[j].iter().position(|&id| id == expert.id) {
                slots[n] = (j, i);
                n += 1;
            }
        }
        match n {
            1 => self.compute::<1>(expert, &slots),
            2 => self.compute::<2>(expert, &slots),
            3 => self.compute::<3>(expert, &slots),
            4 => self.compute::<4>(expert, &slots),
            5 => self.compute::<5>(expert, &slots),
            6 => self.compute::<6>(expert, &slots),
            7 => self.compute::<7>(expert, &slots),
            8 => self.compute::<8>(expert, &slots),
            _ => unreachable!(),
        }
    }
    fn compute<const N: usize>(&self, expert: &Expert, slots: &[(usize, usize); 8]) -> V {
        let rows = expert.grouped::<N>(
            std::array::from_fn(|k| self.inputs[slots[k].0].as_slice()),
            std::array::from_fn(|k| {
                self.projected
                    .get(slots[k].0)
                    .map_or(&[][..], Vec::as_slice)
            }),
        );
        let mut rows = rows.into_iter();
        let first = rows.next().unwrap();
        for (row, &(j, i)) in rows.zip(&slots[1..]) {
            self.values[j][i].set(row).unwrap();
        }
        first
    }
    fn evaluate_slices(&self, id: usize, g: &[u8], d: &[u8], pos: usize) -> V {
        let mut slots = [(pos, 0); 8];
        let mut n = 1;
        for j in pos + 1..self.routes.len() {
            if let Some(i) = self.routes[j].iter().position(|&eid| eid == id) {
                slots[n] = (j, i);
                n += 1;
            }
        }
        macro_rules! run_n {
            ($k:literal) => {{
                let xs: [&[f32]; $k] = std::array::from_fn(|t| self.inputs[slots[t].0].as_slice());
                let rows = super::channel::guided::residual::tiled(g, d, xs, false, None);
                let mut iter = rows.into_iter();
                let first = iter.next().unwrap();
                for (row, &(j, i)) in iter.zip(&slots[1..n]) {
                    self.values[j][i].set(row).unwrap();
                }
                first
            }};
        }
        match n {
            1 => run_n!(1),
            2 => run_n!(2),
            3 => run_n!(3),
            4 => run_n!(4),
            5 => run_n!(5),
            6 => run_n!(6),
            7 => run_n!(7),
            8 => run_n!(8),
            _ => unreachable!(),
        }
    }
}
#[derive(Default)]
pub(super) struct SwapStats {
    pub verify: bool,
    pub saves: usize,
}

struct Layer<'a> {
    #[cfg(target_feature = "avx512vnni")]
    dx: Option<&'a mut super::dx12::Engine>,
    w: &'a Weights,
    pool: &'a mut Pool,
    prefix: String,
}
impl Layer<'_> {
    fn mv(&mut self, k: &str, x: &[f32]) -> V {
        let w = &self.w.matrices[&format!("{}{k}.weight", self.prefix)];
        q8::mv(self.pool, w, x)
    }
    fn vector(&self, k: &str) -> &[f32] {
        &self.w.vectors[&format!("{}{k}", self.prefix)]
    }
    fn batch<const N: usize>(&mut self, k: &str, x: &[V; N]) -> [V; N] {
        #[cfg(target_feature = "avx512vnni")]
        if let Some(engine) = self.dx.as_mut().filter(|engine| engine.attention) {
            let name = format!("{}{k}.weight", self.prefix);
            if let Some(y) = engine.project(&name, &self.w.matrices[&name], x) {
                return y;
            }
        }
        if N == 1 {
            return std::array::from_fn(|i| self.mv(k, &x[i]));
        }
        let w = &self.w.matrices[&format!("{}{k}.weight", self.prefix)];
        q8::batch_post(self.pool, w, x.each_ref().map(Vec::as_slice), |_, _, _| {})
    }
    fn fused<const N: usize, const M: usize>(&mut self, ks: [&str; M], x: &[V; N]) -> [[V; N]; M] {
        #[cfg(target_feature = "avx512vnni")]
        if self.dx.as_ref().is_some_and(|engine| engine.attention) && matches!(ks[0], "self_attn.q_proj" | "linear_attn.in_proj_qkv") {
            return ks.map(|k| self.batch(k, x));
        }
        let ws = ks.map(|k| self.w.matrices[&format!("{}{k}.weight", self.prefix)].as_slice());
        #[cfg(target_feature = "avx512vnni")]
        if matches!(ks[0], "self_attn.q_proj" | "linear_attn.in_proj_qkv")
            && let Some(engine) = self.dx.as_mut().filter(|d| d.dense)
        {
            let name = format!("{}{}.weight", self.prefix, ks[0]);
            let input = x.each_ref().map(Vec::as_slice);
            let z = if M == 4 { Some(ws[1]) } else { None };
            let (first, side) = engine.trunk(&name, ws[0], z, x, |skip| match M {
                3 => Vec::from(q8::batch_fused(self.pool, [ws[1], ws[2]], input, false)),
                4 => Vec::from(q8::batch_fused(self.pool, [&ws[1][skip..], ws[2], ws[3]], input, false)),
                _ => unreachable!(),
            });
            let mut result = std::iter::once(first).chain(side);
            return std::array::from_fn(|_| result.next().unwrap());
        }
        q8::batch_fused(self.pool, ws, x.each_ref().map(Vec::as_slice),
                        ks[0] == "linear_attn.in_proj_qkv")
    }
    fn mix<const N: usize>(&mut self, k: &str, x: &[V; N], inject: bool) -> ([V; N], [V; N]) {
        let scale = self.vector(&format!("{k}.hc_norm.weight"));
        let h = x.each_ref().map(|row| norm(row, scale, 2048));
        let (mut a, mut inj) = if inject {
            let down_k = format!("{k}.input_mix_weight_down");
            let inj_k = format!("{k}.block_inject_weight");
            let [a, mut inj] = self.fused([down_k.as_str(), inj_k.as_str()], &h);
            for v in inj.iter_mut().flatten() {
                *v = 2. * sigmoid(*v * 0.25)
            }
            (a, inj)
        } else {
            (
                self.batch(&format!("{k}.input_mix_weight_down"), &h),
                std::array::from_fn(|_| vec![]),
            )
        };
        for v in a.iter_mut().flatten() {
            *v = silu(*v * 0.25)
        }
        let w = &self.w.matrices[&format!("{}{k}.input_mix_weight_up.weight", self.prefix)];
        let post = |i: usize, base: usize, part: &mut [f32]| {
            let hs = &h[i][base..base + part.len()];
            mix_gate_post(part, hs);
        };
        let gates: [V; N] = if N == 1 {
            std::array::from_fn(|i| {
                q8::mv_post(self.pool, w, &a[i], |base, part| post(i, base, part))
            })
        } else {
            q8::batch_post(self.pool, w, a.each_ref().map(Vec::as_slice), post)
        };
        let mixed = gates.map(|gate| {
            let mut y = vec![0.; 2048];
            for stream in gate.chunks_exact(2048) {
                for (z, &v) in y.iter_mut().zip(stream) {
                    *z += v
                }
            }
            y
        });
        let _ = &mut inj;
        (mixed, inj)
    }
    fn ple(&mut self, st: &mut State, x: &mut [f32], ids: &[usize],
           mut timing: Option<&mut PleParts>) {
        let mut clock = timing.is_some().then(Instant::now);
        let mut lap = || {
            let now = Instant::now();
            now.duration_since(clock.replace(now).unwrap()).as_nanos() as u64
        };
        let data = self.w.ngram(ids, timing.as_deref_mut().map(|t| &mut t.table));
        if let Some(t) = timing.as_deref_mut() {
            t.lookup += lap();
            t.positions += 1;
        }
        let k = self.mv("ple.key_proj", &data);
        if let Some(t) = timing.as_deref_mut() {
            t.key += lap();
        }
        let v = self.mv("ple.value_proj", &data);
        if let Some(t) = timing.as_deref_mut() {
            t.value += lap();
        }
        let keys = norm(&k, self.vector("ple.norm_key.weight"), 2048);
        let query = norm(x, self.vector("ple.norm_query.weight"), 2048);
        let mut val = V::new();
        for (a, b) in keys.chunks(2048).zip(query.chunks(2048)) {
            let g = dot(a, b) / 2048f32.sqrt();
            let s = sigmoid(g.abs().max(1e-6).sqrt() * g.signum());
            val.extend(v.iter().map(|z| s * z))
        }
        let h = norm(&val, self.vector("ple.norm_conv.weight"), 2048);
        let y = conv(&mut st.ple, h, self.vector("ple.conv1d.weight"), 3);
        for i in 0..x.len() {
            x[i] += val[i] + y[i]
        }
        if let Some(t) = timing {
            t.post += lap();
        }
    }
    fn delta(&mut self, st: &mut State, raw: V, z: &[f32], a: &[f32], b: &[f32],
             previous: Option<&[f32]>, clock: Option<&mut CoreParts>) -> V {
        let mut qkv = conv(
            &mut st.conv,
            raw,
            self.vector("linear_attn.conv1d.weight"),
            1,
        );
        let vec = |k| &self.w.vectors[&format!("{}linear_attn.{k}", self.prefix)];
        let bias = vec("dt_bias");
        let log = vec("A_log");
        let w = vec("norm.weight");
        for head in qkv[..4096].chunks_mut(128) {
            let r = (dot(head, head) + 1e-6).sqrt().recip();
            for v in head {
                *v *= r
            }
        }
        st.rec.resize(32 * 128 * 128, 0.);
        if let Some(old) = previous { assert_eq!(old.len(), st.rec.len()); }
        let mut out = vec![0.; 4096];
        let n_threads = self.pool.threads().min(32);
        let chunk = 32usize.div_ceil(n_threads);
        let n_parts = 32usize.div_ceil(chunk);
        #[derive(Clone, Copy)]
        struct Ptr(*mut f32);
        unsafe impl Send for Ptr {}
        unsafe impl Sync for Ptr {}
        impl Ptr {
            #[inline]
            unsafe fn slice<'a>(self, off: usize, len: usize) -> &'a mut [f32] {
                unsafe { std::slice::from_raw_parts_mut(self.0.add(off), len) }
            }
        }
        let rec_ptr = Ptr(st.rec.as_mut_ptr());
        let out_ptr = Ptr(out.as_mut_ptr());
        if let Some(t) = clock {
            t.prep += t.lap();
        }
        self.pool.scope(n_parts, |tid, _| {
            let h0 = tid * chunk;
            let h1 = (h0 + chunk).min(32);
            for i in h0..h1 {
                let state = unsafe { rec_ptr.slice(i * 128 * 128, 128 * 128) };
                let old = previous.map(|v| &v[i * 128 * 128..(i+1) * 128 * 128]);
                let y = unsafe { out_ptr.slice(i * 128, 128) };
                let start = (i / 2) * 128;
                let q = &qkv[start..start + 128];
                let k = &qkv[2048 + start..2048 + start + 128];
                let dt = a[i] + bias[i];
                let decay = (-log[i].exp() * (dt.max(0.) + (-dt.abs()).exp().ln_1p())).exp();
                let beta = sigmoid(b[i]);
                let v_slice = &qkv[4096 + i * 128..4096 + i * 128 + 128];
                #[cfg(target_feature = "avx512f")]
                unsafe {
                    use std::arch::x86_64::*;
                    let vdec = _mm512_set1_ps(decay);
                    let mut dvec = [_mm512_setzero_ps(); 8];
                    for (r, (row, &ki)) in state.chunks_exact_mut(128).zip(k).enumerate() {
                        let vk = _mm512_set1_ps(ki);
                        let ptr = row.as_mut_ptr();
                        // The old state is owned by Undo for speculative rows.
                        let src = old.map_or(ptr.cast_const(), |v| v.as_ptr().add(r * 128));
                        for c in 0..8 {
                            let s = _mm512_mul_ps(_mm512_loadu_ps(src.add(c * 16)), vdec);
                            _mm512_storeu_ps(ptr.add(c * 16), s);
                            dvec[c] = _mm512_fmadd_ps(vk, s, dvec[c]);
                        }
                    }
                    let vbeta = _mm512_set1_ps(beta);
                    let vptr = v_slice.as_ptr();
                    for c in 0..8 {
                        dvec[c] = _mm512_mul_ps(
                            _mm512_sub_ps(_mm512_loadu_ps(vptr.add(c * 16)), dvec[c]),
                            vbeta,
                        );
                    }
                    let mut yvec = [_mm512_setzero_ps(); 8];
                    let inv_sq = 1.0 / 128f32.sqrt();
                    for (r, row) in state.chunks_exact_mut(128).enumerate() {
                        let vk = _mm512_set1_ps(k[r]);
                        let vq = _mm512_set1_ps(q[r] * inv_sq);
                        let ptr = row.as_mut_ptr();
                        for c in 0..8 {
                            let s = _mm512_fmadd_ps(vk, dvec[c], _mm512_loadu_ps(ptr.add(c * 16)));
                            _mm512_storeu_ps(ptr.add(c * 16), s);
                            yvec[c] = _mm512_fmadd_ps(vq, s, yvec[c]);
                        }
                    }
                    let yptr = y.as_mut_ptr();
                    for c in 0..8 {
                        _mm512_storeu_ps(yptr.add(c * 16), yvec[c]);
                    }
                }
                #[cfg(not(target_feature = "avx512f"))]
                {
                    let mut delta = [0f32; 128];
                    for (r, (row, &ki)) in state.chunks_exact_mut(128).zip(k).enumerate() {
                        for j in 0..128 {
                            row[j] = old.map_or(row[j], |v| v[r * 128 + j]) * decay;
                            delta[j] += ki * row[j]
                        }
                    }
                    for j in 0..128 {
                        delta[j] = (v_slice[j] - delta[j]) * beta
                    }
                    for (r, row) in state.chunks_exact_mut(128).enumerate() {
                        let qr = q[r] / 128f32.sqrt();
                        for j in 0..128 {
                            row[j] += k[r] * delta[j];
                            y[j] += qr * row[j]
                        }
                    }
                }
                gate_delta(y, w, &z[i * 128..i * 128 + 128]);
            }
        });
        out
    }
    // Projections share weights. Stateful operators always consume positions
    // in causal order, including the convolution and recurrent decay.
    fn attend<const N: usize>(
        &mut self,
        st: &mut State,
        others: &mut [&mut State],
        owners: &[usize; N],
        x: &[V; N],
        full: bool,
        mut undo: Option<&mut [Undo]>,
        mut swap: Option<&mut SwapStats>,
        mut clock: Option<&mut CoreParts>,
    ) -> [V; N] {
        if full {
            let t0 = prof_enabled().then(Instant::now);
            let [q, k, v_arr] = self.fused(
                ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                x,
            );
            let mut vs = v_arr.into_iter();
            if let Some(t) = clock.as_deref_mut() {
                t.full_in += t.lap();
            }
            let out: [V; N] = std::array::from_fn(|i| {
                let state = if owners[i] == 0 {
                    &mut *st
                } else {
                    &mut *others[owners[i] - 1]
                };
                self.attention(state, &q[i], &k[i], vs.next().unwrap())
            });
            if let Some(t) = clock.as_deref_mut() {
                t.kv += t.lap();
            }
            let res = self.batch("self_attn.o_proj", &out);
            if let Some(t) = clock {
                t.full_out += t.lap();
            }
            prof_add(&PROF.full_attn, t0);
            res
        } else {
            let t0 = prof_enabled().then(Instant::now);
            let [raw_arr, z, a, b] = self.fused(
                [
                    "linear_attn.in_proj_qkv",
                    "linear_attn.in_proj_z",
                    "linear_attn.in_proj_a",
                    "linear_attn.in_proj_b",
                ],
                x,
            );
            let mut raw = raw_arr.into_iter();
            prof_add(&PROF.lin_proj, t0);
            if let Some(t) = clock.as_deref_mut() {
                t.lin_in += t.lap();
            }
            let out: [V; N] = std::array::from_fn(|i| {
                let base = others.len() + 1;
                let state = if owners[i] == 0 {
                    &mut *st
                } else {
                    &mut *others[owners[i] - 1]
                };
                let mut previous = None;
                let mut reference = None;
                if i >= base
                    && let Some(saves) = undo.as_deref_mut()
                {
                    let tu = prof_enabled().then(Instant::now);
                    let save = &mut saves[i - base];
                    save.rec.resize(state.rec.len(), 0.);
                    if let Some(mode) = swap.as_deref_mut() {
                        if mode.verify { reference = Some(state.clone()); }
                        std::mem::swap(&mut save.rec, &mut state.rec);
                        previous = Some(save.rec.as_slice());
                        mode.saves += 1;
                    } else {
                        let size = state.rec.len().div_ceil(self.pool.threads());
                        let parts: Vec<_> = save.rec.chunks_mut(size)
                            .zip(state.rec.chunks(size))
                            .map(std::sync::Mutex::new)
                            .collect();
                        self.pool.scope(parts.len(), |tid, _| {
                            let mut part = parts[tid].lock().unwrap();
                            let (dst, src) = &mut *part;
                            dst.copy_from_slice(src);
                        });
                    }
                    save.conv.clone_from(&state.conv);
                    prof_add(&PROF.lin_undo, tu);
                    if let Some(t) = clock.as_deref_mut() {
                        t.save += t.lap();
                        t.snapshots += 1;
                    }
                }
                let td = prof_enabled().then(Instant::now);
                let input = raw.next().unwrap();
                let expected = reference.as_mut().map(|s|
                    self.delta(s, input.clone(), &z[i], &a[i], &b[i], None, None));
                let y = self.delta(state, input, &z[i], &a[i], &b[i], previous, clock.as_deref_mut());
                if let Some(expected) = expected {
                    let original = reference.unwrap();
                    assert!(original.rec.iter().chain(&expected).map(|v| v.to_bits())
                        .eq(state.rec.iter().chain(&y).map(|v| v.to_bits())), "swapped state mismatch");
                    assert_eq!(original.conv, state.conv);
                }
                if let Some(t) = clock.as_deref_mut() {
                    t.state += t.lap();
                }
                prof_add(&PROF.lin_delta, td);
                y
            });
            let t1 = prof_enabled().then(Instant::now);
            let res = self.batch("linear_attn.out_proj", &out);
            if let Some(t) = clock {
                t.lin_out += t.lap();
            }
            prof_add(&PROF.lin_proj, t1);
            res
        }
    }
    fn attention(&mut self, st: &mut State, q: &[f32], keys: &[f32], v: V) -> V {
        let pos = st.kv.len();
        static INV_FREQ: OnceLock<[f32; 32]> = OnceLock::new();
        let inv = INV_FREQ.get_or_init(|| std::array::from_fn(|i| 1e7f32.powf(-(i as f32) / 32.)));
        let sc: [(f32, f32); 32] = std::array::from_fn(|i| (pos as f32 * inv[i]).sin_cos());
        let rotate = |head: &[f32], weight: &[f32]| {
            let mut h = norm(head, weight, 256);
            for i in 0..32 {
                let (s, c) = sc[i];
                (h[i], h[32 + i]) = (h[i] * c - h[32 + i] * s, h[32 + i] * c + h[i] * s)
            }
            h
        };
        let k = keys
            .chunks_exact(256)
            .flat_map(|h| rotate(h, self.vector("self_attn.k_norm.weight")))
            .collect();
        st.kv
            .push((Vector::pack(k, st.precision), Vector::pack(v, st.precision)));
        // A teacher-forced MTP replay only appends history. The query, its
        // attention result and the output projection have no state effects.
        if q.is_empty() {
            return Vec::new();
        }
        #[cfg(target_feature = "avx512f")]
        if st.kv.direct {
            let mut output = vec![0.; 4096];
            for (i, h) in q.chunks_exact(512).enumerate() {
                let qh = rotate(&h[..256], self.vector("self_attn.q_norm.weight"));
                let y = &mut output[i * 256..i * 256 + 256];
                history::attend(&st.kv, i / 8 * 256, &qh, y);
                for j in 0..256 { y[j] *= sigmoid(h[256+j]); }
            }
            return output;
        }
        let kv_rows: Vec<_> = st
            .kv
            .iter()
            .map(|(k, v)| (k.values(), v.values()))
            .collect();
        // Before the sparse indexer's budget is exceeded every causal key is visible.
        let mut output = vec![0.; 4096];
        for (i, h) in q.chunks_exact(512).enumerate() {
            let qh = rotate(&h[..256], self.vector("self_attn.q_norm.weight"));
            let kv = i / 8 * 256;
            let mut scores: V = kv_rows
                .iter()
                .map(|(k, _)| dot(&qh, &k[kv..kv + 256]) / 16.)
                .collect();
            softmax(&mut scores);
            let y = &mut output[i * 256..i * 256 + 256];
            #[cfg(target_feature = "avx512f")]
            unsafe {
                use std::arch::x86_64::*;
                let mut acc = [_mm512_setzero_ps(); 16];
                for (&p, (_, v)) in scores.iter().zip(&kv_rows) {
                    let vp = _mm512_set1_ps(p);
                    let vptr = v.as_ptr().add(kv);
                    for c in 0..16 {
                        acc[c] = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vptr.add(c * 16)), acc[c]);
                    }
                }
                let yptr = y.as_mut_ptr();
                for c in 0..16 {
                    _mm512_storeu_ps(yptr.add(c * 16), acc[c]);
                }
            }
            #[cfg(not(target_feature = "avx512f"))]
            for (p, (_, v)) in scores.iter().zip(&kv_rows) {
                for j in 0..256 {
                    y[j] += p * v[kv + j]
                }
            }
            for j in 0..256 {
                y[j] *= sigmoid(h[256 + j])
            }
        }
        output
    }

    fn dense_shared<const N: usize>(&mut self, x: &[V; N]) -> [V; N] {
        let [mut gate, up, scales] = self.fused(
            [
                "mlp.shared_expert.gate_proj",
                "mlp.shared_expert.up_proj",
                "mlp.shared_expert_gate",
            ],
            x,
        );
        for (g, u) in gate.iter_mut().flatten().zip(up.iter().flatten()) {
            *g = silu(*g) * *u;
        }
        let mut y = self.batch("mlp.shared_expert.down_proj", &gate);
        for (row, scale) in y.iter_mut().zip(scales) {
            let factor = sigmoid(scale[0]);
            for v in row {
                *v *= factor;
            }
        }
        y
    }
    fn moe(
        &mut self,
        logits: &[f32],
        layer: usize,
        x: &[f32],
        cache: &mut Cache,
        readers: &mut Readers,
        guesses: &[usize],
        mut shared: Option<(&mut Shared, usize)>,
        dense: impl FnOnce(&mut Self) -> Option<V>,
        lane_base: usize,
        cap: usize,
        stats: &mut Stats,
    ) -> V {
        let start = Instant::now();
        let ids = route(logits);
        let mut scores: V = ids.iter().map(|&id| logits[id]).collect();
        softmax(&mut scores);
        if self.w.experts[layer][0].residual.is_none()
            && self.w.experts[layer][0].guided.is_none()
            && let Some(mmap) = &self.w.experts[layer][0].mmap
        {
            let results: [OnceLock<V>; 8] = std::array::from_fn(|_| OnceLock::new());
            if let Some((batch, pos)) = shared.as_mut() {
                for (dst, src) in results.iter().zip(&mut batch.values[*pos]) {
                    if let Some(row) = src.take() {
                        dst.set(row).unwrap();
                        stats.shared += 1;
                        stats.shared_later += usize::from(*pos >= 2);
                    }
                }
            }
            let shared = shared.map(|(batch, pos)| (&*batch, pos));
            let active: Vec<usize> = (0..8).filter(|&i| results[i].get().is_none()).collect();
            let mut y = dense(self).unwrap_or_else(|| {
                let [mut gate, up, scale_v] = self.fused(
                    [
                        "mlp.shared_expert.gate_proj",
                        "mlp.shared_expert.up_proj",
                        "mlp.shared_expert_gate",
                    ],
                    &[x.to_vec()],
                );
                for j in 0..512 {
                    gate[0][j] = silu(gate[0][j]) * up[0][j];
                }
                let mut y = self.mv("mlp.shared_expert.down_proj", &gate[0]);
                let scale = sigmoid(scale_v[0][0]);
                for v in &mut y {
                    *v *= scale;
                }
                y
            });
            if !active.is_empty() {
                let g_all = mmap[0].as_slice();
                let d_all = mmap[1].as_slice();
                self.pool.scope(active.len(), |tid, n| {
                    for &i in active.iter().skip(tid).step_by(n) {
                        results[i].get_or_init(|| {
                            let id = ids[i];
                            let (gs, ds) = (g_all.len() / 256, d_all.len() / 256);
                            let g = &g_all[id * gs..(id + 1) * gs];
                            let d = &d_all[id * ds..(id + 1) * ds];
                            if let Some((batch, pos)) = shared {
                                batch.evaluate_slices(id, g, d, pos)
                            } else {
                                let a = q8::rows(g, x);
                                let mut mid = [0f32; 512];
                                for j in 0..512 {
                                    mid[j] = silu(a[j]) * a[j + 512];
                                }
                                q8::rows(d, &mid)
                            }
                        });
                    }
                });
            }
            for (i, res) in results.into_iter().enumerate() {
                let v = res.into_inner().unwrap();
                for j in 0..2048 {
                    y[j] += v[j] * scores[i];
                }
            }
            stats.moe_ms += start.elapsed().as_secs_f64() * 1000.;
            return y;
        }
        // Remove every hit before recycling LRU buffers. Otherwise a miss
        // could evict a later hit from this same route.
        let mut selected: [Option<Expert>; 8] = std::array::from_fn(|i| {
            let p = cache.lru.iter().position(|e| e.id == ids[i])?;
            cache.lru.remove(p)
        });
        let results: [OnceLock<V>; 8] = std::array::from_fn(|_| OnceLock::new());
        if let Some((batch, pos)) = shared.as_mut() {
            for (dst, src) in results.iter().zip(&mut batch.values[*pos]) {
                if let Some(row) = src.take() {
                    dst.set(row).unwrap();
                    stats.shared += 1;
                    stats.shared_later += usize::from(*pos >= 2);
                }
            }
        }
        let shared = shared.map(|(batch, pos)| (&*batch, pos));
        let mut hits = Vec::with_capacity(8);
        let mut misses = Vec::with_capacity(8);
        for i in 0..8 {
            if results[i].get().is_some() {
                continue;
            }
            if selected[i].is_some() {
                hits.push(i)
            } else {
                misses.push(i)
            }
        }
        stats.misses += misses.len();
        stats.correct += misses
            .iter()
            .filter(|&&i| guesses.contains(&ids[i]))
            .count();
        stats.guesses += guesses.len();
        let mut spare = cap.saturating_sub(cache.lru.len() + selected.iter().flatten().count());
        for &i in &misses {
            if guesses.contains(&ids[i]) {
                continue;
            }
            let old = if spare > 0 {
                spare -= 1;
                readers.spare.pop()
            } else {
                cache.lru.pop_back()
            };
            let now = Instant::now();
            readers.start(i, &self.w.experts[layer][i], ids[i], old);
            stats.dispatch_ms += now.elapsed().as_secs_f64() * 1000.;
        }
        let mut y = dense(self).unwrap_or_else(|| {
            let mut gate = self.mv("mlp.shared_expert.gate_proj", x);
            let up = self.mv("mlp.shared_expert.up_proj", x);
            for j in 0..512 {
                gate[j] = silu(gate[j]) * up[j]
            }
            let mut y = self.mv("mlp.shared_expert.down_proj", &gate);
            let scale = sigmoid(self.mv("mlp.shared_expert_gate", x)[0]);
            for v in &mut y {
                *v *= scale
            }
            y
        });
        let tracking = self.w.experts[layer][0].alternate.is_some();
        let timing: [OnceLock<f32>; 8] = std::array::from_fn(|_| OnceLock::new());
        let run = |selected: &[Option<Expert>; 8], indices: &[usize], pool: &mut Pool| {
            if indices.is_empty() {
                return;
            }
            pool.scope(indices.len(), |tid, n| {
                for &i in indices.iter().skip(tid).step_by(n) {
                    results[i].get_or_init(|| {
                        let expert = selected[i].as_ref().unwrap();
                        let clock = tracking.then(Instant::now);
                        let value = if let Some((batch, pos)) = shared {
                            batch.evaluate(expert, pos)
                        } else {
                            expert.run(x)
                        };
                        if let Some(t) = clock {
                            timing[i].set(t.elapsed().as_secs_f32() * 1e6).unwrap();
                        }
                        value
                    });
                }
            });
        };
        run(&selected, &hits, self.pool);
        let mut slowest = 0f64;
        for (lane, &id) in guesses.iter().enumerate() {
            let wait = Instant::now();
            let (e, ms) = readers.finish(lane_base + lane, id);
            stats.wait_ms += wait.elapsed().as_secs_f64() * 1000.;
            slowest = slowest.max(ms);
            if let Some(i) = misses.iter().copied().find(|&i| ids[i] == id) {
                selected[i] = Some(e);

                if spare > 0 {
                    spare -= 1
                } else if let Some(old) = cache.lru.pop_back() {
                    readers.spare.push(old)
                }
            } else {
                readers.spare.push(e)
            }
        }

        let wait = Instant::now();
        for &i in &misses {
            if selected[i].is_some() {
                continue;
            }
            let (expert, ms) = readers.finish(i, ids[i]);
            slowest = slowest.max(ms);
            selected[i] = Some(expert);
        }
        stats.wait_ms += wait.elapsed().as_secs_f64() * 1000.;
        if misses.len() <= 2 && shared.is_none() {
            for &i in &misses {
                results[i].get_or_init(|| {
                    let clock = tracking.then(Instant::now);
                    let value = selected[i].as_ref().unwrap().parallel(x, self.pool);
                    if let Some(t) = clock {
                        timing[i].set(t.elapsed().as_secs_f32() * 1e6).unwrap();
                    }
                    value
                });
            }
        } else {
            run(&selected, &misses, self.pool);
        }
        // Reduce in router order regardless of file completion order.
        for (i, (res, expert)) in results.into_iter().zip(selected).enumerate() {
            let v = res.into_inner().unwrap();
            for j in 0..2048 {
                y[j] += v[j] * scores[i]
            }
            if let Some(e) = expert {
                if tracking && let Some(&us) = timing[i].get() {
                    let column = e.is_column();
                    readers.tuner.as_mut().unwrap().compute(e.id, column, us);
                    if column {
                        stats.column_calls += 1;
                    } else {
                        stats.row_calls += 1;
                    }
                }
                cache.lru.push_front(e);
            }
        }
        cache.lru.truncate(cap);
        stats.io_ms += slowest;
        stats.moe_ms += start.elapsed().as_secs_f64() * 1000.;
        y
    }
}
fn route(logits: &[f32]) -> Vec<usize> {
    let mut ids: Vec<_> = (0..256).collect();
    ids.select_nth_unstable_by(8, |&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    ids.truncate(8);
    ids
}
fn inject(x: &mut [f32], y: &[f32], g: &[f32]) {
    for (row, &scale) in x.chunks_exact_mut(2048).zip(g) {
        for j in 0..2048 {
            row[j] += scale * y[j]
        }
    }
}

pub struct Decoder {
    pub(super) mtp_batch: Option<bool>,
    pub(super) mtp_calls: usize,
    pub(super) mtp_kv: usize,
    #[cfg(target_feature = "avx512vnni")]
    pub(super) dx: Option<super::dx12::Engine>,
    pub depth: usize,
    pub budget: crate::host::scheduler::DepthBudget,
    pub rolling: bool,
    pub w: Weights,
    pub draft_head: Option<crate::host::q8_packed::PackedHead>,
    pub pool: Pool,
    pub cap: usize,
    pub readers: Readers,
    pub caches: [Cache; 40],
    pub allocation: Option<crate::host::reuse::Allocation>,
}
fn wave_saves(score: bool, skip_prompt_undo: bool) -> bool {
    score || !skip_prompt_undo
}

#[test]
fn only_unscored_prompt_chunks_can_skip_snapshots() {
    assert!(wave_saves(true, true));
    assert!(wave_saves(true, false));
    assert!(wave_saves(false, false));
    assert!(!wave_saves(false, true));
}

impl Decoder {
    pub fn step(
        &mut self,
        states: &mut [State],
        ids: &[usize],
        predict: bool,
        stats: &mut Stats,
    ) -> usize {
        self.positions(states, [ids], predict, stats)[0]
    }
    pub fn positions<const N: usize>(
        &mut self,
        states: &mut [State],
        ids: [&[usize]; N],
        predict: bool,
        stats: &mut Stats,
    ) -> [usize; N] {
        self.forward(states, ids, predict, stats, None).0
    }
    pub fn forward<const N: usize>(
        &mut self,
        states: &mut [State],
        ids: [&[usize]; N],
        predict: bool,
        stats: &mut Stats,
        undo: Option<&mut [Vec<Undo>]>,
    ) -> ([usize; N], [V; N]) {
        assert!((1..=5).contains(&N));
        for j in 1..N {
            assert_eq!(ids[0].len() + j, ids[j].len());
        }
        self.forward_inner(states, &mut [], [0; N], ids, predict, stats, undo)
    }
    /// Independent sequences. Every row owns its KV, convolution and recurrent state.
    pub fn wave<const N: usize>(
        &mut self,
        mut states: [&mut [State]; N],
        ids: [&[usize]; N],
        predict: bool,
        stats: &mut Stats,
    ) -> [usize; N] {
        assert!((1..=8).contains(&N) && self.cap >= 8);
        assert!(states.iter().all(|s| s.len() == 40));
        stats.share = true;
        let (first, others) = states.split_first_mut().unwrap();
        self.forward_inner(
            first,
            others,
            std::array::from_fn(|i| i),
            ids,
            predict,
            stats,
            None,
        )
        .0
    }
    // The first rows advance distinct streams. Each optional trailing row
    // verifies the next proposal using its own stream's updated causal state.
    pub(super) fn verify_wave<const N: usize>(
        &mut self,
        lanes: &mut [&mut [State]],
        extras: &[usize],
        ids: [&[usize]; N],
        predict: bool,
        stats: &mut Stats,
        undo: &mut [Vec<Undo>],
    ) -> ([usize; N], [V; N]) {
        let n = lanes.len();
        assert!(stats.joint && n > 0 && n <= 8 && N == n + extras.len());
        assert!(extras.iter().all(|&v| v < n) && extras.windows(2).all(|s| s[0] <= s[1]));
        let mut depth = [0; 8];
        for (offset, &owner) in extras.iter().enumerate() {
            depth[owner] += 1;
            assert!(depth[owner] <= 8 && ids[n + offset].len() == ids[owner].len() + depth[owner]);
        }
        assert!(lanes.iter().all(|s| s.len() == 40));
        let owners = std::array::from_fn(|j| if j < n { j } else { extras[j - n] });
        let (first, rest) = lanes.split_first_mut().unwrap();
        // With score=false all positions come from the prompt and are final.
        // Never use after_first here: even the first scored step can speculate.
        let saves = wave_saves(predict, stats.skip_prompt_undo).then_some(undo);
        self.forward_inner(first, rest, owners, ids, predict, stats, saves)
    }
    fn forward_inner<const N: usize>(
        &mut self,
        states: &mut [State],
        others: &mut [&mut [State]],
        owners: [usize; N],
        ids: [&[usize]; N],
        predict: bool,
        stats: &mut Stats,
        mut undo: Option<&mut [Vec<Undo>]>,
    ) -> ([usize; N], [V; N]) {
        if let Some(p) = self.allocation.as_mut()
            && p.rebalance()
        {
            for (cache, &cap) in self.caches.iter_mut().zip(p.caps()) {
                while cache.lru.len() > cap {
                    self.readers.spare.push(cache.lru.pop_back().unwrap())
                }
            }
        }
        #[cfg(target_feature = "avx512vnni")]
        if let Some(caps) = self.dx.as_mut().and_then(|d|d.hot.as_mut()).and_then(|h|h.rebalance()) {
            for (cache,cap) in self.caches.iter_mut().zip(caps) {
                while cache.lru.len()>cap { self.readers.spare.push(cache.lru.pop_back().unwrap()); }
            }
        }
        if prof_enabled() && predict {
            PROF.calls.fetch_add(1, AOrd::Relaxed);
        }
        assert!(ids.iter().all(|s| !s.is_empty() && s.len() <= 2048));
        // Joint Q8 only. Proposals affect read timing, never router decisions.
        static LOOKAHEAD: OnceLock<usize> = OnceLock::new();
        let lookahead = *LOOKAHEAD.get_or_init(|| match std::env::var("AIOS_LAB_Q8_LOOKAHEAD").as_deref() {
            Err(_) | Ok("0") => 0,
            Ok("1") => 1,
            Ok("2") => 2,
            _ => panic!("AIOS_LAB_Q8_LOOKAHEAD expects 0, 1 or 2"),
        });
        let mut x = ids.map(|s| self.w.embedding(*s.last().unwrap()).repeat(4));
        #[cfg(feature = "dflash-probe")]
        let mut probe = draft_probe::Capture::first::<N>(stats.joint && !predict && others.is_empty());
        let phase = stats.after_first as usize;
        if let Some(parts) = &mut stats.core {
            parts[phase].calls += 1;
            parts[phase].rows += N;
        }
        for (i, st) in states.iter_mut().enumerate() {
            let primary = others.len() + 1;
            let mut separate: Vec<_> = others.iter_mut().map(|lane| &mut lane[i]).collect();
            if let Some(t) = self.readers.tuner.as_mut() {
                t.begin(i, N);
            }
            let mut layer = Layer {
                w: &self.w,
                pool: &mut self.pool,
                #[cfg(target_feature = "avx512vnni")]
                dx: self.dx.as_mut(),
                prefix: format!("layers.{i}."),
            };
            if i == 1 {
                if let Some(parts) = &mut stats.core {
                    parts[phase].start();
                }
                let tp = prof_enabled().then(Instant::now);
                for j in 0..N {
                    let state = if owners[j] == 0 {
                        &mut *st
                    } else {
                        &mut *separate[owners[j] - 1]
                    };
                    if j >= primary
                        && let Some(save) = undo.as_deref_mut()
                    {
                        save[i][j - primary].ple.clone_from(&state.ple);
                    }
                    layer.ple(state, &mut x[j], ids[j],
                              stats.ple_parts.as_mut().map(|p| &mut p[phase]));
                }
                prof_add(&PROF.ple, tp);
                if let Some(parts) = &mut stats.core {
                    parts[phase].ple += parts[phase].lap();
                }
            }
            let mut guesses: [Vec<usize>; N] = std::array::from_fn(|_| vec![]);
            let use_mmap = self.w.experts[i][0].mmap.is_some()
                && self.w.experts[i][0].residual.is_none()
                && self.w.experts[i][0].guided.is_none();
            // Scores computed before attention only schedule reads. The actual
            // router runs again after attention for each position.
            let draft_read = stats.joint && stats.draft_prefetch && stats.after_first
                && primary == 1 && (2..=5).contains(&N);
            let joint_read = stats.joint && (lookahead > 0 || draft_read) && N <= 5
                && self.w.iq3[i].is_none()
                && q8::weight_format() == q8::WeightFormat::Q8
                && self.w.experts[i][0].residual.is_none()
                && self.w.experts[i][0].guided.is_none();
            if !use_mmap && (!stats.joint || joint_read) && predict && i > 1 && self.cap >= 8 {
                let before = Instant::now();
                let source = usize::from(draft_read);
                let (input, _) =
                    layer.mix("mlp_hyper_connection", std::array::from_ref(&x[source]), false);
                let scores = layer.mv("mlp.gate", &input[0]);
                let g = &mut guesses[0];
                g.extend(0..256);
                g.select_nth_unstable_by(8, |&a, &b| scores[b].total_cmp(&scores[a]));
                g.truncate(8);
                // The first speculative row belongs to the same lane. Only risk a
                // read for its top two absolute ranks, even if both are resident.
                if draft_read {
                    stats.draft_probes += 1;
                    g.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                    g.truncate(2);
                }
                g.retain(|id| !self.caches[i].lru.iter().any(|e| e.id == *id));
                // A GPU-resident hit never needs a disk lane. Filter before
                // ranking so the limited lookahead is spent on cold experts.
                #[cfg(target_feature = "avx512vnni")]
                if let Some(hot) = layer.dx.as_deref().and_then(|dx| dx.hot.as_ref()) {
                    g.retain(|&id| !hot.contains(i, id));
                }
                g.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]));
                g.truncate(if draft_read { 1 } else if stats.joint { lookahead } else { 2 });
                stats.predict_ms += before.elapsed().as_secs_f64() * 1000.;
                let now = Instant::now();
                for (j, g) in guesses.iter().enumerate() {
                    for (lane, &id) in g.iter().enumerate() {
                        let old = self.readers.spare.pop();
                        let slot = 8 + j * 2 + lane;
                        self.readers.start(slot, &self.w.experts[i][slot], id, old);
                    }
                }
                stats.dispatch_ms += now.elapsed().as_secs_f64() * 1000.;
            }
            let mut clock = stats.core.as_mut().map(|parts| &mut parts[phase]);
            if let Some(t) = clock.as_deref_mut() {
                t.start();
            }
            let tm1 = prof_enabled().then(Instant::now);
            let (a, g) = layer.mix("attn_hyper_connection", &x, true);
            #[cfg(feature = "dflash-probe")]
            if let Some(probe) = probe.as_mut() {
                probe.record(i, &a);
            }
            prof_add(&PROF.mix, tm1);
            if let Some(t) = clock.as_deref_mut() {
                t.mix_att += t.lap();
            }
            let y = layer.attend(
                st,
                &mut separate,
                &owners,
                &a,
                i % 4 == 3,
                undo.as_deref_mut().map(|v| v[i].as_mut_slice()),
                if stats.after_first { stats.swap.as_mut() } else { None },
                clock.as_deref_mut(),
            );
            for j in 0..N {
                inject(&mut x[j], &y[j], &g[j]);
            }
            let tm2 = prof_enabled().then(Instant::now);
            let (a, g) = layer.mix("mlp_hyper_connection", &x, true);
            prof_add(&PROF.mix, tm2);
            if let Some(t) = clock {
                t.mix_ffn += t.lap();
            }
            let before = Instant::now();
            let logits = layer.batch("mlp.gate", &a);
            if stats.joint {
                // Drain both read lanes before scheduled() reuses them. No eviction
                // on speculation. Unused reads go straight back to the buffer pool.
                if !guesses[0].is_empty() {
                    let start = Instant::now();
                    let routes = logits.each_ref().map(|v| route(v));
                    for (lane, &id) in guesses[0].iter().enumerate() {
                        let (expert, _) = self.readers.finish(8 + lane, id);
                        stats.guesses += 1;
                        if routes.iter().any(|r| r.contains(&id)) {
                            self.caches[i].lru.push_front(expert);
                            stats.correct += 1;
                        } else {
                            self.readers.spare.push(expert);
                        }
                    }
                    stats.wait_ms += start.elapsed().as_secs_f64() * 1000.;
                }
                let y = layer.scheduled(
                    i,
                    &a,
                    &logits,
                    &mut self.caches[i],
                    &mut self.readers,
                    self.cap,
                    stats,
                );
                let ems = before.elapsed();
                stats.moe_ms += ems.as_secs_f64() * 1000.;
                if prof_enabled() {
                    PROF.moe.fetch_add(ems.as_nanos() as u64, AOrd::Relaxed);
                }
                for j in 0..N {
                    inject(&mut x[j], &y[j], &g[j]);
                }
                continue;
            }
            if !use_mmap && N >= 2 && self.cap >= 8 {
                // First-position experts become resident before the second
                // route runs. Do not issue a duplicate read for either lane.
                let first = route(&logits[0]);
                let extra = &mut guesses[1];
                *extra = route(&logits[1]);
                extra.retain(|id| {
                    !first.contains(id) && !self.caches[i].lru.iter().any(|e| e.id == *id)
                });
                extra.truncate(2);
                let t = Instant::now();
                for (j, &id) in extra.iter().enumerate() {
                    let old = self.readers.spare.pop();
                    self.readers
                        .start(10 + j, &self.w.experts[i][10 + j], id, old);
                }
                stats.dispatch_ms += t.elapsed().as_secs_f64() * 1000.;
            }
            let policy = self.w.experts[i][0].residual.as_ref();
            let mut shared =
                (policy.is_some() || (stats.share && N >= 2 && self.cap >= 8)).then(|| Shared {
                    projected: policy
                        .map_or_else(Vec::new, |p| a.iter().map(|v| p.project(v)).collect()),
                    inputs: &a,
                    // Empty routes keep the worker dispatch and input projections
                    // identical, but forbid gathering later requests for this row.
                    routes: if stats.wave_weights == WaveWeights::Off {
                        vec![]
                    } else {
                        logits.iter().map(|v| route(v)).collect()
                    },
                    values: (0..N)
                        .map(|_| std::array::from_fn(|_| OnceLock::new()))
                        .collect(),
                });
            let batch_dense = shared.is_some() && stats.wave_weights != WaveWeights::Off;
            if batch_dense {
                stats.dense_reused += N - 1;
            }
            let mut dense = None;
            stats.moe_ms += before.elapsed().as_secs_f64() * 1000.;
            for j in 0..N {
                // Lanes 8/9 and 10/11 alternate. The previous position has
                // already joined the two readers that this lookahead reuses.
                if !use_mmap && self.rolling && j >= 1 && j + 1 < N && self.cap >= 8 {
                    let start = Instant::now();
                    let current = route(&logits[j]);
                    let extra = &mut guesses[j + 1];
                    *extra = route(&logits[j + 1]);
                    extra.retain(|id| {
                        !current.contains(id) && !self.caches[i].lru.iter().any(|e| e.id == *id)
                    });
                    extra.truncate(2);
                    stats.rolling_reads += extra.len();
                    for (k, &id) in extra.iter().enumerate() {
                        let slot = 8 + ((j + 1) % 2) * 2 + k;
                        let old = self.readers.spare.pop();
                        self.readers.start(slot, &self.w.experts[i][slot], id, old);
                    }
                    stats.dispatch_ms += start.elapsed().as_secs_f64() * 1000.;
                }
                let limit = if let Some(p) = self.allocation.as_mut() {
                    p.observe(i, &route(&logits[j]));
                    p.caps()[i]
                } else {
                    self.cap
                };
                let y = layer.moe(
                    &logits[j],
                    i,
                    &a[j],
                    &mut self.caches[i],
                    &mut self.readers,
                    &guesses[j],
                    shared.as_mut().map(|s| (s, j)),
                    |layer| {
                        // Wait to start the dense projection until demand reads
                        // for the first position have been submitted.
                        if j == 0 && batch_dense {
                            dense = Some(layer.dense_shared(&a).into_iter());
                        }
                        dense.as_mut().map(|rows| rows.next().unwrap())
                    },
                    8 + (j % 2) * 2,
                    limit,
                    stats,
                );
                inject(&mut x[j], &y, &g[j]);
            }
        }
        if !predict {
            return ([0; N], x);
        }
        let start = Instant::now();
        let mut last = Layer {
            w: &self.w,
            pool: &mut self.pool,
            #[cfg(target_feature = "avx512vnni")]
            dx: None,
            prefix: String::new(),
        };
        let (h, _) = last.mix("hyper_connection_mixer", &x, false);
        #[cfg(target_feature = "avx512vnni")]
        if let Some(engine) = &mut self.dx {
            if let Some(parts) = &mut stats.core {
                parts[phase].start();
            }
            let ids = engine.predict(&self.w.matrices["lm_head.weight"], &h);
            if let Some(parts) = &mut stats.core {
                parts[phase].head_dx += parts[phase].lap();
            }
            stats.head_reused += N - 1;
            stats.head_ms += start.elapsed().as_secs_f64() * 1000.;
            return (ids, x);
        }
        let logits = if stats.wave_weights == WaveWeights::All {
            stats.head_reused += N - 1;
            last.batch("lm_head", &h)
        } else {
            std::array::from_fn(|j| last.mv("lm_head", &h[j]))
        };
        stats.head_ms += start.elapsed().as_secs_f64() * 1000.;
        let ids = logits.map(|scores| top_id(&scores));
        (ids, x)
    }
    // Shift the token by one while preserving the backbone position. The
    // draft pre-FC norm spans all four branches, unlike the per-branch HC norm.
    pub fn draft(
        &mut self,
        state: &mut State,
        cache: &mut Cache,
        hidden: &[f32],
        token: usize,
        score: bool,
        shortlist: bool,
        stats: &mut Stats,
    ) -> Option<(usize, f32, V)> {
        let mut layer = Layer {
            w: &self.w,
            pool: &mut self.pool,
            #[cfg(target_feature = "avx512vnni")]
            dx: None,
            prefix: "mtp.".into(),
        };
        let emb = norm(
            &self.w.embedding(token),
            layer.vector("pre_fc_norm_embedding.weight"),
            2048,
        );
        let e = layer.mv("fc_embedding", &emb);
        let h = norm(hidden, layer.vector("pre_fc_norm_hidden.weight"), 8192);
        let mut x = Vec::with_capacity(8192);
        if let Some(verify) = self.mtp_batch {
            self.mtp_calls += 1;
            let rows: [&[f32]; 4] = std::array::from_fn(|i| &h[i*2048..(i+1)*2048]);
            let z = q8::batch_post(layer.pool, &self.w.matrices["mtp.fc_hidden.weight"], rows, |_,_,_| {});
            for (input, output) in rows.into_iter().zip(z) {
                if verify {
                    assert_eq!(output, layer.mv("fc_hidden", input));
                }
                x.extend(output.iter().zip(&e).map(|(&v, &r)| v + r));
            }
        } else {
            for row in h.chunks_exact(2048) {
                let z = layer.mv("fc_hidden", row);
                x.extend(z.iter().zip(&e).map(|(&v, &r)| v + r));
            }
        }
        let mut x = [x];
        layer.prefix = "mtp.layers.0.".into();
        let (a, g) = layer.mix("attn_hyper_connection", &x, true);
        if !score && let Some(verify) = self.mtp_batch {
            let [[k], [v]] = layer.fused(["self_attn.k_proj", "self_attn.v_proj"], &a);
            if verify {
                let [_, [rk], [rv]] = layer.fused(
                    ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], &a);
                assert_eq!(k, rk);
                assert_eq!(v, rv);
            }
            layer.attention(state, &[], &k, v);
            self.mtp_kv += 1;
            return None;
        }
        let [y] = layer.attend(state, &mut [], &[0], &a, true, None, None, None);
        if !score {
            return None;
        }
        inject(&mut x[0], &y, &g[0]);
        let (a, g) = layer.mix("mlp_hyper_connection", &x, true);
        let logits = layer.mv("mlp.gate", &a[0]);
        let y = layer.moe(
            &logits,
            40,
            &a[0],
            cache,
            &mut self.readers,
            &[],
            None,
            |_| None,
            8,
            256,
            stats,
        );
        inject(&mut x[0], &y, &g[0]);
        layer.prefix = "mtp.".into();
        let (h, _) = layer.mix("hyper_connection_mixer", &x, false);
        layer.prefix.clear();
        let start = Instant::now();

        let (mut best, mut top, mut second) = (0, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let ranges: &[(usize, usize)] = if shortlist {
            &[(0, 16384), (95000, 119576)]
        } else {
            &[(0, 248320)]
        };
        let head = &self.w.matrices["lm_head.weight"];
        let mut accept = |i: usize, s: f32| {
            assert!(s.is_finite());
            if s >= top {
                (best, top, second) = (i, s, top)
            } else if s > second {
                second = s
            }
        };
        if shortlist && let Some(packed) = &self.draft_head {
            let mut project = || packed.project(layer.pool, &h[0]);
            #[cfg(target_feature = "avx512vnni")]
            let scores = if let Some(dx) = self.dx.as_mut().filter(|dx| dx.gpu_draft) {
                assert_eq!(packed.rows(), 40960);
                dx.draft_scores(&h[0], project)
            } else {
                project()
            };
            #[cfg(not(target_feature = "avx512vnni"))]
            let scores = project();
            for (row, s) in scores.into_iter().enumerate() {
                accept(packed.id(row), s);
            }
        } else if shortlist && q8::q4_stripe16_enabled() {
            let row = 2048 / 32 * q8::block_bytes();
            for &(lo, hi) in &[(0usize, 16384usize), (94992, 119584)] {
                let scores = q8::mv(layer.pool, &head[lo * row..hi * row], &h[0]);
                for (offset, &s) in scores.iter().enumerate() {
                    let id = lo + offset;
                    if id < 16384 || (95000..119576).contains(&id) {
                        accept(id, s);
                    }
                }
            }
        } else {
            for &(lo, hi) in ranges {
                let row = 2048 / 32 * q8::block_bytes();
                let scores = q8::mv(layer.pool, &head[lo * row..hi * row], &h[0]);
                for (offset, &s) in scores.iter().enumerate() {
                    accept(lo + offset, s);
                }
            }
        }
        stats.head_ms += start.elapsed().as_secs_f64() * 1000.;
        Some((best, top - second, x.into_iter().next().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejected_position_restores_both_state_types() {
        let mut save = Undo::default();
        let mut full = State::default();
        full.kv
            .push((Vector::Float(vec![1.]), Vector::Float(vec![2.])));
        full.kv
            .push((Vector::Float(vec![3.]), Vector::Float(vec![4.])));
        save.rollback(&mut full);
        assert_eq!(full.kv.len(), 1);
        assert_eq!(&*full.kv.iter().next().unwrap().0.values(), &[1.]);
        let mut delta = State::default();
        for i in 1..=3 {
            save.conv = VecDeque::from([vec![i as f32]]);
            save.ple = VecDeque::from([vec![-(i as f32)]]);
            save.rec = vec![0.25 * i as f32; 128];
            delta.conv.push_front(vec![7.]);
            delta.ple.push_front(vec![8.]);
            delta.rec = vec![9.; 128];
            save.rollback(&mut delta);
            assert_eq!(delta.conv, VecDeque::from([vec![i as f32]]));
            assert_eq!(delta.ple, VecDeque::from([vec![-(i as f32)]]));
            assert_eq!(delta.rec, [0.25 * i as f32; 128]);
        }
    }

    #[test]
    fn mix_gate_bits_ignore_worker_boundaries() {
        let values: Vec<_> = (0..2048).map(|i| (i as f32 - 1024.) / 71.).collect();
        let h: Vec<_> = (0..2048).map(|i| (i % 31) as f32 / 11. - 1.).collect();
        let mut expected = values.clone();
        mix_gate_post(&mut expected, &h);
        for size in (1..=33).chain([128, 171, 205, 256, 342]) {
            let mut actual = values.clone();
            for (part, hs) in actual.chunks_mut(size).zip(h.chunks(size)) {
                mix_gate_post(part, hs);
            }
            for (a, b) in actual.iter().zip(&expected) {
                assert_eq!(a.to_bits(), b.to_bits(), "worker slice {size}");
            }
        }
    }

    #[test]
    fn router_resolves_equal_logits_by_id() {
        let mut scores = vec![0.; 256];
        scores[210] = 1.;
        let mut selected = route(&scores);
        selected.sort_unstable();
        assert_eq!(selected, [0, 1, 2, 3, 4, 5, 6, 210]);
    }
    #[test]
    fn convolution_keeps_dilated_history_in_causal_order() {
        let mut hist = VecDeque::new();
        let mut y = vec![];
        for i in 1..=12 {
            y = conv(&mut hist, vec![i as f32], &[1., 2., 3., 4.], 3);
        }
        assert_eq!(y[0], silu(3. + 2. * 6. + 3. * 9. + 4. * 12.));
        assert_eq!(hist.len(), 10);
        let mut fresh = VecDeque::new();
        assert_eq!(conv(&mut fresh, vec![1.], &[1., 2., 3., 4.], 1), [silu(4.)]);
    }
    #[test]
    fn grouped_rms_does_not_mix_residual_streams() {
        let y = norm(&[1., -1., 100., 100.], &[0., 1., 0., -1.], 2);
        for (actual, want) in y.iter().zip([1., -2., 1., 0.]) {
            assert!((actual - want).abs() < 0.00001)
        }
    }
    #[test]
    fn gating_uses_sigmoid_on_the_linear_attention_output() {
        let mut v = [1.; 128];
        let mut z = [0.; 128];
        z[1] = -2.;
        gate_delta(&mut v, &[1.; 128], &z);
        assert!((v[0] - 0.5).abs() < 1e-6);
        assert!((v[1] - 0.11920292).abs() < 1e-6);
    }
}
