//! Cooperative scheduler. A completed page is an immutable radix edge.
//! The caller supplies an authenticated workspace ID, never an untrusted prompt field.
#![allow(unexpected_cfgs)]
use super::*;
#[path = "continuation.rs"]
mod continuation;
#[path = "forecast.rs"]
mod forecast;

#[derive(Clone, Copy, Default)]
struct Edge {
    workspace: u64,
    parent: Option<u16>,
    key: [u32; PAGE],
    published: bool,
    next: Option<u32>,
    refs: u8,
    children: u16,
    age: u64,
}
struct Pool<const CAP: usize = { PAGES * B }> {
    capacity: usize,
    edge: [Edge; CAP],
    clock: u64,
}
impl<const CAP: usize> Pool<CAP> {
    fn find(&self, workspace: u64, parent: Option<u16>, key: &[u32]) -> Option<u16> {
        self.edge[..self.capacity]
            .iter()
            .position(|e| {
                e.published && e.workspace == workspace && e.parent == parent && e.key == key
            })
            .map(|i| i as u16)
    }
    fn touch(&mut self, i: u16) {
        self.clock += 1;
        self.edge[i as usize].age = self.clock;
    }
    fn allocate(&mut self) -> u16 {
        // A pinned path pins every ancestor. Only recycle leaves.
        // Each published edge owns one link to its parent. Counting child
        // links avoids a full nested scan for every free page on admission.
        let edges = &self.edge[..self.capacity];
        let i = edges
            .iter()
            .position(|e| !e.published && e.refs == 0)
            .or_else(|| {
                edges
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| e.refs == 0 && e.children == 0)
                    .min_by_key(|(_, e)| e.age)
                    .map(|(i, _)| i)
            })
            .expect("admission reserved enough pages");
        if let Some(parent) = self.edge[i].parent {
            self.edge[parent as usize].children -= 1;
        }
        self.edge[i] = Edge {
            refs: 1,
            ..Edge::default()
        };
        i as u16
    }
    // Discover the immutable prefix before allocating. A previously cached
    // but unpinned page still needs space. Only live references save a slot.
    fn try_acquire(&mut self, seq: &mut Request, logical_reserved: usize) -> bool {
        let mut parent = None;
        let mut shared = 0;
        let mut pinned_hits = 0;
        for (i, key) in seq.tokens[..seq.len].chunks_exact(PAGE).enumerate() {
            let Some(p) = self.find(seq.workspace, parent, key) else {
                break;
            };
            let edge = &self.edge[p as usize];
            if (i + 1) * PAGE == seq.len && edge.next.is_none() {
                break;
            }
            seq.map[i] = p;
            parent = Some(p);
            shared += 1;
            pinned_hits += usize::from(edge.refs > 0);
        }
        // Logical reservations give a cheap upper bound in the common case.
        // On pressure inspect the live pages, including merges after publish.
        if logical_reserved + seq.pages > self.capacity {
            let pinned = self.edge[..self.capacity]
                .iter()
                .filter(|e| e.refs != 0)
                .count();
            if pinned + seq.pages - pinned_hits > self.capacity {
                return false;
            }
        }
        for &p in &seq.map[..shared] {
            self.edge[p as usize].refs += 1;
            self.touch(p);
        }
        seq.used = shared * PAGE;
        for p in &mut seq.map[shared..seq.pages] {
            *p = self.allocate();
        }
        true
    }
    fn publish(&mut self, seq: &mut Request, from: usize) {
        for i in from / PAGE..seq.used / PAGE {
            let parent = if i == 0 { None } else { Some(seq.map[i - 1]) };
            let key: [u32; PAGE] = seq.tokens[i * PAGE..][..PAGE].try_into().unwrap();
            let p = seq.map[i];
            if let Some(hit) = self.find(seq.workspace, parent, &key) {
                self.edge[p as usize].refs -= 1;
                self.edge[hit as usize].refs += 1;
                seq.map[i] = hit;
            } else {
                if let Some(id) = parent {
                    self.edge[id as usize].children += 1;
                }
                self.edge[p as usize] = Edge {
                    workspace: seq.workspace,
                    parent,
                    key,
                    published: true,
                    next: None,
                    refs: 1,
                    children: 0,
                    age: 0,
                };
            }
            // Only the verified greedy choice for the exact page boundary is reusable.
            if (i + 1) * PAGE == seq.used && seq.used + 1 == seq.len {
                self.edge[seq.map[i] as usize].next = Some(seq.tokens[seq.used]);
            }
            self.touch(seq.map[i]);
        }
    }
    fn release(&mut self, seq: &Request) {
        for &p in &seq.map[..seq.pages] {
            self.edge[p as usize].refs -= 1;
        }
    }
}
struct Request {
    id: u64,
    workspace: u64,
    tokens: [u32; CTX],
    len: usize,
    used: usize,
    limit: usize,
    map: [u16; PAGES],
    pages: usize,
    misses: usize,
    prompt_len: usize,
    pattern_misses: usize,
    history_misses: usize,
    forecast: forecast::Forecast,
}
// First reserve real inputs and their required predictions. Share only
// the remaining positions between streams that produced a candidate.
// No heap or extra forward pass.
fn share_budget<const S: usize>(wanted: &mut [usize; S], mut remaining: usize) {
    if wanted.iter().sum::<usize>() <= remaining {
        return;
    }
    let mut granted = [0; S];
    while remaining > 0 {
        for (n, &limit) in granted.iter_mut().zip(wanted.iter()) {
            if *n < limit && remaining > 0 {
                *n += 1;
                remaining -= 1;
            }
        }
    }
    *wanted = granted;
}

// A decode consumes one position. Return its unused share to waiting
// prefill rows instead of rounding the per-request quota down.
fn input_plan<const S: usize>(
    mut left: [usize; S],
    width: usize,
    active: usize,
    adaptive: bool,
) -> [usize; S] {
    // A first narrow pass can spend three of its eight columns on the
    // fixed header. Some requests start their private tokens next pass.
    if width < active {
        share_budget(&mut left, width);
        return left;
    }
    if adaptive {
        let total = left.iter().sum::<usize>();
        if total <= width {
            return left;
        }
        // When the remaining prompt work fits in two passes, finish short
        // prompts early. Charge each new decoder one slot on the next pass.
        // If that would force a third pass, consider other allocations.
        if total <= 2 * width {
            let mut plan = left.map(|n| usize::from(n != 0));
            let mut spare = width - active;
            let mut order = core::array::from_fn::<_, S, _>(|i| i);
            order.sort_unstable_by_key(|&i| (left[i], i));
            let mut next = total - width;
            for i in order {
                if left[i] == 0 {
                    continue;
                }
                let extra = (left[i] - 1).min(spare);
                plan[i] += extra;
                spare -= extra;
                next += usize::from(plan[i] == left[i]);
            }
            if next <= width {
                return plan;
            }
        }
        let mut fair = left;
        share_budget(&mut fair, width);
        // A prompt that finishes early keeps consuming a decode column.
        // Keep the fair order if all rows still fit the remaining passes.
        let rounds = total.div_ceil(width) - 1;
        let future: usize = left
            .iter()
            .zip(fair)
            .filter(|(n, _)| **n != 0)
            .map(|(&n, take)| (n - take).max(rounds))
            .sum();
        if future <= rounds * width {
            return fair;
        }
        // One real input per stream, then level the longest tails first.
        let mut plan = left.map(|n| usize::from(n != 0));
        let mut spare = width - active;
        for level in (1..left.iter().copied().max().unwrap_or(0)).rev() {
            for (n, take) in left.iter().zip(&mut plan) {
                if spare == 0 {
                    return plan;
                }
                if *n == *take + level {
                    *take += 1;
                    spare -= 1;
                }
            }
        }
        plan
    } else {
        for n in &mut left {
            *n = (*n).min(width / active);
        }
        left
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Proposal {
    Lookup,
    Forecast,
    Pattern,
    History,
}

impl Request {
    fn proposals(
        &self,
        history: Option<&continuation::History>,
        wide: bool,
        allow_rich: bool,
        active: usize,
        dst: &mut [u32; 31],
    ) -> (usize, Proposal) {
        let room = self.limit - self.len - 1;
        let max_rich = if wide { 31 } else { B - 1 };
        if let Some(h) = history.filter(|_| allow_rich && self.history_misses == 0) {
            let (prompt, generated) = self.tokens[..self.len].split_at(self.prompt_len);
            let n = h.replay(
                self.workspace,
                prompt,
                generated,
                &mut dst[..room.min(max_rich)],
            );
            if n > 0 {
                return (n, Proposal::History);
            }
        }
        if allow_rich && self.pattern_misses < 2 {
            let count = recurrence::propose(
                &self.tokens[self.prompt_len..self.len],
                &mut dst[..room.min(max_rich)],
            );
            if count > 0 {
                return (count, Proposal::Pattern);
            }
        }
        // A suffix match alone can diverge after an edit. Probe one tile
        // before spending a wider pass on a continuation.
        let narrow = (B / active).saturating_sub(1).min(room);
        if let Some(h) = history.filter(|_| self.history_misses < 2) {
            let available = if wide {
                room.min(if self.history_misses > 0 {
                    3
                } else if self.len - self.prompt_len < B {
                    B - 1
                } else {
                    31
                })
            } else {
                narrow
            };
            let count = h.propose(
                self.workspace,
                &self.tokens[self.prompt_len..self.len],
                &mut dst[..available],
            );
            if count > 0 {
                return (count, Proposal::History);
            }
        }
        // Prompt lookup is weaker. Don't widen a narrow pass for it.
        if narrow > 0 && self.misses < 2 {
            return (
                draft(&self.tokens[..self.len], &mut dst[..narrow.min(3)]),
                Proposal::Lookup,
            );
        }
        (0, Proposal::Lookup)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Admission {
    Busy,
    Invalid,
    Duplicate,
}
#[derive(Default, Debug)]
pub struct Stats {
    pub requests: usize,
    pub input_tokens: usize,
    /// Protocol rows avoided, separate from workspace radix hits.
    pub template_saved: usize,
    /// Rows actually submitted, including speculative lookahead.
    pub evaluated_positions: usize,
    pub prefix_hits: usize,
    pub full_hits: usize,
    pub steps: usize,
    pub max_positions: usize,
    pub forwards: usize,
    pub first_positions: usize,
    pub mixed: usize,
    pub peak: usize,
    /// Distinct requests consuming a generated token in one forward.
    pub peak_decoders: usize,
    pub shared_tokens: usize,
    pub proposed: usize,
    pub pattern_proposed: usize,
    pub history_proposed: usize,
    pub history_accepted: usize,
    pub forecast_proposed: usize,
    pub forecast_accepted: usize,
    pub accepted: usize,
    pub corrections: usize,
}
#[derive(Debug)]
pub struct Output {
    pub id: u64,
    pub token: Option<u32>,
    pub done: bool,
}
/// The wide service keeps KV entries on the device. Its host state
/// deliberately has no second copy of the device KV allocation.
pub type TensorService<'a> =
    Service<'a, 0, MAX_TENSOR_CONCURRENT, { PAGES * MAX_TENSOR_CONCURRENT }>;

pub struct Service<'a, const N: usize = CTX, const S: usize = B, const CAP: usize = { PAGES * B }> {
    engine: &'a mut ModelState<N>,
    data: &'a [u8],
    ticket: Option<u64>,
    template: Option<bool>,
    pool: Pool<CAP>,
    slots: [Option<Request>; S],
    slot_limit: usize,
    reserved: usize,
    pub stats: Stats,
    pub speculative: bool,
    pub adaptive_prefill: bool,
    pub history_drafts: bool,
    /// Total positions for ordinary lookahead on a wide backend, including
    /// real decodes. Zero disables it. Above eight can cost another GPU tile.
    pub forecast_width: usize,
    history: continuation::History,
}
impl<'a, const N: usize> Service<'a, N> {
    pub fn new(engine: &'a mut ModelState<N>, data: &'a [u8]) -> Self {
        assert!((CTX..=CTX * B).contains(&N));
        Self::init(engine, data, B, N / PAGE)
    }
}

impl<'a, const S: usize, const CAP: usize> Service<'a, 0, S, CAP> {
    /// Support both the console's small tables and the wide server's.
    /// Neither needs a host KV allocation when Tensor owns the cache.
    pub fn new_tensor(
        engine: &'a mut ModelState<0>,
        data: &'a [u8],
        backend: &impl Projector,
    ) -> Option<Self> {
        if !backend.wide_prefill() {
            return None;
        }
        Self::new_device(engine, data, backend)
    }

    /// Device-owned KV with either the narrow Packed or the wide Tensor scheduler.
    pub fn new_device(
        engine: &'a mut ModelState<0>,
        data: &'a [u8],
        backend: &impl Projector,
    ) -> Option<Self> {
        let tokens = backend.tensor_kv_capacity();
        let slots = backend.tensor_active_limit();
        if !backend.device_prefill()
            || (!backend.wide_prefill() && slots > B)
            || tokens % PAGE != 0
            || tokens < CTX
            || tokens > slots.saturating_mul(CTX)
            || !(B..=MAX_TENSOR_CONCURRENT).contains(&slots)
            || slots > S
            || tokens / PAGE > CAP
        {
            return None;
        }
        Some(Self::init(engine, data, slots, tokens / PAGE))
    }
}

impl<'a, const N: usize, const S: usize, const CAP: usize> Service<'a, N, S, CAP> {
    fn init(
        engine: &'a mut ModelState<N>,
        data: &'a [u8],
        slot_limit: usize,
        capacity: usize,
    ) -> Self {
        assert_eq!(data.len(), LEN);
        assert!(slot_limit <= S && capacity <= CAP);
        engine.complete = false;
        engine.used = 0;
        engine.lex.init(data);
        for (i, f) in engine.freq.iter_mut().enumerate() {
            *f = exp(-15.424948 * i as f32 / 64.);
        }
        Self {
            engine,
            data,
            ticket: None,
            template: None,
            pool: Pool {
                capacity,
                edge: [Edge::default(); CAP],
                clock: 0,
            },
            slot_limit,
            slots: core::array::from_fn(|_| None),
            reserved: 0,
            stats: Stats::default(),
            speculative: true,
            adaptive_prefill: true,
            history_drafts: true,
            forecast_width: B,
            history: continuation::History::default(),
        }
    }
    pub fn submit(
        &mut self,
        workspace: u64,
        id: u64,
        text: &[u8],
        limit: usize,
    ) -> Result<(), Admission> {
        if self.slots.iter().flatten().any(|r| r.id == id) {
            return Err(Admission::Duplicate);
        }
        let mut tokens = [0; CTX];
        let len = self.engine.lex.prompt(self.data, text, &mut tokens);
        if len == 0 || limit == 0 || limit > 64 || len + limit > CTX {
            return Err(Admission::Invalid);
        }
        let pages = (len + limit).div_ceil(PAGE);
        let slot = self.slots[..self.slot_limit]
            .iter_mut()
            .find(|s| s.is_none())
            .ok_or(Admission::Busy)?;
        let mut seq = Request {
            id,
            workspace,
            tokens,
            len,
            used: 0,
            limit: len + limit,
            map: [0; PAGES],
            pages,
            misses: 0,
            prompt_len: len,
            pattern_misses: 0,
            history_misses: 0,
            forecast: forecast::Forecast::default(),
        };
        if !self.pool.try_acquire(&mut seq, self.reserved) {
            return Err(Admission::Busy);
        }
        // Slot count is not a backend capability. Both the console and
        // the larger service can verify drafts on the same tensor runtime.
        if self.speculative && self.forecast_width > 1 {
            seq.forecast.seed(&seq.tokens[..seq.prompt_len]);
        }
        self.stats.requests += 1;
        self.stats.input_tokens += len;
        self.stats.prefix_hits += usize::from(seq.used > 0);
        self.stats.full_hits += usize::from(seq.used == len);
        self.stats.shared_tokens += seq.used;
        self.reserved += pages;
        *slot = Some(seq);
        Ok(())
    }
    #[cfg(all(test, feature = "host", target_os = "windows"))]
    pub(crate) fn submitted_tokens(&self, id: u64) -> &[u32] {
        let r = self.slots.iter().flatten().find(|s| s.id == id).unwrap();
        &r.tokens[..r.prompt_len]
    }
    pub fn cancel(&mut self, workspace: u64, id: u64) -> bool {
        if let Some(s) = self.slots.iter_mut().find(|s| {
            s.as_ref()
                .is_some_and(|r| r.id == id && r.workspace == workspace)
        }) {
            let r = s.take().unwrap();
            self.pool.release(&r);
            self.reserved -= r.pages;
            true
        } else {
            false
        }
    }
    pub fn step(&mut self, backend: &mut impl Projector, mut emit: impl FnMut(Output)) -> bool {
        if N == 0 {
            assert!(
                backend.device_prefill()
                    && (backend.wide_prefill() || self.slot_limit <= B)
                    && self.slot_limit <= backend.tensor_active_limit()
                    && backend.tensor_kv_capacity() >= self.pool.capacity * PAGE,
                "service requires sufficient device KV"
            );
        }
        backend.bind_cache(&mut self.ticket);
        let mut cached = false;
        for slot in &mut self.slots {
            let Some(r) = slot else { continue };
            if r.used != r.len {
                continue;
            }
            let edge = r.map[r.len / PAGE - 1];
            let id = self.pool.edge[edge as usize].next.expect("full prompt hit");
            r.tokens[r.len] = id;
            r.len += 1;
            let done = r.len == r.limit;
            emit(Output {
                id: r.id,
                token: Some(id),
                done,
            });
            cached = true;
            if done {
                self.pool.release(r);
                self.reserved -= r.pages;
                *slot = None;
            }
        }
        let active = self.slots.iter().flatten().count();
        if active == 0 {
            return cached;
        }
        self.stats.steps += 1;
        self.stats.peak = self.stats.peak.max(active);
        let prefills = self
            .slots
            .iter()
            .flatten()
            .filter(|r| r.len - r.used > 1)
            .count();
        self.stats.mixed += usize::from(prefills > 0 && prefills < active);
        // One physical pass for all active workspaces. The wide path keeps
        // the same projection reduction across batch widths. Reserve real
        // inputs first, then budget the remaining inputs and output heads.
        if backend.wide_prefill() {
            self.dispatch::<192>(backend, emit, active)
        } else if prefills > 0 && backend.cpu_prefill_width() > B {
            self.dispatch::<64>(backend, emit, active)
        } else {
            self.dispatch::<B>(backend, emit, active)
        }
    }
    fn dispatch<const WIDTH: usize>(
        &mut self,
        backend: &mut impl Projector,
        mut emit: impl FnMut(Output),
        active: usize,
    ) -> bool {
        self.stats.forwards += 1;
        let mut ids = [0; WIDTH];
        let mut locations = [Position::default(); WIDTH];
        let mut heads = [0; MAX_TENSOR_CONCURRENT];
        // The interpretation of page zero must stay fixed for this entire
        // service, even after cancellation, idle periods and radix hits.
        let first = self.template.is_none();
        let template = *self
            .template
            .get_or_insert_with(|| backend.device_prefill() && backend.supports_template());
        let mut lead = 0;
        if template {
            if first {
                // Compute the public tokens in the first paid forward. The
                // layer's K/V writes complete before any row attends to them.
                lead = CHAT_PREFIX.len();
                ids[..lead].copy_from_slice(&CHAT_PREFIX);
                for (pos, p) in locations[..lead].iter_mut().enumerate() {
                    p.pos = pos;
                    p.template = true;
                }
            }
            for r in self.slots.iter_mut().flatten().filter(|r| r.used == 0) {
                assert!(r.tokens[..r.prompt_len].starts_with(&CHAT_PREFIX));
                // Still publish the first private page on reaching PAGE.
                r.used = CHAT_PREFIX.len();
                self.stats.template_saved += r.used;
            }
            self.stats.template_saved -= lead;
        }
        let takes = input_plan(
            core::array::from_fn::<_, S, _>(|i| {
                self.slots[i].as_ref().map_or(0, |r| r.len - r.used)
            }),
            WIDTH - lead,
            active,
            // A full CPU batch has no spare decode slots. Finish short
            // prompts early only if the remaining work still fits.
            self.adaptive_prefill && (active > 48 || (WIDTH == 64 && active == B)),
        );
        let mut decoding = 0;
        let mut sources = [Proposal::Lookup; S];
        let mut drafts = [[0u32; 31]; S];
        let mut counts = [0usize; S];
        let mut required = lead;
        let mut required_heads = 0;
        let wide = backend.wide_prefill();
        let cpu_fw = if !wide {
            backend.cpu_forecast_width().min(B)
        } else {
            0
        };
        let forecast_cap = if wide {
            self.forecast_width
        } else {
            self.forecast_width.min(cpu_fw)
        };
        let allow_rich = wide || cpu_fw > 1;
        let history = self.history_drafts.then_some(&self.history);
        for (i, slot) in self.slots.iter().enumerate() {
            let Some(r) = slot else { continue };
            let left = r.len - r.used;
            let take = takes[i];
            decoding += usize::from(r.len > r.prompt_len);
            required += take;
            required_heads += usize::from(take == left);
            if self.speculative && left == 1 {
                (counts[i], sources[i]) =
                    r.proposals(history, wide, allow_rich, active, &mut drafts[i]);
            }
        }
        // Prefill and more reliable proposals have priority. In a pure
        // decode pass fill spare columns without adding a second forward.
        if allow_rich
            && self.speculative
            && required == active
            && counts.iter().all(|&n| n == 0)
            && forecast_cap > active
        {
            let live = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, r)| Some((i, r.as_ref()?)));
            for (rank, (i, r)) in live.enumerate() {
                if r.len == r.prompt_len {
                    continue;
                }
                let n = forecast::scratch(forecast_cap, active, rank, self.stats.steps)
                    .min(r.limit - r.len - 1);
                if n > 0 {
                    let context = &r.tokens[r.prompt_len..r.len];
                    let dst = &mut drafts[i][..n];
                    if active == 1 {
                        r.forecast.fill_single(context, dst);
                    } else {
                        r.forecast.fill(context, dst);
                    }
                    counts[i] = n;
                    sources[i] = Proposal::Forecast;
                }
            }
        }
        self.stats.peak_decoders = self.stats.peak_decoders.max(decoding);
        let budget = if wide {
            (WIDTH - required).min(96.max(active) - required_heads)
        } else {
            (WIDTH - required).min(B.saturating_sub(required_heads))
        };
        // With new prefills, avoid letting long guesses block first tokens.
        // Use at most two 32-position tiles or the next tile boundary
        // that can fit real work plus one guess per active request.
        let budget = if wide && required > active {
            budget.min((required + active).max(64).next_multiple_of(32) - required)
        } else {
            budget
        };
        share_budget(&mut counts, budget);
        let mut n = lead;
        let mut h = 0;
        let mut plans = [(0, 0, 0, 0); S];
        for (i, r) in self.slots.iter().enumerate() {
            let Some(r) = r else { continue };
            let left = r.len - r.used;
            let take = takes[i];
            let start = n;
            ids[n..n + take].copy_from_slice(&r.tokens[r.used..r.used + take]);
            n += take;

            let guesses = counts[i];
            ids[n..n + guesses].copy_from_slice(&drafts[i][..guesses]);
            match sources[i] {
                Proposal::Pattern => self.stats.pattern_proposed += guesses,
                Proposal::History => self.stats.history_proposed += guesses,
                Proposal::Forecast => self.stats.forecast_proposed += guesses,
                Proposal::Lookup => {}
            }
            self.stats.proposed += guesses;
            n += guesses;
            for j in start..n {
                locations[j] = Position {
                    pos: r.used + j - start,
                    pages: r.map,
                    template,
                };
            }
            let head = h;
            if left == take {
                for j in start + take - 1..n {
                    heads[h] = j;
                    h += 1;
                }
            }
            plans[i] = (take, head, h, n);
        }
        if self.stats.forwards == 1 {
            self.stats.first_positions = n;
        }
        self.stats.evaluated_positions += n;
        self.stats.max_positions = self.stats.max_positions.max(n);
        let mut picks = [151645; MAX_TENSOR_CONCURRENT];
        if backend.device_prefill() {
            backend.prefill(
                self.data,
                &ids[..n],
                &locations[..n],
                &self.engine.freq,
                &heads[..h],
                &mut self.engine.act[0],
                &mut picks[..h],
            );
        } else {
            #[allow(unexpected_cfgs)]
            #[cfg(feature = "host")]
            if n > B {
                picks[..B].copy_from_slice(&self.engine.forward_and_pick_wide(
                    backend,
                    self.data,
                    &ids[..n],
                    &locations[..n],
                    &heads[..h],
                ));
            } else {
                self.engine.forward(
                    backend,
                    self.data,
                    &ids[..n],
                    Some(&locations[..n]),
                    &mut |_, _| true,
                );
                picks[..B].copy_from_slice(&self.engine.pick(backend, self.data, &heads[..h]));
            }
            #[allow(unexpected_cfgs)]
            #[cfg(not(feature = "host"))]
            {
                self.engine.forward(
                    backend,
                    self.data,
                    &ids[..n],
                    Some(&locations[..n]),
                    &mut |_, _| true,
                );
                picks[..B].copy_from_slice(&self.engine.pick(backend, self.data, &heads[..h]));
            }
        }
        for (i, (s, (take, head, end, stop))) in self.slots.iter_mut().zip(plans).enumerate() {
            let Some(r) = s else { continue };
            r.forecast.retain(&[]);
            if sources[i] == Proposal::Forecast {
                r.forecast
                    .learn(&ids[stop - counts[i]..stop], &picks[head + 1..end]);
            }
            let from = r.used;
            r.used += take;
            let mut done = false;
            for j in head..end {
                let id = picks[j];
                let eos = id == 151645 || id == 151643;
                if !eos {
                    if r.len >= 1 {
                        r.forecast.observe_unigram(r.tokens[r.len - 1], id);
                    }
                    if r.len >= 2 {
                        r.forecast
                            .observe_bigram(r.tokens[r.len - 2], r.tokens[r.len - 1], id);
                    }
                    r.tokens[r.len] = id;
                    r.len += 1
                }
                done = eos || r.len == r.limit;
                emit(Output {
                    id: r.id,
                    token: (!eos).then_some(id),
                    done,
                });
                if done || heads[j] + 1 == stop {
                    break;
                }
                if ids[heads[j] + 1] != id {
                    if sources[i] == Proposal::Forecast {
                        r.forecast.retain(&picks[j + 1..end]);
                    } else if sources[i] == Proposal::Pattern {
                        r.pattern_misses += 1;
                    } else if sources[i] == Proposal::History {
                        r.history_misses += 1;
                    } else {
                        r.misses += 1;
                    }
                    self.stats.corrections += 1;
                    break;
                }
                self.stats.accepted += 1;
                self.stats.forecast_accepted += usize::from(sources[i] == Proposal::Forecast);
                self.stats.history_accepted += usize::from(sources[i] == Proposal::History);
                r.used += 1;
            }
            self.pool.publish(r, from);
            if done {
                if self.speculative && self.history_drafts {
                    self.history.remember(
                        r.workspace,
                        &r.tokens[..r.prompt_len],
                        &r.tokens[r.prompt_len..r.len],
                    );
                }
                self.pool.release(r);
                self.reserved -= r.pages;
                *s = None;
            }
        }
        true
    }
    pub fn decode(&self, ids: &[u32], dst: &mut [u8; 256]) -> Option<usize> {
        let mut n = 0;
        if ids.iter().any(|&id| id >= 151643) {
            return None;
        }
        for &id in ids {
            if !self.engine.lex.emit(self.data, id, dst, &mut n) {
                return None;
            }
        }
        Some(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn pool(capacity: usize) -> Pool {
        Pool {
            edge: [Edge::default(); PAGES * B],
            clock: 0,
            capacity,
        }
    }
    fn prompt(ws: u64, len: usize) -> Request {
        Request {
            id: 1,
            workspace: ws,
            tokens: [17; CTX],
            len,
            used: 0,
            limit: len + 1,
            map: [0; PAGES],
            pages: len.div_ceil(PAGE),
            misses: 0,
            prompt_len: len,
            pattern_misses: 0,
            history_misses: 0,
            forecast: forecast::Forecast::default(),
        }
    }
    #[test]
    fn wide_history_uses_free_positions_even_at_full_concurrency() {
        let mut h = continuation::History::default();
        let ids = [91, 24, 7, 12, 81, 55, 34, 8, 5, 1, 16, 9];
        h.remember(42, &[], &ids);
        let mut r = prompt(42, 8);
        r.tokens[8..12].copy_from_slice(&ids[..4]);
        r.len = 12;
        r.limit = 18;
        let mut dst = [0; 31];
        assert_eq!(r.proposals(Some(&h), false, false, B, &mut dst).0, 0);
        assert_eq!(r.proposals(None, true, true, B, &mut dst).0, 0);
        let (n, source) = r.proposals(Some(&h), true, true, B, &mut dst);
        assert!(source == Proposal::History);
        assert_eq!(&dst[..n], &ids[4..9]);
        r.workspace = 43;
        assert_eq!(r.proposals(Some(&h), true, true, B, &mut dst).0, 0);
        r.workspace = 42;
        r.history_misses = 2;
        assert_eq!(r.proposals(Some(&h), true, true, B, &mut dst).0, 0);
        r.history_misses = 0;
        r.limit = r.len + 1;
        assert_eq!(r.proposals(Some(&h), true, true, B, &mut dst).0, 0);
    }
    #[test]
    fn first_narrow_prefill_shares_columns_left_after_the_header() {
        for active in 1..=B {
            let mut left = [0; B];
            left[..active].fill(10);
            let width = B - CHAT_PREFIX.len();
            let plan = input_plan(left, width, active, false);
            assert_eq!(plan.iter().sum::<usize>(), if active > width {
                width
            } else {
                width / active * active
            });
            assert!(plan[active..].iter().all(|&n| n == 0));
            if active > width {
                assert!(plan[..width].iter().all(|&n| n == 1));
            }
        }
    }

    #[test]
    fn prefill_avoids_early_decodes_that_would_cost_a_fourth_pass() {
        // With two spare columns the two short rows must make steady
        // progress while the longer rows absorb both extras, regardless of order.
        for mut left in [[3, 3, 6, 6], [6, 3, 6, 3], [6, 6, 3, 3]] {
            for _ in 0..2 {
                let plan = input_plan(left, 6, 4, true);
                assert_eq!(plan.iter().sum::<usize>(), 6);
                for (n, take) in left.iter_mut().zip(plan) {
                    assert!(take > 0 && take < *n);
                    *n -= take;
                }
            }
            assert_eq!(input_plan(left, 6, 4, true), left);
        }
    }
    #[test]
    fn prefill_finishes_short_rows_early_without_spilling_the_next_pass() {
        // One mandatory decode. Uniform sharing would only finish this row.
        let left = [1, 4, 4, 4, 5, 5, 0, 0];
        let plan = input_plan(left, 15, 6, true);
        assert_eq!(plan.iter().sum::<usize>(), 15);
        assert_eq!(&plan[..4], &[1, 4, 4, 4]);
        assert_eq!(&plan[6..], &[0, 0]);
        let tail = left
            .iter()
            .zip(plan)
            .filter(|(n, _)| **n > 0)
            .map(|(n, t)| (n - t).max(1))
            .sum::<usize>();
        assert!(tail <= 15);
    }
    #[test]
    fn shared_prompt_budget_counts_only_pinned_physical_pages() {
        let mut p = pool(4);
        let mut a = prompt(41, 9);
        assert!(p.try_acquire(&mut a, 0));
        a.used = 8;
        p.publish(&mut a, 0);
        let mut other = prompt(42, 9);
        assert!(!p.try_acquire(&mut other, 3));
        assert_eq!(other.used, 0);
        assert_eq!(p.edge.iter().filter(|e| e.refs > 0).count(), 3);
        let mut b = prompt(41, 9);
        assert!(p.try_acquire(&mut b, 3));
        assert_eq!(b.used, 8);
        assert_eq!(&a.map[..2], &b.map[..2]);
        assert_ne!(a.map[2], b.map[2]);
        let mut c = prompt(41, 9);
        assert!(!p.try_acquire(&mut c, 6));
        assert_eq!(c.used, 0);
        p.release(&a);
        assert!(p.try_acquire(&mut c, 3));
        p.release(&b);
        p.release(&c);
        assert!(p.edge.iter().all(|e| e.refs == 0));
    }
    #[test]
    fn wide_reservations_and_prefill_are_bounded() {
        assert_eq!(MAX_TENSOR_CONCURRENT, 128);
        for width in [64, 80, 96, 128] {
            let mut left = [0usize; 128];
            left[..width].fill(18);
            left[0] = 1;
            let takes = input_plan(left, 192, width, true);
            assert_eq!(takes.iter().sum::<usize>(), 192);
            assert_eq!(takes[0], 1);
            assert!(takes[..width].iter().all(|&n| n >= 1));
            assert!(takes[width..].iter().all(|&n| n == 0));
            assert_eq!(input_plan(left, 192, width, false)[1], 192 / width);
        }
    }
    #[test]
    fn wide_prefill_never_skips_a_live_row_or_overfills_the_pass() {
        for active in 49..=MAX_TENSOR_CONCURRENT {
            for span in [1, 2, 3, 4, 5, 7, 16, 64, 127] {
                let mut left = [0usize; MAX_TENSOR_CONCURRENT];
                for i in 0..active {
                    left[(i * 97) % MAX_TENSOR_CONCURRENT] = 1 + (i * 17) % span;
                }
                let takes = input_plan(left, 192, active, true);
                assert_eq!(
                    takes.iter().sum::<usize>(),
                    left.iter().sum::<usize>().min(192)
                );
                for (n, cap) in takes.into_iter().zip(left) {
                    assert!(n <= cap && (n > 0) == (cap > 0));
                }
            }
        }
        // Greedily finishing three short rows would force an extra pass.
        let left = [3, 3, 3, 5, 5];
        assert_eq!(input_plan(left, 10, 5, true), [2; 5]);
    }
    #[test]
    fn page_ids_survive_the_256_boundary_and_the_last_tensor_slot() {
        let mut p = Pool::<4096> {
            capacity: 4096,
            edge: [Edge::default(); 4096],
            clock: 0,
        };
        for i in 0..4096 {
            assert_eq!(usize::from(p.allocate()), i);
        }
        let mut pos = Position::default();
        pos.pages[0] = 256;
        pos.pages[31] = 4095;
        assert_eq!(pos.index(0), 1024);
        assert_eq!(pos.index(127), 16383);
        // Every page except these two is pinned. A leaf must go first.
        p.edge[256].refs = 0;
        p.edge[4095].refs = 0;
        let mut r = prompt(88, 8);
        r.pages = 2;
        assert!(p.try_acquire(&mut r, p.capacity));
        assert_eq!(&r.map[..2], &[256, 4095]);
        r.used = 8;
        p.publish(&mut r, 0);
        p.release(&r);
        assert_eq!(p.allocate(), 4095);
        assert_eq!(p.allocate(), 256);
    }

    #[test]
    fn forty_eight_decoders_stay_inside_the_ninety_six_head_budget() {
        let r = prompt(3, 8);
        let mut output = [0; 31];
        let mut counts = [31usize; 48];
        share_budget(&mut counts, 96 - 48);
        assert_eq!(counts, [1; 48]);
        assert_eq!(r.proposals(None, true, true, 48, &mut output).0, 0);
    }

    #[test]
    fn pin_and_evict_only_leaves() {
        let mut p = pool(3);
        let mut a = prompt(1, 8);
        assert!(p.try_acquire(&mut a, p.capacity));
        a.used = 8;
        a.len += 1;
        p.publish(&mut a, 0);
        p.release(&a);
        let mut b = prompt(1, 8);
        assert!(p.try_acquire(&mut b, p.capacity));
        assert_eq!(b.used, 8);
        assert_eq!(b.map, a.map);
        assert_eq!(p.allocate(), 2);
        p.release(&b);
        assert_eq!(p.allocate(), a.map[1]);
        assert!(p.find(1, None, &[17; 4]).is_some());
        assert!(p.find(2, None, &[17; 4]).is_none());
    }
    #[test]
    fn page_needs_verified_prediction_for_full_hit() {
        let mut p = pool(5);
        let mut a = prompt(7, 8);
        assert!(p.try_acquire(&mut a, p.capacity));
        a.used = 8;
        p.publish(&mut a, 0);
        p.release(&a);
        let mut b = prompt(7, 8);
        assert!(p.try_acquire(&mut b, p.capacity));
        assert_eq!(b.used, 4);
        b.used = 8;
        b.len += 1;
        b.tokens[8] = 42;
        p.publish(&mut b, 4);
        p.release(&b);
        let mut c = prompt(7, 8);
        assert!(p.try_acquire(&mut c, p.capacity));
        assert_eq!(c.used, 8);
        assert_eq!(p.edge[c.map[1] as usize].next, Some(42));
        p.release(&c);
        assert!(p.edge.iter().all(|e| e.refs == 0));
    }
}
#[cfg(test)]
mod budget_tests {
    use super::*;
    #[test]
    fn returns_spare_positions_to_requests_that_can_use_them() {
        // Short and exhausted streams have no reason to reserve 12 slots.
        let mut wanted = [31, 31, 31, 1, 0, 0, 0, 0];
        share_budget(&mut wanted, 88);
        assert_eq!(wanted, [29, 29, 29, 1, 0, 0, 0, 0]);
        let mut wide = [31; 8];
        share_budget(&mut wide, 88);
        assert_eq!(wide, [11; 8]);
    }
    #[test]
    fn never_invents_proposals_or_exceeds_the_scratch_budget() {
        for requested in [[31, 7, 4, 1, 0, 1, 31, 17], [0; 8], [31; 8]] {
            for budget in 0..=96 {
                let mut given = requested;
                share_budget(&mut given, budget);
                assert_eq!(
                    given.iter().sum::<usize>(),
                    budget.min(requested.iter().sum())
                );
                let hi = given.iter().copied().max().unwrap();
                for (got, asked) in given.into_iter().zip(requested) {
                    assert!(got <= asked && (got == asked || hi - got <= 1));
                }
            }
        }
    }
}
