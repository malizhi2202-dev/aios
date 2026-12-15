//! Razor-thin, zero-allocation `no_std` AIOS Agent Harness.
//!
//! Sits directly above the bare-metal inference engine (`aios-inference`) to provide:
//! 1. **2-Tier Semantic Memory Cache** (`L1` exact normalized FNV-1a + `L2` 64-bit SimHash
//!    & UTF-8 bigram Jaccard similarity) with `state_epoch` invalidation and live hit-rate telemetry.
//! 2. **Dynamic Tool Registry**: runtime `register` / `unregister` / `set_enabled` and dynamic
//!    `.aiospkg` package tool discovery (no hardcoded tool dispatch).
//! 3. **Observe → Decide → Act → Observe → Judge Loop**: parses explicit `[TOOL:name args]`
//!    and natural-language semantic intent, executes OS tools with AR5 approval gating, feeds
//!    observations back into the loop, and semantically judges task completion.

use core::fmt::{self, Write};

/// Fixed-capacity UTF-8 stack string buffer (`no_std`, zero heap).
#[derive(Clone, Copy)]
pub struct TextBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> TextBuf<N> {
    pub const fn new() -> Self {
        Self { buf: [0; N], len: 0 }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        let mut avail = N.saturating_sub(self.len);
        if avail == 0 {
            return;
        }
        let mut take = s.len().min(avail);
        while take > 0 && !s.is_char_boundary(take) {
            take -= 1;
        }
        if take > 0 {
            self.buf[self.len..self.len + take].copy_from_slice(&s.as_bytes()[..take]);
            self.len += take;
        }
        let _ = avail;
        avail = 0;
        let _ = avail;
    }

    #[inline]
    pub fn set(&mut self, s: &str) {
        self.clear();
        self.push_str(s);
    }
}

impl<const N: usize> Default for TextBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> fmt::Debug for TextBuf<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> Write for TextBuf<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Fast UTF-8 Normalization, FNV-1a 64-bit, SimHash 64-bit & Bigram Jaccard
// ---------------------------------------------------------------------------

#[inline]
fn is_ignorable_punct(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '?' | '？' | '!' | '！' | '.' | '。' | ',' | '，' | '、' | ';' | '；' | ':' | '：' | '"' | '\'' | '“' | '”'
        )
}

/// Normalize UTF-8 prompt into a compact buffer (strip punctuation/whitespace, ASCII lowercase).
fn normalize_into<const N: usize>(input: &str, out: &mut TextBuf<N>) {
    out.clear();
    let mut tmp = [0u8; 4];
    for ch in input.chars() {
        if is_ignorable_punct(ch) {
            continue;
        }
        let c = if ch.is_ascii_uppercase() {
            ch.to_ascii_lowercase()
        } else {
            ch
        };
        let encoded = c.encode_utf8(&mut tmp);
        out.push_str(encoded);
    }
}

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Compute 64-bit SimHash over normalized UTF-8 character bigrams (and unigrams for short text).
fn simhash_64(norm: &str) -> u64 {
    let mut acc = [0i32; 64];
    let mut prev: Option<char> = None;
    let mut count = 0usize;
    let mut pair = [0u8; 8];
    for ch in norm.chars() {
        if let Some(p) = prev {
            let mut n = 0;
            n += p.encode_utf8(&mut pair[n..]).len();
            n += ch.encode_utf8(&mut pair[n..]).len();
            let h = fnv1a_64(&pair[..n]);
            for bit in 0..64 {
                if ((h >> bit) & 1) != 0 {
                    acc[bit] += 1;
                } else {
                    acc[bit] -= 1;
                }
            }
            count += 1;
        }
        prev = Some(ch);
    }
    if count == 0 {
        return fnv1a_64(norm.as_bytes());
    }
    let mut fp = 0u64;
    for bit in 0..64 {
        if acc[bit] >= 0 {
            fp |= 1u64 << bit;
        }
    }
    fp
}

/// Exact UTF-8 character bigram Jaccard similarity in `[0, 100]` (percent).
/// Zero-allocation, O(len(a) * len(b)) on normalized short prompts (< 128 chars -> < 2 us).
fn bigram_jaccard_pct(a: &str, b: &str) -> u32 {
    let mut a_hashes = [0u64; 64];
    let mut a_len = 0usize;
    let mut prev: Option<char> = None;
    let mut pair = [0u8; 8];
    for ch in a.chars() {
        if let Some(p) = prev {
            if a_len < 64 {
                let mut n = 0;
                n += p.encode_utf8(&mut pair[n..]).len();
                n += ch.encode_utf8(&mut pair[n..]).len();
                let h = fnv1a_64(&pair[..n]);
                if !a_hashes[..a_len].contains(&h) {
                    a_hashes[a_len] = h;
                    a_len += 1;
                }
            }
        }
        prev = Some(ch);
    }
    if a_len == 0 {
        return if a == b { 100 } else { 0 };
    }
    let mut b_hashes = [0u64; 64];
    let mut b_len = 0usize;
    let mut inter = 0usize;
    prev = None;
    for ch in b.chars() {
        if let Some(p) = prev {
            if b_len < 64 {
                let mut n = 0;
                n += p.encode_utf8(&mut pair[n..]).len();
                n += ch.encode_utf8(&mut pair[n..]).len();
                let h = fnv1a_64(&pair[..n]);
                if !b_hashes[..b_len].contains(&h) {
                    b_hashes[b_len] = h;
                    b_len += 1;
                    if a_hashes[..a_len].contains(&h) {
                        inter += 1;
                    }
                }
            }
        }
        prev = Some(ch);
    }
    let union = a_len + b_len - inter;
    if union == 0 {
        0
    } else {
        ((inter * 100) / union) as u32
    }
}

/// Optional neural embedding callback (e.g. Qwen3-4B 2560-dim -> 64-dim L2-normalized i8).
pub type EmbedFn = fn(text: &str, out: &mut [i8; 64]) -> bool;

/// Cosine similarity in `[-100, 100]` between two L2-normalized i8 unit vectors (scaled by 127).
/// 64 multiply-adds -> ~20 ns, zero allocation.
#[inline]
pub fn cosine_i8_pct(a: &[i8; 64], b: &[i8; 64]) -> i32 {
    let mut dot = 0i32;
    for i in 0..64 {
        dot += (a[i] as i32) * (b[i] as i32);
    }
    (dot * 100) / (127 * 127)
}

// ---------------------------------------------------------------------------
// 2-Tier Semantic Memory Cache (L1 Exact Hash + L2 Neural/SimHash Similarity)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheTier {
    Miss,
    L1Exact,
    L2Semantic,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub lookups: u32,
    pub l1_hits: u32,
    pub l2_hits: u32,
    pub misses: u32,
    pub evictions: u32,
    pub entries: u32,
}

impl CacheStats {
    #[inline]
    pub fn total_hits(&self) -> u32 {
        self.l1_hits + self.l2_hits
    }

    #[inline]
    pub fn hit_rate_pct(&self) -> u32 {
        if self.lookups == 0 {
            0
        } else {
            (self.total_hits() * 100) / self.lookups
        }
    }
}

#[derive(Clone, Copy)]
struct MemorySlot {
    occupied: bool,
    volatile: bool,
    has_embed: bool,
    epoch: u32,
    last_used: u64,
    hits: u32,
    exact_hash: u64,
    simhash: u64,
    embed: [i8; 64],
    norm_key: TextBuf<128>,
    value: TextBuf<512>,
}

impl MemorySlot {
    const EMPTY: Self = Self {
        occupied: false,
        volatile: false,
        has_embed: false,
        epoch: 0,
        last_used: 0,
        hits: 0,
        exact_hash: 0,
        simhash: 0,
        embed: [0; 64],
        norm_key: TextBuf::new(),
        value: TextBuf::new(),
    };
}

pub struct MemoryCache<const CAP: usize> {
    exact_only: bool,
    slots: [MemorySlot; CAP],
    clock: u64,
    state_epoch: u32,
    stats: CacheStats,
}

impl<const CAP: usize> MemoryCache<CAP> {
    pub const fn new() -> Self {
        Self {
            exact_only: false,
            slots: [MemorySlot::EMPTY; CAP],
            clock: 0,
            state_epoch: 1,
            stats: CacheStats {
                lookups: 0,
                l1_hits: 0,
                l2_hits: 0,
                misses: 0,
                evictions: 0,
                entries: 0,
            },
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.slots {
            *s = MemorySlot::EMPTY;
        }
        self.clock = 0;
        self.state_epoch = 1;
        self.stats = CacheStats::default();
    }

    #[inline]
    pub fn bump_state_epoch(&mut self) {
        self.state_epoch = self.state_epoch.wrapping_add(1).max(1);
    }

    #[inline]
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    /// Lookup prompt in L1 Exact Hash then L2 Neural/SimHash Semantic Similarity.
    pub fn lookup(&mut self, prompt: &str, out: &mut TextBuf<512>) -> CacheTier {
        self.lookup_with_embed(prompt, None, out)
    }

    pub fn lookup_with_embed(
        &mut self,
        prompt: &str,
        query_embed: Option<&[i8; 64]>,
        out: &mut TextBuf<512>,
    ) -> CacheTier {
        self.stats.lookups += 1;
        let mut norm = TextBuf::<128>::new();
        if self.exact_only {
            norm.set(prompt);
        } else {
            normalize_into(prompt, &mut norm);
        }
        if norm.is_empty() {
            self.stats.misses += 1;
            return CacheTier::Miss;
        }
        let h = fnv1a_64(norm.as_str().as_bytes());
        let sh = simhash_64(norm.as_str());
        self.clock += 1;

        // L1: exact normalized hash match (O(CAP), typically <= 16 -> < 1 us).
        for slot in &mut self.slots {
            if !slot.occupied {
                continue;
            }
            if slot.volatile && slot.epoch != self.state_epoch {
                continue;
            }
            if slot.exact_hash == h && slot.norm_key.as_str() == norm.as_str() {
                slot.last_used = self.clock;
                slot.hits += 1;
                self.stats.l1_hits += 1;
                out.set(slot.value.as_str());
                return CacheTier::L1Exact;
            }
        }

        if self.exact_only {
            self.stats.misses += 1;
            return CacheTier::Miss;
        }

        // L2: hybrid Neural Cosine (>= 76%) + SimHash/Bigram Jaccard (>= 45%).
        let mut best_idx: Option<usize> = None;
        let mut best_score = 0u32;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.occupied {
                continue;
            }
            if slot.volatile && slot.epoch != self.state_epoch {
                continue;
            }
            let mut score = 0u32;
            if let Some(qe) = query_embed {
                if slot.has_embed {
                    let cos = cosine_i8_pct(qe, &slot.embed);
                    if cos >= 76 {
                        score = score.max(cos as u32);
                    }
                }
            }
            let hamming = (slot.simhash ^ sh).count_ones();
            if hamming <= 18 {
                let jac = bigram_jaccard_pct(norm.as_str(), slot.norm_key.as_str());
                if jac >= 45 {
                    score = score.max(jac);
                }
            }
            if score > best_score {
                best_score = score;
                best_idx = Some(i);
            }
        }
        if let Some(idx) = best_idx {
            let slot = &mut self.slots[idx];
            slot.last_used = self.clock;
            slot.hits += 1;
            self.stats.l2_hits += 1;
            out.set(slot.value.as_str());
            return CacheTier::L2Semantic;
        }

        self.stats.misses += 1;
        CacheTier::Miss
    }

    /// Insert or refresh an entry using LRU eviction.
    pub fn store(&mut self, prompt: &str, value: &str, volatile: bool) {
        self.store_with_embed(prompt, value, volatile, None);
    }

    pub fn store_with_embed(
        &mut self,
        prompt: &str,
        value: &str,
        volatile: bool,
        embed: Option<&[i8; 64]>,
    ) {
        if value.trim().is_empty() {
            return;
        }
        let mut norm = TextBuf::<128>::new();
        if self.exact_only {
            norm.set(prompt);
        } else {
            normalize_into(prompt, &mut norm);
        }
        if norm.is_empty() {
            return;
        }
        let h = fnv1a_64(norm.as_str().as_bytes());
        let sh = simhash_64(norm.as_str());
        self.clock += 1;

        // Update existing slot if same key.
        for slot in &mut self.slots {
            if slot.occupied && slot.exact_hash == h && slot.norm_key.as_str() == norm.as_str() {
                slot.volatile = volatile;
                slot.epoch = self.state_epoch;
                slot.last_used = self.clock;
                if let Some(e) = embed {
                    slot.embed = *e;
                    slot.has_embed = true;
                }
                slot.value.set(value);
                return;
            }
        }

        // Prefer empty or stale-volatile slot.
        let mut target = None;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.occupied || (slot.volatile && slot.epoch != self.state_epoch) {
                target = Some(i);
                break;
            }
        }
        let idx = if let Some(i) = target {
            if !self.slots[i].occupied {
                self.stats.entries += 1;
            }
            i
        } else {
            // LRU eviction.
            let mut lru = 0;
            let mut oldest = u64::MAX;
            for (i, slot) in self.slots.iter().enumerate() {
                if slot.last_used < oldest {
                    oldest = slot.last_used;
                    lru = i;
                }
            }
            self.stats.evictions += 1;
            lru
        };

        let slot = &mut self.slots[idx];
        slot.occupied = true;
        slot.volatile = volatile;
        slot.epoch = self.state_epoch;
        slot.last_used = self.clock;
        slot.hits = 0;
        slot.exact_hash = h;
        slot.simhash = sh;
        if let Some(e) = embed {
            slot.embed = *e;
            slot.has_embed = true;
        } else {
            slot.has_embed = false;
        }
        slot.norm_key = norm;
        slot.value.set(value);
    }
}

// ---------------------------------------------------------------------------
// Dynamic Tool Registry (Runtime Register / Unregister / Package Discovery)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolOutcome {
    /// Tool succeeded and its output directly answers the user's request.
    Completed,
    /// Tool succeeded and produced an observation to feed back into the loop.
    Observation,
    /// Tool requires explicit user approval via AR5 before execution.
    NeedsApproval,
    /// Tool execution failed with an error message in output.
    Failed,
}

pub type ToolHandler = fn(args: &str, out: &mut TextBuf<512>) -> ToolOutcome;

#[derive(Clone, Copy)]
pub struct ToolSpec<'a> {
    pub name: &'a str,
    /// Pipe-separated UTF-8 semantic trigger phrases (e.g. `"任务|tasks|进度"`).
    pub triggers: &'a str,
    pub requires_approval: bool,
    pub volatile_read: bool,
    pub mutates_state: bool,
    pub dynamic_pkg: bool,
    pub handler: ToolHandler,
}

#[derive(Clone, Copy)]
struct ToolEntry {
    active: bool,
    enabled: bool,
    has_embed: bool,
    name: TextBuf<32>,
    triggers: TextBuf<192>,
    embed: [i8; 64],
    requires_approval: bool,
    volatile_read: bool,
    mutates_state: bool,
    dynamic_pkg: bool,
    handler: Option<ToolHandler>,
    invocations: u32,
}

impl ToolEntry {
    const EMPTY: Self = Self {
        active: false,
        enabled: false,
        has_embed: false,
        name: TextBuf::new(),
        triggers: TextBuf::new(),
        embed: [0; 64],
        requires_approval: false,
        volatile_read: false,
        mutates_state: false,
        dynamic_pkg: false,
        handler: None,
        invocations: 0,
    };
}

pub struct ToolRegistry<const MAX_TOOLS: usize> {
    entries: [ToolEntry; MAX_TOOLS],
}

impl<const MAX_TOOLS: usize> ToolRegistry<MAX_TOOLS> {
    pub const fn new() -> Self {
        Self {
            entries: [ToolEntry::EMPTY; MAX_TOOLS],
        }
    }

    pub fn active_count(&self) -> usize {
        self.entries.iter().filter(|e| e.active && e.enabled).count()
    }

    pub fn register(&mut self, spec: ToolSpec<'_>) -> bool {
        self.register_dynamic(
            spec.name,
            spec.triggers,
            spec.requires_approval,
            spec.volatile_read,
            spec.mutates_state,
            spec.dynamic_pkg,
            spec.handler,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register_dynamic(
        &mut self,
        name: &str,
        triggers: &str,
        requires_approval: bool,
        volatile_read: bool,
        mutates_state: bool,
        dynamic_pkg: bool,
        handler: ToolHandler,
    ) -> bool {
        if name.is_empty() {
            return false;
        }
        // Update in place if already registered.
        for e in &mut self.entries {
            if e.active && e.name.as_str() == name {
                e.triggers.set(triggers);
                e.requires_approval = requires_approval;
                e.volatile_read = volatile_read;
                e.mutates_state = mutates_state;
                e.dynamic_pkg = dynamic_pkg;
                e.handler = Some(handler);
                e.enabled = true;
                return true;
            }
        }
        for e in &mut self.entries {
            if !e.active {
                e.active = true;
                e.enabled = true;
                e.name.set(name);
                e.triggers.set(triggers);
                e.requires_approval = requires_approval;
                e.volatile_read = volatile_read;
                e.mutates_state = mutates_state;
                e.dynamic_pkg = dynamic_pkg;
                e.handler = Some(handler);
                e.invocations = 0;
                return true;
            }
        }
        false
    }

    pub fn unregister(&mut self, name: &str) -> bool {
        for e in &mut self.entries {
            if e.active && e.name.as_str() == name {
                *e = ToolEntry::EMPTY;
                return true;
            }
        }
        false
    }

    pub fn set_enabled(&mut self, name: &str, enabled: bool) -> bool {
        for e in &mut self.entries {
            if e.active && e.name.as_str() == name {
                e.enabled = enabled;
                return true;
            }
        }
        false
    }

    /// Dynamically register discovered `.aiospkg` applications as callable tools (`pkg:<app_id>`).
    pub fn sync_dynamic_packages(&mut self, app_ids: &[&str], pkg_handler: ToolHandler) -> usize {
        let mut added = 0;
        let mut tool_name = TextBuf::<32>::new();
        for &app in app_ids {
            if app.is_empty() {
                continue;
            }
            tool_name.clear();
            let _ = write!(tool_name, "pkg:{app}");
            if self.register_dynamic(tool_name.as_str(), app, false, true, false, true, pkg_handler)
            {
                added += 1;
            }
        }
        added
    }

    pub fn format_summary(&self, out: &mut TextBuf<512>) {
        let _ = write!(out, "已动态加载 {} 个工具：", self.active_count());
        let mut first = true;
        for e in &self.entries {
            if e.active && e.enabled {
                if !first {
                    out.push_str("、");
                }
                first = false;
                out.push_str(e.name.as_str());
                if e.dynamic_pkg {
                    out.push_str("(包)");
                }
            }
        }
    }

    /// Parse explicit `[TOOL:name args]` directive from model or user text.
    pub fn parse_explicit_call<'a>(&self, text: &'a str) -> Option<(usize, &'a str)> {
        let start = text.find("[TOOL:")?;
        let rest = &text[start + 6..];
        let end = rest.find(']')?;
        let body = rest[..end].trim();
        let (name, args) = match body.find(' ') {
            Some(sp) => (&body[..sp], body[sp + 1..].trim()),
            None => (body, ""),
        };
        for (i, e) in self.entries.iter().enumerate() {
            if e.active && e.enabled && e.name.as_str() == name {
                return Some((i, args));
            }
        }
        None
    }

    /// Precompute neural semantic vectors for all registered tools using `embed_fn`.
    pub fn embed_all_tools(&mut self, embed_fn: EmbedFn) {
        for e in &mut self.entries {
            if e.active && e.enabled && !e.has_embed {
                let mut vec = [0i8; 64];
                if embed_fn(e.triggers.as_str(), &mut vec) {
                    e.embed = vec;
                    e.has_embed = true;
                }
            }
        }
    }

    /// Fast hybrid semantic router: matches natural-language prompt against enabled dynamic tools
    /// using both keyword/bigram triggers AND neural cosine similarity (when embeddings are available).
    pub fn match_semantic(&self, prompt: &str) -> Option<(usize, u32)> {
        self.match_semantic_with_embed(prompt, None)
    }

    pub fn match_semantic_with_embed(
        &self,
        prompt: &str,
        query_embed: Option<&[i8; 64]>,
    ) -> Option<(usize, u32)> {
        let mut norm = TextBuf::<96>::new();
        normalize_into(prompt, &mut norm);
        let ns = norm.as_str();
        if ns.is_empty() {
            return None;
        }
        // Do not hijack creative writing prompts unless they explicitly ask to open/view an OS app.
        let explicit_open = ns.contains("打开")
            || ns.contains("拉开")
            || ns.contains("启动")
            || ns.contains("查看")
            || ns.contains("进入");
        let creative = ns.contains("写一篇")
            || ns.contains("写一个")
            || ns.contains("写首")
            || ns.contains("写段")
            || ns.contains("散文")
            || ns.contains("故事")
            || ns.contains("诗歌")
            || ns.contains("古诗")
            || ns.contains("翻译成");
        if creative && !explicit_open {
            return None;
        }
        let mut best: Option<(usize, u32)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if !e.active || !e.enabled {
                continue;
            }
            let mut score = 0u32;
            if ns.contains(e.name.as_str()) {
                score += 60;
            }
            for kw in e.triggers.as_str().split('|') {
                let kw = kw.trim();
                if !kw.is_empty() && ns.contains(kw) {
                    score += 35 + (kw.chars().count() as u32).min(6) * 5;
                }
            }
            if let Some(qe) = query_embed {
                if e.has_embed {
                    let cos = cosine_i8_pct(qe, &e.embed);
                    if cos >= 72 {
                        score += 50 + (cos - 72) as u32;
                    }
                }
            }
            if score >= 45 {
                if best.map_or(true, |(_, bs)| score > bs) {
                    best = Some((i, score));
                }
            }
        }
        best
    }
}

// ---------------------------------------------------------------------------
// Agent Loop: Observe -> Cache -> Route/Infer -> Act -> Observe -> Judge Done
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionVerdict {
    Done,
    NeedApproval,
    Cancelled,
    MaxSteps,
    EmptyInput,
}

#[derive(Clone, Copy, Debug)]
pub struct TurnReport {
    pub steps: u8,
    pub cache_tier: CacheTier,
    pub tools_invoked: u8,
    pub verdict: CompletionVerdict,
    pub hit_rate_pct: u32,
    pub active_tools: u8,
    pub last_tool: TextBuf<32>,
}

impl TurnReport {
    pub const fn empty() -> Self {
        Self {
            steps: 0,
            cache_tier: CacheTier::Miss,
            tools_invoked: 0,
            verdict: CompletionVerdict::EmptyInput,
            hit_rate_pct: 0,
            active_tools: 0,
            last_tool: TextBuf::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// Structured Semantic Decomposition & Strict-128B Sentence Relay
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SemanticDomain {
    General = 0,
    Hardware = 1,
    Network = 2,
    Tasks = 3,
    Files = 4,
    Apps = 5,
    Recycle = 6,
    Settings = 7,
    Terminal = 8,
    Workbench = 9,
}

impl SemanticDomain {
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticAction {
    Query,
    Open,
    Mutate,
    Generate,
}

#[derive(Clone, Copy)]
pub struct IntentFrame {
    pub domain: SemanticDomain,
    pub action: SemanticAction,
    pub confidence_pct: u8,
    pub clauses: [TextBuf<96>; 4],
    pub clause_count: usize,
}

impl IntentFrame {
    pub const fn empty() -> Self {
        Self {
            domain: SemanticDomain::General,
            action: SemanticAction::Query,
            confidence_pct: 0,
            clauses: [TextBuf::new(); 4],
            clause_count: 0,
        }
    }
}

/// Split an arbitrarily long UTF-8 input into bounded `<= 96B` clauses at natural
/// sentence/clause boundaries (`。！？.!?;；，,\n`) so the underlying 128B engine
/// NEVER needs buffer widening.
pub fn split_clauses(text: &str, out: &mut [TextBuf<96>; 4]) -> usize {
    let mut rest = text.trim();
    let mut count = 0usize;
    while !rest.is_empty() && count < out.len() {
        if rest.len() <= 96 {
            out[count].set(rest);
            count += 1;
            break;
        }
        let mut cut = 0usize;
        let mut last_punct = 0usize;
        for (idx, ch) in rest.char_indices() {
            let next = idx + ch.len_utf8();
            if next > 96 {
                break;
            }
            cut = next;
            if matches!(ch, '。' | '！' | '？' | '.' | '!' | '?' | ';' | '；' | '\n' | '，' | ',') {
                last_punct = next;
            }
        }
        let take = if last_punct >= 24 { last_punct } else { cut.max(1) };
        out[count].set(rest[..take].trim());
        count += 1;
        rest = rest[take..].trim_start();
    }
    count
}

/// Split an engine output chunk at the last complete sentence boundary into
/// `(flushed_complete_sentences, carry_tail)` for clean sentence-level relay-out.
pub fn relay_sentence_split(text: &str) -> (&str, &str) {
    let trimmed = text.trim_end();
    let mut last_end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '.' | '!' | '?' | '\n') {
            last_end = idx + ch.len_utf8();
        }
    }
    if last_end == 0 {
        ("", trimmed)
    } else {
        (&trimmed[..last_end], trimmed[last_end..].trim_start())
    }
}

/// Weighted multi-signal structured semantic decomposition (`< 5 us`, zero heap).
/// Produces `(domain, action, confidence_pct, <=96B clauses)` so the Harness can:
/// 1. Lazy-load ONLY the required domain/tool on demand (zero eager boot work)
/// 2. Enforce strict `<= 128B` engine input bounds via sentence-boundary clauses
pub fn decompose_intent(prompt: &str) -> IntentFrame {
    let mut f = IntentFrame::empty();
    let s = prompt.trim();
    if s.is_empty() {
        return f;
    }
    f.clause_count = split_clauses(s, &mut f.clauses);

    let mut norm = TextBuf::<128>::new();
    normalize_into(s, &mut norm);
    let ns = norm.as_str();

    let is_open = ns.contains("打开")
        || ns.contains("拉开")
        || ns.contains("启动")
        || ns.contains("进入")
        || ns.contains("切到")
        || ns.contains("开启");
    let is_mutate = ns.contains("清空")
        || ns.contains("清理")
        || ns.contains("删除")
        || ns.contains("创建")
        || ns.contains("新建")
        || ns.contains("切换")
        || ns.contains("批准")
        || ns.contains("取消")
        || ns.contains("审批");
    let is_gen = ns.contains("写一")
        || ns.contains("写首")
        || ns.contains("写段")
        || ns.contains("写个")
        || ns.contains("散文")
        || ns.contains("故事")
        || ns.contains("诗歌")
        || ns.contains("古诗")
        || ns.contains("翻译");

    f.action = if is_open {
        SemanticAction::Open
    } else if is_mutate {
        SemanticAction::Mutate
    } else if is_gen {
        SemanticAction::Generate
    } else {
        SemanticAction::Query
    };

    // Weighted domain scoring (eliminates single-keyword false collisions like "网络配置" vs "性能配置").
    const RULES: [(SemanticDomain, &[(&str, u16)]); 9] = [
        (SemanticDomain::Network, &[
            ("网络", 60), ("网卡", 60), ("联网", 55), ("wifi", 60), ("ip", 50), ("上网", 55), ("宽带", 50), ("代理", 45),
        ]),
        (SemanticDomain::Tasks, &[
            ("任务管理器", 80), ("任务", 55), ("进程", 55), ("后台", 50), ("进行中", 45), ("正在运行", 50), ("运行中", 45), ("审批", 55), ("tasks", 60),
        ]),
        (SemanticDomain::Files, &[
            ("资源管理器", 80), ("本地文件", 70), ("工作区文件", 70), ("文件", 55), ("目录", 50), ("文件夹", 60), ("文档", 45), ("files", 55),
        ]),
        (SemanticDomain::Recycle, &[
            ("回收站", 85), ("垃圾桶", 85), ("废纸篓", 80), ("清空回收", 90), ("trash", 70),
        ]),
        (SemanticDomain::Apps, &[
            ("应用中心", 85), ("应用包", 75), ("已安装", 60), ("软件", 50), ("应用", 45), ("便签", 60), ("alpha", 65), ("beta", 65), ("apps", 60),
        ]),
        (SemanticDomain::Settings, &[
            ("系统设置", 85), ("输入法", 75), ("拼音", 65), ("中英文", 65), ("快捷键", 65), ("设置", 50), ("偏好", 50), ("settings", 65),
        ]),
        (SemanticDomain::Terminal, &[
            ("终端", 80), ("命令行", 80), ("控制台", 75), ("shell", 70), ("cmd", 65),
        ]),
        (SemanticDomain::Workbench, &[
            ("工作台", 80), ("对话窗口", 70), ("新对话", 70),
        ]),
        (SemanticDomain::Hardware, &[
            ("我的电脑", 85), ("性能配置", 80), ("硬件", 70), ("电脑配置", 80), ("系统配置", 70),
            ("cpu", 65), ("处理器", 65), ("内存", 65), ("磁盘", 65), ("硬盘", 65), ("空间", 50), ("剩余", 45), ("性能", 50), ("配置", 25), ("电脑", 25),
        ]),
    ];

    if f.action == SemanticAction::Generate {
        f.domain = SemanticDomain::General;
        f.confidence_pct = 95;
        return f;
    }

    let mut best_domain = SemanticDomain::General;
    let mut best_score = 0u16;
    for &(dom, kws) in &RULES {
        let mut sc = 0u16;
        for &(kw, w) in kws {
            if ns.contains(kw) {
                sc = sc.saturating_add(w);
            }
        }
        if sc > best_score {
            best_score = sc;
            best_domain = dom;
        }
    }
    if best_score >= 45 {
        f.domain = best_domain;
        f.confidence_pct = (best_score.min(100)) as u8;
    } else {
        f.domain = SemanticDomain::General;
        f.confidence_pct = 90;
    }
    f
}

/// Returns true when a mid-length prose response visibly cuts off mid-sentence
/// without terminal punctuation (never triggers when `TextBuf<512>` is already near capacity).
pub fn is_visibly_truncated(response: &str) -> bool {
    // Strip trailing whitespace and non-BMP emojis (e.g. `😊`) before checking punctuation.
    let r = response.trim_end_matches(|c: char| {
        c.is_whitespace() || (c as u32) >= 0x1_F000 || (0x2600..=0x27BF).contains(&(c as u32))
    });
    if r.len() < 48 || r.len() >= 460 {
        return false;
    }
    match r.chars().last() {
        Some(
            '。' | '！' | '？' | '.' | '!' | '?' | '”' | '’' | '」' | '』'
            | '）' | ')' | '…' | '—' | '`' | ';' | '；' | ']' | '}' | '"' | '\'' | '~' | '～',
        ) => false,
        Some(_) => true,
        None => false,
    }
}

/// Semantic completion judge: verifies whether `response` cleanly satisfies `goal`
/// without dangling tool tags, mid-sentence truncation, or empty content.
pub fn judge_semantic_completion(goal: &str, response: &str, has_tool_call: bool) -> CompletionVerdict {
    if goal.trim().is_empty() {
        return CompletionVerdict::EmptyInput;
    }
    if has_tool_call {
        return CompletionVerdict::MaxSteps; // caller will continue loop before hitting max_steps
    }
    let r = response.trim();
    if r.is_empty() {
        return CompletionVerdict::MaxSteps;
    }
    if r.contains("[NEED_APPROVAL]") {
        return CompletionVerdict::NeedApproval;
    }
    if is_visibly_truncated(r) {
        return CompletionVerdict::MaxSteps;
    }
    CompletionVerdict::Done
}

pub enum InferenceEnd {
    Eos,
    StreamedOnly,
    Limit,
    Cancelled,
    Unknown,
}

/// Stop a looping decoder after three identical, substantial UTF-8 spans.
pub fn repeating_tail(text: &str) -> bool {
    let n = text.len();
    (18..=(n / 3).min(192)).any(|width| {
        let start = n - 3 * width;
        if !text.is_char_boundary(start) || !text.is_char_boundary(n - width) {
            return false;
        }
        let tail = &text[n - width..];
        tail.chars().any(char::is_alphanumeric)
            && text.as_bytes()[start..n - width] == text.as_bytes()[start + width..]
    })
}

pub struct AgentHarness<const MEM_CAP: usize, const MAX_TOOLS: usize> {
    pub memory: MemoryCache<MEM_CAP>,
    pub tools: ToolRegistry<MAX_TOOLS>,
    pub max_steps: u8,
    embedder: Option<EmbedFn>,
    // In the desktop, only the UI command parser can authorize a tool.
    text_tools: bool,
}

impl<const MEM_CAP: usize, const MAX_TOOLS: usize> AgentHarness<MEM_CAP, MAX_TOOLS> {
    pub const fn new() -> Self {
        Self {
            memory: MemoryCache::new(),
            tools: ToolRegistry::new(),
            max_steps: 4,
            embedder: None,
            text_tools: true,
        }
    }

    /// A single number or punctuation mark can change an interactive question.
    pub const fn interactive() -> Self {
        let mut h = Self::new();
        h.memory.exact_only = true;
        h.text_tools = false;
        h
    }

    /// Execute an already authorized action. Neither look up nor cache replies:
    /// even identical requests must read current state and repeat side effects.
    pub fn execute_selected(&mut self, name: &str, args: &str, out: &mut TextBuf<512>) -> ToolOutcome {
        out.clear();
        let Some(idx) = self.tools.entries.iter().position(|e| e.active && e.enabled && e.name.as_str()==name) else {
            out.set("所需工具不可用，未执行。");
            return ToolOutcome::Failed;
        };
        self.invoke_tool(idx, args, out, &mut TurnReport::empty(), &mut false)
    }

    /// Attach a neural embedding function (e.g. Qwen3-4B 2560->64-dim table lookup) and
    /// immediately vectorize all currently registered dynamic tools.
    pub fn set_embedder(&mut self, embed_fn: EmbedFn) {
        self.embedder = Some(embed_fn);
        self.tools.embed_all_tools(embed_fn);
    }

    pub fn clear_memory(&mut self) {
        self.memory.clear();
    }

    /// Execute one full Agent Harness turn:
    /// 1. Compute 64-dim neural semantic vector (if embedder attached, < 0.1 ms).
    /// 2. Check 2-tier `MemoryCache` (L1 exact / L2 neural+SimHash semantic).
    /// 3. Run `Observe -> Act -> Judge` loop up to `max_steps` with self-correction on tool failure.
    pub fn run_turn(
        &mut self,
        user_prompt: &str,
        out: &mut TextBuf<512>,
        mut infer: impl FnMut(&str, &mut TextBuf<512>) -> bool,
    ) -> TurnReport {
        self.run_engine_turn(user_prompt, out, |q, dst| {
            if infer(q, dst) { InferenceEnd::Unknown } else { InferenceEnd::Cancelled }
        })
    }

    pub fn run_engine_turn(
        &mut self,
        user_prompt: &str,
        out: &mut TextBuf<512>,
        mut infer: impl FnMut(&str, &mut TextBuf<512>) -> InferenceEnd,
    ) -> TurnReport {
        out.clear();
        let trimmed = user_prompt.trim();
        let mut report = TurnReport::empty();
        report.active_tools = self.tools.active_count() as u8;
        if trimmed.is_empty() {
            report.hit_rate_pct = self.memory.stats().hit_rate_pct();
            return report;
        }

        let mut q_embed_buf = [0i8; 64];
        let q_embed = if let Some(ef) = self.embedder {
            if ef(trimmed, &mut q_embed_buf) {
                Some(&q_embed_buf)
            } else {
                None
            }
        } else {
            None
        };

        // Step 0: O(1) L1 / L2 neural+SimHash semantic memory cache lookup.
        let mut cached = TextBuf::<512>::new();
        let tier = self.memory.lookup_with_embed(trimmed, q_embed, &mut cached);
        report.cache_tier = tier;
        if tier != CacheTier::Miss {
            out.set(cached.as_str());
            report.steps = 1;
            report.verdict = CompletionVerdict::Done;
            report.hit_rate_pct = self.memory.stats().hit_rate_pct();
            return report;
        }

        // Step 1..max_steps: Observe -> Route/Infer -> Tool Act -> Observe -> Judge.
        let mut current_input = TextBuf::<128>::new();
        current_input.set(trimmed);
        let mut accumulated = TextBuf::<512>::new();
        let mut saw_volatile = false;

        for step in 1..=self.max_steps {
            report.steps = step;

            // 1a. Check explicit `[TOOL:...]` or strong hybrid semantic tool intent directly.
            let direct_tool = if !self.text_tools { None } else { self
                .tools
                .parse_explicit_call(current_input.as_str())
                .map(|(idx, args)| (idx, args, true))
                .or_else(|| {
                    if step == 1 {
                        self.tools
                            .match_semantic_with_embed(current_input.as_str(), q_embed)
                            .map(|(idx, _)| (idx, current_input.as_str(), false))
                    } else {
                        None
                    }
                }) };

            if let Some((idx, args, _explicit)) = direct_tool {
                let mut tool_out = TextBuf::<512>::new();
                let outcome = self.invoke_tool(idx, args, &mut tool_out, &mut report, &mut saw_volatile);
                match outcome {
                    ToolOutcome::Completed => {
                        out.set(tool_out.as_str());
                        self.memory.store_with_embed(trimmed, out.as_str(), saw_volatile, q_embed);
                        report.verdict = CompletionVerdict::Done;
                        report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                        return report;
                    }
                    ToolOutcome::NeedsApproval => {
                        out.set(tool_out.as_str());
                        report.verdict = CompletionVerdict::NeedApproval;
                        report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                        return report;
                    }
                    ToolOutcome::Observation | ToolOutcome::Failed => {
                        // Self-correction / observation feedback into next loop step.
                        let mut next_in = TextBuf::<128>::new();
                        if outcome == ToolOutcome::Failed {
                            let _ = write!(next_in, "工具失败:{} 请简短说明", tool_out.as_str());
                        } else {
                            let _ = write!(next_in, "结果:{} 请简短总结", tool_out.as_str());
                        }
                        current_input = next_in;
                        continue;
                    }
                }
            }

            // 1b. Invoke bare-metal inference engine.
            let mut model_out = TextBuf::<512>::new();
            let end = infer(current_input.as_str(), &mut model_out);
            if matches!(end, InferenceEnd::StreamedOnly) {
                // Full text is already displayed. Never cache a clipped prefix.
                report.verdict = CompletionVerdict::Done;
                report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                return report;
            }
            // Rolling continuation belongs to the engine. Never retry, dispatch
            // a partial tool call or cache an answer after exhausting its budget.
            if matches!(end, InferenceEnd::Limit) || (matches!(end, InferenceEnd::Eos) && model_out.is_empty()) {
                out.set(model_out.as_str());
                report.verdict = CompletionVerdict::MaxSteps;
                report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                return report;
            }
            if matches!(end, InferenceEnd::Cancelled) {
                if !accumulated.is_empty() {
                    out.set(accumulated.as_str());
                }
                report.verdict = CompletionVerdict::Cancelled;
                report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                return report;
            }

            // 1c. Observe model output: did the model request a dynamic tool?
            if let Some((idx, args)) = self.text_tools.then(|| self.tools.parse_explicit_call(model_out.as_str())).flatten() {
                let mut tool_out = TextBuf::<512>::new();
                let outcome = self.invoke_tool(idx, args, &mut tool_out, &mut report, &mut saw_volatile);
                match outcome {
                    ToolOutcome::Completed => {
                        out.set(tool_out.as_str());
                        self.memory.store_with_embed(trimmed, out.as_str(), saw_volatile, q_embed);
                        report.verdict = CompletionVerdict::Done;
                        report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                        return report;
                    }
                    ToolOutcome::NeedsApproval => {
                        out.set(tool_out.as_str());
                        report.verdict = CompletionVerdict::NeedApproval;
                        report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                        return report;
                    }
                    ToolOutcome::Observation | ToolOutcome::Failed => {
                        let mut next_in = TextBuf::<128>::new();
                        let _ = write!(next_in, "工具反馈:{} 给出结论", tool_out.as_str());
                        current_input = next_in;
                        continue;
                    }
                }
            }

            // 1d. Semantic completion judge: trust exact engine EOS when reported;
            // only fall back to truncation detection when engine did NOT reach EOS.
            let verdict = if matches!(end, InferenceEnd::Eos) {
                CompletionVerdict::Done
            } else {
                judge_semantic_completion(trimmed, model_out.as_str(), false)
            };
            if verdict == CompletionVerdict::Done {
                if accumulated.is_empty() {
                    out.set(model_out.as_str());
                } else {
                    accumulated.push_str(model_out.as_str());
                    out.set(accumulated.as_str());
                }
                self.memory.store_with_embed(trimmed, out.as_str(), saw_volatile, q_embed);
                report.verdict = CompletionVerdict::Done;
                report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                return report;
            }
            if verdict == CompletionVerdict::NeedApproval {
                out.set(model_out.as_str());
                report.verdict = CompletionVerdict::NeedApproval;
                report.hit_rate_pct = self.memory.stats().hit_rate_pct();
                return report;
            }
            // Output was visibly truncated mid-sentence -> accumulate and loop to continue!
            if !model_out.is_empty() {
                accumulated.push_str(model_out.as_str());
                if step < self.max_steps {
                    let s = model_out.as_str();
                    let mut start = s.len().saturating_sub(36);
                    while start < s.len() && !s.is_char_boundary(start) {
                        start += 1;
                    }
                    let mut next_in = TextBuf::<128>::new();
                    let (_, tail) = relay_sentence_split(model_out.as_str());
                    let carry = if !tail.is_empty() { tail } else { model_out.as_str() };
                    let mut start = carry.len().saturating_sub(42);
                    while start < carry.len() && !carry.is_char_boundary(start) {
                        start += 1;
                    }
                    let _ = write!(next_in, "接着续写完不要重复:{}", &carry[start..]);
                    current_input = next_in;
                }
            }
        }

        if !accumulated.is_empty() {
            out.set(accumulated.as_str());
            self.memory.store_with_embed(trimmed, out.as_str(), saw_volatile, q_embed);
            report.verdict = CompletionVerdict::Done;
            report.hit_rate_pct = self.memory.stats().hit_rate_pct();
            return report;
        }
        report.verdict = CompletionVerdict::MaxSteps;
        report.hit_rate_pct = self.memory.stats().hit_rate_pct();
        report
    }

    fn invoke_tool(
        &mut self,
        idx: usize,
        args: &str,
        out: &mut TextBuf<512>,
        report: &mut TurnReport,
        saw_volatile: &mut bool,
    ) -> ToolOutcome {
        let entry = &mut self.tools.entries[idx];
        entry.invocations += 1;
        report.tools_invoked += 1;
        report.last_tool.set(entry.name.as_str());
        let requires_approval = entry.requires_approval;
        let volatile_read = entry.volatile_read;
        let mutates_state = entry.mutates_state;
        let handler = entry.handler;
        if volatile_read {
            *saw_volatile = true;
        }
        if requires_approval {
            let _ = write!(out, "[需审批] 工具 {} 涉及系统修改，请选中任务后按 Ctrl+A 审批。", report.last_tool.as_str());
            return ToolOutcome::NeedsApproval;
        }
        let outcome = if let Some(f) = handler {
            f(args, out)
        } else {
            ToolOutcome::Failed
        };
        if mutates_state {
            self.memory.bump_state_epoch();
        }
        outcome
    }
}
