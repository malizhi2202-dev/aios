//! Paged mixed-precision KV cache (supporting up to 128K+ context) and
//! FlashAttention-2 online-softmax + FlashDecoding Split-K CPU engine.
//!
//! Key properties:
//! - Supports all 11 [`Precision`] formats independently for Keys and Values via [`KvStorage`].
//! - Head-major paged layout (`[kv_head][token_in_page][encoded_head]`) keeps each 64-token
//!   tile contiguous in L1/L2 cache and shares K/V loads + dequantization across all GQA query heads.
//! - Zero `O(seq_len)` score buffer (constant stack workspace per tile).
//! - Automatic FlashDecoding Split-K parallelism over `Pool` for long contexts (4K–128K).

use crate::host::cpu::Pool;
use crate::mixed::{decode_slice, dot_encoded, encode_slice};
use crate::precision::{KvStorage, Precision};

pub const DEFAULT_PAGE_TOKENS: usize = 64;

#[derive(Clone)]
struct KvPage {
    /// Layout: `[kv_head][token_in_page][k_head_bytes]`
    k: Vec<u8>,
    /// Layout: `[kv_head][token_in_page][v_head_bytes]`
    v: Vec<u8>,
}

impl KvPage {
    fn new(num_kv_heads: usize, page_tokens: usize, k_head_bytes: usize, v_head_bytes: usize) -> Self {
        Self {
            k: vec![0u8; num_kv_heads * page_tokens * k_head_bytes],
            v: vec![0u8; num_kv_heads * page_tokens * v_head_bytes],
        }
    }
}

/// Paged, lazily-allocated mixed-precision KV cache for arbitrary transformer dimensions and context lengths.
#[derive(Clone)]
pub struct PagedKvCache {
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    storage: KvStorage,
    page_tokens: usize,
    k_head_bytes: usize,
    v_head_bytes: usize,
    layers: Vec<Vec<KvPage>>,
    len: usize,
}

impl PagedKvCache {
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        storage: KvStorage,
    ) -> Self {
        Self::with_page_size(num_layers, num_kv_heads, head_dim, storage, DEFAULT_PAGE_TOKENS)
    }

    pub fn with_page_size(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        storage: KvStorage,
        page_tokens: usize,
    ) -> Self {
        assert!(head_dim > 0 && head_dim % 32 == 0, "head_dim must be a multiple of 32");
        assert!(page_tokens > 0 && page_tokens <= 256);
        let groups = head_dim / 32;
        let k_head_bytes = groups * storage.key.group_bytes();
        let v_head_bytes = groups * storage.value.group_bytes();
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            layers.push(Vec::new());
        }
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            storage,
            page_tokens,
            k_head_bytes,
            v_head_bytes,
            layers,
            len: 0,
        }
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
    pub fn storage(&self) -> KvStorage {
        self.storage
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline]
    pub fn num_kv_heads(&self) -> usize {
        self.num_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn page_tokens(&self) -> usize {
        self.page_tokens
    }

    /// Logical bytes per token across all layers.
    pub fn bytes_per_token(&self) -> usize {
        self.storage
            .bytes_per_token_for(self.num_layers, self.num_kv_heads * self.head_dim)
    }

    /// Actual allocated heap bytes for KV pages currently resident.
    pub fn allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|pages| pages.iter().map(|p| p.k.len() + p.v.len()).sum::<usize>())
            .sum()
    }

    /// Pre-allocate pages for `capacity_tokens` across all layers.
    pub fn reserve_tokens(&mut self, capacity_tokens: usize) {
        let need_pages = capacity_tokens.div_ceil(self.page_tokens);
        for layer in &mut self.layers {
            while layer.len() < need_pages {
                layer.push(KvPage::new(
                    self.num_kv_heads,
                    self.page_tokens,
                    self.k_head_bytes,
                    self.v_head_bytes,
                ));
            }
        }
    }

    /// Reset logical sequence length to 0 while keeping allocated pages for reuse.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Truncate logical sequence length (used for O(1) speculative decoding rollback).
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    /// Snapshot the first `prefix_len` tokens into a compact prefix cache.
    pub fn snapshot_prefix(&self, prefix_len: usize) -> Self {
        assert!(prefix_len <= self.len);
        let keep_pages = prefix_len.div_ceil(self.page_tokens);
        let layers = self
            .layers
            .iter()
            .map(|l| l[..keep_pages.min(l.len())].to_vec())
            .collect();
        Self {
            num_layers: self.num_layers,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            storage: self.storage,
            page_tokens: self.page_tokens,
            k_head_bytes: self.k_head_bytes,
            v_head_bytes: self.v_head_bytes,
            layers,
            len: prefix_len,
        }
    }

    /// Restore a previously snapshotted prefix into `self` with zero heap allocation on reuse.
    pub fn restore_prefix(&mut self, snap: &Self) {
        assert_eq!(self.num_layers, snap.num_layers);
        for (dst_layer, src_layer) in self.layers.iter_mut().zip(&snap.layers) {
            for (pi, sp) in src_layer.iter().enumerate() {
                if pi < dst_layer.len() {
                    dst_layer[pi].k.copy_from_slice(&sp.k);
                    dst_layer[pi].v.copy_from_slice(&sp.v);
                } else {
                    dst_layer.push(sp.clone());
                }
            }
        }
        self.len = snap.len;
    }

    /// Write one token's K and V vectors (each `num_kv_heads * head_dim` floats) at `pos` for `layer`.
    /// Updates `self.len = self.len.max(pos + 1)`.
    pub fn write(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) {
        let kv_dim = self.num_kv_heads * self.head_dim;
        debug_assert_eq!(k.len(), kv_dim);
        debug_assert_eq!(v.len(), kv_dim);
        let page_idx = pos / self.page_tokens;
        let offset_in_page = pos % self.page_tokens;
        let pages = &mut self.layers[layer];
        while pages.len() <= page_idx {
            pages.push(KvPage::new(
                self.num_kv_heads,
                self.page_tokens,
                self.k_head_bytes,
                self.v_head_bytes,
            ));
        }
        let page = &mut pages[page_idx];
        let k_head_stride = self.page_tokens * self.k_head_bytes;
        let v_head_stride = self.page_tokens * self.v_head_bytes;
        for h in 0..self.num_kv_heads {
            let k_src = &k[h * self.head_dim..(h + 1) * self.head_dim];
            let v_src = &v[h * self.head_dim..(h + 1) * self.head_dim];
            let k_off = h * k_head_stride + offset_in_page * self.k_head_bytes;
            let v_off = h * v_head_stride + offset_in_page * self.v_head_bytes;
            encode_slice(
                self.storage.key,
                k_src,
                &mut page.k[k_off..k_off + self.k_head_bytes],
            );
            encode_slice(
                self.storage.value,
                v_src,
                &mut page.v[v_off..v_off + self.v_head_bytes],
            );
        }
        if pos + 1 > self.len {
            self.len = pos + 1;
        }
    }

    /// FlashAttention-2 online-softmax attention for a single query token at `layer`,
    /// attending over `0..seq_len` cached KV positions.
    ///
    /// - `q`: `[num_q_heads * head_dim]`
    /// - `out`: `[num_q_heads * head_dim]`
    /// - `pool`: optional resident thread pool for parallel head / FlashDecoding Split-K execution.
    pub fn attend(
        &self,
        layer: usize,
        seq_len: usize,
        num_q_heads: usize,
        q: &[f32],
        out: &mut [f32],
        pool: Option<&mut Pool>,
    ) {
        assert!(seq_len > 0 && seq_len <= self.len);
        assert_eq!(num_q_heads % self.num_kv_heads, 0);
        assert_eq!(q.len(), num_q_heads * self.head_dim);
        assert_eq!(out.len(), num_q_heads * self.head_dim);

        let gqa = num_q_heads / self.num_kv_heads;
        let inv_sqrt_d = 1.0 / (self.head_dim as f32).sqrt();
        let num_pages = seq_len.div_ceil(self.page_tokens);
        let pages = &self.layers[layer];

        let nthreads = pool.as_ref().map_or(1, |p| p.threads());
        // Use FlashDecoding Split-K when context is long enough that splitting pages keeps all cores busy.
        let use_split_k = nthreads > 1 && num_pages >= 16;

        if !use_split_k {
            if let Some(pool) = pool {
                let out_ptr = out.as_mut_ptr() as usize;
                let max_t = self.num_kv_heads.min(nthreads);
                pool.scope(max_t, |tid, nt| {
                    for kh in (tid..self.num_kv_heads).step_by(nt) {
                        let q_base = kh * gqa * self.head_dim;
                        let out_slice = unsafe {
                            core::slice::from_raw_parts_mut(
                                (out_ptr as *mut f32).add(q_base),
                                gqa * self.head_dim,
                            )
                        };
                        self.attend_kv_head_range(
                            pages,
                            kh,
                            0,
                            num_pages,
                            seq_len,
                            gqa,
                            inv_sqrt_d,
                            &q[q_base..q_base + gqa * self.head_dim],
                            out_slice,
                        );
                    }
                });
            } else {
                for kh in 0..self.num_kv_heads {
                    let q_base = kh * gqa * self.head_dim;
                    self.attend_kv_head_range(
                        pages,
                        kh,
                        0,
                        num_pages,
                        seq_len,
                        gqa,
                        inv_sqrt_d,
                        &q[q_base..q_base + gqa * self.head_dim],
                        &mut out[q_base..q_base + gqa * self.head_dim],
                    );
                }
            }
            return;
        }

        // FlashDecoding Split-K: split pages across `splits` partitions per KV head.
        let pool = pool.unwrap();
        let target_tasks = (nthreads * 2).max(self.num_kv_heads);
        let splits = target_tasks
            .div_ceil(self.num_kv_heads)
            .clamp(2, num_pages.min(32));
        let total_tasks = self.num_kv_heads * splits;
        let hd = self.head_dim;

        // Partial states: [kh * splits + s] -> (m[gqa], l[gqa], acc[gqa * hd])
        let mut partial_m = vec![f32::NEG_INFINITY; total_tasks * gqa];
        let mut partial_l = vec![0.0f32; total_tasks * gqa];
        let mut partial_acc = vec![0.0f32; total_tasks * gqa * hd];

        let pm_ptr = partial_m.as_mut_ptr() as usize;
        let pl_ptr = partial_l.as_mut_ptr() as usize;
        let pa_ptr = partial_acc.as_mut_ptr() as usize;

        pool.scope(nthreads.min(total_tasks), |tid, nt| {
            for task in (tid..total_tasks).step_by(nt) {
                let kh = task / splits;
                let s = task % splits;
                let p_lo = s * num_pages / splits;
                let p_hi = (s + 1) * num_pages / splits;
                if p_lo >= p_hi {
                    continue;
                }
                let q_base = kh * gqa * hd;
                let m_slice = unsafe {
                    core::slice::from_raw_parts_mut((pm_ptr as *mut f32).add(task * gqa), gqa)
                };
                let l_slice = unsafe {
                    core::slice::from_raw_parts_mut((pl_ptr as *mut f32).add(task * gqa), gqa)
                };
                let acc_slice = unsafe {
                    core::slice::from_raw_parts_mut(
                        (pa_ptr as *mut f32).add(task * gqa * hd),
                        gqa * hd,
                    )
                };
                self.attend_kv_head_partial(
                    pages,
                    kh,
                    p_lo,
                    p_hi,
                    seq_len,
                    gqa,
                    inv_sqrt_d,
                    &q[q_base..q_base + gqa * hd],
                    m_slice,
                    l_slice,
                    acc_slice,
                );
            }
        });

        // Exact Log-Sum-Exp reduction across splits for each query head.
        for kh in 0..self.num_kv_heads {
            for g in 0..gqa {
                let qh = kh * gqa + g;
                let mut m_max = f32::NEG_INFINITY;
                for s in 0..splits {
                    let m = partial_m[(kh * splits + s) * gqa + g];
                    if m > m_max {
                        m_max = m;
                    }
                }
                let out_h = &mut out[qh * hd..(qh + 1) * hd];
                out_h.fill(0.0);
                let mut l_sum = 0.0f32;
                for s in 0..splits {
                    let task = kh * splits + s;
                    let l = partial_l[task * gqa + g];
                    if l == 0.0 {
                        continue;
                    }
                    let w = (partial_m[task * gqa + g] - m_max).exp();
                    l_sum += l * w;
                    let src = &partial_acc[(task * gqa + g) * hd..(task * gqa + g + 1) * hd];
                    for d in 0..hd {
                        out_h[d] += src[d] * w;
                    }
                }
                let inv_l = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                for v in out_h.iter_mut() {
                    *v *= inv_l;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_kv_head_range(
        &self,
        pages: &[KvPage],
        kh: usize,
        p_lo: usize,
        p_hi: usize,
        seq_len: usize,
        gqa: usize,
        inv_sqrt_d: f32,
        q_group: &[f32],
        out_group: &mut [f32],
    ) {
        let hd = self.head_dim;
        let mut m_stack = [f32::NEG_INFINITY; 16];
        let mut l_stack = [0.0f32; 16];
        let mut m_heap;
        let mut l_heap;
        let (m, l): (&mut [f32], &mut [f32]) = if gqa <= 16 {
            (&mut m_stack[..gqa], &mut l_stack[..gqa])
        } else {
            m_heap = vec![f32::NEG_INFINITY; gqa];
            l_heap = vec![0.0f32; gqa];
            (&mut m_heap[..], &mut l_heap[..])
        };
        out_group.fill(0.0);
        self.attend_kv_head_partial(
            pages, kh, p_lo, p_hi, seq_len, gqa, inv_sqrt_d, q_group, m, l, out_group,
        );
        for g in 0..gqa {
            let inv_l = if l[g] > 0.0 { 1.0 / l[g] } else { 0.0 };
            for d in 0..hd {
                out_group[g * hd + d] *= inv_l;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_kv_head_partial(
        &self,
        pages: &[KvPage],
        kh: usize,
        p_lo: usize,
        p_hi: usize,
        seq_len: usize,
        gqa: usize,
        inv_sqrt_d: f32,
        q_group: &[f32],
        m: &mut [f32],
        l: &mut [f32],
        acc: &mut [f32],
    ) {
        let hd = self.head_dim;
        let pt = self.page_tokens;
        let k_stride = pt * self.k_head_bytes;
        let v_stride = pt * self.v_head_bytes;
        let k_prec: Precision = self.storage.key;
        let v_prec: Precision = self.storage.value;

        let mut scores_stack = [0.0f32; 16 * 64];
        let mut scores_heap;
        let scores: &mut [f32] = if gqa * pt <= scores_stack.len() {
            &mut scores_stack[..gqa * pt]
        } else {
            scores_heap = vec![0.0f32; gqa * pt];
            &mut scores_heap[..]
        };
        let mut v_stack = [0.0f32; 256];
        let mut v_heap;
        let v_dec: &mut [f32] = if hd <= v_stack.len() {
            &mut v_stack[..hd]
        } else {
            v_heap = vec![0.0f32; hd];
            &mut v_heap[..]
        };

        for p_idx in p_lo..p_hi {
            let page = &pages[p_idx];
            let base_tok = p_idx * pt;
            let count = (seq_len - base_tok).min(pt);
            let k_head_base = kh * k_stride;
            let v_head_base = kh * v_stride;

            // Phase 1: Q·K^T for this page — decode each K ONCE and dot against all `gqa` query heads!
            #[cfg(target_feature = "avx512f")]
            let fp16_k_fast = k_prec == Precision::Fp16 && hd % 16 == 0;
            #[cfg(not(target_feature = "avx512f"))]
            let fp16_k_fast = false;
            if fp16_k_fast {
                #[cfg(target_feature = "avx512f")]
                for t in 0..count {
                    let k_off = k_head_base + t * self.k_head_bytes;
                    let k_raw = &page.k[k_off..k_off + self.k_head_bytes];
                    let mut g = 0usize;
                    while g + 4 <= gqa {
                        let d4 = unsafe {
                            fp16_dot4_avx512(
                                k_raw,
                                &q_group[g * hd..(g + 1) * hd],
                                &q_group[(g + 1) * hd..(g + 2) * hd],
                                &q_group[(g + 2) * hd..(g + 3) * hd],
                                &q_group[(g + 3) * hd..(g + 4) * hd],
                            )
                        };
                        scores[g * pt + t] = d4[0] * inv_sqrt_d;
                        scores[(g + 1) * pt + t] = d4[1] * inv_sqrt_d;
                        scores[(g + 2) * pt + t] = d4[2] * inv_sqrt_d;
                        scores[(g + 3) * pt + t] = d4[3] * inv_sqrt_d;
                        g += 4;
                    }
                    while g < gqa {
                        scores[g * pt + t] =
                            unsafe { fp16_dot1_avx512(k_raw, &q_group[g * hd..(g + 1) * hd]) }
                                * inv_sqrt_d;
                        g += 1;
                    }
                }
            } else {
                for t in 0..count {
                    let k_off = k_head_base + t * self.k_head_bytes;
                    let k_enc = &page.k[k_off..k_off + self.k_head_bytes];
                    if gqa == 1 {
                        scores[t] = dot_encoded(k_prec, k_enc, &q_group[..hd]) * inv_sqrt_d;
                    } else {
                        decode_slice(k_prec, k_enc, v_dec);
                        let mut g = 0usize;
                        while g + 4 <= gqa {
                            let d4 = dot4_f32(
                                v_dec,
                                &q_group[g * hd..(g + 1) * hd],
                                &q_group[(g + 1) * hd..(g + 2) * hd],
                                &q_group[(g + 2) * hd..(g + 3) * hd],
                                &q_group[(g + 3) * hd..(g + 4) * hd],
                            );
                            scores[g * pt + t] = d4[0] * inv_sqrt_d;
                            scores[(g + 1) * pt + t] = d4[1] * inv_sqrt_d;
                            scores[(g + 2) * pt + t] = d4[2] * inv_sqrt_d;
                            scores[(g + 3) * pt + t] = d4[3] * inv_sqrt_d;
                            g += 4;
                        }
                        while g < gqa {
                            scores[g * pt + t] =
                                dot_f32(v_dec, &q_group[g * hd..(g + 1) * hd]) * inv_sqrt_d;
                            g += 1;
                        }
                    }
                }
            }

            // Phase 2: Online softmax rescale per query head in the GQA group.
            for g in 0..gqa {
                let s_row = &mut scores[g * pt..g * pt + count];
                let mut tile_max = f32::NEG_INFINITY;
                for &s in s_row.iter() {
                    if s > tile_max {
                        tile_max = s;
                    }
                }
                let m_new = m[g].max(tile_max);
                let alpha = if m[g].is_finite() {
                    (m[g] - m_new).exp()
                } else {
                    0.0
                };
                if alpha != 1.0 {
                    l[g] *= alpha;
                    let acc_g = &mut acc[g * hd..(g + 1) * hd];
                    for v in acc_g.iter_mut() {
                        *v *= alpha;
                    }
                }
                let mut tile_l = 0.0f32;
                for s in s_row.iter_mut() {
                    let w = (*s - m_new).exp();
                    *s = w;
                    tile_l += w;
                }
                m[g] = m_new;
                l[g] += tile_l;
            }

            // Phase 3: Decode each V vector ONCE and accumulate into all `gqa` query heads in 4-way fused SIMD.
            #[cfg(target_feature = "avx512f")]
            let fp16_v_fast = v_prec == Precision::Fp16 && hd % 16 == 0;
            #[cfg(not(target_feature = "avx512f"))]
            let fp16_v_fast = false;
            if fp16_v_fast {
                #[cfg(target_feature = "avx512f")]
                for t in 0..count {
                    let v_off = v_head_base + t * self.v_head_bytes;
                    let v_raw = &page.v[v_off..v_off + self.v_head_bytes];
                    let mut g = 0usize;
                    while g + 4 <= gqa {
                        let w0 = scores[g * pt + t];
                        let w1 = scores[(g + 1) * pt + t];
                        let w2 = scores[(g + 2) * pt + t];
                        let w3 = scores[(g + 3) * pt + t];
                        if w0 != 0.0 || w1 != 0.0 || w2 != 0.0 || w3 != 0.0 {
                            let base = g * hd;
                            let (a0, rest) = acc[base..base + 4 * hd].split_at_mut(hd);
                            let (a1, rest) = rest.split_at_mut(hd);
                            let (a2, a3) = rest.split_at_mut(hd);
                            unsafe { fp16_axpy4_avx512(w0, w1, w2, w3, v_raw, a0, a1, a2, a3) };
                        }
                        g += 4;
                    }
                    while g < gqa {
                        let w = scores[g * pt + t];
                        if w != 0.0 {
                            let acc_g = &mut acc[g * hd..(g + 1) * hd];
                            unsafe { fp16_axpy1_avx512(w, v_raw, acc_g) };
                        }
                        g += 1;
                    }
                }
            } else {
                for t in 0..count {
                    let v_off = v_head_base + t * self.v_head_bytes;
                    decode_slice(v_prec, &page.v[v_off..v_off + self.v_head_bytes], v_dec);
                    let mut g = 0usize;
                    while g + 4 <= gqa {
                        let w0 = scores[g * pt + t];
                        let w1 = scores[(g + 1) * pt + t];
                        let w2 = scores[(g + 2) * pt + t];
                        let w3 = scores[(g + 3) * pt + t];
                        if w0 != 0.0 || w1 != 0.0 || w2 != 0.0 || w3 != 0.0 {
                            let base = g * hd;
                            let (a0, rest) = acc[base..base + 4 * hd].split_at_mut(hd);
                            let (a1, rest) = rest.split_at_mut(hd);
                            let (a2, a3) = rest.split_at_mut(hd);
                            axpy4_f32(w0, w1, w2, w3, v_dec, a0, a1, a2, a3);
                        }
                        g += 4;
                    }
                    while g < gqa {
                        let w = scores[g * pt + t];
                        if w != 0.0 {
                            let acc_g = &mut acc[g * hd..(g + 1) * hd];
                            axpy_f32(w, v_dec, acc_g);
                        }
                        g += 1;
                    }
                }
            }
        }
    }
}

#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn fp16_dot4_avx512(
    k_fp16: &[u8],
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
) -> [f32; 4] {
    use core::arch::x86_64::*;
    unsafe {
        let mut s0 = _mm512_setzero_ps();
        let mut s1 = _mm512_setzero_ps();
        let mut s2 = _mm512_setzero_ps();
        let mut s3 = _mm512_setzero_ps();
        let hd = q0.len();
        let kp = k_fp16.as_ptr();
        let mut i = 0usize;
        while i < hd {
            let vk = _mm512_cvtph_ps(_mm256_loadu_si256(kp.add(i * 2).cast()));
            s0 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(q0.as_ptr().add(i)), s0);
            s1 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(q1.as_ptr().add(i)), s1);
            s2 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(q2.as_ptr().add(i)), s2);
            s3 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(q3.as_ptr().add(i)), s3);
            i += 16;
        }
        [
            _mm512_reduce_add_ps(s0),
            _mm512_reduce_add_ps(s1),
            _mm512_reduce_add_ps(s2),
            _mm512_reduce_add_ps(s3),
        ]
    }
}

#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn fp16_dot1_avx512(k_fp16: &[u8], q0: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let mut s0 = _mm512_setzero_ps();
        let hd = q0.len();
        let kp = k_fp16.as_ptr();
        let mut i = 0usize;
        while i < hd {
            let vk = _mm512_cvtph_ps(_mm256_loadu_si256(kp.add(i * 2).cast()));
            s0 = _mm512_fmadd_ps(vk, _mm512_loadu_ps(q0.as_ptr().add(i)), s0);
            i += 16;
        }
        _mm512_reduce_add_ps(s0)
    }
}

#[cfg(target_feature = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fp16_axpy4_avx512(
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    v_fp16: &[u8],
    a0: &mut [f32],
    a1: &mut [f32],
    a2: &mut [f32],
    a3: &mut [f32],
) {
    use core::arch::x86_64::*;
    unsafe {
        let vw0 = _mm512_set1_ps(w0);
        let vw1 = _mm512_set1_ps(w1);
        let vw2 = _mm512_set1_ps(w2);
        let vw3 = _mm512_set1_ps(w3);
        let hd = a0.len();
        let vp = v_fp16.as_ptr();
        let mut i = 0usize;
        while i < hd {
            let vv = _mm512_cvtph_ps(_mm256_loadu_si256(vp.add(i * 2).cast()));
            let p0 = a0.as_mut_ptr().add(i);
            let p1 = a1.as_mut_ptr().add(i);
            let p2 = a2.as_mut_ptr().add(i);
            let p3 = a3.as_mut_ptr().add(i);
            _mm512_storeu_ps(p0, _mm512_fmadd_ps(vw0, vv, _mm512_loadu_ps(p0)));
            _mm512_storeu_ps(p1, _mm512_fmadd_ps(vw1, vv, _mm512_loadu_ps(p1)));
            _mm512_storeu_ps(p2, _mm512_fmadd_ps(vw2, vv, _mm512_loadu_ps(p2)));
            _mm512_storeu_ps(p3, _mm512_fmadd_ps(vw3, vv, _mm512_loadu_ps(p3)));
            i += 16;
        }
    }
}

#[cfg(target_feature = "avx512f")]
#[inline]
unsafe fn fp16_axpy1_avx512(w: f32, v_fp16: &[u8], a: &mut [f32]) {
    use core::arch::x86_64::*;
    unsafe {
        let vw = _mm512_set1_ps(w);
        let hd = a.len();
        let vp = v_fp16.as_ptr();
        let mut i = 0usize;
        while i < hd {
            let vv = _mm512_cvtph_ps(_mm256_loadu_si256(vp.add(i * 2).cast()));
            let p = a.as_mut_ptr().add(i);
            _mm512_storeu_ps(p, _mm512_fmadd_ps(vw, vv, _mm512_loadu_ps(p)));
            i += 16;
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn hsum256_kv(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    unsafe {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let sh = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, sh);
        let sh = _mm_movehl_ps(sh, s);
        _mm_cvtss_f32(_mm_add_ss(s, sh))
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 16 <= n {
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i))));
            acc1 = _mm256_add_ps(
                acc1,
                _mm256_mul_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8))),
            );
            i += 16;
        }
        let mut s = hsum256_kv(_mm256_add_ps(acc0, acc1));
        while i < n {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        return s;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// 4-way fused GQA dot product: loads each 8 floats of `k` ONCE and dots against 4 query heads simultaneously!
#[inline]
fn dot4_f32(k: &[f32], q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32]) -> [f32; 4] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let n = k.len();
        let kp = k.as_ptr();
        let p0 = q0.as_ptr();
        let p1 = q1.as_ptr();
        let p2 = q2.as_ptr();
        let p3 = q3.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let kv = _mm256_loadu_ps(kp.add(i));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(kv, _mm256_loadu_ps(p0.add(i))));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(kv, _mm256_loadu_ps(p1.add(i))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(kv, _mm256_loadu_ps(p2.add(i))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(kv, _mm256_loadu_ps(p3.add(i))));
            i += 8;
        }
        let mut out = [hsum256_kv(a0), hsum256_kv(a1), hsum256_kv(a2), hsum256_kv(a3)];
        while i < n {
            let kv = *kp.add(i);
            out[0] += kv * *p0.add(i);
            out[1] += kv * *p1.add(i);
            out[2] += kv * *p2.add(i);
            out[3] += kv * *p3.add(i);
            i += 1;
        }
        return out;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    [
        dot_f32(k, q0),
        dot_f32(k, q1),
        dot_f32(k, q2),
        dot_f32(k, q3),
    ]
}

/// 4-way fused GQA AXPY: loads each 8 floats of `v` ONCE and updates 4 head accumulators simultaneously!
#[allow(clippy::too_many_arguments)]
#[inline]
fn axpy4_f32(
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    v: &[f32],
    y0: &mut [f32],
    y1: &mut [f32],
    y2: &mut [f32],
    y3: &mut [f32],
) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let vw0 = _mm256_set1_ps(w0);
        let vw1 = _mm256_set1_ps(w1);
        let vw2 = _mm256_set1_ps(w2);
        let vw3 = _mm256_set1_ps(w3);
        let n = v.len();
        let vp = v.as_ptr();
        let p0 = y0.as_mut_ptr();
        let p1 = y1.as_mut_ptr();
        let p2 = y2.as_mut_ptr();
        let p3 = y3.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let vv = _mm256_loadu_ps(vp.add(i));
            _mm256_storeu_ps(p0.add(i), _mm256_add_ps(_mm256_loadu_ps(p0.add(i)), _mm256_mul_ps(vw0, vv)));
            _mm256_storeu_ps(p1.add(i), _mm256_add_ps(_mm256_loadu_ps(p1.add(i)), _mm256_mul_ps(vw1, vv)));
            _mm256_storeu_ps(p2.add(i), _mm256_add_ps(_mm256_loadu_ps(p2.add(i)), _mm256_mul_ps(vw2, vv)));
            _mm256_storeu_ps(p3.add(i), _mm256_add_ps(_mm256_loadu_ps(p3.add(i)), _mm256_mul_ps(vw3, vv)));
            i += 8;
        }
        while i < n {
            let vv = *vp.add(i);
            *p0.add(i) += w0 * vv;
            *p1.add(i) += w1 * vv;
            *p2.add(i) += w2 * vv;
            *p3.add(i) += w3 * vv;
            i += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        axpy_f32(w0, v, y0);
        axpy_f32(w1, v, y1);
        axpy_f32(w2, v, y2);
        axpy_f32(w3, v, y3);
    }
}

#[inline]
fn axpy_f32(alpha: f32, x: &[f32], y: &mut [f32]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        use core::arch::x86_64::*;
        let va = _mm256_set1_ps(alpha);
        let n = y.len();
        let mut i = 0usize;
        let xp = x.as_ptr();
        let yp = y.as_mut_ptr();
        while i + 8 <= n {
            let yv = _mm256_loadu_ps(yp.add(i));
            let xv = _mm256_loadu_ps(xp.add(i));
            _mm256_storeu_ps(yp.add(i), _mm256_add_ps(yv, _mm256_mul_ps(va, xv)));
            i += 8;
        }
        while i < n {
            *yp.add(i) += alpha * *xp.add(i);
            i += 1;
        }
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    for i in 0..y.len() {
        y[i] += alpha * x[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(seed: &mut u32, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((*seed >> 16) as i16 as f32) / 16384.0
            })
            .collect()
    }

    fn reference_attention(
        q: &[f32],
        ks: &[Vec<f32>],
        vs: &[Vec<f32>],
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let gqa = num_q_heads / num_kv_heads;
        let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; num_q_heads * head_dim];
        for qh in 0..num_q_heads {
            let kh = qh / gqa;
            let qv = &q[qh * head_dim..(qh + 1) * head_dim];
            let mut scores = Vec::with_capacity(ks.len());
            let mut max_s = f32::NEG_INFINITY;
            for k in ks {
                let kv = &k[kh * head_dim..(kh + 1) * head_dim];
                let s: f32 = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * inv_sqrt_d;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let oh = &mut out[qh * head_dim..(qh + 1) * head_dim];
            for (t, &w) in scores.iter().enumerate() {
                let p = w / sum;
                let vv = &vs[t][kh * head_dim..(kh + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += p * vv[d];
                }
            }
        }
        out
    }

    #[test]
    fn flash_attention_split_k_matches_reference_fp32_and_quantized_kv() {
        let mut seed = 999u32;
        let num_q_heads = 8;
        let num_kv_heads = 2;
        let head_dim = 64;
        let seq_len = 1200; // > 16 pages so Split-K is exercised!

        let q = rand_vec(&mut seed, num_q_heads * head_dim);
        let mut ks = Vec::with_capacity(seq_len);
        let mut vs = Vec::with_capacity(seq_len);
        for _ in 0..seq_len {
            ks.push(rand_vec(&mut seed, num_kv_heads * head_dim));
            vs.push(rand_vec(&mut seed, num_kv_heads * head_dim));
        }
        let ref_out = reference_attention(&q, &ks, &vs, num_q_heads, num_kv_heads, head_dim);
        let mut pool = Pool::new(4).unwrap();

        for (storage, tol) in [
            (KvStorage::Fp32, 1e-5f32),
            (KvStorage::Fp16, 2e-3),
            (KvStorage::Bf16, 1e-2),
            (KvStorage::Int8, 1e-2),
            (KvStorage::Fp8, 4e-2),
            (KvStorage::Int4, 1.5e-1),
            (KvStorage::Fp4, 2e-1),
            (
                KvStorage {
                    key: Precision::Fp8,
                    value: Precision::Int4,
                },
                1.5e-1,
            ),
        ] {
            let mut kv = PagedKvCache::new(1, num_kv_heads, head_dim, storage);
            for t in 0..seq_len {
                kv.write(0, t, &ks[t], &vs[t]);
            }
            let mut out_1t = vec![0.0f32; num_q_heads * head_dim];
            let mut out_mt = vec![0.0f32; num_q_heads * head_dim];
            kv.attend(0, seq_len, num_q_heads, &q, &mut out_1t, None);
            kv.attend(0, seq_len, num_q_heads, &q, &mut out_mt, Some(&mut pool));

            // Single-thread and Split-K multi-thread must agree closely.
            let max_split_diff = out_1t
                .iter()
                .zip(out_mt.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_split_diff < 1e-5,
                "{:?}: split-K diff {max_split_diff}",
                storage
            );

            // Both must match reference within precision tolerance.
            let max_err = out_mt
                .iter()
                .zip(ref_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= tol,
                "{:?}: max_err={max_err} > tol={tol}",
                storage
            );
        }
    }

    #[test]
    fn paged_kv_supports_128k_context_and_matches_bytes_accounting() {
        // Test 131,072 tokens (128K) on 1 layer, 2 KV heads, head_dim=64 in Int4 KV:
        // 131072 * 2 * (64/32) * 20 * 2 = 20 MB — easily fits in RAM and runs in milliseconds!
        let seq_len = 131_072usize;
        let mut kv = PagedKvCache::new(1, 2, 64, KvStorage::Int4);
        let k = [0.25f32; 128];
        let v = [-0.5f32; 128];
        kv.reserve_tokens(seq_len);
        assert_eq!(kv.allocated_bytes(), seq_len * kv.bytes_per_token());
        // Write first, middle, and 128K-th token
        kv.write(0, 0, &k, &v);
        kv.write(0, 65_536, &k, &v);
        kv.write(0, seq_len - 1, &k, &v);
        assert_eq!(kv.len(), seq_len);

        let q = [0.25f32; 256]; // 4 Q heads (GQA 2:1)
        let mut out = vec![0.0f32; 256];
        let mut pool = Pool::new(4).unwrap();
        kv.attend(0, seq_len, 4, &q, &mut out, Some(&mut pool));
        assert!(out.iter().all(|x| x.is_finite()));
    }
}
