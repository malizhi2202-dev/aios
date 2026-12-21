//! Architecture-agnostic GGUF Transformer inference engine supporting:
//! - Any GGUF v2/v3 model (Llama, Qwen2, Qwen3, Qwen3MoE, Mistral, Mixtral, Gemma, Phi3, DeepSeek2, etc.)
//! - Dense SwiGLU FFN and Sparse Mixture-of-Experts (MoE) with top-k routing & shared experts
//! - Zero-copy native GGML weights OR dynamic transcoding to any of the 11 [`Precision`] formats
//! - 128K+ context via [`PagedKvCache`] + FlashAttention-2 / FlashDecoding Split-K on [`Pool`]

use crate::host::aios_fmt::{AiosFile, AIOS_MAGIC};
use crate::host::cpu::Pool;
use crate::host::gguf::{dequantize_row, dot_ggml_row, GgmlType, GgufFile, ModelConfig};
use crate::host::kvcache::PagedKvCache;
use crate::host::onnx::OnnxFile;
use crate::host::safetensors::{config_from_hf_json, decode_safe_row, SafeDtype, SafetensorsFile};
use crate::host::transposed::{self, Transposed};
use crate::mixed::{decode_slice, dot_encoded, encode_slice};
use crate::precision::{KvStorage, Precision};
use crate::Activation;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
use std::path::Path;

/// Model container formats supported natively by [`GenericModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFormat {
    Gguf,
    Safetensors,
    Onnx,
    AiosNative,
}

type Handle = *mut c_void;
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: Handle,
        attrs: Handle,
        protect: u32,
        hi: u32,
        lo: u32,
        name: *const u16,
    ) -> Handle;
    fn MapViewOfFile(mapping: Handle, access: u32, hi: u32, lo: u32, len: usize) -> *mut u8;
    fn CloseHandle(handle: Handle) -> i32;
    fn UnmapViewOfFile(base: *const u8) -> i32;
}

struct MmapBacking {
    _file: File,
    mapping: Handle,
    base: *const u8,
    len: usize,
}

unsafe impl Send for MmapBacking {}
unsafe impl Sync for MmapBacking {}

impl MmapBacking {
    fn open(path: &Path) -> Result<Self, String> {
        let file = File::options()
            .read(true)
            .share_mode(1) // FILE_SHARE_READ
            .open(path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("metadata {}: {e}", path.display()))?
            .len() as usize;
        if len == 0 {
            return Err("empty GGUF file".into());
        }
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                core::ptr::null_mut(),
                0x02, // PAGE_READONLY
                0,
                0,
                core::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err("CreateFileMappingW failed".into());
        }
        let base = unsafe { MapViewOfFile(mapping, 0x04, 0, 0, len) }; // FILE_MAP_READ
        if base.is_null() {
            unsafe {
                CloseHandle(mapping);
            }
            return Err("MapViewOfFile failed".into());
        }
        Ok(Self {
            _file: file,
            mapping,
            base,
            len,
        })
    }

    fn as_bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.base, self.len) }
    }
}

impl Drop for MmapBacking {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.base);
            CloseHandle(self.mapping);
        }
    }
}

enum ModelBacking {
    Owned(Vec<u8>),
    Mapped(MmapBacking),
    Shards(Vec<MmapBacking>),
}

impl ModelBacking {
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(m) => m.as_bytes(),
            Self::Shards(s) => s.first().map_or(&[], MmapBacking::as_bytes),
        }
    }

    fn shard_bytes(&self, shard: usize) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mapped(m) => m.as_bytes(),
            Self::Shards(s) => s[shard].as_bytes(),
        }
    }
}

/// Matrix weight storage: zero-copy GGML, zero-copy Safetensors, zero-copy AIOS 11-precision,
/// or transcoded owned 11-precision buffer.
enum WeightMatrix {
    Ggml {
        ty: GgmlType,
        offset: usize,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    SafeBorrowed {
        shard: usize,
        dtype: SafeDtype,
        offset: usize,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    MixedBorrowed {
        precision: Precision,
        offset: usize,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    Mixed {
        precision: Precision,
        data: Vec<u8>,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    },
    Transposed {
        mat: Transposed,
        rows: usize,
        cols: usize,
    },
}

enum EmbeddingTable {
    Ggml {
        ty: GgmlType,
        offset: usize,
        row_bytes: usize,
    },
    SafeBorrowed {
        shard: usize,
        dtype: SafeDtype,
        offset: usize,
        row_bytes: usize,
    },
    MixedBorrowed {
        precision: Precision,
        offset: usize,
        row_bytes: usize,
    },
    MixedOwned {
        precision: Precision,
        data: Vec<u8>,
        row_bytes: usize,
    },
}

impl EmbeddingTable {
    fn decode_row(&self, backing: &ModelBacking, token_id: usize, dst: &mut [f32]) -> Result<(), String> {
        match self {
            Self::Ggml { ty, offset, row_bytes } => {
                let b = backing.as_bytes();
                let row = &b[*offset + token_id * *row_bytes..*offset + (token_id + 1) * *row_bytes];
                dequantize_row(*ty, row, dst)
            }
            Self::SafeBorrowed { shard, dtype, offset, row_bytes } => {
                let b = backing.shard_bytes(*shard);
                let row = &b[*offset + token_id * *row_bytes..*offset + (token_id + 1) * *row_bytes];
                decode_safe_row(*dtype, row, dst)
            }
            Self::MixedBorrowed { precision, offset, row_bytes } => {
                let b = backing.as_bytes();
                let row = &b[*offset + token_id * *row_bytes..*offset + (token_id + 1) * *row_bytes];
                decode_slice(*precision, row, dst);
                Ok(())
            }
            Self::MixedOwned { precision, data, row_bytes } => {
                let row = &data[token_id * *row_bytes..(token_id + 1) * *row_bytes];
                decode_slice(*precision, row, dst);
                Ok(())
            }
        }
    }
}

impl WeightMatrix {
    fn from_ggml_slice(
        ty: GgmlType,
        file_bytes: &[u8],
        offset: usize,
        rows: usize,
        cols: usize,
        override_prec: Option<Precision>,
    ) -> Result<Self, String> {
        let row_bytes = ty.row_bytes(cols);
        let total = row_bytes * rows;
        if offset + total > file_bytes.len() {
            return Err(format!(
                "weight slice out of bounds: {offset}+{total} > {}",
                file_bytes.len()
            ));
        }
        if let Some(p) = override_prec {
            if cols % 32 == 0 {
                let mixed_rb = (cols / 32) * p.group_bytes();
                let mut data = vec![0u8; rows * mixed_rb];
                let mut tmp = vec![0.0f32; cols];
                for r in 0..rows {
                    let src = &file_bytes[offset + r * row_bytes..offset + (r + 1) * row_bytes];
                    dequantize_row(ty, src, &mut tmp)?;
                    encode_slice(p, &tmp, &mut data[r * mixed_rb..(r + 1) * mixed_rb]);
                }
                return Ok(Self::Mixed {
                    precision: p,
                    data,
                    rows,
                    cols,
                    row_bytes: mixed_rb,
                });
            }
        }
        Ok(Self::Ggml {
            ty,
            offset,
            rows,
            cols,
            row_bytes,
        })
    }

    fn from_tensor(
        gguf: &GgufFile,
        file_bytes: &[u8],
        name: &str,
        override_prec: Option<Precision>,
    ) -> Result<Self, String> {
        let info = gguf
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        if info.dims.len() < 2 {
            return Err(format!("tensor '{name}' expected >=2 dims, got {:?}", info.dims));
        }
        let cols = info.dims[0] as usize;
        let rows = info.dims[1] as usize;
        let offset = gguf.data_offset + info.offset as usize;
        Self::from_ggml_slice(info.ty, file_bytes, offset, rows, cols, override_prec)
    }

    fn from_f32_rows(rows: usize, cols: usize, values: &[f32], precision: Precision) -> Self {
        let p = if cols % 32 == 0 { precision } else { Precision::Fp32 };
        let rb = if cols % 32 == 0 {
            (cols / 32) * p.group_bytes()
        } else {
            cols * 4
        };
        let mut data = vec![0u8; rows * rb];
        if cols % 32 == 0 {
            for r in 0..rows {
                encode_slice(p, &values[r * cols..(r + 1) * cols], &mut data[r * rb..(r + 1) * rb]);
            }
        } else {
            for (i, &v) in values.iter().enumerate() {
                data[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        Self::Mixed {
            precision: p,
            data,
            rows,
            cols,
            row_bytes: rb,
        }
    }

    fn from_safe_slice(
        shard: usize,
        dtype: SafeDtype,
        shard_bytes: &[u8],
        offset: usize,
        rows: usize,
        cols: usize,
        override_prec: Option<Precision>,
    ) -> Result<Self, String> {
        let row_bytes = cols * dtype.elem_bytes();
        let total = row_bytes * rows;
        if offset + total > shard_bytes.len() {
            return Err(format!("safetensors slice out of bounds: {offset}+{total}"));
        }
        if let Some(p) = override_prec {
            if cols % 32 == 0 {
                let mixed_rb = (cols / 32) * p.group_bytes();
                let mut data = vec![0u8; rows * mixed_rb];
                let mut tmp = vec![0.0f32; cols];
                for r in 0..rows {
                    let src = &shard_bytes[offset + r * row_bytes..offset + (r + 1) * row_bytes];
                    decode_safe_row(dtype, src, &mut tmp)?;
                    encode_slice(p, &tmp, &mut data[r * mixed_rb..(r + 1) * mixed_rb]);
                }
                return Ok(Self::Mixed {
                    precision: p,
                    data,
                    rows,
                    cols,
                    row_bytes: mixed_rb,
                });
            }
        }
        Ok(Self::SafeBorrowed {
            shard,
            dtype,
            offset,
            rows,
            cols,
            row_bytes,
        })
    }

    fn rows(&self) -> usize {
        match self {
            Self::Ggml { rows, .. }
            | Self::SafeBorrowed { rows, .. }
            | Self::MixedBorrowed { rows, .. }
            | Self::Mixed { rows, .. }
            | Self::Transposed { rows, .. } => *rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Ggml { cols, .. }
            | Self::SafeBorrowed { cols, .. }
            | Self::MixedBorrowed { cols, .. }
            | Self::Mixed { cols, .. }
            | Self::Transposed { cols, .. } => *cols,
        }
    }

    fn as_transposed(&self) -> Option<&Transposed> {
        match self {
            Self::Transposed { mat, .. } => Some(mat),
            _ => None,
        }
    }

    /// Repack eligible Q4_K / Q6_K GGML matrices into 16-row AVX-512 VNNI / AVX2 transposed layout.
    fn repack_in_place(&mut self, backing: &ModelBacking, pool: &mut Pool) -> bool {
        if !transposed::supported() {
            return false;
        }
        let Self::Ggml {
            ty,
            offset,
            rows,
            cols,
            row_bytes,
        } = *self
        else {
            return false;
        };
        if rows % 16 != 0 || cols % 256 != 0 || cols > 9728 {
            return false;
        }
        let raw = &backing.as_bytes()[offset..offset + rows * row_bytes];
        let mat = match ty {
            GgmlType::Q4K => Transposed::from_q4(pool, raw, rows, cols),
            GgmlType::Q6K => Transposed::from_q6(pool, raw, rows, cols),
            _ => return false,
        };
        *self = Self::Transposed { mat, rows, cols };
        true
    }

    fn matvec(&self, backing: &ModelBacking, x: &[f32], y: &mut [f32], pool: &mut Pool) {
        if let Self::Transposed { mat, cols, .. } = self {
            let mut act = Box::new(zero_activation());
            act.quantize(&x[..*cols]);
            pool.run_transposed(mat, core::slice::from_ref(&*act), y);
            return;
        }
        let rows = self.rows();
        let cols = self.cols();
        debug_assert_eq!(x.len(), cols);
        debug_assert_eq!(y.len(), rows);
        let y_ptr = y.as_mut_ptr() as usize;
        let max_t = if rows < 64 { 1 } else { pool.threads() };
        match self {
            Self::Ggml {
                ty,
                offset,
                row_bytes,
                ..
            } => {
                let file_bytes = backing.as_bytes();
                let ty = *ty;
                let base = *offset;
                let rb = *row_bytes;
                pool.scope(max_t, |tid, nt| {
                    let lo = tid * rows / nt;
                    let hi = (tid + 1) * rows / nt;
                    for r in lo..hi {
                        let row = &file_bytes[base + r * rb..base + (r + 1) * rb];
                        let val = dot_ggml_row(ty, row, x).unwrap_or(0.0);
                        unsafe {
                            *(y_ptr as *mut f32).add(r) = val;
                        }
                    }
                });
            }
            Self::SafeBorrowed {
                shard,
                dtype,
                offset,
                row_bytes,
                ..
            } => {
                let shard_bytes = backing.shard_bytes(*shard);
                let dt = *dtype;
                let base = *offset;
                let rb = *row_bytes;
                pool.scope(max_t, |tid, nt| {
                    let lo = tid * rows / nt;
                    let hi = (tid + 1) * rows / nt;
                    let mut tmp = vec![0.0f32; cols];
                    for r in lo..hi {
                        let row = &shard_bytes[base + r * rb..base + (r + 1) * rb];
                        let val = if let Some(gt) = dt.to_ggml() {
                            dot_ggml_row(gt, row, x).unwrap_or(0.0)
                        } else {
                            let _ = decode_safe_row(dt, row, &mut tmp);
                            tmp.iter().zip(x).map(|(a, b)| a * b).sum()
                        };
                        unsafe {
                            *(y_ptr as *mut f32).add(r) = val;
                        }
                    }
                });
            }
            Self::MixedBorrowed {
                precision,
                offset,
                row_bytes,
                ..
            } => {
                let file_bytes = backing.as_bytes();
                let p = *precision;
                let base = *offset;
                let rb = *row_bytes;
                pool.scope(max_t, |tid, nt| {
                    let lo = tid * rows / nt;
                    let hi = (tid + 1) * rows / nt;
                    for r in lo..hi {
                        let row = &file_bytes[base + r * rb..base + (r + 1) * rb];
                        let val = dot_encoded(p, row, x);
                        unsafe {
                            *(y_ptr as *mut f32).add(r) = val;
                        }
                    }
                });
            }
            Self::Mixed {
                precision,
                data,
                row_bytes,
                ..
            } => {
                let p = *precision;
                let rb = *row_bytes;
                pool.scope(max_t, |tid, nt| {
                    let lo = tid * rows / nt;
                    let hi = (tid + 1) * rows / nt;
                    for r in lo..hi {
                        let row = &data[r * rb..(r + 1) * rb];
                        let val = dot_encoded(p, row, x);
                        unsafe {
                            *(y_ptr as *mut f32).add(r) = val;
                        }
                    }
                });
            }
            Self::Transposed { .. } => unreachable!(),
        }
    }

    fn matvec_batch(
        &self,
        backing: &ModelBacking,
        acts: Option<&[Activation]>,
        xs: &[f32],
        ys: &mut [f32],
        batch: usize,
        pool: &mut Pool,
    ) {
        if let (Self::Transposed { mat, .. }, Some(acts)) = (self, acts) {
            pool.run_transposed(mat, &acts[..batch], ys);
            return;
        }
        let rows = self.rows();
        let cols = self.cols();
        for b in 0..batch {
            self.matvec(
                backing,
                &xs[b * cols..(b + 1) * cols],
                &mut ys[b * rows..(b + 1) * rows],
                pool,
            );
        }
    }
}

#[inline]
fn zero_activation() -> Activation {
    unsafe { core::mem::zeroed() }
}

struct ExpertTriplet {
    gate: WeightMatrix,
    up: WeightMatrix,
    down: WeightMatrix,
}

enum FfnWeights {
    Dense(ExpertTriplet),
    Moe {
        router: WeightMatrix,
        experts: Vec<ExpertTriplet>,
        shared: Option<ExpertTriplet>,
    },
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: WeightMatrix,
    wk: WeightMatrix,
    wv: WeightMatrix,
    wo: WeightMatrix,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn: FfnWeights,
}

fn load_f32_vec(gguf: &GgufFile, file_bytes: &[u8], name: &str) -> Result<Vec<f32>, String> {
    let (info, slice) = gguf.tensor_slice(file_bytes, name)?;
    let n = info.num_elements();
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ty, slice, &mut out)?;
    Ok(out)
}

fn load_stacked_or_split_experts(
    gguf: &GgufFile,
    file_bytes: &[u8],
    layer: usize,
    expert_count: usize,
    override_prec: Option<Precision>,
) -> Result<Vec<ExpertTriplet>, String> {
    let gate_exps = format!("blk.{layer}.ffn_gate_exps.weight");
    if let Some(g_info) = gguf.tensors.get(&gate_exps) {
        let u_info = gguf
            .tensors
            .get(&format!("blk.{layer}.ffn_up_exps.weight"))
            .ok_or_else(|| format!("missing blk.{layer}.ffn_up_exps.weight"))?;
        let d_info = gguf
            .tensors
            .get(&format!("blk.{layer}.ffn_down_exps.weight"))
            .ok_or_else(|| format!("missing blk.{layer}.ffn_down_exps.weight"))?;
        let g_cols = g_info.dims[0] as usize;
        let g_rows = g_info.dims[1] as usize;
        let g_stride = g_info.ty.row_bytes(g_cols) * g_rows;
        let u_cols = u_info.dims[0] as usize;
        let u_rows = u_info.dims[1] as usize;
        let u_stride = u_info.ty.row_bytes(u_cols) * u_rows;
        let d_cols = d_info.dims[0] as usize;
        let d_rows = d_info.dims[1] as usize;
        let d_stride = d_info.ty.row_bytes(d_cols) * d_rows;

        let mut experts = Vec::with_capacity(expert_count);
        for e in 0..expert_count {
            let gate = WeightMatrix::from_ggml_slice(
                g_info.ty,
                file_bytes,
                gguf.data_offset + g_info.offset as usize + e * g_stride,
                g_rows,
                g_cols,
                override_prec,
            )?;
            let up = WeightMatrix::from_ggml_slice(
                u_info.ty,
                file_bytes,
                gguf.data_offset + u_info.offset as usize + e * u_stride,
                u_rows,
                u_cols,
                override_prec,
            )?;
            let down = WeightMatrix::from_ggml_slice(
                d_info.ty,
                file_bytes,
                gguf.data_offset + d_info.offset as usize + e * d_stride,
                d_rows,
                d_cols,
                override_prec,
            )?;
            experts.push(ExpertTriplet { gate, up, down });
        }
        return Ok(experts);
    }

    // Fallback: per-expert 2D tensors (`blk.{l}.ffn_gate.{e}.weight`)
    let mut experts = Vec::with_capacity(expert_count);
    for e in 0..expert_count {
        let gate = WeightMatrix::from_tensor(
            gguf,
            file_bytes,
            &format!("blk.{layer}.ffn_gate.{e}.weight"),
            override_prec,
        )?;
        let up = WeightMatrix::from_tensor(
            gguf,
            file_bytes,
            &format!("blk.{layer}.ffn_up.{e}.weight"),
            override_prec,
        )?;
        let down = WeightMatrix::from_tensor(
            gguf,
            file_bytes,
            &format!("blk.{layer}.ffn_down.{e}.weight"),
            override_prec,
        )?;
        experts.push(ExpertTriplet { gate, up, down });
    }
    Ok(experts)
}

#[inline]
fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    #[cfg(target_feature = "avx512f")]
    if x.len() >= 16 && x.len() % 16 == 0 {
        unsafe {
            use std::arch::x86_64::*;
            let mut acc = _mm512_setzero_ps();
            let mut i = 0;
            while i < x.len() {
                let v = _mm512_loadu_ps(x.as_ptr().add(i));
                acc = _mm512_fmadd_ps(v, v, acc);
                i += 16;
            }
            let inv = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(acc) / (x.len() as f32) + eps).sqrt());
            let mut i = 0;
            while i < x.len() {
                let v = _mm512_loadu_ps(x.as_ptr().add(i));
                let w = _mm512_loadu_ps(weight.as_ptr().add(i));
                _mm512_storeu_ps(out.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_mul_ps(v, inv), w));
                i += 16;
            }
            return;
        }
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    #[cfg(target_feature = "avx512f")]
    if x.len() >= 16 && x.len() % 16 == 0 {
        unsafe {
            use std::arch::x86_64::*;
            let mut acc = _mm512_setzero_ps();
            let mut i = 0;
            while i < x.len() {
                let v = _mm512_loadu_ps(x.as_ptr().add(i));
                acc = _mm512_fmadd_ps(v, v, acc);
                i += 16;
            }
            let inv = _mm512_set1_ps(1.0 / (_mm512_reduce_add_ps(acc) / (x.len() as f32) + eps).sqrt());
            let mut i = 0;
            while i < x.len() {
                let v = _mm512_loadu_ps(x.as_ptr().add(i));
                let w = _mm512_loadu_ps(weight.as_ptr().add(i));
                _mm512_storeu_ps(x.as_mut_ptr().add(i), _mm512_mul_ps(_mm512_mul_ps(v, inv), w));
                i += 16;
            }
            return;
        }
    }
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * weight[i];
    }
}

#[inline]
fn apply_rope(vec: &mut [f32], num_heads: usize, head_dim: usize, rope_dim: usize, pos: usize, base: f32, neox: bool) {
    let half = rope_dim / 2;
    let p = pos as f32;
    thread_local! {
        static ROPE_CACHE: std::cell::RefCell<(usize, u32, Vec<f32>, usize, Vec<f32>, Vec<f32>)> =
            const { std::cell::RefCell::new((0, 0, Vec::new(), usize::MAX, Vec::new(), Vec::new())) };
    }
    ROPE_CACHE.with(|cell| {
        let mut c = cell.borrow_mut();
        let base_bits = base.to_bits();
        if c.0 != rope_dim || c.1 != base_bits {
            c.0 = rope_dim;
            c.1 = base_bits;
            c.2.clear();
            c.2.extend((0..half).map(|i| base.powf(-2.0 * (i as f32) / (rope_dim as f32))));
            c.3 = usize::MAX;
            c.4.resize(half, 0.0);
            c.5.resize(half, 0.0);
        }
        if c.3 != pos {
            c.3 = pos;
            let (_, _, ref inv, _, ref mut sin_v, ref mut cos_v) = *c;
            for i in 0..half {
                let (s, cs) = (p * inv[i]).sin_cos();
                sin_v[i] = s;
                cos_v[i] = cs;
            }
        }
        let sin_v = &c.4;
        let cos_v = &c.5;
        for h in 0..num_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            if neox {
                for i in 0..half {
                    let s = sin_v[i];
                    let cs = cos_v[i];
                    let x0 = head[i];
                    let x1 = head[i + half];
                    head[i] = x0 * cs - x1 * s;
                    head[i + half] = x0 * s + x1 * cs;
                }
            } else {
                for i in 0..half {
                    let s = sin_v[i];
                    let cs = cos_v[i];
                    let x0 = head[2 * i];
                    let x1 = head[2 * i + 1];
                    head[2 * i] = x0 * cs - x1 * s;
                    head[2 * i + 1] = x0 * s + x1 * cs;
                }
            }
        }
    });
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

trait TensorSource {
    fn has(&self, names: &[&str]) -> bool;
    fn load_vec(&self, names: &[&str]) -> Result<Vec<f32>, String>;
    fn load_opt_vec(&self, names: &[&str]) -> Result<Option<Vec<f32>>, String> {
        if !self.has(names) {
            return Ok(None);
        }
        Ok(Some(self.load_vec(names)?))
    }
    fn load_matrix(&self, names: &[&str], override_prec: Option<Precision>) -> Result<WeightMatrix, String>;
    fn load_embedding(&self, names: &[&str], hidden_size: usize) -> Result<EmbeddingTable, String>;
    fn load_moe_experts(
        &self,
        layer: usize,
        expert_count: usize,
        override_prec: Option<Precision>,
    ) -> Result<Vec<ExpertTriplet>, String>;
}

struct GgufSource<'a> {
    gguf: &'a GgufFile,
    bytes: &'a [u8],
}

impl<'a> GgufSource<'a> {
    fn find<'b>(&self, names: &[&'b str]) -> Option<&'b str> {
        names.iter().copied().find(|n| self.gguf.tensors.contains_key(*n))
    }
}

impl TensorSource for GgufSource<'_> {
    fn has(&self, names: &[&str]) -> bool {
        self.find(names).is_some()
    }
    fn load_vec(&self, names: &[&str]) -> Result<Vec<f32>, String> {
        let name = self.find(names).ok_or_else(|| format!("missing tensor {:?}", names))?;
        load_f32_vec(self.gguf, self.bytes, name)
    }
    fn load_matrix(&self, names: &[&str], override_prec: Option<Precision>) -> Result<WeightMatrix, String> {
        let name = self.find(names).ok_or_else(|| format!("missing tensor {:?}", names))?;
        WeightMatrix::from_tensor(self.gguf, self.bytes, name, override_prec)
    }
    fn load_embedding(&self, names: &[&str], hidden_size: usize) -> Result<EmbeddingTable, String> {
        let name = self.find(names).ok_or_else(|| format!("missing tensor {:?}", names))?;
        let info = &self.gguf.tensors[name];
        Ok(EmbeddingTable::Ggml {
            ty: info.ty,
            offset: self.gguf.data_offset + info.offset as usize,
            row_bytes: info.ty.row_bytes(hidden_size),
        })
    }
    fn load_moe_experts(
        &self,
        layer: usize,
        expert_count: usize,
        override_prec: Option<Precision>,
    ) -> Result<Vec<ExpertTriplet>, String> {
        load_stacked_or_split_experts(self.gguf, self.bytes, layer, expert_count, override_prec)
    }
}

struct SafetensorsSource<'a> {
    shards: Vec<(SafetensorsFile, &'a [u8])>,
}

impl<'a> SafetensorsSource<'a> {
    fn find<'b>(&self, names: &[&'b str]) -> Option<(usize, &'b str)> {
        for &n in names {
            for (si, (sf, _)) in self.shards.iter().enumerate() {
                if sf.tensors.contains_key(n) {
                    return Some((si, n));
                }
            }
        }
        None
    }
}

impl TensorSource for SafetensorsSource<'_> {
    fn has(&self, names: &[&str]) -> bool {
        self.find(names).is_some()
    }
    fn load_vec(&self, names: &[&str]) -> Result<Vec<f32>, String> {
        let (si, name) = self.find(names).ok_or_else(|| format!("missing safetensors {:?}", names))?;
        let (sf, buf) = &self.shards[si];
        let (meta, slice) = sf.tensor_slice(buf, name)?;
        let n: usize = meta.shape.iter().product::<usize>().max(1);
        let mut out = vec![0.0f32; n];
        decode_safe_row(meta.dtype, slice, &mut out)?;
        Ok(out)
    }
    fn load_matrix(&self, names: &[&str], override_prec: Option<Precision>) -> Result<WeightMatrix, String> {
        let (si, name) = self.find(names).ok_or_else(|| format!("missing safetensors {:?}", names))?;
        let (sf, buf) = &self.shards[si];
        let meta = &sf.tensors[name];
        if meta.shape.len() < 2 {
            return Err(format!("safetensors '{name}' expected 2D shape, got {:?}", meta.shape));
        }
        let rows = meta.shape[0];
        let cols = meta.shape[1];
        WeightMatrix::from_safe_slice(
            si,
            meta.dtype,
            buf,
            sf.data_offset + meta.start,
            rows,
            cols,
            override_prec,
        )
    }
    fn load_embedding(&self, names: &[&str], hidden_size: usize) -> Result<EmbeddingTable, String> {
        let (si, name) = self.find(names).ok_or_else(|| format!("missing safetensors {:?}", names))?;
        let (sf, _) = &self.shards[si];
        let meta = &sf.tensors[name];
        Ok(EmbeddingTable::SafeBorrowed {
            shard: si,
            dtype: meta.dtype,
            offset: sf.data_offset + meta.start,
            row_bytes: hidden_size * meta.dtype.elem_bytes(),
        })
    }
    fn load_moe_experts(
        &self,
        layer: usize,
        expert_count: usize,
        override_prec: Option<Precision>,
    ) -> Result<Vec<ExpertTriplet>, String> {
        let mut experts = Vec::with_capacity(expert_count);
        for e in 0..expert_count {
            let g_hf = format!("model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
            let u_hf = format!("model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
            let d_hf = format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
            let g_gg = format!("blk.{layer}.ffn_gate.{e}.weight");
            let u_gg = format!("blk.{layer}.ffn_up.{e}.weight");
            let d_gg = format!("blk.{layer}.ffn_down.{e}.weight");
            experts.push(ExpertTriplet {
                gate: self.load_matrix(&[&g_hf, &g_gg], override_prec)?,
                up: self.load_matrix(&[&u_hf, &u_gg], override_prec)?,
                down: self.load_matrix(&[&d_hf, &d_gg], override_prec)?,
            });
        }
        Ok(experts)
    }
}

struct OnnxSource<'a> {
    onnx: &'a OnnxFile,
    bytes: &'a [u8],
    base_dir: Option<&'a Path>,
}

impl<'a> OnnxSource<'a> {
    fn find<'b>(&self, names: &[&'b str]) -> Option<&'b str> {
        names.iter().copied().find(|n| self.onnx.tensors.contains_key(*n))
    }
}

impl TensorSource for OnnxSource<'_> {
    fn has(&self, names: &[&str]) -> bool {
        self.find(names).is_some()
    }
    fn load_vec(&self, names: &[&str]) -> Result<Vec<f32>, String> {
        let name = self.find(names).ok_or_else(|| format!("missing ONNX tensor {:?}", names))?;
        self.onnx.tensors[name].decode_all(self.bytes, self.base_dir)
    }
    fn load_matrix(&self, names: &[&str], override_prec: Option<Precision>) -> Result<WeightMatrix, String> {
        let name = self.find(names).ok_or_else(|| format!("missing ONNX tensor {:?}", names))?;
        let t = &self.onnx.tensors[name];
        if t.dims.len() < 2 {
            return Err(format!("ONNX tensor '{name}' expected 2D dims, got {:?}", t.dims));
        }
        let rows = t.dims[0];
        let cols = t.dims[1];
        let vals = t.decode_all(self.bytes, self.base_dir)?;
        Ok(WeightMatrix::from_f32_rows(
            rows,
            cols,
            &vals,
            override_prec.unwrap_or(Precision::Fp32),
        ))
    }
    fn load_embedding(&self, names: &[&str], hidden_size: usize) -> Result<EmbeddingTable, String> {
        let name = self.find(names).ok_or_else(|| format!("missing ONNX tensor {:?}", names))?;
        let t = &self.onnx.tensors[name];
        let rows = t.dims[0];
        let vals = t.decode_all(self.bytes, self.base_dir)?;
        let rb = (hidden_size / 32) * Precision::Fp32.group_bytes();
        let mut data = vec![0u8; rows * rb];
        for r in 0..rows {
            encode_slice(
                Precision::Fp32,
                &vals[r * hidden_size..(r + 1) * hidden_size],
                &mut data[r * rb..(r + 1) * rb],
            );
        }
        Ok(EmbeddingTable::MixedOwned {
            precision: Precision::Fp32,
            data,
            row_bytes: rb,
        })
    }
    fn load_moe_experts(
        &self,
        layer: usize,
        expert_count: usize,
        override_prec: Option<Precision>,
    ) -> Result<Vec<ExpertTriplet>, String> {
        let mut experts = Vec::with_capacity(expert_count);
        for e in 0..expert_count {
            let g_hf = format!("model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
            let u_hf = format!("model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
            let d_hf = format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
            let g_gg = format!("blk.{layer}.ffn_gate.{e}.weight");
            let u_gg = format!("blk.{layer}.ffn_up.{e}.weight");
            let d_gg = format!("blk.{layer}.ffn_down.{e}.weight");
            experts.push(ExpertTriplet {
                gate: self.load_matrix(&[&g_hf, &g_gg], override_prec)?,
                up: self.load_matrix(&[&u_hf, &u_gg], override_prec)?,
                down: self.load_matrix(&[&d_hf, &d_gg], override_prec)?,
            });
        }
        Ok(experts)
    }
}

struct AiosSource<'a> {
    aios: &'a AiosFile,
    bytes: &'a [u8],
}

impl<'a> AiosSource<'a> {
    fn find<'b>(&self, names: &[&'b str]) -> Option<&'b str> {
        names.iter().copied().find(|n| self.aios.tensors.contains_key(*n))
    }
}

impl TensorSource for AiosSource<'_> {
    fn has(&self, names: &[&str]) -> bool {
        self.find(names).is_some()
    }
    fn load_vec(&self, names: &[&str]) -> Result<Vec<f32>, String> {
        let name = self.find(names).ok_or_else(|| format!("missing AIOS tensor {:?}", names))?;
        let (m, slice) = self.aios.tensor_slice(self.bytes, name)?;
        let n: usize = m.shape.iter().product::<usize>().max(1);
        let mut out = vec![0.0f32; n];
        if n % 32 == 0 {
            decode_slice(m.precision, slice, &mut out);
        } else {
            for (i, d) in out.iter_mut().enumerate() {
                *d = f32::from_le_bytes([slice[4 * i], slice[4 * i + 1], slice[4 * i + 2], slice[4 * i + 3]]);
            }
        }
        Ok(out)
    }
    fn load_matrix(&self, names: &[&str], _override_prec: Option<Precision>) -> Result<WeightMatrix, String> {
        let name = self.find(names).ok_or_else(|| format!("missing AIOS tensor {:?}", names))?;
        let m = &self.aios.tensors[name];
        if m.shape.len() < 2 {
            return Err(format!("AIOS tensor '{name}' expected 2D shape, got {:?}", m.shape));
        }
        let rows = m.shape[0];
        let cols = m.shape[1];
        let rb = (cols / 32) * m.precision.group_bytes();
        Ok(WeightMatrix::MixedBorrowed {
            precision: m.precision,
            offset: m.offset,
            rows,
            cols,
            row_bytes: rb,
        })
    }
    fn load_embedding(&self, names: &[&str], hidden_size: usize) -> Result<EmbeddingTable, String> {
        let name = self.find(names).ok_or_else(|| format!("missing AIOS tensor {:?}", names))?;
        let m = &self.aios.tensors[name];
        Ok(EmbeddingTable::MixedBorrowed {
            precision: m.precision,
            offset: m.offset,
            row_bytes: (hidden_size / 32) * m.precision.group_bytes(),
        })
    }
    fn load_moe_experts(
        &self,
        layer: usize,
        expert_count: usize,
        override_prec: Option<Precision>,
    ) -> Result<Vec<ExpertTriplet>, String> {
        let mut experts = Vec::with_capacity(expert_count);
        for e in 0..expert_count {
            let g_hf = format!("model.layers.{layer}.mlp.experts.{e}.gate_proj.weight");
            let u_hf = format!("model.layers.{layer}.mlp.experts.{e}.up_proj.weight");
            let d_hf = format!("model.layers.{layer}.mlp.experts.{e}.down_proj.weight");
            let g_gg = format!("blk.{layer}.ffn_gate.{e}.weight");
            let u_gg = format!("blk.{layer}.ffn_up.{e}.weight");
            let d_gg = format!("blk.{layer}.ffn_down.{e}.weight");
            experts.push(ExpertTriplet {
                gate: self.load_matrix(&[&g_hf, &g_gg], override_prec)?,
                up: self.load_matrix(&[&u_hf, &u_gg], override_prec)?,
                down: self.load_matrix(&[&d_hf, &d_gg], override_prec)?,
            });
        }
        Ok(experts)
    }
}

/// Generic, architecture-agnostic, multi-format Transformer runtime
/// Persistent zero-allocation scratch workspace for batched forwards (8 by default).
struct BatchScratch {
    x: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    acts: Vec<Activation>,
    gate_buf: Vec<f32>,
    up_buf: Vec<f32>,
    exp_out: Vec<f32>,
}

impl BatchScratch {
    fn new(cfg: &ModelConfig) -> Self {
        let max_b = if transposed::shared_pick_supported() {
            std::env::var("AIOS_CPU_BATCH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(8, 64)
        } else {
            8
        };
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_ffn = cfg
            .ffn_size
            .max(cfg.expert_ffn_size)
            .max(cfg.expert_shared_ffn_size);
        Self {
            x: vec![0.0f32; max_b * h],
            norm: vec![0.0f32; max_b * h],
            q: vec![0.0f32; max_b * q_dim],
            k: vec![0.0f32; max_b * kv_dim],
            v: vec![0.0f32; max_b * kv_dim],
            attn_out: vec![0.0f32; max_b * q_dim],
            proj: vec![0.0f32; max_b * h],
            acts: vec![zero_activation(); max_b],
            gate_buf: vec![0.0f32; max_b * max_ffn],
            up_buf: vec![0.0f32; max_b * max_ffn],
            exp_out: vec![0.0f32; h],
        }
    }
}

/// (supports GGUF, HuggingFace Safetensors single/sharded, ONNX, and AIOS `.aios`).
#[derive(Clone, Copy)]
struct HiddenEntry {
    bits: [u64; 4],
    next: [u32; 6],
    len: u8,
}

#[derive(Default)]
struct HiddenBank {
    buckets: HashMap<u32, Vec<HiddenEntry>>,
    misses: u8,
}

impl HiddenBank {
    #[inline]
    fn sign_bits(hidden: &[f32]) -> [u64; 4] {
        let mut out = [0u64; 4];
        let n = hidden.len();
        if n == 0 {
            return out;
        }
        for i in 0..256usize {
            let idx = (i * n) >> 8;
            if hidden[idx] >= 0.0 {
                out[i >> 6] |= 1u64 << (i & 63);
            }
        }
        out
    }

    fn propose(&self, tok: u32, bits: [u64; 4], max_len: usize, dst: &mut Vec<u32>) -> usize {
        if max_len == 0 {
            return 0;
        }
        let Some(bucket) = self.buckets.get(&tok) else {
            return 0;
        };
        let mut best_dist = usize::MAX;
        let mut best_idx = 0usize;
        for (idx, e) in bucket.iter().enumerate() {
            let dist = ((e.bits[0] ^ bits[0]).count_ones()
                + (e.bits[1] ^ bits[1]).count_ones()
                + (e.bits[2] ^ bits[2]).count_ones()
                + (e.bits[3] ^ bits[3]).count_ones()) as usize;
            if dist < best_dist {
                best_dist = dist;
                best_idx = idx;
            }
        }
        let same = 256usize.saturating_sub(best_dist);
        let mut want = match same {
            224.. => 6,
            208.. => 4,
            196.. => 2,
            186.. => 1,
            _ => 0,
        };
        if self.misses >= 2 {
            want = want.min(1);
        }
        let entry = &bucket[best_idx];
        let take = want.min(max_len).min(entry.len as usize);
        dst.extend_from_slice(&entry.next[..take]);
        take
    }

    fn record_trace(&mut self, trace: &[(u32, [u64; 4])]) {
        for i in 0..trace.len().saturating_sub(1) {
            let (tok, bits) = trace[i];
            let mut next = [0u32; 6];
            let len = (trace.len() - 1 - i).min(6);
            for j in 0..len {
                next[j] = trace[i + 1 + j].0;
            }
            let bucket = self.buckets.entry(tok).or_default();
            if bucket.len() >= 64 {
                bucket.remove(0);
            }
            bucket.push(HiddenEntry {
                bits,
                next,
                len: len as u8,
            });
        }
    }
}

pub struct GenericModel {
    backing: ModelBacking,
    pub format: ModelFormat,
    pub config: ModelConfig,
    emb: EmbeddingTable,
    output_norm: Vec<f32>,
    lm_head: WeightMatrix,
    #[cfg(target_feature = "avx512vnni")]
    dx_head: Option<super::qwen4::dx12::head6::Head>,
    layers: Vec<LayerWeights>,
    pub kv: PagedKvCache,
    pool: Pool,
    weight_precision: Option<Precision>,
    scratch: BatchScratch,
    pub(super) guide_policy: Option<super::scheduler::Scheduler<usize>>,
    prefix_cache: Option<(Vec<u32>, PagedKvCache)>,
    hidden_bank: HiddenBank,
}

impl GenericModel {
    /// Explicit opt-in after repacking. An unsupported layout is an error,
    /// never a silently timed CPU fallback.
    pub fn enable_dx_head(&mut self, verify: bool) -> Result<(), String> {
        #[cfg(not(target_feature = "avx512vnni"))]
        {
            let _ = verify;
            Err("DX12 GGUF head requires a native AVX512-VNNI build".into())
        }
        #[cfg(target_feature = "avx512vnni")]
        {
            if self.format != ModelFormat::Gguf || self.config.arch != "qwen3"
                || self.config.vocab_size != 151936 || self.dx_head.is_some() {
                return Err("DX12 GGUF head requires a fresh Qwen3 model with 151936 tokens".into());
            }
            let mat = self.lm_head.as_transposed().ok_or("missing repacked vocabulary")?;
            self.dx_head = Some(super::qwen4::dx12::head6::Head::new(mat, self.config.hidden_size, verify)?);
            Ok(())
        }
    }

    /// Open any supported model format automatically (`.gguf`, `.safetensors` or sharded dir, `.onnx`, `.aios`).
    pub fn open_auto(
        path: &Path,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        if path.is_dir() {
            return Self::open_safetensors_dir(path, kv_storage, weight_override, threads);
        }
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "safetensors" => Self::open_safetensors(path, kv_storage, weight_override, threads),
            "onnx" => Self::open_onnx(path, kv_storage, weight_override, threads),
            "aios" => Self::open_aios(path, kv_storage, threads),
            "gguf" => Self::open(path, kv_storage, weight_override, threads),
            _ => {
                // Magic-byte fallback
                let mmap = MmapBacking::open(path)?;
                let b = mmap.as_bytes();
                if b.starts_with(b"GGUF") {
                    Self::from_gguf_backing(ModelBacking::Mapped(mmap), kv_storage, weight_override, threads)
                } else if b.starts_with(AIOS_MAGIC) {
                    Self::from_aios_backing(ModelBacking::Mapped(mmap), kv_storage, threads)
                } else {
                    Err(format!("cannot detect model format for {}", path.display()))
                }
            }
        }
    }

    pub fn open(
        path: &Path,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let mmap = MmapBacking::open(path)?;
        Self::from_gguf_backing(ModelBacking::Mapped(mmap), kv_storage, weight_override, threads)
    }

    pub fn from_bytes(
        bytes: Vec<u8>,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        Self::from_gguf_backing(ModelBacking::Owned(bytes), kv_storage, weight_override, threads)
    }

    pub fn open_safetensors(
        path: &Path,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let dir = path.parent().ok_or("safetensors path has no parent dir")?;
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read config.json next to {}: {e}", path.display()))?;
        let mmap = MmapBacking::open(path)?;
        let config = config_from_hf_json(&cfg_str)?;
        let backing = ModelBacking::Mapped(mmap);
        let sf = SafetensorsFile::parse(backing.as_bytes())?;
        let src = SafetensorsSource {
            shards: vec![(sf, backing.as_bytes())],
        };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Safetensors,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    pub fn open_safetensors_dir(
        dir: &Path,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read {}/config.json: {e}", dir.display()))?;
        let config = config_from_hf_json(&cfg_str)?;
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("read_dir {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            })
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(format!("no .safetensors files in {}", dir.display()));
        }
        let mut mmaps = Vec::with_capacity(paths.len());
        for p in &paths {
            mmaps.push(MmapBacking::open(p)?);
        }
        let backing = ModelBacking::Shards(mmaps);
        let mut shards = Vec::with_capacity(paths.len());
        for i in 0..paths.len() {
            let b = backing.shard_bytes(i);
            shards.push((SafetensorsFile::parse(b)?, b));
        }
        let src = SafetensorsSource { shards };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Safetensors,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    pub fn from_safetensors_bytes(
        bytes: Vec<u8>,
        config_json: &str,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let config = config_from_hf_json(config_json)?;
        let backing = ModelBacking::Owned(bytes);
        let sf = SafetensorsFile::parse(backing.as_bytes())?;
        let src = SafetensorsSource {
            shards: vec![(sf, backing.as_bytes())],
        };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Safetensors,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    pub fn open_onnx(
        path: &Path,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let mmap = MmapBacking::open(path)?;
        let backing = ModelBacking::Mapped(mmap);
        let onnx = OnnxFile::parse(backing.as_bytes())?;
        let cfg_str = if let Some(s) = onnx.metadata.get("config_json") {
            s.clone()
        } else {
            let dir = path.parent().ok_or("onnx path has no parent dir")?;
            std::fs::read_to_string(dir.join("config.json")).map_err(|e| {
                format!("ONNX missing metadata config_json and sidecar config.json: {e}")
            })?
        };
        let config = config_from_hf_json(&cfg_str)?;
        let src = OnnxSource {
            onnx: &onnx,
            bytes: backing.as_bytes(),
            base_dir: path.parent(),
        };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Onnx,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    pub fn from_onnx_bytes(
        bytes: Vec<u8>,
        config_json: Option<&str>,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let backing = ModelBacking::Owned(bytes);
        let onnx = OnnxFile::parse(backing.as_bytes())?;
        let cfg_str = match config_json {
            Some(s) => s,
            None => onnx
                .metadata
                .get("config_json")
                .map(String::as_str)
                .ok_or("ONNX missing config_json")?,
        };
        let config = config_from_hf_json(cfg_str)?;
        let src = OnnxSource {
            onnx: &onnx,
            bytes: backing.as_bytes(),
            base_dir: None,
        };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Onnx,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    pub fn open_aios(path: &Path, kv_storage: KvStorage, threads: usize) -> Result<Self, String> {
        let mmap = MmapBacking::open(path)?;
        Self::from_aios_backing(ModelBacking::Mapped(mmap), kv_storage, threads)
    }

    pub fn from_aios_bytes(
        bytes: Vec<u8>,
        kv_storage: KvStorage,
        threads: usize,
    ) -> Result<Self, String> {
        Self::from_aios_backing(ModelBacking::Owned(bytes), kv_storage, threads)
    }

    fn from_aios_backing(
        backing: ModelBacking,
        kv_storage: KvStorage,
        threads: usize,
    ) -> Result<Self, String> {
        let aios = AiosFile::parse(backing.as_bytes())?;
        let config = config_from_hf_json(&aios.config_json)?;
        let src = AiosSource {
            aios: &aios,
            bytes: backing.as_bytes(),
        };
        let (emb, output_norm, lm_head, layers) = Self::assemble_weights(&config, &src, None)?;
        Self::finish_model(
            backing,
            ModelFormat::AiosNative,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            None,
            threads,
        )
    }

    fn from_gguf_backing(
        backing: ModelBacking,
        kv_storage: KvStorage,
        weight_override: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let gguf = GgufFile::parse(backing.as_bytes())?;
        let config = ModelConfig::from_gguf(&gguf)?;
        let src = GgufSource {
            gguf: &gguf,
            bytes: backing.as_bytes(),
        };
        let (emb, output_norm, lm_head, layers) =
            Self::assemble_weights(&config, &src, weight_override)?;
        Self::finish_model(
            backing,
            ModelFormat::Gguf,
            config,
            emb,
            output_norm,
            lm_head,
            layers,
            kv_storage,
            weight_override,
            threads,
        )
    }

    #[allow(clippy::type_complexity)]
    fn assemble_weights(
        config: &ModelConfig,
        src: &dyn TensorSource,
        weight_override: Option<Precision>,
    ) -> Result<(EmbeddingTable, Vec<f32>, WeightMatrix, Vec<LayerWeights>), String> {
        let emb_names = ["token_embd.weight", "model.embed_tokens.weight"];
        let emb = src.load_embedding(&emb_names, config.hidden_size)?;
        let output_norm = src.load_vec(&["output_norm.weight", "model.norm.weight"])?;
        let lm_head_names = ["output.weight", "lm_head.weight"];
        let lm_head = if src.has(&lm_head_names) {
            src.load_matrix(&lm_head_names, weight_override)?
        } else {
            src.load_matrix(&emb_names, weight_override)?
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for l in 0..config.num_layers {
            let attn_norm = src.load_vec(&[
                &format!("blk.{l}.attn_norm.weight"),
                &format!("model.layers.{l}.input_layernorm.weight"),
            ])?;
            let q_norm = src.load_opt_vec(&[
                &format!("blk.{l}.attn_q_norm.weight"),
                &format!("model.layers.{l}.self_attn.q_norm.weight"),
            ])?;
            let k_norm = src.load_opt_vec(&[
                &format!("blk.{l}.attn_k_norm.weight"),
                &format!("model.layers.{l}.self_attn.k_norm.weight"),
            ])?;
            let wq = src.load_matrix(
                &[
                    &format!("blk.{l}.attn_q.weight"),
                    &format!("model.layers.{l}.self_attn.q_proj.weight"),
                ],
                weight_override,
            )?;
            let wk = src.load_matrix(
                &[
                    &format!("blk.{l}.attn_k.weight"),
                    &format!("model.layers.{l}.self_attn.k_proj.weight"),
                ],
                weight_override,
            )?;
            let wv = src.load_matrix(
                &[
                    &format!("blk.{l}.attn_v.weight"),
                    &format!("model.layers.{l}.self_attn.v_proj.weight"),
                ],
                weight_override,
            )?;
            let wo = src.load_matrix(
                &[
                    &format!("blk.{l}.attn_output.weight"),
                    &format!("model.layers.{l}.self_attn.o_proj.weight"),
                ],
                weight_override,
            )?;
            let bq = src.load_opt_vec(&[
                &format!("blk.{l}.attn_q.bias"),
                &format!("model.layers.{l}.self_attn.q_proj.bias"),
            ])?;
            let bk = src.load_opt_vec(&[
                &format!("blk.{l}.attn_k.bias"),
                &format!("model.layers.{l}.self_attn.k_proj.bias"),
            ])?;
            let bv = src.load_opt_vec(&[
                &format!("blk.{l}.attn_v.bias"),
                &format!("model.layers.{l}.self_attn.v_proj.bias"),
            ])?;
            let ffn_norm = src.load_vec(&[
                &format!("blk.{l}.ffn_norm.weight"),
                &format!("model.layers.{l}.post_attention_layernorm.weight"),
            ])?;

            let router_g = format!("blk.{l}.ffn_gate_inp.weight");
            let router_hf = format!("model.layers.{l}.mlp.gate.weight");
            let ffn = if config.is_moe() && src.has(&[&router_g, &router_hf]) {
                let router = src.load_matrix(&[&router_g, &router_hf], None)?;
                let experts = src.load_moe_experts(l, config.expert_count, weight_override)?;
                let sh_g = format!("blk.{l}.ffn_gate_shexp.weight");
                let sh_hf = format!("model.layers.{l}.mlp.shared_expert.gate_proj.weight");
                let shared = if src.has(&[&sh_g, &sh_hf]) {
                    Some(ExpertTriplet {
                        gate: src.load_matrix(&[&sh_g, &sh_hf], weight_override)?,
                        up: src.load_matrix(
                            &[
                                &format!("blk.{l}.ffn_up_shexp.weight"),
                                &format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
                            ],
                            weight_override,
                        )?,
                        down: src.load_matrix(
                            &[
                                &format!("blk.{l}.ffn_down_shexp.weight"),
                                &format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"),
                            ],
                            weight_override,
                        )?,
                    })
                } else {
                    None
                };
                FfnWeights::Moe {
                    router,
                    experts,
                    shared,
                }
            } else {
                FfnWeights::Dense(ExpertTriplet {
                    gate: src.load_matrix(
                        &[
                            &format!("blk.{l}.ffn_gate.weight"),
                            &format!("model.layers.{l}.mlp.gate_proj.weight"),
                        ],
                        weight_override,
                    )?,
                    up: src.load_matrix(
                        &[
                            &format!("blk.{l}.ffn_up.weight"),
                            &format!("model.layers.{l}.mlp.up_proj.weight"),
                        ],
                        weight_override,
                    )?,
                    down: src.load_matrix(
                        &[
                            &format!("blk.{l}.ffn_down.weight"),
                            &format!("model.layers.{l}.mlp.down_proj.weight"),
                        ],
                        weight_override,
                    )?,
                })
            };

            layers.push(LayerWeights {
                attn_norm,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                ffn_norm,
                ffn,
            });
        }
        Ok((emb, output_norm, lm_head, layers))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_model(
        backing: ModelBacking,
        format: ModelFormat,
        config: ModelConfig,
        emb: EmbeddingTable,
        output_norm: Vec<f32>,
        lm_head: WeightMatrix,
        layers: Vec<LayerWeights>,
        kv_storage: KvStorage,
        weight_precision: Option<Precision>,
        threads: usize,
    ) -> Result<Self, String> {
        let kv = PagedKvCache::new(
            config.num_layers,
            config.num_kv_heads,
            config.head_dim,
            kv_storage,
        );
        let pool = Pool::new(threads.max(1)).map_err(|e| format!("pool init: {e}"))?;
        let scratch = BatchScratch::new(&config);
        Ok(Self {
            backing,
            format,
            config,
            emb,
            output_norm,
            lm_head,
            #[cfg(target_feature = "avx512vnni")]
            dx_head: None,
            layers,
            kv,
            pool,
            weight_precision,
            scratch,
            guide_policy: super::scheduler::enabled().then(|| super::scheduler::Scheduler::new(vec![0, 1, 7])),
            prefix_cache: None,
            hidden_bank: HiddenBank::default(),
        })
    }

    pub fn weight_precision(&self) -> Option<Precision> {
        self.weight_precision
    }

    pub(super) fn policy_config(&self)->String {
        format!("generic:{:?}:{:?}:{:?}:{}:{}:{}",self.format,self.kv.storage(),self.weight_precision,self.pool.threads(),self.pool.dispatch_threads(1),self.lm_head.as_transposed().is_some())
    }
    pub(super) fn guide_features(&self, row: usize) -> &[f32] {
        let width = self.config.hidden_size;
        &self.scratch.norm[row * width..(row + 1) * width]
    }
    pub fn reset(&mut self) {
        self.kv.clear();
    }

    /// Run one autoregressive step for `token_id` at sequence position `pos`, returning full vocab logits.
    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        if (token_id as usize) >= cfg.vocab_size {
            return Err(format!("token_id {token_id} >= vocab_size {}", cfg.vocab_size));
        }

        let mut x = vec![0.0f32; h];
        self.emb
            .decode_row(&self.backing, token_id as usize, &mut x)?;

        let mut norm = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; h];

        let max_ffn = cfg
            .ffn_size
            .max(cfg.expert_ffn_size)
            .max(cfg.expert_shared_ffn_size);
        let mut gate_buf = vec![0.0f32; max_ffn];
        let mut up_buf = vec![0.0f32; max_ffn];
        let mut exp_out = vec![0.0f32; h];

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMSNorm + Q/K/V projections
            rms_norm(&x, &layer.attn_norm, cfg.rms_norm_eps, &mut norm);
            layer.wq.matvec(&self.backing, &norm, &mut q, &mut self.pool);
            layer.wk.matvec(&self.backing, &norm, &mut k, &mut self.pool);
            layer.wv.matvec(&self.backing, &norm, &mut v, &mut self.pool);
            if let Some(b) = &layer.bq {
                for i in 0..q_dim {
                    q[i] += b[i];
                }
            }
            if let Some(b) = &layer.bk {
                for i in 0..kv_dim {
                    k[i] += b[i];
                }
            }
            if let Some(b) = &layer.bv {
                for i in 0..kv_dim {
                    v[i] += b[i];
                }
            }

            // Optional per-head Q/K RMSNorm (Qwen3)
            if let Some(qn) = &layer.q_norm {
                for head in q.chunks_exact_mut(cfg.head_dim) {
                    let mut tmp = vec![0.0f32; cfg.head_dim];
                    rms_norm(head, qn, cfg.rms_norm_eps, &mut tmp);
                    head.copy_from_slice(&tmp);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for head in k.chunks_exact_mut(cfg.head_dim) {
                    let mut tmp = vec![0.0f32; cfg.head_dim];
                    rms_norm(head, kn, cfg.rms_norm_eps, &mut tmp);
                    head.copy_from_slice(&tmp);
                }
            }

            // 2. RoPE + Paged KV Write + FlashAttention-2 / Split-K
            apply_rope(
                &mut q,
                cfg.num_heads,
                cfg.head_dim,
                cfg.rope_dim,
                pos,
                cfg.rope_freq_base,
                cfg.rope_neox,
            );
            apply_rope(
                &mut k,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rope_dim,
                pos,
                cfg.rope_freq_base,
                cfg.rope_neox,
            );
            self.kv.write(l, pos, &k, &v);
            self.kv
                .attend(l, pos + 1, cfg.num_heads, &q, &mut attn_out, Some(&mut self.pool));

            // 3. O projection + residual
            layer.wo.matvec(&self.backing, &attn_out, &mut proj, &mut self.pool);
            for i in 0..h {
                x[i] += proj[i];
            }

            // 4. FFN RMSNorm + Dense or MoE SwiGLU FFN + residual
            rms_norm(&x, &layer.ffn_norm, cfg.rms_norm_eps, &mut norm);
            match &layer.ffn {
                FfnWeights::Dense(trip) => {
                    let inter = trip.gate.rows();
                    trip.gate
                        .matvec(&self.backing, &norm, &mut gate_buf[..inter], &mut self.pool);
                    trip.up
                        .matvec(&self.backing, &norm, &mut up_buf[..inter], &mut self.pool);
                    for i in 0..inter {
                        gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                    }
                    trip.down
                        .matvec(&self.backing, &gate_buf[..inter], &mut proj, &mut self.pool);
                    for i in 0..h {
                        x[i] += proj[i];
                    }
                }
                FfnWeights::Moe {
                    router,
                    experts,
                    shared,
                } => {
                    let n_exp = experts.len();
                    let top_k = cfg.expert_used_count.min(n_exp);
                    let mut rlogits = vec![0.0f32; n_exp];
                    router.matvec(&self.backing, &norm, &mut rlogits, &mut self.pool);

                    // Softmax over router logits
                    let max_r = rlogits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum_r = 0.0f32;
                    for v in &mut rlogits {
                        *v = (*v - max_r).exp();
                        sum_r += *v;
                    }
                    let inv_r = 1.0 / sum_r;
                    for v in &mut rlogits {
                        *v *= inv_r;
                    }

                    // Select top-k experts
                    let mut idx: Vec<(usize, f32)> = rlogits.iter().copied().enumerate().collect();
                    idx.sort_by(|a, b| b.1.total_cmp(&a.1));
                    idx.truncate(top_k);
                    if cfg.norm_topk_prob {
                        let s: f32 = idx.iter().map(|&(_, w)| w).sum();
                        if s > 0.0 {
                            for (_, w) in &mut idx {
                                *w /= s;
                            }
                        }
                    }

                    proj.fill(0.0);
                    for (e_id, weight) in idx {
                        let trip = &experts[e_id];
                        let inter = trip.gate.rows();
                        trip.gate
                            .matvec(&self.backing, &norm, &mut gate_buf[..inter], &mut self.pool);
                        trip.up
                            .matvec(&self.backing, &norm, &mut up_buf[..inter], &mut self.pool);
                        for i in 0..inter {
                            gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                        }
                        trip.down
                            .matvec(&self.backing, &gate_buf[..inter], &mut exp_out, &mut self.pool);
                        for i in 0..h {
                            proj[i] += weight * exp_out[i];
                        }
                    }

                    if let Some(sh) = shared {
                        let inter = sh.gate.rows();
                        sh.gate
                            .matvec(&self.backing, &norm, &mut gate_buf[..inter], &mut self.pool);
                        sh.up
                            .matvec(&self.backing, &norm, &mut up_buf[..inter], &mut self.pool);
                        for i in 0..inter {
                            gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                        }
                        sh.down
                            .matvec(&self.backing, &gate_buf[..inter], &mut exp_out, &mut self.pool);
                        for i in 0..h {
                            proj[i] += exp_out[i];
                        }
                    }

                    for i in 0..h {
                        x[i] += proj[i];
                    }
                }
            }
        }

        rms_norm(&x, &self.output_norm, cfg.rms_norm_eps, &mut norm);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        self.lm_head
            .matvec(&self.backing, &norm, &mut logits, &mut self.pool);
        Ok(logits)
    }

    pub fn greedy_next(&mut self, token_id: u32, pos: usize) -> Result<u32, String> {
        let out = self.forward_batch_greedy(&[token_id], pos)?;
        Ok(out[0])
    }

    /// Repack all eligible Q4_K / Q6_K matrices (Dense, MoE experts, and LM head) into 16-row
    /// AVX-512 VNNI / AVX2 transposed layout for ~2x faster decode and ~10x faster batch prefill.
    /// Returns the number of repacked matrices.
    pub fn repack_fast(&mut self) -> usize {
        let mut count = 0usize;
        if self.lm_head.repack_in_place(&self.backing, &mut self.pool) {
            count += 1;
        }
        for layer in &mut self.layers {
            for m in [&mut layer.wq, &mut layer.wk, &mut layer.wv, &mut layer.wo] {
                if m.repack_in_place(&self.backing, &mut self.pool) {
                    count += 1;
                }
            }
            match &mut layer.ffn {
                FfnWeights::Dense(trip) => {
                    for m in [&mut trip.gate, &mut trip.up, &mut trip.down] {
                        if m.repack_in_place(&self.backing, &mut self.pool) {
                            count += 1;
                            // Expand dense Q4 FFN matrices only on explicit request.
                            if transposed::pipe_mode() & 1 != 0
                                && let WeightMatrix::Transposed { mat, .. } = m
                            {
                                if matches!(mat, Transposed::Q4 { tiled: false, .. }) {
                                    mat.expand();
                                }
                            }
                        }
                    }
                }
                FfnWeights::Moe {
                    router,
                    experts,
                    shared,
                } => {
                    if router.repack_in_place(&self.backing, &mut self.pool) {
                        count += 1;
                    }
                    for trip in experts {
                        for m in [&mut trip.gate, &mut trip.up, &mut trip.down] {
                            if m.repack_in_place(&self.backing, &mut self.pool) {
                                count += 1;
                            }
                        }
                    }
                    if let Some(sh) = shared {
                        for m in [&mut sh.gate, &mut sh.up, &mut sh.down] {
                            if m.repack_in_place(&self.backing, &mut self.pool) {
                                count += 1;
                            }
                        }
                    }
                }
            }
        }
        count
    }

    /// Batch forward for `tokens` placed at `start_pos..start_pos + tokens.len()`, returning
    /// the greedy next token for each input position.
    ///
    /// Processes up to 8 tokens per pass so weight reads are shared across the batch (grouped QKV,
    /// fused SwiGLU, and `run_pick_transposed` argmax when repacked).
    pub fn forward_batch_greedy(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<u32>, String> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut all_next = Vec::with_capacity(tokens.len());
        let mut pos_base = start_pos;
        for chunk in tokens.chunks(8) {
            let chunk_out = self.forward_chunk_greedy(chunk, pos_base, false, false)?;
            all_next.extend_from_slice(&chunk_out);
            pos_base += chunk.len();
        }
        Ok(all_next)
    }

    /// Fast prompt prefill: skips the LM head on all intermediate prompt tokens and only runs
    /// LM head on the very last prompt token, returning the first generated token ID.
    /// Precompute and snapshot a shared prompt prefix (e.g. chat/system header)
    /// so subsequent requests with the same prefix restore KV in O(1) without recomputing it.
    pub fn cache_prefix(&mut self, prefix: &[u32]) -> Result<(), String> {
        if prefix.is_empty() {
            self.prefix_cache = None;
            return Ok(());
        }
        self.reset();
        let mut pos_base = 0usize;
        for chunk in prefix.chunks(8) {
            let _ = self.forward_chunk_greedy(chunk, pos_base, true, false)?;
            pos_base += chunk.len();
        }
        let snap = self.kv.snapshot_prefix(prefix.len());
        self.prefix_cache = Some((prefix.to_vec(), snap));
        Ok(())
    }

    pub fn prefill_greedy(&mut self, prompt: &[u32]) -> Result<u32, String> {
        if prompt.is_empty() {
            return Err("empty prompt".into());
        }
        let mut pos_base = 0usize;
        let tail = if let Some((ref cached_ids, ref snap)) = self.prefix_cache
            && !cached_ids.is_empty()
            && cached_ids.len() < prompt.len()
            && prompt.starts_with(cached_ids)
        {
            self.kv.restore_prefix(snap);
            pos_base = cached_ids.len();
            &prompt[cached_ids.len()..]
        } else {
            prompt
        };
        let chunks: Vec<&[u32]> = tail.chunks(8).collect();
        let last_idx = chunks.len() - 1;
        let mut first_tok = 0u32;
        for (ci, chunk) in chunks.into_iter().enumerate() {
            let skip_lm = ci < last_idx;
            let last_only = ci == last_idx;
            let out = self.forward_chunk_greedy(chunk, pos_base, skip_lm, last_only)?;
            if last_only {
                first_tok = out[0];
            }
            pos_base += chunk.len();
        }
        Ok(first_tok)
    }

    fn forward_chunk_greedy(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        skip_lm_head: bool,
        last_token_only_lm: bool,
    ) -> Result<Vec<u32>, String> {
        self.forward_chunk_with_layers(
            tokens,
            start_pos,
            self.layers.len(),
            skip_lm_head,
            last_token_only_lm,
        )
    }

    /// Zero-allocation batched forward through layers `0..layer_limit` using persistent `self.scratch`.
    fn forward_chunk_with_layers(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        layer_limit: usize,
        skip_lm_head: bool,
        last_token_only_lm: bool,
    ) -> Result<Vec<u32>, String> {
        let batch = tokens.len();
        debug_assert!((1..=8).contains(&batch));
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let can_act_h = h % 256 == 0 && h <= 9728;
        let can_act_q = q_dim % 256 == 0 && q_dim <= 9728;

        let sc = &mut self.scratch;
        let x = &mut sc.x[..batch * h];
        let norm = &mut sc.norm[..batch * h];
        let q = &mut sc.q[..batch * q_dim];
        let k = &mut sc.k[..batch * kv_dim];
        let v = &mut sc.v[..batch * kv_dim];
        let attn_out = &mut sc.attn_out[..batch * q_dim];
        let proj = &mut sc.proj[..batch * h];
        let acts = &mut sc.acts[..batch];
        let gate_buf = &mut sc.gate_buf;
        let up_buf = &mut sc.up_buf;
        let exp_out = &mut sc.exp_out[..h];

        for (b, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= cfg.vocab_size {
                return Err(format!("token_id {tok} >= vocab_size {}", cfg.vocab_size));
            }
            self.emb
                .decode_row(&self.backing, tok as usize, &mut x[b * h..(b + 1) * h])?;
        }

        for (l, layer) in self.layers.iter().take(layer_limit).enumerate() {
            // 1. Attention RMSNorm + batched Q/K/V
            for b in 0..batch {
                rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    cfg.rms_norm_eps,
                    &mut norm[b * h..(b + 1) * h],
                );
                if can_act_h {
                    acts[b].quantize(&norm[b * h..(b + 1) * h]);
                }
            }
            if can_act_h {
                if let (Some(tq), Some(tk), Some(tv)) = (
                    layer.wq.as_transposed(),
                    layer.wk.as_transposed(),
                    layer.wv.as_transposed(),
                ) {
                    let mut dsts: [&mut [f32]; 3] = [q, k, v];
                    self.pool
                        .run_grouped_transposed(&acts[..batch], [tq, tk, tv], &mut dsts);
                } else {
                    layer.wq.matvec_batch(&self.backing, Some(&acts), &norm, q, batch, &mut self.pool);
                    layer.wk.matvec_batch(&self.backing, Some(&acts), &norm, k, batch, &mut self.pool);
                    layer.wv.matvec_batch(&self.backing, Some(&acts), &norm, v, batch, &mut self.pool);
                }
            } else {
                layer.wq.matvec_batch(&self.backing, None, &norm, q, batch, &mut self.pool);
                layer.wk.matvec_batch(&self.backing, None, &norm, k, batch, &mut self.pool);
                layer.wv.matvec_batch(&self.backing, None, &norm, v, batch, &mut self.pool);
            }

            // 2. Per-token bias, Q/K RMSNorm, RoPE, Paged KV write, and causal FlashAttention
            for b in 0..batch {
                let pos = start_pos + b;
                let qb = &mut q[b * q_dim..(b + 1) * q_dim];
                let kb = &mut k[b * kv_dim..(b + 1) * kv_dim];
                let vb = &mut v[b * kv_dim..(b + 1) * kv_dim];
                if let Some(bias) = &layer.bq {
                    for i in 0..q_dim {
                        qb[i] += bias[i];
                    }
                }
                if let Some(bias) = &layer.bk {
                    for i in 0..kv_dim {
                        kb[i] += bias[i];
                    }
                }
                if let Some(bias) = &layer.bv {
                    for i in 0..kv_dim {
                        vb[i] += bias[i];
                    }
                }
                if let Some(qn) = &layer.q_norm {
                    for head in qb.chunks_exact_mut(cfg.head_dim) {
                        rms_norm_inplace(head, qn, cfg.rms_norm_eps);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    for head in kb.chunks_exact_mut(cfg.head_dim) {
                        rms_norm_inplace(head, kn, cfg.rms_norm_eps);
                    }
                }
                apply_rope(qb, cfg.num_heads, cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base, cfg.rope_neox);
                apply_rope(kb, cfg.num_kv_heads, cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base, cfg.rope_neox);
                self.kv.write(l, pos, kb, vb);
                self.kv.attend(
                    l,
                    pos + 1,
                    cfg.num_heads,
                    qb,
                    &mut attn_out[b * q_dim..(b + 1) * q_dim],
                    Some(&mut self.pool),
                );
            }

            // 3. Batched O projection + residual
            if can_act_q && layer.wo.as_transposed().is_some() {
                for b in 0..batch {
                    acts[b].quantize(&attn_out[b * q_dim..(b + 1) * q_dim]);
                }
                layer.wo.matvec_batch(&self.backing, Some(&acts), &attn_out, proj, batch, &mut self.pool);
            } else {
                layer.wo.matvec_batch(&self.backing, None, &attn_out, proj, batch, &mut self.pool);
            }
            for i in 0..batch * h {
                x[i] += proj[i];
            }

            // 4. FFN RMSNorm + Batched Dense (fused SwiGLU) or MoE FFN + residual
            for b in 0..batch {
                rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    cfg.rms_norm_eps,
                    &mut norm[b * h..(b + 1) * h],
                );
                if can_act_h {
                    acts[b].quantize(&norm[b * h..(b + 1) * h]);
                }
            }
            match &layer.ffn {
                FfnWeights::Dense(trip) => {
                    let inter = trip.gate.rows();
                    let can_act_inter = inter % 256 == 0 && inter <= 9728;
                    if let (true, Some(tg), Some(tu)) =
                        (can_act_h, trip.gate.as_transposed(), trip.up.as_transposed())
                    {
                        self.pool
                            .run_swiglu_transposed(&acts[..batch], tg, tu, &mut gate_buf[..batch * inter]);
                    } else {
                        trip.gate.matvec_batch(
                            &self.backing,
                            can_act_h.then_some(&*acts),
                            &norm,
                            &mut gate_buf[..batch * inter],
                            batch,
                            &mut self.pool,
                        );
                        trip.up.matvec_batch(
                            &self.backing,
                            can_act_h.then_some(&*acts),
                            &norm,
                            &mut up_buf[..batch * inter],
                            batch,
                            &mut self.pool,
                        );
                        for i in 0..batch * inter {
                            gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                        }
                    }
                    if can_act_inter && trip.down.as_transposed().is_some() {
                        for b in 0..batch {
                            acts[b].quantize(&gate_buf[b * inter..(b + 1) * inter]);
                        }
                        trip.down.matvec_batch(
                            &self.backing,
                            Some(&acts),
                            &gate_buf[..batch * inter],
                            proj,
                            batch,
                            &mut self.pool,
                        );
                    } else {
                        trip.down.matvec_batch(
                            &self.backing,
                            None,
                            &gate_buf[..batch * inter],
                            proj,
                            batch,
                            &mut self.pool,
                        );
                    }
                    for i in 0..batch * h {
                        x[i] += proj[i];
                    }
                }
                FfnWeights::Moe {
                    router,
                    experts,
                    shared,
                } => {
                    let n_exp = experts.len();
                    let top_k = cfg.expert_used_count.min(n_exp);
                    let mut rlogits = vec![0.0f32; n_exp];
                    for b in 0..batch {
                        let nb = &norm[b * h..(b + 1) * h];
                        router.matvec(&self.backing, nb, &mut rlogits, &mut self.pool);
                        let max_r = rlogits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum_r = 0.0f32;
                        for v in &mut rlogits {
                            *v = (*v - max_r).exp();
                            sum_r += *v;
                        }
                        let inv_r = 1.0 / sum_r;
                        for v in &mut rlogits {
                            *v *= inv_r;
                        }
                        let mut idx: Vec<(usize, f32)> = rlogits.iter().copied().enumerate().collect();
                        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
                        idx.truncate(top_k);
                        if cfg.norm_topk_prob {
                            let s: f32 = idx.iter().map(|&(_, w)| w).sum();
                            if s > 0.0 {
                                for (_, w) in &mut idx {
                                    *w /= s;
                                }
                            }
                        }
                        let pb = &mut proj[b * h..(b + 1) * h];
                        pb.fill(0.0);
                        for (e_id, weight) in idx {
                            let trip = &experts[e_id];
                            let inter = trip.gate.rows();
                            if let (true, Some(tg), Some(tu)) =
                                (can_act_h, trip.gate.as_transposed(), trip.up.as_transposed())
                            {
                                self.pool.run_swiglu_transposed(
                                    &acts[b..b + 1],
                                    tg,
                                    tu,
                                    &mut gate_buf[..inter],
                                );
                            } else {
                                trip.gate.matvec(&self.backing, nb, &mut gate_buf[..inter], &mut self.pool);
                                trip.up.matvec(&self.backing, nb, &mut up_buf[..inter], &mut self.pool);
                                for i in 0..inter {
                                    gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                                }
                            }
                            trip.down.matvec(&self.backing, &gate_buf[..inter], exp_out, &mut self.pool);
                            for i in 0..h {
                                pb[i] += weight * exp_out[i];
                            }
                        }
                        if let Some(sh) = shared {
                            let inter = sh.gate.rows();
                            sh.gate.matvec(&self.backing, nb, &mut gate_buf[..inter], &mut self.pool);
                            sh.up.matvec(&self.backing, nb, &mut up_buf[..inter], &mut self.pool);
                            for i in 0..inter {
                                gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                            }
                            sh.down.matvec(&self.backing, &gate_buf[..inter], exp_out, &mut self.pool);
                            for i in 0..h {
                                pb[i] += exp_out[i];
                            }
                        }
                    }
                    for i in 0..batch * h {
                        x[i] += proj[i];
                    }
                }
            }
        }

        // 5. Final RMSNorm + LM Head greedy argmax
        if skip_lm_head {
            return Ok(Vec::new());
        }
        let b_start = if last_token_only_lm { batch - 1 } else { 0 };
        let lm_count = batch - b_start;
        for b in b_start..batch {
            rms_norm(
                &x[b * h..(b + 1) * h],
                &self.output_norm,
                cfg.rms_norm_eps,
                &mut norm[b * h..(b + 1) * h],
            );
            if can_act_h {
                acts[b].quantize(&norm[b * h..(b + 1) * h]);
            }
        }
        if let (true, Some(t_emb)) = (can_act_h, self.lm_head.as_transposed()) {
            #[cfg(target_feature = "avx512vnni")]
            if let Some(dx) = &mut self.dx_head {
                return dx.pick(&acts[b_start..batch], t_emb, &mut self.pool);
            }
            let picks = self.pool.run_pick_transposed(&acts[b_start..batch], t_emb);
            return Ok(picks[..lm_count].to_vec());
        }
        let mut out = Vec::with_capacity(lm_count);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        for b in b_start..batch {
            self.lm_head.matvec(
                &self.backing,
                &norm[b * h..(b + 1) * h],
                &mut logits,
                &mut self.pool,
            );
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            out.push(best_i as u32);
        }
        Ok(out)
    }

    /// End-to-end greedy generation with batched prefill (last-token-only LM head) and optional
    /// lossless n-gram suffix + bigram/unigram speculative decoding (100% bit-identical to greedy).
    ///
    /// Returns `(generated_tokens, total_forward_calls, accepted_spec_tokens)`.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        speculate: bool,
    ) -> Result<(Vec<u32>, usize, usize), String> {
        if prompt.is_empty() || max_new == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        self.reset();

        // History buffer for longest-suffix n-gram matching + bigram/unigram fallback.
        let mut history: Vec<u32> = Vec::with_capacity(prompt.len() + max_new);
        history.extend_from_slice(prompt);
        let mut unigram: HashMap<u32, u32> = HashMap::new();
        let mut bigram: HashMap<(u32, u32), u32> = HashMap::new();
        for w in prompt.windows(2) {
            unigram.insert(w[0], w[1]);
        }
        for w in prompt.windows(3) {
            bigram.insert((w[0], w[1]), w[2]);
        }

        // Fast batched prefill (LM head only on final prompt token)
        let mut cur = self.prefill_greedy(prompt)?;
        let last_prefill_row = {
            let tail_len = if let Some((ref cached_ids, _)) = self.prefix_cache
                && !cached_ids.is_empty()
                && cached_ids.len() < prompt.len()
                && prompt.starts_with(cached_ids)
            {
                prompt.len() - cached_ids.len()
            } else {
                prompt.len()
            };
            let rem = tail_len % 8;
            if rem == 0 { 7 } else { rem - 1 }
        };
        let mut cur_bits = HiddenBank::sign_bits(self.guide_features(last_prefill_row));
        let mut trace: Vec<(u32, [u64; 4])> = if speculate {
            let mut v = Vec::with_capacity(max_new);
            v.push((cur, cur_bits));
            v
        } else {
            Vec::new()
        };
        let mut forwards = prompt.len().div_ceil(8);
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        generated.push(cur);

        let mut prev = *prompt.last().unwrap();
        let mut prev2 = if prompt.len() >= 2 {
            prompt[prompt.len() - 2]
        } else {
            u32::MAX
        };
        unigram.insert(prev, cur);
        if prev2 != u32::MAX {
            bigram.insert((prev2, prev), cur);
        }
        history.push(cur);
        prev2 = prev;
        prev = cur;

        let mut accepted_spec = 0usize;
        let max_draft = 6usize;

        while generated.len() < max_new {
            let mut draft = Vec::with_capacity(1 + max_draft);
            draft.push(cur);
            let mut used_bank = false;
            if speculate {
                let want = max_draft.min(max_new - generated.len() - 1);
                // 0. Zero-cost sign-bit hidden-state nearest-neighbor bank (< 1 us)
                let bank_n = self.hidden_bank.propose(cur, cur_bits, want, &mut draft);
                let mut filled = bank_n;
                if bank_n > 0 {
                    used_bank = true;
                } else {
                    // 1. Try longest-suffix match in history (len 4, 3, 2, 1)
                    'suffix: for k in (1..=4).rev() {
                        if history.len() <= k {
                            continue;
                        }
                        let tail = &history[history.len() - k..];
                        for start in (0..history.len() - k).rev() {
                            if &history[start..start + k] == tail {
                                let cap = if k >= 2 { want.min(4) } else { want.min(2) };
                                let take = cap.min(history.len() - (start + k));
                                for j in 0..take {
                                    draft.push(history[start + k + j]);
                                    filled += 1;
                                }
                                break 'suffix;
                            }
                        }
                    }
                    // 2. Extend remaining draft slots (up to 2) via bigram / unigram chain
                    let mut p2 = prev2;
                    let mut p1 = prev;
                    for &t in &draft[1..] {
                        p2 = p1;
                        p1 = t;
                    }
                    let chain_cap = want.min(2);
                    while filled < chain_cap {
                        let cand = bigram
                            .get(&(p2, p1))
                            .copied()
                            .or_else(|| unigram.get(&p1).copied());
                        let Some(c) = cand else { break };
                        draft.push(c);
                        p2 = p1;
                        p1 = c;
                        filled += 1;
                    }
                }
            }

            let preds = self.forward_batch_greedy(&draft, pos)?;
            forwards += 1;

            let mut matched = 0usize;
            while matched + 1 < draft.len() && preds[matched] == draft[matched + 1] {
                let tok = preds[matched];
                generated.push(tok);
                history.push(tok);
                if speculate {
                    let b = HiddenBank::sign_bits(self.guide_features(matched));
                    trace.push((tok, b));
                }
                unigram.insert(prev, tok);
                if prev2 != u32::MAX {
                    bigram.insert((prev2, prev), tok);
                }
                prev2 = prev;
                prev = tok;
                matched += 1;
                accepted_spec += 1;
                if generated.len() >= max_new {
                    break;
                }
            }
            if used_bank {
                if matched == 0 {
                    self.hidden_bank.misses = self.hidden_bank.misses.saturating_add(1);
                } else {
                    self.hidden_bank.misses = 0;
                }
            }

            if generated.len() < max_new {
                let bonus = preds[matched];
                cur_bits = HiddenBank::sign_bits(self.guide_features(matched));
                generated.push(bonus);
                history.push(bonus);
                if speculate {
                    trace.push((bonus, cur_bits));
                }
                unigram.insert(prev, bonus);
                if prev2 != u32::MAX {
                    bigram.insert((prev2, prev), bonus);
                }
                prev2 = prev;
                prev = bonus;
                cur = bonus;
            }
            pos += matched + 1;
            self.kv.truncate(pos);
        }

        if speculate {
            self.hidden_bank.record_trace(&trace);
        }

        Ok((generated, forwards, accepted_spec))
    }

    /// Lossless Early-Exit / Layer-Skip Self-Speculative Decoding:
    /// Drafts `k` candidate tokens using only the first `draft_layers` layers (reading a fraction
    /// of model weights), then verifies ALL `1 + k` tokens in a SINGLE batched full-model pass.
    /// Mathematically 100% lossless (bit-identical to full greedy decoding).
    pub fn generate_self_speculative(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        draft_layers: usize,
        max_draft: usize,
    ) -> Result<(Vec<u32>, usize, usize), String> {
        if prompt.is_empty() || max_new == 0 {
            return Ok((Vec::new(), 0, 0));
        }
        let d_layers = draft_layers.clamp(1, self.layers.len());
        let k_max = max_draft.clamp(1, 7);
        self.reset();

        let mut cur = self.prefill_greedy(prompt)?;
        let mut full_forwards = prompt.len().div_ceil(8);
        let mut pos = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        generated.push(cur);
        let mut accepted_spec = 0usize;

        while generated.len() < max_new {
            let want = k_max.min(max_new - generated.len() - 1);
            let mut draft = Vec::with_capacity(1 + want);
            draft.push(cur);

            // Draft `want` tokens via early-exit through `0..d_layers` (reusing KV prefix safely!)
            let mut d_tok = cur;
            for step in 0..want {
                let d_pred = self.forward_chunk_with_layers(&[d_tok], pos + step, d_layers, false, true)?;
                d_tok = d_pred[0];
                draft.push(d_tok);
            }
            // Roll back draft KV entries before exact full-layer batch verification
            self.kv.truncate(pos);

            // Verify all `1 + want` tokens in ONE wide batch pass through ALL layers!
            let preds = self.forward_batch_greedy(&draft, pos)?;
            full_forwards += 1;

            let mut matched = 0usize;
            while matched + 1 < draft.len() && preds[matched] == draft[matched + 1] {
                generated.push(preds[matched]);
                matched += 1;
                accepted_spec += 1;
                if generated.len() >= max_new {
                    break;
                }
            }
            if generated.len() < max_new {
                let bonus = preds[matched];
                generated.push(bonus);
                cur = bonus;
            }
            pos += matched + 1;
            self.kv.truncate(pos);
        }

        Ok((generated, full_forwards, accepted_spec))
    }

    /// Universal Lossless Draft-Model Speculative Decoding:
    /// Uses a smaller same-tokenizer `draft_model` (e.g. Qwen3-0.6B) to propose `k` candidate
    /// tokens with adaptive draft depth, then verifies all `1 + k` positions in ONE batched
    /// pass of `self` (e.g. Qwen3-4B). Output is 100% bit-identical to `self.generate_greedy`.
    /// Returns `(generated_tokens, target_forwards, draft_proposed, draft_accepted)`.
    pub fn generate_draft_verified(
        &mut self,
        draft_model: &mut GenericModel,
        prompt: &[u32],
        max_new: usize,
        max_draft: usize,
    ) -> Result<(Vec<u32>, usize, usize, usize), String> {
        if prompt.is_empty() || max_new == 0 {
            return Ok((Vec::new(), 0, 0, 0));
        }
        assert_eq!(
            self.config.vocab_size, draft_model.config.vocab_size,
            "draft and target models must share the same vocabulary"
        );
        let k_limit = max_draft.clamp(1, 7);
        self.reset();
        draft_model.reset();

        // Prefill both models; target produces the first exact greedy token.
        let mut cur = self.prefill_greedy(prompt)?;
        let _ = draft_model.prefill_greedy(prompt)?;
        let mut target_forwards = prompt.len().div_ceil(8);
        let mut pos = prompt.len();
        let mut draft_kv_len = prompt.len();
        let mut generated = Vec::with_capacity(max_new);
        generated.push(cur);

        let mut cur_k = 4usize.min(k_limit);
        let mut total_proposed = 0usize;
        let mut total_accepted = 0usize;
        let draft_layers = draft_model.layers.len();
        let mut pending_prev: Option<u32> = None;

        while generated.len() < max_new {
            let want = cur_k.min(max_new - generated.len() - 1);
            let mut draft = Vec::with_capacity(1 + want);
            draft.push(cur);

            if want > 0 {
                let mut d_tok = if let Some(prev_accepted) = pending_prev.take() {
                    // All previous draft tokens were accepted: sync `prev_accepted` + `cur` in one 2-token chunk.
                    let out = draft_model.forward_chunk_with_layers(
                        &[prev_accepted, cur],
                        draft_kv_len,
                        draft_layers,
                        false,
                        true,
                    )?;
                    draft_kv_len += 2;
                    out[0]
                } else {
                    let out = draft_model.forward_chunk_with_layers(
                        &[cur],
                        draft_kv_len,
                        draft_layers,
                        false,
                        true,
                    )?;
                    draft_kv_len += 1;
                    out[0]
                };
                draft.push(d_tok);
                for _ in 1..want {
                    let out = draft_model.forward_chunk_with_layers(
                        &[d_tok],
                        draft_kv_len,
                        draft_layers,
                        false,
                        true,
                    )?;
                    draft_kv_len += 1;
                    d_tok = out[0];
                    draft.push(d_tok);
                }
                total_proposed += want;
            }

            let preds = self.forward_batch_greedy(&draft, pos)?;
            target_forwards += 1;

            let mut matched = 0usize;
            while matched + 1 < draft.len() && preds[matched] == draft[matched + 1] {
                generated.push(preds[matched]);
                matched += 1;
                total_accepted += 1;
                if generated.len() >= max_new {
                    break;
                }
            }

            if generated.len() < max_new {
                let bonus = preds[matched];
                generated.push(bonus);
                if want > 0 && matched == want {
                    // Draft KV has `0..pos + want` (missing `draft[want]` at `pos + want`).
                    pending_prev = Some(draft[want]);
                    cur_k = (cur_k + 1).min(k_limit);
                } else {
                    pending_prev = None;
                    if matched == 0 && cur_k > 2 {
                        cur_k -= 1;
                    }
                }
                cur = bonus;
            }
            pos += matched + 1;
            self.kv.truncate(pos);
            let keep_draft = if pending_prev.is_some() { pos - 1 } else { pos };
            draft_model.kv.truncate(keep_draft);
            draft_kv_len = keep_draft;
        }

        Ok((generated, target_forwards, total_proposed, total_accepted))
    }

    /// Single batched forward step across `batch` independent concurrent streams within the configured scratch capacity,
    /// where each stream `b` reads/writes its own independent `PagedKvCache` at `positions[b]`,
    /// while ALL projection weights (QKV, O, SwiGLU, Down, LM Head) are read ONCE per step!
    fn forward_streams_step(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        stream_kvs: &mut [PagedKvCache],
        active_ids: &[usize],
        run_lm_head: bool,
    ) -> Result<Vec<u32>, String> {
        let batch = tokens.len();
        assert!((1..=self.scratch.acts.len()).contains(&batch));
        debug_assert_eq!(positions.len(), batch);
        debug_assert_eq!(active_ids.len(), batch);

        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let can_act_h = h % 256 == 0 && h <= 9728;
        let can_act_q = q_dim % 256 == 0 && q_dim <= 9728;

        let sc = &mut self.scratch;
        let x = &mut sc.x[..batch * h];
        let norm = &mut sc.norm[..batch * h];
        let q = &mut sc.q[..batch * q_dim];
        let k = &mut sc.k[..batch * kv_dim];
        let v = &mut sc.v[..batch * kv_dim];
        let attn_out = &mut sc.attn_out[..batch * q_dim];
        let proj = &mut sc.proj[..batch * h];
        let acts = &mut sc.acts[..batch];
        let gate_buf = &mut sc.gate_buf;
        let up_buf = &mut sc.up_buf;
        let exp_out = &mut sc.exp_out[..h];

        for (b, &tok) in tokens.iter().enumerate() {
            if (tok as usize) >= cfg.vocab_size {
                return Err(format!("token_id {tok} >= vocab_size {}", cfg.vocab_size));
            }
            self.emb
                .decode_row(&self.backing, tok as usize, &mut x[b * h..(b + 1) * h])?;
        }

        for (l, layer) in self.layers.iter().enumerate() {
            // 1. Attention RMSNorm + shared-weight batched Q/K/V across all active streams
            for b in 0..batch {
                rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.attn_norm,
                    cfg.rms_norm_eps,
                    &mut norm[b * h..(b + 1) * h],
                );
                if can_act_h {
                    acts[b].quantize(&norm[b * h..(b + 1) * h]);
                }
            }
            if can_act_h {
                if let (Some(tq), Some(tk), Some(tv)) = (
                    layer.wq.as_transposed(),
                    layer.wk.as_transposed(),
                    layer.wv.as_transposed(),
                ) {
                    let mut dsts: [&mut [f32]; 3] = [q, k, v];
                    self.pool
                        .run_grouped_transposed(&acts[..batch], [tq, tk, tv], &mut dsts);
                } else {
                    layer.wq.matvec_batch(&self.backing, Some(&acts), &norm, q, batch, &mut self.pool);
                    layer.wk.matvec_batch(&self.backing, Some(&acts), &norm, k, batch, &mut self.pool);
                    layer.wv.matvec_batch(&self.backing, Some(&acts), &norm, v, batch, &mut self.pool);
                }
            } else {
                layer.wq.matvec_batch(&self.backing, None, &norm, q, batch, &mut self.pool);
                layer.wk.matvec_batch(&self.backing, None, &norm, k, batch, &mut self.pool);
                layer.wv.matvec_batch(&self.backing, None, &norm, v, batch, &mut self.pool);
            }

            // 2. Per-stream Q/K bias, RMSNorm, RoPE, isolated PagedKvCache write + FlashAttention
            //    Parallelized across streams in ONE pool.scope (1 barrier per layer instead of `batch` barriers!).
            let q_ptr = q.as_mut_ptr() as usize;
            let k_ptr = k.as_mut_ptr() as usize;
            let v_ptr = v.as_mut_ptr() as usize;
            let ao_ptr = attn_out.as_mut_ptr() as usize;
            let kvs_ptr = stream_kvs.as_mut_ptr() as usize;
            let max_t = batch.min(self.pool.threads());
            self.pool.scope(max_t, |tid, nt| {
                for b in (tid..batch).step_by(nt) {
                    let pos = positions[b];
                    let qb = unsafe {
                        core::slice::from_raw_parts_mut((q_ptr as *mut f32).add(b * q_dim), q_dim)
                    };
                    let kb = unsafe {
                        core::slice::from_raw_parts_mut((k_ptr as *mut f32).add(b * kv_dim), kv_dim)
                    };
                    let vb = unsafe {
                        core::slice::from_raw_parts_mut((v_ptr as *mut f32).add(b * kv_dim), kv_dim)
                    };
                    let aob = unsafe {
                        core::slice::from_raw_parts_mut((ao_ptr as *mut f32).add(b * q_dim), q_dim)
                    };
                    if let Some(bias) = &layer.bq {
                        for i in 0..q_dim {
                            qb[i] += bias[i];
                        }
                    }
                    if let Some(bias) = &layer.bk {
                        for i in 0..kv_dim {
                            kb[i] += bias[i];
                        }
                    }
                    if let Some(bias) = &layer.bv {
                        for i in 0..kv_dim {
                            vb[i] += bias[i];
                        }
                    }
                    if let Some(qn) = &layer.q_norm {
                        for head in qb.chunks_exact_mut(cfg.head_dim) {
                            rms_norm_inplace(head, qn, cfg.rms_norm_eps);
                        }
                    }
                    if let Some(kn) = &layer.k_norm {
                        for head in kb.chunks_exact_mut(cfg.head_dim) {
                            rms_norm_inplace(head, kn, cfg.rms_norm_eps);
                        }
                    }
                    apply_rope(qb, cfg.num_heads, cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base, cfg.rope_neox);
                    apply_rope(kb, cfg.num_kv_heads, cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base, cfg.rope_neox);
                    // Safety: `active_ids` contains distinct stream indices so each `b` accesses a disjoint PagedKvCache.
                    let skv = unsafe { &mut *(kvs_ptr as *mut PagedKvCache).add(active_ids[b]) };
                    skv.write(l, pos, kb, vb);
                    skv.attend(l, pos + 1, cfg.num_heads, qb, aob, None);
                }
            });

            // 3. Shared-weight batched O projection + residual
            if can_act_q && layer.wo.as_transposed().is_some() {
                for b in 0..batch {
                    acts[b].quantize(&attn_out[b * q_dim..(b + 1) * q_dim]);
                }
                layer.wo.matvec_batch(&self.backing, Some(&acts), &attn_out, proj, batch, &mut self.pool);
            } else {
                layer.wo.matvec_batch(&self.backing, None, &attn_out, proj, batch, &mut self.pool);
            }
            for i in 0..batch * h {
                x[i] += proj[i];
            }

            // 4. Shared-weight batched Dense (fused SwiGLU) or MoE FFN + residual
            for b in 0..batch {
                rms_norm(
                    &x[b * h..(b + 1) * h],
                    &layer.ffn_norm,
                    cfg.rms_norm_eps,
                    &mut norm[b * h..(b + 1) * h],
                );
                if can_act_h {
                    acts[b].quantize(&norm[b * h..(b + 1) * h]);
                }
            }
            match &layer.ffn {
                FfnWeights::Dense(trip) => {
                    let inter = trip.gate.rows();
                    let can_act_inter = inter % 256 == 0 && inter <= 9728;
                    #[cfg(target_feature = "avx2")]
                    let mut streamed = false;
                    #[cfg(not(target_feature = "avx2"))]
                    let streamed = false;
                    if let (true, Some(tg), Some(tu)) = (
                        can_act_h,
                        trip.gate.as_transposed(),
                        trip.up.as_transposed(),
                    ) {
                        #[cfg(target_feature = "avx2")]
                        if can_act_inter
                            && transposed::pipe_mode() & 4 != 0
                            && matches!(tg, Transposed::Q4 { tiled: false, .. })
                            && matches!(tu, Transposed::Q4 { tiled: false, .. })
                        {
                            transposed::stream(
                                &mut self.pool,
                                tg,
                                tu,
                                &mut acts[..batch],
                                &mut gate_buf[..batch * inter],
                            );
                            streamed = true;
                        }
                        if !streamed {
                            self.pool.run_swiglu_transposed(
                                &acts[..batch],
                                tg,
                                tu,
                                &mut gate_buf[..batch * inter],
                            );
                        }
                    } else {
                        trip.gate.matvec_batch(
                            &self.backing,
                            can_act_h.then_some(&*acts),
                            &norm,
                            &mut gate_buf[..batch * inter],
                            batch,
                            &mut self.pool,
                        );
                        trip.up.matvec_batch(
                            &self.backing,
                            can_act_h.then_some(&*acts),
                            &norm,
                            &mut up_buf[..batch * inter],
                            batch,
                            &mut self.pool,
                        );
                        for i in 0..batch * inter {
                            gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                        }
                    }
                    if can_act_inter && trip.down.as_transposed().is_some() {
                        if !streamed {
                            for b in 0..batch {
                                acts[b].quantize(&gate_buf[b * inter..(b + 1) * inter]);
                            }
                        }
                        trip.down.matvec_batch(
                            &self.backing,
                            Some(&acts),
                            &gate_buf[..batch * inter],
                            proj,
                            batch,
                            &mut self.pool,
                        );
                    } else {
                        trip.down.matvec_batch(
                            &self.backing,
                            None,
                            &gate_buf[..batch * inter],
                            proj,
                            batch,
                            &mut self.pool,
                        );
                    }
                    for i in 0..batch * h {
                        x[i] += proj[i];
                    }
                }
                FfnWeights::Moe {
                    router,
                    experts,
                    shared,
                } => {
                    let n_exp = experts.len();
                    let top_k = cfg.expert_used_count.min(n_exp);
                    let mut rlogits = vec![0.0f32; n_exp];
                    for b in 0..batch {
                        let nb = &norm[b * h..(b + 1) * h];
                        router.matvec(&self.backing, nb, &mut rlogits, &mut self.pool);
                        let max_r = rlogits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum_r = 0.0f32;
                        for v in &mut rlogits {
                            *v = (*v - max_r).exp();
                            sum_r += *v;
                        }
                        let inv_r = 1.0 / sum_r;
                        for v in &mut rlogits {
                            *v *= inv_r;
                        }
                        let mut idx: Vec<(usize, f32)> = rlogits.iter().copied().enumerate().collect();
                        idx.sort_by(|a, b| b.1.total_cmp(&a.1));
                        idx.truncate(top_k);
                        if cfg.norm_topk_prob {
                            let s: f32 = idx.iter().map(|&(_, w)| w).sum();
                            if s > 0.0 {
                                for (_, w) in &mut idx {
                                    *w /= s;
                                }
                            }
                        }
                        let pb = &mut proj[b * h..(b + 1) * h];
                        pb.fill(0.0);
                        for (e_id, weight) in idx {
                            let trip = &experts[e_id];
                            let inter = trip.gate.rows();
                            if let (true, Some(tg), Some(tu)) =
                                (can_act_h, trip.gate.as_transposed(), trip.up.as_transposed())
                            {
                                self.pool.run_swiglu_transposed(
                                    &acts[b..b + 1],
                                    tg,
                                    tu,
                                    &mut gate_buf[..inter],
                                );
                            } else {
                                trip.gate.matvec(&self.backing, nb, &mut gate_buf[..inter], &mut self.pool);
                                trip.up.matvec(&self.backing, nb, &mut up_buf[..inter], &mut self.pool);
                                for i in 0..inter {
                                    gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                                }
                            }
                            trip.down.matvec(&self.backing, &gate_buf[..inter], exp_out, &mut self.pool);
                            for i in 0..h {
                                pb[i] += weight * exp_out[i];
                            }
                        }
                        if let Some(sh) = shared {
                            let inter = sh.gate.rows();
                            sh.gate.matvec(&self.backing, nb, &mut gate_buf[..inter], &mut self.pool);
                            sh.up.matvec(&self.backing, nb, &mut up_buf[..inter], &mut self.pool);
                            for i in 0..inter {
                                gate_buf[i] = silu(gate_buf[i]) * up_buf[i];
                            }
                            sh.down.matvec(&self.backing, &gate_buf[..inter], exp_out, &mut self.pool);
                            for i in 0..h {
                                pb[i] += exp_out[i];
                            }
                        }
                    }
                    for i in 0..batch * h {
                        x[i] += proj[i];
                    }
                }
            }
        }

        // 5. Shared-weight batched Final RMSNorm + LM Head greedy argmax (skipped on intermediate prefill steps!)
        if !run_lm_head {
            return Ok(Vec::new());
        }
        for b in 0..batch {
            rms_norm(
                &x[b * h..(b + 1) * h],
                &self.output_norm,
                cfg.rms_norm_eps,
                &mut norm[b * h..(b + 1) * h],
            );
            if can_act_h {
                acts[b].quantize(&norm[b * h..(b + 1) * h]);
            }
        }
        if let (true, Some(t_emb)) = (can_act_h, self.lm_head.as_transposed()) {
            #[cfg(target_feature = "avx512vnni")]
            if let Some(dx) = &mut self.dx_head {
                return dx.pick(&acts[..batch], t_emb, &mut self.pool);
            }
            if batch > 8
                && transposed::shared_pick_supported()
                && matches!(t_emb, Transposed::Q6 { .. })
            {
                return Ok(self.pool.shared_pick(&acts[..batch], t_emb)[..batch].to_vec());
            }
            let mut ids = Vec::with_capacity(batch);
            for group in acts[..batch].chunks(8) {
                let picks = self.pool.run_pick_transposed(group, t_emb);
                ids.extend_from_slice(&picks[..group.len()]);
            }
            return Ok(ids);
        }
        let mut out = Vec::with_capacity(batch);
        let mut logits = vec![0.0f32; cfg.vocab_size];
        for b in 0..batch {
            self.lm_head.matvec(
                &self.backing,
                &norm[b * h..(b + 1) * h],
                &mut logits,
                &mut self.pool,
            );
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            out.push(best_i as u32);
        }
        Ok(out)
    }

    /// True Multi-Stream Continuous Batching across arbitrary concurrent requests (any GGUF,
    /// Safetensors, ONNX, `.aios`, Dense or MoE model, any KV precision up to 128K!).
    ///
    /// Up to the configured number of active streams share every weight matrix read simultaneously. Finished streams
    /// retire immediately and queued streams enter the freed slot without stalling other streams.
    /// Returns `(outputs_per_request, total_batched_decode_steps)`.
    pub fn generate_batch_concurrent(
        &mut self,
        prompts: &[&[u32]],
        max_new: &[usize],
    ) -> Result<(Vec<Vec<u32>>, usize), String> {
        let limit = self.scratch.acts.len();
        let n_req = prompts.len();
        if n_req == 0 {
            return Ok((Vec::new(), 0));
        }
        if n_req != max_new.len() {
            return Err("prompts and max_new length mismatch".into());
        }

        let kv_storage = self.kv.storage();
        let mut stream_kvs: Vec<PagedKvCache> = (0..n_req)
            .map(|_| {
                PagedKvCache::new(
                    self.config.num_layers,
                    self.config.num_kv_heads,
                    self.config.head_dim,
                    kv_storage,
                )
            })
            .collect();

        let mut outputs: Vec<Vec<u32>> = max_new.iter().map(|&m| Vec::with_capacity(m)).collect();
        let mut cur_tok = vec![0u32; n_req];
        let mut cur_pos = vec![0usize; n_req];
        let mut next_to_admit = 0usize;
        let mut active: Vec<usize> = Vec::with_capacity(limit);

        // Round-robin joint cross-stream prefill admission:
        // Admits up to `limit - active.len()` waiting requests simultaneously, prefills them
        // lock-step across disjoint streams (1 token per stream per pass, skipping LM head
        // on all intermediate prompt tokens, and running ONE shared LM head only on steps
        // where at least one stream reaches its final prompt token!).
        let admit_joint = |model: &mut Self,
                           active: &mut Vec<usize>,
                           next_to_admit: &mut usize,
                           stream_kvs: &mut [PagedKvCache],
                           outputs: &mut [Vec<u32>],
                           cur_tok: &mut [u32],
                           cur_pos: &mut [usize]|
         -> Result<(), String> {
            let mut newly: Vec<(usize, usize)> = Vec::with_capacity(limit); // (req_id, prompt_cursor)
            while active.len() + newly.len() < limit && *next_to_admit < n_req {
                let id = *next_to_admit;
                *next_to_admit += 1;
                if prompts[id].is_empty() || max_new[id] == 0 {
                    continue;
                }
                newly.push((id, 0));
            }
            if newly.is_empty() {
                return Ok(());
            }
            if newly.len() == 1 {
                // Single newly admitted stream: use fast 8-token chunked prefill_greedy directly!
                let id = newly[0].0;
                core::mem::swap(&mut model.kv, &mut stream_kvs[id]);
                let first = model.prefill_greedy(prompts[id])?;
                core::mem::swap(&mut model.kv, &mut stream_kvs[id]);
                outputs[id].push(first);
                cur_tok[id] = first;
                cur_pos[id] = prompts[id].len();
                if outputs[id].len() < max_new[id] {
                    active.push(id);
                }
                return Ok(());
            }

            // Multi-stream joint prefill: step through all newly admitted prompts in lock-step!
            let mut p_toks = Vec::with_capacity(limit);
            let mut p_pos = Vec::with_capacity(limit);
            let mut p_ids = Vec::with_capacity(limit);
            let mut finishing = Vec::with_capacity(limit);

            while !newly.is_empty() {
                p_toks.clear();
                p_pos.clear();
                p_ids.clear();
                finishing.clear();

                for &(id, cursor) in &newly {
                    p_toks.push(prompts[id][cursor]);
                    p_pos.push(cursor);
                    p_ids.push(id);
                    finishing.push(cursor + 1 == prompts[id].len());
                }
                let any_finishing = finishing.iter().any(|&f| f);
                let preds = model.forward_streams_step(
                    &p_toks,
                    &p_pos,
                    stream_kvs,
                    &p_ids,
                    any_finishing,
                )?;

                let mut remaining = Vec::with_capacity(newly.len());
                for (b, &(id, cursor)) in newly.iter().enumerate() {
                    if finishing[b] {
                        let first = preds[b];
                        outputs[id].push(first);
                        cur_tok[id] = first;
                        cur_pos[id] = prompts[id].len();
                        if outputs[id].len() < max_new[id] {
                            active.push(id);
                        }
                    } else {
                        remaining.push((id, cursor + 1));
                    }
                }
                newly = remaining;
            }
            Ok(())
        };

        admit_joint(
            self,
            &mut active,
            &mut next_to_admit,
            &mut stream_kvs,
            &mut outputs,
            &mut cur_tok,
            &mut cur_pos,
        )?;

        let mut decode_steps = 0usize;
        let mut step_toks = Vec::with_capacity(limit);
        let mut step_pos = Vec::with_capacity(limit);

        while !active.is_empty() {
            step_toks.clear();
            step_pos.clear();
            for &id in &active {
                step_toks.push(cur_tok[id]);
                step_pos.push(cur_pos[id]);
            }
            let preds = self.forward_streams_step(&step_toks, &step_pos, &mut stream_kvs, &active, true)?;
            decode_steps += 1;

            let mut still_active = Vec::with_capacity(active.len());
            for (b, &id) in active.iter().enumerate() {
                let tok = preds[b];
                outputs[id].push(tok);
                cur_tok[id] = tok;
                cur_pos[id] += 1;
                if outputs[id].len() < max_new[id] {
                    still_active.push(id);
                }
            }
            active = still_active;

            // Continuous batching: immediately admit queued requests into freed slots!
            admit_joint(
                self,
                &mut active,
                &mut next_to_admit,
                &mut stream_kvs,
                &mut outputs,
                &mut cur_tok,
                &mut cur_pos,
            )?;
        }

        Ok((outputs, decode_steps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::gguf::GgufWriter;

    fn det_weights(seed: &mut u32, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((*seed >> 16) as i16 as f32) / 32768.0) * scale
            })
            .collect()
    }

    fn build_synthetic_moe_gguf() -> Vec<u8> {
        let mut w = GgufWriter::new();
        let h = 64usize;
        let vocab = 32usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let hd = 32usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let effn = 64usize;

        w.add_str("general.architecture", "qwen3moe");
        w.add_u32("qwen3moe.embedding_length", h as u32);
        w.add_u32("qwen3moe.block_count", 2);
        w.add_u32("qwen3moe.attention.head_count", heads as u32);
        w.add_u32("qwen3moe.attention.head_count_kv", kv_heads as u32);
        w.add_u32("qwen3moe.attention.key_length", hd as u32);
        w.add_u32("qwen3moe.context_length", 131072);
        w.add_u32("qwen3moe.feed_forward_length", effn as u32);
        w.add_u32("qwen3moe.expert_count", n_exp as u32);
        w.add_u32("qwen3moe.expert_used_count", top_k as u32);
        w.add_u32("qwen3moe.expert_feed_forward_length", effn as u32);
        w.add_u32("qwen3moe.expert_shared_feed_forward_length", effn as u32);
        w.add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_f32("qwen3moe.rope.freq_base", 1_000_000.0);
        w.add_bool("qwen3moe.expert_weights_norm", true);

        let mut seed = 42u32;
        w.add_f32_tensor("token_embd.weight", &[h as u64, vocab as u64], &det_weights(&mut seed, h * vocab, 0.5));
        w.add_f32_tensor("output_norm.weight", &[h as u64], &vec![1.0f32; h]);

        for l in 0..2 {
            w.add_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &[h as u64], &vec![1.0f32; h]);
            w.add_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), &[hd as u64], &vec![1.0f32; hd]);
            w.add_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), &[hd as u64], &vec![1.0f32; hd]);
            w.add_f32_tensor(&format!("blk.{l}.attn_q.weight"), &[h as u64, (heads * hd) as u64], &det_weights(&mut seed, h * heads * hd, 0.25));
            w.add_f32_tensor(&format!("blk.{l}.attn_k.weight"), &[h as u64, (kv_heads * hd) as u64], &det_weights(&mut seed, h * kv_heads * hd, 0.25));
            w.add_f32_tensor(&format!("blk.{l}.attn_v.weight"), &[h as u64, (kv_heads * hd) as u64], &det_weights(&mut seed, h * kv_heads * hd, 0.25));
            w.add_f32_tensor(&format!("blk.{l}.attn_output.weight"), &[(heads * hd) as u64, h as u64], &det_weights(&mut seed, h * heads * hd, 0.25));
            w.add_f32_tensor(&format!("blk.{l}.ffn_norm.weight"), &[h as u64], &vec![1.0f32; h]);
            w.add_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &[h as u64, n_exp as u64], &det_weights(&mut seed, h * n_exp, 0.5));
            w.add_f32_tensor(&format!("blk.{l}.ffn_gate_exps.weight"), &[h as u64, effn as u64, n_exp as u64], &det_weights(&mut seed, h * effn * n_exp, 0.2));
            w.add_f32_tensor(&format!("blk.{l}.ffn_up_exps.weight"), &[h as u64, effn as u64, n_exp as u64], &det_weights(&mut seed, h * effn * n_exp, 0.2));
            w.add_f32_tensor(&format!("blk.{l}.ffn_down_exps.weight"), &[effn as u64, h as u64, n_exp as u64], &det_weights(&mut seed, effn * h * n_exp, 0.2));
            w.add_f32_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &[h as u64, effn as u64], &det_weights(&mut seed, h * effn, 0.15));
            w.add_f32_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &[h as u64, effn as u64], &det_weights(&mut seed, h * effn, 0.15));
            w.add_f32_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &[effn as u64, h as u64], &det_weights(&mut seed, effn * h, 0.15));
        }
        w.finish()
    }

    #[test]
    fn generic_moe_runs_all_11_weight_precisions_and_matches_f32_baseline() {
        let bytes = build_synthetic_moe_gguf();
        let mut base = GenericModel::from_bytes(bytes.clone(), KvStorage::Fp32, None, 2).unwrap();
        assert!(base.config.is_moe());
        let mut base_logits = Vec::new();
        for (pos, &tok) in [1u32, 5, 11, 3].iter().enumerate() {
            base_logits = base.forward_token(tok, pos).unwrap();
        }
        let base_top = base_logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;

        let base_norm: f32 = base_logits.iter().map(|v| v * v).sum::<f32>().sqrt();

        // Every one of the 11 precisions must run end-to-end on MoE with finite logits,
        // and cosine similarity against the F32 reference must satisfy precision bounds.
        for p in Precision::ALL {
            let mut m = GenericModel::from_bytes(
                bytes.clone(),
                KvStorage::uniform(p),
                Some(p),
                2,
            )
            .unwrap();
            let mut logits = Vec::new();
            for (pos, &tok) in [1u32, 5, 11, 3].iter().enumerate() {
                logits = m.forward_token(tok, pos).unwrap();
            }
            assert!(logits.iter().all(|v| v.is_finite()), "non-finite for {p:?}");
            let dot: f32 = logits.iter().zip(&base_logits).map(|(a, b)| a * b).sum();
            let norm: f32 = logits.iter().map(|v| v * v).sum::<f32>().sqrt();
            let cos = dot / (norm * base_norm);
            let min_cos = match p {
                Precision::Fp32 | Precision::Int32 | Precision::Int16 | Precision::Fp16 => 0.9999,
                Precision::Bf16 | Precision::Int8 => 0.995,
                Precision::Fp8 => 0.97,
                Precision::Int4 | Precision::Fp4 => 0.75,
                Precision::Int2 | Precision::Fp2 => 0.25,
            };
            assert!(
                cos >= min_cos,
                "{p:?}: cosine similarity {cos:.5} < {min_cos}"
            );
            if matches!(
                p,
                Precision::Fp32 | Precision::Fp16 | Precision::Bf16 | Precision::Int32 | Precision::Int16 | Precision::Int8
            ) {
                let top = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                assert_eq!(top, base_top, "argmax mismatch for {p:?}");
            }
        }
    }

    #[test]
    fn cross_format_equivalence_gguf_safetensors_onnx_aios_on_moe() {
        use crate::host::aios_fmt::AiosWriter;
        use crate::host::onnx::OnnxWriter;
        use crate::host::safetensors::SafetensorsWriter;

        let h = 64usize;
        let vocab = 32usize;
        let heads = 2usize;
        let kv_heads = 1usize;
        let hd = 32usize;
        let n_exp = 4usize;
        let top_k = 2usize;
        let effn = 64usize;

        let hf_cfg = r#"{
            "model_type": "qwen3_moe",
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": 32,
            "max_position_embeddings": 131072,
            "intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "norm_topk_prob": true
        }"#;

        let mut gguf_w = GgufWriter::new();
        gguf_w.add_str("general.architecture", "qwen3moe");
        gguf_w.add_u32("qwen3moe.embedding_length", h as u32);
        gguf_w.add_u32("qwen3moe.block_count", 1);
        gguf_w.add_u32("qwen3moe.attention.head_count", heads as u32);
        gguf_w.add_u32("qwen3moe.attention.head_count_kv", kv_heads as u32);
        gguf_w.add_u32("qwen3moe.attention.key_length", hd as u32);
        gguf_w.add_u32("qwen3moe.context_length", 131072);
        gguf_w.add_u32("qwen3moe.feed_forward_length", effn as u32);
        gguf_w.add_u32("qwen3moe.expert_count", n_exp as u32);
        gguf_w.add_u32("qwen3moe.expert_used_count", top_k as u32);
        gguf_w.add_u32("qwen3moe.expert_feed_forward_length", effn as u32);
        gguf_w.add_u32("qwen3moe.expert_shared_feed_forward_length", effn as u32);
        gguf_w.add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        gguf_w.add_f32("qwen3moe.rope.freq_base", 1_000_000.0);
        gguf_w.add_bool("qwen3moe.expert_weights_norm", true);

        let mut st_w = SafetensorsWriter::new();
        let mut onnx_w = OnnxWriter::new();
        onnx_w.add_meta("config_json", hf_cfg);
        let mut aios_w = AiosWriter::new(hf_cfg);

        let mut seed = 777u32;
        let mut add_both = |gg_name: &str, hf_name: &str, rows: usize, cols: usize, scale: f32, is_1d: bool| {
            let vals = if is_1d {
                vec![1.0f32; cols]
            } else {
                det_weights(&mut seed, rows * cols, scale)
            };
            if is_1d {
                gguf_w.add_f32_tensor(gg_name, &[cols as u64], &vals);
                st_w.add_f32(hf_name, &[cols], &vals);
                onnx_w.add_f32(hf_name, &[cols], &vals);
                aios_w.add_f32_as(hf_name, Precision::Fp32, &[cols], &vals);
            } else {
                gguf_w.add_f32_tensor(gg_name, &[cols as u64, rows as u64], &vals);
                st_w.add_f32(hf_name, &[rows, cols], &vals);
                onnx_w.add_f32(hf_name, &[rows, cols], &vals);
                aios_w.add_f32_as(hf_name, Precision::Fp32, &[rows, cols], &vals);
            }
        };

        add_both("token_embd.weight", "model.embed_tokens.weight", vocab, h, 0.5, false);
        add_both("output_norm.weight", "model.norm.weight", 1, h, 1.0, true);
        add_both("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight", 1, h, 1.0, true);
        add_both("blk.0.attn_q_norm.weight", "model.layers.0.self_attn.q_norm.weight", 1, hd, 1.0, true);
        add_both("blk.0.attn_k_norm.weight", "model.layers.0.self_attn.k_norm.weight", 1, hd, 1.0, true);
        add_both("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", heads * hd, h, 0.25, false);
        add_both("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", kv_heads * hd, h, 0.25, false);
        add_both("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight", kv_heads * hd, h, 0.25, false);
        add_both("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight", h, heads * hd, 0.25, false);
        add_both("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight", 1, h, 1.0, true);
        add_both("blk.0.ffn_gate_inp.weight", "model.layers.0.mlp.gate.weight", n_exp, h, 0.5, false);
        for e in 0..n_exp {
            add_both(
                &format!("blk.0.ffn_gate.{e}.weight"),
                &format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"),
                effn,
                h,
                0.2,
                false,
            );
            add_both(
                &format!("blk.0.ffn_up.{e}.weight"),
                &format!("model.layers.0.mlp.experts.{e}.up_proj.weight"),
                effn,
                h,
                0.2,
                false,
            );
            add_both(
                &format!("blk.0.ffn_down.{e}.weight"),
                &format!("model.layers.0.mlp.experts.{e}.down_proj.weight"),
                h,
                effn,
                0.2,
                false,
            );
        }
        add_both(
            "blk.0.ffn_gate_shexp.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            effn,
            h,
            0.15,
            false,
        );
        add_both(
            "blk.0.ffn_up_shexp.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            effn,
            h,
            0.15,
            false,
        );
        add_both(
            "blk.0.ffn_down_shexp.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            h,
            effn,
            0.15,
            false,
        );

        let mut m_gguf =
            GenericModel::from_bytes(gguf_w.finish(), KvStorage::Fp32, None, 2).unwrap();
        let mut m_st =
            GenericModel::from_safetensors_bytes(st_w.finish(), hf_cfg, KvStorage::Fp32, None, 2)
                .unwrap();
        let mut m_onnx =
            GenericModel::from_onnx_bytes(onnx_w.finish(), None, KvStorage::Fp32, None, 2).unwrap();
        let mut m_aios =
            GenericModel::from_aios_bytes(aios_w.finish(), KvStorage::Fp32, 2).unwrap();

        assert_eq!(m_gguf.format, ModelFormat::Gguf);
        assert_eq!(m_st.format, ModelFormat::Safetensors);
        assert_eq!(m_onnx.format, ModelFormat::Onnx);
        assert_eq!(m_aios.format, ModelFormat::AiosNative);

        for (pos, &tok) in [2u32, 9, 17, 4].iter().enumerate() {
            let l_gguf = m_gguf.forward_token(tok, pos).unwrap();
            let l_st = m_st.forward_token(tok, pos).unwrap();
            let l_onnx = m_onnx.forward_token(tok, pos).unwrap();
            let l_aios = m_aios.forward_token(tok, pos).unwrap();

            for (name, other) in [("Safetensors", &l_st), ("ONNX", &l_onnx), ("AIOS", &l_aios)] {
                let max_diff = l_gguf
                    .iter()
                    .zip(other.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-5,
                    "pos={pos} GGUF vs {name} max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn generic_moe_continuous_batching_matches_independent_streams() {
        let bytes = build_synthetic_moe_gguf();
        let mut m = GenericModel::from_bytes(bytes, KvStorage::Fp32, None, 2).unwrap();
        let prompts: Vec<Vec<u32>> = (0..10)
            .map(|i| {
                vec![
                    (i % 15) as u32 + 1,
                    ((i * 3 + 2) % 20) as u32 + 1,
                    ((i * 5 + 1) % 25) as u32 + 1,
                ]
            })
            .collect();
        let limits = [3usize, 5, 7, 4, 6, 3, 5, 4, 6, 4];

        // Independent single-stream reference
        let mut refs = Vec::new();
        for (p, &lim) in prompts.iter().zip(&limits) {
            let (out, _, _) = m.generate_greedy(p, lim, false).unwrap();
            refs.push(out);
        }

        // 10-request continuous batching over 8 active slots
        let slices: Vec<&[u32]> = prompts.iter().map(Vec::as_slice).collect();
        let (batch_out, steps) = m.generate_batch_concurrent(&slices, &limits).unwrap();
        assert!(steps > 0);
        assert_eq!(batch_out.len(), 10);
        for (i, (got, want)) in batch_out.iter().zip(&refs).enumerate() {
            assert_eq!(got, want, "stream {i} mismatch in continuous batching");
        }
    }
}

mod resident;
