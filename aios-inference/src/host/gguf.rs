//! Zero-copy GGUF v2/v3 parser, architecture config extractor, GGML dequantization/dot kernels,
//! and GGUF v3 writer for arbitrary dense and MoE transformer models.

use crate::mixed::{bf16_to_f32, f16_to_f32};
use std::collections::HashMap;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;

/// GGML tensor quantization / storage types (matching llama.cpp / ggml ABI).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq2Xxs = 16,
    Iq2Xs = 17,
    Iq3Xxs = 18,
    Iq1S = 19,
    Iq4Nl = 20,
    Iq3S = 21,
    Iq2S = 22,
    Iq4Xs = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    Bf16 = 30,
    /// Native 1.58-bit ternary base-3 (256 trits in 54 B: 48B base-3 + 4B tail + f16 scale).
    Tq1_0 = 34,
    /// Native 2-bit ternary (256 trits in 66 B: 64B packed 2-bit + f16 scale).
    Tq2_0 = 35,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2K),
            11 => Ok(Self::Q3K),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            15 => Ok(Self::Q8K),
            16 => Ok(Self::Iq2Xxs),
            17 => Ok(Self::Iq2Xs),
            18 => Ok(Self::Iq3Xxs),
            19 => Ok(Self::Iq1S),
            20 => Ok(Self::Iq4Nl),
            21 => Ok(Self::Iq3S),
            22 => Ok(Self::Iq2S),
            23 => Ok(Self::Iq4Xs),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            30 => Ok(Self::Bf16),
            34 => Ok(Self::Tq1_0),
            35 => Ok(Self::Tq2_0),
            other => Err(format!("unsupported ggml_type id {other}")),
        }
    }

    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::F64 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::Q8_1 | Self::Iq4Nl => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Tq1_0
            | Self::Tq2_0 => 256,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::I8 => 1,
            Self::I64 | Self::F64 => 8,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::Iq2Xxs => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq4Nl => 18,
            Self::Iq3S => 110,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Tq1_0 => 54,
            Self::Tq2_0 => 66,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let be = self.block_elements();
        assert_eq!(cols % be, 0, "cols={cols} not divisible by block_elements={be} for {self:?}");
        (cols / be) * self.block_bytes()
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayLen(usize),
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimension order: `dims[0]` is innermost (columns), `dims[1]` is rows, `dims[2]` is experts (if 3D).
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset relative to `GgufFile::data_offset`.
    pub offset: u64,
}

impl TensorInfo {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn byte_size(&self) -> usize {
        let cols = self.dims.first().copied().unwrap_or(0) as usize;
        let rows: usize = self.dims.iter().skip(1).map(|&d| d as usize).product();
        self.ty.row_bytes(cols) * rows.max(1)
    }
}

/// Parsed GGUF v2/v3 header and tensor table (borrows no data; pair with `&[u8]` buffer).
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("gguf offset overflow")?;
        if end > self.buf.len() {
            return Err(format!("unexpected EOF at {} (need {n}, len {})", self.pos, self.buf.len()));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len = self.u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
    fn skip_value(&mut self, vtype: u32) -> Result<(), String> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4 | 5 | 6 => {
                self.read_bytes(4)?;
            }
            8 => {
                let len = self.u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                match elem_ty {
                    0 | 1 | 7 => {
                        self.read_bytes(n)?;
                    }
                    2 | 3 => {
                        self.read_bytes(n * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.read_bytes(n * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.read_bytes(n * 8)?;
                    }
                    _ => {
                        for _ in 0..n {
                            self.skip_value(elem_ty)?;
                        }
                    }
                }
            }
            10 | 11 | 12 => {
                self.read_bytes(8)?;
            }
            other => return Err(format!("unknown gguf value type {other}")),
        }
        Ok(())
    }
    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.string()?)),
            9 => {
                let elem_ty = self.u32()?;
                let n = self.u64()? as usize;
                match elem_ty {
                    0 | 1 | 7 => {
                        self.read_bytes(n)?;
                    }
                    2 | 3 => {
                        self.read_bytes(n * 2)?;
                    }
                    4 | 5 | 6 => {
                        self.read_bytes(n * 4)?;
                    }
                    10 | 11 | 12 => {
                        self.read_bytes(n * 8)?;
                    }
                    _ => {
                        for _ in 0..n {
                            self.skip_value(elem_ty)?;
                        }
                    }
                }
                Ok(GgufValue::ArrayLen(n))
            }
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            other => Err(format!("unknown gguf value type {other}")),
        }
    }
}

impl GgufFile {
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        let mut c = Cursor::new(buf);
        let magic = c.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err("invalid GGUF magic".into());
        }
        let version = c.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("unsupported GGUF version {version}"));
        }
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = c.string()?;
            let vtype = c.u32()?;
            let val = c.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let ndim = c.u32()? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(c.u64()?);
            }
            let ty = GgmlType::from_u32(c.u32()?)?;
            let offset = c.u64()?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ty,
                    offset,
                },
            );
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32)
            .max(1);
        let rem = c.pos % alignment;
        let data_offset = if rem == 0 {
            c.pos
        } else {
            c.pos + (alignment - rem)
        };

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn tensor_slice<'a>(&self, file_bytes: &'a [u8], name: &str) -> Result<(&TensorInfo, &'a [u8]), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}'"))?;
        let start = self.data_offset + info.offset as usize;
        let len = info.byte_size();
        let end = start + len;
        if end > file_bytes.len() {
            return Err(format!("tensor '{name}' out of bounds ({end} > {})", file_bytes.len()));
        }
        Ok((info, &file_bytes[start..end]))
    }

    pub fn get_usize(&self, key: &str) -> Option<usize> {
        self.metadata.get(key).and_then(|v| v.as_usize())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }
}

/// Architecture-agnostic transformer configuration extracted from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub vocab_size: usize,
    pub context_length: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32,
    pub rope_dim: usize,
    /// True for split-half RoPE (Qwen2/Qwen3/Qwen3MoE/Gemma/Phi3/Falcon), false for interleaved (Llama/Mistral/Mixtral).
    pub rope_neox: bool,
    /// MoE: total number of routed experts (0 for dense models).
    pub expert_count: usize,
    /// MoE: top-k experts activated per token.
    pub expert_used_count: usize,
    /// MoE: FFN intermediate size per routed expert.
    pub expert_ffn_size: usize,
    /// MoE: shared expert FFN intermediate size (0 if none).
    pub expert_shared_ffn_size: usize,
    /// MoE: renormalize top-k routing probabilities so they sum to 1.
    pub norm_topk_prob: bool,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("llama")
            .to_string();
        let k = |suffix: &str| format!("{arch}.{suffix}");

        let hidden_size = gguf
            .get_usize(&k("embedding_length"))
            .ok_or_else(|| format!("missing {arch}.embedding_length"))?;
        let num_layers = gguf
            .get_usize(&k("block_count"))
            .ok_or_else(|| format!("missing {arch}.block_count"))?;
        let num_heads = gguf
            .get_usize(&k("attention.head_count"))
            .ok_or_else(|| format!("missing {arch}.attention.head_count"))?;
        let num_kv_heads = gguf
            .get_usize(&k("attention.head_count_kv"))
            .unwrap_or(num_heads);
        let head_dim = gguf
            .get_usize(&k("attention.key_length"))
            .unwrap_or(hidden_size / num_heads);
        let context_length = gguf.get_usize(&k("context_length")).unwrap_or(4096);
        let ffn_size = gguf
            .get_usize(&k("feed_forward_length"))
            .unwrap_or(hidden_size * 4);
        let rms_norm_eps = gguf
            .get_f32(&k("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let rope_freq_base = gguf.get_f32(&k("rope.freq_base")).unwrap_or(10_000.0);
        let rope_dim = gguf.get_usize(&k("rope.dimension_count")).unwrap_or(head_dim);

        let vocab_size = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as usize)
            .or_else(|| {
                gguf.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(|v| match v {
                        GgufValue::ArrayLen(n) => Some(*n),
                        _ => None,
                    })
            })
            .ok_or("cannot determine vocab_size")?;

        let rope_neox = matches!(
            arch.as_str(),
            "qwen2"
                | "qwen2moe"
                | "qwen3"
                | "qwen3moe"
                | "gemma"
                | "gemma2"
                | "gemma3"
                | "phi2"
                | "phi3"
                | "starcoder2"
                | "gptneox"
                | "stablelm"
                | "olmo2"
        );

        let expert_count = gguf.get_usize(&k("expert_count")).unwrap_or(0);
        let expert_used_count = gguf.get_usize(&k("expert_used_count")).unwrap_or(0);
        let expert_ffn_size = gguf
            .get_usize(&k("expert_feed_forward_length"))
            .unwrap_or(ffn_size);
        let expert_shared_ffn_size = gguf
            .get_usize(&k("expert_shared_feed_forward_length"))
            .unwrap_or(0);
        let norm_topk_prob = gguf
            .metadata
            .get(&k("expert_weights_norm"))
            .and_then(|v| v.as_bool())
            .unwrap_or(matches!(arch.as_str(), "qwen3moe" | "qwen2moe" | "mixtral"));

        Ok(Self {
            arch,
            vocab_size,
            context_length,
            hidden_size,
            num_layers,
            ffn_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_freq_base,
            rope_dim,
            rope_neox,
            expert_count,
            expert_used_count,
            expert_ffn_size,
            expert_shared_ffn_size,
            norm_topk_prob,
        })
    }

    pub fn is_moe(&self) -> bool {
        self.expert_count > 0 && self.expert_used_count > 0
    }
}

/// Dequantize one row of GGML tensor data into `dst` (`dst.len()` elements).
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let n = dst.len();
    match ty {
        GgmlType::F32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = f32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]]);
            }
        }
        GgmlType::F16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = f16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
            }
        }
        GgmlType::Bf16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = bf16_to_f32(u16::from_le_bytes([src[2 * i], src[2 * i + 1]]));
            }
        }
        GgmlType::I8 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = (src[i] as i8) as f32;
            }
        }
        GgmlType::I16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = i16::from_le_bytes([src[2 * i], src[2 * i + 1]]) as f32;
            }
        }
        GgmlType::I32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = i32::from_le_bytes([src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]]) as f32;
            }
        }
        GgmlType::Q4_0 => {
            for (b, chunk) in dst.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 18..b * 18 + 18];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..16 {
                    let byte = blk[2 + j];
                    chunk[j] = (((byte & 0x0F) as i32) - 8) as f32 * d;
                    chunk[j + 16] = (((byte >> 4) as i32) - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, chunk) in dst.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 20..b * 20 + 20];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                for j in 0..16 {
                    let byte = blk[4 + j];
                    chunk[j] = ((byte & 0x0F) as f32) * d + m;
                    chunk[j + 16] = ((byte >> 4) as f32) * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (b, chunk) in dst.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 22..b * 22 + 22];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    chunk[j] = (((byte & 0x0F) as i32 | xh0) - 16) as f32 * d;
                    chunk[j + 16] = (((byte >> 4) as i32 | xh1) - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (b, chunk) in dst.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 24..b * 24 + 24];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                for j in 0..16 {
                    let byte = blk[8 + j];
                    let xh0 = (((qh >> j) & 1) << 4) as i32;
                    let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
                    chunk[j] = ((byte & 0x0F) as i32 | xh0) as f32 * d + m;
                    chunk[j + 16] = ((byte >> 4) as i32 | xh1) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, chunk) in dst.chunks_exact_mut(32).enumerate() {
                let blk = &src[b * 34..b * 34 + 34];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for j in 0..32 {
                    chunk[j] = (blk[2 + j] as i8 as f32) * d;
                }
            }
        }
        GgmlType::Q2K => {
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 84..b * 84 + 84];
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
                let mut is = 0usize;
                let mut y = 0usize;
                for n128 in 0..2 {
                    let q = &qs[n128 * 32..(n128 + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc0 = scales[is];
                        is += 1;
                        let dl0 = d * ((sc0 & 0x0F) as f32);
                        let ml0 = dmin * ((sc0 >> 4) as f32);
                        for l in 0..16 {
                            chunk[y] = dl0 * (((q[l] >> shift) & 3) as f32) - ml0;
                            y += 1;
                        }
                        let sc1 = scales[is];
                        is += 1;
                        let dl1 = d * ((sc1 & 0x0F) as f32);
                        let ml1 = dmin * ((sc1 >> 4) as f32);
                        for l in 0..16 {
                            chunk[y] = dl1 * (((q[16 + l] >> shift) & 3) as f32) - ml1;
                            y += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3K => {
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 110..b * 110 + 110];
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc = &blk[96..108];
                let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
                let mut aux = [0u32; 4];
                aux[0] = u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                aux[1] = u32::from_le_bytes([sc[4], sc[5], sc[6], sc[7]]);
                aux[2] = u32::from_le_bytes([sc[8], sc[9], sc[10], sc[11]]);
                const KMASK1: u32 = 0x0303_0303;
                const KMASK2: u32 = 0x0F0F_0F0F;
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
                aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
                aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
                aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
                let mut scales = [0i8; 16];
                for i in 0..4 {
                    let bytes = aux[i].to_le_bytes();
                    for j in 0..4 {
                        scales[i * 4 + j] = (bytes[j] as i32 - 32) as i8;
                    }
                }
                let mut y = 0usize;
                let mut is = 0usize;
                let mut m = 1u8;
                for n128 in 0..2 {
                    let q = &qs[n128 * 32..(n128 + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl0 = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let v = (((q[l] >> shift) & 3) as i32)
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            chunk[y] = dl0 * (v as f32);
                            y += 1;
                        }
                        let dl1 = d_all * (scales[is] as f32);
                        is += 1;
                        for l in 0..16 {
                            let v = (((q[16 + l] >> shift) & 3) as i32)
                                - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            chunk[y] = dl1 * (v as f32);
                            y += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::Q4K => {
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 144..b * 144 + 144];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for j in 0..4 {
                    let (s0, m0) = q4k_scale_min(is, sc);
                    let (s1, m1) = q4k_scale_min(is + 1, sc);
                    is += 2;
                    let d0 = d * (s0 as f32);
                    let min0 = dmin * (m0 as f32);
                    let d1 = d * (s1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let q = &qs[j * 32..(j + 1) * 32];
                    for l in 0..32 {
                        chunk[j * 64 + l] = d0 * ((q[l] & 0x0F) as f32) - min0;
                        chunk[j * 64 + 32 + l] = d1 * ((q[l] >> 4) as f32) - min1;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 176..b * 176 + 176];
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
                let sc = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (s0, m0) = q4k_scale_min(is, sc);
                    let (s1, m1) = q4k_scale_min(is + 1, sc);
                    is += 2;
                    let d0 = d * (s0 as f32);
                    let min0 = dmin * (m0 as f32);
                    let d1 = d * (s1 as f32);
                    let min1 = dmin * (m1 as f32);
                    let q = &qs[j * 32..(j + 1) * 32];
                    for l in 0..32 {
                        let h0 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let h1 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                        chunk[j * 64 + l] = d0 * (((q[l] & 0x0F) + h0) as f32) - min0;
                        chunk[j * 64 + 32 + l] = d1 * (((q[l] >> 4) + h1) as f32) - min1;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 210..b * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
                for n128 in 0..2 {
                    let ql_s = &ql[n128 * 64..(n128 + 1) * 64];
                    let qh_s = &qh[n128 * 32..(n128 + 1) * 32];
                    let sc_s = &sc[n128 * 8..(n128 + 1) * 8];
                    let out = &mut chunk[n128 * 128..(n128 + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_s[l] & 0x0F) | ((qh_s[l] & 3) << 4)) as i32) - 32;
                        let q2 = (((ql_s[l + 32] & 0x0F) | (((qh_s[l] >> 2) & 3) << 4)) as i32) - 32;
                        let q3 = (((ql_s[l] >> 4) | (((qh_s[l] >> 4) & 3) << 4)) as i32) - 32;
                        let q4 = (((ql_s[l + 32] >> 4) | (((qh_s[l] >> 6) & 3) << 4)) as i32) - 32;
                        out[l] = d * (sc_s[is] as i8 as f32) * (q1 as f32);
                        out[l + 32] = d * (sc_s[is + 2] as i8 as f32) * (q2 as f32);
                        out[l + 64] = d * (sc_s[is + 4] as i8 as f32) * (q3 as f32);
                        out[l + 96] = d * (sc_s[is + 6] as i8 as f32) * (q4 as f32);
                    }
                }
            }
        }
        GgmlType::Tq1_0 => {
            // BitNet 1.58-bit base-3: 48 bytes * 5 trits (240) + 4 bytes * 4 trits (16) + f16 scale (2B) = 54B
            const POW3: [u16; 5] = [1, 3, 9, 27, 81];
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 54..b * 54 + 54];
                let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
                let mut out_i = 0usize;
                for &byte in &blk[0..48] {
                    let mut v = byte as u16;
                    for &p in &POW3 {
                        let _ = p;
                        let q = (v % 3) as i32 - 1;
                        v /= 3;
                        chunk[out_i] = (q as f32) * d;
                        out_i += 1;
                    }
                }
                for &byte in &blk[48..52] {
                    let mut v = byte as u16;
                    for _ in 0..4 {
                        let q = (v % 3) as i32 - 1;
                        v /= 3;
                        chunk[out_i] = (q as f32) * d;
                        out_i += 1;
                    }
                }
            }
        }
        GgmlType::Tq2_0 => {
            // BitNet 2-bit ternary: 64 bytes * 4 trits (256) + f16 scale (2B) = 66B
            for (b, chunk) in dst.chunks_exact_mut(256).enumerate() {
                let blk = &src[b * 66..b * 66 + 66];
                let d = f16_to_f32(u16::from_le_bytes([blk[64], blk[65]]));
                for i in 0..64 {
                    let byte = blk[i];
                    chunk[4 * i] = (((byte & 3) as i32) - 1) as f32 * d;
                    chunk[4 * i + 1] = ((((byte >> 2) & 3) as i32) - 1) as f32 * d;
                    chunk[4 * i + 2] = ((((byte >> 4) & 3) as i32) - 1) as f32 * d;
                    chunk[4 * i + 3] = ((((byte >> 6) & 3) as i32) - 1) as f32 * d;
                }
            }
        }
        other => {
            return Err(format!("dequantize_row not yet implemented for {other:?} (n={n})"));
        }
    }
    Ok(())
}

#[inline]
fn q4k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn hsum256(v: __m256) -> f32 {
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    unsafe {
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
        let mut s = hsum256(_mm256_add_ps(acc0, acc1));
        while i < n {
            s += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        s
    }
}

/// Fast row dot product of a GGML-encoded row with `x: &[f32]` (no heap allocation).
pub fn dot_ggml_row(ty: GgmlType, row_bytes: &[u8], x: &[f32]) -> Result<f32, String> {
    let n = x.len();
    match ty {
        GgmlType::F32 => {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            unsafe {
                let ap = row_bytes.as_ptr() as *const f32;
                let bp = x.as_ptr();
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
                let mut s = hsum256(_mm256_add_ps(acc0, acc1));
                while i < n {
                    let v = f32::from_le_bytes([
                        row_bytes[4 * i],
                        row_bytes[4 * i + 1],
                        row_bytes[4 * i + 2],
                        row_bytes[4 * i + 3],
                    ]);
                    s += v * x[i];
                    i += 1;
                }
                return Ok(s);
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            {
                let mut s = 0.0f32;
                for i in 0..n {
                    let v = f32::from_le_bytes([
                        row_bytes[4 * i],
                        row_bytes[4 * i + 1],
                        row_bytes[4 * i + 2],
                        row_bytes[4 * i + 3],
                    ]);
                    s += v * x[i];
                }
                return Ok(s);
            }
        }
        GgmlType::Q4K
        | GgmlType::Q6K
        | GgmlType::Q5K
        | GgmlType::Q3K
        | GgmlType::Q2K
        | GgmlType::Tq1_0
        | GgmlType::Tq2_0 => {
            let bb = ty.block_bytes();
            let mut sum = 0.0f32;
            let mut tmp = [0.0f32; 256];
            for (b, xchunk) in x.chunks_exact(256).enumerate() {
                dequantize_row(ty, &row_bytes[b * bb..(b + 1) * bb], &mut tmp)?;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    sum += dot_f32_avx2(&tmp, xchunk);
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    for i in 0..256 {
                        sum += tmp[i] * xchunk[i];
                    }
                }
            }
            Ok(sum)
        }
        _ => {
            let be = ty.block_elements().max(32);
            let step = if n % be == 0 { be } else { n };
            let mut tmp = vec![0.0f32; step];
            let mut sum = 0.0f32;
            let rb_step = ty.row_bytes(step);
            for (b, xchunk) in x.chunks_exact(step).enumerate() {
                dequantize_row(ty, &row_bytes[b * rb_step..(b + 1) * rb_step], &mut tmp)?;
                #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                unsafe {
                    sum += dot_f32_avx2(&tmp, xchunk);
                }
                #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
                {
                    for i in 0..step {
                        sum += tmp[i] * xchunk[i];
                    }
                }
            }
            Ok(sum)
        }
    }
}

/// Minimal GGUF v3 binary builder for constructing synthetic dense/MoE models in tests and tools.
pub struct GgufWriter {
    kvs: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
    alignment: usize,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    pub fn add_str(&mut self, key: &str, val: &str) {
        let mut b = Vec::with_capacity(8 + val.len());
        b.extend_from_slice(&(val.len() as u64).to_le_bytes());
        b.extend_from_slice(val.as_bytes());
        self.kvs.push((key.to_string(), 8, b));
    }

    pub fn add_u32(&mut self, key: &str, val: u32) {
        self.kvs.push((key.to_string(), 4, val.to_le_bytes().to_vec()));
    }

    pub fn add_f32(&mut self, key: &str, val: f32) {
        self.kvs.push((key.to_string(), 6, val.to_le_bytes().to_vec()));
    }

    pub fn add_bool(&mut self, key: &str, val: bool) {
        self.kvs.push((key.to_string(), 7, vec![val as u8]));
    }

    pub fn add_tensor(&mut self, name: &str, dims: &[u64], ty: GgmlType, data: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dims.to_vec(), ty, data));
    }

    pub fn add_f32_tensor(&mut self, name: &str, dims: &[u64], values: &[f32]) {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor(name, dims, GgmlType::F32, data);
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (k, vtype, vbytes) in &self.kvs {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&vtype.to_le_bytes());
            out.extend_from_slice(vbytes);
        }

        // Compute aligned offsets for each tensor
        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cur = 0usize;
        for (_, _, _, data) in &self.tensors {
            offsets.push(cur as u64);
            cur += data.len();
            let rem = cur % self.alignment;
            if rem != 0 {
                cur += self.alignment - rem;
            }
        }

        for ((name, dims, ty, _), &off) in self.tensors.iter().zip(offsets.iter()) {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&(*ty as u32).to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }

        // Pad header to alignment
        let rem = out.len() % self.alignment;
        if rem != 0 {
            out.resize(out.len() + (self.alignment - rem), 0);
        }
        let data_base = out.len();
        for ((_, _, _, data), &off) in self.tensors.iter().zip(offsets.iter()) {
            let target = data_base + off as usize;
            if out.len() < target {
                out.resize(target, 0);
            }
            out.extend_from_slice(data);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gguf_writer_and_parser_roundtrip_moe_metadata_and_tensors() {
        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen3moe");
        w.add_u32("qwen3moe.embedding_length", 64);
        w.add_u32("qwen3moe.block_count", 2);
        w.add_u32("qwen3moe.attention.head_count", 2);
        w.add_u32("qwen3moe.attention.head_count_kv", 1);
        w.add_u32("qwen3moe.attention.key_length", 32);
        w.add_u32("qwen3moe.context_length", 131072);
        w.add_u32("qwen3moe.feed_forward_length", 128);
        w.add_u32("qwen3moe.expert_count", 4);
        w.add_u32("qwen3moe.expert_used_count", 2);
        w.add_u32("qwen3moe.expert_feed_forward_length", 64);
        w.add_f32("qwen3moe.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_f32("qwen3moe.rope.freq_base", 1_000_000.0);
        w.add_bool("qwen3moe.expert_weights_norm", true);

        let emb = vec![0.25f32; 64 * 16];
        w.add_f32_tensor("token_embd.weight", &[64, 16], &emb);
        let bytes = w.finish();

        let gguf = GgufFile::parse(&bytes).unwrap();
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.arch, "qwen3moe");
        assert_eq!(cfg.vocab_size, 16);
        assert_eq!(cfg.context_length, 131072);
        assert!(cfg.is_moe());
        assert_eq!(cfg.expert_count, 4);
        assert_eq!(cfg.expert_used_count, 2);
        assert_eq!(cfg.expert_ffn_size, 64);
        assert!(cfg.rope_neox);

        let (info, slice) = gguf.tensor_slice(&bytes, "token_embd.weight").unwrap();
        assert_eq!(info.dims, vec![64, 16]);
        let mut row = [0.0f32; 64];
        dequantize_row(info.ty, &slice[..64 * 4], &mut row).unwrap();
        assert_eq!(row[0], 0.25);
        assert_eq!(row[63], 0.25);
    }
}
