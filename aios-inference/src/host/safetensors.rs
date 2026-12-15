//! Zero-dependency HuggingFace Safetensors (single-file and multi-shard) + `config.json`
//! parser and writer for arbitrary Dense and MoE transformer models.
//!
//! Supported Safetensors dtypes: `F32`, `F16`, `BF16`, `F8_E4M3`, `I8`, `I16`, `I32`, `U8`.

use crate::host::gguf::{GgmlType, ModelConfig};
use crate::mixed::FP8_E4M3_LUT;
use std::collections::HashMap;

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC-8259 JSON parser (enough for Safetensors headers & HF config.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(HashMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&HashMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Num(n) => Some(n),
            _ => None,
        }
    }
    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::Num(n) if n >= 0.0 => Some(n as usize),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\r' | b'\n') {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.i).copied()
    }
    fn parse_val(&mut self) -> Result<JsonVal, String> {
        match self.peek().ok_or("unexpected EOF in JSON")? {
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b'"' => Ok(JsonVal::Str(self.parse_str()?)),
            b't' => {
                self.expect_bytes(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect_bytes(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'n' => {
                self.expect_bytes(b"null")?;
                Ok(JsonVal::Null)
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("unexpected JSON byte '{}' at {}", c as char, self.i)),
        }
    }
    fn expect_bytes(&mut self, lit: &[u8]) -> Result<(), String> {
        self.skip_ws();
        if self.b[self.i..].starts_with(lit) {
            self.i += lit.len();
            Ok(())
        } else {
            Err(format!("expected {:?} at {}", lit, self.i))
        }
    }
    fn parse_str(&mut self) -> Result<String, String> {
        self.skip_ws();
        if self.b.get(self.i) != Some(&b'"') {
            return Err(format!("expected '\"' at {}", self.i));
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            let c = self.b[self.i];
            self.i += 1;
            if c == b'"' {
                return Ok(out);
            }
            if c == b'\\' {
                let esc = *self.b.get(self.i).ok_or("EOF in escape")?;
                self.i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        if self.i + 4 > self.b.len() {
                            return Err("EOF in \\u escape".into());
                        }
                        let hex = core::str::from_utf8(&self.b[self.i..self.i + 4])
                            .map_err(|_| "bad \\u hex")?;
                        let cp = u32::from_str_radix(hex, 16).map_err(|_| "bad \\u hex")?;
                        self.i += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else if c < 0x80 {
                out.push(c as char);
            } else {
                // Multi-byte UTF-8 sequence
                let start = self.i - 1;
                while self.i < self.b.len() && (self.b[self.i] & 0xC0) == 0x80 {
                    self.i += 1;
                }
                let s = core::str::from_utf8(&self.b[start..self.i]).map_err(|_| "invalid UTF-8")?;
                out.push_str(s);
            }
        }
        Err("unterminated JSON string".into())
    }
    fn parse_num(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        let start = self.i;
        while self.i < self.b.len()
            && matches!(
                self.b[self.i],
                b'-' | b'+' | b'0'..=b'9' | b'.' | b'e' | b'E'
            )
        {
            self.i += 1;
        }
        let s = core::str::from_utf8(&self.b[start..self.i]).map_err(|_| "bad number")?;
        let n = s.parse::<f64>().map_err(|_| format!("invalid number '{s}'"))?;
        Ok(JsonVal::Num(n))
    }
    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '['
        let mut arr = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(JsonVal::Arr(arr));
        }
        loop {
            arr.push(self.parse_val()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(JsonVal::Arr(arr));
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.i)),
            }
        }
    }
    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.i += 1; // '{'
        let mut map = HashMap::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let k = self.parse_str()?;
            if self.peek() != Some(b':') {
                return Err(format!("expected ':' at {}", self.i));
            }
            self.i += 1;
            let v = self.parse_val()?;
            map.insert(k, v);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(JsonVal::Obj(map));
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.i)),
            }
        }
    }
}

pub fn parse_json(text: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser {
        b: text.as_bytes(),
        i: 0,
    };
    p.parse_val()
}

// ---------------------------------------------------------------------------
// Safetensors DType, Parser, and Writer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafeDtype {
    F32,
    F16,
    Bf16,
    F8E4M3,
    I8,
    I16,
    I32,
    U8,
}

impl SafeDtype {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::Bf16),
            "F8_E4M3" => Ok(Self::F8E4M3),
            "I8" => Ok(Self::I8),
            "I16" => Ok(Self::I16),
            "I32" => Ok(Self::I32),
            "U8" => Ok(Self::U8),
            other => Err(format!("unsupported safetensors dtype '{other}'")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::F8E4M3 => "F8_E4M3",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::U8 => "U8",
        }
    }

    pub const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::Bf16 | Self::I16 => 2,
            Self::F8E4M3 | Self::I8 | Self::U8 => 1,
        }
    }

    pub fn to_ggml(self) -> Option<GgmlType> {
        match self {
            Self::F32 => Some(GgmlType::F32),
            Self::F16 => Some(GgmlType::F16),
            Self::Bf16 => Some(GgmlType::Bf16),
            Self::I8 => Some(GgmlType::I8),
            Self::I16 => Some(GgmlType::I16),
            Self::I32 => Some(GgmlType::I32),
            Self::F8E4M3 | Self::U8 => None,
        }
    }
}

/// Decode one row of raw Safetensors bytes into `dst`.
pub fn decode_safe_row(dtype: SafeDtype, src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    if let Some(gt) = dtype.to_ggml() {
        return crate::host::gguf::dequantize_row(gt, src, dst);
    }
    match dtype {
        SafeDtype::F8E4M3 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = FP8_E4M3_LUT[src[i] as usize];
            }
        }
        SafeDtype::U8 => {
            for (i, d) in dst.iter_mut().enumerate() {
                *d = src[i] as f32;
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct SafeTensorMeta {
    pub name: String,
    pub dtype: SafeDtype,
    /// PyTorch/HF shape order: `[rows, cols]` for 2D weights, `[n]` for 1D norms.
    pub shape: Vec<usize>,
    /// Byte range `[start, end)` relative to `SafetensorsFile::data_offset`.
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone)]
pub struct SafetensorsFile {
    pub data_offset: usize,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, SafeTensorMeta>,
}

impl SafetensorsFile {
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 8 {
            return Err("safetensors file too short".into());
        }
        let header_len = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or("safetensors header overflow")?;
        if data_offset > buf.len() {
            return Err(format!(
                "safetensors header_len {header_len} exceeds file size {}",
                buf.len()
            ));
        }
        let header_str =
            core::str::from_utf8(&buf[8..data_offset]).map_err(|_| "non-UTF8 safetensors header")?;
        let root = parse_json(header_str)?;
        let obj = root.as_obj().ok_or("safetensors header is not a JSON object")?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();
        for (name, val) in obj {
            if name == "__metadata__" {
                if let Some(m) = val.as_obj() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype = SafeDtype::from_name(
                val.get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("missing dtype for '{name}'"))?,
            )?;
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| format!("missing shape for '{name}'"))?
                .iter()
                .map(|x| x.as_usize().ok_or("non-integer shape dim"))
                .collect::<Result<_, _>>()?;
            let offsets = val
                .get("data_offsets")
                .and_then(|v| v.as_arr())
                .ok_or_else(|| format!("missing data_offsets for '{name}'"))?;
            if offsets.len() != 2 {
                return Err(format!("bad data_offsets for '{name}'"));
            }
            let start = offsets[0].as_usize().ok_or("bad start offset")?;
            let end = offsets[1].as_usize().ok_or("bad end offset")?;
            if data_offset + end > buf.len() || start > end {
                return Err(format!("tensor '{name}' offsets [{start}, {end}) out of bounds"));
            }
            tensors.insert(
                name.clone(),
                SafeTensorMeta {
                    name: name.clone(),
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        Ok(Self {
            data_offset,
            metadata,
            tensors,
        })
    }

    pub fn tensor_slice<'a>(
        &self,
        buf: &'a [u8],
        name: &str,
    ) -> Result<(&SafeTensorMeta, &'a [u8]), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing safetensors tensor '{name}'"))?;
        Ok((meta, &buf[self.data_offset + meta.start..self.data_offset + meta.end]))
    }
}

/// Extract [`ModelConfig`] from a HuggingFace `config.json` string (supports Llama, Qwen2, Qwen3,
/// Qwen3MoE, Mistral, Mixtral, Gemma, Phi3, DeepSeek2, etc.).
pub fn config_from_hf_json(json_str: &str) -> Result<ModelConfig, String> {
    let root = parse_json(json_str)?;
    let arch = root
        .get("model_type")
        .and_then(|v| v.as_str())
        .unwrap_or("llama")
        .to_lowercase()
        .replace('_', "");
    let hidden_size = root
        .get("hidden_size")
        .and_then(|v| v.as_usize())
        .ok_or("config.json missing hidden_size")?;
    let num_layers = root
        .get("num_hidden_layers")
        .and_then(|v| v.as_usize())
        .ok_or("config.json missing num_hidden_layers")?;
    let num_heads = root
        .get("num_attention_heads")
        .and_then(|v| v.as_usize())
        .ok_or("config.json missing num_attention_heads")?;
    let num_kv_heads = root
        .get("num_key_value_heads")
        .and_then(|v| v.as_usize())
        .unwrap_or(num_heads);
    let head_dim = root
        .get("head_dim")
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size / num_heads);
    let vocab_size = root
        .get("vocab_size")
        .and_then(|v| v.as_usize())
        .ok_or("config.json missing vocab_size")?;
    let context_length = root
        .get("max_position_embeddings")
        .and_then(|v| v.as_usize())
        .unwrap_or(4096);
    let ffn_size = root
        .get("intermediate_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(hidden_size * 4);
    let rms_norm_eps = root
        .get("rms_norm_eps")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-5);
    let rope_freq_base = root
        .get("rope_theta")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(10_000.0);
    let rope_dim = head_dim;
    let rope_neox = matches!(
        arch.as_str(),
        "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "gemma" | "gemma2" | "gemma3" | "phi3" | "starcoder2"
    );
    let expert_count = root
        .get("num_experts")
        .or_else(|| root.get("num_local_experts"))
        .or_else(|| root.get("n_routed_experts"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let expert_used_count = root
        .get("num_experts_per_tok")
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let expert_ffn_size = root
        .get("moe_intermediate_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(ffn_size);
    let expert_shared_ffn_size = root
        .get("shared_expert_intermediate_size")
        .and_then(|v| v.as_usize())
        .unwrap_or(0);
    let norm_topk_prob = root
        .get("norm_topk_prob")
        .and_then(|v| v.as_bool())
        .unwrap_or(matches!(arch.as_str(), "qwen3moe" | "qwen2moe" | "mixtral"));

    Ok(ModelConfig {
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

/// Safetensors binary writer (for tests, model conversion, and HF export).
pub struct SafetensorsWriter {
    metadata: Vec<(String, String)>,
    tensors: Vec<(String, SafeDtype, Vec<usize>, Vec<u8>)>,
}

impl Default for SafetensorsWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetensorsWriter {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_meta(&mut self, key: &str, val: &str) {
        self.metadata.push((key.to_string(), val.to_string()));
    }

    pub fn add_tensor(&mut self, name: &str, dtype: SafeDtype, shape: &[usize], data: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dtype, shape.to_vec(), data));
    }

    pub fn add_f32(&mut self, name: &str, shape: &[usize], values: &[f32]) {
        let mut data = Vec::with_capacity(values.len() * 4);
        for &v in values {
            data.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor(name, SafeDtype::F32, shape, data);
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut header = String::from("{");
        let mut first = true;
        if !self.metadata.is_empty() {
            header.push_str("\"__metadata__\":{");
            for (i, (k, v)) in self.metadata.iter().enumerate() {
                if i > 0 {
                    header.push(',');
                }
                header.push('"');
                header.push_str(&escape_json(k));
                header.push_str("\":\"");
                header.push_str(&escape_json(v));
                header.push('"');
            }
            header.push('}');
            first = false;
        }

        let mut offset = 0usize;
        for (name, dtype, shape, data) in &self.tensors {
            if !first {
                header.push(',');
            }
            first = false;
            let end = offset + data.len();
            header.push('"');
            header.push_str(&escape_json(name));
            header.push_str("\":{\"dtype\":\"");
            header.push_str(dtype.name());
            header.push_str("\",\"shape\":[");
            for (i, d) in shape.iter().enumerate() {
                if i > 0 {
                    header.push(',');
                }
                header.push_str(&d.to_string());
            }
            header.push_str("],\"data_offsets\":[");
            header.push_str(&offset.to_string());
            header.push(',');
            header.push_str(&end.to_string());
            header.push_str("]}");
            offset = end;
        }
        header.push('}');

        let hbytes = header.as_bytes();
        let mut out = Vec::with_capacity(8 + hbytes.len() + offset);
        out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
        out.extend_from_slice(hbytes);
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
        }
        out
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safetensors_and_hf_config_roundtrip() {
        let cfg_json = r#"{
            "model_type": "qwen3_moe",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "vocab_size": 32,
            "max_position_embeddings": 131072,
            "intermediate_size": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
        let cfg = config_from_hf_json(cfg_json).unwrap();
        assert_eq!(cfg.arch, "qwen3moe");
        assert!(cfg.is_moe());
        assert_eq!(cfg.context_length, 131072);

        let mut w = SafetensorsWriter::new();
        w.add_meta("format", "pt");
        w.add_f32("model.embed_tokens.weight", &[32, 64], &vec![0.5f32; 32 * 64]);
        let bytes = w.finish();
        let st = SafetensorsFile::parse(&bytes).unwrap();
        assert_eq!(st.metadata.get("format").map(String::as_str), Some("pt"));
        let (meta, slice) = st.tensor_slice(&bytes, "model.embed_tokens.weight").unwrap();
        assert_eq!(meta.shape, vec![32, 64]);
        let mut row = [0.0f32; 64];
        decode_safe_row(meta.dtype, &slice[..64 * 4], &mut row).unwrap();
        assert_eq!(row[0], 0.5);
    }
}
