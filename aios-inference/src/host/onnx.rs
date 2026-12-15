//! Zero-dependency ONNX Protobuf (`ModelProto` / `GraphProto` / `TensorProto`) parser and writer.
//!
//! Supports embedded `raw_data`, typed `float_data`/`int32_data`, external `.onnx_data` tensors
//! (`data_location = EXTERNAL`), and `metadata_props` (including embedded `config_json`).
//! Supported ONNX DataTypes: `FLOAT`, `FLOAT16`, `BFLOAT16`, `FLOAT8E4M3FN`, `INT8`, `UINT8`,
//! `INT16`, `INT32`, `INT4`, `UINT4`.

use crate::host::safetensors::{decode_safe_row, SafeDtype};
use std::collections::HashMap;
use std::path::Path;

#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OnnxDataType {
    Float = 1,
    Uint8 = 2,
    Int8 = 3,
    Int16 = 5,
    Int32 = 6,
    Float16 = 10,
    BFloat16 = 16,
    Float8E4M3Fn = 17,
    Uint4 = 21,
    Int4 = 22,
}

impl OnnxDataType {
    pub fn from_i32(v: i32) -> Result<Self, String> {
        match v {
            1 => Ok(Self::Float),
            2 => Ok(Self::Uint8),
            3 => Ok(Self::Int8),
            5 => Ok(Self::Int16),
            6 => Ok(Self::Int32),
            10 => Ok(Self::Float16),
            16 => Ok(Self::BFloat16),
            17 => Ok(Self::Float8E4M3Fn),
            21 => Ok(Self::Uint4),
            22 => Ok(Self::Int4),
            other => Err(format!("unsupported ONNX TensorProto.data_type {other}")),
        }
    }

    pub fn to_safe_dtype(self) -> Option<SafeDtype> {
        match self {
            Self::Float => Some(SafeDtype::F32),
            Self::Float16 => Some(SafeDtype::F16),
            Self::BFloat16 => Some(SafeDtype::Bf16),
            Self::Float8E4M3Fn => Some(SafeDtype::F8E4M3),
            Self::Int8 => Some(SafeDtype::I8),
            Self::Uint8 => Some(SafeDtype::U8),
            Self::Int16 => Some(SafeDtype::I16),
            Self::Int32 => Some(SafeDtype::I32),
            Self::Uint4 | Self::Int4 => None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum OnnxDataSource {
    /// Byte slice `[start..end)` inside the `.onnx` file itself.
    EmbeddedRaw { start: usize, end: usize },
    /// Decoded `float_data` / `int32_data` repeated fields stored inline.
    InlineF32(Vec<f32>),
    /// External data file (`data_location == 1`), e.g. `model.onnx_data`.
    External {
        location: String,
        offset: usize,
        length: usize,
    },
}

#[derive(Debug, Clone)]
pub struct OnnxTensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data_type: OnnxDataType,
    pub source: OnnxDataSource,
}

impl OnnxTensor {
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product::<usize>().max(1)
    }

    /// Decode the full tensor into `Vec<f32>` (reading external data relative to `base_dir` if needed).
    pub fn decode_all(&self, onnx_bytes: &[u8], base_dir: Option<&Path>) -> Result<Vec<f32>, String> {
        let n = self.num_elements();
        match &self.source {
            OnnxDataSource::InlineF32(v) => Ok(v.clone()),
            OnnxDataSource::EmbeddedRaw { start, end } => {
                decode_onnx_bytes(self.data_type, &onnx_bytes[*start..*end], n)
            }
            OnnxDataSource::External {
                location,
                offset,
                length,
            } => {
                let dir = base_dir.ok_or("external ONNX data requires base_dir")?;
                let p = dir.join(location);
                let mut f = std::fs::File::open(&p)
                    .map_err(|e| format!("open external ONNX data {}: {e}", p.display()))?;
                use std::io::{Read, Seek, SeekFrom};
                f.seek(SeekFrom::Start(*offset as u64))
                    .map_err(|e| format!("seek external ONNX data: {e}"))?;
                let mut raw = vec![0u8; *length];
                f.read_exact(&mut raw)
                    .map_err(|e| format!("read external ONNX data: {e}"))?;
                decode_onnx_bytes(self.data_type, &raw, n)
            }
        }
    }
}

pub fn decode_onnx_bytes(dt: OnnxDataType, raw: &[u8], n: usize) -> Result<Vec<f32>, String> {
    let mut out = vec![0.0f32; n];
    if let Some(sd) = dt.to_safe_dtype() {
        decode_safe_row(sd, raw, &mut out)?;
        return Ok(out);
    }
    match dt {
        OnnxDataType::Uint4 => {
            for i in 0..n {
                let b = raw[i / 2];
                let nib = if i % 2 == 0 { b & 0x0F } else { b >> 4 };
                out[i] = nib as f32;
            }
        }
        OnnxDataType::Int4 => {
            for i in 0..n {
                let b = raw[i / 2];
                let nib = if i % 2 == 0 { b & 0x0F } else { b >> 4 };
                let signed = if (nib & 8) != 0 {
                    (nib as i8) - 16
                } else {
                    nib as i8
                };
                out[i] = signed as f32;
            }
        }
        _ => unreachable!(),
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct OnnxFile {
    pub ir_version: u64,
    pub producer_name: String,
    pub metadata: HashMap<String, String>,
    pub tensors: HashMap<String, OnnxTensor>,
}

// ---------------------------------------------------------------------------
// Zero-dependency Protobuf wire decoder
// ---------------------------------------------------------------------------

struct Pb<'a> {
    buf: &'a [u8],
    base_offset: usize,
    pos: usize,
}

impl<'a> Pb<'a> {
    fn new(buf: &'a [u8], base_offset: usize) -> Self {
        Self {
            buf,
            base_offset,
            pos: 0,
        }
    }
    fn eof(&self) -> bool {
        self.pos >= self.buf.len()
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut res = 0u64;
        let mut shift = 0u32;
        while self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            res |= ((b & 0x7F) as u64) << shift;
            if (b & 0x80) == 0 {
                return Ok(res);
            }
            shift += 7;
            if shift >= 64 {
                return Err("protobuf varint overflow".into());
            }
        }
        Err("unexpected EOF in varint".into())
    }
    fn bytes(&mut self) -> Result<(usize, &'a [u8]), String> {
        let len = self.varint()? as usize;
        let end = self.pos.checked_add(len).ok_or("protobuf len overflow")?;
        if end > self.buf.len() {
            return Err("protobuf length-delimited field exceeds buffer".into());
        }
        let abs_start = self.base_offset + self.pos;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok((abs_start, s))
    }
    fn fixed32(&mut self) -> Result<[u8; 4], String> {
        if self.pos + 4 > self.buf.len() {
            return Err("EOF in fixed32".into());
        }
        let arr: [u8; 4] = self.buf[self.pos..self.pos + 4].try_into().unwrap();
        self.pos += 4;
        Ok(arr)
    }
    fn skip(&mut self, wire_type: u64) -> Result<(), String> {
        match wire_type {
            0 => {
                self.varint()?;
            }
            1 => {
                if self.pos + 8 > self.buf.len() {
                    return Err("EOF in fixed64".into());
                }
                self.pos += 8;
            }
            2 => {
                self.bytes()?;
            }
            5 => {
                self.fixed32()?;
            }
            other => return Err(format!("unknown protobuf wire type {other}")),
        }
        Ok(())
    }
}

fn parse_kv_entry(buf: &[u8]) -> Result<(String, String), String> {
    let mut pb = Pb::new(buf, 0);
    let mut k = String::new();
    let mut v = String::new();
    while !pb.eof() {
        let tag = pb.varint()?;
        let field = tag >> 3;
        let wt = tag & 7;
        match (field, wt) {
            (1, 2) => k = String::from_utf8_lossy(pb.bytes()?.1).into_owned(),
            (2, 2) => v = String::from_utf8_lossy(pb.bytes()?.1).into_owned(),
            _ => pb.skip(wt)?,
        }
    }
    Ok((k, v))
}

fn parse_tensor_proto(buf: &[u8], base_offset: usize) -> Result<OnnxTensor, String> {
    let mut pb = Pb::new(buf, base_offset);
    let mut dims = Vec::new();
    let mut data_type = OnnxDataType::Float;
    let mut name = String::new();
    let mut raw_range: Option<(usize, usize)> = None;
    let mut float_data = Vec::new();
    let mut int32_data = Vec::new();
    let mut data_location = 0u64;
    let mut ext_kv: HashMap<String, String> = HashMap::new();

    while !pb.eof() {
        let tag = pb.varint()?;
        let field = tag >> 3;
        let wt = tag & 7;
        match (field, wt) {
            (1, 0) => dims.push(pb.varint()? as usize),
            (1, 2) => {
                let (_, sub) = pb.bytes()?;
                let mut sp = Pb::new(sub, 0);
                while !sp.eof() {
                    dims.push(sp.varint()? as usize);
                }
            }
            (2, 0) => data_type = OnnxDataType::from_i32(pb.varint()? as i32)?,
            (4, 5) => float_data.push(f32::from_le_bytes(pb.fixed32()?)),
            (4, 2) => {
                let (_, sub) = pb.bytes()?;
                for ch in sub.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes(ch.try_into().unwrap()));
                }
            }
            (5, 0) => int32_data.push(pb.varint()? as i32),
            (5, 2) => {
                let (_, sub) = pb.bytes()?;
                let mut sp = Pb::new(sub, 0);
                while !sp.eof() {
                    int32_data.push(sp.varint()? as i32);
                }
            }
            (8, 2) => name = String::from_utf8_lossy(pb.bytes()?.1).into_owned(),
            (9, 2) => {
                let (abs_start, slice) = pb.bytes()?;
                raw_range = Some((abs_start, abs_start + slice.len()));
            }
            (13, 2) => {
                let (_, sub) = pb.bytes()?;
                let (k, v) = parse_kv_entry(sub)?;
                ext_kv.insert(k, v);
            }
            (14, 0) => data_location = pb.varint()?,
            _ => pb.skip(wt)?,
        }
    }

    let source = if data_location == 1 {
        let location = ext_kv
            .remove("location")
            .ok_or_else(|| format!("ONNX external tensor '{name}' missing location"))?;
        let offset = ext_kv
            .get("offset")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let length = ext_kv
            .get("length")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        OnnxDataSource::External {
            location,
            offset,
            length,
        }
    } else if let Some((start, end)) = raw_range {
        OnnxDataSource::EmbeddedRaw { start, end }
    } else if !float_data.is_empty() {
        OnnxDataSource::InlineF32(float_data)
    } else if !int32_data.is_empty() {
        OnnxDataSource::InlineF32(int32_data.into_iter().map(|v| v as f32).collect())
    } else {
        OnnxDataSource::InlineF32(Vec::new())
    };

    Ok(OnnxTensor {
        name,
        dims,
        data_type,
        source,
    })
}

impl OnnxFile {
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        let mut pb = Pb::new(buf, 0);
        let mut ir_version = 0u64;
        let mut producer_name = String::new();
        let mut metadata = HashMap::new();
        let mut tensors = HashMap::new();

        while !pb.eof() {
            let tag = pb.varint()?;
            let field = tag >> 3;
            let wt = tag & 7;
            match (field, wt) {
                (1, 0) => ir_version = pb.varint()?,
                (2, 2) => producer_name = String::from_utf8_lossy(pb.bytes()?.1).into_owned(),
                (7, 2) => {
                    let (g_base, g_slice) = pb.bytes()?;
                    let mut gp = Pb::new(g_slice, g_base);
                    while !gp.eof() {
                        let gtag = gp.varint()?;
                        let gfield = gtag >> 3;
                        let gwt = gtag & 7;
                        if gfield == 5 && gwt == 2 {
                            let (t_base, t_slice) = gp.bytes()?;
                            let tensor = parse_tensor_proto(t_slice, t_base)?;
                            if !tensor.name.is_empty() {
                                tensors.insert(tensor.name.clone(), tensor);
                            }
                        } else {
                            gp.skip(gwt)?;
                        }
                    }
                }
                (14, 2) => {
                    let (_, sub) = pb.bytes()?;
                    let (k, v) = parse_kv_entry(sub)?;
                    metadata.insert(k, v);
                }
                _ => pb.skip(wt)?,
            }
        }

        if tensors.is_empty() {
            return Err("ONNX file contains no TensorProto initializers".into());
        }

        Ok(Self {
            ir_version,
            producer_name,
            metadata,
            tensors,
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-dependency ONNX Protobuf Writer (for tests & model export)
// ---------------------------------------------------------------------------

fn write_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn write_len_field(out: &mut Vec<u8>, field: u64, bytes: &[u8]) {
    write_varint(out, (field << 3) | 2);
    write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

pub struct OnnxWriter {
    metadata: Vec<(String, String)>,
    tensors: Vec<(String, OnnxDataType, Vec<usize>, Vec<u8>)>,
}

impl Default for OnnxWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl OnnxWriter {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_meta(&mut self, key: &str, val: &str) {
        self.metadata.push((key.to_string(), val.to_string()));
    }

    pub fn add_tensor(&mut self, name: &str, dt: OnnxDataType, dims: &[usize], raw: Vec<u8>) {
        self.tensors
            .push((name.to_string(), dt, dims.to_vec(), raw));
    }

    pub fn add_f32(&mut self, name: &str, dims: &[usize], values: &[f32]) {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor(name, OnnxDataType::Float, dims, raw);
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut graph = Vec::new();
        for (name, dt, dims, raw) in &self.tensors {
            let mut tp = Vec::new();
            for &d in dims {
                write_varint(&mut tp, (1 << 3) | 0);
                write_varint(&mut tp, d as u64);
            }
            write_varint(&mut tp, (2 << 3) | 0);
            write_varint(&mut tp, *dt as u64);
            write_len_field(&mut tp, 8, name.as_bytes());
            write_len_field(&mut tp, 9, raw);
            write_len_field(&mut graph, 5, &tp);
        }

        let mut model = Vec::new();
        write_varint(&mut model, (1 << 3) | 0);
        write_varint(&mut model, 9); // ir_version = 9
        write_len_field(&mut model, 2, b"aios-inference");
        write_len_field(&mut model, 7, &graph);
        for (k, v) in &self.metadata {
            let mut kv = Vec::new();
            write_len_field(&mut kv, 1, k.as_bytes());
            write_len_field(&mut kv, 2, v.as_bytes());
            write_len_field(&mut model, 14, &kv);
        }
        model
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_writer_and_parser_roundtrip() {
        let mut w = OnnxWriter::new();
        w.add_meta("config_json", "{\"model_type\":\"qwen3\"}");
        w.add_f32("model.norm.weight", &[4], &[1.0, 2.0, -3.0, 4.5]);
        let bytes = w.finish();

        let onnx = OnnxFile::parse(&bytes).unwrap();
        assert_eq!(onnx.ir_version, 9);
        assert_eq!(onnx.producer_name, "aios-inference");
        assert_eq!(
            onnx.metadata.get("config_json").map(String::as_str),
            Some("{\"model_type\":\"qwen3\"}")
        );
        let t = onnx.tensors.get("model.norm.weight").unwrap();
        assert_eq!(t.dims, vec![4]);
        let vals = t.decode_all(&bytes, None).unwrap();
        assert_eq!(vals, vec![1.0, 2.0, -3.0, 4.5]);
    }
}
