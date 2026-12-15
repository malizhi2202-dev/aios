//! AIOS Native 11-Precision Binary Container (`.aios`).
//!
//! Designed for `<1 ms` zero-copy mmap loading with 64-byte cache-line alignment and
//! per-tensor mixed precision across all 11 [`Precision`] formats
//! (`f32, f16, bf16, f8, f4, f2, int32, int16, int8, int4, int2`).

use crate::mixed::encode_slice;
use crate::precision::Precision;
use std::collections::HashMap;

pub const AIOS_MAGIC: &[u8; 4] = b"AIOS";
pub const AIOS_VERSION: u32 = 1;
const ALIGN: usize = 64;

#[derive(Debug, Clone)]
pub struct AiosTensorMeta {
    pub name: String,
    pub precision: Precision,
    /// Shape `[rows, cols]` for 2D matrices, `[len]` for 1D vectors.
    pub shape: Vec<usize>,
    /// Absolute byte offset in the `.aios` buffer (64-byte aligned).
    pub offset: usize,
    pub byte_len: usize,
}

#[derive(Debug, Clone)]
pub struct AiosFile {
    pub version: u32,
    pub config_json: String,
    pub tensors: HashMap<String, AiosTensorMeta>,
}

fn precision_from_u8(v: u8) -> Result<Precision, String> {
    Precision::ALL
        .iter()
        .copied()
        .find(|&p| p as u8 == v)
        .ok_or_else(|| format!("unknown AIOS precision tag {v}"))
}

impl AiosFile {
    pub fn parse(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 16 || &buf[0..4] != AIOS_MAGIC {
            return Err("invalid AIOS container magic".into());
        }
        let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        if version != AIOS_VERSION {
            return Err(format!("unsupported AIOS container version {version}"));
        }
        let cfg_len = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let n_tensors = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let mut pos = 16usize;
        if pos + cfg_len > buf.len() {
            return Err("AIOS config_json exceeds file size".into());
        }
        let config_json = core::str::from_utf8(&buf[pos..pos + cfg_len])
            .map_err(|_| "non-UTF8 AIOS config_json")?
            .to_string();
        pos += cfg_len;

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            if pos + 2 > buf.len() {
                return Err("EOF reading AIOS tensor name len".into());
            }
            let nlen = u16::from_le_bytes(buf[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            if pos + nlen + 2 > buf.len() {
                return Err("EOF reading AIOS tensor header".into());
            }
            let name = core::str::from_utf8(&buf[pos..pos + nlen])
                .map_err(|_| "non-UTF8 tensor name")?
                .to_string();
            pos += nlen;
            let precision = precision_from_u8(buf[pos])?;
            let ndim = buf[pos + 1] as usize;
            pos += 2;
            if pos + ndim * 8 + 16 > buf.len() {
                return Err("EOF reading AIOS tensor dims/offsets".into());
            }
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize);
                pos += 8;
            }
            let offset = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize;
            let byte_len = u64::from_le_bytes(buf[pos + 8..pos + 16].try_into().unwrap()) as usize;
            pos += 16;
            if offset + byte_len > buf.len() {
                return Err(format!(
                    "AIOS tensor '{name}' range {offset}+{byte_len} > {}",
                    buf.len()
                ));
            }
            tensors.insert(
                name.clone(),
                AiosTensorMeta {
                    name,
                    precision,
                    shape,
                    offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            version,
            config_json,
            tensors,
        })
    }

    pub fn tensor_slice<'a>(
        &self,
        buf: &'a [u8],
        name: &str,
    ) -> Result<(&AiosTensorMeta, &'a [u8]), String> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing AIOS tensor '{name}'"))?;
        Ok((m, &buf[m.offset..m.offset + m.byte_len]))
    }
}

pub struct AiosWriter {
    config_json: String,
    tensors: Vec<(String, Precision, Vec<usize>, Vec<u8>)>,
}

impl AiosWriter {
    pub fn new(config_json: impl Into<String>) -> Self {
        Self {
            config_json: config_json.into(),
            tensors: Vec::new(),
        }
    }

    /// Encode a 1D or 2D `f32` tensor into any of the 11 [`Precision`] formats (group-32 encoded for 2D/divisible-by-32, raw f32 for short 1D norms).
    pub fn add_f32_as(&mut self, name: &str, precision: Precision, shape: &[usize], values: &[f32]) {
        let cols = *shape.last().unwrap_or(&0);
        if cols % 32 == 0 && cols > 0 {
            let rows: usize = shape.iter().take(shape.len().saturating_sub(1)).product::<usize>().max(1);
            let rb = (cols / 32) * precision.group_bytes();
            let mut data = vec![0u8; rows * rb];
            for r in 0..rows {
                encode_slice(
                    precision,
                    &values[r * cols..(r + 1) * cols],
                    &mut data[r * rb..(r + 1) * rb],
                );
            }
            self.tensors
                .push((name.to_string(), precision, shape.to_vec(), data));
        } else {
            let mut data = Vec::with_capacity(values.len() * 4);
            for &v in values {
                data.extend_from_slice(&v.to_le_bytes());
            }
            self.tensors
                .push((name.to_string(), Precision::Fp32, shape.to_vec(), data));
        }
    }

    pub fn finish(&self) -> Vec<u8> {
        let cfg_bytes = self.config_json.as_bytes();
        // Compute exact header size first so payload offsets are 64-byte aligned.
        let mut header_size = 16 + cfg_bytes.len();
        for (name, _, shape, _) in &self.tensors {
            header_size += 2 + name.len() + 2 + shape.len() * 8 + 16;
        }
        let align_up = |x: usize| (x + ALIGN - 1) & !(ALIGN - 1);
        let mut cur = align_up(header_size);
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for (_, _, _, data) in &self.tensors {
            offsets.push(cur);
            cur = align_up(cur + data.len());
        }

        let mut out = Vec::with_capacity(cur);
        out.extend_from_slice(AIOS_MAGIC);
        out.extend_from_slice(&AIOS_VERSION.to_le_bytes());
        out.extend_from_slice(&(cfg_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u32).to_le_bytes());
        out.extend_from_slice(cfg_bytes);

        for ((name, prec, shape, data), &off) in self.tensors.iter().zip(offsets.iter()) {
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.push(*prec as u8);
            out.push(shape.len() as u8);
            for &d in shape {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&(off as u64).to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        }

        for ((_, _, _, data), &off) in self.tensors.iter().zip(offsets.iter()) {
            if out.len() < off {
                out.resize(off, 0);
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
    fn aios_container_supports_all_11_precisions_with_64b_alignment() {
        let mut w = AiosWriter::new(r#"{"model_type":"qwen3"}"#);
        let vals = vec![0.25f32; 64];
        for p in Precision::ALL {
            w.add_f32_as(&format!("t_{}", p.name()), p, &[2, 32], &vals);
        }
        let bytes = w.finish();
        let f = AiosFile::parse(&bytes).unwrap();
        assert_eq!(f.version, AIOS_VERSION);
        for p in Precision::ALL {
            let (m, slice) = f.tensor_slice(&bytes, &format!("t_{}", p.name())).unwrap();
            assert_eq!(m.precision, p);
            assert_eq!(m.offset % 64, 0);
            assert_eq!(slice.len(), 2 * p.group_bytes());
        }
    }
}
