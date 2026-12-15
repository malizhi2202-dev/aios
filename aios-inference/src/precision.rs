//! Mixed-precision descriptors covering the full floating-point and integer spectrum:
//! `f32, f16, bf16, f8, f4, f2, int32, int16, int8, int4, int2`.
//! Discriminants `0..=6` are ABI-stable for the CUDA group codecs; new formats append at `7..=10`.
use core::str::FromStr;

/// Discriminants `0..=6` are also used by the CUDA group codecs.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Precision {
    #[default]
    Fp32 = 0,
    Fp16 = 1,
    Bf16 = 2,
    Int8 = 3,
    Fp8 = 4,
    Int4 = 5,
    Fp4 = 6,
    /// 2-bit signed logarithmic float `{-2, -0.5, +0.5, +2}` with f32 group-32 scale (12 B / 32).
    Fp2 = 7,
    /// 2-bit affine integer `q in {0,1,2,3}` with f16 scale + f16 min per group-32 (12 B / 32).
    Int2 = 8,
    /// 16-bit signed symmetric integer `[-32767..32767]` with f32 group-32 scale (68 B / 32).
    Int16 = 9,
    /// 32-bit signed symmetric integer with f32 group-32 scale (132 B / 32).
    Int32 = 10,
}

impl Precision {
    pub const ALL: [Precision; 11] = [
        Self::Fp32,
        Self::Fp16,
        Self::Bf16,
        Self::Fp8,
        Self::Fp4,
        Self::Fp2,
        Self::Int32,
        Self::Int16,
        Self::Int8,
        Self::Int4,
        Self::Int2,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "f32",
            Self::Fp16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8 => "f8",
            Self::Fp4 => "f4",
            Self::Fp2 => "f2",
            Self::Int32 => "int32",
            Self::Int16 => "int16",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
            Self::Int2 => "int2",
        }
    }

    pub const fn group_bytes(self) -> usize {
        match self {
            Self::Fp32 => 128,
            Self::Fp16 | Self::Bf16 => 64,
            Self::Fp8 | Self::Int8 => 32 + 4,
            Self::Fp4 | Self::Int4 => 16 + 4,
            Self::Fp2 | Self::Int2 => 8 + 4,
            Self::Int16 => 64 + 4,
            Self::Int32 => 128 + 4,
        }
    }

    /// True if this precision is supported by the legacy CUDA 7-format group codecs (`0..=6`).
    pub const fn is_cuda_legacy(self) -> bool {
        (self as u8) <= 6
    }
}

impl FromStr for Precision {
    type Err = &'static str;
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match name {
            "fp32" | "f32" => Ok(Self::Fp32),
            "fp16" | "f16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            "fp8" | "f8" => Ok(Self::Fp8),
            "fp4" | "f4" => Ok(Self::Fp4),
            "fp2" | "f2" => Ok(Self::Fp2),
            "int32" | "i32" => Ok(Self::Int32),
            "int16" | "i16" => Ok(Self::Int16),
            "int8" | "i8" => Ok(Self::Int8),
            "int4" | "i4" => Ok(Self::Int4),
            "int2" | "i2" => Ok(Self::Int2),
            _ => Err("expected f32/fp32, f16/fp16, bf16, f8/fp8, f4/fp4, f2/fp2, int32, int16, int8, int4, or int2"),
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvStorage {
    pub key: Precision,
    pub value: Precision,
}
#[allow(non_upper_case_globals)] // Retain the v25 spelling for existing callers.
impl KvStorage {
    pub const Fp32: Self = Self::uniform(Precision::Fp32);
    pub const Fp16: Self = Self::uniform(Precision::Fp16);
    pub const Int8: Self = Self::uniform(Precision::Int8);
    pub const Bf16: Self = Self::uniform(Precision::Bf16);
    pub const Fp8: Self = Self::uniform(Precision::Fp8);
    pub const Fp4: Self = Self::uniform(Precision::Fp4);
    pub const Int4: Self = Self::uniform(Precision::Int4);
    pub const Fp2: Self = Self::uniform(Precision::Fp2);
    pub const Int2: Self = Self::uniform(Precision::Int2);
    pub const Int16: Self = Self::uniform(Precision::Int16);
    pub const Int32: Self = Self::uniform(Precision::Int32);
    pub const fn uniform(dtype: Precision) -> Self {
        Self {
            key: dtype,
            value: dtype,
        }
    }
    pub const fn bytes_per_token(self) -> usize {
        36 * self.layer_bytes()
    }
    pub const fn bytes_per_token_for(self, layers: usize, kv_dim: usize) -> usize {
        let groups = kv_dim / 32;
        layers * groups * (self.key.group_bytes() + self.value.group_bytes())
    }
    pub(crate) const fn layer_bytes(self) -> usize {
        32 * (self.key.group_bytes() + self.value.group_bytes())
    }
    pub const fn codes(self) -> u64 {
        (self.key as u64) | ((self.value as u64) << 8)
    }
}
impl FromStr for KvStorage {
    type Err = &'static str;
    fn from_str(name: &str) -> Result<Self, Self::Err> {
        if let Some((key, value)) = name.split_once('/') {
            Ok(Self {
                key: key.parse()?,
                value: value.parse()?,
            })
        } else {
            Ok(Self::uniform(name.parse()?))
        }
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrecisionPlan {
    pub kv: KvStorage,
    span: Option<(usize, usize, Precision, Precision)>,
}
impl PrecisionPlan {
    pub const fn new(kv: KvStorage) -> Self {
        Self { kv, span: None }
    }
    pub fn with_projections(
        mut self,
        layers: core::ops::Range<usize>,
        weights: Precision,
        activations: Precision,
    ) -> Result<Self, &'static str> {
        if layers.start >= layers.end || layers.end > 36 {
            return Err("expected a nonempty subrange of 0..36");
        }
        self.span = Some((layers.start, layers.end, weights, activations));
        Ok(self)
    }
    pub fn at(self, layer: usize) -> Option<(Precision, Precision)> {
        self.span
            .and_then(|(lo, hi, w, a)| (lo..hi).contains(&layer).then_some((w, a)))
    }
    pub const fn has_override(self) -> bool {
        self.span.is_some()
    }
}
/// K[/V][+W/A[@start..end]]. Without a range, W/A applies to all 36 blocks.
impl FromStr for PrecisionPlan {
    type Err = &'static str;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let Some((kv, rest)) = s.split_once('+') else {
            return Ok(Self::new(s.parse()?));
        };
        let (pair, range) = rest.split_once('@').unwrap_or((rest, "0..36"));
        let (w, a) = pair.split_once('/').ok_or("expected weights/activations")?;
        let (lo, hi) = range.split_once("..").ok_or("expected start..end")?;
        let index = |v: &str| v.parse::<usize>().map_err(|_| "invalid layer index");
        Self::new(kv.parse()?).with_projections(index(lo)?..index(hi)?, w.parse()?, a.parse()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mixed_formats_are_independent_and_count_scale_bytes() {
        let plan = "fp8/int4+bf16/fp16@2..6".parse::<PrecisionPlan>().unwrap();
        assert_eq!(plan.kv.bytes_per_token(), 36 * 32 * (36 + 20));
        assert_eq!(plan.kv.key, Precision::Fp8);
        assert_eq!(plan.kv.value, Precision::Int4);
        assert_eq!(plan.at(1), None);
        assert_eq!(plan.at(2), Some((Precision::Bf16, Precision::Fp16)));
        assert_eq!(plan.at(5), plan.at(2));
        assert_eq!(plan.at(6), None);
        assert_eq!(PrecisionPlan::default().kv, KvStorage::Fp32);
        assert_eq!(PrecisionPlan::default().at(0), None);
        for bad in [
            "",
            "auto",
            "fp4/",
            "int4/fp8/extra",
            "fp8+int4",
            "fp8+fp4/fp16@1..1",
            "fp16+fp16/int8@3..37",
            "fp8+fp16/int4@bad",
            "fp32+foo/bf16",
        ] {
            assert!(bad.parse::<PrecisionPlan>().is_err(), "{bad}");
        }
    }
    #[test]
    fn all_precisions_have_a_physical_layout() {
        for (name, alias, bytes) in [
            ("fp32", "f32", 128),
            ("fp16", "f16", 64),
            ("bf16", "bf16", 64),
            ("fp8", "f8", 36),
            ("fp4", "f4", 20),
            ("fp2", "f2", 12),
            ("int32", "i32", 132),
            ("int16", "i16", 68),
            ("int8", "i8", 36),
            ("int4", "i4", 20),
            ("int2", "i2", 12),
        ] {
            let p = name.parse::<Precision>().unwrap();
            let q = alias.parse::<Precision>().unwrap();
            assert_eq!(p, q);
            assert_eq!(p.group_bytes(), bytes);
            assert_eq!(p.name().parse::<Precision>().unwrap(), p);
            let kv = name.parse::<KvStorage>().unwrap();
            assert_eq!((kv.key, kv.value), (p, p));
            assert_eq!(kv.bytes_per_token(), bytes * 64 * 36);
            assert_eq!(kv.bytes_per_token_for(36, 1024), kv.bytes_per_token());
        }
        assert_eq!(Precision::ALL.len(), 11);
    }
}
