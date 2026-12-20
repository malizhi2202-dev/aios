//! Optional CUDA service path. One workspace-aware page table in Rust, one KV store per runtime.
use super::*;
use crate::host::{KvStorage, Precision, PrecisionPlan};
use crate::{
    Position,
    shared::{CHAT_PREFIX, EMB, layers, rotation},
};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
const KV_TOKEN: usize = 36 * KvStorage::Fp32.layer_bytes();
// Q/K/V, gate/up and compact head winners are live in disjoint phases.
// Two 7.125 MiB activations fit in 15 MiB. Reserve the recovered
// MiB for the fixed chat KV so private page capacity is unchanged.
const UP_OFFSET: usize = 15 * M / 2;
const META_OFFSET: usize = 2 * UP_OFFSET;
const TEMPLATE_BUDGET: usize = M;
const _: () = assert!(192 * 9728 * 4 <= UP_OFFSET);
const _: () = assert!(CHAT_PREFIX.len() * KvStorage::Fp32.bytes_per_token() <= TEMPLATE_BUDGET);
const HIDDEN_OFFSET: usize = META_OFFSET + M;
const PACKED_OFFSET: usize = HIDDEN_OFFSET + 2 * M;
const _: () = assert!(crate::MAX_TENSOR_CONCURRENT * (151648 / 16) * 8 <= META_OFFSET);
const _: () = assert!(crate::MAX_TENSOR_CONCURRENT * 2560 * 4 <= 2 * M);

impl KvStorage {
    fn capacity(self, requested: usize, available: usize) -> Result<usize, String> {
        use crate::shared::{CTX, PAGE};
        let limit = (available / self.bytes_per_token() / PAGE) * PAGE;
        // Preserve full-length capacity on existing deployments. Wide servers
        // reserve at least 64 positions per slot and charge rounded pages on submit.
        let minimum = if requested <= 48 * CTX {
            requested
        } else {
            requested / 2
        };
        if limit < minimum {
            return Err("Insufficient CUDA budget for resident KV".into());
        }
        Ok(requested.min(limit))
    }
}

#[test]
fn int8_kv_includes_both_scale_tables_in_each_physical_page() {
    let kv = "int8".parse::<KvStorage>().unwrap();
    assert_eq!(kv, KvStorage::Int8);
    assert!(matches!(KvStorage::default(), KvStorage::Fp32));
    assert!("bad".parse::<KvStorage>().is_err());
    assert_eq!(kv.bytes_per_token(), 81 * 1024);
    let bytes = 16384 * kv.bytes_per_token();
    assert_eq!(kv.capacity(16384, bytes).unwrap(), 16384);
    assert_eq!(kv.capacity(16384, bytes - 1).unwrap(), 16380);
    assert!(kv.capacity(16384, bytes / 2 - 1).is_err());
}

#[test]
fn half_kv_doubles_physical_capacity_without_changing_page_indices() {
    let bytes = 8192 * KV_TOKEN;
    assert_eq!(KvStorage::Fp16.layer_bytes(), 4096);
    assert_eq!(KvStorage::Fp32.layer_bytes(), 8192);
    assert_eq!(KvStorage::Fp16.capacity(16384, bytes).unwrap(), 16384);
    assert_eq!(KvStorage::Fp16.capacity(16384, bytes - 1).unwrap(), 16380);
    assert_eq!(KvStorage::Fp32.capacity(16384, bytes).unwrap(), 8192);
    assert!(KvStorage::Fp16.capacity(16384, bytes / 2 - 1).is_err());
}

#[test]
fn wide_pool_rounds_down_and_keeps_legacy_capacity() {
    assert_eq!(
        KvStorage::Fp32
            .capacity(16384, 11007 * KV_TOKEN + 1)
            .unwrap(),
        11004
    );
    assert_eq!(
        KvStorage::Fp32.capacity(8192, 11007 * KV_TOKEN).unwrap(),
        8192
    );
    assert!(KvStorage::Fp32.capacity(6144, 6144 * KV_TOKEN - 1).is_err());
    assert!(
        KvStorage::Fp32
            .capacity(16384, 8192 * KV_TOKEN - 1)
            .is_err()
    );
}

// Packed weights are prepared once and reused across prompt and decode steps.
// Tensor keys use GGUF byte offsets, dimensions and quantization. Only the
// tiled representation is kept in VRAM. Norm scales are copied separately.
struct Tensor {
    plan: PrecisionPlan,
    convert: Handle,
    fp8: Option<Handle>,
    half: Handle,
    integer: Handle,
    converted_norm: Handle,
    converted_attention: Handle,
    mixed: Handle,
    converted_bytes: u64,
    input: Handle,
    embedding: Handle,
    qkv8: Handle,
    attention: [Handle; 8],
    norm: Handle,
    #[cfg(test)]
    head: Handle,
    head_input: Handle,
    compact: [Handle; 9],
    compact_partial: Handle,
    wide: bool,
    kernels: [[Handle; 2]; 9],
    paired: [[Handle; 2]; 2],
    workspace: u64,
    norms: u64,
    matrices: std::collections::HashMap<(u64, u64, u64, u64), u64>,
    bytes: usize,
    head_bytes: u64,
    layer_bytes: u64,
}
impl Tensor {
    // Query the same device retained by Device::new. Older devices keep the
    // sm_80 decode-to-FP32 path and never load the compute_89 module.
    fn load_fp8(d: &mut Device) -> Result<Option<Handle>, String> {
        const MAJOR: i32 = 75;
        const MINOR: i32 = 76;
        let (mut major, mut minor) = (0, 0);
        check!((d.driver.cuDeviceGetAttribute)(&mut major, MAJOR, 0));
        check!((d.driver.cuDeviceGetAttribute)(&mut minor, MINOR, 0));
        if (major, minor) < (8, 9) {
            return Ok(None);
        }
        let source = CString::new(include_str!("fp8.ptx")).unwrap();
        check!((d.driver.cuModuleLoadData)(
            &mut d.fp8_module,
            source.as_ptr().cast()
        ));
        let mut f = std::ptr::null_mut();
        check!((d.driver.cuModuleGetFunction)(
            &mut f,
            d.fp8_module,
            c"fp8_project".as_ptr()
        ));
        Ok(Some(f))
    }
    fn new(
        d: &mut Device,
        data: &[u8],
        plan: PrecisionPlan,
        kv_tokens: usize,
    ) -> Result<Self, String> {
        if !plan.kv.key.is_cuda_legacy()
            || !plan.kv.value.is_cuda_legacy()
            || (0..36).any(|i| {
                plan.at(i)
                    .is_some_and(|(w, a)| !w.is_cuda_legacy() || !a.is_cuda_legacy())
            })
        {
            return Err("CUDA tensor path only supports f32/f16/bf16/f8/f4/int8/int4; use CPU mixed engine for f2/int2/int16/int32".into());
        }
        let fp8 = if (0..36).any(|i| plan.at(i) == Some((Precision::Fp8, Precision::Fp8))) {
            let kernel = Self::load_fp8(d)?;
            eprintln!(
                "fp8_projection={}",
                if kernel.is_some() {
                    "e4m3_mma"
                } else {
                    "decoded_fp32"
                }
            );
            kernel
        } else {
            None
        };
        let get = |name: &std::ffi::CStr| -> Result<Handle, String> {
            let mut f = std::ptr::null_mut();
            check!((d.driver.cuModuleGetFunction)(
                &mut f,
                d.extra,
                name.as_ptr()
            ));
            Ok(f)
        };
        let pack = get(c"tile_weights")?;
        let transcode = get(c"convert_matrix")?;
        let mut t = Self {
            plan,
            fp8,
            converted_bytes: 0,
            convert: get(c"convert_input")?,
            half: get(c"half_project")?,
            integer: get(c"integer_project")?,
            converted_norm: get(c"converted_norm")?,
            converted_attention: get(c"converted_attention")?,
            mixed: get(c"mixed_project")?,
            input: get(c"tile_input")?,
            embedding: get(c"embed_six")?,
            qkv8: get(c"qkv8")?,
            attention: [
                get(c"direct_input")?,
                get(c"grouped_input")?,
                get(c"half_input")?,
                get(c"int8_input")?,
                get(c"mixed_input")?,
                get(c"direct_half")?,
                get(c"direct_int8")?,
                get(c"narrow_input")?,
            ],
            norm: get(c"rms_input")?,
            #[cfg(test)]
            head: get(c"prepare_heads")?,
            head_input: get(c"head_input")?,
            compact: [
                get(c"head8")?,
                get(c"head16")?,
                get(c"head32")?,
                get(c"head48")?,
                get(c"head64")?,
                get(c"head40")?,
                get(c"head80")?,
                get(c"head96")?,
                get(c"head128")?,
            ],
            compact_partial: get(c"compact_partial")?,
            wide: true,
            paired: [
                [get(c"four_pair80")?, get(c"six_pair80")?],
                [get(c"four_pair96")?, get(c"six_pair96")?],
            ],
            kernels: [
                [get(c"four8")?, get(c"six8")?],
                [get(c"four16")?, get(c"six16")?],
                [get(c"four32")?, get(c"six32")?],
                [get(c"four48")?, get(c"six48")?],
                [get(c"four64")?, get(c"six64")?],
                [get(c"four40")?, get(c"six40")?],
                [get(c"four80")?, get(c"six80")?],
                [get(c"four96")?, get(c"six96")?],
                [get(c"four128")?, get(c"six128")?],
            ],
            workspace: 0,
            norms: 0,
            matrices: Default::default(),
            bytes: 0,
            head_bytes: 0,
            layer_bytes: 0,
        };
        // Reusable 15 MiB scratch, 1 MiB metadata, 2 MiB hidden, 3 MiB packed input.
        let work = PACKED_OFFSET + if plan.has_override() { 8 * M } else { 3 * M };

        let mut norms = Vec::new();
        let mut jobs = vec![(EMB, 2560, 151648, true, None)];
        for (layer, off, six, gate, down) in layers() {
            for (rel, n) in [
                (1474560, 512),
                (13281792, 512),
                (1475072, 10240),
                (gate + 14008320, 10240),
            ] {
                norms.extend_from_slice(&data[off + rel..][..n]);
            }
            for (offset, c, r, is6) in [
                (7383552, 2560, 4096, false),
                (0, 2560, 1024, false),
                (13282304, 2560, 1024, six),
                (1485312, 4096, 2560, false),
                (gate, 2560, 9728, false),
                (gate + 14018560, 2560, 9728, false),
                (down, 9728, 2560, six),
            ] {
                jobs.push((off + offset, c, r, is6, plan.at(layer)));
            }
        }
        assert_eq!(norms.len(), 36 * 21504);
        norms.extend_from_slice(&data[EMB - 10240..EMB]);
        // Reject an oversized plan before copying or converting any weights.
        let size_for = |c: usize, r: usize, is6: bool, format: Option<(Precision, Precision)>| {
            if let Some((weight, _)) = format {
                c * r / 32 * weight.group_bytes()
            } else {
                c / 256 * r * if is6 { 210 } else { 144 }
            }
        };
        let weights = jobs
            .iter()
            .map(|&(_, c, r, is6, format)| size_for(c, r, is6, format))
            .sum::<usize>()
            + norms.len();
        let available = d.remaining.saturating_sub(work + weights + TEMPLATE_BUDGET);
        if plan.kv.capacity(kv_tokens, available).is_err() {
            return Err(format!(
                "Precision plan exceeds CUDA budget: weights={weights}, workspace={work}, KV available={available}, budget={} bytes. Reduce the layer range or KV precision.",
                d.remaining
            ));
        }
        t.workspace = d.alloc(work)?;
        d.remaining -= work;
        t.norms = d.cache(&norms)?;
        t.bytes += norms.len();
        for (offset, c, r, is6, format) in jobs {
            let size = size_for(c, r, is6, format);
            if format.is_some() {
                t.converted_bytes += size as u64;
            }
            let ptr = d.alloc(size)?;
            d.remaining -= size;
            let w = offset as u64;
            t.bytes += size;
            if offset == EMB {
                t.head_bytes += size as u64;
            } else {
                t.layer_bytes += size as u64;
            }
            let stride = c / 256 * if is6 { 210 } else { 144 };
            // Stage whole 16-row tiles in the otherwise idle forward workspace.
            let chunk = work / stride / 16 * 16;
            for begin in (0..r).step_by(chunk) {
                let count = chunk.min(r - begin);
                let raw = &data[offset + begin * stride..][..count * stride];
                check!((d.driver.cuMemcpyHtoD_v2)(
                    t.workspace,
                    raw.as_ptr(),
                    raw.len()
                ));
                let dst = ptr + (begin * (size / r)) as u64;
                if let Some((weight, _)) = format {
                    d.launch(
                        transcode,
                        count * c / 256,
                        256,
                        &mut [
                            t.workspace,
                            dst,
                            c as u64,
                            count as u64,
                            is6 as u64,
                            weight as u64,
                        ],
                    )?;
                } else {
                    d.launch(
                        pack,
                        count * c / (16 * 32 * 4),
                        256,
                        &mut [t.workspace, dst, c as u64, count as u64, is6 as u64],
                    )?;
                }
            }
            t.matrices
                .insert((w, c as u64, r as u64, if is6 { 14 } else { 12 }), ptr);
        }
        check!((d.driver.cuStreamSynchronize)(std::ptr::null_mut()));
        Ok(t)
    }
    fn embed(&self, d: &Device, ids: u64, hidden: u64, count: usize) -> Result<(), String> {
        let table = self.matrices[&(EMB as u64, 2560, 151648, 14)];
        d.launch(self.embedding, count * 10, 256, &mut [table, ids, hidden])
    }
    fn gather_packed(
        &self,
        d: &Device,
        hidden: u64,
        indices: u64,
        count: usize,
    ) -> Result<(), String> {
        assert!((1..=crate::MAX_TENSOR_CONCURRENT).contains(&count));
        let dst = self.workspace + PACKED_OFFSET as u64;
        d.launch(
            self.head_input,
            self.padded_groups(count) * 8,
            256,
            &mut [hidden, indices, self.norms + 36 * 21504, dst, count as u64],
        )
    }
    #[cfg(test)]
    fn gather(&self, d: &Device, hidden: u64, indices: u64, count: usize) -> Result<(), String> {
        assert!((1..=crate::MAX_TENSOR_CONCURRENT).contains(&count));
        d.launch(
            self.head,
            count,
            256,
            &mut [hidden, indices, self.norms + 36 * 21504, d.x],
        )
    }
    fn mat(
        &self,
        d: &Device,
        w: u64,
        x: u64,
        y: u64,
        c: u64,
        r: u64,
        ty: u64,
        b: usize,
    ) -> Result<(), String> {
        self.prepare(d, x, c, b)?;
        self.project(d, w, y, c, r, ty, b)
    }
    fn prepare(&self, d: &Device, x: u64, c: u64, b: usize) -> Result<(), String> {
        self.pack_input(d, x, 0, c, b)
    }
    fn pack_input(&self, d: &Device, x: u64, up: u64, c: u64, b: usize) -> Result<(), String> {
        let input = self.workspace + PACKED_OFFSET as u64;
        // Pad partial blocks once here. The projection inner loop can then
        // run every MMA column without per-group bounds checks.
        let groups = self.padded_groups(b);
        assert!(groups * (c as usize / 32) * 320 <= 3 * M);
        d.launch(
            self.input,
            c as usize / 32 * groups,
            256,
            &mut [x, input, c, b as u64, up],
        )
    }
    fn attention_input(
        &self,
        d: &Device,
        q: u64,
        kv: u64,
        meta: u64,
        b: usize,
        grouped: bool,
        storage: KvStorage,
    ) -> Result<(), String> {
        let (index, heads) = match (storage, grouped) {
            (KvStorage::Fp16, false) => (5, 32),
            (KvStorage::Int8, false) => (6, 32),
            (KvStorage::Fp16, _) => (2, 8),
            (KvStorage::Int8, _) => (3, 8),
            (KvStorage::Fp32, true) if b <= 8 => (7, 8),
            (KvStorage::Fp32, true) => (1, 8),
            (KvStorage::Fp32, false) => (0, 32),
            _ => (4, 8),
        };
        let input = self.workspace + PACKED_OFFSET as u64;
        d.launch(
            self.attention[index],
            self.padded_groups(b) * 8 * heads,
            128,
            &mut [q, kv, meta, input, b as u64, storage.codes()],
        )
    }
    fn padded_groups(&self, b: usize) -> usize {
        let actual = b.div_ceil(8);
        actual.next_multiple_of(self.projection_shape(actual).1)
    }
    fn norm_input(
        &self,
        d: &Device,
        hidden: u64,
        scale: u64,
        residual: u64,
        b: usize,
    ) -> Result<(), String> {
        let input = self.workspace + PACKED_OFFSET as u64;
        d.launch(
            self.norm,
            self.padded_groups(b) * 8,
            256,
            &mut [hidden, input, scale, residual, b as u64],
        )
    }
    fn projection_shape(&self, groups: usize) -> (usize, usize) {
        match groups {
            1 => (0, 1),
            2 => (1, 2),
            5 if self.wide => (5, 5),
            7..=8 if self.wide => (4, 8),
            9..=10 | 17..=20 if self.wide => (6, 10),
            11..=12 | 21..=24 if self.wide => (7, 12),
            13..=16 if self.wide => (8, 16),
            5 | 6 => (3, 6),
            _ => (2, 4),
        }
    }
    // The alternate input is row-major. It never aliases the original packed
    // tensor tiles in a single projection. Gate and up still share one input.
    fn convert_input(
        &self,
        d: &Device,
        x: u64,
        up: u64,
        cols: usize,
        b: usize,
        a: Precision,
    ) -> Result<(), String> {
        assert!(b <= 192 && cols <= 9728 && cols % 256 == 0);
        let dst = self.workspace + PACKED_OFFSET as u64;
        d.launch(
            self.convert,
            b * cols / 256,
            256,
            &mut [x, dst, up, a as u64],
        )
    }
    // The pinned model has 4096 Q channels and 1024 K/V channels.
    // Keep separate destinations so rotation needs no extra scatter.
    fn qkv(&self, d: &Device, outputs: [(u64, u64, u64, u64); 3], b: usize) -> Result<(), String> {
        let [
            (_, oq, 4096, 12),
            (_, ok, 1024, 12),
            (_, ov, 1024, kind @ (12 | 14)),
        ] = outputs
        else {
            unreachable!("unexpected packed QKV shape")
        };
        assert!((1..=8).contains(&b));
        let [q, k, v] = outputs.map(|(w, _, rows, ty)| self.matrices[&(w, 2560, rows, ty)]);
        let input = self.workspace + PACKED_OFFSET as u64;
        d.launch(
            self.qkv8,
            (4096 + 1024 + 1024) / 16,
            256,
            &mut [q, k, v, input, oq, ok, ov, kind, b as u64],
        )
    }
    fn project_as(
        &self,
        d: &Device,
        [w, y, c, r, ty]: [u64; 5],
        b: usize,
        format: Option<(Precision, Precision)>,
    ) -> Result<(), String> {
        let Some((wf, af)) = format else {
            return self.project(d, w, y, c, r, ty, b);
        };
        let addr = self.matrices[&(w, c, r, ty)];
        let input = self.workspace + PACKED_OFFSET as u64;
        let native = wf == af && matches!(wf, Precision::Fp16 | Precision::Bf16);
        let exact_i8 = |v| matches!(v, Precision::Int8 | Precision::Int4 | Precision::Fp4);
        let (kernel, rows) = if exact_i8(wf) && exact_i8(af) {
            (self.integer, 16)
        } else if wf == Precision::Fp8 && af == Precision::Fp8 {
            self.fp8.map_or((self.mixed, 8), |kernel| (kernel, 16))
        } else if native {
            (self.half, 16)
        } else {
            (self.mixed, 8)
        };
        d.launch(
            kernel,
            b.div_ceil(8) * r as usize / rows,
            256,
            &mut [addr, input, y, c, r, b as u64, wf as u64, af as u64],
        )
    }
    fn project(
        &self,
        d: &Device,
        w: u64,
        y: u64,
        c: u64,
        r: u64,
        ty: u64,
        b: usize,
    ) -> Result<(), String> {
        let addr = self.matrices[&(w, c, r, ty)];
        let input = self.workspace + PACKED_OFFSET as u64;
        let groups = b.div_ceil(8);
        // Reuse the same weights for up to sixteen groups of eight columns.
        let (shape, per_tile) = self.projection_shape(groups);
        let tiles = groups.div_ceil(per_tile);
        let kernels = match (tiles, per_tile) {
            (2, 10) => self.paired[0],
            (2, 12) => self.paired[1],
            _ => self.kernels[shape],
        };
        let f = kernels[(ty == 14) as usize];
        d.launch(
            f,
            tiles * r as usize / 16,
            256,
            &mut [addr, input, y, c, r, b as u64],
        )
    }
}
enum Inputs<'a> {
    Hidden(&'a [f32]),
    Tokens(&'a [u32]),
}
pub struct Resident {
    #[cfg(test)]
    head_source: std::cell::Cell<(u64, u64, usize)>,
    tensor: Option<Tensor>,
    weights: u64,
    cache: u64,
    kv_tokens: usize,
    template: bool,
    storage: KvStorage,
    owner: u64,
    packed: bool,
    pack: Handle,
    packed_head: Handle,
    matrices: [[Handle; 2]; 3],
    rms: Handle,
    rotate: Handle,
    attend: Handle,
    grouped: Handle,
    gate: Handle,
    residual: Handle,
    partial: Handle,
    top: Handle,
}
impl Resident {
    #[cfg(test)]
    pub fn new(
        d: &mut Device,
        data: &[u8],
        packed: bool,
        tensor: bool,
        kv_tokens: usize,
    ) -> Result<Self, String> {
        Self::with_kv(d, data, packed, tensor, kv_tokens, PrecisionPlan::default())
    }
    pub fn with_kv(
        d: &mut Device,
        data: &[u8],
        packed: bool,
        tensor: bool,
        kv_tokens: usize,
        plan: PrecisionPlan,
    ) -> Result<Self, String> {
        let storage = plan.kv;
        let kv_bytes = kv_tokens
            .checked_mul(storage.bytes_per_token())
            .ok_or("invalid KV capacity")?;
        if d.capacity < 4 * M || (!tensor && d.remaining.saturating_sub(data.len()) < kv_bytes) {
            return Err("Insufficient CUDA budget for resident KV".into());
        }
        let source = CString::new(include_str!("resident.ptx")).unwrap();
        check!((d.driver.cuModuleLoadData)(
            &mut d.extra,
            source.as_ptr().cast()
        ));
        let get = |name: &std::ffi::CStr| -> Result<Handle, String> {
            let mut f = std::ptr::null_mut();
            check!((d.driver.cuModuleGetFunction)(
                &mut f,
                d.extra,
                name.as_ptr()
            ));
            Ok(f)
        };
        let mut r = Self {
            #[cfg(test)]
            head_source: Default::default(),
            tensor: None,
            packed,
            pack: get(c"pack8")?,
            packed_head: get(if cfg!(target_feature = "avx2") {
                c"prepare_heads_avx2"
            } else {
                c"prepare_heads"
            })?,
            matrices: [
                [get(c"q4single")?, get(c"q6single")?],
                [get(c"q4four")?, get(c"q6four")?],
                [get(c"q4many")?, get(c"q6many")?],
            ],
            weights: 0,
            cache: 0,
            kv_tokens,
            // Never shrink private KV or raise the minimum Packed budget.
            template: tensor
                || (packed && d.remaining.saturating_sub(data.len() + kv_bytes) >= TEMPLATE_BUDGET),
            storage,
            owner: 0,
            rms: get(c"rms")?,
            rotate: get(match storage {
                KvStorage::Fp32 => c"rotate",
                KvStorage::Fp16 => c"rotate_half",
                KvStorage::Int8 => c"rotate_int8",
                _ => c"rotate_mixed",
            })?,
            attend: get(c"attend")?,
            grouped: get(match storage {
                KvStorage::Fp32 => c"attend_grouped",
                KvStorage::Fp16 => c"attend_half",
                KvStorage::Int8 => c"attend_int8",
                _ => c"attend_mixed",
            })?,
            gate: get(c"gate")?,
            residual: get(c"residual")?,
            partial: get(c"top_partial")?,
            top: get(c"top")?,
        };
        if tensor {
            r.tensor = Some(Tensor::new(d, data, plan, kv_tokens)?);
            r.kv_tokens =
                storage.capacity(kv_tokens, d.remaining.saturating_sub(TEMPLATE_BUDGET))?;
        } else {
            r.weights = d.cache(data)?;
        }
        // Both packed paths use fixed device addresses for the layer stack.
        // Reset the cache when replacing a resident: graphs embed those addresses.
        d.graphs = if (tensor || packed) && std::env::var_os("AIOS_DISABLE_GRAPHS").is_none() {
            graphs::Graphs::new(&d.driver._library)
        } else {
            None
        };
        r.cache = d.alloc(r.kv_bytes())?;
        d.remaining -= r.kv_bytes();
        Ok(r)
    }
    pub fn fixed_tiles(&mut self) {
        self.tensor.as_mut().unwrap().wide = false;
    }
    pub fn kv_tokens(&self) -> usize {
        self.kv_tokens
    }
    pub fn supports_template(&self) -> bool {
        self.template
    }
    fn layer_slots(&self) -> usize {
        self.kv_tokens
            + if self.template {
                CHAT_PREFIX.len()
            } else {
                0
            }
    }
    pub fn kv_bytes(&self) -> usize {
        self.layer_slots() * self.storage.bytes_per_token()
    }
    // Logical matrix traffic. Grid tiles repeat a matrix, even when the L2
    // cache satisfies some of their requests. Excludes norms and token gathers.
    pub(in crate::host) fn projection_bytes(&self, positions: usize, heads: usize) -> (u64, u64) {
        let t = self.tensor.as_ref().expect("tensor mode");
        let tiles = |n: usize| {
            let groups = n.div_ceil(8);
            groups.div_ceil(t.projection_shape(groups).1) as u64
        };
        (
            t.layer_bytes + u64::from(heads > 0) * t.head_bytes,
            (t.layer_bytes - t.converted_bytes) * tiles(positions)
                + t.converted_bytes * positions.div_ceil(8) as u64
                + t.head_bytes * tiles(heads),
        )
    }
    pub fn weight_bytes(&self) -> usize {
        self.tensor.as_ref().map_or(crate::LEN, |t| t.bytes)
    }
    pub fn bind(&mut self, ticket: &mut Option<u64>) {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let t = ticket.get_or_insert_with(|| {
            self.owner = SEQ.fetch_add(1, Ordering::Relaxed);
            self.owner
        });
        assert!(
            *t != 0 && *t == self.owner,
            "CUDA KV belongs to a different session"
        );
    }
    pub fn forward(
        &self,
        d: &Device,
        x: &mut [f32],
        positions: &[Position],
        freq: &[f32; 64],
    ) -> Result<(), String> {
        let (hidden, _) = self.compute(d, Inputs::Hidden(x), positions, freq, &[])?;
        check!((d.driver.cuMemcpyDtoH_v2)(
            x.as_mut_ptr().cast(),
            hidden,
            x.len() * 4
        ));
        Ok(())
    }
    pub fn generate_packed(
        &self,
        d: &Device,
        x: &[f32],
        positions: &[Position],
        freq: &[f32; 64],
        heads: &[usize],
        ids: &mut [u32],
    ) -> Result<(), String> {
        assert!(self.packed && self.tensor.is_none() && ids.len() <= 8);
        assert_eq!(heads.len(), ids.len());
        let (hidden, indices) = self.compute(d, Inputs::Hidden(x), positions, freq, heads)?;
        if !heads.is_empty() {
            // The layer stack is complete. Its first scratch slot can now
            // hold the normalized rows, disjoint from d.x and the pack buffers.
            let norm = self.weights + (EMB - 2560 * 4) as u64;
            d.launch(
                self.packed_head,
                ids.len(),
                256,
                &mut [hidden, indices, norm, d.scratch],
            )?;
            self.mat(
                d,
                self.weights + EMB as u64,
                d.scratch,
                d.y,
                2560,
                151646,
                14,
                ids.len(),
            )?;
            self.argmax(d, d.y, 151646, ids)?;
        }
        Ok(())
    }
    pub fn generate(
        &self,
        d: &Device,
        input_ids: &[u32],
        positions: &[Position],
        freq: &[f32; 64],
        heads: &[usize],
        ids: &mut [u32],
    ) -> Result<(), String> {
        let tensor = self.tensor.as_ref().expect("tensor mode");
        assert_eq!(heads.len(), ids.len());
        let (hidden, indices) =
            self.compute(d, Inputs::Tokens(input_ids), positions, freq, heads)?;
        #[cfg(test)]
        self.head_source.set((hidden, indices, heads.len()));
        if !heads.is_empty() {
            tensor.gather_packed(d, hidden, indices, heads.len())?;
            self.compact_head(d, tensor, ids)?;
        }
        Ok(())
    }
    #[cfg(test)]
    pub(super) fn audit_dense_head(&self, d: &Device) -> Result<(), String> {
        // The packed head input survives winner selection. Reconstruct full
        // logits only for a numerical audit, never on a serving request.
        let (_, _, count) = self.head_source.get();
        assert!((1..=8).contains(&count));
        self.tensor
            .as_ref()
            .unwrap()
            .project(d, EMB as u64, d.y, 2560, 151648, 14, count)
    }
    #[cfg(test)]
    pub(super) fn hidden_before_head(&self, d: &Device, row: usize) -> Result<[f32; 2560], String> {
        let (hidden, indices, len) = self.head_source.get();
        assert!(row < len);
        let mut pos = 0u32;
        check!((d.driver.cuMemcpyDtoH_v2)(
            std::ptr::from_mut(&mut pos).cast(),
            indices + 4 * row as u64,
            4
        ));
        assert!(pos < 192);
        let mut x = [0f32; 2560];
        check!((d.driver.cuMemcpyDtoH_v2)(
            x.as_mut_ptr().cast(),
            hidden + pos as u64 * 10240,
            10240
        ));
        Ok(x)
    }
    fn compute(
        &self,
        d: &Device,
        inputs: Inputs<'_>,
        positions: &[Position],
        freq: &[f32; 64],
        heads: &[usize],
    ) -> Result<(u64, u64), String> {
        let b = positions.len();
        let width = if self.tensor.is_some() { 192 } else { 8 };
        assert!((1..=width).contains(&b));
        assert!(heads.len() <= crate::MAX_TENSOR_CONCURRENT);
        // A single upload carries the page maps, rotary coefficients and
        // selection indices, followed by optional token IDs.
        let mut message = [0u32; 258 * 192 + crate::MAX_TENSOR_CONCURRENT];
        let (meta, rest) = message.split_at_mut(b * 129);
        let (rot, indices) = rest.split_at_mut(b * 128);
        for (j, &i) in heads.iter().enumerate() {
            assert!(i < b && (j == 0 || i > heads[j - 1]));
            indices[j] = i as u32;
        }
        for (t, p) in positions.iter().enumerate() {
            assert!(p.pos < 128);
            meta[t * 129] = p.pos as u32;
            let mut private_start = 0;
            if p.template {
                assert!(self.template);
                if let Inputs::Tokens(ids) = &inputs {
                    if p.pos < CHAT_PREFIX.len() {
                        assert_eq!(ids[t], CHAT_PREFIX[p.pos]);
                    }
                }
                private_start = CHAT_PREFIX.len().min(p.pos + 1);
                for i in 0..private_start {
                    meta[t * 129 + 1 + i] = (self.kv_tokens + i) as u32;
                }
            }
            for i in private_start..=p.pos {
                let physical = p.index(i);
                assert!(physical < self.kv_tokens);
                meta[t * 129 + 1 + i] = physical as u32;
            }
            for (i, (s, c)) in rotation(freq, p.pos).into_iter().enumerate() {
                rot[t * 128 + i * 2] = s.to_bits();
                rot[t * 128 + i * 2 + 1] = c.to_bits();
            }
        }
        let ([tmp, q, k, v, att, g, u, m], hidden) = if let Some(t) = &self.tensor {
            // Q/K/V occupy 3 + 0.75 + 0.75 MiB at most. Once attention
            // has packed its output the two feed-forward buffers may reuse
            // the same storage. No tensor kernel reads tmp or att.
            let base = t.workspace;
            let slots =
                [0, 0, 3 * M, 4 * M, 0, 0, UP_OFFSET, META_OFFSET].map(|off| base + off as u64);
            (slots, base + HIDDEN_OFFSET as u64)
        } else {
            let slots = core::array::from_fn(|i| d.scratch + i as u64 * 0x60000);
            (slots, d.x)
        };
        let r = m + (b * 129 * 4) as u64;
        let selection = r + (b * 128 * 4) as u64;
        let token_count = match inputs {
            Inputs::Hidden(x) => {
                assert_eq!(x.len(), b * 2560);
                check!((d.driver.cuMemcpyHtoD_v2)(
                    hidden,
                    x.as_ptr().cast(),
                    x.len() * 4
                ));
                0
            }
            Inputs::Tokens(tokens) => {
                assert_eq!(tokens.len(), b);
                assert!(tokens.iter().all(|&id| id < 151646));
                indices[heads.len()..heads.len() + b].copy_from_slice(tokens);
                b
            }
        };
        check!((d.driver.cuMemcpyHtoD_v2)(
            m,
            message.as_ptr().cast(),
            (b * 257 + heads.len() + token_count) * 4
        ));
        if token_count != 0 {
            // heads.len() may change when replaying a graph of the same width.
            let ids = selection + (heads.len() * 4) as u64;
            self.tensor.as_ref().unwrap().embed(d, ids, hidden, b)?;
        }
        let layers_forward = || {
            for (layer, start, six, gate, down) in layers() {
                let w = self.weights + start as u64;
                let ff = w + gate as u64;
                let kv =
                    self.cache + (layer * self.layer_slots() * self.storage.layer_bytes()) as u64;
                let format = self.tensor.as_ref().and_then(|t| t.plan.at(layer));
                let kind = if six { 14 } else { 12 };
                let [ks, qs, pre, post] = if let Some(t) = &self.tensor {
                    let n = t.norms + (layer * 21504) as u64;
                    [n, n + 512, n + 1024, n + 11264]
                } else {
                    [w + 1474560, w + 13281792, w + 1475072, ff + 14008320]
                };
                // The previous down projection is still in d.y. Add it in
                // RMSNorm before overwriting d.y, preserving the FP32 sum.
                let carry = if layer > 0 && self.tensor.is_some() {
                    d.y
                } else {
                    0
                };
                self.projections(
                    d,
                    [hidden, tmp, pre, carry],
                    b,
                    format,
                    [
                        (w + 7383552, q, 4096, 12),
                        (w, k, 1024, 12),
                        (w + 13282304, v, 1024, kind),
                    ],
                )?;
                d.launch(
                    self.rotate,
                    b * 40,
                    128,
                    &mut [q, k, v, qs, ks, kv, m, r, self.storage.codes()],
                )?;
                if let Some(t) = &self.tensor {
                    if let Some((_, a)) = format {
                        let input = t.workspace + PACKED_OFFSET as u64;
                        d.launch(
                            t.converted_attention,
                            b * 8,
                            128,
                            &mut [q, kv, m, input, b as u64, self.storage.codes(), a as u64],
                        )?;
                    } else {
                        let grouped =
                            b >= 16 || (self.storage == KvStorage::Fp32 && (6..=8).contains(&b));
                        t.attention_input(d, q, kv, m, b, grouped, self.storage)?;
                    }
                    t.project_as(d, [w + 1485312, d.y, 4096, 2560, 12], b, format)?;
                } else {
                    let (attention, blocks) = if self.storage != KvStorage::Fp32 || b >= 16 {
                        (self.grouped, 8)
                    } else {
                        (self.attend, 32)
                    };
                    d.launch(
                        attention,
                        b * blocks,
                        128,
                        &mut [q, kv, m, att, self.storage.codes()],
                    )?;
                    self.mat(d, w + 1485312, att, d.y, 4096, 2560, 12, b)?;
                }
                self.projections(
                    d,
                    [hidden, tmp, post, d.y],
                    b,
                    format,
                    [(ff, g, 9728, 12), (ff + 14018560, u, 9728, 12)],
                )?;
                if let Some(t) = &self.tensor {
                    if let Some((_, a)) = format {
                        t.convert_input(d, g, u, 9728, b, a)?;
                    } else {
                        t.pack_input(d, g, u, 9728, b)?;
                    }
                    t.project_as(d, [w + down as u64, d.y, 9728, 2560, kind], b, format)?;
                } else {
                    d.launch(self.gate, b * 38, 256, &mut [g, u])?;
                    self.mat(d, w + down as u64, g, d.y, 9728, 2560, kind, b)?;
                }
                if layer == 35 || self.tensor.is_none() {
                    d.launch(self.residual, b * 10, 256, &mut [hidden, d.y])?;
                }
            }
            Ok(())
        };
        if let Some(graphs) = d
            .graphs
            .as_ref()
            .filter(|_| b <= 48 || self.tensor.as_ref().is_some_and(|t| t.wide))
        {
            graphs.forward(b, layers_forward)?;
        } else {
            layers_forward()?;
        }
        Ok((hidden, selection))
    }
    pub fn pick(&self, d: &Device, x: &[f32]) -> Result<[u32; 8], String> {
        let mut ids = [151645u32; 8];
        self.pick_batch(d, x, &mut ids[..x.len() / 2560])?;
        Ok(ids)
    }
    pub fn pick_batch(&self, d: &Device, x: &[f32], ids: &mut [u32]) -> Result<(), String> {
        let b = ids.len();
        assert!(b > 0 && x.len() == b * 2560 && x.len() * 4 <= 2 * M);
        check!((d.driver.cuMemcpyHtoD_v2)(
            d.x,
            x.as_ptr().cast(),
            x.len() * 4
        ));
        self.select(d, ids)
    }
    fn select(&self, d: &Device, ids: &mut [u32]) -> Result<(), String> {
        let b = ids.len();
        if b > 8 {
            let tensor = self
                .tensor
                .as_ref()
                .expect("wide verification requires tensor mode");
            tensor.prepare(d, d.x, 2560, b)?;
            return self.compact_head(d, tensor, ids);
        }
        let output = d.y;
        let rows = if self.tensor.is_some() {
            151648
        } else {
            151646
        };
        self.mat(d, self.weights + EMB as u64, d.x, output, 2560, rows, 14, b)?;
        self.argmax(d, output, rows, ids)
    }
    // All service widths emit one winner per 16 vocabulary rows.
    fn compact_head(&self, d: &Device, t: &Tensor, ids: &mut [u32]) -> Result<(), String> {
        let b = ids.len();
        assert!((1..=crate::MAX_TENSOR_CONCURRENT).contains(&b));
        const ROW_TILES: usize = 151648 / 16;
        let groups = b.div_ceil(8);
        let (shape, per) = t.projection_shape(groups);
        let addr = t.matrices[&(EMB as u64, 2560, 151648, 14)];
        let input = t.workspace + PACKED_OFFSET as u64;
        d.launch(
            t.compact[shape],
            groups.div_ceil(per) * ROW_TILES,
            256,
            &mut [addr, input, t.workspace, b as u64],
        )?;
        assert!(b * 32 * 8 <= d.capacity);
        d.launch(
            t.compact_partial,
            b * 32,
            256,
            &mut [t.workspace, d.scratch, ROW_TILES as u64],
        )?;
        self.read_winners(d, ids, 32)
    }
    fn argmax(&self, d: &Device, output: u64, rows: u64, ids: &mut [u32]) -> Result<(), String> {
        let b = ids.len();
        // The projection has finished with scratch. Logits remain available
        // for the separate numerical audit without being read back in service.
        assert!(b * 128 * 8 <= d.capacity);
        d.launch(self.partial, b * 128, 256, &mut [output, d.scratch, rows])?;
        self.read_winners(d, ids, 128)
    }
    fn read_winners(&self, d: &Device, ids: &mut [u32], partials: u32) -> Result<(), String> {
        let b = ids.len();
        d.launch(self.top, b, partials, &mut [d.scratch, d.x])?;
        check!((d.driver.cuMemcpyDtoH_v2)(
            ids.as_mut_ptr().cast(),
            d.x,
            b * 4
        ));
        Ok(())
    }
}
impl Resident {
    // Only sibling projections of one normalized input may share the packed
    // activations. The next projection group always packs again, even when
    // the allocator reuses the same device address.
    fn projections<const N: usize>(
        &self,
        d: &Device,
        [hidden, x, scale, carry]: [u64; 4],
        b: usize,
        format: Option<(Precision, Precision)>,
        outputs: [(u64, u64, u64, u64); N],
    ) -> Result<(), String> {
        if let Some(t) = &self.tensor {
            if let Some((_, a)) = format {
                let input = t.workspace + PACKED_OFFSET as u64;
                d.launch(
                    t.converted_norm,
                    b,
                    256,
                    &mut [hidden, input, scale, carry, b as u64, a as u64],
                )?;
            } else {
                t.norm_input(d, hidden, scale, carry, b)?;
                if let (true, &[q, k, v]) = (b <= 8, outputs.as_slice()) {
                    return t.qkv(d, [q, k, v], b);
                }
            }
            for (weight, dst, rows, ty) in outputs {
                t.project_as(d, [weight, dst, 2560, rows, ty], b, format)?;
            }
        } else {
            d.launch(self.rms, b, 256, &mut [hidden, x, scale, carry])?;
            if self.packed {
                // Sibling projections read the same normalized input. Their
                // destinations never overlap the packed bytes or scales.
                let packed = self.pack_activation(d, x, 2560, b)?;
                for (weight, dst, rows, ty) in outputs {
                    self.project_packed(d, packed, [weight, dst, 2560, rows, ty], b)?;
                }
            } else {
                for (weight, dst, rows, ty) in outputs {
                    self.mat(d, weight, x, dst, 2560, rows, ty, b)?;
                }
            }
        }
        Ok(())
    }
    fn mat(
        &self,
        d: &Device,
        w: u64,
        x: u64,
        y: u64,
        c: u64,
        r: u64,
        ty: u64,
        b: usize,
    ) -> Result<(), String> {
        if let Some(t) = &self.tensor {
            return t.mat(d, w, x, y, c, r, ty, b);
        }
        if !self.packed {
            return d.launch(
                d.kernel,
                r as usize,
                256,
                &mut [w, x, y, c, r, ty, b as u64],
            );
        }
        let packed = self.pack_activation(d, x, c, b)?;
        self.project_packed(d, packed, [w, y, c, r, ty], b)
    }
    fn pack_activation(&self, d: &Device, x: u64, c: u64, b: usize) -> Result<[u64; 2], String> {
        let a = d.scratch + 0x320000;
        let s = d.scratch + 0x340000;
        d.launch(self.pack, c as usize * b / 256, 256, &mut [x, a, s])?;
        Ok([a, s])
    }
    fn project_packed(
        &self,
        d: &Device,
        [a, s]: [u64; 2],
        [w, y, c, r, ty]: [u64; 5],
        b: usize,
    ) -> Result<(), String> {
        let f = self.matrices[if b == 1 {
            0
        } else if b <= 4 {
            1
        } else {
            2
        }][usize::from(ty == 14)];
        d.launch(
            f,
            (r as usize).div_ceil(4),
            128,
            &mut [w, a, s, y, c, r, b as u64],
        )
    }
    // CUDA copies each parameter according to its PTX size. Little-endian Windows x64.
}
impl Device {
    pub(super) fn launch(&self, f: Handle, n: usize, threads: u32, args: &mut [u64]) -> Result<(), String> {
        let mut p = [std::ptr::null_mut(); 9];
        assert!(args.len() <= p.len());
        for (a, b) in p.iter_mut().zip(args) {
            *a = std::ptr::from_mut(b).cast();
        }
        check!((self.driver.cuLaunchKernel)(
            f,
            n as u32,
            1,
            1,
            threads,
            1,
            1,
            0,
            self.graphs
                .as_ref()
                .map_or(std::ptr::null_mut(), |g| g.recording.get()),
            p.as_mut_ptr(),
            std::ptr::null_mut()
        ));
        Ok(())
    }
}
#[cfg(test)]
#[path = "verify_tensor.rs"]
mod verify_tensor;
