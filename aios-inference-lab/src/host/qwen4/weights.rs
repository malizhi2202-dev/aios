use super::*;
mod resident;
use std::collections::BTreeMap;
pub struct Entry {
    pub shard: usize,
    pub offset: u64,
    pub size: usize,
    pub shape: Vec<usize>,
    pub quant: bool,
}
pub type Index = BTreeMap<String, Entry>;
pub fn source(root: &Path, i: usize) -> File {
    File::open(root.join(format!("model-{i:05}-of-00033.safetensors"))).unwrap()
}
pub fn index(root: &Path, mtp: bool) -> Index {
    let config = parse_json(&fs::read_to_string(root.join("config.json")).unwrap()).unwrap();
    let c = config.get("text_config").unwrap();
    assert_eq!(c.get("output_gate_type").unwrap().as_str(), Some("sigmoid"));
    assert_eq!(
        c.get("model_type").unwrap().as_str(),
        Some("qwen4_moe_text")
    );
    for (i, t) in c
        .get("layer_types")
        .unwrap()
        .as_arr()
        .unwrap()
        .iter()
        .enumerate()
    {
        assert_eq!(
            t.as_str(),
            Some(if i % 4 == 3 {
                "full_attention"
            } else {
                "linear_attention"
            })
        );
    }
    for (k, v) in [
        ("indexer_budget", 2048),
        ("head_dim", 256),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 2),
        ("ngram_size", 3),
        ("split_ngram_parts", 128),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
    ] {
        assert_eq!(c.get(k).unwrap().as_usize(), Some(v), "{k}")
    }
    for (k, v) in [
        ("hidden_size", 2048),
        ("num_hidden_layers", 40),
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("hc_count", 4),
        ("vocab_size", 248320),
        ("full_attention_interval", 4),
        ("moe_intermediate_size", 512),
    ] {
        assert_eq!(c.get(k).unwrap().as_usize(), Some(v), "{k}")
    }
    let mut index = Index::new();
    for shard in 1..=33 {
        let mut file = source(root, shard);
        let mut len = [0; 8];
        file.read_exact(&mut len).unwrap();
        let n = u64::from_le_bytes(len);
        assert!(n <= 16 << 20);
        let mut buf = vec![0; n as usize];
        file.read_exact(&mut buf).unwrap();
        let header = parse_json(std::str::from_utf8(&buf).unwrap()).unwrap();
        for (key, t) in header.as_obj().unwrap() {
            let name = if mtp {
                key.starts_with("mtp.").then_some(key.as_str())
            } else {
                key.strip_prefix("model.language_model.")
                    .or_else(|| (key == "lm_head.weight").then_some(key))
            };
            let Some(name) = name else {
                continue;
            };
            if name.contains(".indexer.") {
                continue;
            }
            assert!(
                name.bytes()
                    .all(|x| x.is_ascii_alphanumeric() || b"._".contains(&x))
                    && !name.starts_with('.')
            );
            let sizes = |k| {
                t.get(k)
                    .unwrap()
                    .as_arr()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_usize().unwrap())
                    .collect::<Vec<_>>()
            };
            let shape = sizes("shape");
            let pos = sizes("data_offsets");
            let width = match t.get("dtype").and_then(JsonVal::as_str) {
                Some("BF16") => 2,
                Some("I64") => 8,
                _ => panic!("{key}"),
            };
            let size = shape
                .iter()
                .try_fold(width, |a: usize, b| a.checked_mul(*b))
                .unwrap();
            assert_eq!(pos[0].checked_add(size), Some(pos[1]));
            assert!(pos[1] as u64 <= file.metadata().unwrap().len() - 8 - n);
            let quant = shape.len() >= 2
                && *shape.last().unwrap() >= 32
                && !name.contains("ngram_embedding.");
            if quant {
                assert_eq!(shape.last().unwrap() % 32, 0);
                assert_eq!(width, 2);
            }
            assert!(
                index
                    .insert(
                        name.into(),
                        Entry {
                            shard,
                            offset: n + 8 + pos[0] as u64,
                            size,
                            shape,
                            quant
                        }
                    )
                    .is_none()
            );
        }
    }
    assert_eq!(
        index.keys().filter(|k| k.contains(".mlp.experts.")).count(),
        if mtp { 2 } else { 80 }
    );
    index
}
/// Derive cache payload and guide geometry from the checked tensor index.
pub fn layout(index: &Index) -> crate::host::adaptive::Layout {
    let [vocabulary, hidden] = index["lm_head.weight"].shape[..] else {
        panic!("head shape")
    };
    let experts = index["layers.0.mlp.experts.gate_up_proj"].shape[0];
    let layers = index
        .keys()
        .filter(|k| k.ends_with(".experts.gate_up_proj"))
        .count();
    let streams = index["hyper_connection_mixer.hc_norm.weight"].shape[0] / hidden;
    let block = q8::block_bytes();
    let expert_bytes = index
        .iter()
        .filter(|(k, _)| k.starts_with("layers.0.mlp.experts."))
        .map(|(_, e)| e.size / 64 * block / experts)
        .sum();
    crate::host::adaptive::Layout {
        vocabulary,
        hidden,
        layers,
        streams,
        experts,
        expert_bytes,
    }
}
pub fn pack(root: &Path, dest: &Path, index: &Index) {
    let q4 = q8::weight_format() == q8::WeightFormat::Q4;
    let block = q8::block_bytes();
    fs::create_dir(dest).unwrap();
    let mut log = File::create_new(dest.join("hashes.tsv")).unwrap();
    let mut input = vec![0; 32 << 20];
    let mut output = vec![0; (32 << 20) / 64 * block];
    let mut total = 0;
    for shard in 1..=33 {
        let mut src = source(root, shard);
        let mut entries = index
            .iter()
            .filter(|(_, e)| e.quant && e.shard == shard)
            .collect::<Vec<_>>();
        entries.sort_by_key(|(_, e)| e.offset);
        for (key, e) in entries {
            src.seek(SeekFrom::Start(e.offset)).unwrap();
            let mut file = File::create_new(dest.join(key)).unwrap();
            let mut hash = Sha256::new();
            for start in (0..e.size).step_by(input.len()) {
                let n = input.len().min(e.size - start);
                src.read_exact(&mut input[..n]).unwrap();
                let dst = &mut output[..n / 64 * block];
                std::thread::scope(|scope| {
                    for (s, d) in input[..n].chunks(2 << 20).zip(dst.chunks_mut(block << 15)) {
                        scope.spawn(move || {
                            if q4 {
                                q8::pack_q4(s, d)
                            } else {
                                q8::pack(s, d)
                            }
                        });
                    }
                });
                file.write_all(dst).unwrap();
                hash.update(&*dst);
                total += dst.len();
            }
            writeln!(log, "{:x}\t{key}", hash.finalize()).unwrap();
        }
        println!("shard={shard} packed_bytes={total}");
    }
    let marker = if q4 {
        format!("q4:{total}")
    } else {
        total.to_string()
    };
    fs::write(dest.join("complete"), marker).unwrap();
}

use std::collections::HashMap;
use std::{
    os::windows::{
        fs::{FileExt, OpenOptionsExt},
        io::AsRawHandle,
    },
    ptr,
    sync::Arc,
};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: *mut core::ffi::c_void,
        attrs: *mut core::ffi::c_void,
        protect: u32,
        hi: u32,
        lo: u32,
        name: *const u16,
    ) -> *mut core::ffi::c_void;
    fn MapViewOfFile(
        mapping: *mut core::ffi::c_void,
        access: u32,
        hi: u32,
        lo: u32,
        len: usize,
    ) -> *mut u8;
    fn UnmapViewOfFile(base: *const u8) -> i32;
    fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
}

pub struct MmapView {
    _file: File,
    mapping: *mut core::ffi::c_void,
    base: *const u8,
    len: usize,
}
unsafe impl Send for MmapView {}
unsafe impl Sync for MmapView {}
impl MmapView {
    pub fn open(path: &Path) -> Self {
        let file = File::open(path).unwrap();
        Self::map_file(file, path)
    }
    fn map_file(file: File, path: &Path) -> Self {
        let len = file.metadata().unwrap().len() as usize;
        assert!(len > 0);
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                ptr::null_mut(),
                0x02,
                0,
                0,
                ptr::null(),
            )
        };
        assert!(!mapping.is_null(), "CreateFileMappingW failed for {path:?}");
        let base = unsafe { MapViewOfFile(mapping, 0x04, 0, 0, len) } as *const u8;
        if base.is_null() {
            unsafe { CloseHandle(mapping) };
            panic!("MapViewOfFile failed for {path:?}");
        }
        Self {
            _file: file,
            mapping,
            base,
            len,
        }
    }
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.base, self.len) }
    }
}
impl Drop for MmapView {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.base);
            CloseHandle(self.mapping);
        }
    }
}

/// Lossless in-place conversion of a Q4_0 cache directory into 16-row Stripe16Q4 layout.
/// Exact same file sizes; updates `hashes.tsv` and `complete` (`q4s16:<bytes>`).
pub fn repack_q4_16(dest: &Path, index: &Index) {
    q8::set_weight_format(q8::WeightFormat::Q4);
    let block = 18usize;
    let expected: usize = index
        .values()
        .filter(|e| e.quant)
        .map(|e| e.size / 64 * block)
        .sum();
    let complete = fs::read_to_string(dest.join("complete")).unwrap();
    if complete == format!("q4s16:{expected}") {
        println!("already_repacked=q4s16:{expected}");
        return;
    }
    assert_eq!(complete, format!("q4:{expected}"));
    let mut hashes = String::new();
    let mut repacked_count = 0usize;
    let mut kept_count = 0usize;
    for (key, e) in index.iter().filter(|(_, e)| e.quant) {
        let path = dest.join(key);
        let cols = *e.shape.last().unwrap();
        assert_eq!(cols % 32, 0);
        let total_rows = e.size / (2 * cols);
        let file_bytes = total_rows * (cols / 32 * block);
        assert_eq!(path.metadata().unwrap().len() as usize, file_bytes);
        let should_repack =
            key != "embed_tokens.weight" && total_rows >= 16 && total_rows % 16 == 0;
        let mut digest = Sha256::new();
        if should_repack {
            let mut file = File::options().read(true).write(true).open(&path).unwrap();
            let group_bytes = (cols / 32) * 288;
            let chunk_groups = ((16 << 20) / group_bytes).max(1);
            let chunk_bytes = chunk_groups * group_bytes;
            let mut buf = vec![0u8; chunk_bytes.min(file_bytes)];
            let mut offset = 0usize;
            while offset < file_bytes {
                let n = buf.len().min(file_bytes - offset);
                file.seek(SeekFrom::Start(offset as u64)).unwrap();
                file.read_exact(&mut buf[..n]).unwrap();
                let threads = std::thread::available_parallelism()
                    .map(|p| p.get().min(16))
                    .unwrap_or(8);
                let ng = n / group_bytes;
                let step = ng.div_ceil(threads) * group_bytes;
                std::thread::scope(|s| {
                    for part in buf[..n].chunks_mut(step.max(group_bytes)) {
                        s.spawn(move || q8::repack_q4_16row_in_place(part, cols));
                    }
                });
                file.seek(SeekFrom::Start(offset as u64)).unwrap();
                file.write_all(&buf[..n]).unwrap();
                digest.update(&buf[..n]);
                offset += n;
            }
            repacked_count += 1;
        } else {
            let mut file = File::open(&path).unwrap();
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = file.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                digest.update(&buf[..n]);
            }
            kept_count += 1;
        }
        use std::fmt::Write as _;
        writeln!(hashes, "{:x}\t{key}", digest.finalize()).unwrap();
    }
    fs::write(dest.join("hashes.tsv"), hashes).unwrap();
    fs::write(dest.join("complete"), format!("q4s16:{expected}")).unwrap();
    println!("repacked={repacked_count} kept={kept_count} bytes={expected}");
}

pub fn read_at(file: &File, offset: u64, buf: &mut [u8]) {
    let mut pos = 0;
    while pos < buf.len() {
        let n = file
            .seek_read(&mut buf[pos..], offset + pos as u64)
            .unwrap();
        assert!(n > 0);
        pos += n;
    }
}
pub struct ExpertFiles {
    pub(crate) residual: Option<Arc<channel::guided::residual::Policy>>,
    pub(crate) guided: Option<Arc<channel::guided::Layer>>,
    pub files: [Arc<File>; 2],
    pub mmap: Option<[Arc<MmapView>; 2]>,
    pub columns: bool,
    pub alternate: Option<Arc<File>>,
}
// Nested inside the n-gram lookup time. Count logical 256-byte table
// accesses, not physical disk reads: Windows can serve them from its cache.
#[derive(Default)]
pub(super) struct TableTiming {
    pub reads: usize,
    pub mapped: usize,
    pub ns: u64,
    pub slow: usize,
    pub slow_ns: u64,
    pub max_ns: u64,
}
impl TableTiming {
    fn record(&mut self, mapped: bool, elapsed: u64) {
        self.reads += 1;
        self.mapped += mapped as usize;
        self.ns += elapsed;
        self.max_ns = self.max_ns.max(elapsed);
        if elapsed >= 1_000_000 {
            self.slow += 1;
            self.slow_ns += elapsed;
        }
    }
}
#[test]
fn ple_slow_reads_include_one_ms_and_keep_the_maximum() {
    let mut t = TableTiming::default();
    t.record(false, 999_999);
    t.record(true, 2_000_000);
    t.record(false, 1_000_000);
    assert_eq!((t.reads, t.mapped, t.slow), (3, 1, 2));
    assert_eq!((t.ns, t.slow_ns, t.max_ns), (3_999_999, 3_000_000, 2_000_000));
}
pub struct Weights {
    pub(super) iq3: [Option<super::iq3::Experts>;40],
    pub matrices: HashMap<String, Vec<u8>>,
    pub vectors: HashMap<String, Vec<f32>>,
    pub integers: HashMap<String, Vec<i64>>,
    pub experts: Vec<[ExpertFiles; 12]>,
    embed: File,
    tables: Vec<(File, u64, usize)>,
    hot_embed: Option<MmapView>,
    hot_tables: Vec<MmapView>,
}
impl Weights {
    // Map the files after residual installation so each layer uses its real
    // row layout. The MTP cache stays on its separate bounded path.
    pub(super) fn map_main_experts(&mut self) {
        use super::channel::guided::residual::{BASE_GATE, BASE_DOWN};
        assert_eq!(self.experts.len(), 40);
        let mut mixed = 0;
        for lanes in &mut self.experts {
            let first = &lanes[0];
            assert!(!first.columns && first.alternate.is_none() && first.guided.is_none());
            let sizes = if first.residual.is_some() {
                mixed += 1;
                [BASE_GATE, BASE_DOWN]
            } else {
                [super::expert::GATE, super::expert::DOWN]
            };
            let views = std::array::from_fn(|k| {
                let f = first.files[k].try_clone().expect("duplicate expert file");
                assert_eq!(f.metadata().unwrap().len(), (256 * sizes[k]) as u64);
                Arc::new(MmapView::map_file(f, Path::new("Q8 routed expert")))
            });
            for lane in lanes {
                lane.mmap = Some(views.clone());
            }
        }
        eprintln!("cpu_mapped_layers=40 residual_layers={mixed}");
    }

    pub fn load(root: &Path, dest: &Path, index: &Index) -> Self {
        let mut result = Self {
            iq3: std::array::from_fn(|_|None),
            matrices: HashMap::new(),
            vectors: HashMap::new(),
            integers: HashMap::new(),
            experts: Vec::new(),
            embed: File::open(dest.join("embed_tokens.weight")).unwrap(),
            tables: vec![],
            hot_embed: None,
            hot_tables: Vec::new(),
        };
        result.add(root, dest, index, false);
        result.tables = (0..128)
            .map(|i| {
                let e =
                    &index[&format!("layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight")];
                assert_eq!(e.shape[1], 128);
                (source(root, e.shard), e.offset, e.shape[0])
            })
            .collect();
        result
    }
    pub fn load_mtp(&mut self, root: &Path, dest: &Path) {
        assert_eq!(self.experts.len(), 40);
        self.add(root, dest, &index(root, true), true);
    }
    fn add(&mut self, root: &Path, dest: &Path, index: &Index, mtp: bool) {
        let q4 = q8::weight_format() == q8::WeightFormat::Q4;
        let block = q8::block_bytes();
        let expected: usize = index
            .values()
            .filter(|e| e.quant)
            .map(|e| e.size / 64 * block)
            .sum();
        let complete = fs::read_to_string(dest.join("complete")).unwrap();
        let stripe16 = q4 && complete == format!("q4s16:{expected}");
        if stripe16 {
            assert!(
                cfg!(target_feature = "avx512vnni"),
                "q4s16 cache requires avx512vnni build"
            );
            q8::set_q4_stripe16(true);
        } else {
            let marker = if q4 {
                format!("q4:{expected}")
            } else {
                expected.to_string()
            };
            assert_eq!(complete, marker);
        }
        for (k, e) in index {
            if e.quant {
                let path = dest.join(k);
                assert_eq!(path.metadata().unwrap().len() as usize, e.size / 64 * block);
                if k.contains(".experts.") || k == "embed_tokens.weight" {
                    continue;
                }
                self.matrices.insert(k.clone(), fs::read(path).unwrap());
            } else if !k.contains("ngram_embedding.") {
                let mut data = vec![0; e.size];
                read_at(&source(root, e.shard), e.offset, &mut data);
                if k.contains(".ple_embedding.") {
                    self.integers.insert(
                        k.clone(),
                        data.chunks_exact(8)
                            .map(|v| i64::from_le_bytes(v.try_into().unwrap()))
                            .collect(),
                    );
                } else {
                    self.vectors
                        .insert(k.clone(), data.chunks_exact(2).map(q8::bf).collect());
                }
            }
        }
        let use_mmap = q4 && std::env::var("AIOS_Q4_MMAP").as_deref() != Ok("0");
        let prefix = if mtp { "mtp." } else { "" };
        self.experts.extend((0..if mtp { 1 } else { 40 }).map(|l| {
            let base = format!("{prefix}layers.{l}.mlp.experts.");
            assert_eq!(
                index[&(base.clone() + "gate_up_proj")].shape,
                [256, 1024, 2048]
            );
            assert_eq!(index[&(base.clone() + "down_proj")].shape, [256, 2048, 512]);
            let mapped = use_mmap.then(|| {
                ["gate_up_proj", "down_proj"]
                    .map(|name| Arc::new(MmapView::open(&dest.join(format!("{base}{name}")))))
            });
            std::array::from_fn(|_| {
                ExpertFiles {
                    residual: None,
                    guided: None,
                    mmap: mapped.clone(),
                    columns: false,
                    alternate: None,
                    files: ["gate_up_proj", "down_proj"].map(|name| {
                        // Windows FILE_FLAG_NO_BUFFERING avoids duplicating the application cache.
                        let flags = if std::env::var_os("AIOS_Q4_BUFFERED").is_some() {
                            0
                        } else {
                            0x20000000
                        };
                        Arc::new(
                            File::options()
                                .read(true)
                                .custom_flags(flags)
                                .open(dest.join(format!("{base}{name}")))
                                .unwrap(),
                        )
                    }),
                }
            })
        }));
    }
    pub fn embedding(&self, id: usize) -> Vec<f32> {
        use crate::host::gguf::{GgmlType, dequantize_row};
        let q4 = q8::weight_format() == q8::WeightFormat::Q4;
        let stride = 2048 / 32 * q8::block_bytes();
        let mut row = vec![0; stride];
        if let Some(map) = &self.hot_embed {
            row.copy_from_slice(&map.as_slice()[id * stride..(id + 1) * stride]);
        } else {
            read_at(&self.embed, (id * stride) as u64, &mut row);
        }
        let mut x = vec![0.; 2048];
        dequantize_row(
            if q4 { GgmlType::Q4_0 } else { GgmlType::Q8_0 },
            &row,
            &mut x,
        )
        .unwrap();
        x
    }
    pub(super) fn ngram(&self, history: &[usize], mut timing: Option<&mut TableTiming>) -> Vec<f32> {
        let get = |key| &self.integers[&format!("layers.1.ple.ple_embedding.{key}")];
        let (m, v, o) = (
            get("layer_multipliers"),
            get("ngram_heads_vocab_sizes"),
            get("ngram_heads_offsets"),
        );
        let mut ids = [248044i64; 3];
        for (i, &id) in history.iter().rev().take(3).enumerate() {
            ids[i] = id as i64;
            if i > 0 && id == 248044 {
                break;
            }
        }
        let mut mixed = ids[0] * m[0] ^ ids[1] * m[1];
        let mut result = Vec::with_capacity(2048);
        for h in 0..16 {
            if h == 8 {
                mixed ^= ids[2] * m[2]
            }
            let mut row = (mixed.rem_euclid(v[h]) + o[h]) as usize;
            for (i, (file, offset, len)) in self.tables.iter().enumerate() {
                if row >= *len {
                    row -= len;
                    continue;
                }
                let mut bytes = [0; 256];
                let pos = *offset as usize + row * 256;
                let mapped = self.hot_tables.get(i);
                let start = timing.is_some().then(Instant::now);
                if let Some(map) = mapped {
                    bytes.copy_from_slice(&map.as_slice()[pos..pos + 256]);
                } else {
                    read_at(file, pos as u64, &mut bytes);
                }
                if let (Some(t), Some(start)) = (timing.as_deref_mut(), start) {
                    t.record(mapped.is_some(), start.elapsed().as_nanos() as u64);
                }
                result.extend(bytes.chunks_exact(2).map(q8::bf));
                break;
            }
        }
        assert_eq!(result.len(), 2048);
        result
    }
}

pub fn verify(dest: &Path, index: &Index) {
    let record = fs::read_to_string(dest.join("hashes.tsv")).unwrap();
    let mut hashes: BTreeMap<_, _> = record
        .lines()
        .map(|line| {
            let (hash, key) = line.split_once('\t').unwrap();
            (key, hash)
        })
        .collect();
    let mut n = 0;
    let block = q8::block_bytes();
    for (key, e) in index.iter().filter(|(_, e)| e.quant) {
        let mut file = File::open(dest.join(key)).unwrap();
        assert_eq!(file.metadata().unwrap().len(), (e.size / 64 * block) as u64);
        let mut digest = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let size = file.read(&mut buf).unwrap();
            if size == 0 {
                break;
            }
            digest.update(&buf[..size]);
        }
        assert_eq!(
            hashes.remove(key.as_str()).unwrap(),
            format!("{:x}", digest.finalize()),
            "{key}"
        );
        n += 1;
    }
    assert!(hashes.is_empty());
    println!("verified={n}");
}
