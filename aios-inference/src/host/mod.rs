//! Windows host placement. Mapped metadata, embeddings and norms remain read-only.
pub mod adaptive;
pub mod aios_fmt;
mod cpu;
pub mod guide;
pub mod q8;
pub mod q8_packed;
pub mod qwen4;
pub mod reuse;
pub mod scheduler;
pub use transposed::{print_stats as print_tile_stats, reset_stats as reset_tile_stats};
pub mod frontier;
pub mod generic;
mod generic_guide;
pub mod gguf;
#[allow(dead_code)]
mod gpu;
pub mod kvcache;
mod mapping;
mod working_set;
pub use working_set::AutoPreload;
pub mod onnx;
mod prefetch;
pub mod safetensors;
mod transposed;
mod tune;
use crate::{Projection, Projector};
pub use cpu::Pool;
pub use mapping::Model;
use std::{
    collections::HashMap, fs::File, os::windows::fs::OpenOptionsExt, path::Path, sync::Arc,
    time::Instant,
};
use tune::{RATIOS, Tune};

/// Allocate the fixed-size state directly on the heap. All fields admit zero bits.
pub fn server_state() -> Box<crate::ServerEngine> {
    allocate_state()
}

/// Tensor and Packed inference store the KV cache only on the GPU.
pub fn tensor_state() -> Box<crate::ModelState<0>> {
    allocate_state()
}

fn allocate_state<const N: usize>() -> Box<crate::ModelState<N>> {
    let mut state = Box::<crate::ModelState<N>>::new_uninit();
    unsafe {
        state.as_mut_ptr().write_bytes(0, 1);
        state.assume_init()
    }
}
const M: usize = 1 << 20;
const TILE: usize = 4 * M;
pub use crate::precision::{KvStorage, Precision, PrecisionPlan};
pub enum Policy {
    Cpu,
    Gpu,
    Auto,
    Resident,
    Packed,
    Tensor,
}
enum Home {
    Device(u64),
    Memory(cpu::Weights),
    Transposed(transposed::Transposed),
    File,
}
#[derive(Debug, Default)]
pub struct Counters {
    pub gpu_bytes: usize,
    /// Heap copies for hybrid staging, excluding the original mapping.
    pub ram_bytes: usize,
    /// Logical projection bytes served directly from the verified mapping.
    pub mapped_bytes: usize,
    /// SIMD-transposed CPU weight buffers allocated in RAM (when AVX-512 VNNI repack is active).
    pub repacked_bytes: usize,
    pub file_bytes: usize,
    pub staged: usize,
    pub groups: usize,
    pub cpu_rows: usize,
    pub gpu_rows: usize,
    /// Tensor projection bytes per forward, without and with column tile repeats.
    pub projection_bytes: u64,
    pub tiled_projection_bytes: u64,
    pub choices: [usize; 5],
}
pub struct Runtime {
    active_limit: usize,
    policy: Policy,
    resident: Option<gpu::Resident>,
    device: Option<gpu::Device>,
    ram: usize,
    ram_budget: usize,
    cpu_forecast: usize,
    cpu_repack: bool,
    repack_files: Vec<File>,
    home: HashMap<(usize, usize), Home>,
    worker: prefetch::Pipeline,
    cpu: Option<cpu::Pool>,
    cpu_map: Option<Model>,
    profile: HashMap<(usize, usize, usize, bool, bool), Tune>,
    input: Vec<f32>,
    pub stats: Counters,
    base: usize,
}
impl Runtime {
    /// Benchmark control with the original projection shapes and graph widths.
    #[doc(hidden)]
    pub fn open_tensor_fixed(
        path: &std::path::Path,
        max_active: usize,
        vram_mib: usize,
    ) -> std::io::Result<(Model, Self)> {
        let (model, mut rt) = Self::open_tensor(path, max_active, vram_mib)?;
        rt.resident.as_mut().unwrap().fixed_tiles();
        Ok((model, rt))
    }
    pub fn open(
        path: &std::path::Path,
        policy: Policy,
        vram_mib: usize,
        ram_mib: usize,
        depth: usize,
    ) -> std::io::Result<(Model, Self)> {
        let (model, file) = Model::open(path)?;
        let runtime = Self::new(
            &model,
            Some(path),
            file,
            policy,
            vram_mib,
            ram_mib,
            depth,
            crate::MAX_CONCURRENT,
            PrecisionPlan::default(),
        )?;
        Ok((model, runtime))
    }
    /// Open 8 through 128 slots. Long requests can run out of pages before slots.
    /// Use tensor_state and TensorService::new_tensor with this runtime.
    pub fn open_tensor(
        path: &std::path::Path,
        max_active: usize,
        vram_mib: usize,
    ) -> std::io::Result<(Model, Self)> {
        Self::open_tensor_with_kv(path, max_active, vram_mib, KvStorage::Fp32)
    }
    pub fn open_tensor_with_kv(
        path: &std::path::Path,
        max_active: usize,
        vram_mib: usize,
        kv: KvStorage,
    ) -> std::io::Result<(Model, Self)> {
        Self::open_tensor_with_precision(path, max_active, vram_mib, PrecisionPlan::new(kv))
    }
    pub fn open_tensor_with_precision(
        path: &std::path::Path,
        max_active: usize,
        vram_mib: usize,
        plan: PrecisionPlan,
    ) -> std::io::Result<(Model, Self)> {
        if !(crate::MAX_CONCURRENT..=crate::MAX_TENSOR_CONCURRENT).contains(&max_active)
            || !(1..=65536).contains(&vram_mib)
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid tensor capacity or VRAM budget",
            ));
        }
        let (model, file) = Model::open(path)?;
        let runtime = Self::new(
            &model,
            Some(path),
            file,
            Policy::Tensor,
            vram_mib,
            0,
            3,
            max_active,
            plan,
        )?;
        Ok((model, runtime))
    }
    /// Physical KV, including any separately reserved chat positions.
    pub fn resident_kv_bytes(&self) -> usize {
        self.resident.as_ref().map_or(0, |r| r.kv_bytes())
    }
    fn new(
        model: &Model,
        path: Option<&Path>,
        file: File,
        policy: Policy,
        vram: usize,
        ram: usize,
        depth: usize,
        max_active: usize,
        plan: PrecisionPlan,
    ) -> std::io::Result<Self> {
        assert!(vram <= 65536 && ram <= 262144 && (1..=4).contains(&depth));
        let mut device = if matches!(policy, Policy::Cpu) || vram == 0 {
            None
        } else {
            gpu::Device::new(vram * M, TILE)
                .map_err(|s| eprintln!("CUDA unavailable, CPU fallback: {s}"))
                .ok()
        };
        let mut stats = Counters::default();
        let resident = if matches!(policy, Policy::Resident | Policy::Packed | Policy::Tensor) {
            let d = device
                .as_mut()
                .ok_or_else(|| std::io::Error::other("CUDA required"))?;
            let r = gpu::Resident::with_kv(
                d,
                model.bytes(),
                matches!(policy, Policy::Packed | Policy::Tensor),
                matches!(policy, Policy::Tensor),
                max_active * crate::shared::CTX,
                plan,
            )
            .map_err(std::io::Error::other)?;
            stats.gpu_bytes = r.weight_bytes();
            Some(r)
        } else {
            None
        };
        let cpu = if matches!(policy, Policy::Cpu) {
            let threads = match std::env::var_os("AIOS_CPU_THREADS") {
                None => std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(12),
                Some(v) => v.to_str().and_then(|s| s.parse().ok()).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "invalid AIOS_CPU_THREADS",
                    )
                })?,
            };
            Some(cpu::Pool::new(threads)?)
        } else {
            None
        };
        let cpu_forecast = if cpu.is_some() {
            match std::env::var_os("AIOS_CPU_FORECAST") {
                None => 3,
                Some(v) => v
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&w| w <= crate::MAX_CONCURRENT)
                    .ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidInput,
                            "invalid AIOS_CPU_FORECAST",
                        )
                    })?,
            }
        } else {
            0
        };
        let cpu_repack = cpu.is_some()
            && transposed::supported()
            && std::env::var_os("AIOS_CPU_REPACK").is_none_or(|v| v != "0");
        let repack_files = if cpu_repack && ram > 0 {
            let n_handles = cpu.as_ref().map_or(1, cpu::Pool::threads).min(16);
            let mut handles = Vec::with_capacity(n_handles);
            if let Some(p) = path {
                for _ in 0..n_handles {
                    if let Ok(f) = File::options()
                        .read(true)
                        .share_mode(1)
                        .custom_flags(0x0800_0000)
                        .open(p)
                    {
                        handles.push(f);
                    }
                }
            }
            handles
        } else {
            Vec::new()
        };
        Ok(Self {
            cpu_map: cpu.as_ref().map(|_| model.clone()),
            cpu,
            active_limit: max_active,
            policy,
            resident,
            device,
            ram: ram * M,
            ram_budget: ram * M,
            cpu_forecast,
            cpu_repack,
            repack_files,
            home: HashMap::new(),
            worker: prefetch::Pipeline::new_file(path, file, depth),
            profile: HashMap::new(),
            input: Vec::new(),
            stats,
            base: model.bytes().as_ptr() as usize,
        })
    }
    /// Enable or disable SIMD-transposed CPU weight repacking before weights are placed.
    pub fn set_cpu_repack(&mut self, enable: bool) {
        self.cpu_repack = enable && self.cpu.is_some() && transposed::supported();
    }
    /// Projection threads including the caller, excluding the I/O worker.
    pub fn cpu_threads(&self) -> usize {
        self.cpu.as_ref().map_or(1, cpu::Pool::threads)
    }
    /// Change the CPU-only worker count between requests. Cached weights stay resident.
    pub fn set_cpu_threads(&mut self, threads: usize) -> std::io::Result<()> {
        let pool = self.cpu.as_mut().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "requires CPU policy")
        })?;
        if pool.threads() != threads {
            *pool = cpu::Pool::new(threads)?;
        }
        Ok(())
    }
    pub fn has_cuda(&self) -> bool {
        self.device.is_some()
    }
    pub fn ready_reads(&self) -> usize {
        self.worker.ready_reads
    }
    pub fn report(&self) {
        self.worker.report();
        if let Some(pool) = &self.cpu {
            pool.report();
            let isa = if self.stats.repacked_bytes > 0 {
                transposed::isa_name()
            } else {
                "none"
            };
            eprintln!("repacked_isa={isa} cpu_forecast={}", self.cpu_forecast);
        }
        if let Some(d) = &self.device {
            let (graphs, launches) = d.graph_stats();
            eprintln!("cuda_graphs={graphs} graph_launches={launches}");
        }
        let mut chosen = [0; 5];
        let mut epochs = 0;
        for p in self.profile.values().filter(|p| p.rounds > 0) {
            epochs += p.rounds;
            chosen[p.choice()] += 1;
        }
        eprintln!(
            "stats={:?} ready={} tuning_epochs={} ratios={RATIOS:?} selected={chosen:?}",
            self.stats,
            self.ready_reads(),
            epochs
        );
    }
    fn place_matrix(
        &mut self,
        offset: usize,
        rows: usize,
        cols: usize,
        six: bool,
        weights: &[u8],
    ) {
        let key = (offset, weights.len());
        if self.home.contains_key(&key) {
            return;
        }
        if self.cpu_repack && self.cpu.is_some() && self.device.is_none() {
            let need = transposed::Transposed::bytes_needed(rows, cols, six);
            if need <= self.ram {
                self.ram -= need;
                let pool = self.cpu.as_mut().unwrap();
                let rep = if !self.repack_files.is_empty() {
                    if six {
                        transposed::Transposed::from_q6_file(
                            pool,
                            &self.repack_files,
                            offset,
                            rows,
                            cols,
                        )
                    } else {
                        transposed::Transposed::from_q4_file(
                            pool,
                            &self.repack_files,
                            offset,
                            rows,
                            cols,
                        )
                    }
                } else if six {
                    transposed::Transposed::from_q6(pool, weights, rows, cols)
                } else {
                    transposed::Transposed::from_q4(pool, weights, rows, cols)
                };
                self.stats.repacked_bytes += rep.byte_len();
                self.home.insert(key, Home::Transposed(rep));
                return;
            }
        }
        self.place(offset, weights);
    }
    fn place(&mut self, offset: usize, weights: &[u8]) {
        assert!(self.resident.is_none(), "resident mode requires Service");
        let key = (offset, weights.len());
        if self.home.contains_key(&key) {
            return;
        }
        let n = weights.len();
        if let Some(d) = self.device.as_mut().filter(|d| d.remaining >= n) {
            if let Ok(ptr) = d.cache(weights) {
                self.stats.gpu_bytes += n;
                self.home.insert(key, Home::Device(ptr));
                return;
            }
            d.remaining = 0;
        }
        let home = if n <= self.ram {
            self.ram -= n;
            if let Some(model) = &self.cpu_map {
                self.stats.mapped_bytes += n;
                Home::Memory(cpu::Weights::Mapped(model.clone(), offset..offset + n))
            } else {
                self.stats.ram_bytes += n;
                Home::Memory(cpu::Weights::Buffer(Arc::new(weights.to_vec())))
            }
        } else {
            Home::File
        };
        self.home.insert(key, home);
    }
}
impl Projector for Runtime {
    fn tensor_active_limit(&self) -> usize {
        self.active_limit
    }
    fn tensor_kv_capacity(&self) -> usize {
        if self.device_prefill() {
            self.resident.as_ref().unwrap().kv_tokens()
        } else {
            0
        }
    }
    fn bind_cache(&mut self, ticket: &mut Option<u64>) {
        if let Some(r) = &mut self.resident {
            r.bind(ticket)
        } else {
            assert_eq!(*ticket.get_or_insert(0), 0)
        }
    }
    fn supports_template(&self) -> bool {
        self.resident.as_ref().is_some_and(|r| r.supports_template())
    }
    fn wide_prefill(&self) -> bool {
        matches!(self.policy, Policy::Tensor)
    }
    fn device_prefill(&self) -> bool {
        matches!(self.policy, Policy::Tensor | Policy::Packed)
    }
    fn cpu_forecast_width(&self) -> usize {
        if self.cpu.as_ref().is_some_and(|p| p.threads() >= 4) && self.ram_budget >= 2500 * M {
            self.cpu_forecast
        } else {
            0
        }
    }
    fn cpu_prefill_width(&self) -> usize {
        if self.cpu.is_some() {
            64
        } else {
            crate::MAX_CONCURRENT
        }
    }
    fn cpu_scope(&mut self, max_threads: usize, f: &(dyn Fn(usize, usize) + Sync)) {
        if let Some(pool) = &mut self.cpu {
            pool.scope(max_threads, |tid, n| f(tid, n));
        } else {
            f(0, 1);
        }
    }
    fn prefill(
        &mut self,
        data: &[u8],
        ids: &[u32],
        p: &[crate::Position],
        freq: &[f32; 64],
        heads: &[usize],
        _scratch: &mut crate::Activation,
        picks: &mut [u32],
    ) {
        assert_eq!(data.as_ptr() as usize, self.base);
        assert_eq!(picks.len(), heads.len());
        assert_eq!(p.len(), ids.len());
        let r = self.resident.as_ref().unwrap();
        let device = self.device.as_ref().unwrap();
        if matches!(self.policy, Policy::Packed) {
            // Validate the only writes to the public cache before embedding.
            for (&id, pos) in ids.iter().zip(p) {
                if pos.template && pos.pos < crate::shared::CHAT_PREFIX.len() {
                    assert_eq!(id, crate::shared::CHAT_PREFIX[pos.pos]);
                }
            }
            self.input.resize(ids.len() * 2560, 0.);
            crate::shared::embed(data, ids, &mut self.input);
            r.generate_packed(device, &self.input, p, freq, heads, picks)
                .expect("CUDA packed generation");
        } else {
            r.generate(device, ids, p, freq, heads, picks)
                .expect("CUDA generation");
            let (unique, tiled) = r.projection_bytes(p.len(), heads.len());
            self.stats.projection_bytes += unique;
            self.stats.tiled_projection_bytes += tiled;
        }
        self.stats.gpu_rows +=
            p.len() * 36 * (4096 + 2048 + 2 * 2560 + 2 * 9728) + heads.len() * 151646;
    }
    fn resident_forward(
        &mut self,
        data: &[u8],
        x: &mut [f32],
        p: &[crate::Position],
        freq: &[f32; 64],
    ) -> bool {
        let Some(r) = &self.resident else {
            return false;
        };
        assert_eq!(data.as_ptr() as usize, self.base);
        r.forward(self.device.as_ref().unwrap(), x, p, freq)
            .expect("CUDA forward");
        self.stats.gpu_rows += p.len() * 36 * (4096 + 2048 + 2 * 2560 + 2 * 9728);
        true
    }
    fn device_pick(&mut self, data: &[u8], act: &[crate::Activation]) -> Option<[u32; 8]> {
        if let Some(r) = &self.resident {
            assert_eq!(data.as_ptr() as usize, self.base);
            self.input.resize(act.len() * 2560, 0.);
            for (a, x) in act.iter().zip(self.input.chunks_exact_mut(2560)) {
                a.unpack(x)
            }
            self.stats.gpu_rows += act.len() * 151646;
            return Some(
                r.pick(self.device.as_ref().unwrap(), &self.input)
                    .expect("CUDA selection"),
            );
        }
        if self.cpu.is_some() {
            assert_eq!(data.as_ptr() as usize, self.base);
            const VOCAB: usize = 151_646;
            const BYTES: usize = VOCAB * 2100;
            let offset = crate::shared::EMB;
            self.place_matrix(offset, VOCAB, 2560, true, &data[offset..offset + BYTES]);
            match &self.home[&(offset, BYTES)] {
                Home::Transposed(t) => {
                    let ids = self.cpu.as_mut().unwrap().run_pick_transposed(act, t);
                    self.stats.cpu_rows += act.len() * VOCAB;
                    self.stats.choices[4] += 1;
                    return Some(ids);
                }
                Home::Memory(bytes) => {
                    let ids = self.cpu.as_mut().unwrap().run_pick(act, bytes);
                    self.stats.cpu_rows += act.len() * VOCAB;
                    self.stats.choices[4] += 1;
                    return Some(ids);
                }
                _ => {}
            }
        }
        None
    }
    fn grouped<const K: usize>(
        &mut self,
        data: &[u8],
        act: &[crate::Activation],
        cols: usize,
        matrices: [(usize, usize, bool); K],
        mut dest: [&mut [f32]; K],
    ) -> bool {
        if self.device.is_none() {
            if self.cpu.is_none() {
                return false;
            }
            assert_eq!(data.as_ptr() as usize, self.base);
            let mut keys = [(0usize, 0usize); K];
            let mut all_transposed = true;
            let mut all_memory = true;
            for (i, (offset, rows, six)) in matrices.into_iter().enumerate() {
                let bytes = rows * (cols / 256) * if six { 210 } else { 144 };
                self.place_matrix(offset, rows, cols, six, &data[offset..][..bytes]);
                match &self.home[&(offset, bytes)] {
                    Home::Transposed(_) => all_memory = false,
                    Home::Memory(_) => all_transposed = false,
                    _ => return false,
                }
                keys[i] = (offset, bytes);
            }
            if all_transposed {
                let mats: [&transposed::Transposed; K] = core::array::from_fn(|i| {
                    let Home::Transposed(ref t) = self.home[&keys[i]] else {
                        unreachable!()
                    };
                    t
                });
                self.cpu
                    .as_mut()
                    .unwrap()
                    .run_grouped_transposed(act, mats, &mut dest);
            } else if all_memory {
                let mats: [(&[u8], usize, bool); K] = core::array::from_fn(|i| {
                    let Home::Memory(ref w) = self.home[&keys[i]] else {
                        unreachable!()
                    };
                    (&**w, matrices[i].1, matrices[i].2)
                });
                self.cpu
                    .as_mut()
                    .unwrap()
                    .run_grouped(act, cols, &mats, &mut dest);
            } else {
                return false;
            }
            let total_rows: usize = matrices.iter().map(|m| m.1).sum();
            self.stats.groups += 1;
            self.stats.cpu_rows += total_rows * act.len();
            self.stats.choices[4] += 1;
            return true;
        }
        assert_eq!(data.as_ptr() as usize, self.base);
        let mut jobs = [(0, 0, 0); K];
        for (i, (offset, rows, six)) in matrices.into_iter().enumerate() {
            let bytes = rows * (cols / 256) * if six { 210 } else { 144 };
            self.place(offset, &data[offset..][..bytes]);
            let Home::Device(ptr) = self.home[&(offset, bytes)] else {
                return false;
            };
            jobs[i] = (ptr, rows, if six { 14 } else { 12 });
        }
        self.input.resize(cols * act.len(), 0.);
        for (a, x) in act.iter().zip(self.input.chunks_exact_mut(cols)) {
            a.unpack(x)
        }
        let output = self
            .device
            .as_ref()
            .unwrap()
            .group(&jobs, &self.input, cols, || {})
            .expect("CUDA group");
        let mut cursor = 0;
        for (target, (_, rows, _)) in dest.into_iter().zip(jobs) {
            let n = rows * act.len();
            target[..n].copy_from_slice(&output[cursor..cursor + n]);
            cursor += n;
        }
        self.stats.groups += 1;
        self.stats.gpu_rows += cursor;
        true
    }
    fn fused_swiglu(
        &mut self,
        data: &[u8],
        act: &[crate::Activation],
        cols: usize,
        rows: usize,
        gate_offset: usize,
        up_offset: usize,
        out: &mut [f32],
    ) -> bool {
        if self.cpu.is_none() {
            return false;
        }
        assert_eq!(data.as_ptr() as usize, self.base);
        let bytes = rows * (cols / 256) * 144;
        self.place_matrix(gate_offset, rows, cols, false, &data[gate_offset..][..bytes]);
        self.place_matrix(up_offset, rows, cols, false, &data[up_offset..][..bytes]);
        match (
            &self.home[&(gate_offset, bytes)],
            &self.home[&(up_offset, bytes)],
        ) {
            (Home::Transposed(g), Home::Transposed(u)) => {
                self.cpu
                    .as_mut()
                    .unwrap()
                    .run_swiglu_transposed(act, g, u, out);
            }
            (Home::Memory(gw), Home::Memory(uw)) => {
                self.cpu
                    .as_mut()
                    .unwrap()
                    .run_swiglu(act, cols, rows, gw, uw, out);
            }
            _ => return false,
        }
        self.stats.groups += 1;
        self.stats.cpu_rows += 2 * rows * act.len();
        self.stats.choices[4] += 1;
        true
    }

    fn run<const SIX: bool>(&mut self, j: Projection<'_, SIX>, out: &mut [f32]) {
        assert_eq!(
            j.weights.as_ptr() as usize,
            self.base + j.offset,
            "wrong weight mapping"
        );
        self.place_matrix(j.offset, j.rows, j.cols, SIX, j.weights);
        let batch = out.len() / j.rows;
        let stride = j.weights.len() / j.rows;
        let home = &self.home[&(j.offset, j.weights.len())];
        // RAM matrices can be dispatched as a unit. The 4 MiB staging
        // limit applies to disk and host-to-device transfers only.
        if let Some(pool) = &mut self.cpu {
            match home {
                Home::Transposed(t) => {
                    pool.run_transposed(t, j.act, out);
                    self.stats.cpu_rows += out.len();
                    self.stats.choices[4] += 1;
                    return;
                }
                Home::Memory(bytes) => {
                    pool.run(&j, 0, bytes, out);
                    self.stats.cpu_rows += out.len();
                    self.stats.choices[4] += 1;
                    return;
                }
                _ => {}
            }
        }
        let stored = matches!(home, Home::Device(_));
        let key = (j.cols, j.rows, batch, SIX, stored);
        let tune = self.profile.entry(key).or_default();
        let choice = if self.device.is_none() {
            4
        } else if matches!(self.policy, Policy::Auto) {
            tune.choice()
        } else {
            0
        };
        let start = Instant::now();
        let pct = RATIOS[choice];
        self.stats.choices[choice] += 1;
        if pct > 0 {
            self.input.resize(batch * j.cols, 0.);
            j.unpack_input(&mut self.input);
        }
        let step = if stored { j.rows } else { TILE / stride };
        if matches!(home, Home::File) {
            self.worker.plan(
                (0..j.rows)
                    .step_by(step)
                    .map(|r| {
                        (
                            (j.offset + r * stride) as u64,
                            step.min(j.rows - r) * stride,
                        )
                    })
                    .collect(),
            );
        }
        for first in (0..j.rows).step_by(step) {
            let n = step.min(j.rows - first);
            let count = n * pct / 100;
            let offset = first * stride;
            let mut cold = None;
            let (ptr, bytes) = match home {
                Home::Device(p) => (*p, j.weights),
                Home::Memory(m) => (0, &m[offset..offset + n * stride]),
                Home::Transposed(_) => unreachable!("transposed matrices only run on CPU"),
                Home::File => {
                    let data = self
                        .worker
                        .next((j.offset + offset) as u64, n * stride)
                        .expect("verified GGUF read failed");
                    self.stats.file_bytes += data.len();
                    if let Some(pool) = &mut self.cpu {
                        let bytes = Arc::new(data);
                        pool.run(&j, first, &cpu::Weights::Buffer(bytes.clone()), out);
                        self.stats.cpu_rows += n * batch;
                        self.worker
                            .recycle(Arc::into_inner(bytes).expect("active CPU reader"));
                        continue;
                    }
                    (0, cold.insert(data).as_slice())
                }
            };
            self.stats.cpu_rows += (n - count) * batch;
            self.stats.gpu_rows += count * batch;
            if count == 0 {
                j.cpu_block(first, bytes, out);
            } else {
                let dev = self.device.as_ref().unwrap();
                if ptr == 0 {
                    self.stats.staged += count * stride;
                }
                let result = dev
                    .run_with(
                        ptr,
                        &bytes[..count * stride],
                        &self.input,
                        j.cols,
                        count,
                        if SIX { 14 } else { 12 },
                        || {
                            if count < n {
                                j.cpu_block(first + count, &bytes[count * stride..], out)
                            }
                        },
                    )
                    .expect("CUDA projection failed");
                for (dst, src) in out.chunks_exact_mut(j.rows).zip(result.chunks_exact(count)) {
                    dst[first..first + count].copy_from_slice(src)
                }
            }
            if let Some(buf) = cold {
                self.worker.recycle(buf);
            }
        }
        if self.device.is_some() && matches!(self.policy, Policy::Auto) {
            tune.record(start.elapsed().as_nanos() as u64)
        }
    }
}

#[cfg(test)]
mod capacity_tests {
    use super::*;
    include!("../../examples/questions.inc");

    #[test]
    #[ignore = "requires AIOS_QWEN_FILE, Windows CPU only"]
    fn cpu_parallel_mixed_questions_match_single_thread() {
        use crate::service::Service;
        let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
        let (m, mut rt) =
            Runtime::open(std::path::Path::new(&path), Policy::Cpu, 0, 3000, 3).unwrap();
        assert!(!rt.has_cuda());
        let mut state = server_state();
        rt.set_cpu_threads(1).unwrap();
        let limits = [8, 12, 16, 20, 20, 16, 12, 8];
        let mut gold = vec![Vec::new(); PROMPTS.len()];
        for (i, p) in PROMPTS.iter().enumerate() {
            let mut s = Service::new(&mut state, m.bytes());
            s.speculative = false;
            s.submit(1, i as u64, p.as_bytes(), limits[i]).unwrap();
            while s.step(&mut rt, |e| gold[i].extend(e.token)) {}
            assert_eq!(gold[i].len(), limits[i]);
        }
        rt.set_cpu_threads(12).unwrap();
        let mut got = vec![Vec::new(); PROMPTS.len()];
        let t_batch = Instant::now();
        let mut s = Service::new(&mut state, m.bytes());
        for (i, p) in PROMPTS.iter().enumerate() {
            s.submit(i as u64 + 1, i as u64, p.as_bytes(), limits[i])
                .unwrap();
        }
        while s.step(&mut rt, |e| got[e.id as usize].extend(e.token)) {}
        let batch_s = t_batch.elapsed().as_secs_f64();
        assert_eq!(got, gold);
        assert_eq!(
            (
                s.stats.peak,
                s.stats.shared_tokens,
                rt.stats.gpu_rows,
                rt.stats.gpu_bytes
            ),
            (8, 0, 0, 0)
        );
        let total_tok: usize = limits.iter().sum();
        println!(
            "cpu_batch exact=8/8 tokens={total_tok} peak={} threads={} forwards={} total_s={batch_s:.4} agg_tps={:.2}",
            s.stats.peak,
            rt.cpu_threads(),
            s.stats.forwards,
            total_tok as f64 / batch_s
        );
    }

    #[test]
    #[ignore = "requires AIOS_QWEN_FILE, Windows CPU only"]
    fn mapped_cpu_and_prefetched_cpu_match_without_a_second_model_copy() {
        let path = std::env::var_os("AIOS_QWEN_FILE").unwrap();
        let mut engine = server_state();
        for (ram, repack) in [(3000, true), (3000, false), (0, false)] {
            let (m, mut rt) =
                Runtime::open(std::path::Path::new(&path), Policy::Cpu, 0, ram, 3).unwrap();
            assert!(!rt.has_cuda());
            rt.set_cpu_repack(repack);
            rt.set_cpu_threads(4).unwrap();
            assert!(rt.set_cpu_threads(0).is_err());
            assert_eq!(rt.cpu_threads(), 4);
            let mut service = crate::service::Service::new(&mut engine, m.bytes());
            service.speculative = false;
            service
                .submit(1, 1, "只回答数字，23乘以7等于几？".as_bytes(), 4)
                .unwrap();
            let mut ids = Vec::new();
            while service.step(&mut rt, |e| ids.extend(e.token)) {}
            assert_eq!(ids, [16, 21, 16]);
            assert_eq!(
                (rt.stats.gpu_bytes, rt.stats.gpu_rows, rt.stats.ram_bytes),
                (0, 0, 0)
            );
            if ram == 0 {
                assert!(rt.stats.file_bytes > 0);
            } else if repack && transposed::supported() {
                assert!(rt.stats.repacked_bytes > 0);
                assert_eq!(rt.stats.file_bytes, 0);
            } else {
                assert!(rt.stats.mapped_bytes > 0);
                assert_eq!(rt.stats.repacked_bytes, 0);
                assert_eq!(rt.stats.file_bytes, 0);
            }
            rt.report();
        }
    }

    #[test]
    fn invalid_tensor_capacity_is_rejected_before_loading_the_model() {
        for n in [0, 7, 129, usize::MAX] {
            let path = std::path::Path::new("no-model-required");
            let err = Runtime::open_tensor(path, n, 5120).err().unwrap();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        }
    }
}
