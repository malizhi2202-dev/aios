//! Transposed 16-row SIMD-native CPU weight layouts (`Q4_16x2` & `Q6_16x2`) for AVX-512 VNNI and AVX2+F16C.
//! Each accumulator lane corresponds to one of 16 output rows (1×ZMM on AVX-512, 2×YMM on AVX2):
//! - ZERO horizontal reductions (`hsum`) inside the dot-product loop.
//! - ZERO per-element `mullo_epi16` inside the inner loop (scales applied once per 32 or 16 weights).
//! - 100.000% bit-for-bit identical to `kernel/wide.rs` and `no_std` SSE2.
use super::cpu::Pool;
use crate::Activation;
use std::arch::x86_64::*;
use std::cell::RefCell;
use std::fs::File;
use std::os::windows::fs::FileExt;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Isa {
    Avx512Vnni,
    Avx2,
    None,
}

#[inline]
fn has_avx512_vnni_hw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn has_avx2_f16c_hw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn active_isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        let force_avx2 = std::env::var("AIOS_CPU_AVX2_ONLY")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        if !force_avx2 && has_avx512_vnni_hw() {
            Isa::Avx512Vnni
        } else if has_avx2_f16c_hw() {
            Isa::Avx2
        } else {
            Isa::None
        }
    })
}

thread_local! {
    static REPACK_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF during parallel repack",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[inline]
pub(crate) fn supported() -> bool {
    active_isa() != Isa::None
}

pub(super) fn isa_name() -> &'static str {
    match active_isa() {
        Isa::Avx512Vnni => "avx512vnni",
        Isa::Avx2 => "avx2",
        Isa::None => "none",
    }
}

#[inline]
fn unpack_q4_scales(b: &[u8]) -> ([u8; 8], [u8; 8]) {
    let d = u32::from_le_bytes(b[4..8].try_into().unwrap());
    let m = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let extra = u32::from_le_bytes(b[12..16].try_into().unwrap());
    let unpack = |base: u32, low: u32| {
        let high = (low & 0x0f0f0f0f) | ((base >> 2) & 0x30303030);
        ((base & 0x3f3f3f3f) as u64 | ((high as u64) << 32)).to_le_bytes()
    };
    (unpack(d, extra), unpack(m, extra >> 4))
}

/// 16 rows × 256 Q4_K weights = 2,368 bytes = 37 exact 64B cache lines (+2.78% vs 16×144=2,304B).
/// Pre-unpacked `scales`/`mins` allow branchless 1-instruction loads inside `q4_group_n`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Q4_16x2 {
    pub qs: [[[u8; 32]; 16]; 4], // [chunk 0..4][pair 0..16][row 0..16 × 2B] = 2,048B
    pub scales: [[u8; 16]; 8],   // [group 0..8][row 0..16] = 128B
    pub mins: [[u8; 16]; 8],     // [group 0..8][row 0..16] = 128B
    pub d_f16: [u16; 16],        // 32B
    pub dm_f16: [u16; 16],       // 32B
}

/// 16 rows × 256 Q6_K weights = 3,392 bytes = 53 exact 64B cache lines (+0.95% vs 16×210=3,360B).
/// Interleaving `[qa, qc, qh]` per pair gives one contiguous linear prefetch stream and 3.35x faster 1-core decode.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub(crate) struct Q6_16x2 {
    /// `[half 0..2][sub 0..2][dp 0..8][0=qa, 1=qc, 2=qh][row 0..16 × 2B]` = 3,072B
    pub q: [[[[[u8; 32]; 3]; 8]; 2]; 2],
    /// `[group16 0..16][row 0..16]` = 256B
    pub scales: [[i8; 16]; 16],
    pub d_f16: [u16; 16],
    pub _pad: [u8; 32],
}

pub(crate) enum Transposed {
    Q4 {
        blocks: Vec<Q4_16x2>,
        cached: Vec<Expanded>,
        rows: usize,
        nb: usize,
        /// When `nb > 16 && groups % 2 == 0` (e.g., `down_proj`, `nb=38`), store blocks in
        /// 2-group contiguous tiles `(rg/2)*(2*nb) + bi*2 + (rg%2)` so each 512B activation
        /// slice stays L1D-hot across 2 groups (+17% on 1 core, ZERO 8T/16T load imbalance!).
        tiled: bool,
    },
    Q6 {
        blocks: Vec<Q6_16x2>,
        rows: usize,
        nb: usize,
    },
}

impl Transposed {
    pub fn rows(&self) -> usize {
        match self {
            Self::Q4 { rows, .. } | Self::Q6 { rows, .. } => *rows,
        }
    }

    pub fn groups(&self) -> usize {
        self.rows().div_ceil(16)
    }

    pub fn tile_size(&self) -> usize {
        match self {
            Self::Q4 { tiled: true, .. } => 2,
            _ => 1,
        }
    }

    pub fn byte_len(&self) -> usize {
        match self {
            Self::Q4 { blocks, cached, .. } => {
                blocks.len() * std::mem::size_of::<Q4_16x2>()
                    + cached.len() * std::mem::size_of::<Expanded>()
            }
            Self::Q6 { blocks, .. } => blocks.len() * std::mem::size_of::<Q6_16x2>(),
        }
    }

    pub fn bytes_needed(rows: usize, cols: usize, six: bool) -> usize {
        let g = rows.div_ceil(16);
        let nb = cols / 256;
        g * nb
            * if six {
                std::mem::size_of::<Q6_16x2>()
            } else {
                std::mem::size_of::<Q4_16x2>()
            }
    }

    pub fn from_q4(pool: &mut Pool, raw: &[u8], rows: usize, cols: usize) -> Self {
        let nb = cols / 256;
        let stride = nb * 144;
        let groups = rows.div_ceil(16);
        let tiled = false;
        let tile = 1usize;
        let tiles = groups / tile;
        let mut blocks: Vec<Q4_16x2> = Vec::with_capacity(groups * nb);
        unsafe {
            blocks.set_len(groups * nb);
        }
        let dst_ptr = blocks.as_mut_ptr() as usize;
        let n = pool.threads().min(tiles.div_ceil(8 / tile));
        pool.scope(n, |tid, nthreads| {
            let g0 = (tiles * tid / nthreads) * tile;
            let g1 = (tiles * (tid + 1) / nthreads) * tile;
            for rg in g0..g1 {
                for blk in 0..nb {
                    let mut dst = Q4_16x2 {
                        qs: [[[0; 32]; 16]; 4],
                        scales: [[0; 16]; 8],
                        mins: [[0; 16]; 8],
                        d_f16: [0; 16],
                        dm_f16: [0; 16],
                    };
                    for r in 0..16 {
                        let row = rg * 16 + r;
                        if row >= rows {
                            break;
                        }
                        let b = &raw[row * stride + blk * 144..][..144];
                        dst.d_f16[r] = u16::from_le_bytes([b[0], b[1]]);
                        dst.dm_f16[r] = u16::from_le_bytes([b[2], b[3]]);
                        let (sc, mn) = unpack_q4_scales(b);
                        for g in 0..8 {
                            dst.scales[g][r] = sc[g];
                            dst.mins[g][r] = mn[g];
                        }
                        for c in 0..4 {
                            for p in 0..16 {
                                dst.qs[c][p][2 * r] = b[16 + c * 32 + 2 * p];
                                dst.qs[c][p][2 * r + 1] = b[16 + c * 32 + 2 * p + 1];
                            }
                        }
                    }
                    let idx = if tiled {
                        (rg / 2) * (2 * nb) + blk * 2 + (rg % 2)
                    } else {
                        rg * nb + blk
                    };
                    unsafe {
                        *(dst_ptr as *mut Q4_16x2).add(idx) = dst;
                    }
                }
            }
        });
        Self::Q4 {
            blocks,
            rows,
            nb,
            tiled,
            cached: Vec::new(),
        }
    }

    pub fn from_q6(pool: &mut Pool, raw: &[u8], rows: usize, cols: usize) -> Self {
        let nb = cols / 256;
        let stride = nb * 210;
        let groups = rows.div_ceil(16);
        let mut blocks: Vec<Q6_16x2> = Vec::with_capacity(groups * nb);
        unsafe {
            blocks.set_len(groups * nb);
        }
        let dst_ptr = blocks.as_mut_ptr() as usize;
        let n = pool.threads().min(groups.div_ceil(8));
        pool.scope(n, |tid, nthreads| {
            let g0 = groups * tid / nthreads;
            let g1 = groups * (tid + 1) / nthreads;
            for rg in g0..g1 {
                for blk in 0..nb {
                    let mut dst = Q6_16x2 {
                        q: [[[[[0; 32]; 3]; 8]; 2]; 2],
                        scales: [[0; 16]; 16],
                        d_f16: [0; 16],
                        _pad: [0; 32],
                    };
                    for r in 0..16 {
                        let row = rg * 16 + r;
                        if row >= rows {
                            break;
                        }
                        let b = &raw[row * stride + blk * 210..][..210];
                        dst.d_f16[r] = u16::from_le_bytes([b[208], b[209]]);
                        for g in 0..16 {
                            dst.scales[g][r] = b[192 + g] as i8;
                        }
                        for half in 0..2 {
                            let ql_base = half * 64;
                            let qh_base = 128 + half * 32;
                            for sub in 0..2 {
                                for dp in 0..8 {
                                    let p = sub * 8 + dp;
                                    dst.q[half][sub][dp][0][2 * r] = b[ql_base + 2 * p];
                                    dst.q[half][sub][dp][0][2 * r + 1] = b[ql_base + 2 * p + 1];
                                    dst.q[half][sub][dp][1][2 * r] = b[ql_base + 32 + 2 * p];
                                    dst.q[half][sub][dp][1][2 * r + 1] =
                                        b[ql_base + 32 + 2 * p + 1];
                                    dst.q[half][sub][dp][2][2 * r] = b[qh_base + 2 * p];
                                    dst.q[half][sub][dp][2][2 * r + 1] = b[qh_base + 2 * p + 1];
                                }
                            }
                        }
                    }
                    unsafe {
                        *(dst_ptr as *mut Q6_16x2).add(rg * nb + blk) = dst;
                    }
                }
            }
        });
        Self::Q6 { blocks, rows, nb }
    }

    /// Parallel NVMe `seek_read` + SIMD transpose using independent per-thread `File` handles:
    /// ZERO Windows `FILE_OBJECT` lock contention, ZERO 318 MB temporary buffer, ZERO mmap page faults!
    pub fn from_q4_file(
        pool: &mut Pool,
        files: &[File],
        offset: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        let nb = cols / 256;
        let stride = nb * 144;
        let groups = rows.div_ceil(16);
        let tiled = false;
        let tile = 1usize;
        let tiles = groups / tile;
        let mut blocks: Vec<Q4_16x2> = Vec::with_capacity(groups * nb);
        unsafe {
            blocks.set_len(groups * nb);
        }
        let dst_ptr = blocks.as_mut_ptr() as usize;
        let n = pool
            .threads()
            .min(files.len())
            .min(tiles.div_ceil(8 / tile));
        pool.scope(n, |tid, nthreads| {
            let g0 = (tiles * tid / nthreads) * tile;
            let g1 = (tiles * (tid + 1) / nthreads) * tile;
            let f = &files[tid];
            // Read up to 64 groups (1024 rows, ~1.5-5.5 MB) per seek_read into a thread-local
            // reusable buffer (zero per-matrix VirtualAlloc/memset overhead!).
            const CHUNK_G: usize = 64;
            let max_bytes = (g1 - g0).min(CHUNK_G) * 16 * stride;
            REPACK_BUF.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < max_bytes {
                    buf.resize(max_bytes, 0);
                }
                let mut g = g0;
                while g < g1 {
                    let cg = (g1 - g).min(CHUNK_G);
                    let r_start = g * 16;
                    let r_end = ((g + cg) * 16).min(rows);
                    let byte_len = (r_end - r_start) * stride;
                    let raw = &mut buf[..byte_len];
                    read_exact_at(f, (offset + r_start * stride) as u64, raw)
                        .expect("verified GGUF parallel Q4 read failed");
                    for dg in 0..cg {
                        let rg = g + dg;
                        for blk in 0..nb {
                            let mut dst = Q4_16x2 {
                                qs: [[[0; 32]; 16]; 4],
                                scales: [[0; 16]; 8],
                                mins: [[0; 16]; 8],
                                d_f16: [0; 16],
                                dm_f16: [0; 16],
                            };
                            for r in 0..16 {
                                let row = rg * 16 + r;
                                if row >= rows {
                                    break;
                                }
                                let local_row = row - r_start;
                                let b = &raw[local_row * stride + blk * 144..][..144];
                                dst.d_f16[r] = u16::from_le_bytes([b[0], b[1]]);
                                dst.dm_f16[r] = u16::from_le_bytes([b[2], b[3]]);
                                let (sc, mn) = unpack_q4_scales(b);
                                for k in 0..8 {
                                    dst.scales[k][r] = sc[k];
                                    dst.mins[k][r] = mn[k];
                                }
                                for c in 0..4 {
                                    for p in 0..16 {
                                        dst.qs[c][p][2 * r] = b[16 + c * 32 + 2 * p];
                                        dst.qs[c][p][2 * r + 1] = b[16 + c * 32 + 2 * p + 1];
                                    }
                                }
                            }
                            let idx = if tiled {
                                (rg / 2) * (2 * nb) + blk * 2 + (rg % 2)
                            } else {
                                rg * nb + blk
                            };
                            unsafe {
                                *(dst_ptr as *mut Q4_16x2).add(idx) = dst;
                            }
                        }
                    }
                    g += cg;
                }
            });
        });
        Self::Q4 {
            blocks,
            rows,
            nb,
            tiled,
            cached: Vec::new(),
        }
    }

    pub fn from_q6_file(
        pool: &mut Pool,
        files: &[File],
        offset: usize,
        rows: usize,
        cols: usize,
    ) -> Self {
        let nb = cols / 256;
        let stride = nb * 210;
        let groups = rows.div_ceil(16);
        let mut blocks: Vec<Q6_16x2> = Vec::with_capacity(groups * nb);
        unsafe {
            blocks.set_len(groups * nb);
        }
        let dst_ptr = blocks.as_mut_ptr() as usize;
        let n = pool.threads().min(files.len()).min(groups.div_ceil(8));
        pool.scope(n, |tid, nthreads| {
            let g0 = groups * tid / nthreads;
            let g1 = groups * (tid + 1) / nthreads;
            let f = &files[tid];
            const CHUNK_G: usize = 64;
            let max_bytes = (g1 - g0).min(CHUNK_G) * 16 * stride;
            REPACK_BUF.with(|cell| {
                let mut buf = cell.borrow_mut();
                if buf.len() < max_bytes {
                    buf.resize(max_bytes, 0);
                }
                let mut g = g0;
                while g < g1 {
                    let cg = (g1 - g).min(CHUNK_G);
                    let r_start = g * 16;
                    let r_end = ((g + cg) * 16).min(rows);
                    let byte_len = (r_end - r_start) * stride;
                    let raw = &mut buf[..byte_len];
                    read_exact_at(f, (offset + r_start * stride) as u64, raw)
                        .expect("verified GGUF parallel Q6 read failed");
                    for dg in 0..cg {
                        let rg = g + dg;
                        for blk in 0..nb {
                            let mut dst = Q6_16x2 {
                                q: [[[[[0; 32]; 3]; 8]; 2]; 2],
                                scales: [[0; 16]; 16],
                                d_f16: [0; 16],
                                _pad: [0; 32],
                            };
                            for r in 0..16 {
                                let row = rg * 16 + r;
                                if row >= rows {
                                    break;
                                }
                                let local_row = row - r_start;
                                let b = &raw[local_row * stride + blk * 210..][..210];
                                dst.d_f16[r] = u16::from_le_bytes([b[208], b[209]]);
                                for k in 0..16 {
                                    dst.scales[k][r] = b[192 + k] as i8;
                                }
                                for half in 0..2 {
                                    let ql_base = half * 64;
                                    let qh_base = 128 + half * 32;
                                    for sub in 0..2 {
                                        for dp in 0..8 {
                                            let p = sub * 8 + dp;
                                            dst.q[half][sub][dp][0][2 * r] = b[ql_base + 2 * p];
                                            dst.q[half][sub][dp][0][2 * r + 1] =
                                                b[ql_base + 2 * p + 1];
                                            dst.q[half][sub][dp][1][2 * r] =
                                                b[ql_base + 32 + 2 * p];
                                            dst.q[half][sub][dp][1][2 * r + 1] =
                                                b[ql_base + 32 + 2 * p + 1];
                                            dst.q[half][sub][dp][2][2 * r] = b[qh_base + 2 * p];
                                            dst.q[half][sub][dp][2][2 * r + 1] =
                                                b[qh_base + 2 * p + 1];
                                        }
                                    }
                                }
                            }
                            unsafe {
                                *(dst_ptr as *mut Q6_16x2).add(rg * nb + blk) = dst;
                            }
                        }
                    }
                    g += cg;
                }
            });
        });
        Self::Q6 { blocks, rows, nb }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn store_rem16(dst: *mut f32, v: __m512, rem: usize) {
    if rem == 16 {
        unsafe { _mm512_storeu_ps(dst, v) };
    } else {
        let mask = ((1u32 << rem) - 1) as u16;
        unsafe { _mm512_mask_storeu_ps(dst, mask, v) };
    }
}

/// Accumulate one `Q4_16x2` block (`bi`) across `N` batch positions into `tot`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn q4_blk_n<const N: usize>(
    blk: &Q4_16x2,
    bi: usize,
    acts: &[&Activation; N],
    mask: __m256i,
    tot: &mut [__m512; N],
) {
    let mut blk_acc = [_mm512_setzero_si512(); N];
    let mut bias_acc = [_mm512_setzero_si512(); N];
    for c in 0..4 {
        let mut glo = [_mm512_setzero_si512(); N];
        let mut ghi = [_mm512_setzero_si512(); N];
        for p in 0..16 {
            let raw = unsafe { _mm256_load_si256(blk.qs[c][p].as_ptr().cast()) };
            let wlo = _mm512_cvtepu8_epi16(_mm256_and_si256(raw, mask));
            let whi = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask));
            let off_lo = bi * 256 + c * 64 + 2 * p;
            let off_hi = off_lo + 32;
            for t in 0..N {
                let xlo =
                    _mm512_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_lo) as *const i32) });
                let xhi =
                    _mm512_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_hi) as *const i32) });
                glo[t] = _mm512_dpwssd_epi32(glo[t], wlo, xlo);
                ghi[t] = _mm512_dpwssd_epi32(ghi[t], whi, xhi);
            }
        }
        let slo =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c].as_ptr().cast()) });
        let shi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c + 1].as_ptr().cast()) });
        let mlo = _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c].as_ptr().cast()) });
        let mhi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c + 1].as_ptr().cast()) });
        for t in 0..N {
            blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(glo[t], slo));
            blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(ghi[t], shi));
            let xslo = _mm512_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c) });
            let xshi =
                _mm512_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c + 1) });
            bias_acc[t] = _mm512_add_epi32(bias_acc[t], _mm512_mullo_epi32(mlo, xslo));
            bias_acc[t] = _mm512_add_epi32(bias_acc[t], _mm512_mullo_epi32(mhi, xshi));
        }
    }
    let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
    let dmv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.dm_f16.as_ptr().cast()) });
    for t in 0..N {
        let sv = _mm512_cvtepi32_ps(blk_acc[t]);
        let bv = _mm512_cvtepi32_ps(bias_acc[t]);
        tot[t] = _mm512_add_ps(
            tot[t],
            _mm512_sub_ps(_mm512_mul_ps(sv, dv), _mm512_mul_ps(bv, dmv)),
        );
    }
}

/// Compute 16 rows of Q4_16x2 across `N` batch positions (100% bit-exact!).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn q4_group_n<const N: usize>(group: &[Q4_16x2], acts: &[&Activation; N]) -> [__m512; N] {
    let mask = _mm256_set1_epi8(15);
    let mut tot = [_mm512_setzero_ps(); N];
    for (bi, blk) in group.iter().enumerate() {
        unsafe { q4_blk_n::<N>(blk, bi, acts, mask, &mut tot) };
    }
    for t in 0..N {
        tot[t] = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
    }
    tot
}

/// 2-group-tiled Q4_16x2 (`nb > 16`, e.g., `down_proj`): ONE contiguous stream, keeps each
/// 512B activation slice L1D-hot across 2 groups (+17% on 1 core, ZERO 8T/16T imbalance!).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q4_tiled_n<const N: usize>(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    debug_assert!(g0.is_multiple_of(2) && g1.is_multiple_of(2));
    let mask = _mm256_set1_epi8(15);
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    let steps: [__m512; N] = core::array::from_fn(|t| _mm512_set1_ps(a[t].step));
    for tg in (g0 / 2)..(g1 / 2) {
        let mut tots = [[_mm512_setzero_ps(); N]; 2];
        let base = tg * 2 * nb;
        for bi in 0..nb {
            let pair = &blocks[base + bi * 2..base + bi * 2 + 2];
            for r in 0..2 {
                unsafe { q4_blk_n::<N>(&pair[r], bi, &a, mask, &mut tots[r]) };
            }
        }
        for r in 0..2 {
            let r0 = (tg * 2 + r) * 16;
            let rem = (rows - r0).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16(
                        out.as_mut_ptr().add(t * batch_stride + r0),
                        _mm512_mul_ps(tots[r][t], steps[t]),
                        rem,
                    );
                }
            }
        }
    }
}

/// Compute 16 rows of Q6_16x2 across `N <= 4` batch positions (100% bit-exact!).
/// Each `(half, sub)` sums 4 groups of 16 weights: max `|sum| <= 4*16*32*8191*128 = 2,147,221,504 < i32::MAX`,
/// so summing the 4 scaled groups in `i32` and widening once per `(half, sub)` to `i64` is 100% overflow-proof.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn q6_group_n<const N: usize>(group: &[Q6_16x2], acts: &[&Activation; N]) -> [__m512; N] {
    let mask4 = _mm256_set1_epi8(15);
    let mask_h0 = _mm256_set1_epi8(0x30);
    let c32 = _mm512_set1_epi16(32);
    let mut tot = [_mm512_setzero_ps(); N];
    for (bi, blk) in group.iter().enumerate() {
        let mut lo64 = [_mm512_setzero_si512(); N];
        let mut hi64 = [_mm512_setzero_si512(); N];
        for half in 0..2 {
            for sub in 0..2 {
                let mut g0 = [_mm512_setzero_si512(); N];
                let mut g1 = [_mm512_setzero_si512(); N];
                let mut g2 = [_mm512_setzero_si512(); N];
                let mut g3 = [_mm512_setzero_si512(); N];
                let p_base = sub * 8;
                for dp in 0..8 {
                    let p = p_base + dp;
                    let qa = unsafe { _mm256_load_si256(blk.q[half][sub][dp][0].as_ptr().cast()) };
                    let qc = unsafe { _mm256_load_si256(blk.q[half][sub][dp][1].as_ptr().cast()) };
                    let qh = unsafe { _mm256_load_si256(blk.q[half][sub][dp][2].as_ptr().cast()) };
                    let base = bi * 256 + half * 128 + 2 * p;

                    let w0 = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(_mm256_or_si256(
                            _mm256_and_si256(qa, mask4),
                            _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_h0),
                        )),
                        c32,
                    );
                    for t in 0..N {
                        let x0 = _mm512_set1_epi32(unsafe {
                            *(acts[t].q.as_ptr().add(base) as *const i32)
                        });
                        g0[t] = _mm512_dpwssd_epi32(g0[t], w0, x0);
                    }

                    let w1 = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(_mm256_or_si256(
                            _mm256_and_si256(qc, mask4),
                            _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_h0),
                        )),
                        c32,
                    );
                    for t in 0..N {
                        let x1 = _mm512_set1_epi32(unsafe {
                            *(acts[t].q.as_ptr().add(base + 32) as *const i32)
                        });
                        g1[t] = _mm512_dpwssd_epi32(g1[t], w1, x1);
                    }

                    let w2 = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(_mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qa), mask4),
                            _mm256_and_si256(qh, mask_h0),
                        )),
                        c32,
                    );
                    for t in 0..N {
                        let x2 = _mm512_set1_epi32(unsafe {
                            *(acts[t].q.as_ptr().add(base + 64) as *const i32)
                        });
                        g2[t] = _mm512_dpwssd_epi32(g2[t], w2, x2);
                    }

                    let w3 = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(_mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(qc), mask4),
                            _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_h0),
                        )),
                        c32,
                    );
                    for t in 0..N {
                        let x3 = _mm512_set1_epi32(unsafe {
                            *(acts[t].q.as_ptr().add(base + 96) as *const i32)
                        });
                        g3[t] = _mm512_dpwssd_epi32(g3[t], w3, x3);
                    }
                }
                let sb = half * 8 + sub;
                let s0 =
                    _mm512_cvtepi8_epi32(unsafe { _mm_load_si128(blk.scales[sb].as_ptr().cast()) });
                let s1 = _mm512_cvtepi8_epi32(unsafe {
                    _mm_load_si128(blk.scales[sb + 2].as_ptr().cast())
                });
                let s2 = _mm512_cvtepi8_epi32(unsafe {
                    _mm_load_si128(blk.scales[sb + 4].as_ptr().cast())
                });
                let s3 = _mm512_cvtepi8_epi32(unsafe {
                    _mm_load_si128(blk.scales[sb + 6].as_ptr().cast())
                });
                for t in 0..N {
                    let a = _mm512_add_epi32(
                        _mm512_mullo_epi32(g0[t], s0),
                        _mm512_mullo_epi32(g1[t], s1),
                    );
                    let b = _mm512_add_epi32(
                        _mm512_mullo_epi32(g2[t], s2),
                        _mm512_mullo_epi32(g3[t], s3),
                    );
                    let sum32 = _mm512_add_epi32(a, b);
                    lo64[t] = _mm512_add_epi64(
                        lo64[t],
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum32)),
                    );
                    hi64[t] = _mm512_add_epi64(
                        hi64[t],
                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(sum32)),
                    );
                }
            }
        }
        let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
        for t in 0..N {
            let lo_f = _mm512_cvtepi64_ps(lo64[t]);
            let hi_f = _mm512_cvtepi64_ps(hi64[t]);
            let sv = _mm512_insertf32x8(_mm512_castps256_ps512(lo_f), hi_f, 1);
            tot[t] = _mm512_add_ps(tot[t], _mm512_mul_ps(sv, dv));
        }
    }
    for t in 0..N {
        tot[t] = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
    }
    tot
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q4_n<const N: usize>(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    // For single-token high-K matrices (`down_proj`, `nb=38`), processing 2 row-groups
    // simultaneously halves `act.q` (19.5 KB) L2 reloads and doubles `dpwssd` ILP (+11.7% on 1T)
    // with ZERO weight-layout change and ZERO multi-thread imbalance!
    if N == 1 && nb > 16 {
        let act = &acts[0];
        let mask = _mm256_set1_epi8(15);
        let step = _mm512_set1_ps(act.step);
        let mut rg = g0;
        while rg + 1 < g1 {
            let grp0 = &blocks[rg * nb..(rg + 1) * nb];
            let grp1 = &blocks[(rg + 1) * nb..(rg + 2) * nb];
            let mut tot0 = _mm512_setzero_ps();
            let mut tot1 = _mm512_setzero_ps();
            for bi in 0..nb {
                let b0 = &grp0[bi];
                let b1 = &grp1[bi];
                let mut blk0 = _mm512_setzero_si512();
                let mut blk1 = _mm512_setzero_si512();
                let mut bias0 = _mm512_setzero_si512();
                let mut bias1 = _mm512_setzero_si512();
                for c in 0..4 {
                    let mut glo0 = _mm512_setzero_si512();
                    let mut ghi0 = _mm512_setzero_si512();
                    let mut glo1 = _mm512_setzero_si512();
                    let mut ghi1 = _mm512_setzero_si512();
                    for p in 0..16 {
                        let off_lo = bi * 256 + c * 64 + 2 * p;
                        let off_hi = off_lo + 32;
                        let xlo = _mm512_set1_epi32(unsafe {
                            *(act.q.as_ptr().add(off_lo) as *const i32)
                        });
                        let xhi = _mm512_set1_epi32(unsafe {
                            *(act.q.as_ptr().add(off_hi) as *const i32)
                        });
                        let r0 = unsafe { _mm256_load_si256(b0.qs[c][p].as_ptr().cast()) };
                        let r1 = unsafe { _mm256_load_si256(b1.qs[c][p].as_ptr().cast()) };
                        glo0 = _mm512_dpwssd_epi32(
                            glo0,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(r0, mask)),
                            xlo,
                        );
                        ghi0 = _mm512_dpwssd_epi32(
                            ghi0,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(
                                _mm256_srli_epi16::<4>(r0),
                                mask,
                            )),
                            xhi,
                        );
                        glo1 = _mm512_dpwssd_epi32(
                            glo1,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(r1, mask)),
                            xlo,
                        );
                        ghi1 = _mm512_dpwssd_epi32(
                            ghi1,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(
                                _mm256_srli_epi16::<4>(r1),
                                mask,
                            )),
                            xhi,
                        );
                    }
                    let xslo =
                        _mm512_set1_epi32(unsafe { *act.sums.get_unchecked(bi * 8 + 2 * c) });
                    let xshi =
                        _mm512_set1_epi32(unsafe { *act.sums.get_unchecked(bi * 8 + 2 * c + 1) });
                    blk0 = _mm512_add_epi32(
                        blk0,
                        _mm512_mullo_epi32(
                            glo0,
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b0.scales[2 * c].as_ptr().cast())
                            }),
                        ),
                    );
                    blk0 = _mm512_add_epi32(
                        blk0,
                        _mm512_mullo_epi32(
                            ghi0,
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b0.scales[2 * c + 1].as_ptr().cast())
                            }),
                        ),
                    );
                    bias0 = _mm512_add_epi32(
                        bias0,
                        _mm512_mullo_epi32(
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b0.mins[2 * c].as_ptr().cast())
                            }),
                            xslo,
                        ),
                    );
                    bias0 = _mm512_add_epi32(
                        bias0,
                        _mm512_mullo_epi32(
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b0.mins[2 * c + 1].as_ptr().cast())
                            }),
                            xshi,
                        ),
                    );
                    blk1 = _mm512_add_epi32(
                        blk1,
                        _mm512_mullo_epi32(
                            glo1,
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b1.scales[2 * c].as_ptr().cast())
                            }),
                        ),
                    );
                    blk1 = _mm512_add_epi32(
                        blk1,
                        _mm512_mullo_epi32(
                            ghi1,
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b1.scales[2 * c + 1].as_ptr().cast())
                            }),
                        ),
                    );
                    bias1 = _mm512_add_epi32(
                        bias1,
                        _mm512_mullo_epi32(
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b1.mins[2 * c].as_ptr().cast())
                            }),
                            xslo,
                        ),
                    );
                    bias1 = _mm512_add_epi32(
                        bias1,
                        _mm512_mullo_epi32(
                            _mm512_cvtepu8_epi32(unsafe {
                                _mm_load_si128(b1.mins[2 * c + 1].as_ptr().cast())
                            }),
                            xshi,
                        ),
                    );
                }
                let dv0 = _mm512_cvtph_ps(unsafe { _mm256_load_si256(b0.d_f16.as_ptr().cast()) });
                let dmv0 = _mm512_cvtph_ps(unsafe { _mm256_load_si256(b0.dm_f16.as_ptr().cast()) });
                tot0 = _mm512_add_ps(
                    tot0,
                    _mm512_sub_ps(
                        _mm512_mul_ps(_mm512_cvtepi32_ps(blk0), dv0),
                        _mm512_mul_ps(_mm512_cvtepi32_ps(bias0), dmv0),
                    ),
                );
                let dv1 = _mm512_cvtph_ps(unsafe { _mm256_load_si256(b1.d_f16.as_ptr().cast()) });
                let dmv1 = _mm512_cvtph_ps(unsafe { _mm256_load_si256(b1.dm_f16.as_ptr().cast()) });
                tot1 = _mm512_add_ps(
                    tot1,
                    _mm512_sub_ps(
                        _mm512_mul_ps(_mm512_cvtepi32_ps(blk1), dv1),
                        _mm512_mul_ps(_mm512_cvtepi32_ps(bias1), dmv1),
                    ),
                );
            }
            let r0 = rg * 16;
            let rem0 = (rows - r0).min(16);
            unsafe {
                store_rem16(out.as_mut_ptr().add(r0), _mm512_mul_ps(tot0, step), rem0);
            }
            let r1 = (rg + 1) * 16;
            let rem1 = (rows - r1).min(16);
            unsafe {
                store_rem16(out.as_mut_ptr().add(r1), _mm512_mul_ps(tot1, step), rem1);
            }
            rg += 2;
        }
        if rg < g1 {
            let a = [act];
            let vals = unsafe { q4_group_n::<1>(&blocks[rg * nb..(rg + 1) * nb], &a) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            unsafe {
                store_rem16(out.as_mut_ptr().add(r0), vals[0], rem);
            }
        }
        return;
    }
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q4_group_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), vals[t], rem);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q6_n<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q6_group_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), vals[t], rem);
            }
        }
    }
}

/// For `batch = 5..=8`, process each 16-row Q6 group (33-128 KB, fits in L2) once from DRAM
/// and split `acts` into `4 + R` in-cache passes so weights are NEVER re-read from DRAM!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q6_4_plus<const R: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let a0: [&Activation; 4] = core::array::from_fn(|i| &acts[i]);
    let a1: [&Activation; R] = core::array::from_fn(|i| &acts[4 + i]);
    for rg in g0..g1 {
        let grp = &blocks[rg * nb..(rg + 1) * nb];
        let v0 = unsafe { q6_group_n::<4>(grp, &a0) };
        let v1 = unsafe { q6_group_n::<R>(grp, &a1) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..4 {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), v0[t], rem);
            }
        }
        for t in 0..R {
            unsafe {
                store_rem16(
                    out.as_mut_ptr().add((4 + t) * batch_stride + r0),
                    v1[t],
                    rem,
                );
            }
        }
    }
}

/// Accumulate one `Q4_16x2` block (`bi`) across wide `batch <= 64` into `tot[..batch]`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn q4_blk_wide(
    blk: &Q4_16x2,
    bi: usize,
    acts: &[Activation],
    mask: __m256i,
    tot: &mut [__m512; 64],
) {
    let batch = acts.len();
    let mut blk_acc = [_mm512_setzero_si512(); 64];
    let mut bias_acc = [_mm512_setzero_si512(); 64];
    let mut wlo = [_mm512_setzero_si512(); 16];
    let mut whi = [_mm512_setzero_si512(); 16];
    for c in 0..4 {
        for p in 0..16 {
            let raw = unsafe { _mm256_load_si256(blk.qs[c][p].as_ptr().cast()) };
            wlo[p] = _mm512_cvtepu8_epi16(_mm256_and_si256(raw, mask));
            whi[p] = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask));
        }
        let slo =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c].as_ptr().cast()) });
        let shi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c + 1].as_ptr().cast()) });
        let mlo = _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c].as_ptr().cast()) });
        let mhi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c + 1].as_ptr().cast()) });
        let base = bi * 256 + c * 64;
        let mut b = 0;
        while b < batch {
            macro_rules! inner {
                ($n:expr) => {{
                    let mut glo = [_mm512_setzero_si512(); $n];
                    let mut ghi = [_mm512_setzero_si512(); $n];
                    for p in 0..16 {
                        let wl = wlo[p];
                        let wh = whi[p];
                        let off_lo = base + 2 * p;
                        let off_hi = off_lo + 32;
                        for t in 0..$n {
                            let qp = acts[b + t].q.as_ptr();
                            let xlo = _mm512_set1_epi32(unsafe { *(qp.add(off_lo) as *const i32) });
                            let xhi = _mm512_set1_epi32(unsafe { *(qp.add(off_hi) as *const i32) });
                            glo[t] = _mm512_dpwssd_epi32(glo[t], wl, xlo);
                            ghi[t] = _mm512_dpwssd_epi32(ghi[t], wh, xhi);
                        }
                    }
                    for t in 0..$n {
                        let idx = b + t;
                        blk_acc[idx] =
                            _mm512_add_epi32(blk_acc[idx], _mm512_mullo_epi32(glo[t], slo));
                        blk_acc[idx] =
                            _mm512_add_epi32(blk_acc[idx], _mm512_mullo_epi32(ghi[t], shi));
                        let xslo = _mm512_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c)
                        });
                        let xshi = _mm512_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c + 1)
                        });
                        bias_acc[idx] =
                            _mm512_add_epi32(bias_acc[idx], _mm512_mullo_epi32(mlo, xslo));
                        bias_acc[idx] =
                            _mm512_add_epi32(bias_acc[idx], _mm512_mullo_epi32(mhi, xshi));
                    }
                    b += $n;
                }};
            }
            match batch - b {
                8.. => inner!(8),
                7 => inner!(7),
                6 => inner!(6),
                5 => inner!(5),
                4 => inner!(4),
                3 => inner!(3),
                2 => inner!(2),
                _ => inner!(1),
            }
        }
    }
    let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
    let dmv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.dm_f16.as_ptr().cast()) });
    for t in 0..batch {
        let sv = _mm512_cvtepi32_ps(blk_acc[t]);
        let bv = _mm512_cvtepi32_ps(bias_acc[t]);
        tot[t] = _mm512_add_ps(
            tot[t],
            _mm512_sub_ps(_mm512_mul_ps(sv, dv), _mm512_mul_ps(bv, dmv)),
        );
    }
}

/// L1-unpacked wide-batch (`acts.len() > 8`, up to 64) Q4_16x2 kernel:
/// Unpacks each 64-weight chunk ONCE into 2 KB of L1-resident ZMM vectors (`wlo[16]`, `whi[16]`),
/// then executes pure `_mm512_dpwssd_epi32` across all `batch` tokens with ZERO repeated unpacking!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn q4_group_wide(group: &[Q4_16x2], acts: &[Activation], tot: &mut [__m512; 64]) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask = _mm256_set1_epi8(15);
    for t in 0..batch {
        tot[t] = _mm512_setzero_ps();
    }
    for (bi, blk) in group.iter().enumerate() {
        unsafe { q4_blk_wide(blk, bi, acts, mask, tot) };
    }
    for t in 0..batch {
        tot[t] = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q4_tiled_wide(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    debug_assert!(g0.is_multiple_of(2) && g1.is_multiple_of(2));
    let batch = acts.len();
    let mask = _mm256_set1_epi8(15);
    let mut tots = [[_mm512_setzero_ps(); 64]; 2];
    for tg in (g0 / 2)..(g1 / 2) {
        for r in 0..2 {
            for t in 0..batch {
                tots[r][t] = _mm512_setzero_ps();
            }
        }
        let base = tg * 2 * nb;
        for bi in 0..nb {
            let pair = &blocks[base + bi * 2..base + bi * 2 + 2];
            for r in 0..2 {
                unsafe { q4_blk_wide(&pair[r], bi, acts, mask, &mut tots[r]) };
            }
        }
        for r in 0..2 {
            let r0 = (tg * 2 + r) * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                let res = _mm512_mul_ps(tots[r][t], _mm512_set1_ps(acts[t].step));
                unsafe {
                    store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), res, rem);
                }
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q4_wide(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    let mut tot = [_mm512_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { q4_group_wide(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), tot[t], rem);
            }
        }
    }
}

/// L1-unpacked wide-batch (`acts.len() > 8`, up to 64) Q6_16x2 kernel:
/// Unpacks each `(half, sub)` (64 weights × 16 rows = 2 KB) ONCE into L1 ZMM arrays `w0..w3[8]`,
/// then executes pure `_mm512_dpwssd_epi32` across all `batch` tokens — cuts Q6 prefill unpack by 4x-16x!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q6_wide(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask4 = _mm256_set1_epi8(15);
    let mask_h0 = _mm256_set1_epi8(0x30);
    let c32 = _mm512_set1_epi16(32);
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut lo64 = [_mm512_setzero_si512(); 64];
    let mut hi64 = [_mm512_setzero_si512(); 64];
    let mut w0 = [_mm512_setzero_si512(); 8];
    let mut w1 = [_mm512_setzero_si512(); 8];
    let mut w2 = [_mm512_setzero_si512(); 8];
    let mut w3 = [_mm512_setzero_si512(); 8];
    for rg in g0..g1 {
        let grp = &blocks[rg * nb..(rg + 1) * nb];
        for t in 0..batch {
            tot[t] = _mm512_setzero_ps();
        }
        for (bi, blk) in grp.iter().enumerate() {
            for t in 0..batch {
                lo64[t] = _mm512_setzero_si512();
                hi64[t] = _mm512_setzero_si512();
            }
            for half in 0..2 {
                for sub in 0..2 {
                    for dp in 0..8 {
                        let qa =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][0].as_ptr().cast()) };
                        let qc =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][1].as_ptr().cast()) };
                        let qh =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][2].as_ptr().cast()) };
                        w0[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qa, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w1[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qc, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w2[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qa), mask4),
                                _mm256_and_si256(qh, mask_h0),
                            )),
                            c32,
                        );
                        w3[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qc), mask4),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                    }
                    let sb = half * 8 + sub;
                    let s0 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb].as_ptr().cast())
                    });
                    let s1 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 2].as_ptr().cast())
                    });
                    let s2 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 4].as_ptr().cast())
                    });
                    let s3 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 6].as_ptr().cast())
                    });
                    let p_base = sub * 8;
                    let mut b = 0;
                    while b < batch {
                        macro_rules! inner {
                            ($n:expr) => {{
                                let mut g0 = [_mm512_setzero_si512(); $n];
                                let mut g1 = [_mm512_setzero_si512(); $n];
                                let mut g2 = [_mm512_setzero_si512(); $n];
                                let mut g3 = [_mm512_setzero_si512(); $n];
                                for dp in 0..8 {
                                    let base = bi * 256 + half * 128 + 2 * (p_base + dp);
                                    let v0 = w0[dp];
                                    let v1 = w1[dp];
                                    let v2 = w2[dp];
                                    let v3 = w3[dp];
                                    for t in 0..$n {
                                        let qp = acts[b + t].q.as_ptr();
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v0,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base) as *const i32)
                                            }),
                                        );
                                        g1[t] = _mm512_dpwssd_epi32(
                                            g1[t],
                                            v1,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 32) as *const i32)
                                            }),
                                        );
                                        g2[t] = _mm512_dpwssd_epi32(
                                            g2[t],
                                            v2,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 64) as *const i32)
                                            }),
                                        );
                                        g3[t] = _mm512_dpwssd_epi32(
                                            g3[t],
                                            v3,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 96) as *const i32)
                                            }),
                                        );
                                    }
                                }
                                for t in 0..$n {
                                    let idx = b + t;
                                    let a = _mm512_add_epi32(
                                        _mm512_mullo_epi32(g0[t], s0),
                                        _mm512_mullo_epi32(g1[t], s1),
                                    );
                                    let c = _mm512_add_epi32(
                                        _mm512_mullo_epi32(g2[t], s2),
                                        _mm512_mullo_epi32(g3[t], s3),
                                    );
                                    let sum32 = _mm512_add_epi32(a, c);
                                    lo64[idx] = _mm512_add_epi64(
                                        lo64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum32)),
                                    );
                                    hi64[idx] = _mm512_add_epi64(
                                        hi64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(
                                            sum32,
                                        )),
                                    );
                                }
                                b += $n;
                            }};
                        }
                        match batch - b {
                            6.. => inner!(6),
                            5 => inner!(5),
                            4 => inner!(4),
                            3 => inner!(3),
                            2 => inner!(2),
                            _ => inner!(1),
                        }
                    }
                }
            }
            let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
            for t in 0..batch {
                let lo_f = _mm512_cvtepi64_ps(lo64[t]);
                let hi_f = _mm512_cvtepi64_ps(hi64[t]);
                let sv = _mm512_insertf32x8(_mm512_castps256_ps512(lo_f), hi_f, 1);
                tot[t] = _mm512_add_ps(tot[t], _mm512_mul_ps(sv, dv));
            }
        }
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            let res = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), res, rem);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn pick_q6_wide(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 64],
) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask4 = _mm256_set1_epi8(15);
    let mask_h0 = _mm256_set1_epi8(0x30);
    let c32 = _mm512_set1_epi16(32);
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut lo64 = [_mm512_setzero_si512(); 64];
    let mut hi64 = [_mm512_setzero_si512(); 64];
    let mut w0 = [_mm512_setzero_si512(); 8];
    let mut w1 = [_mm512_setzero_si512(); 8];
    let mut w2 = [_mm512_setzero_si512(); 8];
    let mut w3 = [_mm512_setzero_si512(); 8];
    for rg in g0..g1 {
        let grp = &blocks[rg * nb..(rg + 1) * nb];
        for t in 0..batch {
            tot[t] = _mm512_setzero_ps();
        }
        for (bi, blk) in grp.iter().enumerate() {
            for t in 0..batch {
                lo64[t] = _mm512_setzero_si512();
                hi64[t] = _mm512_setzero_si512();
            }
            for half in 0..2 {
                for sub in 0..2 {
                    for dp in 0..8 {
                        let qa =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][0].as_ptr().cast()) };
                        let qc =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][1].as_ptr().cast()) };
                        let qh =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][2].as_ptr().cast()) };
                        w0[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qa, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w1[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qc, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w2[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qa), mask4),
                                _mm256_and_si256(qh, mask_h0),
                            )),
                            c32,
                        );
                        w3[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qc), mask4),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                    }
                    let sb = half * 8 + sub;
                    let s0 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb].as_ptr().cast())
                    });
                    let s1 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 2].as_ptr().cast())
                    });
                    let s2 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 4].as_ptr().cast())
                    });
                    let s3 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 6].as_ptr().cast())
                    });
                    let p_base = sub * 8;
                    let mut b = 0;
                    while b < batch {
                        macro_rules! inner {
                            ($n:expr) => {{
                                let mut g0 = [_mm512_setzero_si512(); $n];
                                let mut g1 = [_mm512_setzero_si512(); $n];
                                let mut g2 = [_mm512_setzero_si512(); $n];
                                let mut g3 = [_mm512_setzero_si512(); $n];
                                for dp in 0..8 {
                                    let base = bi * 256 + half * 128 + 2 * (p_base + dp);
                                    let v0 = w0[dp];
                                    let v1 = w1[dp];
                                    let v2 = w2[dp];
                                    let v3 = w3[dp];
                                    for t in 0..$n {
                                        let qp = acts[b + t].q.as_ptr();
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v0,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base) as *const i32)
                                            }),
                                        );
                                        g1[t] = _mm512_dpwssd_epi32(
                                            g1[t],
                                            v1,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 32) as *const i32)
                                            }),
                                        );
                                        g2[t] = _mm512_dpwssd_epi32(
                                            g2[t],
                                            v2,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 64) as *const i32)
                                            }),
                                        );
                                        g3[t] = _mm512_dpwssd_epi32(
                                            g3[t],
                                            v3,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 96) as *const i32)
                                            }),
                                        );
                                    }
                                }
                                for t in 0..$n {
                                    let idx = b + t;
                                    let a = _mm512_add_epi32(
                                        _mm512_mullo_epi32(g0[t], s0),
                                        _mm512_mullo_epi32(g1[t], s1),
                                    );
                                    let c = _mm512_add_epi32(
                                        _mm512_mullo_epi32(g2[t], s2),
                                        _mm512_mullo_epi32(g3[t], s3),
                                    );
                                    let sum32 = _mm512_add_epi32(a, c);
                                    lo64[idx] = _mm512_add_epi64(
                                        lo64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum32)),
                                    );
                                    hi64[idx] = _mm512_add_epi64(
                                        hi64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(
                                            sum32,
                                        )),
                                    );
                                }
                                b += $n;
                            }};
                        }
                        match batch - b {
                            6.. => inner!(6),
                            5 => inner!(5),
                            4 => inner!(4),
                            3 => inner!(3),
                            2 => inner!(2),
                            _ => inner!(1),
                        }
                    }
                }
            }
            let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
            for t in 0..batch {
                let lo_f = _mm512_cvtepi64_ps(lo64[t]);
                let hi_f = _mm512_cvtepi64_ps(hi64[t]);
                let sv = _mm512_insertf32x8(_mm512_castps256_ps512(lo_f), hi_f, 1);
                tot[t] = _mm512_add_ps(tot[t], _mm512_mul_ps(sv, dv));
            }
        }
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            let res = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
            unsafe {
                update_best16(res, r0, rem, &mut best[t]);
            }
        }
    }
}

pub(super) fn shared_pick_supported() -> bool {
    matches!(active_isa(), Isa::Avx512Vnni)
}
pub(super) fn shared_pick(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    act: &[Activation],
    best: &mut [(f32, u32); 64],
) {
    assert!(shared_pick_supported() && (9..=64).contains(&act.len()));
    let Transposed::Q6 {
        blocks, rows, nb, ..
    } = mat
    else {
        unreachable!()
    };
    unsafe { pick_q6_wide(blocks, *nb, *rows, g0, g1, act, best) }
}
/// Dispatch any `batch >= 1` across 16-row groups `g0..g1` in ONE DRAM pass per group!
#[inline]
fn run_groups_avx512(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    if let Transposed::Q4 {
        cached,
        rows,
        tiled: false,
        ..
    } = mat
    {
        let w = width(acts.len(), true, pipe_mode() & 2 != 0);
        if !cached.is_empty() || w != width(acts.len(), true, false) {
            return unsafe { pipe_down(mat, w, *rows, g0, g1, acts, out, batch_stride) };
        }
    }
    macro_rules! go_q4 {
        ($b:expr, $nb:expr, $r:expr, $n:expr) => {
            unsafe { run_q4_n::<$n>($b, $nb, $r, g0, g1, acts, out, batch_stride) }
        };
    }
    macro_rules! go_q4_tiled {
        ($b:expr, $nb:expr, $r:expr, $n:expr) => {
            unsafe { run_q4_tiled_n::<$n>($b, $nb, $r, g0, g1, acts, out, batch_stride) }
        };
    }
    macro_rules! go_q6 {
        ($b:expr, $nb:expr, $r:expr, $n:expr) => {
            unsafe { run_q6_n::<$n>($b, $nb, $r, g0, g1, acts, out, batch_stride) }
        };
    }
    macro_rules! go_q6_hi {
        ($b:expr, $nb:expr, $r:expr, $rem:expr) => {
            unsafe { run_q6_4_plus::<$rem>($b, $nb, $r, g0, g1, acts, out, batch_stride) }
        };
    }
    match mat {
        Transposed::Q4 {
            blocks,
            rows,
            nb,
            tiled: true,
            ..
        } => match acts.len() {
            1 => go_q4_tiled!(blocks, *nb, *rows, 1),
            2 => go_q4_tiled!(blocks, *nb, *rows, 2),
            3 => go_q4_tiled!(blocks, *nb, *rows, 3),
            4 => go_q4_tiled!(blocks, *nb, *rows, 4),
            5 => go_q4_tiled!(blocks, *nb, *rows, 5),
            6 => go_q4_tiled!(blocks, *nb, *rows, 6),
            7 => go_q4_tiled!(blocks, *nb, *rows, 7),
            8 => go_q4_tiled!(blocks, *nb, *rows, 8),
            _ => unsafe { run_q4_tiled_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
        Transposed::Q4 {
            blocks,
            rows,
            nb,
            tiled: false,
            ..
        } => match acts.len() {
            1 => go_q4!(blocks, *nb, *rows, 1),
            2 => go_q4!(blocks, *nb, *rows, 2),
            3 => go_q4!(blocks, *nb, *rows, 3),
            4 => go_q4!(blocks, *nb, *rows, 4),
            5 => go_q4!(blocks, *nb, *rows, 5),
            6 => go_q4!(blocks, *nb, *rows, 6),
            7 => go_q4!(blocks, *nb, *rows, 7),
            8 => go_q4!(blocks, *nb, *rows, 8),
            _ if *nb == 38 && acts.len() <= 32 => unsafe {
                run_q4_wide8(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            _ => unsafe { run_q4_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
        Transposed::Q6 {
            blocks, rows, nb, ..
        } => match acts.len() {
            1 => go_q6!(blocks, *nb, *rows, 1),
            2 => go_q6!(blocks, *nb, *rows, 2),
            3 => go_q6!(blocks, *nb, *rows, 3),
            4 => go_q6!(blocks, *nb, *rows, 4),
            5 if *nb == 38 => unsafe {
                joint_q6::<5>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            5 => go_q6_hi!(blocks, *nb, *rows, 1),
            6 if *nb == 38 => unsafe {
                joint_q6::<6>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            6 => go_q6_hi!(blocks, *nb, *rows, 2),
            7 if *nb == 38 => unsafe {
                joint_q6::<7>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            7 => go_q6_hi!(blocks, *nb, *rows, 3),
            8 if *nb == 38 => unsafe {
                joint_q6::<8>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            8 => go_q6_hi!(blocks, *nb, *rows, 4),
            _ if *nb == 38 && acts.len() <= 32 => unsafe {
                mul8(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            _ => unsafe { run_q6_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
    }
}

pub(crate) fn run_groups(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    match active_isa() {
        Isa::Avx512Vnni => run_groups_avx512(mat, g0, g1, acts, out, batch_stride),
        Isa::Avx2 => run_groups_avx2(mat, g0, g1, acts, out, batch_stride),
        Isa::None => unreachable!(),
    }
}

/// Chunked linear-stream fused Gate + Up + SwiGLU:
/// Processes `CHUNK = 32` 16-row groups (512 rows = 737 KB) of `gate` in one unbroken linear stream,
/// then 32 groups of `up` in one unbroken linear stream into an L1-hot buffer, then runs `swiglu_slice`
/// once per 512 floats (eliminates dual-stream hardware prefetcher thrashing and 32x vzeroupper calls).
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_swiglu_n<const N: usize>(
    gb: &[Q4_16x2],
    ub: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 32;
    const CHUNK_R: usize = CHUNK_G * 16;
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    let mut up_buf = [[0.0f32; CHUNK_R]; N];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            let gv = unsafe { q4_group_n::<N>(&gb[rg * nb..(rg + 1) * nb], &a) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16(out.as_mut_ptr().add(t * rows + r0), gv[t], rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            let uv = unsafe { q4_group_n::<N>(&ub[rg * nb..(rg + 1) * nb], &a) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16(up_buf[t].as_mut_ptr().add(dg * 16), uv[t], rem);
                }
            }
        }
        for t in 0..N {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}

/// Wide-batch (`acts.len() > 8`, up to 64) L1-unpacked fused Gate + Up + SwiGLU:
/// Uses `q4_group_wide` so each gate/up block is unpacked ONCE across all `batch` tokens!
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_swiglu_wide(
    gb: &[Q4_16x2],
    ub: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 8;
    const CHUNK_R: usize = CHUNK_G * 16;
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mut up_buf = [[0.0f32; CHUNK_R]; 64];
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { q4_group_wide(&gb[rg * nb..(rg + 1) * nb], acts, &mut tot) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(out.as_mut_ptr().add(t * rows + r0), tot[t], rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { q4_group_wide(&ub[rg * nb..(rg + 1) * nb], acts, &mut tot) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(up_buf[t].as_mut_ptr().add(dg * 16), tot[t], rem);
                }
            }
        }
        for t in 0..batch {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}

#[inline]
fn run_swiglu_groups_avx512(
    gate: &Transposed,
    up: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    if let Transposed::Q4 {
        cached,
        rows,
        tiled: false,
        ..
    } = gate
    {
        let w = width(acts.len(), false, pipe_mode() & 2 != 0);
        if !cached.is_empty() || w != width(acts.len(), false, false) {
            return unsafe { pipe_gate(gate, up, w, w, *rows, g0, g1, acts, out) };
        }
    }
    let (
        Transposed::Q4 {
            blocks: gb,
            rows,
            nb,
            tiled: false,
            ..
        },
        Transposed::Q4 {
            blocks: ub,
            tiled: false,
            ..
        },
    ) = (gate, up)
    else {
        unreachable!();
    };
    macro_rules! go {
        ($n:expr) => {
            unsafe { run_swiglu_n::<$n>(gb, ub, *nb, *rows, g0, g1, acts, out) }
        };
    }
    match acts.len() {
        1 => go!(1),
        2 => go!(2),
        3 => go!(3),
        4 => go!(4),
        5 => go!(5),
        6 => go!(6),
        7 => go!(7),
        8 => go!(8),
        _ if acts.len() <= 32 => unsafe { run_swiglu_wide8(gb, ub, *nb, *rows, g0, g1, acts, out) },
        _ => unsafe { run_swiglu_wide(gb, ub, *nb, *rows, g0, g1, acts, out) },
    }
}

pub(crate) fn run_swiglu_groups(
    gate: &Transposed,
    up: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    match active_isa() {
        Isa::Avx512Vnni => run_swiglu_groups_avx512(gate, up, g0, g1, acts, out),
        Isa::Avx2 => run_swiglu_groups_avx2(gate, up, g0, g1, acts, out),
        Isa::None => unreachable!(),
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn update_best16(vals: __m512, r0: usize, rem: usize, best: &mut (f32, u32)) {
    const SKIP: usize = 151_644;
    // Fast path: skip 99.8% of vocab groups in 1 cycle when no lane exceeds current max!
    let cmp = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(vals, _mm512_set1_ps(best.0));
    if cmp != 0 {
        let mut tmp = [0.0f32; 16];
        unsafe { _mm512_storeu_ps(tmp.as_mut_ptr(), vals) };
        let (mut bv, mut bi) = *best;
        for i in 0..rem {
            let id = r0 + i;
            let v = tmp[i];
            if id != SKIP && v > bv {
                bv = v;
                bi = id as u32;
            }
        }
        *best = (bv, bi);
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_pick_n<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q6_group_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe { update_best16(vals[t], r0, rem, &mut best[t]) };
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[allow(dead_code)]
unsafe fn run_pick_4_plus<const R: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let a0: [&Activation; 4] = core::array::from_fn(|i| &acts[i]);
    let a1: [&Activation; R] = core::array::from_fn(|i| &acts[4 + i]);
    for rg in g0..g1 {
        let grp = &blocks[rg * nb..(rg + 1) * nb];
        let v0 = unsafe { q6_group_n::<4>(grp, &a0) };
        let v1 = unsafe { q6_group_n::<R>(grp, &a1) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..4 {
            unsafe { update_best16(v0[t], r0, rem, &mut best[t]) };
        }
        for t in 0..R {
            unsafe { update_best16(v1[t], r0, rem, &mut best[4 + t]) };
        }
    }
}

#[inline]
fn run_pick_groups_avx512(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let Transposed::Q6 {
        blocks, rows, nb, ..
    } = mat
    else {
        unreachable!();
    };
    match acts.len() {
        1 => unsafe { run_pick_n::<1>(blocks, *nb, *rows, g0, g1, acts, best) },
        2 => unsafe { run_pick_n::<2>(blocks, *nb, *rows, g0, g1, acts, best) },
        3 => unsafe { run_pick_n::<3>(blocks, *nb, *rows, g0, g1, acts, best) },
        4 => unsafe { run_pick_n::<4>(blocks, *nb, *rows, g0, g1, acts, best) },
        5 => unsafe { joint_pick::<5>(blocks, *nb, *rows, g0, g1, acts, best) },
        6 => unsafe { joint_pick::<6>(blocks, *nb, *rows, g0, g1, acts, best) },
        7 => unsafe { joint_pick::<7>(blocks, *nb, *rows, g0, g1, acts, best) },
        8 => unsafe { joint_pick::<8>(blocks, *nb, *rows, g0, g1, acts, best) },
        _ => unreachable!(),
    }
}

pub(crate) fn run_pick_groups(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    match active_isa() {
        Isa::Avx512Vnni => run_pick_groups_avx512(mat, g0, g1, acts, best),
        Isa::Avx2 => run_pick_groups_avx2(mat, g0, g1, acts, best),
        Isa::None => unreachable!(),
    }
}

// ============================================================================
// Commodity PC AVX2 + F16C + FMA Transposed Kernels (Intel Core 12/13/14th,
// AMD Zen 2/3, and any x86-64 CPU without AVX-512 VNNI).
// Operates on the EXACT same `Q4_16x2` / `Q6_16x2` blocks using dual 8-lane
// YMM accumulators (`lo8` = rows 0..8, `hi8` = rows 8..16) with `_mm256_madd_epi16`:
// ZERO horizontal sums, ZERO extra RAM, 100.000% bit-exact!
// ============================================================================

#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn store_rem16_avx2(dst: *mut f32, v0: __m256, v1: __m256, rem: usize) {
    if rem == 16 {
        unsafe {
            _mm256_storeu_ps(dst, v0);
            _mm256_storeu_ps(dst.add(8), v1);
        }
    } else {
        let mut tmp = [0.0f32; 16];
        unsafe {
            _mm256_storeu_ps(tmp.as_mut_ptr(), v0);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v1);
            std::ptr::copy_nonoverlapping(tmp.as_ptr(), dst, rem);
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn i64x8_to_ps(lo4: __m256i, hi4: __m256i) -> __m256 {
    #[repr(C, align(32))]
    struct Buf([i64; 8]);
    let mut b = Buf([0; 8]);
    unsafe {
        _mm256_store_si256(b.0.as_mut_ptr().cast(), lo4);
        _mm256_store_si256(b.0.as_mut_ptr().add(4).cast(), hi4);
    }
    let f = [
        b.0[0] as f32,
        b.0[1] as f32,
        b.0[2] as f32,
        b.0[3] as f32,
        b.0[4] as f32,
        b.0[5] as f32,
        b.0[6] as f32,
        b.0[7] as f32,
    ];
    unsafe { _mm256_loadu_ps(f.as_ptr()) }
}

/// Accumulate one `Q4_16x2` block (`bi`) across `N <= 3` batch positions using AVX2 dual-8-lane YMM.
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q4_blk_avx2_n<const N: usize>(
    blk: &Q4_16x2,
    bi: usize,
    acts: &[&Activation; N],
    mask: __m128i,
    tot0: &mut [__m256; N],
    tot1: &mut [__m256; N],
) {
    let mut blk0 = [_mm256_setzero_si256(); N];
    let mut blk1 = [_mm256_setzero_si256(); N];
    let mut bias0 = [_mm256_setzero_si256(); N];
    let mut bias1 = [_mm256_setzero_si256(); N];
    for c in 0..4 {
        let mut glo0 = [_mm256_setzero_si256(); N];
        let mut glo1 = [_mm256_setzero_si256(); N];
        let mut ghi0 = [_mm256_setzero_si256(); N];
        let mut ghi1 = [_mm256_setzero_si256(); N];
        for p in 0..16 {
            let raw0 = unsafe { _mm_load_si128(blk.qs[c][p].as_ptr().cast()) };
            let raw1 = unsafe { _mm_load_si128(blk.qs[c][p].as_ptr().add(16).cast()) };
            let wlo0 = _mm256_cvtepu8_epi16(_mm_and_si128(raw0, mask));
            let wlo1 = _mm256_cvtepu8_epi16(_mm_and_si128(raw1, mask));
            let whi0 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(raw0), mask));
            let whi1 = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask));
            let off_lo = bi * 256 + c * 64 + 2 * p;
            let off_hi = off_lo + 32;
            for t in 0..N {
                let xlo =
                    _mm256_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_lo) as *const i32) });
                let xhi =
                    _mm256_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_hi) as *const i32) });
                glo0[t] = _mm256_add_epi32(glo0[t], _mm256_madd_epi16(wlo0, xlo));
                glo1[t] = _mm256_add_epi32(glo1[t], _mm256_madd_epi16(wlo1, xlo));
                ghi0[t] = _mm256_add_epi32(ghi0[t], _mm256_madd_epi16(whi0, xhi));
                ghi1[t] = _mm256_add_epi32(ghi1[t], _mm256_madd_epi16(whi1, xhi));
            }
        }
        let slo0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.scales[2 * c].as_ptr().cast()) });
        let slo1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.scales[2 * c].as_ptr().add(8).cast())
        });
        let shi0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.scales[2 * c + 1].as_ptr().cast()) });
        let shi1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.scales[2 * c + 1].as_ptr().add(8).cast())
        });
        let mlo0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.mins[2 * c].as_ptr().cast()) });
        let mlo1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.mins[2 * c].as_ptr().add(8).cast())
        });
        let mhi0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.mins[2 * c + 1].as_ptr().cast()) });
        let mhi1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.mins[2 * c + 1].as_ptr().add(8).cast())
        });
        for t in 0..N {
            blk0[t] = _mm256_add_epi32(blk0[t], _mm256_mullo_epi32(glo0[t], slo0));
            blk1[t] = _mm256_add_epi32(blk1[t], _mm256_mullo_epi32(glo1[t], slo1));
            blk0[t] = _mm256_add_epi32(blk0[t], _mm256_mullo_epi32(ghi0[t], shi0));
            blk1[t] = _mm256_add_epi32(blk1[t], _mm256_mullo_epi32(ghi1[t], shi1));
            let xslo = _mm256_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c) });
            let xshi =
                _mm256_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c + 1) });
            bias0[t] = _mm256_add_epi32(bias0[t], _mm256_mullo_epi32(mlo0, xslo));
            bias1[t] = _mm256_add_epi32(bias1[t], _mm256_mullo_epi32(mlo1, xslo));
            bias0[t] = _mm256_add_epi32(bias0[t], _mm256_mullo_epi32(mhi0, xshi));
            bias1[t] = _mm256_add_epi32(bias1[t], _mm256_mullo_epi32(mhi1, xshi));
        }
    }
    let dv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().cast()) });
    let dv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().add(8).cast()) });
    let dmv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.dm_f16.as_ptr().cast()) });
    let dmv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.dm_f16.as_ptr().add(8).cast()) });
    for t in 0..N {
        let sv0 = _mm256_cvtepi32_ps(blk0[t]);
        let bv0 = _mm256_cvtepi32_ps(bias0[t]);
        tot0[t] = _mm256_add_ps(
            tot0[t],
            _mm256_sub_ps(_mm256_mul_ps(sv0, dv0), _mm256_mul_ps(bv0, dmv0)),
        );
        let sv1 = _mm256_cvtepi32_ps(blk1[t]);
        let bv1 = _mm256_cvtepi32_ps(bias1[t]);
        tot1[t] = _mm256_add_ps(
            tot1[t],
            _mm256_sub_ps(_mm256_mul_ps(sv1, dv1), _mm256_mul_ps(bv1, dmv1)),
        );
    }
}

/// Compute 16 rows of Q4_16x2 across `N <= 3` batch positions using AVX2 dual-8-lane YMM.
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q4_group_avx2_n<const N: usize>(
    group: &[Q4_16x2],
    acts: &[&Activation; N],
) -> [(__m256, __m256); N] {
    let mask = _mm_set1_epi8(15);
    let mut tot0 = [_mm256_setzero_ps(); N];
    let mut tot1 = [_mm256_setzero_ps(); N];
    for (bi, blk) in group.iter().enumerate() {
        unsafe { q4_blk_avx2_n::<N>(blk, bi, acts, mask, &mut tot0, &mut tot1) };
    }
    core::array::from_fn(|t| {
        let s = _mm256_set1_ps(acts[t].step);
        (_mm256_mul_ps(tot0[t], s), _mm256_mul_ps(tot1[t], s))
    })
}

/// 2-group-tiled AVX2 Q4_16x2 (`nb > 16`, e.g., `down_proj`): +15% on commodity AVX2 PCs!
#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q4_avx2_tiled_n<const N: usize>(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    debug_assert!(g0.is_multiple_of(2) && g1.is_multiple_of(2));
    let mask = _mm_set1_epi8(15);
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    let steps: [__m256; N] = core::array::from_fn(|t| _mm256_set1_ps(a[t].step));
    for tg in (g0 / 2)..(g1 / 2) {
        let mut tot0 = [[_mm256_setzero_ps(); N]; 2];
        let mut tot1 = [[_mm256_setzero_ps(); N]; 2];
        let base = tg * 2 * nb;
        for bi in 0..nb {
            let pair = &blocks[base + bi * 2..base + bi * 2 + 2];
            for r in 0..2 {
                unsafe { q4_blk_avx2_n::<N>(&pair[r], bi, &a, mask, &mut tot0[r], &mut tot1[r]) };
            }
        }
        for r in 0..2 {
            let r0 = (tg * 2 + r) * 16;
            let rem = (rows - r0).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16_avx2(
                        out.as_mut_ptr().add(t * batch_stride + r0),
                        _mm256_mul_ps(tot0[r][t], steps[t]),
                        _mm256_mul_ps(tot1[r][t], steps[t]),
                        rem,
                    );
                }
            }
        }
    }
}

/// Accumulate one `Q4_16x2` block (`bi`) across wide `batch <= 64` using AVX2.
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q4_blk_avx2_wide(
    blk: &Q4_16x2,
    bi: usize,
    acts: &[Activation],
    mask: __m128i,
    tot0: &mut [__m256; 64],
    tot1: &mut [__m256; 64],
) {
    let batch = acts.len();
    let mut blk0 = [_mm256_setzero_si256(); 64];
    let mut blk1 = [_mm256_setzero_si256(); 64];
    let mut bias0 = [_mm256_setzero_si256(); 64];
    let mut bias1 = [_mm256_setzero_si256(); 64];
    let mut wlo0 = [_mm256_setzero_si256(); 16];
    let mut wlo1 = [_mm256_setzero_si256(); 16];
    let mut whi0 = [_mm256_setzero_si256(); 16];
    let mut whi1 = [_mm256_setzero_si256(); 16];
    for c in 0..4 {
        for p in 0..16 {
            let raw0 = unsafe { _mm_load_si128(blk.qs[c][p].as_ptr().cast()) };
            let raw1 = unsafe { _mm_load_si128(blk.qs[c][p].as_ptr().add(16).cast()) };
            wlo0[p] = _mm256_cvtepu8_epi16(_mm_and_si128(raw0, mask));
            wlo1[p] = _mm256_cvtepu8_epi16(_mm_and_si128(raw1, mask));
            whi0[p] = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(raw0), mask));
            whi1[p] = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask));
        }
        let slo0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.scales[2 * c].as_ptr().cast()) });
        let slo1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.scales[2 * c].as_ptr().add(8).cast())
        });
        let shi0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.scales[2 * c + 1].as_ptr().cast()) });
        let shi1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.scales[2 * c + 1].as_ptr().add(8).cast())
        });
        let mlo0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.mins[2 * c].as_ptr().cast()) });
        let mlo1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.mins[2 * c].as_ptr().add(8).cast())
        });
        let mhi0 =
            _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(blk.mins[2 * c + 1].as_ptr().cast()) });
        let mhi1 = _mm256_cvtepu8_epi32(unsafe {
            _mm_loadl_epi64(blk.mins[2 * c + 1].as_ptr().add(8).cast())
        });
        let base = bi * 256 + c * 64;
        let mut b = 0;
        while b < batch {
            macro_rules! inner {
                ($n:expr) => {{
                    let mut glo0 = [_mm256_setzero_si256(); $n];
                    let mut glo1 = [_mm256_setzero_si256(); $n];
                    let mut ghi0 = [_mm256_setzero_si256(); $n];
                    let mut ghi1 = [_mm256_setzero_si256(); $n];
                    for p in 0..16 {
                        let wl0 = wlo0[p];
                        let wl1 = wlo1[p];
                        let wh0 = whi0[p];
                        let wh1 = whi1[p];
                        let off_lo = base + 2 * p;
                        let off_hi = off_lo + 32;
                        for t in 0..$n {
                            let qp = acts[b + t].q.as_ptr();
                            let xlo = _mm256_set1_epi32(unsafe { *(qp.add(off_lo) as *const i32) });
                            let xhi = _mm256_set1_epi32(unsafe { *(qp.add(off_hi) as *const i32) });
                            glo0[t] = _mm256_add_epi32(glo0[t], _mm256_madd_epi16(wl0, xlo));
                            glo1[t] = _mm256_add_epi32(glo1[t], _mm256_madd_epi16(wl1, xlo));
                            ghi0[t] = _mm256_add_epi32(ghi0[t], _mm256_madd_epi16(wh0, xhi));
                            ghi1[t] = _mm256_add_epi32(ghi1[t], _mm256_madd_epi16(wh1, xhi));
                        }
                    }
                    for t in 0..$n {
                        let idx = b + t;
                        blk0[idx] = _mm256_add_epi32(blk0[idx], _mm256_mullo_epi32(glo0[t], slo0));
                        blk1[idx] = _mm256_add_epi32(blk1[idx], _mm256_mullo_epi32(glo1[t], slo1));
                        blk0[idx] = _mm256_add_epi32(blk0[idx], _mm256_mullo_epi32(ghi0[t], shi0));
                        blk1[idx] = _mm256_add_epi32(blk1[idx], _mm256_mullo_epi32(ghi1[t], shi1));
                        let xslo = _mm256_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c)
                        });
                        let xshi = _mm256_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c + 1)
                        });
                        bias0[idx] = _mm256_add_epi32(bias0[idx], _mm256_mullo_epi32(mlo0, xslo));
                        bias1[idx] = _mm256_add_epi32(bias1[idx], _mm256_mullo_epi32(mlo1, xslo));
                        bias0[idx] = _mm256_add_epi32(bias0[idx], _mm256_mullo_epi32(mhi0, xshi));
                        bias1[idx] = _mm256_add_epi32(bias1[idx], _mm256_mullo_epi32(mhi1, xshi));
                    }
                    b += $n;
                }};
            }
            match batch - b {
                3.. => inner!(3),
                2 => inner!(2),
                _ => inner!(1),
            }
        }
    }
    let dv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().cast()) });
    let dv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().add(8).cast()) });
    let dmv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.dm_f16.as_ptr().cast()) });
    let dmv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.dm_f16.as_ptr().add(8).cast()) });
    for t in 0..batch {
        let sv0 = _mm256_cvtepi32_ps(blk0[t]);
        let bv0 = _mm256_cvtepi32_ps(bias0[t]);
        tot0[t] = _mm256_add_ps(
            tot0[t],
            _mm256_sub_ps(_mm256_mul_ps(sv0, dv0), _mm256_mul_ps(bv0, dmv0)),
        );
        let sv1 = _mm256_cvtepi32_ps(blk1[t]);
        let bv1 = _mm256_cvtepi32_ps(bias1[t]);
        tot1[t] = _mm256_add_ps(
            tot1[t],
            _mm256_sub_ps(_mm256_mul_ps(sv1, dv1), _mm256_mul_ps(bv1, dmv1)),
        );
    }
}

/// L1-unpacked wide-batch (`batch >= 4`, up to 64) AVX2 Q4_16x2 kernel:
/// Unpacks each 64-weight chunk ONCE into 2 KB of L1 YMM arrays (`wlo0/1[16]`, `whi0/1[16]`),
/// then streams `batch` tokens in register-clean slices of 3/2/1 using `_mm256_madd_epi16`.
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q4_group_avx2_wide(
    group: &[Q4_16x2],
    acts: &[Activation],
    tot0: &mut [__m256; 64],
    tot1: &mut [__m256; 64],
) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask = _mm_set1_epi8(15);
    for t in 0..batch {
        tot0[t] = _mm256_setzero_ps();
        tot1[t] = _mm256_setzero_ps();
    }
    for (bi, blk) in group.iter().enumerate() {
        unsafe { q4_blk_avx2_wide(blk, bi, acts, mask, tot0, tot1) };
    }
    for t in 0..batch {
        let s = _mm256_set1_ps(acts[t].step);
        tot0[t] = _mm256_mul_ps(tot0[t], s);
        tot1[t] = _mm256_mul_ps(tot1[t], s);
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q4_avx2_tiled_wide(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    debug_assert!(g0.is_multiple_of(2) && g1.is_multiple_of(2));
    let batch = acts.len();
    let mask = _mm_set1_epi8(15);
    let mut tot0 = [[_mm256_setzero_ps(); 64]; 2];
    let mut tot1 = [[_mm256_setzero_ps(); 64]; 2];
    for tg in (g0 / 2)..(g1 / 2) {
        for r in 0..2 {
            for t in 0..batch {
                tot0[r][t] = _mm256_setzero_ps();
                tot1[r][t] = _mm256_setzero_ps();
            }
        }
        let base = tg * 2 * nb;
        for bi in 0..nb {
            let pair = &blocks[base + bi * 2..base + bi * 2 + 2];
            for r in 0..2 {
                unsafe { q4_blk_avx2_wide(&pair[r], bi, acts, mask, &mut tot0[r], &mut tot1[r]) };
            }
        }
        for r in 0..2 {
            let r0 = (tg * 2 + r) * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                let s = _mm256_set1_ps(acts[t].step);
                unsafe {
                    store_rem16_avx2(
                        out.as_mut_ptr().add(t * batch_stride + r0),
                        _mm256_mul_ps(tot0[r][t], s),
                        _mm256_mul_ps(tot1[r][t], s),
                        rem,
                    );
                }
            }
        }
    }
}

/// Compute 16 rows of Q6_16x2 across `N <= 3` batch positions using AVX2 dual-8-lane YMM.
/// Processes `lo8` then `hi8` inside each L1-hot `(half, sub)` so `4 * N <= 12` YMM accumulators
/// stay 100% register-resident with ZERO spills!
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q6_group_avx2_n<const N: usize>(
    group: &[Q6_16x2],
    acts: &[&Activation; N],
) -> [(__m256, __m256); N] {
    let mask4 = _mm_set1_epi8(15);
    let mask_h0 = _mm_set1_epi8(0x30);
    let c32 = _mm256_set1_epi16(32);
    let mut tot0 = [_mm256_setzero_ps(); N];
    let mut tot1 = [_mm256_setzero_ps(); N];
    for (bi, blk) in group.iter().enumerate() {
        let mut a00 = [_mm256_setzero_si256(); N];
        let mut a01 = [_mm256_setzero_si256(); N];
        let mut a10 = [_mm256_setzero_si256(); N];
        let mut a11 = [_mm256_setzero_si256(); N];
        for half in 0..2 {
            for sub in 0..2 {
                let p_base = sub * 8;
                let sb = half * 8 + sub;
                macro_rules! do_half_rows {
                    ($q_off:expr, $s_off:expr, $alo:ident, $ahi:ident) => {{
                        let mut g0 = [_mm256_setzero_si256(); N];
                        let mut g1 = [_mm256_setzero_si256(); N];
                        let mut g2 = [_mm256_setzero_si256(); N];
                        let mut g3 = [_mm256_setzero_si256(); N];
                        for dp in 0..8 {
                            let p = p_base + dp;
                            let qa = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][0].as_ptr().add($q_off).cast())
                            };
                            let qc = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][1].as_ptr().add($q_off).cast())
                            };
                            let qh = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][2].as_ptr().add($q_off).cast())
                            };
                            let base = bi * 256 + half * 128 + 2 * p;

                            let w0 = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(qa, mask4),
                                    _mm_and_si128(_mm_slli_epi16::<4>(qh), mask_h0),
                                )),
                                c32,
                            );
                            for t in 0..N {
                                let x0 = _mm256_set1_epi32(unsafe {
                                    *(acts[t].q.as_ptr().add(base) as *const i32)
                                });
                                g0[t] = _mm256_add_epi32(g0[t], _mm256_madd_epi16(w0, x0));
                            }

                            let w1 = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(qc, mask4),
                                    _mm_and_si128(_mm_slli_epi16::<2>(qh), mask_h0),
                                )),
                                c32,
                            );
                            for t in 0..N {
                                let x1 = _mm256_set1_epi32(unsafe {
                                    *(acts[t].q.as_ptr().add(base + 32) as *const i32)
                                });
                                g1[t] = _mm256_add_epi32(g1[t], _mm256_madd_epi16(w1, x1));
                            }

                            let w2 = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16::<4>(qa), mask4),
                                    _mm_and_si128(qh, mask_h0),
                                )),
                                c32,
                            );
                            for t in 0..N {
                                let x2 = _mm256_set1_epi32(unsafe {
                                    *(acts[t].q.as_ptr().add(base + 64) as *const i32)
                                });
                                g2[t] = _mm256_add_epi32(g2[t], _mm256_madd_epi16(w2, x2));
                            }

                            let w3 = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16::<4>(qc), mask4),
                                    _mm_and_si128(_mm_srli_epi16::<2>(qh), mask_h0),
                                )),
                                c32,
                            );
                            for t in 0..N {
                                let x3 = _mm256_set1_epi32(unsafe {
                                    *(acts[t].q.as_ptr().add(base + 96) as *const i32)
                                });
                                g3[t] = _mm256_add_epi32(g3[t], _mm256_madd_epi16(w3, x3));
                            }
                        }
                        let s0 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb].as_ptr().add($s_off).cast())
                        });
                        let s1 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 2].as_ptr().add($s_off).cast())
                        });
                        let s2 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 4].as_ptr().add($s_off).cast())
                        });
                        let s3 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 6].as_ptr().add($s_off).cast())
                        });
                        for t in 0..N {
                            let a = _mm256_add_epi32(
                                _mm256_mullo_epi32(g0[t], s0),
                                _mm256_mullo_epi32(g1[t], s1),
                            );
                            let b = _mm256_add_epi32(
                                _mm256_mullo_epi32(g2[t], s2),
                                _mm256_mullo_epi32(g3[t], s3),
                            );
                            let sum32 = _mm256_add_epi32(a, b);
                            $alo[t] = _mm256_add_epi64(
                                $alo[t],
                                _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32)),
                            );
                            $ahi[t] = _mm256_add_epi64(
                                $ahi[t],
                                _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(sum32)),
                            );
                        }
                    }};
                }
                do_half_rows!(0, 0, a00, a01);
                do_half_rows!(16, 8, a10, a11);
            }
        }
        let dv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().cast()) });
        let dv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().add(8).cast()) });
        for t in 0..N {
            let sv0 = unsafe { i64x8_to_ps(a00[t], a01[t]) };
            let sv1 = unsafe { i64x8_to_ps(a10[t], a11[t]) };
            tot0[t] = _mm256_add_ps(tot0[t], _mm256_mul_ps(sv0, dv0));
            tot1[t] = _mm256_add_ps(tot1[t], _mm256_mul_ps(sv1, dv1));
        }
    }
    core::array::from_fn(|t| {
        let s = _mm256_set1_ps(acts[t].step);
        (_mm256_mul_ps(tot0[t], s), _mm256_mul_ps(tot1[t], s))
    })
}

/// L1-unpacked wide-batch (`batch >= 4`, up to 64) AVX2 Q6_16x2 kernel:
/// Unpacks each half-row's 64-weight `(half, sub)` ONCE into 1 KB of L1 YMM arrays `w0..w3[8]`,
/// then streams `batch` tokens in slices of 3/2/1 using `_mm256_madd_epi16`.
#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn q6_group_avx2_wide(
    group: &[Q6_16x2],
    acts: &[Activation],
    tot0: &mut [__m256; 64],
    tot1: &mut [__m256; 64],
) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask4 = _mm_set1_epi8(15);
    let mask_h0 = _mm_set1_epi8(0x30);
    let c32 = _mm256_set1_epi16(32);
    for t in 0..batch {
        tot0[t] = _mm256_setzero_ps();
        tot1[t] = _mm256_setzero_ps();
    }
    let mut a00 = [_mm256_setzero_si256(); 64];
    let mut a01 = [_mm256_setzero_si256(); 64];
    let mut a10 = [_mm256_setzero_si256(); 64];
    let mut a11 = [_mm256_setzero_si256(); 64];
    let mut w0 = [_mm256_setzero_si256(); 8];
    let mut w1 = [_mm256_setzero_si256(); 8];
    let mut w2 = [_mm256_setzero_si256(); 8];
    let mut w3 = [_mm256_setzero_si256(); 8];
    for (bi, blk) in group.iter().enumerate() {
        for t in 0..batch {
            a00[t] = _mm256_setzero_si256();
            a01[t] = _mm256_setzero_si256();
            a10[t] = _mm256_setzero_si256();
            a11[t] = _mm256_setzero_si256();
        }
        for half in 0..2 {
            for sub in 0..2 {
                let p_base = sub * 8;
                let sb = half * 8 + sub;
                macro_rules! do_half_rows_wide {
                    ($q_off:expr, $s_off:expr, $alo:ident, $ahi:ident) => {{
                        for dp in 0..8 {
                            let qa = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][0].as_ptr().add($q_off).cast())
                            };
                            let qc = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][1].as_ptr().add($q_off).cast())
                            };
                            let qh = unsafe {
                                _mm_load_si128(blk.q[half][sub][dp][2].as_ptr().add($q_off).cast())
                            };
                            w0[dp] = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(qa, mask4),
                                    _mm_and_si128(_mm_slli_epi16::<4>(qh), mask_h0),
                                )),
                                c32,
                            );
                            w1[dp] = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(qc, mask4),
                                    _mm_and_si128(_mm_slli_epi16::<2>(qh), mask_h0),
                                )),
                                c32,
                            );
                            w2[dp] = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16::<4>(qa), mask4),
                                    _mm_and_si128(qh, mask_h0),
                                )),
                                c32,
                            );
                            w3[dp] = _mm256_sub_epi16(
                                _mm256_cvtepu8_epi16(_mm_or_si128(
                                    _mm_and_si128(_mm_srli_epi16::<4>(qc), mask4),
                                    _mm_and_si128(_mm_srli_epi16::<2>(qh), mask_h0),
                                )),
                                c32,
                            );
                        }
                        let s0 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb].as_ptr().add($s_off).cast())
                        });
                        let s1 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 2].as_ptr().add($s_off).cast())
                        });
                        let s2 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 4].as_ptr().add($s_off).cast())
                        });
                        let s3 = _mm256_cvtepi8_epi32(unsafe {
                            _mm_loadl_epi64(blk.scales[sb + 6].as_ptr().add($s_off).cast())
                        });
                        let mut b = 0;
                        while b < batch {
                            macro_rules! inner {
                                ($n:expr) => {{
                                    let mut g0 = [_mm256_setzero_si256(); $n];
                                    let mut g1 = [_mm256_setzero_si256(); $n];
                                    let mut g2 = [_mm256_setzero_si256(); $n];
                                    let mut g3 = [_mm256_setzero_si256(); $n];
                                    for dp in 0..8 {
                                        let base = bi * 256 + half * 128 + 2 * (p_base + dp);
                                        let v0 = w0[dp];
                                        let v1 = w1[dp];
                                        let v2 = w2[dp];
                                        let v3 = w3[dp];
                                        for t in 0..$n {
                                            let qp = acts[b + t].q.as_ptr();
                                            let x0 = _mm256_set1_epi32(unsafe {
                                                *(qp.add(base) as *const i32)
                                            });
                                            let x1 = _mm256_set1_epi32(unsafe {
                                                *(qp.add(base + 32) as *const i32)
                                            });
                                            let x2 = _mm256_set1_epi32(unsafe {
                                                *(qp.add(base + 64) as *const i32)
                                            });
                                            let x3 = _mm256_set1_epi32(unsafe {
                                                *(qp.add(base + 96) as *const i32)
                                            });
                                            g0[t] =
                                                _mm256_add_epi32(g0[t], _mm256_madd_epi16(v0, x0));
                                            g1[t] =
                                                _mm256_add_epi32(g1[t], _mm256_madd_epi16(v1, x1));
                                            g2[t] =
                                                _mm256_add_epi32(g2[t], _mm256_madd_epi16(v2, x2));
                                            g3[t] =
                                                _mm256_add_epi32(g3[t], _mm256_madd_epi16(v3, x3));
                                        }
                                    }
                                    for t in 0..$n {
                                        let idx = b + t;
                                        let a = _mm256_add_epi32(
                                            _mm256_mullo_epi32(g0[t], s0),
                                            _mm256_mullo_epi32(g1[t], s1),
                                        );
                                        let c = _mm256_add_epi32(
                                            _mm256_mullo_epi32(g2[t], s2),
                                            _mm256_mullo_epi32(g3[t], s3),
                                        );
                                        let sum32 = _mm256_add_epi32(a, c);
                                        $alo[idx] = _mm256_add_epi64(
                                            $alo[idx],
                                            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(sum32)),
                                        );
                                        $ahi[idx] = _mm256_add_epi64(
                                            $ahi[idx],
                                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(
                                                sum32,
                                            )),
                                        );
                                    }
                                    b += $n;
                                }};
                            }
                            match batch - b {
                                3.. => inner!(3),
                                2 => inner!(2),
                                _ => inner!(1),
                            }
                        }
                    }};
                }
                do_half_rows_wide!(0, 0, a00, a01);
                do_half_rows_wide!(16, 8, a10, a11);
            }
        }
        let dv0 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().cast()) });
        let dv1 = _mm256_cvtph_ps(unsafe { _mm_load_si128(blk.d_f16.as_ptr().add(8).cast()) });
        for t in 0..batch {
            let sv0 = unsafe { i64x8_to_ps(a00[t], a01[t]) };
            let sv1 = unsafe { i64x8_to_ps(a10[t], a11[t]) };
            tot0[t] = _mm256_add_ps(tot0[t], _mm256_mul_ps(sv0, dv0));
            tot1[t] = _mm256_add_ps(tot1[t], _mm256_mul_ps(sv1, dv1));
        }
    }
    for t in 0..batch {
        let s = _mm256_set1_ps(acts[t].step);
        tot0[t] = _mm256_mul_ps(tot0[t], s);
        tot1[t] = _mm256_mul_ps(tot1[t], s);
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q4_avx2_n<const N: usize>(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q4_group_avx2_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe {
                store_rem16_avx2(
                    out.as_mut_ptr().add(t * batch_stride + r0),
                    vals[t].0,
                    vals[t].1,
                    rem,
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q4_avx2_wide(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    let mut tot0 = [_mm256_setzero_ps(); 64];
    let mut tot1 = [_mm256_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { q4_group_avx2_wide(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe {
                store_rem16_avx2(
                    out.as_mut_ptr().add(t * batch_stride + r0),
                    tot0[t],
                    tot1[t],
                    rem,
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q6_avx2_n<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q6_group_avx2_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe {
                store_rem16_avx2(
                    out.as_mut_ptr().add(t * batch_stride + r0),
                    vals[t].0,
                    vals[t].1,
                    rem,
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_q6_avx2_wide(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    let mut tot0 = [_mm256_setzero_ps(); 64];
    let mut tot1 = [_mm256_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { q6_group_avx2_wide(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe {
                store_rem16_avx2(
                    out.as_mut_ptr().add(t * batch_stride + r0),
                    tot0[t],
                    tot1[t],
                    rem,
                );
            }
        }
    }
}

#[inline]
fn run_groups_avx2(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    match mat {
        Transposed::Q4 {
            blocks,
            rows,
            nb,
            tiled: true,
            ..
        } => match acts.len() {
            1 => unsafe {
                run_q4_avx2_tiled_n::<1>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            2 => unsafe {
                run_q4_avx2_tiled_n::<2>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            3 => unsafe {
                run_q4_avx2_tiled_n::<3>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
            _ => unsafe {
                run_q4_avx2_tiled_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride)
            },
        },
        Transposed::Q4 {
            blocks,
            rows,
            nb,
            tiled: false,
            ..
        } => match acts.len() {
            1 => unsafe { run_q4_avx2_n::<1>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            2 => unsafe { run_q4_avx2_n::<2>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            3 => unsafe { run_q4_avx2_n::<3>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            _ => unsafe { run_q4_avx2_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
        Transposed::Q6 {
            blocks, rows, nb, ..
        } => match acts.len() {
            1 => unsafe { run_q6_avx2_n::<1>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            2 => unsafe { run_q6_avx2_n::<2>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            3 => unsafe { run_q6_avx2_n::<3>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            _ => unsafe { run_q6_avx2_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_swiglu_avx2_n<const N: usize>(
    gb: &[Q4_16x2],
    ub: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 32;
    const CHUNK_R: usize = CHUNK_G * 16;
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    let mut up_buf = [[0.0f32; CHUNK_R]; N];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            let gv = unsafe { q4_group_avx2_n::<N>(&gb[rg * nb..(rg + 1) * nb], &a) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16_avx2(out.as_mut_ptr().add(t * rows + r0), gv[t].0, gv[t].1, rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            let uv = unsafe { q4_group_avx2_n::<N>(&ub[rg * nb..(rg + 1) * nb], &a) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..N {
                unsafe {
                    store_rem16_avx2(up_buf[t].as_mut_ptr().add(dg * 16), uv[t].0, uv[t].1, rem);
                }
            }
        }
        for t in 0..N {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_swiglu_avx2_wide(
    gb: &[Q4_16x2],
    ub: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 8;
    const CHUNK_R: usize = CHUNK_G * 16;
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mut up_buf = [[0.0f32; CHUNK_R]; 64];
    let mut tot0 = [_mm256_setzero_ps(); 64];
    let mut tot1 = [_mm256_setzero_ps(); 64];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { q4_group_avx2_wide(&gb[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16_avx2(out.as_mut_ptr().add(t * rows + r0), tot0[t], tot1[t], rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { q4_group_avx2_wide(&ub[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16_avx2(up_buf[t].as_mut_ptr().add(dg * 16), tot0[t], tot1[t], rem);
                }
            }
        }
        for t in 0..batch {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}

#[inline]
fn run_swiglu_groups_avx2(
    gate: &Transposed,
    up: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    let (
        Transposed::Q4 {
            blocks: gb,
            rows,
            nb,
            tiled: false,
            ..
        },
        Transposed::Q4 {
            blocks: ub,
            tiled: false,
            ..
        },
    ) = (gate, up)
    else {
        unreachable!();
    };
    match acts.len() {
        1 => unsafe { run_swiglu_avx2_n::<1>(gb, ub, *nb, *rows, g0, g1, acts, out) },
        2 => unsafe { run_swiglu_avx2_n::<2>(gb, ub, *nb, *rows, g0, g1, acts, out) },
        3 => unsafe { run_swiglu_avx2_n::<3>(gb, ub, *nb, *rows, g0, g1, acts, out) },
        _ => unsafe { run_swiglu_avx2_wide(gb, ub, *nb, *rows, g0, g1, acts, out) },
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
#[inline]
unsafe fn update_best16_avx2(v0: __m256, v1: __m256, r0: usize, rem: usize, best: &mut (f32, u32)) {
    const SKIP: usize = 151_644;
    let bv_vec = _mm256_set1_ps(best.0);
    let m0 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v0, bv_vec));
    let m1 = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(v1, bv_vec));
    if (m0 | m1) != 0 {
        let mut tmp = [0.0f32; 16];
        unsafe {
            _mm256_storeu_ps(tmp.as_mut_ptr(), v0);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), v1);
        }
        let (mut bv, mut bi) = *best;
        for i in 0..rem {
            let id = r0 + i;
            let v = tmp[i];
            if id != SKIP && v > bv {
                bv = v;
                bi = id as u32;
            }
        }
        *best = (bv, bi);
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_pick_avx2_n<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { q6_group_avx2_n::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe { update_best16_avx2(vals[t].0, vals[t].1, r0, rem, &mut best[t]) };
        }
    }
}

#[target_feature(enable = "avx2,f16c,fma")]
unsafe fn run_pick_avx2_wide(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let batch = acts.len();
    let mut tot0 = [_mm256_setzero_ps(); 64];
    let mut tot1 = [_mm256_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { q6_group_avx2_wide(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe { update_best16_avx2(tot0[t], tot1[t], r0, rem, &mut best[t]) };
        }
    }
}

#[inline]
fn run_pick_groups_avx2(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let Transposed::Q6 {
        blocks, rows, nb, ..
    } = mat
    else {
        unreachable!();
    };
    match acts.len() {
        1 => unsafe { run_pick_avx2_n::<1>(blocks, *nb, *rows, g0, g1, acts, best) },
        2 => unsafe { run_pick_avx2_n::<2>(blocks, *nb, *rows, g0, g1, acts, best) },
        3 => unsafe { run_pick_avx2_n::<3>(blocks, *nb, *rows, g0, g1, acts, best) },
        4..=8 => unsafe { run_pick_avx2_wide(blocks, *nb, *rows, g0, g1, acts, best) },
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Activation;

    fn verify<const SIX: bool>(cols: usize, rows: usize, batch: usize) {
        let stride = (cols / 256) * if SIX { 210 } else { 144 };
        let mut seq = 314159265u32;
        let mut next = || {
            seq = seq.wrapping_mul(1664525).wrapping_add(1013904223);
            (seq >> 24) as u8
        };
        let mut raw: Vec<u8> = (0..rows * stride).map(|_| next()).collect();
        for b in raw.chunks_exact_mut(if SIX { 210 } else { 144 }) {
            if SIX {
                b[208..].copy_from_slice(&[0, 0x28]);
            } else {
                b[..4].copy_from_slice(&[0, 0x29, 0, 0x24]);
            }
        }
        let acts: Vec<Activation> = (0..batch)
            .map(|_| {
                let mut a: Activation = unsafe { std::mem::zeroed() };
                a.quantize(&(0..cols).map(|_| next() as f32 - 128.0).collect::<Vec<_>>());
                a
            })
            .collect();
        let mut gold = vec![0.0f32; rows * batch];
        for (i, row) in raw.chunks_exact(stride).enumerate() {
            for (b, a) in acts.iter().enumerate() {
                gold[b * rows + i] = a.row::<SIX>(row);
            }
        }
        let mut pool = Pool::new(4).unwrap();
        let rep = if SIX {
            Transposed::from_q6(&mut pool, &raw, rows, cols)
        } else {
            Transposed::from_q4(&mut pool, &raw, rows, cols)
        };
        if has_avx512_vnni_hw() {
            let mut got = vec![0.0f32; rows * batch];
            run_groups_avx512(&rep, 0, rows.div_ceil(16), &acts, &mut got, rows);
            for (i, (g, a)) in gold.iter().zip(&got).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    a.to_bits(),
                    "AVX512 Q{} {cols}x{rows} batch={batch} idx={i}: gold={g} got={a}",
                    if SIX { 6 } else { 4 }
                );
            }
        }
        if has_avx2_f16c_hw() {
            let mut got = vec![0.0f32; rows * batch];
            run_groups_avx2(&rep, 0, rows.div_ceil(16), &acts, &mut got, rows);
            for (i, (g, a)) in gold.iter().zip(&got).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    a.to_bits(),
                    "AVX2 Q{} {cols}x{rows} batch={batch} idx={i}: gold={g} got={a}",
                    if SIX { 6 } else { 4 }
                );
            }
            if SIX && batch <= 8 {
                let mut best512 = [(f32::NEG_INFINITY, 0u32); 8];
                let mut best2 = [(f32::NEG_INFINITY, 0u32); 8];
                if has_avx512_vnni_hw() {
                    run_pick_groups_avx512(&rep, 0, rows.div_ceil(16), &acts, &mut best512);
                } else {
                    for t in 0..batch {
                        for r in 0..rows {
                            let v = gold[t * rows + r];
                            if v > best512[t].0 {
                                best512[t] = (v, r as u32);
                            }
                        }
                    }
                }
                run_pick_groups_avx2(&rep, 0, rows.div_ceil(16), &acts, &mut best2);
                for t in 0..batch {
                    assert_eq!(best2[t].1, best512[t].1);
                    assert_eq!(best2[t].0.to_bits(), best512[t].0.to_bits());
                }
            }
        }
    }

    #[test]
    fn transposed_16row_q4_and_q6_match_scalar_bits_exactly() {
        for batch in [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 22, 24, 31, 32, 33, 48, 64,
        ] {
            verify::<false>(2560, 37, batch);
            verify::<false>(9728, 64, batch); // Exercises 4-group L1-tiled Q4 path (down_proj)!
            verify::<true>(2560, 38, batch);
            verify::<true>(9728, 19, batch);
        }
    }

    #[test]
    fn transposed_swiglu_avx2_matches_avx512_bits_exactly() {
        if !has_avx2_f16c_hw() {
            return;
        }
        let cols = 2560usize;
        let rows = 37usize;
        let stride = (cols / 256) * 144;
        let mut seq = 987654321u32;
        let mut next = || {
            seq = seq.wrapping_mul(1664525).wrapping_add(1013904223);
            (seq >> 24) as u8
        };
        let mut make_q4 = || {
            let mut raw: Vec<u8> = (0..rows * stride).map(|_| next()).collect();
            for b in raw.chunks_exact_mut(144) {
                b[..4].copy_from_slice(&[0, 0x29, 0, 0x24]);
            }
            raw
        };
        let raw_g = make_q4();
        let raw_u = make_q4();
        let mut pool = Pool::new(4).unwrap();
        let gate = Transposed::from_q4(&mut pool, &raw_g, rows, cols);
        let up = Transposed::from_q4(&mut pool, &raw_u, rows, cols);
        for batch in [1, 2, 3, 4, 8, 17] {
            let acts: Vec<Activation> = (0..batch)
                .map(|_| {
                    let mut a: Activation = unsafe { std::mem::zeroed() };
                    a.quantize(&(0..cols).map(|_| next() as f32 - 128.0).collect::<Vec<_>>());
                    a
                })
                .collect();
            let mut gold = vec![0.0f32; rows * batch];
            if has_avx512_vnni_hw() {
                run_swiglu_groups_avx512(&gate, &up, 0, rows.div_ceil(16), &acts, &mut gold);
            } else {
                let mut u_out = vec![0.0f32; rows * batch];
                for t in 0..batch {
                    for r in 0..rows {
                        gold[t * rows + r] = acts[t].row::<false>(&raw_g[r * stride..][..stride]);
                        u_out[t * rows + r] = acts[t].row::<false>(&raw_u[r * stride..][..stride]);
                    }
                    crate::swiglu_slice(&mut gold[t * rows..][..rows], &u_out[t * rows..][..rows]);
                }
            }
            let mut got = vec![0.0f32; rows * batch];
            run_swiglu_groups_avx2(&gate, &up, 0, rows.div_ceil(16), &acts, &mut got);
            for (i, (g, a)) in gold.iter().zip(&got).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    a.to_bits(),
                    "AVX2 SwiGLU batch={batch} idx={i}: gold={g} got={a}"
                );
            }
        }
    }
}

// One scaled unpack per Q6 pair for the whole tile. 64 products per
// i32 lane are bounded by 64*8191*32*128. Widen before adding the
// next 64, and keep the reference order of all floating operations.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn scaled<const N: usize>(group: &[Q6_16x2], a: &[&Activation; N]) -> [__m512; N] {
    let mut tot = [_mm512_setzero_ps(); N];
    let mask = _mm256_set1_epi8(15);
    let high = _mm256_set1_epi8(48);
    let zero = _mm512_set1_epi16(32);
    for (bi, blk) in group.iter().enumerate() {
        let mut lo = [_mm512_setzero_si512(); N];
        let mut hi = lo;
        for half in 0..2 {
            for sub in 0..2 {
                let mut acc = [_mm512_setzero_si512(); N];
                let scale = |j: usize| unsafe {
                    let p = blk.scales[half * 8 + sub + 2 * j].as_ptr();
                    let x = _mm512_cvtepi8_epi32(_mm_load_si128(p.cast()));
                    _mm512_mask_blend_epi16(0xaaaaaaaa, x, _mm512_slli_epi32::<16>(x))
                };
                let (s0, s1, s2, s3) = (scale(0), scale(1), scale(2), scale(3));
                for dp in 0..8 {
                    let pair = &blk.q[half][sub][dp];
                    let u = unsafe { _mm256_load_si256(pair[0].as_ptr().cast()) };
                    let v = unsafe { _mm256_load_si256(pair[1].as_ptr().cast()) };
                    let h = unsafe { _mm256_load_si256(pair[2].as_ptr().cast()) };
                    let base = bi * 256 + half * 128 + sub * 16 + 2 * dp;
                    macro_rules! dot {
                        ($x:expr,$y:expr,$s:expr,$d:expr) => {{
                            let q = _mm256_or_si256(
                                _mm256_and_si256($x, mask),
                                _mm256_and_si256($y, high),
                            );
                            let w = _mm512_mullo_epi16(
                                _mm512_sub_epi16(_mm512_cvtepu8_epi16(q), zero),
                                $s,
                            );
                            for t in 0..N {
                                let x = unsafe {
                                    a[t].q
                                        .as_ptr()
                                        .add(base + $d)
                                        .cast::<i32>()
                                        .read_unaligned()
                                };
                                acc[t] = _mm512_dpwssd_epi32(acc[t], w, _mm512_set1_epi32(x));
                            }
                        }};
                    }
                    dot!(u, _mm256_slli_epi16::<4>(h), s0, 0);
                    dot!(v, _mm256_slli_epi16::<2>(h), s1, 32);
                    dot!(_mm256_srli_epi16::<4>(u), h, s2, 64);
                    dot!(_mm256_srli_epi16::<4>(v), _mm256_srli_epi16::<2>(h), s3, 96);
                }
                for i in 0..N {
                    lo[i] = _mm512_add_epi64(
                        lo[i],
                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(acc[i])),
                    );
                    hi[i] = _mm512_add_epi64(
                        hi[i],
                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(acc[i])),
                    );
                }
            }
        }
        let d = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
        for i in 0..N {
            let v = _mm512_insertf32x8(
                _mm512_castps256_ps512(_mm512_cvtepi64_ps(lo[i])),
                _mm512_cvtepi64_ps(hi[i]),
                1,
            );
            tot[i] = _mm512_add_ps(tot[i], _mm512_mul_ps(v, d));
        }
    }
    for i in 0..N {
        tot[i] = _mm512_mul_ps(tot[i], _mm512_set1_ps(a[i].step));
    }
    tot
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn joint_q6<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { scaled::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), vals[t], rem);
            }
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn joint_pick<const N: usize>(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    best: &mut [(f32, u32); 8],
) {
    let a: [&Activation; N] = core::array::from_fn(|i| &acts[i]);
    for rg in g0..g1 {
        let vals = unsafe { scaled::<N>(&blocks[rg * nb..(rg + 1) * nb], &a) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..N {
            unsafe { update_best16(vals[t], r0, rem, &mut best[t]) };
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn cache8(group: &[Q4_16x2], acts: &[Activation], tot: &mut [__m512; 64]) {
    for (b, part) in acts.chunks(8).enumerate() {
        let dst = &mut tot[b * 8..b * 8 + part.len()];
        unsafe {
            match part.len() {
                1 => dst
                    .copy_from_slice(&q4_group_n::<1>(group, &core::array::from_fn(|t| &part[t]))),
                2 => dst
                    .copy_from_slice(&q4_group_n::<2>(group, &core::array::from_fn(|t| &part[t]))),
                3 => dst
                    .copy_from_slice(&q4_group_n::<3>(group, &core::array::from_fn(|t| &part[t]))),
                4 => dst
                    .copy_from_slice(&q4_group_n::<4>(group, &core::array::from_fn(|t| &part[t]))),
                5 => dst
                    .copy_from_slice(&q4_group_n::<5>(group, &core::array::from_fn(|t| &part[t]))),
                6 => dst
                    .copy_from_slice(&q4_group_n::<6>(group, &core::array::from_fn(|t| &part[t]))),
                7 => dst
                    .copy_from_slice(&q4_group_n::<7>(group, &core::array::from_fn(|t| &part[t]))),
                8 => dst
                    .copy_from_slice(&q4_group_n::<8>(group, &core::array::from_fn(|t| &part[t]))),
                _ => unreachable!(),
            }
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_q4_wide8(
    blocks: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    let mut tot = [_mm512_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { cache8(&blocks[rg * nb..(rg + 1) * nb], acts, &mut tot) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), tot[t], rem);
            }
        }
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn run_swiglu_wide8(
    gb: &[Q4_16x2],
    ub: &[Q4_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 8;
    const CHUNK_R: usize = CHUNK_G * 16;
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mut up_buf = [[0.0f32; CHUNK_R]; 64];
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { cache8(&gb[rg * nb..(rg + 1) * nb], acts, &mut tot) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(out.as_mut_ptr().add(t * rows + r0), tot[t], rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { cache8(&ub[rg * nb..(rg + 1) * nb], acts, &mut tot) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(up_buf[t].as_mut_ptr().add(dg * 16), tot[t], rem);
                }
            }
        }
        for t in 0..batch {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn mul8(
    blocks: &[Q6_16x2],
    nb: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask4 = _mm256_set1_epi8(15);
    let mask_h0 = _mm256_set1_epi8(0x30);
    let c32 = _mm512_set1_epi16(32);
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut lo64 = [_mm512_setzero_si512(); 64];
    let mut hi64 = [_mm512_setzero_si512(); 64];
    let mut w0 = [_mm512_setzero_si512(); 8];
    let mut w1 = [_mm512_setzero_si512(); 8];
    let mut w2 = [_mm512_setzero_si512(); 8];
    let mut w3 = [_mm512_setzero_si512(); 8];
    for rg in g0..g1 {
        let grp = &blocks[rg * nb..(rg + 1) * nb];
        for t in 0..batch {
            tot[t] = _mm512_setzero_ps();
        }
        for (bi, blk) in grp.iter().enumerate() {
            for t in 0..batch {
                lo64[t] = _mm512_setzero_si512();
                hi64[t] = _mm512_setzero_si512();
            }
            for half in 0..2 {
                for sub in 0..2 {
                    for dp in 0..8 {
                        let qa =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][0].as_ptr().cast()) };
                        let qc =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][1].as_ptr().cast()) };
                        let qh =
                            unsafe { _mm256_load_si256(blk.q[half][sub][dp][2].as_ptr().cast()) };
                        w0[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qa, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w1[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(qc, mask4),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                        w2[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qa), mask4),
                                _mm256_and_si256(qh, mask_h0),
                            )),
                            c32,
                        );
                        w3[dp] = _mm512_sub_epi16(
                            _mm512_cvtepu8_epi16(_mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(qc), mask4),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_h0),
                            )),
                            c32,
                        );
                    }
                    let sb = half * 8 + sub;
                    let s0 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb].as_ptr().cast())
                    });
                    let s1 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 2].as_ptr().cast())
                    });
                    let s2 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 4].as_ptr().cast())
                    });
                    let s3 = _mm512_cvtepi8_epi32(unsafe {
                        _mm_load_si128(blk.scales[sb + 6].as_ptr().cast())
                    });
                    let s0 = _mm512_mask_blend_epi16(0xaaaaaaaa, s0, _mm512_slli_epi32::<16>(s0));
                    let s1 = _mm512_mask_blend_epi16(0xaaaaaaaa, s1, _mm512_slli_epi32::<16>(s1));
                    let s2 = _mm512_mask_blend_epi16(0xaaaaaaaa, s2, _mm512_slli_epi32::<16>(s2));
                    let s3 = _mm512_mask_blend_epi16(0xaaaaaaaa, s3, _mm512_slli_epi32::<16>(s3));
                    for p in 0..8 {
                        w0[p] = _mm512_mullo_epi16(w0[p], s0);
                        w1[p] = _mm512_mullo_epi16(w1[p], s1);
                        w2[p] = _mm512_mullo_epi16(w2[p], s2);
                        w3[p] = _mm512_mullo_epi16(w3[p], s3);
                    }
                    let p_base = sub * 8;
                    let mut b = 0;
                    while b < batch {
                        macro_rules! inner {
                            ($n:expr) => {{
                                let mut g0 = [_mm512_setzero_si512(); $n];

                                for dp in 0..8 {
                                    let base = bi * 256 + half * 128 + 2 * (p_base + dp);
                                    let v0 = w0[dp];
                                    let v1 = w1[dp];
                                    let v2 = w2[dp];
                                    let v3 = w3[dp];
                                    for t in 0..$n {
                                        let qp = acts[b + t].q.as_ptr();
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v0,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base) as *const i32)
                                            }),
                                        );
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v1,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 32) as *const i32)
                                            }),
                                        );
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v2,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 64) as *const i32)
                                            }),
                                        );
                                        g0[t] = _mm512_dpwssd_epi32(
                                            g0[t],
                                            v3,
                                            _mm512_set1_epi32(unsafe {
                                                *(qp.add(base + 96) as *const i32)
                                            }),
                                        );
                                    }
                                }
                                for t in 0..$n {
                                    let idx = b + t;
                                    let sum32 = g0[t];
                                    lo64[idx] = _mm512_add_epi64(
                                        lo64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_castsi512_si256(sum32)),
                                    );
                                    hi64[idx] = _mm512_add_epi64(
                                        hi64[idx],
                                        _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(
                                            sum32,
                                        )),
                                    );
                                }
                                b += $n;
                            }};
                        }
                        match batch - b {
                            8.. => inner!(8),
                            6.. => inner!(6),
                            5 => inner!(5),
                            4 => inner!(4),
                            3 => inner!(3),
                            2 => inner!(2),
                            _ => inner!(1),
                        }
                    }
                }
            }
            let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
            for t in 0..batch {
                let lo_f = _mm512_cvtepi64_ps(lo64[t]);
                let hi_f = _mm512_cvtepi64_ps(hi64[t]);
                let sv = _mm512_insertf32x8(_mm512_castps256_ps512(lo_f), hi_f, 1);
                tot[t] = _mm512_add_ps(tot[t], _mm512_mul_ps(sv, dv));
            }
        }
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            let res = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), res, rem);
            }
        }
    }
}

// Immutable for the lifetime of the benchmark process.
pub(super) fn pipe_mode() -> u8 {
    static FLAGS: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *FLAGS.get_or_init(|| {
        let f = std::env::var("AIOS_CPU_FFN_PIPE").unwrap_or_default();
        let flags = match f.as_str() {
            "" | "base" => 0,
            "cache" => 1,
            "dynamic" => 2,
            "stream" => 4,
            "all" => 7,
            "lean" => 6,
            _ => panic!("unexpected AIOS_CPU_FFN_PIPE value"),
        };
        if !shared_pick_supported() || !cfg!(target_feature = "avx2") {
            return 0;
        }

        flags
    })
}

#[derive(Clone)]
#[repr(C, align(64))]
pub(crate) struct Expanded {
    pairs: [[[[u8; 32]; 2]; 16]; 4],
    scales: [[u8; 16]; 8],
    mins: [[u8; 16]; 8],
    d_f16: [u16; 16],
    dm_f16: [u16; 16],
}
impl From<&Q4_16x2> for Expanded {
    fn from(b: &Q4_16x2) -> Self {
        let mut x = Self {
            pairs: [[[[0; 32]; 2]; 16]; 4],
            scales: b.scales,
            mins: b.mins,
            d_f16: b.d_f16,
            dm_f16: b.dm_f16,
        };
        for c in 0..4 {
            for p in 0..16 {
                for j in 0..32 {
                    x.pairs[c][p][0][j] = b.qs[c][p][j] & 15;
                    x.pairs[c][p][1][j] = b.qs[c][p][j] >> 4;
                }
            }
        }
        x
    }
}
impl Transposed {
    pub(super) fn expand(&mut self) {
        let Self::Q4 {
            blocks,
            cached,
            tiled: false,
            ..
        } = self
        else {
            unreachable!()
        };
        assert!(cached.is_empty() && !blocks.is_empty());
        *cached = blocks.iter().map(Expanded::from).collect();
        *blocks = Vec::new();
    }
}
// A width of zero denotes the original wide, unpack-once loop.
// Reuse the measured six-position Gate/Up tile at 24 and large widths.
// Avoid the six-position path on the long Down rows at 24.
fn width(n: usize, down: bool, adaptive: bool) -> usize {
    if n <= 8 {
        return n;
    }
    if !adaptive {
        return if n <= 32 { 8 } else { 0 };
    }
    if down {
        if n > 32 && n != 64 {
            return 0;
        }
        if n == 9 || n == 10 || n == 17 || n == 18 || n == 32 {
            return 6;
        }
    } else if n >= 22 && (n % 6 == 0 || n > 32) {
        return 6;
    }
    8
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn project_tile(
    mat: &Transposed,
    rg: usize,
    a: &[Activation],
    w: usize,
    dst: &mut [__m512; 64],
) {
    let Transposed::Q4 {
        blocks,
        cached,
        nb,
        tiled: false,
        ..
    } = mat
    else {
        unreachable!()
    };
    let range = rg * nb..(rg + 1) * nb;
    if cached.is_empty() {
        unsafe {
            split_tile(&blocks[range], a, w, dst);
        }
    } else {
        unsafe {
            expanded_split_tile(&cached[range], a, w, dst);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn split_tile(group: &[Q4_16x2], a: &[Activation], w: usize, dst: &mut [__m512; 64]) {
    if w == 38 {
        return unsafe { paired_tile::<6>(group, a, dst) };
    }
    if w == 40 {
        return unsafe { paired_tile::<8>(group, a, dst) };
    }
    if w == 0 {
        unsafe { q4_group_wide(group, a, dst) };
        return;
    }
    let mut at = 0;
    while at < a.len() {
        let left = a.len() - at;
        // Balance short remainders at 6-wide boundaries.
        let take = if w == 6 && left == 8 {
            8
        } else if w == 6 && left == 7 {
            7
        } else {
            w.min(left)
        };
        let part = &a[at..at + take];
        macro_rules! go {
            ($n:expr) => {
                dst[at..at + take].copy_from_slice(&unsafe {
                    q4_group_n::<$n>(group, &core::array::from_fn(|t| &part[t]))
                })
            };
        }
        match take {
            1 => go!(1),
            2 => go!(2),
            3 => go!(3),
            4 => go!(4),
            5 => go!(5),
            6 => go!(6),
            7 => go!(7),
            8 => go!(8),
            _ => unreachable!(),
        }
        at += take;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn expanded_q4_blk_n<const N: usize>(
    blk: &Expanded,
    bi: usize,
    acts: &[&Activation; N],
    _mask: __m256i,
    tot: &mut [__m512; N],
) {
    let mut blk_acc = [_mm512_setzero_si512(); N];
    let mut bias_acc = [_mm512_setzero_si512(); N];
    for c in 0..4 {
        let mut glo = [_mm512_setzero_si512(); N];
        let mut ghi = [_mm512_setzero_si512(); N];
        for p in 0..16 {
            let wlo = _mm512_cvtepu8_epi16(unsafe {
                _mm256_load_si256(blk.pairs[c][p][0].as_ptr().cast())
            });
            let whi = _mm512_cvtepu8_epi16(unsafe {
                _mm256_load_si256(blk.pairs[c][p][1].as_ptr().cast())
            });
            let off_lo = bi * 256 + c * 64 + 2 * p;
            let off_hi = off_lo + 32;
            for t in 0..N {
                let xlo =
                    _mm512_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_lo) as *const i32) });
                let xhi =
                    _mm512_set1_epi32(unsafe { *(acts[t].q.as_ptr().add(off_hi) as *const i32) });
                glo[t] = _mm512_dpwssd_epi32(glo[t], wlo, xlo);
                ghi[t] = _mm512_dpwssd_epi32(ghi[t], whi, xhi);
            }
        }
        let slo =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c].as_ptr().cast()) });
        let shi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c + 1].as_ptr().cast()) });
        let mlo = _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c].as_ptr().cast()) });
        let mhi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c + 1].as_ptr().cast()) });
        for t in 0..N {
            blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(glo[t], slo));
            blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(ghi[t], shi));
            let xslo = _mm512_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c) });
            let xshi =
                _mm512_set1_epi32(unsafe { *acts[t].sums.get_unchecked(bi * 8 + 2 * c + 1) });
            bias_acc[t] = _mm512_add_epi32(bias_acc[t], _mm512_mullo_epi32(mlo, xslo));
            bias_acc[t] = _mm512_add_epi32(bias_acc[t], _mm512_mullo_epi32(mhi, xshi));
        }
    }
    let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
    let dmv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.dm_f16.as_ptr().cast()) });
    for t in 0..N {
        let sv = _mm512_cvtepi32_ps(blk_acc[t]);
        let bv = _mm512_cvtepi32_ps(bias_acc[t]);
        tot[t] = _mm512_add_ps(
            tot[t],
            _mm512_sub_ps(_mm512_mul_ps(sv, dv), _mm512_mul_ps(bv, dmv)),
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn expanded_q4_group_n<const N: usize>(
    group: &[Expanded],
    acts: &[&Activation; N],
) -> [__m512; N] {
    let mask = _mm256_set1_epi8(15);
    let mut tot = [_mm512_setzero_ps(); N];
    for (bi, blk) in group.iter().enumerate() {
        unsafe { expanded_q4_blk_n::<N>(blk, bi, acts, mask, &mut tot) };
    }
    for t in 0..N {
        tot[t] = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
    }
    tot
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn expanded_q4_blk_wide(
    blk: &Expanded,
    bi: usize,
    acts: &[Activation],
    _mask: __m256i,
    tot: &mut [__m512; 64],
) {
    let batch = acts.len();
    let mut blk_acc = [_mm512_setzero_si512(); 64];
    let mut bias_acc = [_mm512_setzero_si512(); 64];
    let mut wlo = [_mm512_setzero_si512(); 16];
    let mut whi = [_mm512_setzero_si512(); 16];
    for c in 0..4 {
        for p in 0..16 {
            wlo[p] = _mm512_cvtepu8_epi16(unsafe {
                _mm256_load_si256(blk.pairs[c][p][0].as_ptr().cast())
            });
            whi[p] = _mm512_cvtepu8_epi16(unsafe {
                _mm256_load_si256(blk.pairs[c][p][1].as_ptr().cast())
            });
        }
        let slo =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c].as_ptr().cast()) });
        let shi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c + 1].as_ptr().cast()) });
        let mlo = _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c].as_ptr().cast()) });
        let mhi =
            _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c + 1].as_ptr().cast()) });
        let base = bi * 256 + c * 64;
        let mut b = 0;
        while b < batch {
            macro_rules! inner {
                ($n:expr) => {{
                    let mut glo = [_mm512_setzero_si512(); $n];
                    let mut ghi = [_mm512_setzero_si512(); $n];
                    for p in 0..16 {
                        let wl = wlo[p];
                        let wh = whi[p];
                        let off_lo = base + 2 * p;
                        let off_hi = off_lo + 32;
                        for t in 0..$n {
                            let qp = acts[b + t].q.as_ptr();
                            let xlo = _mm512_set1_epi32(unsafe { *(qp.add(off_lo) as *const i32) });
                            let xhi = _mm512_set1_epi32(unsafe { *(qp.add(off_hi) as *const i32) });
                            glo[t] = _mm512_dpwssd_epi32(glo[t], wl, xlo);
                            ghi[t] = _mm512_dpwssd_epi32(ghi[t], wh, xhi);
                        }
                    }
                    for t in 0..$n {
                        let idx = b + t;
                        blk_acc[idx] =
                            _mm512_add_epi32(blk_acc[idx], _mm512_mullo_epi32(glo[t], slo));
                        blk_acc[idx] =
                            _mm512_add_epi32(blk_acc[idx], _mm512_mullo_epi32(ghi[t], shi));
                        let xslo = _mm512_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c)
                        });
                        let xshi = _mm512_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c + 1)
                        });
                        bias_acc[idx] =
                            _mm512_add_epi32(bias_acc[idx], _mm512_mullo_epi32(mlo, xslo));
                        bias_acc[idx] =
                            _mm512_add_epi32(bias_acc[idx], _mm512_mullo_epi32(mhi, xshi));
                    }
                    b += $n;
                }};
            }
            match batch - b {
                8.. => inner!(8),
                7 => inner!(7),
                6 => inner!(6),
                5 => inner!(5),
                4 => inner!(4),
                3 => inner!(3),
                2 => inner!(2),
                _ => inner!(1),
            }
        }
    }
    let dv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
    let dmv = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.dm_f16.as_ptr().cast()) });
    for t in 0..batch {
        let sv = _mm512_cvtepi32_ps(blk_acc[t]);
        let bv = _mm512_cvtepi32_ps(bias_acc[t]);
        tot[t] = _mm512_add_ps(
            tot[t],
            _mm512_sub_ps(_mm512_mul_ps(sv, dv), _mm512_mul_ps(bv, dmv)),
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
#[inline]
unsafe fn expanded_q4_group_wide(group: &[Expanded], acts: &[Activation], tot: &mut [__m512; 64]) {
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mask = _mm256_set1_epi8(15);
    for t in 0..batch {
        tot[t] = _mm512_setzero_ps();
    }
    for (bi, blk) in group.iter().enumerate() {
        unsafe { expanded_q4_blk_wide(blk, bi, acts, mask, tot) };
    }
    for t in 0..batch {
        tot[t] = _mm512_mul_ps(tot[t], _mm512_set1_ps(acts[t].step));
    }
}
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn expanded_split_tile(
    group: &[Expanded],
    a: &[Activation],
    w: usize,
    dst: &mut [__m512; 64],
) {
    if w == 0 {
        unsafe { expanded_q4_group_wide(group, a, dst) };
        return;
    }
    let mut at = 0;
    while at < a.len() {
        let left = a.len() - at;
        // Balance short remainders at 6-wide boundaries.
        let take = if w == 6 && left == 8 {
            8
        } else if w == 6 && left == 7 {
            7
        } else {
            w.min(left)
        };
        let part = &a[at..at + take];
        macro_rules! go {
            ($n:expr) => {
                dst[at..at + take].copy_from_slice(&unsafe {
                    expanded_q4_group_n::<$n>(group, &core::array::from_fn(|t| &part[t]))
                })
            };
        }
        match take {
            1 => go!(1),
            2 => go!(2),
            3 => go!(3),
            4 => go!(4),
            5 => go!(5),
            6 => go!(6),
            7 => go!(7),
            8 => go!(8),
            _ => unreachable!(),
        }
        at += take;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn pipe_down(
    mat: &Transposed,
    w: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
    batch_stride: usize,
) {
    let batch = acts.len();
    let mut tot = [_mm512_setzero_ps(); 64];
    for rg in g0..g1 {
        unsafe { project_tile(mat, rg, acts, w, &mut tot) };
        let r0 = rg * 16;
        let rem = (rows - r0).min(16);
        for t in 0..batch {
            unsafe {
                store_rem16(out.as_mut_ptr().add(t * batch_stride + r0), tot[t], rem);
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn pipe_gate(
    gb: &Transposed,
    ub: &Transposed,
    w: usize,
    uw: usize,
    rows: usize,
    g0: usize,
    g1: usize,
    acts: &[Activation],
    out: &mut [f32],
) {
    const CHUNK_G: usize = 8;
    const CHUNK_R: usize = CHUNK_G * 16;
    let batch = acts.len();
    debug_assert!(batch <= 64);
    let mut up_buf = [[0.0f32; CHUNK_R]; 64];
    let mut tot = [_mm512_setzero_ps(); 64];
    let mut g = g0;
    while g < g1 {
        let cg = (g1 - g).min(CHUNK_G);
        let r_start = g * 16;
        let r_end = ((g + cg) * 16).min(rows);
        let m = r_end - r_start;
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { project_tile(gb, rg, acts, w, &mut tot) };
            let r0 = rg * 16;
            let rem = (rows - r0).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(out.as_mut_ptr().add(t * rows + r0), tot[t], rem);
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { project_tile(ub, rg, acts, uw, &mut tot) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16(up_buf[t].as_mut_ptr().add(dg * 16), tot[t], rem);
                }
            }
        }
        for t in 0..batch {
            crate::swiglu_slice(
                &mut out[t * rows + r_start..t * rows + r_start + m],
                &up_buf[t][..m],
            );
        }
        g += cg;
    }
}

// Each worker owns the same disjoint 16-row groups for Gate and Up.
// Only post-SwiGLU values leave the worker. The scale of a Down input
// depends on all entries in a row, so keep the barrier before quantization.
#[cfg(target_feature = "avx2")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn stream_rows(
    gate: &Transposed,
    up: &Transposed,
    g0: usize,
    g1: usize,
    act: &[Activation],
    out: *mut f32,
    peaks: &mut [f32; 64],
    w: usize,
) {
    let mut g = [_mm512_setzero_ps(); 64];
    let mut u = g;
    let mut mx = [_mm256_set1_ps(1e-16); 64];
    let abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    let one = _mm256_set1_ps(1.);
    for rg in g0..g1 {
        unsafe {
            project_tile(gate, rg, act, w, &mut g);
            project_tile(up, rg, act, w, &mut u);
        }
        for i in 0..act.len() {
            let ptr = unsafe { out.add(i * gate.rows() + 16 * rg) };
            for part in 0..2 {
                let x = if part == 0 {
                    _mm512_castps512_ps256(g[i])
                } else {
                    _mm512_extractf32x8_ps::<1>(g[i])
                };
                let y = if part == 0 {
                    _mm512_castps512_ps256(u[i])
                } else {
                    _mm512_extractf32x8_ps::<1>(u[i])
                };
                let e = unsafe { crate::shared::exp_avx2(_mm256_sub_ps(_mm256_setzero_ps(), x)) };
                let v = _mm256_mul_ps(_mm256_div_ps(x, _mm256_add_ps(one, e)), y);
                mx[i] = _mm256_max_ps(mx[i], _mm256_and_ps(abs, v));
                unsafe {
                    _mm256_storeu_ps(ptr.add(8 * part), v);
                }
            }
        }
    }
    for i in 0..act.len() {
        let mut a = [0f32; 8];
        unsafe {
            _mm256_storeu_ps(a.as_mut_ptr(), mx[i]);
        }
        peaks[i] = a.into_iter().fold(1e-16f32, f32::max);
    }
}
#[cfg(target_feature = "avx2")]
pub(super) fn stream(
    pool: &mut Pool,
    gate: &Transposed,
    up: &Transposed,
    act: &mut [Activation],
    out: &mut [f32],
) {
    let n = act.len();
    assert!(shared_pick_supported() && (1..=64).contains(&n));
    let rows = gate.rows();
    assert!(rows <= 9728 && rows % 256 == 0);
    assert_eq!((up.rows(), out.len()), (rows, rows * n));
    let workers = pool.dispatch_threads(n);
    let w = width(n, false, pipe_mode() & 2 != 0);
    let mut peaks = [[0f32; 64]; 64];
    let p = peaks.as_mut_ptr() as usize;
    let o = out.as_mut_ptr() as usize;
    pool.scope(workers, |id, nt| {
        let (a, b) = (gate.groups() * id / nt, gate.groups() * (id + 1) / nt);
        unsafe {
            stream_rows(
                gate,
                up,
                a,
                b,
                act,
                o as *mut f32,
                &mut *(p as *mut [f32; 64]).add(id),
                w,
            );
        }
    });
    let qp = act.as_mut_ptr() as usize;
    let finish = |id: usize, nt: usize| {
        for i in n * id / nt..n * (id + 1) / nt {
            let peak = peaks[..workers]
                .iter()
                .map(|a| a[i])
                .fold(1e-16f32, f32::max);
            unsafe {
                (&mut *(qp as *mut Activation).add(i))
                    .quantize_peak(&out[i * rows..(i + 1) * rows], peak);
            }
        }
    };
    if n == 1 {
        finish(0, 1);
    } else {
        pool.scope(n, finish);
    }
}

#[cfg(all(test, target_feature = "avx2"))]
#[test]
fn pipe_exact() {
    if !shared_pick_supported() {
        return;
    }
    let mut pool = Pool::new(4).unwrap();
    let flags = pipe_mode();
    let mut seed = 191067u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut weights = || {
        let mut buf: Vec<u8> = (0..9728 * 10 * 144).map(|_| next()).collect();
        for b in buf.chunks_exact_mut(144) {
            b[..4].copy_from_slice(&[0, 0x29, 0, 0x24]);
        }
        buf
    };
    let mut pair = |r, c| {
        let raw = weights();
        let src = Transposed::from_q4(&mut pool, &raw, r, c);
        let mut dst = Transposed::from_q4(&mut pool, &raw, r, c);
        if flags & 1 != 0 {
            dst.expand();
        }
        (src, dst)
    };
    let (g, g1) = pair(9728, 2560);
    let (u, u1) = pair(9728, 2560);
    let (d, d1) = pair(2560, 9728);
    let a: Vec<Activation> = (0..64)
        .map(|i| {
            let mut v: Activation = unsafe { std::mem::zeroed() };
            v.quantize(
                &(0..2560)
                    .map(|_| if i == 0 { 0. } else { next() as f32 - 128. })
                    .collect::<Vec<_>>(),
            );
            v
        })
        .collect();
    for n in 1..=64 {
        let mut gold = vec![0f32; n * 9728];
        let mut y = gold.clone();
        let mut t = a[..n].to_vec();
        let mut b = t.clone();
        // Use unmodified narrow and wide paths directly, even for dynamic mode.
        if let (Transposed::Q4 { blocks: gb, .. }, Transposed::Q4 { blocks: ub, .. }) = (&g, &u) {
            if n <= 8 {
                run_swiglu_groups_avx512(&g, &u, 0, 608, &t, &mut gold);
            } else if n <= 32 {
                unsafe { run_swiglu_wide8(gb, ub, 10, 9728, 0, 608, &t, &mut gold) }
            } else {
                unsafe { run_swiglu_wide(gb, ub, 10, 9728, 0, 608, &t, &mut gold) }
            }
        }
        if flags & 4 != 0 {
            stream(&mut pool, &g1, &u1, &mut b, &mut y);
        } else {
            pool.run_swiglu_transposed(&b, &g1, &u1, &mut y);
        }
        for i in 0..n {
            let r = i * 9728..(i + 1) * 9728;
            t[i].quantize(&gold[r.clone()]);
            if flags & 4 == 0 {
                b[i].quantize(&y[r]);
            }
            assert_eq!(t[i].step.to_bits(), b[i].step.to_bits(), "step at {n}/{i}");
            assert_eq!(t[i].q, b[i].q);
            assert_eq!(t[i].sums, b[i].sums);
        }
        assert!(
            gold.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()),
            "SwiGLU {n}"
        );
        let mut z = vec![0f32; 2560 * n];
        let mut ref_z = z.clone();
        if let Transposed::Q4 { blocks, .. } = &d {
            if n <= 8 {
                run_groups_avx512(&d, 0, 160, &t, &mut ref_z, 2560);
            } else if n <= 32 {
                unsafe { run_q4_wide8(blocks, 38, 2560, 0, 160, &t, &mut ref_z, 2560) }
            } else {
                unsafe { run_q4_wide(blocks, 38, 2560, 0, 160, &t, &mut ref_z, 2560) }
            }
        }
        pool.run_transposed(&d1, &b, &mut z);
        assert!(
            z.iter()
                .zip(&ref_z)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Down {n}"
        );
    }
    eprintln!("checked flags={flags} seed=191067 widths=1..64");
}

fn base((rows, cols, bits): Shape, n: usize) -> u8 {
    if n <= 8 {
        return 0;
    }
    match (rows, cols, bits) {
        (4096, 2560, 4) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
            8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 6, 6, 6, 6, 6,
            6, 6, 6, 8, 8, 8, 8,
        ][n],
        (1024, 2560, 4) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
            8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6, 8, 8, 8, 8,
        ][n],
        (1024, 2560, 6) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0,
        ][n],
        (2560, 4096, 4) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 6, 6, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
            8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
            8, 8, 8, 8, 8, 8, 8,
        ][n],
        (9728, 2560, 4) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 6, 6, 6, 6, 6,
            6, 6, 6, 6, 6, 6, 6,
        ][n],
        (2560, 9728, 6) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
            16, 16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ][n],
        (2560, 9728, 4) => [
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 6, 6, 6, 6, 6,
            6, 6, 6, 6, 6, 6, 6,
        ][n],
        (_, _, 4) => 8,
        _ => 0,
    }
}

// A pair of consecutive subtiles consumes the same unpacked 16-row stripe.
// Keep only the current 64-column stripe (2 KiB) on the worker stack.
// For the first half use the decoded vectors immediately. The second half
// reuses those vectors without touching the packed nibbles a second time.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn paired_block<const W: usize>(
    blk: &Q4_16x2,
    bi: usize,
    a: &[Activation],
    tot: &mut [__m512],
) {
    let mask = _mm256_set1_epi8(15);
    let z = _mm512_setzero_si512();
    let mut dot = [[z; W]; 2];
    let mut bias = dot;
    let mut tmp = [[z; 2]; 16];
    for c in 0..4 {
        let mut lo = [z; W];
        let mut hi = lo;
        let base = 256 * bi + 64 * c;
        for p in 0..16 {
            let q = unsafe { _mm256_load_si256(blk.qs[c][p].as_ptr().cast()) };
            let l = _mm512_cvtepu8_epi16(_mm256_and_si256(q, mask));
            let h = _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(q), mask));
            tmp[p] = [l, h];
            for t in 0..W {
                let x = unsafe { a.get_unchecked(t).q.as_ptr().add(base + 2 * p) };
                lo[t] = _mm512_dpwssd_epi32(
                    lo[t],
                    l,
                    _mm512_set1_epi32(unsafe { x.cast::<i32>().read_unaligned() }),
                );
                hi[t] = _mm512_dpwssd_epi32(
                    hi[t],
                    h,
                    _mm512_set1_epi32(unsafe { x.add(32).cast::<i32>().read_unaligned() }),
                );
            }
        }
        for side in 0..2 {
            if side == 1 {
                lo = [z; W];
                hi = [z; W];
                for p in 0..16 {
                    let [l, h] = tmp[p];
                    for t in 0..W {
                        let x = unsafe { a.get_unchecked(W + t).q.as_ptr().add(base + 2 * p) };
                        lo[t] = _mm512_dpwssd_epi32(
                            lo[t],
                            l,
                            _mm512_set1_epi32(unsafe { x.cast::<i32>().read_unaligned() }),
                        );
                        hi[t] = _mm512_dpwssd_epi32(
                            hi[t],
                            h,
                            _mm512_set1_epi32(unsafe { x.add(32).cast::<i32>().read_unaligned() }),
                        );
                    }
                }
            }
            let sl =
                _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.scales[2 * c].as_ptr().cast()) });
            let sh = _mm512_cvtepu8_epi32(unsafe {
                _mm_load_si128(blk.scales[2 * c + 1].as_ptr().cast())
            });
            let ml =
                _mm512_cvtepu8_epi32(unsafe { _mm_load_si128(blk.mins[2 * c].as_ptr().cast()) });
            let mh = _mm512_cvtepu8_epi32(unsafe {
                _mm_load_si128(blk.mins[2 * c + 1].as_ptr().cast())
            });
            for t in 0..W {
                let sums = &unsafe { a.get_unchecked(side * W + t) }.sums;
                let s = _mm512_set1_epi32(unsafe { *sums.get_unchecked(8 * bi + 2 * c) });
                let u = _mm512_set1_epi32(unsafe { *sums.get_unchecked(8 * bi + 2 * c + 1) });
                dot[side][t] = _mm512_add_epi32(
                    dot[side][t],
                    _mm512_add_epi32(_mm512_mullo_epi32(sl, lo[t]), _mm512_mullo_epi32(sh, hi[t])),
                );
                bias[side][t] = _mm512_add_epi32(
                    bias[side][t],
                    _mm512_add_epi32(_mm512_mullo_epi32(ml, s), _mm512_mullo_epi32(mh, u)),
                );
            }
        }
    }
    let d = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.d_f16.as_ptr().cast()) });
    let m = _mm512_cvtph_ps(unsafe { _mm256_load_si256(blk.dm_f16.as_ptr().cast()) });
    for side in 0..2 {
        for t in 0..W {
            let x = _mm512_sub_ps(
                _mm512_mul_ps(_mm512_cvtepi32_ps(dot[side][t]), d),
                _mm512_mul_ps(_mm512_cvtepi32_ps(bias[side][t]), m),
            );
            let r = &mut tot[side * W + t];
            *r = _mm512_add_ps(*r, x);
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,f16c,fma")]
unsafe fn paired_tile<const W: usize>(group: &[Q4_16x2], a: &[Activation], dst: &mut [__m512; 64]) {
    let mut pos = 0;
    while pos + 2 * W <= a.len() {
        let part = &a[pos..pos + 2 * W];
        let y = &mut dst[pos..pos + 2 * W];
        y.fill(_mm512_setzero_ps());
        for (bi, b) in group.iter().enumerate() {
            unsafe {
                paired_block::<W>(b, bi, part, y);
            }
        }
        for i in 0..2 * W {
            y[i] = _mm512_mul_ps(y[i], _mm512_set1_ps(part[i].step));
        }
        pos += 2 * W;
    }
    if pos < a.len() {
        let rest = &a[pos..];
        let mut y = [_mm512_setzero_ps(); 64];
        if rest.len() > 8 {
            unsafe { q4_group_wide(group, rest, &mut y) }
        } else {
            unsafe { split_tile(group, rest, 8, &mut y) }
        }
        dst[pos..a.len()].copy_from_slice(&y[..rest.len()]);
    }
}

// One decision for a synchronized projection or fused group. No shared mutable state on workers.
use std::collections::HashMap as Map;
use std::time::Instant;
type Shape = (usize, usize, u8);
type Key = (u8, usize, [Shape; 3], usize);

use super::adaptive::Trial;
thread_local! {
    static LEARN:RefCell<Map<Key,Trial>>=RefCell::new(Map::new());
    static FFN:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
    static COUNTS:RefCell<[u64;9]>=const{RefCell::new([0;9])};
}
pub fn reset_stats() {
    LEARN.with(|v| v.borrow_mut().clear());
    COUNTS.with(|v| v.replace([0; 9]));
    FFN.with(|v| v.set(false));
}
pub fn print_stats() {
    LEARN.with(|v| {
        let map = v.borrow();
        let mut freq = [0u64; 3];
        let mut picked = [0usize; 3];
        let mut completed = 0;
        for r in map.values() {
            for i in 0..3 {
                freq[i] += r.wins[i];
            }
            if r.commits > 0 {
                picked[r.winner] += 1;
            }
            completed += r.commits;
        }
        COUNTS.with(|c| {
            eprintln!(
                "TUNE {} {:?} {:?} {} {:?}",
                map.len(),
                freq,
                picked,
                completed,
                c.borrow()
            )
        });
    });
}
pub(super) fn variant() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let name = std::env::var("AIOS_CPU_TILE_MODE").unwrap_or_else(|_| "off".into());
        let mode = match name.as_str() {
            "off" => 0,
            "att" => 1,
            "ffn" => 2,
            "shape" => 3,
            "learn" => 4,
            "share" => 5,
            "joint" => 6,
            "matrix" => 7,
            _ => panic!("unknown mode"),
        };
        if !shared_pick_supported() || pipe_mode() != 0 {
            return 0;
        }
        mode
    })
}
fn profile(mat: &Transposed) -> Shape {
    match mat {
        Transposed::Q4 {
            rows,
            nb,
            tiled: false,
            ..
        } => (*rows, nb * 256, 4),
        Transposed::Q6 { rows, nb, .. } => (*rows, nb * 256, 6),
        _ => (0, 0, 0),
    }
}
pub(super) struct Session {
    pub codes: [u8; 3],
    key: Key,
    sample: Option<(usize, usize, Instant)>,
}
impl Session {
    pub(super) fn start(mats: &[&Transposed], n: usize, kind: u8) -> Self {
        let is_ffn = FFN.with(|x| {
            if kind != 0 {
                x.set(kind == 2);
            }
            x.get()
        });
        let mode = variant();
        debug_assert!(!mats.is_empty());
        let mut s = Self {
            codes: [0; 3],
            key: (
                kind,
                n,
                [(0, 0, 0); 3],
                if mode == 7 {
                    mats[0] as *const _ as usize
                } else {
                    0
                },
            ),
            sample: None,
        };
        if n <= 8
            || n > 64
            || mode == 0
            || mats.len() > 3
            || mode == 1 && is_ffn
            || mode == 2 && !is_ffn
        {
            return s;
        }
        for (i, mat) in mats.iter().enumerate() {
            let shape = profile(mat);
            if shape.2 == 0 || (kind == 2 && shape.2 != 4) {
                s.codes = [0; 3];
                return s;
            }
            s.key.2[i] = shape;
            s.codes[i] = base(shape, n);
        }
        let mut choice = if mode == 5 { 2 } else { 0 };
        let k = if mode == 6 { 3 } else { 2 };
        if mode == 4 || mode == 6 || mode == 7 {
            choice = LEARN.with(|v| v.borrow_mut().entry(s.key).or_default().pick(k));
        }
        COUNTS.with(|v| {
            let mut a = v.borrow_mut();
            for (i, w) in s.codes[..mats.len()].iter_mut().enumerate() {
                let bits = s.key.2[i].2;
                if choice == 1 {
                    *w = match (bits, *w) {
                        (4, 6) => 8,
                        (4, 8) => 6,
                        (4, 0) => 6,
                        (6, 0) => 16,
                        _ => 0,
                    };
                } else if choice == 2 && bits == 4 && (*w == 6 || *w == 8) {
                    *w += 32;
                }
                a[is_ffn as usize] += 1;
                if *w != 0 {
                    a[2 + is_ffn as usize] += 1;
                }
                if *w == 38 || *w == 40 {
                    a[4 + is_ffn as usize] += 1;
                }
                if *w == 16 {
                    a[6] += 1;
                }
                if *w == 6 || *w == 8 {
                    a[7] += 1;
                }
                if bits == 4 {
                    a[8] += 1;
                }
            }
        });
        if mode == 4 || mode == 6 || mode == 7 {
            s.sample = Some((k, choice, Instant::now()));
        }
        s
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        if let Some((k, i, t)) = self.sample {
            let ns = t.elapsed().as_nanos() as u64;
            LEARN.with(|v| v.borrow_mut().get_mut(&self.key).unwrap().observe(k, i, ns));
        }
    }
}
pub(super) fn dispatch(
    mat: &Transposed,
    g0: usize,
    g1: usize,
    a: &[Activation],
    out: &mut [f32],
    stride: usize,
    code: u8,
) {
    if code == 0 {
        return run_groups(mat, g0, g1, a, out, stride);
    }
    unsafe {
        match mat {
            Transposed::Q4 { rows, .. } => {
                pipe_down(mat, code as usize, *rows, g0, g1, a, out, stride)
            }
            Transposed::Q6 {
                blocks, nb, rows, ..
            } => {
                if *nb == 38 && a.len() <= 32 {
                    run_q6_wide(blocks, *nb, *rows, g0, g1, a, out, stride)
                } else {
                    mul8(blocks, *nb, *rows, g0, g1, a, out, stride)
                }
            }
        }
    }
}
pub(super) fn dispatch_pair(
    g: &Transposed,
    u: &Transposed,
    g0: usize,
    g1: usize,
    a: &[Activation],
    out: &mut [f32],
    w: u8,
) {
    if w == 0 {
        return run_swiglu_groups(g, u, g0, g1, a, out);
    }
    unsafe { pipe_gate(g, u, w as usize, w as usize, g.rows(), g0, g1, a, out) }
}

#[cfg(test)]
#[test]
fn pair_exact() {
    if !shared_pick_supported() {
        return;
    }
    let mut pool = Pool::new(4).unwrap();
    let mut seed = 34051233u32;
    let mut rng = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let mut compared = 0;
    for (rows, cols) in [
        (48, 256),
        (256, 1024),
        (512, 2048),
        (1024, 3072),
        (2560, 9728),
        (9728, 2560),
        (4096, 2560),
        (2560, 4096),
    ] {
        let mut raw: Vec<u8> = (0..rows * cols / 256 * 144).map(|_| rng()).collect();
        for chunk in raw.chunks_exact_mut(144) {
            chunk[..4].copy_from_slice(&[3, 0x22, 4, 0x23]);
        }
        let mat = Transposed::from_q4(&mut pool, &raw, rows, cols);
        let a: Vec<Activation> = (0..64)
            .map(|i| {
                let mut v: Activation = unsafe { std::mem::zeroed() };
                v.quantize(
                    &(0..cols)
                        .map(|_| if i == 0 { 0. } else { rng() as f32 - 128. })
                        .collect::<Vec<_>>(),
                );
                v
            })
            .collect();
        for n in 1..=64 {
            let mut gold = vec![0.; n * rows];
            let mut y = gold.clone();
            let groups = mat.groups().min(5);
            run_groups(&mat, 0, groups, &a[..n], &mut gold, rows);
            for w in [6, 8, 38, 40] {
                y.fill(f32::NAN);
                dispatch(&mat, 0, groups, &a[..n], &mut y, rows, w);
                for i in 0..n {
                    let r = i * rows..i * rows + 16 * groups;
                    assert!(
                        gold[r.clone()]
                            .iter()
                            .zip(&y[r])
                            .all(|(x, y)| x.to_bits() == y.to_bits()),
                        "{rows} {cols} {n} {w}"
                    );
                    compared += 16 * groups;
                }
            }
        }
    }
    eprintln!("shared outputs={compared} seed=34051233 widths=1..64");
}
