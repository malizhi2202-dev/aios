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
            Self::Q4 { blocks, .. } => blocks.len() * std::mem::size_of::<Q4_16x2>(),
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
                                    dst.q[half][sub][dp][1][2 * r + 1] = b[ql_base + 32 + 2 * p + 1];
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
        let n = pool.threads().min(files.len()).min(tiles.div_ceil(8 / tile));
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
                let s0 = _mm512_cvtepi8_epi32(unsafe { _mm_load_si128(blk.scales[sb].as_ptr().cast()) });
                let s1 =
                    _mm512_cvtepi8_epi32(unsafe { _mm_load_si128(blk.scales[sb + 2].as_ptr().cast()) });
                let s2 =
                    _mm512_cvtepi8_epi32(unsafe { _mm_load_si128(blk.scales[sb + 4].as_ptr().cast()) });
                let s3 =
                    _mm512_cvtepi8_epi32(unsafe { _mm_load_si128(blk.scales[sb + 6].as_ptr().cast()) });
                for t in 0..N {
                    let a = _mm512_add_epi32(_mm512_mullo_epi32(g0[t], s0), _mm512_mullo_epi32(g1[t], s1));
                    let b = _mm512_add_epi32(_mm512_mullo_epi32(g2[t], s2), _mm512_mullo_epi32(g3[t], s3));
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
                            _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(r0), mask)),
                            xhi,
                        );
                        glo1 = _mm512_dpwssd_epi32(
                            glo1,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(r1, mask)),
                            xlo,
                        );
                        ghi1 = _mm512_dpwssd_epi32(
                            ghi1,
                            _mm512_cvtepu8_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(r1), mask)),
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
                                        _mm512_cvtepi32_epi64(
                                            _mm512_extracti64x4_epi64::<1>(sum32),
                                        ),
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
        } => match acts.len() {
            1 => go_q4!(blocks, *nb, *rows, 1),
            2 => go_q4!(blocks, *nb, *rows, 2),
            3 => go_q4!(blocks, *nb, *rows, 3),
            4 => go_q4!(blocks, *nb, *rows, 4),
            5 => go_q4!(blocks, *nb, *rows, 5),
            6 => go_q4!(blocks, *nb, *rows, 6),
            7 => go_q4!(blocks, *nb, *rows, 7),
            8 => go_q4!(blocks, *nb, *rows, 8),
            _ => unsafe { run_q4_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
        Transposed::Q6 { blocks, rows, nb } => match acts.len() {
            1 => go_q6!(blocks, *nb, *rows, 1),
            2 => go_q6!(blocks, *nb, *rows, 2),
            3 => go_q6!(blocks, *nb, *rows, 3),
            4 => go_q6!(blocks, *nb, *rows, 4),
            5 => go_q6_hi!(blocks, *nb, *rows, 1),
            6 => go_q6_hi!(blocks, *nb, *rows, 2),
            7 => go_q6_hi!(blocks, *nb, *rows, 3),
            8 => go_q6_hi!(blocks, *nb, *rows, 4),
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
    let (
        Transposed::Q4 {
            blocks: gb,
            rows,
            nb,
            tiled: false,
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
    let Transposed::Q6 { blocks, rows, nb } = mat else {
        unreachable!();
    };
    match acts.len() {
        1 => unsafe { run_pick_n::<1>(blocks, *nb, *rows, g0, g1, acts, best) },
        2 => unsafe { run_pick_n::<2>(blocks, *nb, *rows, g0, g1, acts, best) },
        3 => unsafe { run_pick_n::<3>(blocks, *nb, *rows, g0, g1, acts, best) },
        4 => unsafe { run_pick_n::<4>(blocks, *nb, *rows, g0, g1, acts, best) },
        5 => unsafe { run_pick_4_plus::<1>(blocks, *nb, *rows, g0, g1, acts, best) },
        6 => unsafe { run_pick_4_plus::<2>(blocks, *nb, *rows, g0, g1, acts, best) },
        7 => unsafe { run_pick_4_plus::<3>(blocks, *nb, *rows, g0, g1, acts, best) },
        8 => unsafe { run_pick_4_plus::<4>(blocks, *nb, *rows, g0, g1, acts, best) },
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
                        blk0[idx] =
                            _mm256_add_epi32(blk0[idx], _mm256_mullo_epi32(glo0[t], slo0));
                        blk1[idx] =
                            _mm256_add_epi32(blk1[idx], _mm256_mullo_epi32(glo1[t], slo1));
                        blk0[idx] =
                            _mm256_add_epi32(blk0[idx], _mm256_mullo_epi32(ghi0[t], shi0));
                        blk1[idx] =
                            _mm256_add_epi32(blk1[idx], _mm256_mullo_epi32(ghi1[t], shi1));
                        let xslo = _mm256_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c)
                        });
                        let xshi = _mm256_set1_epi32(unsafe {
                            *acts[idx].sums.get_unchecked(bi * 8 + 2 * c + 1)
                        });
                        bias0[idx] =
                            _mm256_add_epi32(bias0[idx], _mm256_mullo_epi32(mlo0, xslo));
                        bias1[idx] =
                            _mm256_add_epi32(bias1[idx], _mm256_mullo_epi32(mlo1, xslo));
                        bias0[idx] =
                            _mm256_add_epi32(bias0[idx], _mm256_mullo_epi32(mhi0, xshi));
                        bias1[idx] =
                            _mm256_add_epi32(bias1[idx], _mm256_mullo_epi32(mhi1, xshi));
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
                                            _mm256_cvtepi32_epi64(
                                                _mm256_extracti128_si256::<1>(sum32),
                                            ),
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
        } => match acts.len() {
            1 => unsafe { run_q4_avx2_n::<1>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            2 => unsafe { run_q4_avx2_n::<2>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            3 => unsafe { run_q4_avx2_n::<3>(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
            _ => unsafe { run_q4_avx2_wide(blocks, *nb, *rows, g0, g1, acts, out, batch_stride) },
        },
        Transposed::Q6 { blocks, rows, nb } => match acts.len() {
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
                    store_rem16_avx2(
                        up_buf[t].as_mut_ptr().add(dg * 16),
                        uv[t].0,
                        uv[t].1,
                        rem,
                    );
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
                    store_rem16_avx2(
                        out.as_mut_ptr().add(t * rows + r0),
                        tot0[t],
                        tot1[t],
                        rem,
                    );
                }
            }
        }
        for dg in 0..cg {
            let rg = g + dg;
            unsafe { q4_group_avx2_wide(&ub[rg * nb..(rg + 1) * nb], acts, &mut tot0, &mut tot1) };
            let rem = (rows - rg * 16).min(16);
            for t in 0..batch {
                unsafe {
                    store_rem16_avx2(
                        up_buf[t].as_mut_ptr().add(dg * 16),
                        tot0[t],
                        tot1[t],
                        rem,
                    );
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
    let Transposed::Q6 { blocks, rows, nb } = mat else {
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
        for batch in [1, 2, 3, 4, 5, 8, 17] {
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
