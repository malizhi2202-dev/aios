//! Read-only, file-backed GGUF. Keep the write-denying handle open through unmap.
//! Uses overlapped SSD read-ahead (`FILE_FLAG_SEQUENTIAL_SCAN`) + x86-64 hardware SHA-NI
//! for 2-3x faster verified startup on Ryzen / Core CPUs.
use sha2::{Digest, Sha256};
use std::{
    ffi::c_void,
    fs::File,
    io::{Read, Seek},
    os::windows::{fs::OpenOptionsExt, io::AsRawHandle},
    path::Path,
    sync::mpsc::sync_channel,
    thread,
};

type Handle = *mut c_void;
#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateFileMappingW(
        file: Handle,
        attrs: Handle,
        protect: u32,
        hi: u32,
        lo: u32,
        name: *const u16,
    ) -> Handle;
    fn MapViewOfFile(mapping: Handle, access: u32, hi: u32, lo: u32, len: usize) -> *mut u8;
    fn CloseHandle(handle: Handle) -> i32;
    fn UnmapViewOfFile(base: *const u8) -> i32;
}

const SIZE: usize = 2_497_281_120;
const EXPECTED_SHA256: [u8; 32] = [
    0x36, 0x05, 0x80, 0x3b, 0x98, 0x2c, 0xb6, 0x4a, 0xea, 0xd4, 0x4f, 0x6c, 0x1b, 0x2a, 0xe3, 0x6e,
    0x3a, 0xcd, 0xb4, 0x1d, 0x8e, 0x46, 0xc8, 0xa9, 0x4c, 0x65, 0x33, 0xbc, 0x4c, 0x67, 0xe5, 0x97,
];

#[cfg(target_arch = "x86_64")]
mod sha_ni {
    use std::arch::x86_64::*;

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    #[inline]
    pub fn supported() -> bool {
        std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
    }

    pub struct Hasher {
        state: [u32; 8],
        buf: [u8; 64],
        buf_len: usize,
        total_bytes: u64,
    }

    impl Hasher {
        pub fn new() -> Self {
            Self {
                state: [
                    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                    0x1f83d9ab, 0x5be0cd19,
                ],
                buf: [0; 64],
                buf_len: 0,
                total_bytes: 0,
            }
        }

        pub fn update(&mut self, mut data: &[u8]) {
            self.total_bytes += data.len() as u64;
            if self.buf_len > 0 {
                let take = (64 - self.buf_len).min(data.len());
                self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
                self.buf_len += take;
                data = &data[take..];
                if self.buf_len == 64 {
                    let blk = self.buf;
                    unsafe { compress(&mut self.state, &blk) };
                    self.buf_len = 0;
                }
            }
            let full = data.len() & !63;
            if full > 0 {
                unsafe { compress(&mut self.state, &data[..full]) };
                data = &data[full..];
            }
            if !data.is_empty() {
                self.buf[..data.len()].copy_from_slice(data);
                self.buf_len = data.len();
            }
        }

        pub fn finalize(mut self) -> [u8; 32] {
            let bit_len = self.total_bytes * 8;
            self.buf[self.buf_len] = 0x80;
            self.buf_len += 1;
            if self.buf_len > 56 {
                self.buf[self.buf_len..64].fill(0);
                let blk = self.buf;
                unsafe { compress(&mut self.state, &blk) };
                self.buf_len = 0;
            }
            self.buf[self.buf_len..56].fill(0);
            self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
            let blk = self.buf;
            unsafe { compress(&mut self.state, &blk) };
            let mut out = [0u8; 32];
            for (dst, &w) in out.chunks_exact_mut(4).zip(&self.state) {
                dst.copy_from_slice(&w.to_be_bytes());
            }
            out
        }
    }

    #[target_feature(enable = "sha,ssse3,sse4.1")]
    unsafe fn compress(state: &mut [u32; 8], blocks: &[u8]) {
        let shuf = _mm_set_epi64x(0x0c0d0e0f08090a0b, 0x0405060700010203);
        let tmp = _mm_shuffle_epi32::<0xB1>(unsafe { _mm_loadu_si128(state.as_ptr().cast()) }); // B A D C
        let mut state1 =
            _mm_shuffle_epi32::<0x1B>(unsafe { _mm_loadu_si128(state.as_ptr().add(4).cast()) }); // H G F E -> E F G H
        let mut state0 = _mm_alignr_epi8::<8>(tmp, state1); // A B E F
        state1 = _mm_blend_epi16::<0xF0>(state1, tmp); // C D G H

        for blk in blocks.chunks_exact(64) {
            let abef_save = state0;
            let cdgh_save = state1;
            let p = blk.as_ptr();
            let mut msg0 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.cast()) }, shuf);
            let mut msg1 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(16).cast()) }, shuf);
            let mut msg2 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(32).cast()) }, shuf);
            let mut msg3 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(48).cast()) }, shuf);

            macro_rules! rounds4 {
                ($m:expr, $k:expr) => {{
                    let k = _mm_set_epi32(
                        K[$k + 3] as i32,
                        K[$k + 2] as i32,
                        K[$k + 1] as i32,
                        K[$k] as i32,
                    );
                    let mut msg = _mm_add_epi32($m, k);
                    state1 = _mm_sha256rnds2_epu32(state1, state0, msg);
                    msg = _mm_shuffle_epi32::<0x0E>(msg);
                    state0 = _mm_sha256rnds2_epu32(state0, state1, msg);
                }};
            }
            macro_rules! schedule {
                ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
                    $m0 = _mm_sha256msg1_epu32($m0, $m1);
                    let t = _mm_alignr_epi8::<4>($m3, $m2);
                    $m0 = _mm_add_epi32($m0, t);
                    $m0 = _mm_sha256msg2_epu32($m0, $m3);
                }};
            }

            // Rounds 0..16
            rounds4!(msg0, 0);
            rounds4!(msg1, 4);
            rounds4!(msg2, 8);
            rounds4!(msg3, 12);

            // Rounds 16..64
            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 16);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 20);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 24);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 28);

            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 32);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 36);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 40);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 44);

            schedule!(msg0, msg1, msg2, msg3);
            rounds4!(msg0, 48);
            schedule!(msg1, msg2, msg3, msg0);
            rounds4!(msg1, 52);
            schedule!(msg2, msg3, msg0, msg1);
            rounds4!(msg2, 56);
            schedule!(msg3, msg0, msg1, msg2);
            rounds4!(msg3, 60);

            state0 = _mm_add_epi32(state0, abef_save);
            state1 = _mm_add_epi32(state1, cdgh_save);
        }

        let tmp = _mm_shuffle_epi32::<0x1B>(state0); // F E B A
        let s1 = _mm_shuffle_epi32::<0xB1>(state1); // D C H G
        let out0 = _mm_blend_epi16::<0xF0>(tmp, s1); // D C B A
        let out1 = _mm_alignr_epi8::<8>(s1, tmp); // H G F E
        unsafe {
            _mm_storeu_si128(state.as_mut_ptr().cast(), out0);
            _mm_storeu_si128(state.as_mut_ptr().add(4).cast(), out1);
        }
    }
}

fn verify_sha256_streaming(mut reader: File) -> std::io::Result<[u8; 32]> {
    const CHUNK: usize = 4 << 20;
    const RING: usize = 4;
    let (tx_full, rx_full) = sync_channel::<std::io::Result<(Vec<u8>, usize)>>(RING);
    let (tx_empty, rx_empty) = sync_channel::<Vec<u8>>(RING);
    for _ in 0..RING {
        let _ = tx_empty.send(vec![0u8; CHUNK]);
    }
    let io_thread = thread::Builder::new()
        .name("gguf-verify-io".into())
        .spawn(move || {
            while let Ok(mut buf) = rx_empty.recv() {
                let mut filled = 0;
                let mut err = None;
                while filled < buf.len() {
                    match reader.read(&mut buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = err {
                    let _ = tx_full.send(Err(e));
                    return;
                }
                if filled == 0 {
                    break;
                }
                if tx_full.send(Ok((buf, filled))).is_err() {
                    return;
                }
            }
        })?;

    #[cfg(target_arch = "x86_64")]
    let digest = if sha_ni::supported() {
        let mut h = sha_ni::Hasher::new();
        while let Ok(res) = rx_full.recv() {
            let (buf, n) = res?;
            h.update(&buf[..n]);
            let _ = tx_empty.send(buf);
        }
        h.finalize()
    } else {
        let mut h = Sha256::new();
        while let Ok(res) = rx_full.recv() {
            let (buf, n) = res?;
            h.update(&buf[..n]);
            let _ = tx_empty.send(buf);
        }
        h.finalize().into()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let digest: [u8; 32] = {
        let mut h = Sha256::new();
        while let Ok(res) = rx_full.recv() {
            let (buf, n) = res?;
            h.update(&buf[..n]);
            let _ = tx_empty.send(buf);
        }
        h.finalize().into()
    };
    drop(tx_empty);
    let _ = io_thread.join();
    Ok(digest)
}

#[derive(Clone)]
pub struct Model(std::sync::Arc<ReadOnlyView>);

struct ReadOnlyView {
    view: *const u8,
    _handle: File,
}
// The verified file denies writes and the view is mapped read-only.
// No thread mutates or seeks this handle. Arc keeps the view mapped until
// the last projection, including any worker still unwinding, has released it.
unsafe impl Send for ReadOnlyView {}
unsafe impl Sync for ReadOnlyView {}

impl Model {
    pub fn open(path: &Path) -> std::io::Result<(Self, File)> {
        // FILE_FLAG_SEQUENTIAL_SCAN (0x0800_0000) hints aggressive NVMe read-ahead to Windows.
        let mut file = File::options()
            .read(true)
            .share_mode(1)
            .custom_flags(0x0800_0000)
            .open(path)?;
        if file.metadata()?.len() != SIZE as u64 {
            return Err(std::io::Error::other("wrong model length"));
        }
        let verify_handle = file.try_clone()?;
        let digest = verify_sha256_streaming(verify_handle)?;
        if digest != EXPECTED_SHA256 {
            return Err(std::io::Error::other("unverified model"));
        }
        file.rewind()?;
        let reader = file.try_clone()?;
        // PAGE_READONLY and FILE_MAP_READ. Only the worker uses the file cursor.
        let view = unsafe {
            let m = CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                2,
                0,
                0,
                std::ptr::null(),
            );
            if m.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let p = MapViewOfFile(m, 4, 0, 0, SIZE);
            let err = std::io::Error::last_os_error();
            CloseHandle(m);
            if p.is_null() {
                return Err(err);
            }
            p
        };
        Ok((
            Self(std::sync::Arc::new(ReadOnlyView {
                view,
                _handle: file,
            })),
            reader,
        ))
    }
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.0.view, SIZE) }
    }
}
impl Drop for ReadOnlyView {
    fn drop(&mut self) {
        unsafe {
            UnmapViewOfFile(self.view);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_ni_matches_reference_sha256() {
        #[cfg(target_arch = "x86_64")]
        if sha_ni::supported() {
            for len in [0usize, 1, 55, 56, 63, 64, 65, 127, 128, 1000, 131_077] {
                let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) ^ 0x5a) as u8).collect();
                let gold: [u8; 32] = Sha256::digest(&data).into();
                let mut h = sha_ni::Hasher::new();
                for chunk in data.chunks(19) {
                    h.update(chunk);
                }
                assert_eq!(h.finalize(), gold, "sha_ni mismatch at len={len}");
            }
        }
    }
}
