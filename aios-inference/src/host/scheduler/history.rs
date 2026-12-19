//! Advisory model-local scheduling progress. Never serialize prompt IDs or model state.
use super::{BLOCK, Cost, HOLD, PASSES, Scheduler};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

pub(super) struct History {
    path: PathBuf,
    identity: [u8; 32],
    key: [u8; 32],
    hit: bool,
    saved: Option<(usize, usize)>,
}

fn machine() -> [u8; 32] {
    static KEY: OnceLock<[u8; 32]> = OnceLock::new();
    *KEY.get_or_init(|| {
        use std::arch::x86_64::__cpuid;
        let mut hash = Sha256::new();
        hash.update(b"aios/cpu-policy/v1");
        {
            let cpu = __cpuid(1);
            for v in [cpu.eax, cpu.ecx, cpu.edx, __cpuid(7).ebx] {
                hash.update(v.to_le_bytes());
            }
            if __cpuid(0x80000000).eax >= 0x80000004 {
                for id in 0x80000002..=0x80000004 {
                    let r = __cpuid(id);
                    for v in [r.eax, r.ebx, r.ecx, r.edx] {
                        hash.update(v.to_le_bytes());
                    }
                }
            }
        }
        hash.update(
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .to_le_bytes(),
        );
        for k in [
            "AIOS_CPU_NO_PIN",
            "AIOS_CPU_AVX2_ONLY",
            "AIOS_CPU_TILE_MODE",
            "AIOS_CPU_BATCH",
            "AIOS_CPU_FFN_PIPE",
            "AIOS_CPU_HEADER",
            "AIOS_CPU_REBALANCE",
            "AIOS_Q4_BUFFERED",
            "AIOS_Q4_MTP",
        ] {
            hash.update(format!("{k}={:?}", std::env::var_os(k)));
        }
        hash.update(include_bytes!("../scheduler.rs"));
        hash.update(include_bytes!("../qwen4/spec.rs"));
        hash.update(include_bytes!("../qwen4/model.rs"));
        hash.update(include_bytes!("../q8.rs"));
        hash.update(include_bytes!("../generic_guide.rs"));
        hash.update([
            cfg!(target_feature = "avx512f") as u8,
            cfg!(target_feature = "avx2") as u8,
            cfg!(debug_assertions) as u8,
        ]);
        hash.finalize().into()
    })
}
fn digest(key: &[u8; 32], data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(key);
    h.update(data);
    h.finalize().into()
}
fn publish(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!(
        "{}.{}.tmp",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut out = File::create_new(&tmp)?;
    let result = out.write_all(bytes).and_then(|_| out.flush());
    drop(out);
    let result = result.and_then(|_| fs::rename(&tmp, path));
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}
impl<P: Copy + std::fmt::Debug> Scheduler<P> {
    pub fn restored(&self) -> bool {
        self.history.as_ref().is_some_and(|h| h.hit)
    }
    pub fn bind(&mut self, identity: [u8; 32], config: &str) {
        let dir =
            std::env::var_os("AIOS_CPU_POLICY_DIR").unwrap_or_else(|| "output/cpu-policies".into());
        if dir == "off" || dir.is_empty() {
            return;
        }
        self.bind_at(Path::new(&dir), identity, config);
    }
    fn bind_at(&mut self, dir: &Path, identity: [u8; 32], config: &str) {
        let mut h = Sha256::new();
        h.update(machine());
        h.update(identity);
        h.update(format!("{:?}:{config}", self.modes));
        let key: [u8; 32] = h.finalize().into();
        let path = dir.join(format!("{:x}.policy", sha2::Sha256::digest(key)));
        if self
            .history
            .as_ref()
            .is_some_and(|v| v.identity == identity && v.path == path)
        {
            return;
        }
        *self = Self::new(self.modes.clone());
        let mut bytes = vec![];
        let size = 16 + self.modes.len() * 32 + 32;
        let hit = File::open(&path)
            .and_then(|f| f.take((size + 1) as u64).read_to_end(&mut bytes))
            .is_ok()
            && bytes.len() == size
            && self.restore(&key, &bytes);
        self.history = Some(History {
            path,
            key,
            identity,
            hit,
            saved: Some((self.cursor, self.epochs)),
        });
    }
    fn restore(&mut self, key: &[u8; 32], bytes: &[u8]) -> bool {
        let (body, check) = bytes.split_at(bytes.len() - 32);
        if digest(key, body) != check {
            return false;
        }
        let u64_at = |b: &[u8]| u64::from_le_bytes(b[..8].try_into().unwrap());
        let winner = u64_at(body) as usize;
        let cursor = u64_at(&body[8..]) as usize;
        let end = self.modes.len() * BLOCK * PASSES;
        if winner >= self.modes.len() || cursor >= end + HOLD {
            return false;
        }
        let mut window = Vec::new();
        for row in body[16..].chunks_exact(32) {
            let c = Cost {
                calls: u64_at(row),
                tokens: u64_at(&row[8..]),
                nanos: u128::from_le_bytes(row[16..].try_into().unwrap()),
            };
            if c.calls > (BLOCK * PASSES) as u64
                || c.tokens < c.calls
                || c.tokens > 8 * c.calls
                || c.nanos > u64::MAX as u128
            {
                return false;
            }
            window.push(c);
        }
        if window.iter().map(|c| c.calls).sum::<u64>() != cursor.min(end) as u64 {
            return false;
        }
        self.window = window;
        self.winner = winner;
        self.cursor = cursor;
        true
    }
    /// Save only at a completed request boundary. A write error never changes output.
    pub fn checkpoint(&mut self) -> io::Result<()> {
        let Some(h) = self.history.as_mut() else {
            return Ok(());
        };
        if h.saved == Some((self.cursor, self.epochs)) {
            return Ok(());
        }
        let mut bytes = Vec::new();
        bytes.extend((self.winner as u64).to_le_bytes());
        bytes.extend((self.cursor as u64).to_le_bytes());
        for c in &self.window {
            bytes.extend(c.calls.to_le_bytes());
            bytes.extend(c.tokens.to_le_bytes());
            bytes.extend(c.nanos.to_le_bytes());
        }
        bytes.extend(digest(&h.key, &bytes));
        publish(&h.path, &bytes)?;
        h.saved = Some((self.cursor, self.epochs));
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resume_probe_and_hold_reject_mismatches_and_corruption() {
        let tmp = std::env::temp_dir().join(format!(
            "aios-policy-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let load = |id, config| {
            let mut p = Scheduler::new(vec![0, 1]);
            p.bind_at(&tmp, [id; 32], config);
            p
        };
        let mut p = load(1, "8");
        let run = |s: &mut Scheduler<usize>| {
            s.observe(
                std::time::Duration::from_millis(if s.current() == 0 { 100 } else { 70 }),
                1,
            )
        };
        for _ in 0..4 {
            run(&mut p);
        }
        p.checkpoint().unwrap();
        let mut p = load(1, "8");
        assert!(p.restored() && p.cursor() == 4);
        for _ in 4..2 * BLOCK * PASSES + 1 {
            run(&mut p);
        }
        p.checkpoint().unwrap();
        let p = load(1, "8");
        assert!(p.restored() && !p.probing() && p.current() == 1);
        assert!(!load(2, "8").restored());
        assert!(!load(1, "6").restored());
        let path = &p.history.as_ref().unwrap().path;
        let mut bytes = fs::read(path).unwrap();
        bytes[0] ^= 1;
        fs::write(path, bytes).unwrap();
        assert!(!load(1, "8").restored());
        fs::remove_file(path).unwrap();
        fs::remove_dir(tmp).unwrap();
    }
}
