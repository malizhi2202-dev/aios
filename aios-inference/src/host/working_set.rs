//! Windows x64. Sample the pages backing live weight spans, deduplicating shared pages.
use std::mem::size_of_val;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Page {
    address: usize,
    attributes: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn K32QueryWorkingSetEx(process: isize, pages: *mut Page, bytes: u32) -> i32;
}

const PAGE: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct MemoryStatus {
    size: u32,
    load: u32,
    pub(crate) total: u64,
    pub(crate) available: u64,
    other: [u64; 5],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
}

pub(super) fn memory_status() -> Option<MemoryStatus> {
    let mut status = MemoryStatus {
        size: size_of_val(&MemoryStatus::default()) as u32,
        ..Default::default()
    };
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(status)
}

fn count(pages: &mut [Page]) -> usize {
    // The kernel reads virtual addresses and overwrites only the attributes.
    let ok = unsafe {
        K32QueryWorkingSetEx(
            GetCurrentProcess(),
            pages.as_mut_ptr(),
            size_of_val(pages) as u32,
        )
    };
    assert_ne!(ok, 0, "{}", std::io::Error::last_os_error());
    pages.iter().filter(|p| p.attributes & 1 != 0).count()
}

pub(super) fn sample(ranges: &[(usize, usize)]) -> (usize, usize) {
    let mut spans: Vec<_> = ranges
        .iter()
        .filter(|(_, n)| *n > 0)
        .map(|&(base, len)| (base / PAGE, (base + len).div_ceil(PAGE)))
        .collect();
    spans.sort_unstable();
    let mut batch = Vec::with_capacity(16384);
    let (mut end, mut valid, mut total) = (0, 0, 0);
    for (a, b) in spans {
        for i in a.max(end)..b {
            batch.push(Page {
                address: i * PAGE,
                attributes: 0,
            });
            total += 1;
            if batch.len() == 16384 {
                valid += count(&mut batch);
                batch.clear();
            }
        }
        end = end.max(b);
    }
    if !batch.is_empty() {
        valid += count(&mut batch);
    }
    (valid, total)
}

const MIB: usize = 1 << 20;

/// A single pass over stable read-only mappings. Keep offsets, never pointers,
/// across requests. The OS remains free to reclaim previously touched pages.
#[derive(Default)]
pub struct AutoPreload {
    offset: usize,
    active: bool,
    started: bool,
    complete: bool,
}

impl AutoPreload {
    fn allowed(&self, available: u64, remaining: usize, reserve: u64) -> bool {
        let hysteresis = if self.active { 0 } else { 512 * MIB as u64 };
        available.saturating_sub(reserve).saturating_sub(hysteresis) >= remaining as u64
    }

    pub(crate) fn advance(&mut self, spans: &[&[u8]]) -> bool {
        let reserve = std::env::var("AIOS_CPU_RESERVE_MIB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(4096)
            .max(4096)
            .saturating_mul(MIB as u64);
        self.advance_with(spans, reserve, || {
            memory_status().map_or(0, |s| s.available)
        })
    }

    fn advance_with(
        &mut self,
        spans: &[&[u8]],
        reserve: u64,
        mut available_bytes: impl FnMut() -> u64,
    ) -> bool {
        if self.complete {
            return true;
        }
        let total = spans.iter().map(|s| s.len()).sum::<usize>();
        let startup = !self.started;
        self.started = true;
        let end = if startup {
            total
        } else {
            total.min(self.offset.saturating_add(4 * MIB))
        };
        let mut skip = self.offset;
        for span in spans {
            if skip >= span.len() {
                skip -= span.len();
                continue;
            }
            let mut bytes = &span[skip..];
            skip = 0;
            while !bytes.is_empty() {
                if self.offset == end {
                    return false;
                }
                let available = available_bytes();
                let allow = self.allowed(available, total - self.offset, reserve);
                if startup && self.offset == 0 || allow != self.active {
                    eprintln!(
                        "preload_policy={} mapped_bytes={total} touched={} available={available} reserve={reserve}",
                        if allow { "warm" } else { "demand" },
                        self.offset
                    );
                }
                self.active = allow;
                if !allow {
                    return false;
                }
                let n = bytes.len().min(64 * MIB).min(end - self.offset);
                let (chunk, rest) = bytes.split_at(n);
                for page in chunk.chunks(PAGE) {
                    std::hint::black_box(page[0]);
                }
                std::hint::black_box(chunk[n - 1]);
                self.offset += n;
                bytes = rest;
            }
        }
        self.complete = true;
        eprintln!("preload_complete bytes={total}");
        true
    }

    pub fn complete(&self) -> bool {
        self.complete
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paused_pass_resumes_at_cursor_and_stops_after_completion() {
        let mut policy = AutoPreload::default();
        let data = vec![1u8; 5 * MIB];
        let spans = [&data[..17], &data[17..]];
        let mut memory = [u64::MAX, 0].into_iter();
        assert!(!policy.advance_with(&spans, 0, || memory.next().unwrap()));
        assert_eq!(policy.offset, 17);
        assert!(!policy.advance_with(&spans, 0, || 0));
        assert_eq!(policy.offset, 17);
        assert!(!policy.advance_with(&spans, 0, || u64::MAX));
        assert_eq!(policy.offset, 17 + 4 * MIB);
        assert!(policy.advance_with(&spans, 0, || u64::MAX));
        assert_eq!(policy.offset, data.len());
        assert!(policy.advance_with(&spans, 0, || panic!("already complete")));
    }

    #[test]
    fn preload_pressure_and_recovery() {
        let mut policy = AutoPreload::default();
        let reserve = 4096 * MIB as u64;
        let need = 128 * MIB;
        let boundary = reserve + need as u64;
        assert!(!policy.allowed(0, need, reserve));
        assert!(!policy.allowed(boundary, need, reserve));
        assert!(policy.allowed(boundary + 512 * MIB as u64, need, reserve));
        policy.active = true;
        assert!(policy.allowed(boundary, need, reserve));
        assert!(!policy.allowed(boundary - 1, need, reserve));
    }
}
