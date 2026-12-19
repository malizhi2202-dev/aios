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
