// Fetch the 16 independent PLE rows using the existing CPU pool. Preserve head
// order at the join. Report I/O errors only on the caller after all tasks finish.
use super::{File, FileExt, Instant, Pool, TableTiming, q8};
use std::sync::{
    OnceLock,
    atomic::{AtomicUsize, Ordering},
};

pub(super) fn enabled() -> bool {
    static PARALLEL: OnceLock<bool> = OnceLock::new();
    *PARALLEL.get_or_init(
        || match std::env::var("AIOS_LAB_Q8_PLE_PARALLEL").as_deref() {
            Ok("1") => true,
            Ok("0") | Err(_) => false,
            _ => panic!("AIOS_LAB_Q8_PLE_PARALLEL expects 0 or 1"),
        },
    )
}

fn read_row(file: &File, mut offset: u64) -> std::io::Result<[u8; 256]> {
    let mut bytes = [0; 256];
    let mut dst = &mut bytes[..];
    while !dst.is_empty() {
        let n = file.seek_read(dst, offset)?;
        if n == 0 {
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(bytes)
}

pub(super) fn gather(
    pool: &mut Pool,
    rows: [(&File, u64); 16],
    mut timing: Option<&mut TableTiming>,
) -> Vec<f32> {
    let slots = [const { OnceLock::new() }; 16];
    let next = AtomicUsize::new(0);
    let profile = timing.is_some();
    let workers = pool.dispatch_threads(1).min(8);
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| eprintln!("ple_parallel=1 workers={workers} heads=16"));
    pool.scope(workers, |_, _| {
        loop {
            let h = next.fetch_add(1, Ordering::Relaxed);
            if h >= rows.len() {
                break;
            }
            let (file, pos) = rows[h];
            let start = profile.then(Instant::now);
            let bytes = read_row(file, pos);
            let ns = start.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let _ = slots[h].set((bytes, ns));
        }
    });
    let mut result = Vec::with_capacity(2048);
    for slot in slots {
        let (bytes, ns) = slot.into_inner().expect("missing PLE head");
        if let Some(t) = timing.as_deref_mut() {
            t.record(false, ns);
        }
        result.extend(
            bytes
                .expect("PLE row read failed")
                .chunks_exact(2)
                .map(q8::bf),
        );
    }
    result
}

#[test]
fn shuffled_and_duplicate_ple_rows_preserve_order() {
    let path = std::env::current_exe().unwrap();
    let file = File::open(path).unwrap();
    let rows = std::array::from_fn(|i| (&file, (i * 7 % 13 * 257) as u64));
    let mut gold = Vec::new();
    for (f, pos) in rows {
        let mut bytes = [0; 256];
        super::read_at(f, pos, &mut bytes);
        gold.extend(bytes.chunks_exact(2).map(q8::bf).map(f32::to_bits));
    }
    for n in [1, 2, 8] {
        let mut pool = Pool::new(n).unwrap();
        let mut timing = TableTiming::default();
        let got = gather(&mut pool, rows, Some(&mut timing));
        assert_eq!(timing.reads, 16);
        assert_eq!(timing.mapped, 0);
        assert_eq!(got.into_iter().map(f32::to_bits).collect::<Vec<_>>(), gold);
    }
    assert_eq!(
        read_row(&file, file.metadata().unwrap().len() - 3)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );
}
