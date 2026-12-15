#[path = "../user/qwen/mod.rs"]
mod qwen;
fn main() {
    let data = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut storage = vec![0u64; 48 * 1024 * 1024 / 8];
    let e = unsafe { &mut *storage.as_mut_ptr().cast::<qwen::Engine>() };
    for text in std::env::args().skip(2) {
        let t = std::time::Instant::now();
        let n = e.respond(
            &data,
            text.as_bytes(),
            10,
            |_, _| true,
            |id, bytes| eprintln!("{id} {:?} {}", t.elapsed(), String::from_utf8_lossy(bytes)),
        );
        println!("tokens={n} time={:?}", t.elapsed());
    }
}
