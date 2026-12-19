//! Thin CLI for the shared CPU host backend.
fn main() {
    aios_inference::host::qwen4::run(std::env::args().collect());
}
