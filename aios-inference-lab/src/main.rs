//! Compatibility entry point for the existing 35B benchmark scripts.
fn main() {
    aios_inference_lab::run_qwen4(std::env::args().collect());
}
