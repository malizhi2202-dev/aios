//! Standalone Windows host. Only the AIOS CPU and optional native D3D12 backends.
#[path = "core.rs"]
mod shared;
pub mod arch;
pub mod mixed;
pub mod precision;
pub use shared::*;
pub mod host;

fn main() {
    assert!(matches!(std::env::var("AIOS_Q4_GPU_HEAD").as_deref(), Err(_) | Ok("0" | "off")),
        "Legacy GPU head is not part of this engine");
    host::qwen4::run(std::env::args().collect());
}
