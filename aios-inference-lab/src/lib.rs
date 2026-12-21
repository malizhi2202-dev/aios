//! Common host for the lab binaries. Only native CPU and optional D3D12 backends.
#[path = "core.rs"]
mod shared;
pub mod arch;
pub mod mixed;
pub mod precision;
pub use shared::*;
pub mod host;

pub fn run_qwen4(args: Vec<String>) {
    assert!(
        matches!(std::env::var("AIOS_Q4_GPU_HEAD").as_deref(), Err(_) | Ok("0" | "off")),
        "Legacy GPU head is not part of this engine"
    );
    host::qwen4::run(args);
}
