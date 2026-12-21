pub mod adaptive;
pub mod aios_fmt;
pub mod generic;
mod generic_guide;
pub mod kvcache;
// Native file parser only. No ONNX Runtime or third-party execution provider.
pub mod onnx;
#[allow(dead_code)]
mod cpu;
pub mod gguf;
pub mod guide;
mod mapping;
pub mod q8;
pub mod q8_packed;
pub mod qwen4;
pub mod reuse;
pub mod safetensors;
pub mod scheduler;
#[allow(dead_code)]
mod transposed;
mod working_set;
pub use crate::precision::Precision;
pub use cpu::Pool;
pub use mapping::Model;
pub use transposed::reset_stats as reset_tile_stats;
pub use working_set::AutoPreload;
