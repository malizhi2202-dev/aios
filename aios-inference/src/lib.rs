#![cfg_attr(not(feature = "host"), no_std)]
#[path = "core.rs"]
mod shared;
pub mod arch;
pub mod mixed;
pub mod precision;
pub use shared::*;
#[cfg(all(windows, feature = "host"))]
pub mod host;
