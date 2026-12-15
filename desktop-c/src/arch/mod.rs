#[cfg(target_arch = "x86_64")]
mod x86_64;
#[cfg(target_arch = "x86_64")]
pub mod ring;
#[cfg(all(target_arch = "x86_64", feature = "guest-qwen"))]
pub mod smp;
#[cfg(feature="guest-qwen")]
pub mod inventory;
#[cfg(all(target_arch = "x86_64", feature = "m33-audio-probe"))]
mod pci_audio;
#[cfg(feature="ata-probe")]
pub mod ata;

#[cfg(target_arch = "x86_64")]
pub use x86_64::*;

#[cfg(not(target_arch = "x86_64"))]
compile_error!("Only x86_64 UEFI boot is implemented; aarch64 is a future port.");
