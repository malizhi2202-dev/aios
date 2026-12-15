//! Read-only fields for the trusted desktop. No firmware pointers cross the ABI.
pub const READ: u64 = 77;
pub const RAM_BYTES: u64 = 0;
pub const NIC_COUNT: u64 = 1;
pub const FIRST_NIC: u64 = 2;
pub const AUDIO_COUNT: u64 = 3;
pub const USB_COUNT: u64 = 4;
pub const DISK_COUNT: u64 = 5;
pub const BOOT_BYTES: u64 = 6;
pub const DATA_BYTES: u64 = 7;
pub const MODEL_BYTES: u64 = 8;
pub const ABSOLUTE_MOUSE: u64 = 9;
pub const SECURE_BOOT: u64 = 10;
pub const SCREEN: u64 = 11;
