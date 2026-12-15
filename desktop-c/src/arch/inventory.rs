//! Boot-time inventory of PCI controllers, not link/IP configuration.
use aios::guest_info::*;
use core::{
    arch::asm,
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

static RAM: AtomicU64 = AtomicU64::new(0);
static NETWORK: AtomicU64 = AtomicU64::new(0);
static FIRST: AtomicU64 = AtomicU64::new(0);
static AUDIO: AtomicU64 = AtomicU64::new(0);
static USB: AtomicU64 = AtomicU64::new(0);

// Called only on the boot CPU, before interrupts or other PCI users start.
fn config(address: u32) -> u32 {
    let value;
    unsafe {
        asm!("out dx, eax", in("dx") 0xcf8u16, in("eax") address, options(nostack, preserves_flags));
        asm!("in eax, dx", in("dx") 0xcfcu16, out("eax") value, options(nostack, preserves_flags));
    }
    value
}

pub fn initialize(ram: u64) {
    let (mut net, mut first, mut audio, mut usb) = (0, 0, 0, 0);
    for slot in 0..(256 * 32) {
        let base = 0x8000_0000 | slot << 11;
        let id = config(base);
        if id & 0xffff == 0xffff {
            continue;
        }
        let functions = if config(base | 12) & (1 << 23) != 0 { 8 } else { 1 };
        for f in 0..functions {
            let addr = base | (f << 8);
            let id = if f == 0 { id } else { config(addr) };
            if id & 0xffff == 0xffff {
                continue;
            }
            match config(addr | 8) >> 16 {
                0x0200..=0x02ff => {
                    if net == 0 {
                        first = u64::from(id);
                    }
                    net += 1;
                }
                0x0401 | 0x0403 => audio += 1,
                0x0c03 => usb += 1,
                _ => {}
            }
        }
    }
    RAM.store(ram, Relaxed);
    NETWORK.store(net, Relaxed);
    FIRST.store(first, Relaxed);
    AUDIO.store(audio, Relaxed);
    USB.store(usb, Relaxed);
    let _ = writeln!(
        super::Serial,
        "AIOS INVENTORY ram={ram} nic={net} audio={audio} usb={usb}"
    );
    if let Some(r) = crate::uefi::qwen::region() {
        let _ = writeln!(
            super::Serial,
            "AIOS INVENTORY disks={} boot={} data={} secure={:?}",
            r.disks,
            r.boot_bytes,
            r.data_bytes,
            r.secure_boot
        );
    }
}

pub fn field(id: u64) -> Option<u64> {
    let region = crate::uefi::qwen::region();
    Some(match id {
        RAM_BYTES => RAM.load(Relaxed),
        NIC_COUNT => NETWORK.load(Relaxed),
        FIRST_NIC => FIRST.load(Relaxed),
        AUDIO_COUNT => AUDIO.load(Relaxed),
        USB_COUNT => USB.load(Relaxed),
        DISK_COUNT => region?.disks,
        BOOT_BYTES => region?.boot_bytes,
        DATA_BYTES => region?.data_bytes,
        MODEL_BYTES if region.is_some() => crate::uefi::qwen::MODEL_BYTES,
        SECURE_BOOT => u64::from(region?.secure_boot?),
        _ => return None,
    })
}
