#![no_std]
#![no_main]
#![deny(unsafe_op_in_unsafe_fn)]

mod arch;
mod uefi;

use aios::memory::{Frames, PAGE};
use core::{fmt::Write, panic::PanicInfo, ptr};

#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(image: uefi::Handle, table: *const uefi::SystemTable) -> usize {
    let mut serial = arch::Serial::initialize();
    let _ = writeln!(serial, "AIOS EFI ENTRY");
    // SAFETY: UEFI calls this entry with a valid image handle and system table.
    let bytes = match unsafe { uefi::read_boot_bundle(image, table) } {
        Ok(b) => b,
        Err(status) => {
            let _ = writeln!(serial, "AIOS SELFTEST FAIL ROOT READ {status:#x}");
            arch::halt();
        }
    };
    let bundle = match aios::boot_bundle::unpack(bytes) {
        Ok(b) => b,
        Err(err) => {
            let _ = writeln!(serial, "AIOS SELFTEST FAIL ROOT BUNDLE {err:?}");
            arch::halt();
        }
    };
    // No filesystem buffers/handles are accessed through firmware after handoff.
    let _ = writeln!(serial, "AIOS BOOT ROOT VERIFIED bytes={} entries=4", bytes.len());
    #[cfg(feature="guest-qwen")]
    unsafe {uefi::qwen::prepare(table);}
    let handoff = match unsafe { uefi::handoff(image, table) } {
        Ok(handoff) => handoff,
        Err(status) => {
            let _ = writeln!(serial, "AIOS SELFTEST FAIL EFI status {status:#x}");
            arch::halt();
        }
    };
    let display = handoff.display;
    #[cfg(feature="m33-workbench")]
    match display {
        Some(info) => {
            let _ = writeln!(serial, "AIOS M33 GOP READY base={:#x} size={} mode={}x{} stride={} format={}",
                info.base, info.size, info.width, info.height, info.stride, info.format);
        }
        None => {
            let _ = writeln!(serial, "AIOS M33 GOP UNAVAILABLE");
            arch::halt();
        }
    }
    let map = handoff.map;
    arch::disable_interrupts();
    #[cfg(feature="guest-qwen")]
    arch::inventory::initialize(map.ram_bytes());
    let _ = writeln!(serial, "AIOS EXIT_BOOT_SERVICES OK");
    #[cfg(all(feature="ata-probe",not(feature="package-store-test")))]
    arch::ata::boot_selftest();
    #[cfg(all(feature="ata-journal-test", not(any(feature="ata-workspace-test",feature="file-workspace-test"))))]
    arch::ata::journal_selftest();
    #[cfg(all(feature="ata-workspace-test", not(feature="approval-recovery-test")))]
    arch::ata::workspace_mount();
    #[cfg(all(feature="file-workspace-test", not(feature="approval-recovery-test")))]
    arch::ata::file_mount();
    #[cfg(feature="approval-recovery-test")]
    arch::ata::file_mount();
    let mut frames = Frames::<128>::new();
    for (start, pages) in map.conventional() {
        // Kernel bootstrap frames must be identity mapped below 4 GiB.
        if start >= 1<<32 {continue;}
        let pages=pages.min(((1<<32)-start)/PAGE);
        frames.add(start, pages).expect("invalid or excessive physical ranges");
    }
    let available = frames.available();
    let a = frames.take().expect("first frame");
    let b = frames.take().expect("second frame");
    assert!(a != b && a % PAGE == 0 && b % PAGE == 0 && a > 0);
    assert_eq!(frames.available(), available - 2);
    // SAFETY: selected disjoint conventional frames come from the UEFI memory map.
    // This M0 guest uses the initial identity mapping until it owns page tables.
    unsafe {
        let a = ptr::without_provenance_mut::<u64>(a as usize);
        let b = ptr::without_provenance_mut::<u64>(b as usize);
        a.write_volatile(0x4149_4f53_0000_0001);
        b.write_volatile(0x4149_4f53_0000_0002);
        assert_eq!(a.read_volatile(), 0x4149_4f53_0000_0001);
        assert_eq!(b.read_volatile(), 0x4149_4f53_0000_0002);
        a.write_volatile(0);
        b.write_volatile(0);
    }
    let _ = writeln!(serial, "AIOS FRAMES OK free_before={available} a={a:#x} b={b:#x}");
    let _ = writeln!(serial, "AIOS M0 MEMORY PASS");
    arch::ring::run(frames,bundle,display)
}

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    let _ = writeln!(arch::Serial, "AIOS SELFTEST FAIL {info}");
    arch::halt()
}
