//! Optional, pinned text model on a separate raw UEFI block device.
//! Called on the boot CPU only, before obtaining the final EFI memory map.
use super::*;
use crate::arch::Serial;
use core::fmt::Write;
use sha2::{Digest, Sha256};

const LEN: usize = 2_497_281_120;
const EXTENT: usize = 2_497_708_032;
const HUGE: usize = 2 << 20;
const GROUP: usize = 64 << 20;
const STEP: usize = 16 << 20;
const COUNT: usize = LEN.div_ceil(GROUP);
const EXPECTED: [u8; 32] = [
    0x36, 0x05, 0x80, 0x3b, 0x98, 0x2c, 0xb6, 0x4a, 0xea, 0xd4, 0x4f, 0x6c, 0x1b, 0x2a, 0xe3, 0x6e,
    0x3a, 0xcd, 0xb4, 0x1d, 0x8e, 0x46, 0xc8, 0xa9, 0x4c, 0x65, 0x33, 0xbc, 0x4c, 0x67, 0xe5, 0x97,
];
const BLOCK: Guid = Guid(
    0x964e5b21,
    0x6459,
    0x11d2,
    [0x8e, 0x39, 0x00, 0xa0, 0xc9, 0x69, 0x72, 0x3b],
);
#[repr(C)]
struct Media {
    id: u32,
    removable: u8,
    present: u8,
    partition: u8,
    readonly: u8,
    cache: u8,
    size: u32,
    alignment: u32,
    last: u64,
}
#[repr(C)]
struct BlockIo {
    revision: u64,
    media: *const Media,
    reset: usize,
    read: unsafe extern "efiapi" fn(*mut Self, u32, u64, usize, *mut u8) -> usize,
}
type Locate = unsafe extern "efiapi" fn(
    u32,
    *const Guid,
    *const c_void,
    *mut usize,
    *mut *mut Handle,
) -> usize;
type Allocate = unsafe extern "efiapi" fn(u32, u32, usize, *mut u64) -> usize;
type Release = unsafe extern "efiapi" fn(u64, usize) -> usize;
pub struct Region {
    pub groups: [u64; COUNT],
    pub scratch: u64,
}
pub const PAGES: usize = LEN.div_ceil(HUGE);
pub const SCRATCH_PAGES: usize = 13;
static mut REGION: Option<Region> = None;
pub fn region() -> Option<&'static Region> {
    // Written only before firmware handoff. Immutable afterwards.
    unsafe { (*ptr::addr_of!(REGION)).as_ref() }
}
unsafe fn load(table: *const SystemTable) -> Result<Region, &'static str> {
    // SAFETY: UEFI has supplied a live boot-services table. All protocol
    // and allocation pointers below are consumed before ExitBootServices.
    unsafe {
        let bs = &*(*table).boot_services;
        let locate: Locate = core::mem::transmute(bs.slots_before_locate_protocol[9]);
        let allocate: Allocate = core::mem::transmute(bs.slots_before_get_map[2]);
        let release: Release = core::mem::transmute(bs.slots_before_get_map[3]);
        // FreePool follows AllocatePool immediately after GetMemoryMap.
        let free_pool: unsafe extern "efiapi" fn(*mut c_void) -> usize =
            core::mem::transmute(bs.slots_before_handle_protocol[1]);
        let mut handles = ptr::null_mut();
        let mut count = 0;
        if locate(2, &BLOCK, ptr::null(), &mut count, &mut handles) != 0 || handles.is_null() {
            return Err("block-enumeration");
        }
        if count > 512 {
            free_pool(handles.cast());
            return Err("block-enumeration");
        }
        let mut device: *mut BlockIo = ptr::null_mut();
        for &h in core::slice::from_raw_parts(handles, count) {
            let Ok(io) = protocol::<BlockIo>(bs.handle_protocol, h, &BLOCK) else {
                continue;
            };
            if (*io).media.is_null() {
                continue;
            }
            let m = &*(*io).media;
            if m.present != 0
                && m.partition == 0
                && m.size == 512
                && m.last == EXTENT as u64 / 512 - 1
                && m.alignment <= HUGE as u32
            {
                if !device.is_null() {
                    free_pool(handles.cast());
                    return Err("ambiguous-disk");
                }
                device = io;
            }
        }
        free_pool(handles.cast());
        if device.is_null() {
            return Err("missing-disk");
        }
        let media = (*(*device).media).id;
        let _ = writeln!(Serial, "AIOS QWEN DISK found bytes={EXTENT}");
        let reserve = |bytes: usize| -> Result<u64, &'static str> {
            // AllocateMaxAddress, EfiLoaderData, keep below the 4 GiB identity limit.
            let mut base = 0xffff_ffffu64;
            let total = bytes + HUGE;
            if allocate(1, 2, total / 4096, &mut base) != 0 {
                return Err("insufficient-memory");
            }
            let p = base.next_multiple_of(HUGE as u64);
            let prefix = (p - base) as usize;
            let suffix = HUGE - prefix;
            if prefix > 0 {
                release(base, prefix / 4096);
            }
            if suffix > 0 {
                release(p + bytes as u64, suffix / 4096);
            }
            Ok(p)
        };
        let mut region = Region {
            groups: [0; COUNT],
            scratch: reserve(SCRATCH_PAGES * HUGE)?,
        };
        ptr::write_bytes(region.scratch as *mut u8, 0, SCRATCH_PAGES * HUGE);
        let loaded = (|| -> Result<(), &'static str> {
            let mut sha = Sha256::new();
            for i in 0..COUNT {
                let start = i * GROUP;
                let size = GROUP.min(EXTENT - start);
                let cap = size.next_multiple_of(HUGE);
                let p = reserve(cap)?;
                region.groups[i] = p;
                for at in (0..size).step_by(STEP) {
                    let chunk = STEP.min(size - at);
                    if ((*device).read)(
                        device,
                        media,
                        ((start + at) / 512) as u64,
                        chunk,
                        (p as *mut u8).add(at),
                    ) != 0
                    {
                        return Err("read");
                    }
                }
                let useful = size.min(LEN - start);
                let data = core::slice::from_raw_parts(p as *const u8, useful);
                if i == 0 && &data[..4] != b"GGUF" {
                    return Err("bad-header");
                }
                sha.update(data);
                if useful < cap {
                    ptr::write_bytes((p as *mut u8).add(useful), 0, cap - useful);
                }
                if i % 8 == 0 {
                    let _ = writeln!(Serial, "AIOS QWEN LOADING group={}/{}", i + 1, COUNT);
                }
            }
            if sha.finalize()[..] != EXPECTED {
                return Err("digest");
            }
            Ok(())
        })();
        if let Err(reason) = loaded {
            // A partial load must not starve the fallback desktop of RAM.
            for (i, &p) in region.groups.iter().enumerate() {
                if p == 0 {
                    break;
                }
                let cap = GROUP.min(EXTENT - i * GROUP).next_multiple_of(HUGE);
                release(p, cap / 4096);
            }
            release(region.scratch, SCRATCH_PAGES * HUGE / 4096);
            return Err(reason);
        }
        Ok(region)
    }
}
pub unsafe fn prepare(table: *const SystemTable) {
    match unsafe { load(table) } {
        Ok(r) => {
            unsafe {
                ptr::addr_of_mut!(REGION).write(Some(r));
            }
            let _ = writeln!(Serial, "AIOS QWEN SHA256 PASS bytes={LEN} pages={PAGES}");
        }
        Err(e) => {
            let _ = writeln!(Serial, "AIOS QWEN unavailable reason={e}");
        }
    }
}
