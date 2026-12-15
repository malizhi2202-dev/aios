#[path = "../../desktop-c/src/uefi/qwen.rs"]
pub mod qwen;
use crate::display::{BootDisplayInfo, GopModeDescriptor, GopModeInformation, decode_gop};
use core::ffi::c_void;
use core::ptr;

pub type Handle = *mut c_void;
type Status = usize;
const INVALID_PARAMETER: Status = (1 << (usize::BITS - 1)) | 2;
const NOT_FOUND: Status = (1 << (usize::BITS - 1)) | 14;
const CONVENTIONAL_MEMORY: u32 = 7;

#[repr(C)]
struct Header {
    signature: u64,
    revision: u32,
    size: u32,
    crc: u32,
    reserved: u32,
}

#[repr(C)]
pub struct SystemTable {
    header: Header,
    vendor: *const u16,
    firmware_revision: u32,
    console_handles_and_interfaces: [usize; 6],
    runtime_services: usize,
    boot_services: *const BootServices,
}

type GetMemoryMap =
    unsafe extern "efiapi" fn(*mut usize, *mut u8, *mut usize, *mut usize, *mut u32) -> Status;
type ExitBootServices = unsafe extern "efiapi" fn(Handle, usize) -> Status;
type LocateProtocol =
    unsafe extern "efiapi" fn(*const Guid, *mut c_void, *mut *mut c_void) -> Status;

// Ordered exactly as EFI_BOOT_SERVICES through ExitBootServices.
// Unused function-pointer slots intentionally remain opaque.
#[repr(C)]
struct BootServices {
    header: Header,
    slots_before_get_map: [usize; 4],
    get_memory_map: GetMemoryMap,
    slots_before_handle_protocol: [usize; 11],
    handle_protocol: HandleProtocol,
    slots_before_exit: [usize; 9],
    exit_boot_services: ExitBootServices,
    // EFI_BOOT_SERVICES function slots 27..=36 precede LocateProtocol at slot 37.
    slots_before_locate_protocol: [usize; 10],
    locate_protocol: LocateProtocol,
}

#[repr(C)]
struct GraphicsOutputProtocol {
    query_mode: usize,
    set_mode: usize,
    blt: usize,
    mode: *mut GraphicsOutputMode,
}

#[repr(C)]
struct GraphicsOutputMode {
    max_mode: u32,
    mode: u32,
    info: *const GopModeInformation,
    size_of_info: usize,
    framebuffer_base: u64,
    framebuffer_size: usize,
}

const _: () = {
    assert!(
        core::mem::offset_of!(BootServices, get_memory_map)
            == core::mem::size_of::<Header>() + 4 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(BootServices, handle_protocol)
            == core::mem::size_of::<Header>() + 16 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(BootServices, exit_boot_services)
            == core::mem::size_of::<Header>() + 26 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(BootServices, locate_protocol)
            == core::mem::size_of::<Header>() + 37 * core::mem::size_of::<usize>()
    );
    assert!(
        core::mem::offset_of!(GraphicsOutputProtocol, mode) == 3 * core::mem::size_of::<usize>()
    );
    assert!(core::mem::offset_of!(GraphicsOutputMode, info) == 8);
    assert!(core::mem::offset_of!(GraphicsOutputMode, framebuffer_base) == 24);
    assert!(core::mem::size_of::<GraphicsOutputMode>() == 40);
    assert!(core::mem::size_of::<GopModeInformation>() == 36);
};

#[repr(C, align(16))]
struct Buffer([u8; 128 * 1024]);
static mut BUFFER: Buffer = Buffer([0; 128 * 1024]);

pub struct Handoff {
    pub display: Option<BootDisplayInfo>,
}
/// # Safety
/// Only called once from the UEFI image entry point with genuine firmware pointers.
pub unsafe fn handoff(image: Handle, table: *const SystemTable) -> Result<Handoff, Status> {
    if table.is_null() || image.is_null() {
        return Err(INVALID_PARAMETER);
    }
    // SAFETY: required by the caller contract. Copy pointers before exit.
    let services = unsafe { (*table).boot_services };
    if services.is_null() {
        return Err(INVALID_PARAMETER);
    }
    let (get, exit) = unsafe { ((*services).get_memory_map, (*services).exit_boot_services) };
    let display = unsafe { locate_gop(services)? };
    let bytes = (&raw mut BUFFER).cast::<u8>();
    for _ in 0..4 {
        let (mut used, mut key, mut stride, mut version) = (128 * 1024, 0, 0, 0);
        // SAFETY: raw aligned buffer is private to this boot CPU; pointer arguments are live.
        let status = unsafe { get(&mut used, bytes, &mut key, &mut stride, &mut version) };
        if status != 0 {
            return Err(status);
        }
        if stride < 40 || used == 0 || used > 128 * 1024 || used % stride != 0 || version != 1 {
            return Err(INVALID_PARAMETER);
        }
        let status = unsafe { exit(image, key) };
        match status {
            0 => return Ok(Handoff { display }),
            INVALID_PARAMETER => continue, // Fresh map, then retry; no other firmware calls.
            code => return Err(code),
        }
    }
    Err(INVALID_PARAMETER)
}

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);
const GRAPHICS_OUTPUT: Guid = Guid(
    0x9042a9de,
    0x23dc,
    0x4a38,
    [0x96, 0xfb, 0x7a, 0xde, 0xd0, 0x80, 0x51, 0x6a],
);

unsafe fn locate_gop(services: *const BootServices) -> Result<Option<BootDisplayInfo>, Status> {
    let mut interface = ptr::null_mut();
    // SAFETY: the caller has a live UEFI Boot Services table and this GUID is static.
    let status =
        unsafe { ((*services).locate_protocol)(&GRAPHICS_OUTPUT, ptr::null_mut(), &mut interface) };
    if status == NOT_FOUND {
        return Ok(None);
    }
    if status != 0 {
        return Err(status);
    }
    if interface.is_null() {
        return Err(INVALID_PARAMETER);
    }

    // SAFETY: LocateProtocol returned a live GOP protocol interface.
    let protocol = unsafe { &*interface.cast::<GraphicsOutputProtocol>() };
    if protocol.mode.is_null() {
        return decode_gop(true, None).map_err(|_| INVALID_PARAMETER);
    }
    // SAFETY: the GOP protocol owns its current mode descriptor until ExitBootServices.
    let mode = unsafe { &*protocol.mode };
    let info =
        if mode.info.is_null() || mode.size_of_info < core::mem::size_of::<GopModeInformation>() {
            None
        } else {
            // SAFETY: the descriptor reports at least the structure size and firmware owns the pointer.
            Some(unsafe { ptr::read_unaligned(mode.info) })
        };
    let framebuffer_size = u64::try_from(mode.framebuffer_size).map_err(|_| INVALID_PARAMETER)?;
    let descriptor = GopModeDescriptor {
        info,
        info_size: mode.size_of_info,
        framebuffer_base: mode.framebuffer_base,
        framebuffer_size,
    };
    decode_gop(true, Some(descriptor)).map_err(|_| INVALID_PARAMETER)
}

type HandleProtocol = unsafe extern "efiapi" fn(Handle, *const Guid, *mut *mut c_void) -> Status;
unsafe fn protocol<T>(
    lookup: HandleProtocol,
    handle: Handle,
    guid: &Guid,
) -> Result<*mut T, Status> {
    if handle.is_null() {
        return Err(INVALID_PARAMETER);
    }
    let mut found = ptr::null_mut();
    let status = unsafe { lookup(handle, guid, &mut found) };
    if status != 0 {
        return Err(status);
    }
    if found.is_null() {
        return Err(INVALID_PARAMETER);
    }
    Ok(found.cast())
}
pub unsafe fn terminal_clock(table: *const SystemTable) -> u64 {
    // EFI_BOOT_SERVICES.Stall occupies slot 28, after GetNextMonotonicCount.
    let stall: unsafe extern "efiapi" fn(usize) -> usize =
        unsafe { core::mem::transmute((*(*table).boot_services).slots_before_locate_protocol[1]) };
    let start = unsafe { core::arch::x86_64::_rdtsc() };
    assert_eq!(unsafe { stall(50000) }, 0);
    (unsafe { core::arch::x86_64::_rdtsc() } - start) / 50000
}
