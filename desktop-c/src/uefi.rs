#[cfg(feature="guest-qwen")]
pub mod qwen;
use core::ffi::c_void;
use core::ptr;
use aios::display::{decode_gop, BootDisplayInfo, GopModeDescriptor, GopModeInformation};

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
#[cfg(feature = "m33-workbench")]
type LocateProtocol = unsafe extern "efiapi" fn(*const Guid, *mut c_void, *mut *mut c_void) -> Status;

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
    #[cfg(feature = "m33-workbench")]
    slots_before_locate_protocol: [usize; 10],
    #[cfg(feature = "m33-workbench")]
    locate_protocol: LocateProtocol,
}

#[cfg(feature = "m33-workbench")]
#[repr(C)]
struct GraphicsOutputProtocol {
    query_mode: usize,
    set_mode: usize,
    blt: usize,
    mode: *mut GraphicsOutputMode,
}

#[cfg(feature = "m33-workbench")]
#[repr(C)]
struct GraphicsOutputMode {
    max_mode: u32,
    mode: u32,
    info: *const GopModeInformation,
    size_of_info: usize,
    framebuffer_base: u64,
    framebuffer_size: usize,
}

#[cfg(feature = "m33-workbench")]
const _: () = {
    assert!(core::mem::offset_of!(BootServices, get_memory_map) == core::mem::size_of::<Header>() + 4 * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(BootServices, handle_protocol) == core::mem::size_of::<Header>() + 16 * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(BootServices, exit_boot_services) == core::mem::size_of::<Header>() + 26 * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(BootServices, locate_protocol) == core::mem::size_of::<Header>() + 37 * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(GraphicsOutputProtocol, mode) == 3 * core::mem::size_of::<usize>());
    assert!(core::mem::offset_of!(GraphicsOutputMode, info) == 8);
    assert!(core::mem::offset_of!(GraphicsOutputMode, framebuffer_base) == 24);
    assert!(core::mem::size_of::<GraphicsOutputMode>() == 40);
    assert!(core::mem::size_of::<GopModeInformation>() == 36);
};

#[repr(C, align(16))]
struct Buffer([u8; 128 * 1024]);
static mut BUFFER: Buffer = Buffer([0; 128 * 1024]);

pub struct Map {
    bytes: *const u8,
    used: usize,
    stride: usize,
}

pub struct Handoff {
    pub map: Map,
    pub display: Option<BootDisplayInfo>,
}

impl Map {
    /// Firmware-described RAM, including loader, boot services and ACPI pages.
    /// Do not count reserved holes or MMIO as memory, or claim this is free RAM.
    #[cfg(feature="guest-qwen")]
    pub fn ram_bytes(&self) -> u64 {
        (0..self.used).step_by(self.stride).map(|offset| unsafe {
            // Same validated descriptor layout as conventional() below.
            let p = self.bytes.add(offset);
            match ptr::read_unaligned(p.cast::<u32>()) {
                1..=7 | 9 | 10 => ptr::read_unaligned(p.add(24).cast::<u64>()).saturating_mul(4096),
                _ => 0,
            }
        }).fold(0, u64::saturating_add)
    }

    pub fn conventional(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        (0..self.used).step_by(self.stride).filter_map(|offset| {
            // SAFETY: handoff validated the used size, stride and descriptor prefix.
            unsafe {
                let p = self.bytes.add(offset);
                let kind = ptr::read_unaligned(p.cast::<u32>());
                (kind == CONVENTIONAL_MEMORY).then(|| {
                    (ptr::read_unaligned(p.add(8).cast::<u64>()),
                     ptr::read_unaligned(p.add(24).cast::<u64>()))
                })
            }
        })
    }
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
    #[cfg(feature = "m33-workbench")]
    let display = unsafe { locate_gop(services)? };
    #[cfg(not(feature = "m33-workbench"))]
    let display = None;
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
            0 => return Ok(Handoff { map: Map { bytes, used, stride }, display }),
            INVALID_PARAMETER => continue, // Fresh map, then retry; no other firmware calls.
            code => return Err(code),
        }
    }
    Err(INVALID_PARAMETER)
}

#[repr(C)]
struct Guid(u32,u16,u16,[u8;8]);
#[cfg(feature = "m33-workbench")]
const GRAPHICS_OUTPUT: Guid = Guid(0x9042a9de,0x23dc,0x4a38,[0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a]);

#[cfg(feature = "m33-workbench")]
unsafe fn locate_gop(services: *const BootServices) -> Result<Option<BootDisplayInfo>, Status> {
    let mut interface = ptr::null_mut();
    // SAFETY: the caller has a live UEFI Boot Services table and this GUID is static.
    let status = unsafe { ((*services).locate_protocol)(&GRAPHICS_OUTPUT, ptr::null_mut(), &mut interface) };
    if status == NOT_FOUND { return Ok(None); }
    if status != 0 { return Err(status); }
    if interface.is_null() { return Err(INVALID_PARAMETER); }

    // SAFETY: LocateProtocol returned a live GOP protocol interface.
    let protocol = unsafe { &*interface.cast::<GraphicsOutputProtocol>() };
    if protocol.mode.is_null() {
        return decode_gop(true, None).map_err(|_| INVALID_PARAMETER);
    }
    // SAFETY: the GOP protocol owns its current mode descriptor until ExitBootServices.
    let mode = unsafe { &*protocol.mode };
    let info = if mode.info.is_null() || mode.size_of_info < core::mem::size_of::<GopModeInformation>() {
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

const LOADED_IMAGE: Guid=Guid(0x5b1b31a1,0x9562,0x11d2,[0x8e,0x3f,0x00,0xa0,0xc9,0x69,0x72,0x3b]);
const SIMPLE_FS: Guid=Guid(0x964e5b22,0x6459,0x11d2,[0x8e,0x39,0x00,0xa0,0xc9,0x69,0x72,0x3b]);
type HandleProtocol=unsafe extern "efiapi" fn(Handle,*const Guid,*mut *mut c_void)->Status;
#[repr(C)]
struct ImagePrefix { revision:u32, parent:Handle, system_table:*const SystemTable, device:Handle }
#[repr(C)]
struct Volume {
    revision:u64,
    open_volume:unsafe extern "efiapi" fn(*mut Self,*mut *mut File)->Status,
}
#[repr(C)]
struct File {
    revision:u64,
    open:unsafe extern "efiapi" fn(*mut Self,*mut *mut File,*const u16,u64,u64)->Status,
    close:unsafe extern "efiapi" fn(*mut Self)->Status,
    delete:usize,
    read:unsafe extern "efiapi" fn(*mut Self,*mut usize,*mut u8)->Status,
}
const PATH:[u16;14]=[92,65,73,79,83,82,79,79,84,46,66,73,78,0];
const SIZE_LIMIT:usize=aios::boot_bundle::MAX_FILE;
static mut ROOT_BUFFER:core::mem::MaybeUninit<[u8;SIZE_LIMIT+1]>=core::mem::MaybeUninit::uninit();

unsafe fn protocol<T>(lookup:HandleProtocol,handle:Handle,guid:&Guid)->Result<*mut T,Status>{
    if handle.is_null(){return Err(INVALID_PARAMETER);}
    let mut found=ptr::null_mut();
    let status=unsafe{lookup(handle,guid,&mut found)};
    if status!=0 {return Err(status);}
    if found.is_null(){return Err(INVALID_PARAMETER);}
    Ok(found.cast())
}

/// Read only from the same virtual boot volume as this EFI image. Called once,
/// before ExitBootServices and before publishing any borrow of ROOT_BUFFER.
pub unsafe fn read_boot_bundle(image:Handle,table:*const SystemTable)->Result<&'static [u8],Status>{
    if table.is_null(){return Err(INVALID_PARAMETER);}
    let services=unsafe{(*table).boot_services};
    if services.is_null(){return Err(INVALID_PARAMETER);}
    let lookup=unsafe{(*services).handle_protocol};
    let loaded=unsafe{protocol::<ImagePrefix>(lookup,image,&LOADED_IMAGE)}?;
    let volume=unsafe{protocol::<Volume>(lookup,(*loaded).device,&SIMPLE_FS)}?;
    let mut root=ptr::null_mut();
    let status=unsafe{((*volume).open_volume)(volume,&mut root)};
    if status!=0 {return Err(status);}
    if root.is_null(){return Err(INVALID_PARAMETER);}
    let mut file=ptr::null_mut();
    let status=unsafe{((*root).open)(root,&mut file,PATH.as_ptr(),1,0)};
    let root_closed=unsafe{((*root).close)(root)};
    if status!=0 {return Err(status);}
    if file.is_null(){return Err(INVALID_PARAMETER);}
    let buffer=(&raw mut ROOT_BUFFER).cast::<u8>();
    let result=(||{
        if root_closed!=0 {return Err(root_closed);}
        let mut used=0;
        while used<=SIZE_LIMIT {
            let capacity=SIZE_LIMIT+1-used;
            let mut amount=capacity;
            let status=unsafe{((*file).read)(file,&mut amount,buffer.add(used))};
            if status!=0 {return Err(status);}
            if amount>capacity {return Err(INVALID_PARAMETER);}
            if amount==0 {return Ok(used);}
            used+=amount;
        }
        Err(INVALID_PARAMETER)
    })();
    let close_status=unsafe{((*file).close)(file)};
    let used=result?;
    if close_status!=0 {return Err(close_status);}
    Ok(unsafe{core::slice::from_raw_parts(buffer.cast_const(),used)})
}
