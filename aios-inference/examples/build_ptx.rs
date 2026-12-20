//! Regenerate the optional Windows NVIDIA kernels. Takes an absolute path to NVRTC.
#[cfg(not(windows))]
fn main() {
    panic!("Windows NVRTC required")
}
#[cfg(windows)]
fn main() {
    use std::{
        ffi::{CString, c_void},
        os::windows::ffi::OsStrExt,
        path::Path,
    };
    type Ptr = *mut c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(file: *const u16, handle: Ptr, flags: u32) -> Ptr;
        fn GetProcAddress(module: Ptr, name: *const u8) -> Ptr;
    }
    let path = std::env::args_os().nth(1).unwrap();
    assert!(Path::new(&path).is_absolute());
    let wide: Vec<u16> = path.encode_wide().chain([0]).collect();
    let dll = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), 0x1100) };
    assert!(!dll.is_null());
    macro_rules! get {($name:ident, $($arg:ty),*)=>{{
        let p=unsafe{GetProcAddress(dll,concat!(stringify!($name),"\0").as_ptr())};
        assert!(!p.is_null());
        unsafe{std::mem::transmute::<Ptr,unsafe extern "C" fn($($arg),*)->i32>(p)}
    }}}
    let head = std::env::args().nth(2).as_deref() == Some("--qwen4-head");
    let (src, name) = if head {
        ("src/host/qwen4_head.cu", c"qwen4_head.cu")
    } else {
        ("src/host/resident.cu", c"resident.cu")
    };
    let source = CString::new(std::fs::read(src).unwrap()).unwrap();

    let nil = std::ptr::null_mut();

    let create = get!(
        nvrtcCreateProgram,
        *mut Ptr,
        *const i8,
        *const i8,
        i32,
        Ptr,
        Ptr
    );
    let compile = get!(nvrtcCompileProgram, Ptr, i32, *const *const i8);
    let log_size = get!(nvrtcGetProgramLogSize, Ptr, *mut usize);
    let log_read = get!(nvrtcGetProgramLog, Ptr, *mut u8);
    let len = get!(nvrtcGetPTXSize, Ptr, *mut usize);
    let get_ptx = get!(nvrtcGetPTX, Ptr, *mut u8);
    let free = get!(nvrtcDestroyProgram, *mut Ptr);
    let base = [c"--gpu-architecture=compute_80".as_ptr()];
    let e4m3 = [
        c"--gpu-architecture=compute_89".as_ptr(),
        c"-DAIOS_FP8_ONLY".as_ptr(),
    ];
    let normal = [
        ("src/host/resident.ptx", &base[..]),
        ("src/host/fp8.ptx", &e4m3[..]),
    ];
    let head_only = [("src/host/qwen4_head.ptx", &base[..])];
    for &(dest, opt) in if head { &head_only[..] } else { &normal[..] } {
        let mut program = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                create(
                    &mut program,
                    source.as_ptr(),
                    name.as_ptr(),
                    0,
                    nil,
                    nil
                ),
                0
            );
            let rc = compile(program, opt.len() as i32, opt.as_ptr());
            let mut size = 0;
            log_size(program, &mut size);
            let mut log = vec![0u8; size];
            log_read(program, log.as_mut_ptr());
            if size > 1 {
                eprintln!("{}", String::from_utf8_lossy(&log[..size - 1]))
            }
            assert_eq!(rc, 0);
            assert_eq!(len(program, &mut size), 0);
            let mut ptx = vec![0u8; size];
            assert_eq!(get_ptx(program, ptx.as_mut_ptr()), 0);
            while ptx.last() == Some(&0) {
                ptx.pop();
            }
            std::fs::write(dest, ptx).unwrap();
            free(&mut program);
        }
    }
}
