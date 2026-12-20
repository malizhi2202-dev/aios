//! CUDA Driver API, no framework or external inference runtime.
use std::ffi::{CString, c_void};
type Handle = *mut c_void;
// Only load the system driver on demand. CPU inference also runs on
// Windows machines without an NVIDIA driver installed.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(path: *const u16, file: Handle, flags: u32) -> Handle;
    fn FreeLibrary(module: Handle) -> i32;
    fn GetProcAddress(module: Handle, name: *const u8) -> Handle;
}
struct Library(Handle);
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            FreeLibrary(self.0);
        }
    }
}
macro_rules! cuda {
    ($(fn $name:ident($($arg:ident:$ty:ty),*)->i32;)+) => {
        #[allow(non_snake_case)]
        struct Driver {
            _library: Library,
            $($name:unsafe extern "system" fn($($ty),*)->i32,)+
        }
        impl Driver {
            fn open()->Result<Self,String>{
                let path:Vec<_>="nvcuda.dll\0".encode_utf16().collect();
                let module=unsafe{LoadLibraryExW(path.as_ptr(),std::ptr::null_mut(),0x800)};
                if module.is_null(){return Err("CUDA driver unavailable".into());}
                let library=Library(module);
                Ok(Self{
                    $($name:{
                        let p=unsafe{GetProcAddress(module,concat!(stringify!($name),"\0").as_ptr())};
                        if p.is_null(){return Err(stringify!($name).into());}
                        unsafe{std::mem::transmute::<Handle,unsafe extern "system" fn($($ty),*)->i32>(p)}
                    },)+
                    _library:library
                })
            }
        }
    };
}
cuda! {
    fn cuModuleUnload(module:Handle)->i32;
    fn cuInit(flags:u32)->i32;
    fn cuDeviceGetAttribute(value:*mut i32,attribute:i32,device:i32)->i32;
    fn cuDevicePrimaryCtxRetain(ctx:*mut Handle,device:i32)->i32;
    fn cuDevicePrimaryCtxRelease_v2(device:i32)->i32;
    fn cuCtxSetCurrent(ctx:Handle)->i32;
    fn cuStreamQuery(stream:Handle)->i32;
    fn cuStreamSynchronize(stream:Handle)->i32;
    fn cuMemAllocHost_v2(ptr:*mut Handle,n:usize)->i32;
    fn cuMemFreeHost(ptr:Handle)->i32;
    fn cuMemcpyHtoDAsync_v2(dst:u64,src:*const u8,n:usize,stream:Handle)->i32;
    fn cuMemcpyDtoHAsync_v2(dst:*mut u8,src:u64,n:usize,stream:Handle)->i32;
    fn cuMemGetInfo_v2(free:*mut usize,total:*mut usize)->i32;
    fn cuModuleLoadData(module:*mut Handle,data:*const u8)->i32;
    fn cuModuleGetFunction(f:*mut Handle,module:Handle,name:*const i8)->i32;
    fn cuMemAlloc_v2(ptr:*mut u64,n:usize)->i32;
    fn cuMemFree_v2(ptr:u64)->i32;
    fn cuMemcpyHtoD_v2(dst:u64,src:*const u8,n:usize)->i32;
    fn cuMemcpyDtoH_v2(dst:*mut u8,src:u64,n:usize)->i32;
    fn cuLaunchKernel(f:Handle,gx:u32,gy:u32,gz:u32,bx:u32,by:u32,bz:u32,shared:u32,stream:Handle,args:*mut Handle,extra:*mut Handle)->i32;
}
macro_rules! check {
    ($call:expr) => {{
        let rc = unsafe { $call };
        if rc != 0 {
            return Err(format!("{}: CUDA {rc}", stringify!($call)));
        }
    }};
}
#[path = "graphs.rs"]
mod graphs;
#[cfg(target_feature = "avx512vnni")]
#[path = "qwen4_head.rs"]
pub(super) mod qwen4_head;
#[cfg(feature = "host")]
#[path = "resident.rs"]
mod resident;
#[cfg(feature = "host")]
pub(super) use resident::Resident;
const M: usize = 1 << 20;
pub struct Device {
    driver: Driver,
    graphs: Option<graphs::Graphs>,
    capacity: usize,
    module: Handle,
    extra: Handle,
    fp8_module: Handle,
    kernel: Handle,
    scratch: u64,
    x: u64,
    y: u64,
    pinned: Handle,
    allocations: Vec<u64>,
    pub remaining: usize,
}
impl Device {
    pub fn graph_stats(&self) -> (usize, usize) {
        self.graphs
            .as_ref()
            .map_or((0, 0), |g| (g.count(), g.launches.get()))
    }
    pub fn new(budget: usize, chunk: usize) -> Result<Self, String> {
        let driver = Driver::open()?;
        let mut ctx = std::ptr::null_mut();
        check!((driver.cuInit)(0));
        check!((driver.cuDevicePrimaryCtxRetain)(&mut ctx, 0));
        let mut gpu = Self {
            driver,
            graphs: None,
            capacity: chunk,
            module: std::ptr::null_mut(),
            extra: std::ptr::null_mut(),
            fp8_module: std::ptr::null_mut(),
            kernel: ctx,
            scratch: 0,
            x: 0,
            y: 0,
            pinned: std::ptr::null_mut(),
            allocations: vec![],
            remaining: 0,
        };
        check!((gpu.driver.cuCtxSetCurrent)(ctx));
        let (mut free, mut total) = (0, 0);
        check!((gpu.driver.cuMemGetInfo_v2)(&mut free, &mut total));

        let ptx = CString::new(include_str!("quant.ptx")).unwrap();
        check!((gpu.driver.cuModuleLoadData)(
            &mut gpu.module,
            ptx.as_ptr().cast()
        ));
        check!((gpu.driver.cuModuleGetFunction)(
            &mut gpu.kernel,
            gpu.module,
            c"project".as_ptr()
        ));
        gpu.scratch = gpu.alloc(chunk)?;
        gpu.x = gpu.alloc(2 * M)?;
        gpu.y = gpu.alloc(8 * M)?;
        if std::env::var_os("AIOS_PINNED").is_some() {
            check!((gpu.driver.cuMemAllocHost_v2)(&mut gpu.pinned, 9 * M));
        }
        gpu.remaining = budget.min(free.saturating_sub(1400 * M + chunk + 10 * M));
        eprintln!(
            "CUDA free={} MiB, resident weight budget={} MiB",
            free / M,
            gpu.remaining / M
        );
        Ok(gpu)
    }
    fn alloc(&mut self, n: usize) -> Result<u64, String> {
        let mut ptr = 0;
        check!((self.driver.cuMemAlloc_v2)(&mut ptr, n));
        self.allocations.push(ptr);
        Ok(ptr)
    }
    pub fn cache(&mut self, w: &[u8]) -> Result<u64, String> {
        let p = self.alloc(w.len())?;
        check!((self.driver.cuMemcpyHtoD_v2)(p, w.as_ptr(), w.len()));
        self.remaining -= w.len();
        Ok(p)
    }
    pub fn row(&self, ptr: u64, offset: usize, n: usize) -> Result<Vec<u8>, String> {
        assert!(offset + n <= self.capacity);
        let mut b = vec![0u8; n];
        check!((self.driver.cuMemcpyDtoH_v2)(
            b.as_mut_ptr(),
            ptr + offset as u64,
            n
        ));
        Ok(b)
    }
    pub fn run(
        &self,
        addr: u64,
        data: &[u8],
        input: &[f32],
        cols: usize,
        rows: usize,
        ty: u32,
    ) -> Result<Vec<f32>, String> {
        self.run_with(addr, data, input, cols, rows, ty, || {})
    }
    /// Probe the calling thread's default stream without synchronizing it.
    pub fn pending(&self) -> Result<bool, String> {
        match unsafe { (self.driver.cuStreamQuery)(std::ptr::null_mut()) } {
            0 => Ok(false),
            600 => Ok(true), // CUDA_ERROR_NOT_READY
            rc => Err(format!("cuStreamQuery: CUDA {rc}")),
        }
    }
    pub fn run_with(
        &self,
        addr: u64,
        data: &[u8],
        input: &[f32],
        cols: usize,
        rows: usize,
        ty: u32,
        host_work: impl FnOnce(),
    ) -> Result<Vec<f32>, String> {
        let mut w = addr;
        if w == 0 {
            assert!(data.len() <= self.capacity && matches!(ty, 12 | 14));
            assert_eq!(
                data.len(),
                rows * (cols / 256) * if ty == 12 { 144 } else { 210 }
            );
            w = self.scratch;
            check!((self.driver.cuMemcpyHtoD_v2)(w, data.as_ptr(), data.len()));
        }
        self.group(&[(w, rows, ty)], input, cols, host_work)
    }
    /// Queue multiple kernels, but transfer the input and synchronize only once.
    pub(crate) fn group(
        &self,
        jobs: &[(u64, usize, u32)],
        input: &[f32],
        cols: usize,
        host_work: impl FnOnce(),
    ) -> Result<Vec<f32>, String> {
        let batch = input.len() / cols;
        let total: usize = jobs.iter().map(|j| j.1).sum();
        assert!(
            cols > 0
                && cols % 256 == 0
                && batch * cols == input.len()
                && (1..=8).contains(&batch)
                && input.len() * 4 <= M
                && total * batch * 4 <= 8 * M
        );
        let mut output = vec![0f32; total * batch];
        let stream = std::ptr::null_mut();
        if self.pinned.is_null() {
            check!((self.driver.cuMemcpyHtoD_v2)(
                self.x,
                input.as_ptr().cast(),
                input.len() * 4
            ));
        } else {
            unsafe {
                std::ptr::copy_nonoverlapping(input.as_ptr(), self.pinned.cast(), input.len());
            }
            check!((self.driver.cuMemcpyHtoDAsync_v2)(
                self.x,
                self.pinned.cast(),
                input.len() * 4,
                stream
            ));
        }
        let mut dest = self.y;
        for &(w, rows, ty) in jobs {
            assert!(w != 0 && rows > 0 && matches!(ty, 12 | 14));
            let mut args = [
                (&w as *const u64).cast_mut().cast::<c_void>(),
                std::ptr::from_ref(&self.x).cast_mut().cast(),
                std::ptr::from_ref(&dest).cast_mut().cast(),
                std::ptr::from_ref(&cols).cast_mut().cast(),
                std::ptr::from_ref(&rows).cast_mut().cast(),
                std::ptr::from_ref(&ty).cast_mut().cast(),
                std::ptr::from_ref(&batch).cast_mut().cast(),
            ];

            check!((self.driver.cuLaunchKernel)(
                self.kernel,
                rows as u32,
                1,
                1,
                256,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut()
            ));
            dest += (rows * batch * 4) as u64;
        }
        if self.pinned.is_null() {
            host_work();
            check!((self.driver.cuMemcpyDtoH_v2)(
                output.as_mut_ptr().cast(),
                self.y,
                output.len() * 4
            ));
        } else {
            let host = unsafe { self.pinned.cast::<u8>().add(M) };
            check!((self.driver.cuMemcpyDtoHAsync_v2)(
                host,
                self.y,
                output.len() * 4,
                stream
            ));
            host_work();
            check!((self.driver.cuStreamSynchronize)(stream));
            unsafe {
                std::ptr::copy_nonoverlapping(
                    host.cast::<f32>(),
                    output.as_mut_ptr(),
                    output.len(),
                );
            }
        }
        Ok(output)
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            if self.graphs.is_some() {
                (self.driver.cuStreamSynchronize)(std::ptr::null_mut());
                drop(self.graphs.take());
            }
            if !self.pinned.is_null() {
                (self.driver.cuStreamSynchronize)(std::ptr::null_mut());
                (self.driver.cuMemFreeHost)(self.pinned);
            }
            for &p in &self.allocations {
                (self.driver.cuMemFree_v2)(p);
            }
            if !self.fp8_module.is_null() {
                (self.driver.cuModuleUnload)(self.fp8_module);
            }
            if !self.extra.is_null() {
                (self.driver.cuModuleUnload)(self.extra);
            }
            if !self.module.is_null() {
                (self.driver.cuModuleUnload)(self.module);
            }
            (self.driver.cuDevicePrimaryCtxRelease_v2)(0);
        }
    }
}
#[cfg(all(test, feature = "host"))]
#[path = "audit.rs"]
mod audit;
