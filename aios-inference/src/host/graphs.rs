//! Reuse the fixed transformer launches for recurring resident batch widths.
//! Only device pointers are captured. Uploads, head selection and downloads
//! stay on the original stream, outside the graph.
use super::{GetProcAddress, Handle, Library};
use std::{cell::Cell, ptr::null_mut};

macro_rules! optional_api {
    ($(fn $name:ident($($ty:ty),*);)+) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "system" fn($($ty),*) -> i32,)+ }
        impl Api {
            fn load(lib:&Library)->Option<Self>{
                Some(Self { $($name:{
                    let p=unsafe{GetProcAddress(lib.0,concat!(stringify!($name),"\0").as_ptr())};
                    if p.is_null(){return None;}
                    unsafe{std::mem::transmute::<Handle, unsafe extern "system" fn($($ty),*)->i32>(p)}
                },)+ })
            }
        }
    };
}
optional_api! {
    fn cuStreamCreate(*mut Handle,u32);
    fn cuStreamDestroy_v2(Handle);
    fn cuStreamBeginCapture_v2(Handle,i32);
    fn cuStreamEndCapture(Handle,*mut Handle);
    fn cuGraphInstantiateWithFlags(*mut Handle,Handle,u64);
    fn cuGraphDestroy(Handle);
    fn cuGraphExecDestroy(Handle);
    fn cuGraphLaunch(Handle,Handle);
}

pub(super) struct Graphs {
    api: Api,
    pub(super) enabled: Cell<bool>,
    pub(super) launches: Cell<usize>,
    pub(super) recording: Cell<Handle>,
    exec: [Cell<Handle>; 192],
}
impl Graphs {
    pub(super) fn new(lib: &Library) -> Option<Self> {
        Some(Self {
            api: Api::load(lib)?,
            enabled: Cell::new(true),
            launches: Cell::new(0),
            recording: Cell::new(null_mut()),
            exec: std::array::from_fn(|_| Cell::new(null_mut())),
        })
    }
    pub(super) fn count(&self) -> usize {
        self.exec.iter().filter(|g| !g.get().is_null()).count()
    }
    fn capture(&self, run: &impl Fn() -> Result<(), String>) -> Result<Handle, String> {
        let api = &self.api;
        let mut stream = null_mut();
        // Record on a temporary nonblocking, thread-local capture stream.
        // Executions are submitted to the same default stream as the copies.
        check!((api.cuStreamCreate)(&mut stream, 1));
        let mut graph = null_mut();
        let begin = unsafe { (api.cuStreamBeginCapture_v2)(stream, 1) };
        if begin != 0 {
            unsafe { (api.cuStreamDestroy_v2)(stream) };
            return Err(format!("begin capture: CUDA {begin}"));
        }
        self.recording.set(stream);
        let result = run();
        self.recording.set(null_mut());
        let end = unsafe { (api.cuStreamEndCapture)(stream, &mut graph) };
        unsafe { (api.cuStreamDestroy_v2)(stream) };
        if graph.is_null() || end != 0 {
            if !graph.is_null() {
                unsafe { (api.cuGraphDestroy)(graph) };
            }
            return Err(format!("end capture: CUDA {end}"));
        }
        let mut exec = null_mut();
        let status = result.and_then(|_| {
            check!((api.cuGraphInstantiateWithFlags)(&mut exec, graph, 0));
            Ok(exec)
        });
        unsafe { (api.cuGraphDestroy)(graph) };
        status
    }
    pub(super) fn forward(
        &self,
        b: usize,
        run: impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        // Keep the sparse larger graphs for sustained full batches. Avoid
        // recording every transient width as shorter streams finish.
        if !self.enabled.get() || !matches!(b, 1..=16 | 32 | 48 | 64 | 80 | 96 | 128 | 192) {
            return run();
        }
        let slot = &self.exec[b - 1];
        if slot.get().is_null() {
            match self.capture(&run) {
                Ok(exec) => slot.set(exec),
                Err(e) => {
                    // Capture never executes kernels. Replay the uncaptured
                    // forward exactly once if graph construction is unavailable.
                    self.enabled.set(false);
                    eprintln!("CUDA graph capture disabled: {e}");
                    return run();
                }
            }
        }
        check!((self.api.cuGraphLaunch)(slot.get(), null_mut()));
        self.launches.set(self.launches.get() + 1);
        Ok(())
    }
}
impl Drop for Graphs {
    fn drop(&mut self) {
        for slot in &self.exec {
            if !slot.get().is_null() {
                unsafe { (self.api.cuGraphExecDestroy)(slot.get()) };
            }
        }
    }
}
