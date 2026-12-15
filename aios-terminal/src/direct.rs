use crate::qwen::{Engine, LEN, SmpProjector};
// In the terminal image the BSP owns the sole Engine and synchronously joins
// the AP workers before any stack-backed descriptor goes out of scope.
impl SmpProjector {
    pub(crate) fn dispatch(
        &mut self,
        worker_fn: extern "win64" fn(usize, usize, usize),
        ctx: usize,
        max_threads: usize,
    ) -> usize {
        let n = crate::smp::start_workers(
            crate::root(),
            crate::smp::SmpDispatchDesc {
                worker_fn: worker_fn as usize as u64,
                ctx: ctx as u64,
                max_threads: max_threads.min(self.cpus) as u64,
            },
        );
        worker_fn(0, n, ctx);
        if n > 1 {
            crate::smp::wait_workers();
        }
        n
    }
}
/// Safety: only the boot CPU after the model and scratch mappings are installed.
pub unsafe fn answer(
    prompt: &[u8],
    limit: usize,
    tick: impl FnMut(usize, usize) -> bool,
    emit: impl FnMut(u32, &[u8]),
) -> usize {
    let engine = unsafe { &mut *(0x80_0020_0000usize as *mut Engine) };
    let weights = unsafe { core::slice::from_raw_parts(0x80_4000_0000usize as *const u8, LEN) };
    let mut backend = SmpProjector {
        cpus: crate::smp::online_cpus().min(crate::smp::MAX_CPUS),
    };
    engine.clear();
    engine.respond_with(&mut backend, weights, prompt, limit, tick, emit)
}
