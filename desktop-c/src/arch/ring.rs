//! Single-CPU x86-64 M1 self-test. All unsafe CPU access lives in this module.
use super::{Serial, halt, x86_64::out};
#[cfg(feature = "m33-workbench")]
use super::x86_64::{input as in_port, io_wait};
use aios::{
    display::{self, BootDisplayInfo, DisplayInfo},
    elf::{self, Image}, ipc::Channel, memory::{Frames, PAGE}, task_frames::{self, Lease, TaskPool},
};
#[cfg(feature = "m33-workbench")]
use aios::input::{InputEventRecord, InputService};
#[cfg(feature = "task-workspace-test")]
use aios::{
    browser_sessions::{BrowserSessions, Error as BrowserSessionError},
    task_coordinator::{TaskCoordinator, TaskStatus},
    task_web_workflow::{ArtifactLengths, Error as TaskWebError, TaskPageWorkflow},
    task_workspace::{self, TaskLimits, WorkspaceId},
    web_page::{self, PageFetcher, FetchError, MAX_PAGE_BYTES, MAX_RENDERED_BYTES, MAX_URL_BYTES},
};
use core::{arch::{asm, global_asm, x86_64::{__cpuid, __cpuid_count}}, fmt::Write, ptr};
#[cfg(feature = "package-store-test")]
use core::mem::MaybeUninit;
#[cfg(feature = "approval-recovery-test")]
use aios::approval_recovery::{ActionKey, ActionOutcome, EffectAdapter, RecoveredState, WorkflowState};
#[cfg(feature = "approval-recovery-test")]
use sha2::{Digest, Sha256};

global_asm!(include_str!("ring.S"));
#[path="../../../R1-CONCURRENT-INFERENCE/src/fpu_state.rs"]
mod fpu_state;
use fpu_state::FpuState;
const FPU_SLOTS:usize=3;
static mut FPU_DEFAULT: FpuState = FpuState::zeroed();
static mut FPU_TASKS: [FpuState; FPU_SLOTS] = [FpuState::zeroed(); FPU_SLOTS];
#[unsafe(no_mangle)]
static mut AIOS_USE_XSAVE: u64 = 0;

fn initialize_fpu() {
    let leaf0 = unsafe { __cpuid(0) };
    let leaf1 = unsafe { __cpuid(1) };
    let features = leaf1.edx;
    assert!(fpu_state::fpu_supported(features), "R0 requires FXSAVE and SSE");
    let has_xsave_avx = (leaf1.ecx & ((1 << 26) | (1 << 28))) == ((1 << 26) | (1 << 28));
    let mut xcr0_mask: u32 = if has_xsave_avx { 7 } else { 0 };
    if has_xsave_avx && leaf0.eax >= 0xD {
        let leaf7 = __cpuid_count(7, 0);
        let has_avx512_vnni = (leaf7.ebx & ((1 << 16) | (1 << 30) | (1 << 31)))
            == ((1 << 16) | (1 << 30) | (1 << 31))
            && (leaf7.ecx & (1 << 11)) != 0;
        let leafd = __cpuid_count(0xD, 0);
        if has_avx512_vnni && (leafd.eax & 0xE7) == 0xE7 && leafd.ecx <= 2688 {
            xcr0_mask = 0xE7; // x87 + SSE + AVX + opmask + ZMM_Hi256 + Hi16_ZMM (for AVX-512 VNNI)
        }
    }
    let mut cr0: u64;
    let mut cr4: u64;
    unsafe {
        asm!("mov {}, cr0", out(reg) cr0, options(nomem, nostack, preserves_flags));
        cr0 = (cr0 & !((1 << 2) | (1 << 3))) | (1 << 1) | (1 << 5);
        asm!("mov cr0, {}", in(reg) cr0, options(nomem, nostack, preserves_flags));
        asm!("mov {}, cr4", out(reg) cr4, options(nomem, nostack, preserves_flags));
        cr4 |= (1 << 9) | (1 << 10);
        if xcr0_mask != 0 {
            cr4 |= 1 << 18; // CR4.OSXSAVE
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack, preserves_flags));
        if xcr0_mask != 0 {
            asm!("xsetbv", in("ecx") 0u32, in("eax") xcr0_mask, in("edx") 0u32, options(nomem, nostack, preserves_flags));
            ptr::addr_of_mut!(AIOS_USE_XSAVE).write(xcr0_mask as u64);
        }
        asm!("fninit", options(nostack));
        let mxcsr: u32 = 0x1f80;
        asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack));
        let def_ptr = (*ptr::addr_of_mut!(FPU_DEFAULT)).as_mut_ptr();
        if xcr0_mask != 0 {
            asm!("xsave [{}]", in(reg) def_ptr, in("eax") xcr0_mask, in("edx") 0u32, options(nostack));
        } else {
            asm!("fxsave [{}]", in(reg) def_ptr, options(nostack));
        }
        let initial = ptr::addr_of!(FPU_DEFAULT).read();
        ptr::addr_of_mut!(FPU_TASKS).write([initial; FPU_SLOTS]);
    }
}

fn reset_fpu_slot(slot: usize) {
    assert!(slot < FPU_SLOTS);
    unsafe {
        let initial = ptr::addr_of!(FPU_DEFAULT).read();
        (*ptr::addr_of_mut!(FPU_TASKS))[slot] = initial;
    }
}

#[unsafe(no_mangle)]
extern "win64" fn aios_fpu_active_ptr() -> *mut u8 {
    #[cfg(feature = "package-store-test")]
    let slot = if unsafe { ptr::addr_of!(PACKAGE_CALL_ACTIVE).read() } { 2 } else {
        unsafe { (*ptr::addr_of!(STATE)).active }
    };
    #[cfg(not(feature = "package-store-test"))]
    let slot = unsafe { (*ptr::addr_of!(STATE)).active };
    assert!(slot < FPU_SLOTS);
    unsafe { (*ptr::addr_of_mut!(FPU_TASKS))[slot].as_mut_ptr() }
}
unsafe extern "win64" {
    fn aios_reload();
    fn aios_first(ctx: *const Context) -> !;
    #[cfg(feature = "m33-workbench")]
    fn aios_input_idle_entry() -> !;
    fn aios_irq_timer();
    #[cfg(feature = "m33-workbench")]
    fn aios_irq_keyboard();
    #[cfg(feature="m33-workbench")]
    fn aios_irq_mouse();
    fn aios_irq_sys();
    fn aios_irq_pf();
    fn aios_irq_gp();
    fn aios_irq_other();
    fn aios_irq_spur();
    static aios_user_start: u8;
    static aios_user_end: u8;
    static aios_user_port: u8;
    static aios_user_after_port: u8;
    static aios_user_write_text: u8;
    static aios_user_after_write: u8;
    static aios_user_after_nx: u8;
}

#[cfg(feature="m33-workbench")]
const TASK_PAGES:usize=if cfg!(feature="guest-qwen"){216}else{160};
#[cfg(not(feature="m33-workbench"))]
const TASK_PAGES:usize=16;
#[cfg(feature="m33-workbench")]
const POOL_PAGES:usize=256;
#[cfg(not(feature="m33-workbench"))]
const POOL_PAGES:usize=32;
type TaskLease=Lease<TASK_PAGES>;
const USER: u64=0x80_0000_0000;
#[cfg(feature="m33-workbench")]
const USER_STACK_PAGES:usize=if cfg!(feature="guest-qwen"){8}else{4};
#[cfg(not(feature="m33-workbench"))]
const USER_STACK_PAGES:usize=1;
const PROVIDER_INPUT: u64 = USER + 400 * PAGE;
const PROVIDER_OUTPUT: u64 = USER + 401 * PAGE;
const SUPERVISOR_PROBE: u64=0x10_0000;
const LIMIT: u64=1<<32;
const P:u64=1; const RW:u64=2; const US:u64=4; const HUGE:u64=128; const NX:u64=1<<63;

/// Must match the push order and IRET frame in ring.S exactly.
#[repr(C)]
#[derive(Clone, Copy)]
struct Context {
    r15:u64,r14:u64,r13:u64,r12:u64,r11:u64,r10:u64,r9:u64,r8:u64,
    rbp:u64,rdi:u64,rsi:u64,rdx:u64,rcx:u64,rbx:u64,rax:u64,
    vector:u64,error:u64,rip:u64,cs:u64,rflags:u64,rsp:u64,ss:u64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct ContextHead {
    prefix: [u64; 18],
    cs: u64,
    rflags: u64,
}
const _: ()=assert!(core::mem::size_of::<ContextHead>()==20*8);
const _: ()=assert!(core::mem::size_of::<Context>()==22*8);
impl Context {
    const ZERO: Self=Self { r15:0,r14:0,r13:0,r12:0,r11:0,r10:0,r9:0,r8:0,rbp:0,
      rdi:0,rsi:0,rdx:0,rcx:0,rbx:0,rax:0,vector:0,error:0,rip:0,cs:0,rflags:0,rsp:0,ss:0 };
    fn user(id:usize)->Self {
        Self{rip:USER,cs:0x23,ss:0x1b,rflags:0x202,rsp:USER+3*PAGE,
             r15:id as u64,r14:0xa1050000+id as u64,..Self::ZERO}
    }
}
#[derive(Clone,Copy)]
struct Task { root:u64, context:Context, alive:bool,
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
    workspace:u64,
    #[cfg(feature="task-workspace-test")]
    task_identity:u64,
    #[cfg(feature="package-store-test")]
    package_identity:u64,
    #[cfg(feature="m33-workbench")]
    result_address:u64,
    #[cfg(feature="m33-workbench")]
    result_capacity:u16,
    #[cfg(feature="m33-workbench")]
    result_app:Option<aios::package_store::AppId>,
}
const EMPTY:Task=Task{root:0,context:Context::ZERO,alive:false,#[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))] workspace:0,#[cfg(feature="task-workspace-test")] task_identity:0,#[cfg(feature="package-store-test")] package_identity:0,#[cfg(feature="m33-workbench")] result_address:0,#[cfg(feature="m33-workbench")] result_capacity:0,#[cfg(feature="m33-workbench")] result_app:None};
struct State {
    tasks:[Task;2], active:usize, switches:u64, fault:bool, denied:bool,
    seen:[bool;2], elf_checked:bool, protection:u8, channel:Channel<2>, apic_base:u64,
    pool:Option<TaskPool<POOL_PAGES>>, leases:[Option<TaskLease>;2], kernel_root:u64, kernel_tables:u64, phase2:bool, init_pool:usize, completed:u32, abnormal:u32, boot_apps:[&'static [u8];2], display:Option<DisplayInfo>,
    #[cfg(feature="task-workspace-test")]
    coordinator:TaskCoordinator,
    #[cfg(feature="task-workspace-test")]
    sessions:BrowserSessions,
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
    a_relaunched:bool,
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
    a_relaunch_verified:bool,
    #[cfg(feature="approval-recovery-test")]
    approval_mode:u8,
    #[cfg(feature="approval-recovery-test")]
    effect_invocations:u32,
    #[cfg(feature="m33-workbench")]
    input:InputService,
    #[cfg(feature="m33-workbench")] absolute_mouse:bool,
    #[cfg(feature="m33-workbench")] cursor:Option<(usize,usize)>,
    #[cfg(feature="m33-workbench")]
    ui_waiting:bool,
    #[cfg(feature="m33-workbench")]
    ui_event_ptr:u64,
    #[cfg(feature="m33-workbench")]
    audio_session:aios::audio::AudioSession,
}
static mut STATE:State=State {tasks:[EMPTY;2],active:0,switches:0,fault:false,denied:false,
    seen:[false;2],elf_checked:false,protection:0,channel:Channel::new(0,1),apic_base:0,pool:None,leases:[None,None],kernel_root:0,kernel_tables:0,phase2:false,init_pool:0,completed:0,abnormal:0,boot_apps:[&[],&[]],display:None,
    #[cfg(feature="task-workspace-test")] coordinator:TaskCoordinator::new(),
    #[cfg(feature="task-workspace-test")] sessions:BrowserSessions::new(),
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))] a_relaunched:false,
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))] a_relaunch_verified:false,
    #[cfg(feature="approval-recovery-test")] approval_mode:0,
    #[cfg(feature="approval-recovery-test")] effect_invocations:0,
    #[cfg(feature="m33-workbench")] input:InputService::new(),
    #[cfg(feature="m33-workbench")] absolute_mouse:false,
    #[cfg(feature="m33-workbench")] cursor:None,
    #[cfg(feature="m33-workbench")] ui_waiting:false,
    #[cfg(feature="m33-workbench")] ui_event_ptr:0,
    #[cfg(feature="m33-workbench")] audio_session:aios::audio::AudioSession::new()};

#[cfg(feature = "m33-workbench")]
const INPUT_IDLE_STACK_BYTES: usize = 64 * 1024;
#[cfg(feature = "m33-workbench")]
#[repr(align(16))]
struct InputIdleStack([u8; INPUT_IDLE_STACK_BYTES]);
#[cfg(feature = "m33-workbench")]
static mut INPUT_IDLE_STACK: InputIdleStack = InputIdleStack([0; INPUT_IDLE_STACK_BYTES]);

#[cfg(feature = "m33-workbench")]
static mut FRAMEBUFFER_SCRATCH: core::mem::MaybeUninit<[u8; display::MAX_FRAMEBUFFER_BYTES as usize]> =
    core::mem::MaybeUninit::uninit();
#[cfg(feature = "m33-workbench")]
static mut LAST_ROW_HASH: [u64; 1024] = [0; 1024];
#[cfg(feature = "m33-workbench")]
static mut FIRST_FRAME_LOGGED: bool = false;

#[cfg(feature = "m33-workbench")]
fn input_idle_context() -> *const Context {
    let base = unsafe { ptr::addr_of_mut!(INPUT_IDLE_STACK.0).cast::<u8>() };
    let top = unsafe { base.add(INPUT_IDLE_STACK_BYTES) } as u64;
    assert!(top < LIMIT, "input idle stack must be identity mapped");
    let address = top - core::mem::size_of::<Context>() as u64;
    let mut context = Context::ZERO;
    context.rip = aios_input_idle_entry as *const () as usize as u64;
    context.cs = 0x08;
    context.rflags = 0x202;
    context.rsp = top - 16;
    context.ss = 0x10;
    unsafe { ptr::write(address as *mut Context, context); }
    address as *const Context
}

#[cfg(feature = "m33-workbench")]
fn pic_write(port: u16, value: u8) {
    out(port, value);
    io_wait();
}

#[cfg(feature = "m33-workbench")]
fn initialize_keyboard_pic() {
    pic_write(0x21, 0xff);
    pic_write(0xa1, 0xff);
    pic_write(0x20, 0x11);
    pic_write(0xa0, 0x11);
    pic_write(0x21, 0x20);
    pic_write(0xa1, 0x28);
    pic_write(0x21, 0x04);
    pic_write(0xa1, 0x02);
    pic_write(0x21, 0x01);
    pic_write(0xa1, 0x01);
    pic_write(0x21, 0xff);
    pic_write(0xa1, 0xff);
}

#[cfg(feature = "m33-workbench")]
fn vm_pointer(command:u32,arg:u32)->(u32,u32,u32) {
    let (status,x,y):(u32,u64,u32);
    // The guest mouse interface passes its argument in EBX. Preserve LLVM's RBX.
    unsafe {core::arch::asm!(
        "xchg rbx, {b}", "in eax, dx", "xchg rbx, {b}",
        b=inout(reg) u64::from(arg)=>x,
        inout("eax") 0x564d5868u32=>status, inout("ecx") command=>y,
        inout("edx") 0x5658u32=>_, inout("rsi") 0u64=>_,inout("rdi") 0u64=>_,
        options(nostack)
    );}
    (status,x as u32,y)
}

#[cfg(feature="m33-workbench")]
fn init_absolute()->bool {
    let cpu=core::arch::x86_64::__cpuid(0x40000000);
    if (cpu.ebx,cpu.ecx,cpu.edx)!=(0x61774d56,0x4d566572,0x65726177) {return false;}
    vm_pointer(41,0x45414552);
    let n=vm_pointer(40,0).0;
    if n==0 || n>=0xffff0000 || vm_pointer(39,1).0!=0x3442554a {
        vm_pointer(41,0xf5);
        return false;
    }
    vm_pointer(86,1);
    vm_pointer(41,0x53424152);
    true
}

#[cfg(feature="m33-workbench")]
fn read_absolute(state:&mut State) {
    let Some(info)=state.display else{return;};
    for _ in 0..64 {
        let n=vm_pointer(40,0).0;
        if n>=0xffff0000 {
            vm_pointer(41,0xf5);
            state.absolute_mouse=false;
            let _=writeln!(Serial,"AIOS MOUSE fallback PS2");
            return;
        }
        if n&65535<4 {break;}
        let (flags,x,y)=vm_pointer(39,4);
        let buttons=(((flags>>5)&1)|((flags>>3)&2)|((flags>>1)&4)) as u8;
        if flags&0x10000!=0 {state.input.relative(x as i16,y as i16,buttons);}
        else {state.input.absolute(x,y,buttons,info.width(),info.height());}
    }
}

#[cfg(feature="m33-workbench")]
fn enable_keyboard_irq(state:&mut State) {
    fn send(port:u16, value:u8) -> Option<()> {
        for _ in 0..100000 {
            if in_port(0x64) & 2 == 0 { out(port,value); return Some(()); }
        }
        None
    }
    fn recv(aux:bool) -> Option<u8> {
        for _ in 0..100000 {
            let status = in_port(0x64);
            if status & 1 != 0 && (status & 32 != 0) == aux { return Some(in_port(0x60)); }
        }
        None
    }
    fn init() -> Option<()> {
        if in_port(0x64) & 1 != 0 { return None; }
        send(0x64,0xa8)?;
        send(0x64,0x20)?;
        let config=recv(false)?;
        send(0x64,0x60)?;
        send(0x60,(config | 3) & !0x20)?;
        for command in [0xf6,0xf4] {
            send(0x64,0xd4)?;
            send(0x60,command)?;
            if recv(true)? != 0xfa { return None; }
        }
        Some(())
    }
    let mouse=init().is_some();
    state.absolute_mouse=mouse && init_absolute();
    let _=writeln!(Serial,"AIOS MOUSE absolute={}",state.absolute_mouse);
    pic_write(0xa1, if mouse {0xef} else {0xff});
    pic_write(0x21, if mouse {0xf9} else {0xfd});
    let _=writeln!(Serial,"AIOS DESKTOP MOUSE ready={mouse}");
}

#[cfg(feature = "approval-recovery-test")]
struct Ar5EffectAdapter<'a>(&'a mut u32);

#[cfg(feature = "approval-recovery-test")]
impl EffectAdapter for Ar5EffectAdapter<'_> {
    fn invoke(&mut self, key: ActionKey) -> i16 {
        *self.0 += 1;
        let _ = writeln!(Serial, "AIOS AR5 TEST ADAPTER INVOKE workspace={} workflow={} count={} result=73",
            key.workspace_id(), key.workflow_id(), *self.0);
        73
    }
}

#[cfg(feature = "approval-recovery-test")]
fn ar5_qemu_exit() -> ! {
    // The debug-exit device is attached only by the disposable AR-5 QEMU runner.
    unsafe {
        asm!("out dx, eax", in("dx") 0xf4u16, in("eax") 0x10u32,
            options(nomem, nostack, preserves_flags));
    }
    halt()
}

#[cfg(feature = "package-store-test")]
const PACKAGE_INSTALLER_ID: u64 = 7;
#[cfg(feature = "package-store-test")]
static PACKAGE_SCHEMAS: [aios::package_policy::SupportedSchema<'static>; 2] = [
    aios::package_policy::SupportedSchema { id: "text.v1", version: 1 },
    aios::package_policy::SupportedSchema { id: "json.v1", version: 1 },
];
#[cfg(feature = "package-store-test")]
static PACKAGE_PERMISSIONS: [&str; 1] = ["device.log"];
#[cfg(feature = "package-store-test")]
static PACKAGE_GRANTS: [aios::package_policy::CapabilityGrant<'static>; 2] = [
    aios::package_policy::CapabilityGrant { app_id: "org.example.alpha", capability_id: "alpha.echo.v1", permissions: &PACKAGE_PERMISSIONS, side_effect_flags: 1 },
    aios::package_policy::CapabilityGrant { app_id: "org.example.beta", capability_id: "beta.echo.v1", permissions: &PACKAGE_PERMISSIONS, side_effect_flags: 1 },
];
#[cfg(feature = "package-store-test")]
type GuestPackageService = aios::package_service::PackageService<
    'static, 'static, 'static, super::ata::PackageDisk, aios::package_policy::PackagePolicy<'static>,
>;
#[cfg(feature = "package-store-test")]
const PACKAGE_BETA_ID: u64 = 8;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_DISK: MaybeUninit<super::ata::PackageDisk> = MaybeUninit::uninit();
#[cfg(feature = "package-store-test")]
static mut PACKAGE_SCRATCH: [u8; aios::package_format::MAX_PACKAGE_BYTES] = [0; aios::package_format::MAX_PACKAGE_BYTES];
#[cfg(feature = "package-store-test")]
static mut PACKAGE_SERVICE: MaybeUninit<GuestPackageService> = MaybeUninit::uninit();
#[cfg(feature = "package-store-test")]
static mut PACKAGE_REGISTRY: MaybeUninit<aios::capability_registry::CapabilityRegistry> = MaybeUninit::uninit();
#[cfg(feature = "package-store-test")]
static mut PACKAGE_REGISTRY_READY: bool = false;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_PROVIDER_TASK: MaybeUninit<Task> = MaybeUninit::uninit();
#[cfg(feature = "package-store-test")]
static mut PACKAGE_PROVIDER_LEASE: Option<TaskLease> = None;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_CALL_ACTIVE: bool = false;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_CALL_SLOT: usize = 0;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_CALL_OUTPUT: u64 = 0;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_CALL_OUTPUT_CAPACITY: usize = 0;
#[cfg(feature = "package-store-test")]
static mut PACKAGE_CALL_HANDLE: MaybeUninit<aios::capability_registry::CapabilityHandle> = MaybeUninit::uninit();

#[repr(C,packed)]
struct Dtr { limit:u16, address:u64 }
const TRAP_STACK_BYTES: usize = 64 * 1024;
const TRAP_STACK_GUARD_BYTES: usize = 4 * 1024;
const TRAP_STACK_TOTAL_BYTES: usize = TRAP_STACK_BYTES + TRAP_STACK_GUARD_BYTES;
const TRAP_STACK_FILL: u8 = 0xcc;
const TRAP_STACK_GUARD: u8 = 0xa5;
#[repr(C, align(16))]
struct Stack([u8; TRAP_STACK_TOTAL_BYTES]);
static mut TRAP_STACK: Stack = Stack([0; TRAP_STACK_TOTAL_BYTES]);
static mut GDT:[u64;7]=[0;7];
static mut IDT:[Gate;256]=[Gate(0,0);256];
static mut TSS:[u8;104]=[0;104];
#[repr(C)]
#[derive(Clone,Copy)]
struct Gate(u64,u64);
impl Gate {
    fn new(handler:unsafe extern "win64" fn(), user:bool)->Self {
        let addr=handler as usize as u64;
        let attrs=if user {0xee} else {0x8e};
        Self((addr&0xffff)|(8<<16)|(attrs<<40)|((addr&0xffff0000)<<32),addr>>32)
    }
}

fn read_msr(reg:u32)->u64 {
    let low:u32; let high:u32;
    unsafe { asm!("rdmsr",in("ecx") reg,out("eax") low,out("edx") high,options(nostack,preserves_flags)); }
    (u64::from(high)<<32)|u64::from(low)
}
fn write_msr(reg:u32,value:u64) {
    unsafe { asm!("wrmsr",in("ecx") reg,in("eax") value as u32,in("edx") (value>>32) as u32,options(nostack,preserves_flags)); }
}
fn apic_write(base:u64,reg:u32,value:u32) {
    if base&0x400 != 0 { write_msr(0x800+reg/16,u64::from(value)); }
    else {
        let addr=((base&0xfffff000)+u64::from(reg)) as usize;
        unsafe { ptr::without_provenance_mut::<u32>(addr).write_volatile(value); }
    }
}
fn switch_root(root:u64) {
    unsafe { asm!("mov cr3, {}",in(reg) root,options(nostack,preserves_flags)); }
}
fn clear_frame(a:u64)->u64 {
    assert!(a<LIMIT);
    for i in 0..512 { entry(a,i,0); }
    a
}
fn frame<const N:usize>(f:&mut Frames<N>)->u64 {
    clear_frame(f.take().expect("boot kernel frame"))
}
fn active_root()->u64 {
    let root:u64;
    unsafe{asm!("mov {}, cr3",out(reg) root,options(nomem,nostack,preserves_flags));}
    root
}
fn entry(table:u64, index:usize,value:u64) {
    assert!(index<512);
    unsafe { ptr::without_provenance_mut::<u64>(table as usize+index*8).write_volatile(value); }
}
fn kernel_map<const N:usize>(f:&mut Frames<N>,display:Option<DisplayInfo>)->u64 {
    let uncached_framebuffer = display.map(|info| {
        display::uncached_huge_page_range(info).expect("validated framebuffer page range")
    });
    #[cfg(feature = "m33-audio-probe")]
    let audio_mmio = super::pci_audio::mmio_huge_page();
    #[cfg(not(feature = "m33-audio-probe"))]
    let audio_mmio: Option<u64> = None;
    let pdpt=frame(f);
    for pdpt_index in 0..4 {
        let pd=frame(f);
        entry(pdpt,pdpt_index,pd|P|RW);
        for i in 0..512 {
            let address=(pdpt_index as u64)<<30 | (i as u64)<<21;
            // MMIO region is mapped cache-disable, including the xAPIC window.
            let framebuffer = uncached_framebuffer
                .is_some_and(|(start,end)| address >= start && address < end);
            let mmio=if address>=0xc0000000 || framebuffer || audio_mmio == Some(address) { 16 } else { 0 };
            entry(pd,i,address|P|RW|HUGE|mmio);
        }
    }
    pdpt
}
fn process(pool:&mut TaskPool<POOL_PAGES>,kernel:u64,id:usize,code:&[u8])->(Task,TaskLease) {
    let lease=pool.acquire::<TASK_PAGES>(7).expect("boot fixture frame reservation");
    let mut frames=lease.addresses().iter().copied().map(clear_frame);
    let mut next=||frames.next().expect("complete task frame allocation");
    let root=next(); let pdpt=next(); let pd=next(); let pt=next();
    entry(root,0,kernel|P|RW);
    entry(root,1,pdpt|P|RW|US);
    entry(pdpt,0,pd|P|RW|US); entry(pd,0,pt|P|RW|US);
    let text=next(); let data=next(); let stack=next();
    assert!(code.len()<=PAGE as usize);
    for (i, b) in code.iter().copied().enumerate() { unsafe { ptr::without_provenance_mut::<u8>(text as usize + i).write_volatile(b); } }
    entry(pt,0,text|P|US); entry(pt,1,data|P|RW|US|NX); entry(pt,2,stack|P|RW|US|NX);
    (Task{root,context:Context::user(id),alive:true,#[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))] workspace:0,#[cfg(feature="task-workspace-test")] task_identity:0,#[cfg(feature="package-store-test")] package_identity:0,#[cfg(feature="m33-workbench")] result_address:0,#[cfg(feature="m33-workbench")] result_capacity:0,#[cfg(feature="m33-workbench")] result_app:None},lease)
}


struct ElfIo<'a> { input: &'a [u8], output_capacity: usize }

fn elf_process(pool:&mut TaskPool<POOL_PAGES>,kernel:u64,image:&Image<'_>,id:usize)->Result<(Task,TaskLease),task_frames::Error> {
    elf_process_inner(pool,kernel,image,id,None)
}

#[cfg(feature = "package-store-test")]
fn elf_package_process(pool:&mut TaskPool<POOL_PAGES>,kernel:u64,image:&Image<'_>,input:&[u8],output_capacity:usize)->Result<(Task,TaskLease),task_frames::Error> {
    elf_process_inner(pool,kernel,image,2,Some(ElfIo{input,output_capacity}))
}

fn elf_process_inner(pool:&mut TaskPool<POOL_PAGES>,kernel:u64,image:&Image<'_>,id:usize,io:Option<ElfIo<'_>>)->Result<(Task,TaskLease),task_frames::Error> {
    let io_pages=usize::from(io.is_some())*2;
    if io.is_some() && image.segments().any(|s| {
        (s.start_page() < PROVIDER_INPUT + PAGE && s.end_page() > PROVIDER_INPUT)
            || (s.start_page() < PROVIDER_OUTPUT + PAGE && s.end_page() > PROVIDER_OUTPUT)
    }) { return Err(task_frames::Error::Exhausted); }
    let pages=4+USER_STACK_PAGES+io_pages+image.segments().map(|s|((s.end_page()-s.start_page())/PAGE) as usize).sum::<usize>();
    #[cfg(feature="guest-qwen")]
    let model=crate::uefi::qwen::region().filter(|_|id==0 && io.is_none());
    #[cfg(feature="guest-qwen")]
    let pages=pages+if model.is_some(){3}else{0};
    let lease=pool.acquire::<TASK_PAGES>(pages)?;
    reset_fpu_slot(id);
    let mut frames=lease.addresses().iter().copied().map(clear_frame);
    let mut next=||frames.next().expect("preflighted ELF frame count");
    let root=next(); let pdpt=next(); let pd=next(); let pt=next();
    entry(root,0,kernel|P|RW);
    entry(root,1,pdpt|P|RW|US);
    entry(pdpt,0,pd|P|RW|US); entry(pd,0,pt|P|RW|US);
    #[cfg(feature="guest-qwen")]
    if let Some(region)=model {
        use crate::uefi::qwen::{PAGES,SCRATCH_PAGES};
        // Private scratch at USER + 2 MiB. Neither child nor provider gets these entries.
        for i in 0..SCRATCH_PAGES {
            entry(pd,1+i,(region.scratch+((i as u64)<<21))|P|US|RW|HUGE|NX);
        }
        // GGUF at USER + 1 GiB. Both directory and leaves are read-only and NX.
        for bank in 0..3 {
            let table=next();
            entry(pdpt,bank+1,table|P|US|NX);
            for page in bank*512..PAGES.min((bank+1)*512) {
                let phys=region.groups[page/32]+(((page%32) as u64)<<21);
                entry(table,page%512,phys|P|US|HUGE|NX);
            }
        }
        let _=writeln!(Serial,"AIOS QWEN MAP slot=0 weights=RO,NX scratch=RW,NX");
    }
    for seg in image.segments() {
        let flags=P|US|(if seg.writable { RW } else { 0 })|(if seg.executable { 0 } else { NX });
        let file_end=seg.addr+seg.file.len() as u64;
        for page in (seg.start_page()..seg.end_page()).step_by(PAGE as usize) {
            let physical=next();
            // Zeroed whole frame; copy only the intersection with initialized bytes.
            let first=core::cmp::max(page,seg.addr);
            let last=core::cmp::min(page+PAGE,file_end);
            for addr in first..last {
                let b=seg.file[(addr-seg.addr) as usize];
                unsafe { ptr::without_provenance_mut::<u8>((physical+addr-page) as usize).write_volatile(b); }
            }
            entry(pt,((page-USER)/PAGE) as usize,physical|flags);
        }
    }
    for page in 0..USER_STACK_PAGES {
        let stack=next();
        let virtual_page=elf::STACK-page as u64*PAGE;
        assert!(image.segments().all(|segment| virtual_page < segment.start_page() || virtual_page >= segment.end_page()),
            "user stack cannot overlap ELF segments");
        entry(pt,((virtual_page-USER)/PAGE) as usize,stack|P|RW|US|NX);
    }
    let mut context=Context::user(id);
    context.rip=image.entry();
    context.rsp=elf::STACK+PAGE;
    // IRET enters the Rust workbench directly. Supply the same alignment
    // as an x86-64 SysV call (RSP + 8 is aligned to 16 on function entry).
    #[cfg(feature="guest-qwen")]
    if id==0 {context.rsp-=8;}
    if let Some(io)=io {
        assert!(io.input.len()<=aios::package_loader::MAX_CAPABILITY_IO_BYTES);
        assert!(io.output_capacity<=aios::package_loader::MAX_CAPABILITY_IO_BYTES);
        let input_frame=next();
        let output_frame=next();
        for (index,byte) in io.input.iter().copied().enumerate() {
            unsafe { ptr::without_provenance_mut::<u8>(input_frame as usize+index).write_volatile(byte); }
        }
        entry(pt,((PROVIDER_INPUT-USER)/PAGE) as usize,input_frame|P|US|NX);
        entry(pt,((PROVIDER_OUTPUT-USER)/PAGE) as usize,output_frame|P|RW|US|NX);
        context.rdi=PROVIDER_INPUT;
        context.rsi=io.input.len() as u64;
        context.rdx=PROVIDER_OUTPUT;
        context.rcx=io.output_capacity as u64;
    }
    let read_entry=|i:usize| unsafe { ptr::without_provenance::<u64>((pt+8*i as u64) as usize).read_volatile() };
    let rights=P|RW|US|NX;
    for segment in image.segments() {
        let expected=P|US|(if segment.writable { RW } else { 0 })|(if segment.executable { 0 } else { NX });
        for page in (segment.start_page()..segment.end_page()).step_by(PAGE as usize) {
            assert_eq!(read_entry(((page-USER)/PAGE) as usize)&rights,expected);
        }
    }
    let has_page_two=image.segments().any(|segment| segment.start_page()<=USER+2*PAGE && segment.end_page()>USER+2*PAGE);
    if has_page_two { assert_ne!(read_entry(2)&P,0); } else { assert_eq!(read_entry(2),0); }
    assert_eq!(read_entry(511-USER_STACK_PAGES),0);
    for page in 0..USER_STACK_PAGES {
        assert_eq!(read_entry(511-page)&rights,P|RW|US|NX);
    }
    Ok((Task{root,context,alive:true,#[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))] workspace:0,#[cfg(feature="task-workspace-test")] task_identity:0,#[cfg(feature="package-store-test")] package_identity:0,#[cfg(feature="m33-workbench")] result_address:0,#[cfg(feature="m33-workbench")] result_capacity:0,#[cfg(feature="m33-workbench")] result_app:None},lease))
}

fn tables() {
    let g=(&raw mut GDT).cast::<u64>();
    let idt=(&raw mut IDT).cast::<Gate>();
    let tss=(&raw mut TSS).cast::<u8>();
    let t=tss as u64;
    let trap_base = (&raw mut TRAP_STACK).cast::<u8>();
    let trap_top = trap_base as u64 + TRAP_STACK_TOTAL_BYTES as u64;
    assert!(t<LIMIT && trap_top<LIMIT);
    // RSP0 and the I/O-map base are unaligned in the architectural TSS.
    unsafe {
        ptr::write_bytes(trap_base, TRAP_STACK_GUARD, TRAP_STACK_GUARD_BYTES);
        ptr::write_bytes(trap_base.add(TRAP_STACK_GUARD_BYTES), TRAP_STACK_FILL, TRAP_STACK_BYTES);
        tss.add(4).cast::<u64>().write_unaligned(trap_top);
        tss.add(102).cast::<u16>().write_unaligned(104);
        g.add(1).write(0x00af9a000000ffff);
        g.add(2).write(0x00cf92000000ffff);
        g.add(3).write(0x00cff2000000ffff);
        g.add(4).write(0x00affa000000ffff);
        g.add(5).write(103|((t&0xffffff)<<16)|(0x89<<40)|((t&0xff000000)<<32));
        g.add(6).write(t>>32);
        for v in 0..256 { idt.add(v).write(Gate::new(aios_irq_other,false)); }
        idt.add(13).write(Gate::new(aios_irq_gp,false));
        idt.add(14).write(Gate::new(aios_irq_pf,false));
        idt.add(0x40).write(Gate::new(aios_irq_timer,false));
        #[cfg(feature = "m33-workbench")]
        idt.add(0x21).write(Gate::new(aios_irq_keyboard,false));
        #[cfg(feature="m33-workbench")]
        idt.add(0x2c).write(Gate::new(aios_irq_mouse,false));
        idt.add(0x80).write(Gate::new(aios_irq_sys,true));
        idt.add(255).write(Gate::new(aios_irq_spur,false));
        let gdtr=Dtr{limit:55,address:g as u64};
        let idtr=Dtr{limit:4095,address:idt as u64};
        asm!("lgdt [{}]",in(reg)&gdtr,options(readonly,nostack,preserves_flags));
        aios_reload();
        asm!("lidt [{}]",in(reg)&idtr,options(readonly,nostack,preserves_flags));
    }
}

pub fn run<const N:usize>(mut frames:Frames<N>,[user_elf,init_elf,child_elf,package_catalog]:[&'static [u8];4],boot_display:Option<BootDisplayInfo>)->! {
    let display=boot_display.map(|info| display::validate(info).expect("UEFI GOP descriptor remains valid"));
    #[cfg(feature="m33-workbench")]
    assert!(display.is_some(),"M33 requires a validated GOP framebuffer");
    // These bounded test VMs boot with <4 GiB RAM and firmware identity mappings.
    let stk=0u8;
    assert!((&stk as *const u8 as u64)<LIMIT);
    assert!((aios_dispatch as usize as u64)<LIMIT);
    assert!(unsafe{__cpuid(0x8000_0001)}.edx&(1<<20)!=0,"M1 requires NX");
    assert!(unsafe{__cpuid(1)}.edx&(1<<9)!=0,"M1 requires a local APIC");
    write_msr(0xc0000080,read_msr(0xc0000080)|(1<<11));
    let first=(&raw const aios_user_start) as usize;
    let end=(&raw const aios_user_end) as usize;
    assert!(end>first && end-first<PAGE as usize);
    let code=unsafe { core::slice::from_raw_parts(first as *const u8,end-first) };
    // Reject an actually truncated input before assigning any new image frames.
    assert_eq!(Image::parse(&user_elf[..user_elf.len().min(32)]).unwrap_err(),elf::Error::Header);
    let _=writeln!(Serial,"AIOS ELF TRUNCATED REJECTED");
    let elf=Image::parse(user_elf).expect("valid independent user ELF");
    Image::parse(init_elf).expect("valid independent init ELF");
    Image::parse(child_elf).expect("valid independent child ELF");
    #[cfg(feature = "package-store-test")]
    initialize_package_service(package_catalog);
    let _=writeln!(Serial,"AIOS ELF PLAN OK entry={:#x} segments={}",elf.entry(),elf.segments().count());
    initialize_fpu();
    let k=kernel_map(&mut frames,display);
    let kernel_root=frame(&mut frames);
    entry(kernel_root,0,k|P|RW);
    let mut pool=TaskPool::<POOL_PAGES>::reserve(&mut frames).expect("boot task pool");
    let (a,la)=process(&mut pool,k,0,code);
    let (b,lb)=elf_process(&mut pool,k,&elf,1).expect("boot ELF fits");
    let hold=pool.acquire::<POOL_PAGES>(pool.available()).unwrap();
    let _=writeln!(Serial,"AIOS ELF PAGE POLICY OK");
    let denied=elf_process(&mut pool,k,&elf,1);
    assert!(matches!(denied,Err(task_frames::Error::Exhausted)));
    assert_eq!(pool.available(),0);
    pool.release(hold).unwrap();
    let _=writeln!(Serial,"AIOS LIFE POOL OOM ATOMIC");
    assert_ne!(a.root,b.root);
    let apic=read_msr(0x1b)|0x800;
    assert!(apic&0xfffff000!=0);
    let state=&raw mut STATE;
    unsafe { (*state).tasks=[a,b]; (*state).apic_base=apic; (*state).kernel_root=kernel_root; (*state).kernel_tables=k;
        (*state).boot_apps=[init_elf,child_elf]; (*state).pool=Some(pool); (*state).leases=[Some(la),Some(lb)]; (*state).display=display; }
    tables();
    switch_root(a.root);
    let mut cr3:u64;
    unsafe { asm!("mov {}, cr3",out(reg) cr3,options(nomem,nostack,preserves_flags)); }
    assert_eq!(cr3,a.root);
    let _=writeln!(Serial,"AIOS KERNEL TABLES OK cr3_a={:#x} cr3_b={:#x}",a.root,b.root);
    #[cfg(feature = "m33-workbench")]
    initialize_keyboard_pic();
    #[cfg(not(feature = "m33-workbench"))]
    { out(0x21,0xff); out(0xa1,0xff); }
    write_msr(0x1b,apic);
    apic_write(apic,0xf0,0x1ff);
    #[cfg(feature="guest-qwen")]
    {
        let smp_cpus = super::smp::init(apic, kernel_root);
        let xcr0 = unsafe { ptr::addr_of!(AIOS_USE_XSAVE).read() };
        let leaf0 = __cpuid(0);
        let leaf1 = __cpuid(1);
        let has_fma = (leaf1.ecx & (1 << 12)) != 0;
        let (has_avx2, has_512f, has_512bw, has_512vl, has_512vnni, has_avx_vnni) = if leaf0.eax >= 7 {
            let l70 = __cpuid_count(7, 0);
            let l71 = __cpuid_count(7, 1);
            (
                (l70.ebx & (1 << 5)) != 0,
                (l70.ebx & (1 << 16)) != 0,
                (l70.ebx & (1 << 30)) != 0,
                (l70.ebx & (1 << 31)) != 0,
                (l70.ecx & (1 << 11)) != 0,
                (l71.eax & (1 << 4)) != 0,
            )
        } else {
            (false, false, false, false, false, false)
        };
        let _ = writeln!(Serial, "AIOS SMP ONLINE cpus={smp_cpus} xcr0=0x{xcr0:x}");
        let _ = writeln!(
            Serial,
            "AIOS CPU ISA avx2={} fma={} avx512f={} avx512bw={} avx512vl={} avx512vnni={} avx_vnni={}",
            has_avx2 as u8, has_fma as u8, has_512f as u8, has_512bw as u8,
            has_512vl as u8, has_512vnni as u8, has_avx_vnni as u8
        );
    }
    #[cfg(feature = "m33-workbench")]
    apic_write(apic,0x350,0x700); // legacy PIC ExtINT through LINT0
    #[cfg(not(feature = "m33-workbench"))]
    apic_write(apic,0x350,0x10000);
    apic_write(apic,0x360,0x10000);
    apic_write(apic,0x3e0,0x3); // divide by 16
    apic_write(apic,0x320,0x20040); // periodic timer
    apic_write(apic,0x380,100_000);
    unsafe { aios_first(&raw const (*state).tasks[0].context) }
}

fn user_ip(symbol:*const u8)->u64 {
    USER+symbol as u64-(&raw const aios_user_start) as u64
}

#[cfg(feature = "m33-workbench")]
fn desktop_irq(state:&mut State, vector:u64) {
    let status=in_port(0x64);
    if status & 1 != 0 {
        let scan=in_port(0x60);
        if status & 32 != 0 {
            if state.absolute_mouse { read_absolute(state); } else { state.input.mouse_byte(scan); }
        } else {
            let _=state.input.handle_irq(scan, || {});
        }
    }
    if vector==0x2c { out(0xa0,0x20); }
    out(0x20,0x20);
}

#[cfg(feature="m33-workbench")]
fn input_idle_dispatch(state: &mut State, frame: *const Context, vector: u64) -> *const Context {
    match vector {
        0x21 | 0x2c => {
            desktop_irq(state,vector);
            if state.ui_waiting && state.input.queued_len() != 0 {
                #[cfg(feature = "task-workspace-test")]
                let (task_id, workspace_id) = {
                    let task_id = state.tasks[0].task_identity;
                    let workspace = state.coordinator.workspace_for(task_id)
                        .expect("waiting workbench task has an owned workspace");
                    (task_id, workspace.get())
                };
                let event = state.input.take_for(0).expect("workbench input slot").expect("queued input event");
                let record = InputEventRecord::from_event(event).to_bytes();
                let delivered = copy_user_out(state.tasks[0].root, state.ui_event_ptr, &record);
                state.tasks[0].context.rax = if delivered { 0 } else { (-14i64) as u64 };
                state.ui_waiting = false;
                state.ui_event_ptr = 0;
                state.active = 0;
                #[cfg(feature = "task-workspace-test")]
                {
                    assert_eq!(state.tasks[0].task_identity, task_id, "keyboard input changed task identity");
                    assert_eq!(state.coordinator.workspace_for(task_id).expect("same task workspace").get(), workspace_id,
                        "keyboard input changed workspace identity");
                    #[cfg(feature="m33-input-diagnostic")]
                    let _ = writeln!(Serial, "AIOS M33 INPUT WAIT WAKE slot=0 task={task_id} workspace={workspace_id} unicode={}",
                        event.unicode.map(u32::from).unwrap_or(0));
                }
                apic_write(state.apic_base, 0x320, 0x20040);
                switch_root(state.tasks[0].root);
                return &raw const state.tasks[0].context;
            }
            frame
        }
        0x40 => {
            apic_write(state.apic_base, 0xb0, 0);
            #[cfg(feature = "m33-audio-probe")]
            {
                super::pci_audio::tick();
                if !super::pci_audio::active() {
                    apic_write(state.apic_base, 0x320, 0x10000);
                }
            }
            frame
        }
        255 => frame,
        _ => panic!("unexpected ring-0 interrupt vector={vector:#x}"),
    }
}

#[unsafe(no_mangle)]
extern "win64" fn aios_dispatch(frame:*const Context)->*const Context {
    // The x86 interrupt gate disables interrupts. This experimental guest runs one vCPU.
    let state=unsafe{&mut *(&raw mut STATE)};
    let head=unsafe{frame.cast::<ContextHead>().read()};
    let vector=head.prefix[15];
    if head.cs&3==0 {
        #[cfg(feature = "m33-workbench")]
        { return input_idle_dispatch(state, frame, vector); }
        #[cfg(not(feature = "m33-workbench"))]
        panic!("kernel trap vector={vector:#x}");
    }
    if head.cs&3!=3 { panic!("invalid interrupt privilege level cs={:#x}",head.cs); }
    let incoming=unsafe{frame.read()};
    let who=state.active;
    #[cfg(feature = "package-store-test")]
    if unsafe { ptr::addr_of!(PACKAGE_CALL_ACTIVE).read() } {
        return package_provider_dispatch(state,incoming);
    }
    state.tasks[who].context=incoming;
    if state.phase2 { return init_dispatch(state,who,incoming); }
    if !state.seen[who] && incoming.vector==0x80 {
        state.seen[who]=true;
        let _=writeln!(Serial,"AIOS RING3 OK pid={who} cpl={}",incoming.cs&3);
    }
    match incoming.vector {
        0x40=>{
            apic_write(state.apic_base,0xb0,0);
            if state.tasks[who^1].alive {
                state.active=who^1;
                state.switches+=1;
                if state.switches<=4 { let _=writeln!(Serial,"AIOS TIMER SWITCH {} -> {} tick={}",who,state.active,state.switches); }
            }
        }
        13=>{
            assert!(who==0 && incoming.error==0 && incoming.rip==user_ip(&raw const aios_user_port));
            assert_eq!(state.protection,0);
            state.tasks[0].context.rip=user_ip(&raw const aios_user_after_port);
            state.protection=1;
            let _=writeln!(Serial,"AIOS USER IO DENIED");
        }
        14=>{
            let address:u64;
            unsafe{asm!("mov {}, cr2",out(reg) address,options(nomem,nostack,preserves_flags));}
            assert_eq!(who,0);
            if address==USER && incoming.rip==user_ip(&raw const aios_user_write_text) && incoming.error&7==7 {
                assert_eq!(state.protection,1);
                state.tasks[0].context.rip=user_ip(&raw const aios_user_after_write);
                state.protection=2;
                let _=writeln!(Serial,"AIOS USER TEXT WRITE DENIED");
            } else if address==USER+PAGE+16 && incoming.rip==address && incoming.error&0x1f==0x15 {
                assert_eq!(state.protection,2);
                state.tasks[0].context.rip=user_ip(&raw const aios_user_after_nx);
                state.tasks[0].context.rsp+=8; // Discard CALL return address from this fixed test.
                state.protection=3;
                let _=writeln!(Serial,"AIOS USER DATA EXEC DENIED");
            } else {
                assert!(address==SUPERVISOR_PROBE && incoming.error&7==5 && state.protection==3);
                state.tasks[0].alive=false; state.fault=true;
                let _=writeln!(Serial,"AIOS HW PF CONTAINED pid=0 addr={address:#x} error={:#x}",incoming.error);
                assert!(state.tasks[1].alive);
                state.active=1;
                switch_root(state.tasks[1].root);
                let retired=state.leases[0].take().unwrap();
                assert_ne!(active_root(),retired.addresses()[0]);
                let old_root=retired.addresses()[0];
                let old_data=retired.addresses()[5];
                let data_ptr=ptr::without_provenance::<u64>(old_data as usize);
                assert_eq!(unsafe{data_ptr.read_volatile()},0xa1050000);
                let pool=state.pool.as_mut().unwrap();
                let before=pool.available();
                pool.release(retired).unwrap();
                assert_eq!(pool.available(),before+7);
                let recycled=pool.acquire::<TASK_PAGES>(7).unwrap();
                assert_eq!(recycled.addresses()[0],old_root);
                assert_eq!(recycled.addresses()[5],old_data);
                for &addr in recycled.addresses() {
                    clear_frame(addr);
                    for i in 0..512 {
                        let word=ptr::without_provenance::<u64>(addr as usize+i*8);
                        assert_eq!(unsafe{word.read_volatile()},0);
                    }
                }
                pool.release(recycled).unwrap();
            }
        }
        0x80=>{
            let result=match incoming.rax {
                1=>match state.channel.send(who,incoming.rdi as usize,incoming.rsi){
                    Ok(())=>0,
                    Err(aios::ipc::Error::Denied)=>{if who==1{state.denied=true;}u64::MAX},
                    Err(aios::ipc::Error::Full)=>(-11i64) as u64,
                    Err(aios::ipc::Error::Closed)=>(-32i64) as u64,
                },
                2=>state.channel.recv(who).unwrap_or(None).unwrap_or(0),
                3=>state.switches,
                4=>u64::from(state.fault),
                5=>{
                    assert!(who==1 && incoming.rdi==0 && state.fault && state.denied
                        && state.elf_checked && state.seen==[true,true] && state.switches>=2);
                    state.channel.close(who);
                    switch_root(state.kernel_root);
                    let retired=state.leases[1].take().unwrap();
                    assert_ne!(active_root(),retired.addresses()[0]);
                    let pool=state.pool.as_mut().unwrap();
                    pool.release(retired).unwrap();
                    assert_eq!(pool.available(),POOL_PAGES);
                    let _=writeln!(Serial,"AIOS LIFE RECYCLE OK pool={} released_after_cr3_switch=2",pool.available());
                    let _=writeln!(Serial,"AIOS IPC AND PRIVATE MEMORY OK");
                    let _=writeln!(Serial,"AIOS M1 PASS switches={}",state.switches);
                    let _=writeln!(Serial,"AIOS M2.1 PASS");
                    return start_init(state);
                }
                6=>{
                    assert_eq!(who,1);
                    assert!(!state.elf_checked);
                    state.elf_checked=true;
                    let _=writeln!(Serial,"AIOS ELF USER DATA BSS OK");
                    0
                }
                _=>(-38i64) as u64,
            };
            state.tasks[who].context.rax=result;
        }
        _=>panic!("unexpected user trap vector={:#x} error={} rip={:#x}",incoming.vector,incoming.error,incoming.rip)
    }
    let next=&state.tasks[state.active];
    if state.active!=who { switch_root(next.root); }
    &raw const next.context
}

fn start_init(state:&mut State)->*const Context {
    #[cfg(feature = "task-workspace-test")]
    let task_identity = {
        let workspace = WorkspaceId::from_kernel(11).expect("workspace A");
        let limits = TaskLimits::new((TASK_PAGES * 2) as u32, 4096, 2, 8);
        #[cfg(feature = "approval-recovery-test")]
        {
            let image_hash: [u8; 32] = Sha256::digest(state.boot_apps[0]).into();
            let recovered = super::ata::approval_recovered(workspace.get(), workspace.get())
                .expect("read durable approval workflow");
            if let Some(snapshot) = recovered {
                assert_eq!(snapshot.image_sha256(), &image_hash, "workflow image changed");
                assert_eq!(snapshot.resume_point_id(), 8, "workflow resume point changed");
                match snapshot.recovered_state() {
                    RecoveredState::State(WorkflowState::AwaitingApproval) => {
                        let identity = state.coordinator.restore_from_workflow(
                            workspace, &snapshot, limits, &image_hash, 8,
                        ).expect("restore approval task").expect("pending workflow task");
                        assert_eq!(state.coordinator.status(identity).expect("restored status"), TaskStatus::AwaitingApproval);
                        super::ata::approval_approve_task(&mut state.coordinator, identity)
                            .expect("explicit test supervisor approval");
                        assert_eq!(state.coordinator.dispatch_next().expect("dispatch approved task"), Some(identity));
                        state.approval_mode = 1;
                        let _ = writeln!(Serial, "AIOS AR5 APPROVAL RESTORED task={identity} workspace=11 resume=8 supervisor=approved");
                        identity
                    }
                    RecoveredState::State(WorkflowState::Receipt) => {
                        assert!(state.coordinator.restore_from_workflow(
                            workspace, &snapshot, limits, &image_hash, 8,
                        ).expect("validate terminal workflow").is_none());
                        let identity = state.coordinator.submit_in_workspace(workspace, limits)
                            .expect("submit receipt replay task");
                        assert_eq!(state.coordinator.dispatch_next().expect("dispatch receipt replay"), Some(identity));
                        state.approval_mode = 2;
                        let _ = writeln!(Serial, "AIOS AR5 RECEIPT RESTORED task={identity} workspace=11");
                        identity
                    }
                    RecoveredState::Unknown => {
                        let identity = state.coordinator.restore_from_workflow(
                            workspace, &snapshot, limits, &image_hash, 8,
                        ).expect("restore unknown workflow").expect("recovery-required task");
                        assert_eq!(state.coordinator.status(identity).expect("recovery status"), TaskStatus::RecoveryRequired);
                        let mut adapter = Ar5EffectAdapter(&mut state.effect_invocations);
                        match super::ata::approval_dispatch(workspace.get(), workspace.get(), &mut adapter)
                            .expect("unknown effect must remain inspectable") {
                            ActionOutcome::Unknown(_) => {}
                            ActionOutcome::Receipt(_) => panic!("unknown dispatch unexpectedly became a receipt"),
                        }
                        assert_eq!(state.effect_invocations, 0, "unknown effect must not be retried");
                        let _ = writeln!(Serial, "AIOS AR5 UNKNOWN NO RETRY adapter_invocations=0 workspace=11");
                        ar5_qemu_exit();
                    }
                    other => panic!("unexpected AR5 recovery state: {other:?}"),
                }
            } else {
                let identity = state.coordinator.submit_in_workspace(workspace, limits)
                    .expect("submit task A");
                assert_eq!(state.coordinator.dispatch_next().expect("dispatch task A"), Some(identity));
                identity
            }
        }
        #[cfg(not(feature = "approval-recovery-test"))]
        {
            let identity = state.coordinator.submit_in_workspace(workspace, limits)
                .expect("submit task A");
            assert_eq!(state.coordinator.dispatch_next().expect("dispatch task A"), Some(identity));
            identity
        }
    };
    let pool=state.pool.as_mut().unwrap();
    assert_eq!(pool.available(),POOL_PAGES);
    let image=Image::parse(state.boot_apps[0]).expect("boot supervisor ELF");
    let (mut task, lease)=elf_process(pool,state.kernel_tables,&image,0).expect("boot supervisor frames");
    #[cfg(feature = "task-workspace-test")]
    state.coordinator.directory_mut().reserve_frames(task_identity, lease.addresses().len() as u32)
        .expect("task A frame quota");
    #[cfg(feature = "package-store-test")]
    { task.package_identity = PACKAGE_INSTALLER_ID; }
    #[cfg(feature = "task-workspace-test")]
    { task.task_identity = task_identity; }
    #[cfg(feature = "task-workspace-test")]
    { task.context.r15 = task_identity; }
    #[cfg(feature = "approval-recovery-test")]
    { task.context.r9 = u64::from(state.approval_mode); }
    state.init_pool=pool.available();
    state.phase2=true;
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
    { state.a_relaunched=false; state.a_relaunch_verified=false; }
    state.tasks=[task,EMPTY];
    #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
    { state.tasks[0].workspace=11; }
    state.leases=[Some(lease),None];
    state.active=0;
    #[cfg(feature = "m33-workbench")]
    {
        enable_keyboard_irq(state);
        let _ = writeln!(Serial, "AIOS M33 INPUT IRQ READY vector=0x21");
        #[cfg(feature = "m33-audio-probe")]
        super::pci_audio::probe();
    }
    switch_root(task.root);
    &raw const state.tasks[0].context
}

#[cfg(any(feature="file-workspace-test",feature="package-store-test"))]
fn user_physical(root:u64,address:u64,writable:bool)->Option<usize> {
    if address<USER || address>=USER+512*PAGE { return None; }
    let mut table=root;
    for shift in [39,30,21,12] {
        let index=(address>>shift)&511;
        let entry=unsafe { ptr::without_provenance::<u64>((table+index*8) as usize).read_volatile() };
        if entry&(P|US)!=P|US || (writable && entry&RW==0) || entry&HUGE!=0 { return None; }
        table=entry&0x000f_ffff_ffff_f000;
    }
    Some((table+(address&(PAGE-1))) as usize)
}

#[cfg(any(feature="file-workspace-test",feature="package-store-test"))]
fn user_range(root:u64,address:u64,len:usize,writable:bool)->bool {
    if len==0 { return true; }
    let Some(end)=address.checked_add(len as u64) else { return false; };
    if address<USER || end>USER+512*PAGE { return false; }
    let mut page=address&!(PAGE-1);
    while page<end {
        if user_physical(root,page,writable).is_none() { return false; }
        page+=PAGE;
    }
    true
}

#[cfg(any(feature="file-workspace-test",feature="package-store-test"))]
fn copy_user_in(root:u64,address:u64,out:&mut [u8])->bool {
    if !user_range(root,address,out.len(),false) { return false; }
    for (i,byte) in out.iter_mut().enumerate() {
        let phys=user_physical(root,address+i as u64,false).unwrap();
        *byte=unsafe { ptr::without_provenance::<u8>(phys).read_volatile() };
    }
    true
}

#[cfg(any(feature="file-workspace-test",feature="package-store-test"))]
fn copy_user_out(root:u64,address:u64,data:&[u8])->bool {
    if !user_range(root,address,data.len(),true) { return false; }
    for (i,&byte) in data.iter().enumerate() {
        let phys=user_physical(root,address+i as u64,true).unwrap();
        unsafe { ptr::without_provenance_mut::<u8>(phys).write_volatile(byte); }
    }
    true
}

#[cfg(feature = "package-store-test")]
struct KernelUserMemory { root: u64 }

#[cfg(feature = "package-store-test")]
impl aios::package_service::UserMemory for KernelUserMemory {
    fn read_user(&mut self, address: u64, destination: &mut [u8]) -> bool {
        copy_user_in(self.root, address, destination)
    }
    fn write_user(&mut self, address: u64, source: &[u8]) -> bool {
        copy_user_out(self.root, address, source)
    }
}

#[cfg(feature = "package-store-test")]
fn initialize_package_service(source_bytes: &'static [u8]) {
    let source = aios::package_catalog::PackageCatalog::parse(source_bytes)
        .expect("signed package catalog in boot bundle");
    assert_eq!(source.len(), 2, "acceptance image requires two package fixtures");
    let disk = super::ata::PackageDisk::probe().expect("dedicated package VMDK");
    let disk_slot = ptr::addr_of_mut!(PACKAGE_DISK);
    unsafe { (*disk_slot).write(disk); }
    let disk: &'static mut super::ata::PackageDisk = unsafe { (*disk_slot).assume_init_mut() };
    let scratch_ptr = ptr::addr_of_mut!(PACKAGE_SCRATCH);
    let scratch: &'static mut [u8; aios::package_format::MAX_PACKAGE_BYTES] = unsafe { &mut *scratch_ptr };
    let store = aios::package_store::PackageStore::new(disk, PACKAGE_INSTALLER_ID, scratch)
        .expect("package region inside dedicated VMDK");
    let policy = aios::package_policy::PackagePolicy::new(1, &PACKAGE_SCHEMAS, &PACKAGE_GRANTS);
    let service = aios::package_service::PackageService::new(
        store,
        PACKAGE_INSTALLER_ID,
        source,
        aios::package_signature::TrustStore::test_store(),
        policy,
    );
    unsafe { ptr::addr_of_mut!(PACKAGE_SERVICE).write(MaybeUninit::new(service)); }
    let _ = writeln!(Serial, "AIOS PACKAGE STORE READY range=256..2303 source_packages={}", source.len());
    let inventory = unsafe {
        (&mut *ptr::addr_of_mut!(PACKAGE_SERVICE)).assume_init_mut().store_mut()
            .list_installed(PACKAGE_INSTALLER_ID).expect("package store inventory")
    };
    let _ = writeln!(Serial,"AIOS PACKAGE STORE INVENTORY generation={} count={}",inventory.generation(),inventory.len());
}

#[cfg(feature = "package-store-test")]
fn ensure_package_registry() -> Result<(), aios::capability_registry::RegistryError> {
    use aios::capability_registry::{CapabilityRegistry, RegistryError};
    if unsafe { ptr::addr_of!(PACKAGE_REGISTRY_READY).read() } { return Ok(()); }
    let policy = aios::package_policy::PackagePolicy::new(1, &PACKAGE_SCHEMAS, &PACKAGE_GRANTS);
    let mut registry = unsafe {
        let service = (&mut *ptr::addr_of_mut!(PACKAGE_SERVICE)).assume_init_mut();
        CapabilityRegistry::discover(
            service.store_mut(),
            &aios::package_signature::TrustStore::test_store(),
            &policy,
        )?
    };
    #[cfg(feature = "task-workspace-test")]
    {
        let app = aios::package_store::AppId::parse("org.example.alpha").expect("static alpha id");
        registry.bind_app_workspace(app, WorkspaceId::from_kernel(11).expect("workspace A"))?;
        registry.bind_app_workspace(app, WorkspaceId::from_kernel(22).expect("workspace B"))?;
        let beta = aios::package_store::AppId::parse("org.example.beta").expect("static beta id");
        match registry.bind_app_task(beta, PACKAGE_BETA_ID) {
            Ok(()) | Err(RegistryError::NotFound) => {}
            Err(error) => return Err(error),
        }
    }
    #[cfg(not(feature = "task-workspace-test"))]
    for (app, identity) in [("org.example.alpha", PACKAGE_INSTALLER_ID), ("org.example.beta", PACKAGE_BETA_ID)] {
        let app_id = aios::package_store::AppId::parse(app).expect("static app id");
        match registry.bind_app_task(app_id, identity) {
            Ok(()) | Err(RegistryError::NotFound) => {},
            Err(error) => return Err(error),
        }
    }
    let generation = registry.generation();
    unsafe {
        (*ptr::addr_of_mut!(PACKAGE_REGISTRY)).write(registry);
        ptr::addr_of_mut!(PACKAGE_REGISTRY_READY).write(true);
    }
    let _ = writeln!(Serial, "AIOS PACKAGE REGISTRY READY generation={generation}");
    Ok(())
}

#[cfg(feature = "package-store-test")]
fn user_app_id(root: u64, address: u64) -> Option<aios::package_store::AppId> {
    let mut bytes = [0u8; 33];
    let mut length = None;
    for index in 0..bytes.len() {
        if !copy_user_in(root, address.checked_add(index as u64)?, &mut bytes[index..index + 1]) { return None; }
        if bytes[index] == 0 { length = Some(index); break; }
    }
    let length = length?;
    let app = core::str::from_utf8(&bytes[..length]).ok()?;
    aios::package_store::AppId::parse(app).ok()
}

#[cfg(feature = "package-store-test")]
fn invoke_errno(error: aios::package_loader::InvokeError) -> i64 {
    use aios::{capability_registry::RegistryError, package_loader::InvokeError};
    match error {
        InvokeError::Registry(RegistryError::NotFound) => -2,
        InvokeError::Registry(RegistryError::CallerDenied | RegistryError::PolicyDenied)
        | InvokeError::PolicyDenied
        | InvokeError::Signature(_) => -13,
        InvokeError::InputTooLarge | InvokeError::OutputTooLarge | InvokeError::SchemaMismatch
        | InvokeError::InvalidElf | InvokeError::BadEntrypoint => -22,
        InvokeError::Registry(RegistryError::StaleGeneration) | InvokeError::PackageChanged => -116,
        InvokeError::Registry(_) | InvokeError::Store(_) => -5,
        InvokeError::OutputTooSmall | InvokeError::OutputOverflow | InvokeError::ProviderFailed => -5,
    }
}

#[cfg(feature = "package-store-test")]
fn start_package_call(state: &mut State, who: usize, ctx: Context) -> Result<*const Context, i64> {
    use aios::package_loader::{CapabilityRequest, PackageLoader, CAPABILITY_REQUEST_BYTES, MAX_CAPABILITY_IO_BYTES};
    let root = state.tasks[who].root;
    #[cfg(feature = "task-workspace-test")]
    let caller = state.tasks[who].task_identity;
    #[cfg(not(feature = "task-workspace-test"))]
    let caller = state.tasks[who].package_identity;
    if caller == 0 { return Err(-13); }
    #[cfg(feature = "task-workspace-test")]
    let workspace = state.coordinator.workspace_for(caller).map_err(|_| -13i64)?;
    let mut cap_bytes = [0u8; 33];
    let mut cap_length = None;
    for index in 0..cap_bytes.len() {
        if !copy_user_in(root, ctx.rdi.checked_add(index as u64).ok_or(-14)?, &mut cap_bytes[index..index + 1]) { return Err(-14); }
        if cap_bytes[index] == 0 { cap_length = Some(index); break; }
    }
    let cap_length = cap_length.ok_or(-22i64)?;
    let capability = core::str::from_utf8(&cap_bytes[..cap_length]).map_err(|_| -22i64)?;
    if capability.is_empty() || !capability.as_bytes().iter().all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'_' | b'-')) {
        return Err(-22);
    }
    let input_len = usize::try_from(ctx.r8).map_err(|_| -22i64)?;
    let output_capacity = usize::try_from(ctx.r10).map_err(|_| -22i64)?;
    if input_len > MAX_CAPABILITY_IO_BYTES || output_capacity == 0 || output_capacity > MAX_CAPABILITY_IO_BYTES { return Err(-22); }
    if !user_range(root, ctx.r9, output_capacity, true) { return Err(-14); }
    let mut request_bytes = [0u8; CAPABILITY_REQUEST_BYTES];
    if !copy_user_in(root, ctx.rsi, &mut request_bytes) { return Err(-14); }
    let request = CapabilityRequest::decode(&request_bytes).map_err(invoke_errno)?;
    let mut input = [0u8; MAX_CAPABILITY_IO_BYTES];
    if !copy_user_in(root, ctx.rdx, &mut input[..input_len]) { return Err(-14); }
    ensure_package_registry().map_err(|error| invoke_errno(aios::package_loader::InvokeError::Registry(error)))?;

    #[cfg(feature = "task-workspace-test")]
    state.coordinator.directory_mut().charge_capability_call(caller).map_err(|_| -11i64)?;
    let prepared = unsafe {
        let service = (&mut *ptr::addr_of_mut!(PACKAGE_SERVICE)).assume_init_mut();
        let registry = (&*ptr::addr_of!(PACKAGE_REGISTRY)).assume_init_ref();
        let policy = aios::package_policy::PackagePolicy::new(1, &PACKAGE_SCHEMAS, &PACKAGE_GRANTS);
        #[cfg(feature = "task-workspace-test")]
        let prepared = PackageLoader::prepare_for_task(
            service.store_mut(), registry, state.coordinator.directory(),
            &aios::package_signature::TrustStore::test_store(), &policy,
            caller, capability, request,
        ).map_err(invoke_errno)?;
        #[cfg(not(feature = "task-workspace-test"))]
        let prepared = PackageLoader::prepare(
            service.store_mut(), registry, &aios::package_signature::TrustStore::test_store(),
            &policy, caller, capability, request,
        ).map_err(invoke_errno)?;
        prepared
    };
    let handle = prepared.handle;
    let (mut task, lease) = {
        let pool = state.pool.as_mut().unwrap();
        elf_package_process(pool, state.kernel_tables, &prepared.image, &input[..input_len], output_capacity)
    }.map_err(|_| -12i64)?;
    #[cfg(feature = "task-workspace-test")]
    if state.coordinator.directory_mut().reserve_frames(caller, lease.addresses().len() as u32).is_err() {
        state.pool.as_mut().unwrap().release(lease).expect("release provider frames after quota rejection");
        return Err(-11);
    }
    #[cfg(feature = "task-workspace-test")]
    { task.context.r15 = workspace.get(); }
    unsafe {
        (*ptr::addr_of_mut!(PACKAGE_PROVIDER_TASK)).write(task);
        ptr::addr_of_mut!(PACKAGE_PROVIDER_LEASE).write(Some(lease));
        ptr::addr_of_mut!(PACKAGE_CALL_SLOT).write(who);
        ptr::addr_of_mut!(PACKAGE_CALL_OUTPUT).write(ctx.r9);
        ptr::addr_of_mut!(PACKAGE_CALL_OUTPUT_CAPACITY).write(output_capacity);
        (*ptr::addr_of_mut!(PACKAGE_CALL_HANDLE)).write(handle);
        ptr::addr_of_mut!(PACKAGE_CALL_ACTIVE).write(true);
    }
    let _ = writeln!(Serial, "AIOS PACKAGE INVOKE START caller={caller} app={} capability={} generation={}", handle.app_id(), handle.capability_id(), handle.generation());
    #[cfg(feature = "task-workspace-test")]
    let _ = writeln!(Serial, "AIOS TASK PROVIDER task={caller} workspace={} app={} capability={}", workspace.get(), handle.app_id(), handle.capability_id());
    let provider = unsafe { (*ptr::addr_of!(PACKAGE_PROVIDER_TASK)).assume_init_ref() };
    switch_root(provider.root);
    Ok(&raw const provider.context)
}

#[cfg(feature = "package-store-test")]
fn finish_package_call(state: &mut State, result: i64) -> *const Context {
    let slot = unsafe { ptr::addr_of!(PACKAGE_CALL_SLOT).read() };
    switch_root(state.tasks[slot].root);
    let lease = unsafe { (*ptr::addr_of_mut!(PACKAGE_PROVIDER_LEASE)).take().expect("active provider lease") };
    #[cfg(feature = "task-workspace-test")]
    let (caller, pages) = (state.tasks[slot].task_identity, lease.addresses().len() as u32);
    state.pool.as_mut().unwrap().release(lease).expect("provider frames release after CR3 switch");
    #[cfg(feature = "task-workspace-test")]
    state.coordinator.directory_mut().release_frames(caller, pages).expect("release provider frame quota");
    unsafe { ptr::addr_of_mut!(PACKAGE_CALL_ACTIVE).write(false); }
    state.tasks[slot].context.rax = result as u64;
    &raw const state.tasks[slot].context
}

#[cfg(feature = "package-store-test")]
fn package_provider_dispatch(state: &mut State, incoming: Context) -> *const Context {
    let provider = unsafe { (&mut *ptr::addr_of_mut!(PACKAGE_PROVIDER_TASK)).assume_init_mut() };
    provider.context = incoming;
    if matches!(incoming.vector,0x21 | 0x2c) {
        desktop_irq(state,incoming.vector);
        return &raw const provider.context;
    }
    if incoming.vector == 0x40 {
        apic_write(state.apic_base,0xb0,0);
        #[cfg(feature = "m33-audio-probe")]
        super::pci_audio::tick();
        return &raw const provider.context;
    }
    if incoming.vector == 0x80 && incoming.rax == 32 {
        let produced = match usize::try_from(incoming.rdi) { Ok(length) => length, Err(_) => return finish_package_call(state,-75) };
        let capacity = unsafe { ptr::addr_of!(PACKAGE_CALL_OUTPUT_CAPACITY).read() };
        if produced > capacity || produced > aios::package_loader::MAX_CAPABILITY_IO_BYTES { return finish_package_call(state,-75); }
        let mut output = [0u8; aios::package_loader::MAX_CAPABILITY_IO_BYTES];
        if !copy_user_in(provider.root,PROVIDER_OUTPUT,&mut output[..produced]) { return finish_package_call(state,-14); }
        let slot = unsafe { ptr::addr_of!(PACKAGE_CALL_SLOT).read() };
        let destination = unsafe { ptr::addr_of!(PACKAGE_CALL_OUTPUT).read() };
        if !copy_user_out(state.tasks[slot].root,destination,&output[..produced]) { return finish_package_call(state,-14); }
        let handle = unsafe { (*ptr::addr_of!(PACKAGE_CALL_HANDLE)).assume_init_ref() };
        let _ = writeln!(Serial,"AIOS PACKAGE INVOKE PASS app={} capability={} bytes={produced}",handle.app_id(),handle.capability_id());
        return finish_package_call(state,produced as i64);
    }
    let _ = writeln!(Serial,"AIOS PACKAGE PROVIDER FAULT vector={} rip={:#x}",incoming.vector,incoming.rip);
    finish_package_call(state,-5)
}

#[cfg(feature="file-workspace-test")]
fn file_dispatch(state:&State,who:usize,ctx:Context)->i64 {
    if ctx.rax==22 { return super::ata::file_ready(); }
    #[cfg(feature="task-workspace-test")]
    let caller=state.coordinator.workspace_for(state.tasks[who].task_identity).map(|workspace|workspace.get()).unwrap_or(0);
    #[cfg(not(feature="task-workspace-test"))]
    let caller=state.tasks[who].workspace;
    if caller==0 || caller!=ctx.rdi { return -1; }
    if ctx.rdx==0 || ctx.rdx>32 || ctx.r8>2048 || ctx.r9>u32::MAX as u64 { return -22; }
    if ctx.rax==19 && ctx.r8>512 { return -22; }
    if ctx.rax==20 && ctx.r8<264 { return -34; }
    if ctx.rax==21 && ctx.r8!=0 { return -22; }
    let root=state.tasks[who].root;
    let mut path_bytes=[0u8;32];
    if !copy_user_in(root,ctx.rsi,&mut path_bytes[..ctx.rdx as usize]) { return -14; }
    let Ok(path)=core::str::from_utf8(&path_bytes[..ctx.rdx as usize]) else { return -22; };
    let length=ctx.r8 as usize;
    if ctx.rax!=21 && !user_range(root,ctx.r10,length,ctx.rax!=18) { return -14; }
    let mut data=[0u8;2048];
    if ctx.rax==18 && !copy_user_in(root,ctx.r10,&mut data[..length]) { return -14; }
    // The workbench create operation never replaces existing user data.
    // Keep the normal task write ABI for other clients and builds.
    let op=if cfg!(feature="m33-workbench") && who==0 && ctx.rax==18 && ctx.r9==1 {17}else{ctx.rax};
    let result=super::ata::file_call(caller,ctx.rdi,op,path,&mut data[..length],ctx.r9 as u32);
    if result>=0 && (ctx.rax==19 || ctx.rax==20) {
        let produced=if ctx.rax==20 { 264 } else { result as usize };
        if !copy_user_out(root,ctx.r10,&data[..produced]) { return -14; }
    }
    result
}

#[cfg(feature = "task-workspace-test")]
fn coordinator_yield(state: &mut State, who: usize) -> *const Context {
    let identity = state.tasks[who].task_identity;
    state.coordinator.yield_task(identity).expect("running task yields once");
    let next_identity = state.coordinator.dispatch_next().expect("single CPU scheduler").expect("runnable task");
    let next = state.tasks.iter().position(|task| task.alive && task.task_identity == next_identity)
        .expect("coordinator task has a ring context");
    state.active = next;
    state.switches += 1;
    if next != who {
        let _ = writeln!(Serial, "AIOS TASK SWITCH {} -> {} task={} tick={}", who, next, next_identity, state.switches);
        switch_root(state.tasks[next].root);
    }
    &raw const state.tasks[next].context
}

#[cfg(feature = "task-workspace-test")]
fn task_file_call(state: &mut State, who: usize, ctx: Context) -> i64 {
    let task = state.tasks[who].task_identity;
    let workspace = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace.get(),
        Err(_) => return -1,
    };
    let operation = ctx.rdi;
    if !(18..=22).contains(&operation) { return -38; }

    let projected = if operation == 18 {
        if ctx.rdx == 0 || ctx.rdx > 32 { return -22; }
        let mut bytes = [0u8; 32];
        if !copy_user_in(state.tasks[who].root, ctx.rsi, &mut bytes[..ctx.rdx as usize]) { return -14; }
        let Ok(path) = core::str::from_utf8(&bytes[..ctx.rdx as usize]) else { return -22; };
        let projected = match super::ata::file_projected_bytes(workspace, path, ctx.r8) {
            Ok(bytes) => bytes,
            Err(error) => return error,
        };
        if state.coordinator.directory().check_file_bytes(task, projected).is_err() { return -28; }
        Some(projected)
    } else { None };

    let mut scoped = ctx;
    scoped.rax = operation;
    scoped.rdi = workspace;
    let result = file_dispatch(state, who, scoped);
    if result < 0 { return result; }

    let usage = if operation == 18 {
        projected.expect("write preflight computed")
    } else if operation == 21 {
        match super::ata::file_total_bytes(workspace) {
            Ok(bytes) => bytes,
            Err(error) => return error,
        }
    } else {
        return result;
    };
    if state.coordinator.directory_mut().set_file_bytes(task, usage).is_err() { return -28; }
    result
}

#[cfg(feature = "task-workspace-test")]
const TASK_WEB_ABI_BYTES: usize = 72;
#[cfg(feature = "task-workspace-test")]
const TASK_WEB_PAGE_A: &[u8] = b"<html><table><tr><th>item</th><th>count</th></tr><tr><td>alpha</td><td>3</td></tr></table></html>";
#[cfg(feature = "task-workspace-test")]
const TASK_WEB_PAGE_B: &[u8] = b"<html><table><tr><th>item</th><th>count</th></tr><tr><td>beta</td><td>7</td></tr></table></html>";

#[cfg(feature = "task-workspace-test")]
struct TaskFixtureFetcher;

#[cfg(feature = "task-workspace-test")]
impl PageFetcher for TaskFixtureFetcher {
    fn fetch(
        &mut self,
        workspace: WorkspaceId,
        url: &str,
        cookie: &[u8],
        output: &mut [u8],
    ) -> Result<usize, FetchError> {
        if url != "https://fixture.test/table" { return Err(FetchError::InvalidResponse); }
        let page = match (workspace.get(), cookie) {
            (11, b"auth=A") => TASK_WEB_PAGE_A,
            (22, b"auth=B") => TASK_WEB_PAGE_B,
            _ => return Err(FetchError::InvalidResponse),
        };
        if output.len() < page.len() { return Err(FetchError::ResponseTooLarge); }
        output[..page.len()].copy_from_slice(page);
        Ok(page.len())
    }
}

#[cfg(feature = "task-workspace-test")]
fn task_workspace_errno(error: task_workspace::Error) -> i64 {
    match error {
        task_workspace::Error::NotFound => -2,
        task_workspace::Error::QuotaExceeded | task_workspace::Error::Capacity
        | task_workspace::Error::WorkspaceInUse | task_workspace::Error::TaskIdExhausted => -11,
        task_workspace::Error::InvalidIdentity | task_workspace::Error::InvalidRelease => -22,
    }
}

#[cfg(feature = "task-workspace-test")]
fn task_session_errno(error: BrowserSessionError) -> i64 {
    match error {
        BrowserSessionError::Task(error) => task_workspace_errno(error),
        BrowserSessionError::AccessDenied => -13,
        BrowserSessionError::NotFound => -2,
        BrowserSessionError::AlreadyOpen => -17,
        BrowserSessionError::Capacity | BrowserSessionError::QuotaExceeded => -11,
        BrowserSessionError::InvalidSession | BrowserSessionError::InvalidOrigin => -22,
        BrowserSessionError::TooLarge => -90,
        BrowserSessionError::BufferTooSmall => -75,
    }
}

#[cfg(feature = "task-workspace-test")]
fn task_web_errno(error: TaskWebError) -> i64 {
    match error {
        TaskWebError::Web(web_page::Error::Task(error)) => task_workspace_errno(error),
        TaskWebError::Web(web_page::Error::Session(error)) => task_session_errno(error),
        TaskWebError::Web(web_page::Error::QuotaExceeded) => -11,
        TaskWebError::Web(web_page::Error::InvalidUrl) => -22,
        TaskWebError::Web(web_page::Error::Fetch(_)) => -5,
        TaskWebError::Web(web_page::Error::ResponseTooLarge | web_page::Error::BufferTooSmall) => -75,
        TaskWebError::Table(_) => -22,
        TaskWebError::Output(aios::task_outputs::Error::Task(error)) => task_workspace_errno(error),
        TaskWebError::Output(aios::task_outputs::Error::QuotaExceeded) => -11,
        TaskWebError::Output(aios::task_outputs::Error::BufferTooSmall) => -75,
        TaskWebError::Output(aios::task_outputs::Error::Table(_)) => -22,
    }
}

#[cfg(feature = "task-workspace-test")]
fn trap_stack_high_water() -> (usize, bool) {
    let base = (&raw const TRAP_STACK).cast::<u8>();
    let mut guard_ok = true;
    for offset in 0..TRAP_STACK_GUARD_BYTES {
        if unsafe { ptr::read_volatile(base.add(offset)) } != TRAP_STACK_GUARD {
            guard_ok = false;
            break;
        }
    }
    let stack = unsafe { base.add(TRAP_STACK_GUARD_BYTES) };
    let mut first_used = TRAP_STACK_BYTES;
    for offset in 0..TRAP_STACK_BYTES {
        if unsafe { ptr::read_volatile(stack.add(offset)) } != TRAP_STACK_FILL {
            first_used = offset;
            break;
        }
    }
    (TRAP_STACK_BYTES - first_used, guard_ok)
}

#[cfg(feature = "task-workspace-test")]
fn task_web_capture(state: &mut State, who: usize, ctx: Context) -> Result<ArtifactLengths, i64> {
    let root = state.tasks[who].root;
    let task = state.tasks[who].task_identity;
    let url_length = usize::try_from(ctx.rdx).map_err(|_| -22i64)?;
    let title_length = usize::try_from(ctx.r9).map_err(|_| -22i64)?;
    if url_length == 0 || url_length > MAX_URL_BYTES || title_length == 0 || title_length > 128 {
        return Err(-22);
    }
    let mut url_bytes = [0u8; MAX_URL_BYTES];
    let mut title_bytes = [0u8; 128];
    if !copy_user_in(root, ctx.rsi, &mut url_bytes[..url_length])
        || !copy_user_in(root, ctx.r8, &mut title_bytes[..title_length])
    {
        return Err(-14);
    }
    let url = core::str::from_utf8(&url_bytes[..url_length]).map_err(|_| -22i64)?;
    let title = core::str::from_utf8(&title_bytes[..title_length]).map_err(|_| -22i64)?;

    if !user_range(root, ctx.r10, TASK_WEB_ABI_BYTES, true) { return Err(-14); }
    let mut encoded = [0u8; TASK_WEB_ABI_BYTES];
    if !copy_user_in(root, ctx.r10, &mut encoded) { return Err(-14); }
    let mut fields = [0u64; 9];
    for (index, field) in fields.iter_mut().enumerate() {
        let offset = index * 8;
        *field = u64::from_le_bytes(encoded[offset..offset + 8].try_into().unwrap());
    }
    let page_capacity = usize::try_from(fields[1]).map_err(|_| -22i64)?;
    let csv_capacity = usize::try_from(fields[4]).map_err(|_| -22i64)?;
    let document_capacity = usize::try_from(fields[7]).map_err(|_| -22i64)?;
    if page_capacity == 0 || page_capacity > MAX_PAGE_BYTES
        || csv_capacity == 0 || csv_capacity > MAX_RENDERED_BYTES
        || document_capacity == 0 || document_capacity > MAX_RENDERED_BYTES
    {
        return Err(-22);
    }
    if !user_range(root, fields[0], page_capacity, true)
        || !user_range(root, fields[3], csv_capacity, true)
        || !user_range(root, fields[6], document_capacity, true)
    {
        return Err(-14);
    }

    let mut page = [0u8; MAX_PAGE_BYTES];
    let mut csv = [0u8; MAX_RENDERED_BYTES];
    let mut document = [0u8; MAX_RENDERED_BYTES];
    let artifacts = TaskPageWorkflow::capture(
        state.coordinator.directory_mut(),
        &state.sessions,
        &mut TaskFixtureFetcher,
        task,
        ctx.rdi,
        url,
        title,
        &mut page[..page_capacity],
        &mut csv[..csv_capacity],
        &mut document[..document_capacity],
    ).map_err(task_web_errno)?;
    let (stack_peak, guard_ok) = trap_stack_high_water();
    assert!(guard_ok, "ring 0 trap stack guard was overwritten");
    assert!(stack_peak < TRAP_STACK_BYTES, "ring 0 trap stack exhausted");
    let _ = writeln!(Serial, "AIOS TRAP STACK PASS capacity={} guard={} peak={stack_peak}",
        TRAP_STACK_BYTES, TRAP_STACK_GUARD_BYTES);
    if !copy_user_out(root, fields[0], &page[..artifacts.page_bytes])
        || !copy_user_out(root, fields[3], &csv[..artifacts.csv_bytes])
        || !copy_user_out(root, fields[6], &document[..artifacts.document_bytes])
    {
        return Err(-14);
    }
    fields[2] = artifacts.page_bytes as u64;
    fields[5] = artifacts.csv_bytes as u64;
    fields[8] = artifacts.document_bytes as u64;
    for (index, field) in fields.iter().enumerate() {
        let offset = index * 8;
        encoded[offset..offset + 8].copy_from_slice(&field.to_le_bytes());
    }
    if !copy_user_out(root, ctx.r10, &encoded) { return Err(-14); }
    Ok(artifacts)
}

#[cfg(feature = "task-workspace-test")]
fn task_web_syscall(state: &mut State, who: usize, ctx: Context) -> Option<i64> {
    let task = state.tasks[who].task_identity;
    let workspace = state.coordinator.workspace_for(task).ok()?.get();
    let result = match ctx.rax {
        43 => state.sessions.open(state.coordinator.directory_mut(), task, ctx.rdi)
            .map(|()| 0).map_err(task_session_errno),
        44 => {
            let origin_length = usize::try_from(ctx.rdx).ok()?;
            let cookie_length = usize::try_from(ctx.r8).ok()?;
            if origin_length == 0 || origin_length > aios::browser_sessions::MAX_ORIGIN_BYTES
                || cookie_length > aios::browser_sessions::MAX_COOKIE_BYTES
            {
                Err(-22)
            } else {
                let mut origin_bytes = [0u8; aios::browser_sessions::MAX_ORIGIN_BYTES];
                let mut cookie = [0u8; aios::browser_sessions::MAX_COOKIE_BYTES];
                if !copy_user_in(state.tasks[who].root, ctx.rsi, &mut origin_bytes[..origin_length])
                    || !copy_user_in(state.tasks[who].root, ctx.r10, &mut cookie[..cookie_length])
                {
                    Err(-14)
                } else if let Ok(origin) = core::str::from_utf8(&origin_bytes[..origin_length]) {
                    state.sessions.set_cookie(
                        state.coordinator.directory(), task, ctx.rdi, origin, &cookie[..cookie_length],
                    ).map(|()| 0).map_err(task_session_errno)
                } else {
                    Err(-22)
                }
            }
        }
        45 => match task_web_capture(state, who, ctx) {
            Ok(lengths) => {
                let _ = writeln!(Serial, "AIOS TASK WEB CAPTURE task={task} workspace={workspace} session={} page={} csv={} document={}",
                    ctx.rdi, lengths.page_bytes, lengths.csv_bytes, lengths.document_bytes);
                Ok(0)
            }
            Err(error) => {
                let _ = writeln!(Serial, "AIOS TASK WEB DENIED task={task} workspace={workspace} session={} result={error}", ctx.rdi);
                Err(error)
            }
        },
        _ => return None,
    };
    match result {
        Ok(value) => {
            if ctx.rax == 43 {
                let _ = writeln!(Serial, "AIOS TASK BROWSER OPEN task={task} workspace={workspace} session={}", ctx.rdi);
            } else if ctx.rax == 44 {
                let _ = writeln!(Serial, "AIOS TASK BROWSER COOKIE task={task} workspace={workspace} session={} result=0", ctx.rdi);
            }
            Some(value)
        }
        Err(error) => Some(error),
    }
}

#[cfg(feature = "approval-recovery-test")]
fn approval_syscall(state: &mut State, who: usize, ctx: Context) -> *const Context {
    let task = state.tasks[who].task_identity;
    let caller = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace.get(),
        Err(_) => {
            state.tasks[who].context.rax = (-1i64) as u64;
            return &raw const state.tasks[who].context;
        }
    };
    let requested = ctx.rsi;
    if caller != requested && ctx.rdi != 6 {
        state.tasks[who].context.rax = (-1i64) as u64;
        return &raw const state.tasks[who].context;
    }
    let result = match ctx.rdi {
        1 => {
            let image_hash: [u8; 32] = Sha256::digest(state.boot_apps[0]).into();
            super::ata::approval_start(caller, requested, 0x4152_3501, 8, image_hash)
        }
        2 => match super::ata::approval_request(&mut state.coordinator, task, 8) {
            Ok(token) => {
                assert_eq!(token.workspace_id(), caller);
                assert_eq!(state.coordinator.status(task).expect("paused A status"), TaskStatus::AwaitingApproval);
                let next_identity = state.coordinator.dispatch_next()
                    .expect("dispatch task after approval pause")
                    .expect("B must be runnable when A requests approval");
                let next = state.tasks.iter().position(|candidate| candidate.alive && candidate.task_identity == next_identity)
                    .expect("approval scheduler task context");
                state.active = next;
                state.switches += 1;
                let _ = writeln!(Serial, "AIOS AR5 APPROVAL PAUSED task={task} workspace={caller} token_workflow={} dispatched_task={next_identity}",
                    token.workflow_id());
                switch_root(state.tasks[next].root);
                return &raw const state.tasks[next].context;
            }
            Err(error) => error,
        },
        3 => super::ata::approval_prepare(caller, requested),
        4 => {
            #[cfg(feature = "ar5-crash-before-adapter")]
            {
                match super::ata::approval_begin_dispatch(caller, requested) {
                    Ok(permit) => {
                        let key = permit.key();
                        drop(permit);
                        let _ = writeln!(Serial, "AIOS AR5 DISPATCHING RESET workspace={} workflow={}",
                            key.workspace_id(), key.workflow_id());
                        ar5_qemu_exit();
                    }
                    Err(error) => error,
                }
            }
            #[cfg(not(feature = "ar5-crash-before-adapter"))]
            {
                let mut adapter = Ar5EffectAdapter(&mut state.effect_invocations);
                match super::ata::approval_dispatch(caller, requested, &mut adapter) {
                    Ok(ActionOutcome::Receipt(receipt)) => i64::from(receipt.result()),
                    Ok(ActionOutcome::Unknown(_)) => -1003,
                    Err(error) => error,
                }
            }
        }
        6 => super::ata::approval_foreign_probe(caller, requested),
        7 => super::ata::approval_cancel(caller, requested),
        8 => {
            let mut adapter = Ar5EffectAdapter(&mut state.effect_invocations);
            match super::ata::approval_dispatch(caller, requested, &mut adapter) {
                Ok(ActionOutcome::Receipt(receipt)) => {
                    let _ = writeln!(Serial, "AIOS AR5 RECEIPT REPLAY workspace={caller} result={}", receipt.result());
                    i64::from(receipt.result())
                }
                Ok(ActionOutcome::Unknown(_)) => -1003,
                Err(error) => error,
            }
        }
        _ => -38,
    };
    let _ = writeln!(Serial, "AIOS AR5 SYSCALL op={} workspace={} requested={} result={}",
        ctx.rdi, caller, requested, result);
    state.tasks[who].context.rax = result as u64;
    &raw const state.tasks[who].context
}

#[cfg(feature = "m33-workbench")]
fn ui_draw_syscall(state: &mut State, who: usize, ctx: Context) -> i64 {
    if who != 0 { return -13; }
    let Some(info) = state.display else { return -19; };
    // UI_DRAW geometry query, only available after workbench authorization.
    if ctx.rdi==0 && ctx.rsi==u64::MAX {
        let _=writeln!(Serial,"AIOS DESKTOP GEOMETRY {}x{}",info.width(),info.height());
        return ((info.width() as i64)<<32) | info.height() as i64;
    }
    if ctx.rdi==0 && ctx.rsi==0 && ctx.r8==0x43555253 {
        if ctx.rdx>=info.width() as u64 || ctx.r10>=info.height() as u64 {return -22;}
        let (x,y)=(ctx.rdx as usize,ctx.r10 as usize);
        let frame=unsafe {core::slice::from_raw_parts_mut(info.base() as *mut u8,info.required_bytes())};
        let scratch=unsafe {core::slice::from_raw_parts(ptr::addr_of!(FRAMEBUFFER_SCRATCH).cast::<u8>(),info.required_bytes())};
        display::cursor(frame,scratch,info,state.cursor,x,y);
        state.cursor=Some((x,y));
        return 0;
    }
    let Ok(command_bytes) = display::validate_draw_request(ctx.rdi, ctx.rsi, USER, USER + 512 * PAGE) else {
        return -22;
    };
    let root = state.tasks[who].root;
    if !user_range(root, ctx.rdi, command_bytes, false) { return -22; }

    let count = ctx.rsi as usize;
    let mut encoded = [0u8; display::MAX_DRAW_COMMANDS * display::DRAW_COMMAND_BYTES];
    if !copy_user_in(root, ctx.rdi, &mut encoded[..command_bytes]) { return -22; }
    let mut commands = [display::DrawCommand::EMPTY; display::MAX_DRAW_COMMANDS];
    for index in 0..count {
        let start = index * display::DRAW_COMMAND_BYTES;
        let end = start + display::DRAW_COMMAND_BYTES;
        let Some(command) = display::DrawCommand::decode_le(&encoded[start..end]) else { return -22; };
        commands[index] = command;
    }

    let mut text_storage = [[0u8; display::MAX_DRAW_TEXT_BYTES]; display::MAX_DRAW_COMMANDS];
    let mut text_lengths = [0usize; display::MAX_DRAW_COMMANDS];
    let mut text_count = 0usize;
    for command in &commands[..count] {
        if command.reserved != 0 { return -22; }
        match command.opcode {
            display::DRAW_OPCODE_FILL_RECT | display::DRAW_ROUND | display::DRAW_WALLPAPER => {
                if command.width == 0 || command.height == 0 || command.text_ptr != 0 || command.text_len != 0 {
                    return -22;
                }
            }
            display::DRAW_OPCODE_TEXT | display::DRAW_LABEL => {
                if command.width != 0 || command.height != 0 || command.text_len == 0
                    || command.text_len as usize > display::MAX_DRAW_TEXT_BYTES
                {
                    return -22;
                }
                let length = command.text_len as usize;
                if !display::validate_user_span(command.text_ptr, length, USER, USER + 512 * PAGE)
                    || !user_range(root, command.text_ptr, length, false)
                {
                    return -22;
                }
                if !copy_user_in(root, command.text_ptr, &mut text_storage[text_count][..length]) {
                    return -22;
                }
                text_lengths[text_count] = length;
                text_count += 1;
            }
            _ => return -22,
        }
    }

    let mut text_payloads: [&[u8]; display::MAX_DRAW_COMMANDS] = [&[]; display::MAX_DRAW_COMMANDS];
    for index in 0..text_count {
        text_payloads[index] = &text_storage[index][..text_lengths[index]];
    }
    if display::validate_draw_commands(
        &commands[..count], &text_payloads[..text_count], USER, USER + 512 * PAGE,
    ).is_err() {
        return -22;
    }

    let framebuffer = unsafe {
        core::slice::from_raw_parts_mut(info.base() as *mut u8, info.required_bytes())
    };
    let scratch = unsafe {
        core::slice::from_raw_parts_mut(ptr::addr_of_mut!(FRAMEBUFFER_SCRATCH).cast::<u8>(), info.required_bytes())
    };
    // Only the designated UI slot can stage batches. Publish once per frame.
    if ctx.rdx == 1 || ctx.rdx == 2 {
        if display::render_draw_commands(scratch,info,&commands[..count],&text_payloads[..text_count],
                                         USER,USER + 512 * PAGE).is_err() {return -22;}
        if ctx.rdx == 2 {
            // Dirty-scanline differential VRAM blit: hash each cached row in `scratch`
            // and only copy changed rows to uncached MMIO VRAM (5x-15x faster UI redraws!).
            let row_bytes = info.stride() as usize * 4;
            let rows = (info.height() as usize).min(1024);
            let hashes = unsafe { &mut *ptr::addr_of_mut!(LAST_ROW_HASH) };
            let first = unsafe { !*ptr::addr_of!(FIRST_FRAME_LOGGED) };
            // Also force-refresh the old cursor rows so cursor overlay never leaves a trail.
            let old_cy = state.cursor.map(|(_, py)| py);
            for y in 0..rows {
                let off = y * row_bytes;
                let end = (off + row_bytes).min(scratch.len());
                let row = &scratch[off..end];
                let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (y as u64);
                let ptr64 = row.as_ptr().cast::<u64>();
                let words = row.len() / 8;
                for w_idx in 0..words {
                    let w = unsafe { ptr64.add(w_idx).read_unaligned() };
                    h = h.rotate_left(5) ^ w;
                }
                let cursor_dirty = old_cy.is_some_and(|cy| y >= cy && y < cy + 20);
                if first || cursor_dirty || hashes[y] != h {
                    hashes[y] = h;
                    framebuffer[off..end].copy_from_slice(row);
                }
            }
            state.cursor = None;
            if first {
                unsafe { *ptr::addr_of_mut!(FIRST_FRAME_LOGGED) = true; }
                let _ = writeln!(Serial, "AIOS M33 UI_DRAW PASS desktop frame");
            }
        }
        return 0;
    }
    match display::render_draw_commands_buffered(
        framebuffer, scratch, info, &commands[..count], &text_payloads[..text_count], USER, USER + 512 * PAGE,
    ) {
        Ok(()) => {
            let _ = writeln!(Serial, "AIOS M33 UI_DRAW PASS count={count}");
            0
        }
        Err(_) => -22,
    }
}

#[cfg(feature = "m33-workbench")]
fn ui_list_tasks_syscall(state: &mut State, who: usize, ctx: Context) -> i64 {
    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_LIST_TASKS).is_err() {
        return -13;
    }
    let Ok(capacity) = usize::try_from(ctx.rsi) else { return -22; };
    if capacity > aios::task_workspace::MAX_TASKS {
        return -22;
    }
    if capacity == 0 {
        return 0;
    }
    let bytes = match capacity.checked_mul(aios::task_coordinator::TASK_SUMMARY_ABI_BYTES) {
        Some(bytes) => bytes,
        None => return -22,
    };
    let root = state.tasks[who].root;
    if !user_range(root, ctx.rdi, bytes, true) {
        return -14;
    }
    let task = state.tasks[who].task_identity;
    let owner = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace,
        Err(_) => return -13,
    };
    let mut summaries = [aios::task_coordinator::TaskSummary::EMPTY; aios::task_workspace::MAX_TASKS];
    let count = state.coordinator.snapshot_for(owner, &mut summaries[..capacity]);
    let mut encoded = [0u8; aios::task_workspace::MAX_TASKS * aios::task_coordinator::TASK_SUMMARY_ABI_BYTES];
    for index in 0..count {
        let start = index * aios::task_coordinator::TASK_SUMMARY_ABI_BYTES;
        let end = start + aios::task_coordinator::TASK_SUMMARY_ABI_BYTES;
        encoded[start..end].copy_from_slice(&summaries[index].encode_le());
    }
    let encoded_bytes = count * aios::task_coordinator::TASK_SUMMARY_ABI_BYTES;
    if !copy_user_out(root, ctx.rdi, &encoded[..encoded_bytes]) {
        return -14;
    }
    let _ = writeln!(Serial, "AIOS M33 UI_LIST_TASKS PASS owner={} count={count}", owner.get());
    count as i64
}

#[cfg(feature = "m33-workbench")]
fn ui_submit_request_syscall(state: &mut State, who: usize, ctx: Context) -> Result<*const Context, i64> {
    use aios::{
        package_loader::{CapabilityRequest, PackageLoader, MAX_CAPABILITY_IO_BYTES},
        task_coordinator::MAX_RESULT_BYTES,
        task_workspace::{TaskLimits, WorkspaceId},
    };

    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_SUBMIT_REQUEST).is_err() {
        return Err(-13);
    }
    if state.tasks[1].alive || state.leases[1].is_some() {
        return Err(-16);
    }
    let request_len = usize::try_from(ctx.rsi).map_err(|_| -22i64)?;
    if request_len == 0 || request_len > aios::workbench::MAX_REQUEST_BYTES {
        return Err(-22);
    }
    let root = state.tasks[who].root;
    if !user_range(root, ctx.rdi, request_len, false) {
        return Err(-14);
    }
    let mut request_bytes = [0u8; aios::workbench::MAX_REQUEST_BYTES];
    if !copy_user_in(root, ctx.rdi, &mut request_bytes[..request_len]) {
        return Err(-14);
    }
    let intent = aios::workbench::parse_request(&request_bytes[..request_len]).map_err(|_| -22i64)?;
    let payload_hash: [u8; 32] = Sha256::digest(intent.payload).into();
    let parent = state.tasks[who].task_identity;
    if parent == 0 {
        return Err(-13);
    }
    let owner_workspace = state.coordinator.workspace_for(parent).map_err(|_| -13i64)?;
    ensure_package_registry()
        .map_err(|error| invoke_errno(aios::package_loader::InvokeError::Registry(error)))?;

    let request = CapabilityRequest {
        input_schema: intent.schema_id,
        input_schema_version: 1,
        output_schema: intent.schema_id,
        output_schema_version: 1,
    };
    let prepared = unsafe {
        let service = (&mut *ptr::addr_of_mut!(PACKAGE_SERVICE)).assume_init_mut();
        let registry = (&*ptr::addr_of!(PACKAGE_REGISTRY)).assume_init_ref();
        let policy = aios::package_policy::PackagePolicy::new(1, &PACKAGE_SCHEMAS, &PACKAGE_GRANTS);
        PackageLoader::prepare_for_task(
            service.store_mut(),
            registry,
            state.coordinator.directory(),
            &aios::package_signature::TrustStore::test_store(),
            &policy,
            parent,
            intent.capability_id,
            request,
        )
    }
    .map_err(invoke_errno)?;
    let app_id = aios::package_store::AppId::parse(prepared.handle.app_id())
        .expect("validated capability contains a valid app id");
    let child_image = Image::parse(state.boot_apps[1]).map_err(|_| -22i64)?;
    let requires_approval = intent.requires_approval;
    if intent.payload.len() > MAX_CAPABILITY_IO_BYTES {
        return Err(-22);
    }
    let (mut child, lease) = {
        let pool = state.pool.as_mut().unwrap();
        elf_package_process(
            pool,
            state.kernel_tables,
            &child_image,
            intent.payload,
            MAX_RESULT_BYTES,
        )
    }
    .map_err(|_| -12i64)?;
    if requires_approval { child.context.r8 = 1; }

    let limits = TaskLimits::new((TASK_PAGES * 2) as u32, 4096, 2, 8);
    let identity = match state.coordinator.submit_for(owner_workspace, limits) {
        Ok(identity) => identity,
        Err(_) => {
            state.pool.as_mut().unwrap().release(lease).expect("release frames after task queue rejection");
            return Err(-11);
        }
    };
    let child_workspace = state.coordinator.workspace_for(identity).map_err(|_| -5i64)?;
    let grant_result = unsafe {
        (&mut *ptr::addr_of_mut!(PACKAGE_REGISTRY))
            .assume_init_mut()
            .bind_app_workspace(app_id, child_workspace)
    };
    if let Err(error) = grant_result {
        state.coordinator.cancel(identity, &mut state.sessions)
            .expect("cancel child whose provider grant failed");
        state.pool.as_mut().unwrap().release(lease).expect("release frames after provider grant rejection");
        return Err(invoke_errno(aios::package_loader::InvokeError::Registry(error)));
    }
    let frame_pages = lease.addresses().len() as u32;
    if state.coordinator.directory_mut().reserve_frames(identity, frame_pages).is_err() {
        unsafe {
            (&mut *ptr::addr_of_mut!(PACKAGE_REGISTRY)).assume_init_mut()
                .revoke_app_workspace(app_id, child_workspace)
                .expect("revoke provider grant after frame quota rejection");
        }
        state.coordinator.cancel(identity, &mut state.sessions)
            .expect("cancel child whose frame quota was rejected");
        state.pool.as_mut().unwrap().release(lease).expect("release frames after task quota rejection");
        return Err(-11);
    }

    child.task_identity = identity;
    child.context.r15 = identity;
    child.result_address = PROVIDER_OUTPUT;
    child.result_capacity = MAX_RESULT_BYTES as u16;
    child.result_app = Some(app_id);
    let handle = state.coordinator.ui_handle_for_task(identity).map_err(|_| -5i64)?;
    state.tasks[1] = child;
    state.leases[1] = Some(lease);
    state.tasks[who].context.rax = handle.get();
    state.coordinator.yield_task(parent).expect("workbench yields to its submitted task");
    let next_identity = state.coordinator.dispatch_next().expect("single CPU scheduler")
        .expect("submitted task is runnable");
    let next = state.tasks.iter().position(|task| task.alive && task.task_identity == next_identity)
        .expect("submitted task has a ring context");
    assert_eq!(next, 1, "workbench child must run in the second kernel slot");
    state.active = next;
    let _ = writeln!(Serial,
        "AIOS M33 UI_SUBMIT_REQUEST PASS handle={} task={} owner={} workspace={} bytes={}",
        handle.get(), identity, owner_workspace.get(), child_workspace.get(), intent.payload.len());
    let _ = write!(Serial, "AIOS M33 UI_REQUEST_HASH sha256=");
    for byte in payload_hash { let _ = write!(Serial, "{byte:02x}"); }
    let _ = writeln!(Serial);
    switch_root(state.tasks[next].root);
    Ok(&raw const state.tasks[next].context)
}

#[cfg(feature = "m33-workbench")]
fn ui_list_files(state:&mut State, who:usize, ctx:Context) -> i64 {
    use aios::{file_store::{MAX_FILES,MAX_PATH}, task_coordinator::UiTaskHandle, workbench};
    if workbench::authorize_ui_syscall(who,workbench::UI_LIST_FILES).is_err() {return -13;}
    let Some(handle)=UiTaskHandle::from_raw(ctx.rdi) else {return -22;};
    let Ok(owner)=state.coordinator.workspace_for(state.tasks[who].task_identity) else {return -13;};
    let Ok(workspace)=state.coordinator.completed_workspace_for_ui(owner,handle) else {return -2;};
    let mut names=[0u8;MAX_FILES*(MAX_PATH+1)];
    let root=state.tasks[who].root;
    if ctx.rdx!=names.len() as u64 || !user_range(root,ctx.rsi,names.len(),true) {return -14;}
    let count=super::ata::file_call(workspace.get(),workspace.get(),20,"",&mut names,0);
    if count<0 {return count;}
    if !copy_user_out(root,ctx.rsi,&names) {return -14;}
    let _=writeln!(Serial,"AIOS DESKTOP FILES handle={} workspace={} count={count}",handle.get(),workspace.get());
    count
}

#[cfg(feature="m33-workbench")]
fn ui_read_result_syscall(state: &State, who: usize, ctx: Context) -> i64 {
    use aios::task_coordinator::{self, UiTaskHandle};

    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_READ_RESULT).is_err() {
        return -13;
    }
    let Some(handle) = UiTaskHandle::from_raw(ctx.rdi) else { return -22; };
    let Ok(capacity) = usize::try_from(ctx.rdx) else { return -22; };
    if capacity > task_coordinator::MAX_RESULT_BYTES {
        return -22;
    }
    let root = state.tasks[who].root;
    if !user_range(root, ctx.rsi, capacity, true) {
        return -14;
    }
    let task = state.tasks[who].task_identity;
    let owner = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace,
        Err(_) => return -13,
    };
    let mut result = [0u8; task_coordinator::MAX_RESULT_BYTES];
    let length = match state.coordinator.result_for_ui(owner, handle, &mut result[..capacity]) {
        Ok(length) => length,
        Err(task_coordinator::Error::InvalidUiHandle) => return -2,
        Err(task_coordinator::Error::ResultUnavailable) => return -11,
        Err(task_coordinator::Error::OutputTooSmall) => return -34,
        Err(_) => return -5,
    };
    if !copy_user_out(root, ctx.rsi, &result[..length]) {
        return -14;
    }
    let _ = writeln!(Serial, "AIOS M33 UI_READ_RESULT PASS owner={} handle={} bytes={length}", owner.get(), handle.get());
    let result_hash: [u8; 32] = Sha256::digest(&result[..length]).into();
    let _ = write!(Serial, "AIOS M33 UI_RESULT_HASH handle={} sha256=", handle.get());
    for byte in result_hash { let _ = write!(Serial, "{byte:02x}"); }
    let _ = writeln!(Serial);
    length as i64
}

#[cfg(feature = "m33-workbench")]
fn ui_approve_syscall(state: &mut State, who: usize, ctx: Context) -> *const Context {
    use aios::task_coordinator::UiTaskHandle;

    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_APPROVE).is_err() {
        state.tasks[who].context.rax = (-13i64) as u64;
        return &raw const state.tasks[who].context;
    }
    let Some(handle) = UiTaskHandle::from_raw(ctx.rdi) else {
        state.tasks[who].context.rax = (-22i64) as u64;
        return &raw const state.tasks[who].context;
    };
    let parent = state.tasks[who].task_identity;
    let owner = match state.coordinator.workspace_for(parent) {
        Ok(workspace) => workspace,
        Err(_) => {
            state.tasks[who].context.rax = (-13i64) as u64;
            return &raw const state.tasks[who].context;
        }
    };
    let task = match state.coordinator.resolve_ui_handle(owner, handle) {
        Ok(task) => task,
        Err(_) => {
            state.tasks[who].context.rax = (-2i64) as u64;
            return &raw const state.tasks[who].context;
        }
    };
    if state.coordinator.status(task) != Ok(TaskStatus::AwaitingApproval) {
        state.tasks[who].context.rax = (-22i64) as u64;
        return &raw const state.tasks[who].context;
    }
    if let Err(error) = super::ata::approval_approve_task(&mut state.coordinator, task) {
        state.tasks[who].context.rax = error as u64;
        return &raw const state.tasks[who].context;
    }
    state.tasks[who].context.rax = 0;
    state.coordinator.yield_task(parent).expect("workbench yields while the approved child resumes");
    let next_identity = state.coordinator.dispatch_next().expect("single CPU scheduler")
        .expect("approved task is runnable");
    assert_eq!(next_identity, task, "approved handle must resume its own child");
    let next = state.tasks.iter().position(|candidate| candidate.alive && candidate.task_identity == next_identity)
        .expect("approved task has a ring context");
    state.active = next;
    let _ = writeln!(Serial, "AIOS M33 UI_APPROVE PASS owner={} handle={} task={task}", owner.get(), handle.get());
    switch_root(state.tasks[next].root);
    &raw const state.tasks[next].context
}

#[cfg(feature = "m33-workbench")]
fn ui_cancel_syscall(state: &mut State, who: usize, ctx: Context) -> i64 {
    use aios::task_coordinator::UiTaskHandle;

    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_CANCEL).is_err() {
        return -13;
    }
    let Some(handle) = UiTaskHandle::from_raw(ctx.rdi) else { return -22; };
    let parent = state.tasks[who].task_identity;
    let owner = match state.coordinator.workspace_for(parent) {
        Ok(workspace) => workspace,
        Err(error) => {
            let _ = writeln!(Serial, "AIOS M33 UI_CANCEL OWNER_FAILED parent={parent} error={error:?}");
            return -13;
        }
    };
    let task = match state.coordinator.resolve_ui_handle(owner, handle) {
        Ok(task) => task,
        Err(_) => return -2,
    };
    let target = match state.tasks.iter().position(|candidate| candidate.alive && candidate.task_identity == task) {
        Some(target) if target != who => target,
        _ => return -22,
    };
    let workspace = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace,
        Err(_) => return -13,
    };
    if let Err(error) = super::ata::approval_cancel_task(&mut state.coordinator, &mut state.sessions, task) {
        let _ = writeln!(Serial, "AIOS M33 UI_CANCEL DURABLE_FAILED owner={} handle={} task={} result={error}", owner.get(), handle.get(), task);
        return error;
    }
    if let Some(app_id) = state.tasks[target].result_app {
        unsafe {
            if ptr::addr_of!(PACKAGE_REGISTRY_READY).read() {
                if (&mut *ptr::addr_of_mut!(PACKAGE_REGISTRY)).assume_init_mut()
                    .revoke_app_workspace(app_id, workspace).is_err()
                {
                    return -5;
                }
            }
        }
    }
    switch_root(state.tasks[who].root);
    if let Some(lease) = state.leases[target].take() {
        assert_ne!(active_root(), lease.addresses()[0], "cancelled task frames stay mapped until CR3 switches");
        state.pool.as_mut().unwrap().release(lease).expect("release cancelled task frames after CR3 switch");
    } else {
        return -5;
    }
    state.tasks[target] = EMPTY;
    state.active = who;
    let _ = writeln!(Serial, "AIOS M33 UI_CANCEL PASS owner={} handle={} workspace={}", owner.get(), handle.get(), workspace.get());
    0
}

#[cfg(feature = "m33-workbench")]
fn ui_export_result_syscall(state: &mut State, who: usize, ctx: Context) -> i64 {
    use aios::{file_store::MAX_PATH, task_coordinator::{self, UiTaskHandle}};

    if aios::workbench::authorize_ui_syscall(who, aios::workbench::UI_EXPORT_RESULT).is_err() {
        return -13;
    }
    let Some(handle) = UiTaskHandle::from_raw(ctx.rdi) else { return -22; };
    let Ok(name_len) = usize::try_from(ctx.rdx) else { return -22; };
    if name_len == 0 || name_len >= MAX_PATH { return -22; }
    let root = state.tasks[who].root;
    if !user_range(root, ctx.rsi, name_len, false) { return -14; }
    let mut name_bytes = [0u8; MAX_PATH];
    if !copy_user_in(root, ctx.rsi, &mut name_bytes[..name_len]) { return -14; }
    let Ok(name) = core::str::from_utf8(&name_bytes[..name_len]) else { return -22; };
    if name == "." || name == ".." || name.bytes().any(|byte| byte == b'/' || byte == b'\\') {
        return -22;
    }
    let parent = state.tasks[who].task_identity;
    let owner = match state.coordinator.workspace_for(parent) {
        Ok(workspace) => workspace,
        Err(_) => return -13,
    };
    let task = match state.coordinator.resolve_ui_handle(owner, handle) {
        Ok(task) => task,
        Err(_) => return -2,
    };
    let _ = writeln!(Serial, "AIOS M33 UI_EXPORT_RESULT RESOLVED owner={} handle={} task={}", owner.get(), handle.get(), task);
    let mut result = [0u8; task_coordinator::MAX_RESULT_BYTES];
    let length = match state.coordinator.result_for_ui(owner, handle, &mut result) {
        Ok(length) if length != 0 => length,
        Ok(_) => return -22,
        Err(task_coordinator::Error::ResultUnavailable) => return -11,
        Err(task_coordinator::Error::OutputTooSmall) => return -34,
        Err(_) => return -2,
    };
    let _ = writeln!(Serial, "AIOS M33 UI_EXPORT_RESULT BUFFERED handle={} bytes={length}", handle.get());
    let mut path_bytes = [0u8; MAX_PATH];
    path_bytes[0] = b'/';
    path_bytes[1..1 + name_len].copy_from_slice(name.as_bytes());
    let Ok(path) = core::str::from_utf8(&path_bytes[..1 + name_len]) else { return -22; };
    let workspace = match state.coordinator.completed_workspace_for_ui(owner, handle) {
        Ok(workspace) => workspace,
        Err(_) => return -2,
    };
    let generation = match super::ata::file_generation(workspace.get()) {
        Ok(generation) => generation,
        Err(error) => return error,
    };
    match super::ata::file_write_if_generation(&mut state.coordinator, task, path, &result[..length], generation) {
        Ok(new_generation) => {
            let _ = writeln!(Serial, "AIOS M33 UI_EXPORT_RESULT PASS owner={} workspace={} handle={} generation={} bytes={length}",
                owner.get(), workspace.get(), handle.get(), new_generation);
            new_generation.min(i64::MAX as u64) as i64
        }
        Err(error) => {
            let _ = writeln!(Serial, "AIOS M33 UI_EXPORT_RESULT WRITE_FAILED owner={} workspace={} handle={} result={error}",
                owner.get(), workspace.get(), handle.get());
            error
        }
    }
}

#[cfg(feature = "m33-workbench")]
fn task_request_approval_syscall(state: &mut State, who: usize, ctx: Context) -> *const Context {
    let no_arguments = [ctx.rdi, ctx.rsi, ctx.rdx, ctx.rcx, ctx.r8, ctx.r9].iter().all(|value| *value == 0);
    if who != 1 || !state.tasks[who].alive || !no_arguments {
        state.tasks[who].context.rax = (-13i64) as u64;
        return &raw const state.tasks[who].context;
    }
    let task = state.tasks[who].task_identity;
    let workspace = match state.coordinator.workspace_for(task) {
        Ok(workspace) => workspace.get(),
        Err(_) => {
            state.tasks[who].context.rax = (-13i64) as u64;
            return &raw const state.tasks[who].context;
        }
    };
    let image_hash: [u8; 32] = Sha256::digest(state.boot_apps[1]).into();
    let started = super::ata::approval_start(workspace, workspace, task, 8, image_hash);
    if started != 0 {
        state.tasks[who].context.rax = started as u64;
        return &raw const state.tasks[who].context;
    }
    match super::ata::approval_request(&mut state.coordinator, task, 8) {
        Ok(token) => {
            state.tasks[who].context.rax = 0;
            let parent = state.tasks[0].task_identity;
            let next_identity = state.coordinator.dispatch_next().expect("approval pause releases the child scheduler slot")
                .expect("workbench remains runnable while its child awaits approval");
            assert_eq!(next_identity, parent, "approval returns control to its owning workbench");
            state.active = 0;
            let _ = writeln!(Serial, "AIOS M33 TASK REQUEST APPROVAL PASS task={task} workspace={workspace} workflow={} token={}",
                token.workflow_id(), token.request_ordinal());
            switch_root(state.tasks[0].root);
            &raw const state.tasks[0].context
        }
        Err(error) => {
            let _ = super::ata::approval_cancel(workspace, workspace);
            state.tasks[who].context.rax = error as u64;
            &raw const state.tasks[who].context
        }
    }
}

#[cfg(feature = "m33-workbench")]
fn ui_wait_event(state: &mut State, who: usize, ctx: Context) -> *const Context {
    if who != 0 {
        state.tasks[who].context.rax = (-1i64) as u64;
        return &raw const state.tasks[who].context;
    }
    if !user_range(state.tasks[who].root, ctx.rdi, core::mem::size_of::<InputEventRecord>(), true) {
        state.tasks[who].context.rax = (-14i64) as u64;
        return &raw const state.tasks[who].context;
    }
    match state.input.take_for(who) {
        Err(_) => state.tasks[who].context.rax = (-1i64) as u64,
        Ok(Some(event)) => {
            let record = InputEventRecord::from_event(event).to_bytes();
            state.tasks[who].context.rax = if copy_user_out(state.tasks[who].root, ctx.rdi, &record) {
                0
            } else {
                (-14i64) as u64
            };
        }
        Ok(None) => {
            #[cfg(feature = "m33-audio-probe")]
            if super::pci_audio::session_open() {
                state.tasks[who].context.rax = (-11i64) as u64;
                return &raw const state.tasks[who].context;
            }
            if state.ui_waiting {
                state.tasks[who].context.rax = (-16i64) as u64;
                return &raw const state.tasks[who].context;
            }
            // A blocking desktop UI must not starve runnable guest tasks. Yield
            // the workbench once before entering the ring-0 keyboard idle path.
            // The event buffer is cleared by the caller before the syscall, so
            // the workbench can safely resume after a child yields or completes.
            let parent = state.tasks[who].task_identity;
            state.coordinator.yield_task(parent).expect("workbench yields before input idle");
            if let Some(next_identity) = state.coordinator.dispatch_next().expect("dispatch while UI is idle") {
                if next_identity != parent {
                    let next = state.tasks.iter().position(|task| task.alive && task.task_identity == next_identity)
                        .expect("runnable coordinator task has a ring context");
                    state.tasks[who].context.rax = 0;
                    let empty = InputEventRecord::default().to_bytes();
                    assert!(copy_user_out(state.tasks[who].root, ctx.rdi, &empty), "validated UI event record remains writable");
                    state.active = next;
                    let _ = writeln!(Serial, "AIOS M33 UI_WAIT YIELD task={parent} runnable={next_identity}");
                    switch_root(state.tasks[next].root);
                    return &raw const state.tasks[next].context;
                }
            }
            state.ui_waiting = true;
            state.ui_event_ptr = ctx.rdi;
            #[cfg(feature = "task-workspace-test")]
            {
                let task_id = state.tasks[who].task_identity;
                let workspace_id = state.coordinator.workspace_for(task_id)
                    .expect("waiting workbench task has an owned workspace").get();
                #[cfg(feature = "m33-input-diagnostic")]
                let _ = writeln!(Serial, "AIOS M33 INPUT WAIT BLOCK slot=0 task={task_id} workspace={workspace_id}");
                #[cfg(not(feature = "m33-input-diagnostic"))]
                let _ = (task_id, workspace_id);
            }
            #[cfg(not(feature = "task-workspace-test"))]
            let _ = writeln!(Serial, "AIOS M33 INPUT WAIT BLOCK slot=0");
            #[cfg(feature = "m33-audio-probe")]
            if super::pci_audio::active() {
                apic_write(state.apic_base, 0x320, 0x20040);
            } else {
                apic_write(state.apic_base, 0x320, 0x10000);
            }
            #[cfg(not(feature = "m33-audio-probe"))]
            apic_write(state.apic_base, 0x320, 0x10000);
            switch_root(state.kernel_root);
            return input_idle_context();
        }
    }
    &raw const state.tasks[who].context
}

#[cfg(feature = "m33-workbench")]
fn ui_audio_error(error: aios::audio::AudioError) -> i64 {
    use aios::audio::AudioError;
    match error {
        AudioError::UnsupportedFormat | AudioError::NotRecording => -19,
        AudioError::AlreadyRecording => -16,
        AudioError::Overrun => -75,
        AudioError::InvalidChunk | AudioError::OutputTooSmall => -22,
        AudioError::InvalidDma | AudioError::HandleExhausted => -5,
    }
}

#[cfg(feature = "m33-workbench")]
fn ui_audio_syscall(state: &mut State, who: usize, ctx: Context) -> i64 {
    if aios::workbench::authorize_ui_syscall(who, ctx.rax).is_err() { return -13; }
    let root = state.tasks[who].root;
    match ctx.rax {
        aios::workbench::UI_AUDIO_START => {
            // The sample-rate output is validated before the device is touched.
            if !user_range(root, ctx.rdi, 4, true) { return -14; }
            #[cfg(feature = "m33-audio-probe")]
            {
                let rate = match super::pci_audio::start() {
                    Ok(rate) => rate,
                    Err(error) => return ui_audio_error(error),
                };
                let handle = match state.audio_session.start(who) {
                    Ok(handle) => handle,
                    Err(error) => {
                        let _ = super::pci_audio::stop();
                        return ui_audio_error(error);
                    }
                };
                let hz: u32 = match rate {
                    aios::audio::HdaCaptureRate::Hz16000 => 16_000,
                    aios::audio::HdaCaptureRate::Hz48000 => 48_000,
                };
                if !copy_user_out(root, ctx.rdi, &hz.to_le_bytes()) {
                    let _ = super::pci_audio::stop();
                    let _ = state.audio_session.stop(who, handle);
                    return -14;
                }
                let _ = writeln!(Serial, "AIOS M33 AUDIO START slot={who} handle={handle} rate={hz}");
                handle as i64
            }
            #[cfg(not(feature = "m33-audio-probe"))]
            { -19 }
        }
        aios::workbench::UI_AUDIO_READ => {
            if state.audio_session.validate(who, ctx.rdi).is_err() { return -19; }
            let Ok(length) = usize::try_from(ctx.rdx) else { return -22; };
            if length == 0 || length > 4096 || length & 1 != 0 { return -22; }
            if !user_range(root, ctx.rsi, length, true) { return -14; }
            #[cfg(feature = "m33-audio-probe")]
            {
                let mut buffer = [0u8; 4096];
                let bytes = match super::pci_audio::read(&mut buffer[..length]) {
                    Ok(bytes) => bytes,
                    Err(error) => return ui_audio_error(error),
                };
                if !copy_user_out(root, ctx.rsi, &buffer[..bytes]) { return -14; }
                bytes as i64
            }
            #[cfg(not(feature = "m33-audio-probe"))]
            { -19 }
        }
        aios::workbench::UI_AUDIO_STOP => {
            if state.audio_session.validate(who, ctx.rdi).is_err() { return -19; }
            #[cfg(feature = "m33-audio-probe")]
            {
                let stats = match super::pci_audio::stop() {
                    Ok(stats) => stats,
                    Err(error) => return ui_audio_error(error),
                };
                if let Err(error) = state.audio_session.stop(who, ctx.rdi) { return ui_audio_error(error); }
                let _ = writeln!(Serial, "AIOS M33 AUDIO STOP slot={who} handle={} peak={} nonzero_samples={}",
                    ctx.rdi, stats.peak, stats.nonzero_samples);
                0
            }
            #[cfg(not(feature = "m33-audio-probe"))]
            { -19 }
        }
        _ => -22,
    }
}

fn init_dispatch(state:&mut State,who:usize,ctx:Context)->*const Context {
    #[cfg(feature="guest-qwen")]
    if ctx.vector==0x80 && ctx.rax==aios::guest_info::READ && who==0 {
        let value = match ctx.rdi {
            aios::guest_info::ABSOLUTE_MOUSE => Some(u64::from(state.absolute_mouse)),
            aios::guest_info::SCREEN => state.display.map(|d| ((d.width() as u64)<<32) | d.height() as u64),
            _ => super::inventory::field(ctx.rdi),
        };
        state.tasks[0].context.rax = value.unwrap_or(u64::MAX);
        return &raw const state.tasks[0].context;
    }
    #[cfg(feature="guest-qwen")]
    if ctx.vector==0x80 && ctx.rax==74 && who==0 {
        let stop=state.input.interrupt_generation();
        state.tasks[0].context.rax=u64::from(stop);
        return &raw const state.tasks[0].context;
    }
    #[cfg(feature="guest-qwen")]
    if ctx.vector==0x80 && ctx.rax==75 && who==0 {
        if ctx.rdi == 0 {
            state.tasks[0].context.rax = super::smp::online_cpus() as u64;
            return &raw const state.tasks[0].context;
        }
        let mut raw = [0u8; core::mem::size_of::<super::smp::SmpDispatchDesc>()];
        if !copy_user_in(state.tasks[0].root, ctx.rdi, &mut raw) {
            state.tasks[0].context.rax = 1;
            return &raw const state.tasks[0].context;
        }
        let desc: super::smp::SmpDispatchDesc = unsafe { core::ptr::read_unaligned(raw.as_ptr().cast()) };
        if desc.worker_fn < USER || desc.ctx < USER {
            state.tasks[0].context.rax = 1;
            return &raw const state.tasks[0].context;
        }
        let active = super::smp::start_workers(state.tasks[0].root, desc);
        state.tasks[0].context.rax = active as u64;
        return &raw const state.tasks[0].context;
    }
    #[cfg(feature="guest-qwen")]
    if ctx.vector==0x80 && ctx.rax==76 && who==0 {
        super::smp::wait_workers();
        state.tasks[0].context.rax = 0;
        return &raw const state.tasks[0].context;
    }
    #[cfg(feature="guest-qwen")]
    if ctx.vector==0x80 && ctx.rax==72 && who==0 {
        let ready=crate::uefi::qwen::region().is_some();
        if ready && ctx.rdi!=0 {
            let _=writeln!(Serial,"AIOS QWEN stage={} count={} value={}",ctx.rdi,ctx.rsi,ctx.rdx);
        }
        state.tasks[0].context.rax=u64::from(ready);
        return &raw const state.tasks[0].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && aios::workbench::is_ui_syscall(ctx.rax)
        && aios::workbench::authorize_ui_syscall(who, ctx.rax).is_err()
    {
        state.tasks[who].context.rax = (-13i64) as u64;
        let _ = writeln!(Serial, "AIOS M33 UI SYSCALL DENIED slot={who} number={}", ctx.rax);
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && matches!(ctx.rax,
        aios::workbench::UI_AUDIO_START | aios::workbench::UI_AUDIO_READ | aios::workbench::UI_AUDIO_STOP)
    {
        let result = ui_audio_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        if result < 0 {
            let _ = writeln!(Serial, "AIOS M33 AUDIO SYSCALL slot={who} op={} result={result}", ctx.rax);
        }
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if matches!(ctx.vector,0x21 | 0x2c) {
        desktop_irq(state,ctx.vector);
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_WAIT_EVENT {
        return ui_wait_event(state, who, ctx);
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_DRAW {
        let result = ui_draw_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        if result < 0 {
            let _ = writeln!(Serial, "AIOS M33 UI_DRAW DENIED result={result}");
        }
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_LIST_TASKS {
        let result = ui_list_tasks_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_SUBMIT_REQUEST {
        return match ui_submit_request_syscall(state, who, ctx) {
            Ok(next) => next,
            Err(error) => {
                state.tasks[who].context.rax = error as u64;
                let _ = writeln!(Serial, "AIOS M33 UI_SUBMIT_REQUEST DENIED slot={who} result={error}");
                &raw const state.tasks[who].context
            }
        };
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_LIST_FILES {
        let result=ui_list_files(state,who,ctx);
        state.tasks[who].context.rax=result as u64;
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature="m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_READ_RESULT {
        let result = ui_read_result_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_APPROVE {
        return ui_approve_syscall(state, who, ctx);
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_CANCEL {
        let result = ui_cancel_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        if result < 0 {
            let _ = writeln!(Serial, "AIOS M33 UI_CANCEL DENIED slot={who} result={result}");
        }
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::UI_EXPORT_RESULT {
        let result = ui_export_result_syscall(state, who, ctx);
        state.tasks[who].context.rax = result as u64;
        if result < 0 {
            let _ = writeln!(Serial, "AIOS M33 UI_EXPORT_RESULT DENIED slot={who} result={result}");
        }
        return &raw const state.tasks[who].context;
    }
    #[cfg(feature = "m33-workbench")]
    if ctx.vector == 0x80 && ctx.rax == aios::workbench::TASK_REQUEST_APPROVAL {
        return task_request_approval_syscall(state, who, ctx);
    }
    #[cfg(feature = "approval-recovery-test")]
    if ctx.vector == 0x80 && ctx.rax == 50 {
        return approval_syscall(state, who, ctx);
    }
    #[cfg(feature = "task-workspace-test")]
    if ctx.vector == 0x80 {
        if let Some(result) = task_web_syscall(state, who, ctx) {
            state.tasks[who].context.rax = result as u64;
            return &raw const state.tasks[who].context;
        }
    }
    #[cfg(feature = "task-workspace-test")]
    if ctx.vector == 0x80 && ctx.rax == 33 {
        state.tasks[who].context.rax = 0;
        return coordinator_yield(state, who);
    }
    #[cfg(feature = "task-workspace-test")]
    if ctx.vector == 0x80 && ctx.rax == 9 {
        return finish_coordinated_task(state, who, ctx);
    }
    #[cfg(feature = "package-store-test")]
    if ctx.vector == 0x80 && ctx.rax == 31 {
        match start_package_call(state,who,ctx) {
            Ok(provider) => return provider,
            Err(error) => {
                state.tasks[who].context.rax=error as u64;
                let _=writeln!(Serial,"AIOS PACKAGE INVOKE DENIED caller={} result={error}",state.tasks[who].package_identity);
                return &raw const state.tasks[who].context;
            }
        }
    }
    #[cfg(feature = "package-store-test")]
    if ctx.vector == 0x80
        && (aios::package_service::SYSCALL_PACKAGE_BEGIN..=aios::package_service::SYSCALL_PACKAGE_SOURCE_READ).contains(&ctx.rax)
    {
        let caller = state.tasks[who].package_identity;
        let uninstall_app = if ctx.rax == aios::package_service::SYSCALL_PACKAGE_UNINSTALL {
            user_app_id(state.tasks[who].root,ctx.rdi)
        } else { None };
        let mut memory = KernelUserMemory { root: state.tasks[who].root };
        let result = unsafe {
            (&mut *ptr::addr_of_mut!(PACKAGE_SERVICE)).assume_init_mut().dispatch(
                caller,
                ctx.rax,
                [ctx.rdi, ctx.rsi, ctx.rdx, ctx.r8],
                &mut memory,
            )
        };
        if ctx.rax == aios::package_service::SYSCALL_PACKAGE_UNINSTALL && result == 0 {
            unsafe {
                if ptr::addr_of!(PACKAGE_REGISTRY_READY).read() {
                    if let Some(app_id) = uninstall_app {
                        let registry = (&mut *ptr::addr_of_mut!(PACKAGE_REGISTRY)).assume_init_mut();
                        let generation = registry.generation();
                        let revoked = registry.revoke_app(app_id,generation);
                        let _ = writeln!(Serial,"AIOS PACKAGE REVOKE app={} generation={} result={:?}",app_id.as_str(),generation,revoked);
                    }
                }
                ptr::addr_of_mut!(PACKAGE_REGISTRY_READY).write(false);
            }
        } else if ctx.rax == aios::package_service::SYSCALL_PACKAGE_COMMIT && result > 0 {
            unsafe { ptr::addr_of_mut!(PACKAGE_REGISTRY_READY).write(false); }
        }
        let _ = writeln!(Serial, "AIOS PACKAGE SYSCALL op={} caller={} result={}", ctx.rax, caller, result);
        if ctx.rax == aios::package_service::SYSCALL_PACKAGE_COMMIT && result < 0 {
            let detail = unsafe { (&*ptr::addr_of!(PACKAGE_SERVICE)).assume_init_ref().last_commit_error() };
            let _ = writeln!(Serial, "AIOS PACKAGE COMMIT ERROR detail={detail:?}");
        }
        if ctx.rax == aios::package_service::SYSCALL_PACKAGE_ENUMERATE && result == 2 {
            let _ = writeln!(Serial, "AIOS PACKAGE INSTALL PASS count=2");
        }
        state.tasks[who].context.rax = result as u64;
        return &raw const state.tasks[state.active].context;
    }
    match (ctx.vector,who,ctx.rax) {
        (0x40,_,_) => {
            apic_write(state.apic_base,0xb0,0);
            #[cfg(feature = "m33-audio-probe")]
            super::pci_audio::tick();
            #[cfg(feature = "task-workspace-test")]
            { let _ = coordinator_yield(state, who); }
        },
        (0x80,0,8) => {
            assert!(!state.tasks[1].alive && state.leases[1].is_none());
            if ctx.rdi>1 || state.completed>=128 {
                state.tasks[0].context.rax=(-22i64) as u64;
            } else {
                #[cfg(feature = "task-workspace-test")]
                let task_identity = match state.coordinator.submit_in_workspace(
                    WorkspaceId::from_kernel(22).expect("workspace B"),
                    TaskLimits::new((TASK_PAGES * 2) as u32, 4096, 2, 8),
                ) {
                    Ok(identity) => identity,
                    Err(_) => {
                        state.tasks[0].context.rax = (-12i64) as u64;
                        return &raw const state.tasks[0].context;
                    }
                };
                let pool=state.pool.as_mut().unwrap();
                let image=Image::parse(state.boot_apps[1]).expect("child ELF");
                let (mut task,lease)=elf_process(pool,state.kernel_tables,&image,1).expect("child frames");
                task.context.rdi=ctx.rdi;
                #[cfg(feature = "task-workspace-test")]
                {
                    task.task_identity = task_identity;
                    task.context.r15 = task_identity;
                    state.coordinator.directory_mut().reserve_frames(task_identity, lease.addresses().len() as u32)
                        .expect("task B frame quota");
                }
                #[cfg(feature = "package-store-test")]
                { task.package_identity=PACKAGE_BETA_ID; task.context.r9=u64::from(state.completed!=1); }
                #[cfg(any(feature="ata-workspace-test",feature="file-workspace-test"))]
                { task.workspace=22; task.context.r9=u64::from(state.completed); }
                state.tasks[1]=task;
                state.leases[1]=Some(lease);
                #[cfg(all(any(all(feature="file-workspace-test",not(feature="file-fault-test")),all(feature="ata-workspace-test", not(feature="workspace-fault-test"))),not(feature="task-workspace-test")))]
                if state.completed==2 {
                    // Keep B allocated while A explicitly exits through syscall 14.
                    state.tasks[0].context.rax=0;
                    let _=writeln!(Serial,"AIOS WORKSPACE B HELD root={:#x} instance=2",state.tasks[1].root);
                    return &raw const state.tasks[0].context;
                }
                #[cfg(feature = "task-workspace-test")]
                {
                    state.tasks[0].context.rax = task_identity;
                    #[cfg(feature = "approval-recovery-test")]
                    {
                        let _ = writeln!(Serial, "AIOS TASK SUBMIT task={} workspace=22 parent={} deferred=approval",
                            task_identity, state.tasks[0].task_identity);
                    }
                    #[cfg(not(feature = "approval-recovery-test"))]
                    {
                    state.coordinator.yield_task(state.tasks[0].task_identity).expect("parent yields to child");
                    assert_eq!(state.coordinator.dispatch_next().expect("dispatch child"), Some(task_identity));
                    let _ = writeln!(Serial, "AIOS TASK SUBMIT task={} workspace=22 parent={}", task_identity, state.tasks[0].task_identity);
                    }
                }
                #[cfg(not(feature = "approval-recovery-test"))]
                { state.active=1; }
                #[cfg(not(feature = "approval-recovery-test"))]
                { switch_root(task.root); }
            }
        }
        #[cfg(feature="ata-workspace-test")]
        (0x80,_,11..=13) => {
            let workspace=state.tasks[who].workspace;
            debug_assert_eq!(active_root(), state.tasks[who].root);
            let rc=super::ata::workspace_call(workspace,ctx.rdi,ctx.rax,ctx.rsi);
            if ctx.rax!=13 {
                let _=writeln!(Serial,"AIOS WORKSPACE CALL slot={who} instance={} owner={workspace} requested={} op={} result={}",state.completed,ctx.rdi,ctx.rax,rc as i64);
            }
            state.tasks[who].context.rax=rc;
        }
        #[cfg(feature="file-workspace-test")]
        (0x80,_,18..=22) => {
            let result=file_dispatch(state,who,ctx);
            let _=writeln!(Serial,"AIOS FILE CALL slot={who} instance={} owner={} requested={} op={} result={result}",
                state.completed,state.tasks[who].workspace,ctx.rdi,ctx.rax);
            state.tasks[who].context.rax=result as u64;
        }
        #[cfg(feature = "task-workspace-test")]
        (0x80,_,34) => {
            let result: i64 = match state.coordinator.status(ctx.rdi) {
                Ok(TaskStatus::Runnable) => 0,
                Ok(TaskStatus::Running) => 1,
                Ok(TaskStatus::Completed) => 2,
                Ok(TaskStatus::Cancelled) => 3,
                Ok(TaskStatus::AwaitingApproval) => 4,
                Ok(TaskStatus::RecoveryRequired) => 5,
                Ok(TaskStatus::ConflictPaused) => 6,
                Err(_) => -3,
            };
            let _ = writeln!(Serial, "AIOS TASK STATUS task={} target={} status={result}", state.tasks[who].task_identity, ctx.rdi);
            state.tasks[who].context.rax = result as u64;
        }
        #[cfg(feature = "task-workspace-test")]
        (0x80,_,42) => {
            let task = state.tasks[who].task_identity;
            let workspace = state.coordinator.workspace_for(task).map(|workspace| workspace.get()).unwrap_or(0);
            let operation = ctx.rdi;
            let result = task_file_call(state, who, ctx);
            let _ = writeln!(Serial, "AIOS TASK FILE task={task} workspace={workspace} op={operation} result={result}");
            state.tasks[who].context.rax = result as u64;
        }
        (0x80,1,8) => state.tasks[1].context.rax=u64::MAX,
        #[cfg(all(any(all(feature="file-workspace-test",not(feature="file-fault-test")),all(feature="ata-workspace-test", not(feature="workspace-fault-test"))),not(feature="task-workspace-test")))]
        (0x80,0,14) => {
            assert_eq!(state.completed,2);
            assert!(!state.a_relaunched && state.tasks[1].alive);
            let b_root=state.tasks[1].root;
            let available_before=state.pool.as_ref().unwrap().available();
            let _=writeln!(Serial,"AIOS WORKSPACE A EXITED generation=0 b_root={b_root:#x} b_alive=1");
            switch_root(b_root);
            let retired=state.leases[0].take().unwrap();
            let old_root=retired.addresses()[0];
            assert_ne!(active_root(),old_root);
            let pool=state.pool.as_mut().unwrap();
            pool.release(retired).unwrap();
            let image=Image::parse(state.boot_apps[0]).expect("relaunch supervisor ELF");
            let (mut task,lease)=elf_process(pool,state.kernel_tables,&image,0).expect("relaunch supervisor frames");
            task.workspace=11;
            task.context.r9=1;
            state.tasks[0]=task;
            state.leases[0]=Some(lease);
            state.a_relaunched=true;
            assert!(state.tasks[1].alive && state.tasks[1].root==b_root);
            assert_eq!(pool.available(),available_before,"A relaunch leaked physical frames");
            let _=writeln!(Serial,"AIOS WORKSPACE A RELAUNCHED generation=1 old_root={old_root:#x} new_root={:#x} b_root={b_root:#x} b_alive=1 pool={}",task.root,pool.available());
            state.active=0;
            switch_root(task.root);
        }
        #[cfg(all(any(all(feature="file-workspace-test",not(feature="file-fault-test")),all(feature="ata-workspace-test", not(feature="workspace-fault-test"))),not(feature="task-workspace-test")))]
        (0x80,0,16) => {
            assert!(state.a_relaunched && state.tasks[1].alive && state.completed==2);
            state.a_relaunch_verified=true;
            let _=writeln!(Serial,"AIOS WORKSPACE A RECOVERED B ALIVE root={:#x}",state.tasks[1].root);
            state.active=1;
            switch_root(state.tasks[1].root);
        }
        #[cfg(all(any(all(feature="file-workspace-test",not(feature="file-fault-test")),all(feature="ata-workspace-test", not(feature="workspace-fault-test"))),not(feature="task-workspace-test")))]
        (0x80,1,17) => state.tasks[1].context.rax=u64::from(state.a_relaunch_verified),
        (0x80,1,10) => {
            assert_eq!(ctx.rdi,0,"child user-space check failed");
            finish_child(state,0);
        }
        (14,1,_) => {
            let address:u64;
            unsafe{asm!("mov {}, cr2",out(reg) address,options(nomem,nostack,preserves_flags));}
            assert!(address==SUPERVISOR_PROBE && ctx.error&7==5);
            finish_child(state,14);
        }
        #[cfg(not(feature = "task-workspace-test"))]
        (0x80,0,9) => {
            assert_eq!(ctx.rdi,0,"init observed incorrect child status");
            assert_eq!((state.completed,state.abnormal),(128,32));
            assert!(!state.tasks[1].alive);
            switch_root(state.kernel_root);
            let lease=state.leases[0].take().unwrap();
            assert_ne!(active_root(),lease.addresses()[0]);
            let pool=state.pool.as_mut().unwrap();
            pool.release(lease).unwrap();
            assert_eq!(pool.available(),POOL_PAGES);
            let _=writeln!(Serial,"AIOS INIT CYCLES OK normal=96 fault=32 total=128 pool={}",pool.available());
            halt();
        }
        (0x80,_,_) => state.tasks[who].context.rax=(-38i64) as u64,
        _=>{
            let fault_address: u64;
            unsafe { asm!("mov {}, cr2", out(reg) fault_address, options(nomem, nostack, preserves_flags)); }
            let _ = writeln!(Serial, "AIOS SUPERVISOR TRAP pid={who} vector={} error={:#x} cr2={fault_address:#x} rip={:#x}", ctx.vector, ctx.error, ctx.rip);
            panic!("unexpected supervised trap: pid={who} vector={}",ctx.vector)
        },
    }
    &raw const state.tasks[state.active].context
}

fn finish_child(state:&mut State,status:u64) {
    assert!(state.tasks[0].alive && state.tasks[1].alive);
    #[cfg(feature = "task-workspace-test")]
    {
        let child_identity = state.tasks[1].task_identity;
        let child_workspace = state.coordinator.workspace_for(child_identity).expect("live child workspace");
        state.coordinator.complete(child_identity, &mut state.sessions).expect("complete task B");
        let remaining_sessions = state.sessions.count_for_workspace(child_workspace);
        assert_eq!(remaining_sessions, 0, "child browser state must be cleared on completion");
        let _ = writeln!(Serial, "AIOS TASK BROWSER CLEANUP task={child_identity} workspace={} remaining={remaining_sessions}",
            child_workspace.get());
        let next_identity = state.coordinator.dispatch_next().expect("dispatch remaining task");
        #[cfg(feature = "approval-recovery-test")]
        if next_identity.is_none()
            && state.coordinator.status(state.tasks[0].task_identity).expect("paused task status") == TaskStatus::AwaitingApproval
        {
            assert_eq!(state.approval_mode, 0);
            switch_root(state.kernel_root);
            let retired = state.leases[1].take().unwrap();
            assert_ne!(active_root(), retired.addresses()[0]);
            let pool = state.pool.as_mut().unwrap();
            pool.release(retired).unwrap();
            assert_eq!(pool.available(), state.init_pool, "completed B leaked task frames");
            state.tasks[1] = EMPTY;
            state.completed += 1;
            state.abnormal += u32::from(status != 0);
            state.active = 0;
            let _ = writeln!(Serial, "AIOS AR5 AWAITING B COMPLETED task={} workspace=11", state.tasks[0].task_identity);
            ar5_qemu_exit();
        }
        assert_eq!(next_identity, Some(state.tasks[0].task_identity));
    }
    switch_root(state.tasks[0].root);
    let lease=state.leases[1].take().unwrap();
    assert_ne!(active_root(),lease.addresses()[0]);
    let pool=state.pool.as_mut().unwrap();
    pool.release(lease).unwrap();
    assert_eq!(pool.available(),state.init_pool,"child leaked physical frames");
    state.tasks[1]=EMPTY;
    state.completed+=1;
    state.abnormal+=u32::from(status!=0);
    state.tasks[0].context.rax=status;
    state.active=0;
}

#[cfg(feature = "task-workspace-test")]
fn finish_coordinated_task(state: &mut State, slot: usize, incoming: Context) -> *const Context {
    let status = incoming.rdi;
    assert_eq!(status, 0, "ring 3 task reported failure");
    let identity = state.tasks[slot].task_identity;
    let workspace = state.coordinator.workspace_for(identity).expect("live task workspace");
    #[cfg(feature = "m33-workbench")]
    if state.tasks[slot].result_capacity != 0 {
        use aios::task_coordinator::MAX_RESULT_BYTES;
        let capacity = usize::from(state.tasks[slot].result_capacity).min(MAX_RESULT_BYTES);
        let length = usize::try_from(incoming.rsi).ok().filter(|length| *length <= capacity);
        let mut result = [0u8; MAX_RESULT_BYTES];
        let retained = length.is_some_and(|length| {
            user_range(state.tasks[slot].root, state.tasks[slot].result_address, length, false)
                && copy_user_in(state.tasks[slot].root, state.tasks[slot].result_address, &mut result[..length])
                && state.coordinator.retain_result(identity, &result[..length]).is_ok()
        });
        if !retained {
            let _ = writeln!(Serial, "AIOS M33 TASK RESULT REJECTED task={identity}");
        }
    }
    #[cfg(feature = "approval-recovery-test")]
    if state.approval_mode == 1 {
        super::ata::approval_complete_after_receipt(&mut state.coordinator, identity, &mut state.sessions)
            .expect("complete recovered task after durable receipt");
    } else if state.coordinator.has_workflow(identity).expect("task workflow lookup") {
        super::ata::approval_complete_after_approval(&mut state.coordinator, identity, &mut state.sessions)
            .expect("complete approved guest task after durable approval");
    } else {
        state.coordinator.complete(identity, &mut state.sessions).expect("complete submitted task");
    }
    #[cfg(not(feature = "approval-recovery-test"))]
    state.coordinator.complete(identity, &mut state.sessions).expect("complete submitted task");
    #[cfg(feature = "m33-workbench")]
    if let Some(app_id) = state.tasks[slot].result_app {
        unsafe {
            if ptr::addr_of!(PACKAGE_REGISTRY_READY).read() {
                (&mut *ptr::addr_of_mut!(PACKAGE_REGISTRY)).assume_init_mut()
                    .revoke_app_workspace(app_id, workspace)
                    .expect("revoke task-scoped provider grant after task completion");
            }
        }
    }
    let remaining_sessions = state.sessions.count_for_workspace(workspace);
    assert_eq!(remaining_sessions, 0, "task browser state must be cleared on completion");
    let _ = writeln!(Serial, "AIOS TASK BROWSER CLEANUP task={identity} workspace={} remaining={remaining_sessions}",
        workspace.get());
    state.completed += 1;
    let retired = state.leases[slot].take().expect("live task lease");
    if let Some(next_identity) = state.coordinator.dispatch_next().expect("dispatch after completion") {
        let next = state.tasks.iter().position(|task| task.alive && task.task_identity == next_identity)
            .expect("coordinator task has a ring context");
        switch_root(state.tasks[next].root);
        state.pool.as_mut().unwrap().release(retired).expect("release task frames after CR3 switch");
        state.tasks[slot] = EMPTY;
        state.active = next;
        let _ = writeln!(Serial, "AIOS TASK COMPLETE task={} remaining={}", identity, next_identity);
        &raw const state.tasks[next].context
    } else {
        switch_root(state.kernel_root);
        state.pool.as_mut().unwrap().release(retired).expect("release final task frames after CR3 switch");
        state.tasks[slot] = EMPTY;
        let _ = writeln!(Serial, "AIOS TASK WORKFLOW PASS completed={} pool={}", state.completed, state.pool.as_ref().unwrap().available());
        #[cfg(feature = "approval-recovery-test")]
        {
            if state.approval_mode == 1 {
                assert_eq!(state.effect_invocations, 1, "effect adapter must run exactly once");
                let _ = writeln!(Serial, "AIOS AR5 QEMU PASS completed={} adapter_invocations=1", state.completed);
            } else if state.approval_mode == 2 {
                assert_eq!(state.effect_invocations, 0, "receipt replay must not invoke adapter");
                let _ = writeln!(Serial, "AIOS AR5 RECEIPT REPLAY PASS adapter_invocations=0");
            }
            ar5_qemu_exit();
        }
        #[cfg(not(feature = "approval-recovery-test"))]
        halt()
    }
}
