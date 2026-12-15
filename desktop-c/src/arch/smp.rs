//! Standard x86-64 bare-metal SMP (Intel SDM / AMD APM xAPIC INIT-SIPI-SIPI) +
//! Lock-free parallel worker pool for Ring-3 AVX2+FMA inference callbacks.
//!
//! Hardware-portable across physical Intel/AMD x86-64 PCs and VMware/QEMU/KVM.
//! Automatically degrades cleanly to 1 CPU on single-core machines.

use core::arch::{asm, global_asm, x86_64::{__cpuid, __cpuid_count}};
use core::ptr;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub const MAX_CPUS: usize = 16;
const TRAMPOLINE_ADDR: usize = 0x8000;
const TRAMPOLINE_VEC: u32 = (TRAMPOLINE_ADDR >> 12) as u32; // 0x08
const PARAM_BASE: usize = 0x8F00;

/// 16 KiB per-AP kernel stack (64-byte aligned, -50% kernel stack RAM).
#[repr(C, align(64))]
struct ApStack([u8; 16384]);

static mut AP_STACKS: [ApStack; MAX_CPUS] = [const { ApStack([0; 16384]) }; MAX_CPUS];

#[unsafe(no_mangle)]
static SMP_NEXT_ID: AtomicUsize = AtomicUsize::new(1);
static SMP_ONLINE: AtomicUsize = AtomicUsize::new(1);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SmpDispatchDesc {
    /// Entry point `extern "win64" fn(tid: usize, nthreads: usize, ctx: usize)` in workbench address space.
    pub worker_fn: u64,
    pub ctx: u64,
    pub max_threads: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ActiveJob {
    cr3: u64,
    worker_fn: u64,
    ctx: u64,
    active_cpus: usize,
}

static mut SMP_JOB: ActiveJob = ActiveJob {
    cr3: 0,
    worker_fn: 0,
    ctx: 0,
    active_cpus: 1,
};

static SMP_EPOCH: AtomicU64 = AtomicU64::new(0);
static SMP_REMAINING: AtomicUsize = AtomicUsize::new(0);

// Position-independent 16->32->64-bit AP startup trampoline copied to physical 0x8000.
global_asm!(
    ".section .rodata",
    ".balign 16",
    ".global aios_smp_trampoline_start",
    ".global aios_smp_trampoline_end",
    "aios_smp_trampoline_start:",
    ".code16",
    "cli",
    "cld",
    "xor ax, ax",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "lgdt [0x8F40]",
    "mov eax, cr0",
    "or eax, 1",
    "mov cr0, eax",
    "ljmp 0x08, 0x8040",
    ".space 0x40 - (. - aios_smp_trampoline_start), 0x90",
    ".code32",
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov eax, cr4",
    "or eax, 0x20",          // CR4.PAE (SMEP=0, SMAP=0)
    "mov cr4, eax",
    "mov eax, [0x8F00]",     // kernel_root PML4 (< 4 GiB)
    "mov cr3, eax",
    "mov ecx, 0xC0000080",   // IA32_EFER
    "rdmsr",
    "or eax, 0x900",         // LME (bit 8) | NXE (bit 11)
    "wrmsr",
    "mov eax, cr0",
    "or eax, 0x80000001",    // PG | PE
    "mov cr0, eax",
    "lgdt [0x8F10]",
    "ljmp 0x08, 0x8090",
    ".space 0x90 - (. - aios_smp_trampoline_start), 0x90",
    ".code64",
    "mov ax, 0x10",
    "mov ds, ax",
    "mov es, ax",
    "mov ss, ax",
    "mov fs, ax",
    "mov gs, ax",
    "mov rax, [0x8F08]",
    "jmp rax",
    "aios_smp_trampoline_end:",
);

unsafe extern "C" {
    static aios_smp_trampoline_start: u8;
    static aios_smp_trampoline_end: u8;
}

#[unsafe(naked)]
unsafe extern "C" fn aios_ap_entry_trampoline() -> ! {
    core::arch::naked_asm!(
        "mov rax, 1",
        "lock xadd [rip + {next_id}], rax",
        "cmp rax, {max_cpus}",
        "jae 2f",
        "mov rcx, rax",
        "lea rdx, [rip + {stacks}]",
        "inc rax",
        "shl rax, 14",              // (cpu_id + 1) * 16384
        "lea rsp, [rdx + rax - 32]",// 16-byte aligned before `call` (Win64 ABI requires rsp%16==0 before call!)
        "call {rust_entry}",
        "2:",
        "cli",
        "hlt",
        "jmp 2b",
        next_id = sym SMP_NEXT_ID,
        max_cpus = const MAX_CPUS,
        stacks = sym AP_STACKS,
        rust_entry = sym ap_rust_main,
    );
}

#[inline]
pub(crate) fn ap_enable_fpu_avx() {
    let leaf0 = __cpuid(0);
    let leaf1 = __cpuid(1);
    let has_xsave_avx = (leaf1.ecx & ((1 << 26) | (1 << 28))) == ((1 << 26) | (1 << 28));
    let mut xcr0_mask: u32 = if has_xsave_avx { 7 } else { 0 };
    if has_xsave_avx && leaf0.eax >= 0xD {
        let leaf7 = __cpuid_count(7, 0);
        let has_avx512_vnni = (leaf7.ebx & ((1 << 16) | (1 << 30) | (1 << 31)))
            == ((1 << 16) | (1 << 30) | (1 << 31))
            && (leaf7.ecx & (1 << 11)) != 0;
        let leafd = __cpuid_count(0xD, 0);
        if has_avx512_vnni && (leafd.eax & 0xE7) == 0xE7 && leafd.ecx <= 2688 {
            xcr0_mask = 0xE7;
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
            cr4 |= 1 << 18;
        }
        asm!("mov cr4, {}", in(reg) cr4, options(nomem, nostack, preserves_flags));
        if xcr0_mask != 0 {
            asm!("xsetbv", in("ecx") 0u32, in("eax") xcr0_mask, in("edx") 0u32, options(nomem, nostack, preserves_flags));
        }
        asm!("fninit", options(nostack));
        let mxcsr: u32 = 0x1f80;
        asm!("ldmxcsr [{}]", in(reg) &mxcsr, options(nostack));
    }
}

extern "win64" fn ap_rust_main(cpu_id: usize) -> ! {
    ap_enable_fpu_avx();
    SMP_ONLINE.fetch_add(1, Ordering::Release);

    let mut seen_epoch = 0u64;
    let mut current_cr3 = 0u64;
    loop {
        let ep = SMP_EPOCH.load(Ordering::Acquire);
        if ep == seen_epoch {
            core::hint::spin_loop();
            continue;
        }
        seen_epoch = ep;
        let job = unsafe { ptr::addr_of!(SMP_JOB).read() };
        if cpu_id < job.active_cpus {
            if job.cr3 != current_cr3 {
                unsafe {
                    asm!("mov cr3, {}", in(reg) job.cr3, options(nostack, preserves_flags));
                }
                current_cr3 = job.cr3;
            }
            let func: extern "win64" fn(usize, usize, usize) =
                unsafe { core::mem::transmute(job.worker_fn as usize) };
            func(cpu_id, job.active_cpus, job.ctx as usize);
        }
        SMP_REMAINING.fetch_sub(1, Ordering::Release);
    }
}

#[inline]
fn apic_write_icr(apic_base: u64, lo: u32) {
    unsafe {
        if (apic_base & 0x400) != 0 {
            asm!(
                "wrmsr",
                in("ecx") 0x830u32,
                in("eax") lo,
                in("edx") 0u32,
                options(nomem, nostack, preserves_flags)
            );
        } else {
            let mmio = (apic_base & !0xfff) as usize;
            ptr::without_provenance_mut::<u32>(mmio + 0x310).write_volatile(0);
            ptr::without_provenance_mut::<u32>(mmio + 0x300).write_volatile(lo);
        }
    }
}

#[inline]
fn spin_delay_cycles(cycles: u64) {
    let start = unsafe { core::arch::x86_64::_rdtsc() };
    while unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(start) < cycles {
        core::hint::spin_loop();
    }
}

/// Wake all AP cores using standard x86-64 xAPIC `INIT-SIPI-SIPI` broadcast.
pub fn init(apic_base: u64, kernel_root: u64) -> usize {
    let start = &raw const aios_smp_trampoline_start as usize;
    let end = &raw const aios_smp_trampoline_end as usize;
    let len = end - start;
    assert!(len <= 0xE00, "SMP trampoline too large");

    unsafe {
        let dst = ptr::without_provenance_mut::<u8>(TRAMPOLINE_ADDR);
        ptr::copy_nonoverlapping(start as *const u8, dst, len);

        ptr::without_provenance_mut::<u64>(PARAM_BASE).write_volatile(kernel_root);
        ptr::without_provenance_mut::<u64>(PARAM_BASE + 8)
            .write_volatile(aios_ap_entry_trampoline as *const () as usize as u64);

        let gdt64: [u64; 3] = [0, 0x00AF_9A00_0000_FFFF, 0x00CF_9200_0000_FFFF];
        for (i, &e) in gdt64.iter().enumerate() {
            ptr::without_provenance_mut::<u64>(PARAM_BASE + 0x20 + i * 8).write_volatile(e);
        }
        ptr::without_provenance_mut::<u16>(PARAM_BASE + 0x10).write_volatile(23);
        ptr::without_provenance_mut::<u32>(PARAM_BASE + 0x12).write_volatile((PARAM_BASE + 0x20) as u32);

        let gdt32: [u64; 3] = [0, 0x00CF_9A00_0000_FFFF, 0x00CF_9200_0000_FFFF];
        for (i, &e) in gdt32.iter().enumerate() {
            ptr::without_provenance_mut::<u64>(PARAM_BASE + 0x50 + i * 8).write_volatile(e);
        }
        ptr::without_provenance_mut::<u16>(PARAM_BASE + 0x40).write_volatile(23);
        ptr::without_provenance_mut::<u32>(PARAM_BASE + 0x42).write_volatile((PARAM_BASE + 0x50) as u32);
    }

    apic_write_icr(apic_base, 0x000C_4500);
    spin_delay_cycles(30_000_000);
    apic_write_icr(apic_base, 0x000C_4600 | TRAMPOLINE_VEC);
    spin_delay_cycles(1_500_000);
    apic_write_icr(apic_base, 0x000C_4600 | TRAMPOLINE_VEC);
    spin_delay_cycles(45_000_000);

    SMP_ONLINE.load(Ordering::Acquire)
}

#[inline]
pub fn online_cpus() -> usize {
    SMP_ONLINE.load(Ordering::Acquire)
}

/// Start AP workers `1..active_cpus` asynchronously; BSP runs slice `0` in Ring 3 then calls `wait()`.
pub fn start_workers(cr3: u64, desc: SmpDispatchDesc) -> usize {
    let total_cpus = online_cpus().min(MAX_CPUS);
    let active_cpus = total_cpus.min(desc.max_threads as usize).max(1);
    if active_cpus <= 1 {
        return 1;
    }
    unsafe {
        ptr::addr_of_mut!(SMP_JOB).write(ActiveJob {
            cr3,
            worker_fn: desc.worker_fn,
            ctx: desc.ctx,
            active_cpus,
        });
    }
    SMP_REMAINING.store(total_cpus - 1, Ordering::Release);
    SMP_EPOCH.fetch_add(1, Ordering::AcqRel);
    active_cpus
}

/// Wait for all AP workers to finish the current epoch.
pub fn wait_workers() {
    while SMP_REMAINING.load(Ordering::Acquire) != 0 {
        core::hint::spin_loop();
    }
}
