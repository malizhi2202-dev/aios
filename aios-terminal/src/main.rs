//! Single-purpose AIOS image. Firmware supplies the read-only model and GOP.
//! After ExitBootServices there is no filesystem, desktop, network or shell.
#![no_std]
#![no_main]
#![allow(dead_code)]
#[path = "../../desktop-c/src/arch/x86_64.rs"]
mod arch;
#[path = "../../desktop-c/src/cjk_glyphs.rs"]
mod cjk_glyphs;
mod direct;
#[path = "../../desktop-c/src/display.rs"]
mod display;
#[path = "../../desktop-c/src/input/mod.rs"]
mod input;
#[path = "../../desktop-c/user/qwen/mod.rs"]
mod qwen;
#[path = "../../desktop-c/src/arch/smp.rs"]
mod smp;
mod uefi;
use arch::Serial;
use core::{
    arch::{asm, x86_64::_rdtsc},
    fmt::Write,
    ptr,
};
use display::{DisplayInfo, DrawCommand};
use input::{Key, KeyboardDecoder, PinyinComposer};
#[panic_handler]
fn panic(info: &core::panic::PanicInfo) -> ! {
    let _ = writeln!(Serial, "TERMINAL PANIC {info}");
    arch::halt()
}
#[repr(align(4096))]
struct Tables([[u64; 512]; 11]);
static mut TABLES: Tables = Tables([[0; 512]; 11]);
fn root() -> u64 {
    (&raw const TABLES) as u64
}
fn cycles() -> u64 {
    unsafe { _rdtsc() }
}
// Tables 0..5 cover the 4 GiB bootstrap identity map. At PML4[1], put
// the 26 MiB scratch arena and verified noncontiguous GGUF at the guest ABI addresses.
unsafe fn activate(model: &uefi::qwen::Region, info: DisplayInfo) {
    let p = root();
    assert!(p + 11 * 4096 < 1 << 32);
    let t = unsafe { &mut (*(&raw mut TABLES)).0 };
    let table = |i: u64| (p + 4096 * i) | 3;
    t[0][0] = table(1);
    let (lo, hi) = display::uncached_huge_page_range(info).unwrap();
    for b in 0..4 {
        t[1][b] = table(2 + b as u64);
        for i in 0..512 {
            let a = ((b * 512 + i) as u64) << 21;
            let io = (lo..hi).contains(&a) || a >= 0xfee00000;
            t[2 + b][i] = a | 0x83 | if io { 0x18 } else { 0 };
        }
    }
    const NX: u64 = 1 << 63;
    t[0][1] = table(6) | NX;
    t[6][0] = table(7);
    for i in 0..uefi::qwen::SCRATCH_PAGES {
        t[7][1 + i] = (model.scratch + ((i as u64) << 21)) | 0x83;
    }
    for b in 0..3 {
        t[6][1 + b] = table(8 + b as u64);
    }
    for i in 0..uefi::qwen::PAGES {
        t[8 + i / 512][i % 512] = (model.groups[i / 32] + ((i as u64 % 32) << 21)) | 0x81;
    }
    // EFER.NXE and CR0.WP for the read-only model.
    unsafe {
        asm!("rdmsr","or eax, 0x800","wrmsr",in("ecx")0xc0000080u32,out("eax") _,out("edx") _);
        asm!("mov rax,cr0","or rax,0x10000","mov cr0,rax","mov cr3,{}",in(reg)p,out("rax") _);
    }
}
struct Line<const N: usize> {
    bytes: [u8; N],
    n: usize,
}
impl<const N: usize> Line<N> {
    fn new() -> Self {
        Self {
            bytes: [0; N],
            n: 0,
        }
    }
    fn text(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.n]).unwrap()
    }
}
impl<const N: usize> Write for Line<N> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        if self.n + s.len() > N {
            return Err(core::fmt::Error);
        }
        self.bytes[self.n..self.n + s.len()].copy_from_slice(s.as_bytes());
        self.n += s.len();
        Ok(())
    }
}
const BG: u32 = 0x0a1521;
const FG: u32 = 0xe8edf5;
const TEAL: u32 = 0x60dfc6;
const DIM: u32 = 0x9eb5cd;
static mut SCREEN: [u32; 1024 * 768] = [0; 1024 * 768];
struct Term {
    info: DisplayInfo,
    mhz: u64,
    cpus: usize,
    keyboard: KeyboardDecoder,
}
fn buffer() -> *mut u8 {
    (&raw mut SCREEN).cast()
}
impl Term {
    fn blank(&self, y: u32, h: u32) {
        let row = self.info.stride() as usize;
        // Only the BSP renders. Workers never touch SCREEN.
        unsafe {
            core::slice::from_raw_parts_mut(
                buffer().cast::<u32>().add(y as usize * row),
                row * h as usize,
            )
        }
        .fill(BG)
    }
    fn show(&self, y: u32, h: u32) {
        let stride = self.info.stride() as usize * 4;
        let off = y as usize * stride;
        unsafe {
            ptr::copy_nonoverlapping(
                buffer().add(off),
                (self.info.base() as *mut u8).add(off),
                stride * h as usize,
            );
        }
    }
    fn line(&self, x: i32, y: i32, color: u32, msg: &str) {
        if msg.is_empty() {
            return;
        }
        let d = DrawCommand {
            opcode: display::DRAW_LABEL,
            x,
            y,
            color: color | 0x01000000,
            text_ptr: msg.as_ptr() as u64,
            text_len: msg.len() as u32,
            ..DrawCommand::EMPTY
        };
        let b = unsafe { core::slice::from_raw_parts_mut(buffer(), self.info.required_bytes()) };
        display::render_draw_commands(b, self.info, &[d], &[msg.as_bytes()], 0, u64::MAX).unwrap();
    }
    fn wrap(&self, start: i32, end: i32, color: u32, mut msg: &str) {
        let mut y = start;
        while y < end && !msg.is_empty() {
            let (mut len, mut cols) = (0, 0);
            for c in msg.chars() {
                cols += if c.is_ascii() { 1 } else { 2 };
                if c == '\n' || cols > 86 || len + c.len_utf8() > 128 {
                    break;
                }
                len += c.len_utf8();
            }
            self.line(38, y, color, &msg[..len]);
            y += 27;
            msg = &msg[len..];
            msg = msg.strip_prefix('\n').unwrap_or(msg);
        }
    }
    fn header(&self) {
        self.blank(0, 768);
        self.line(
            38,
            30,
            TEAL,
            "AIOS   /   TERMINAL                                   Qwen3 4B Instruct 2507",
        );
        let mut s = Line::<120>::new();
        write!(
            s,
            "CPU only    {} vCPU    AVX2 + FMA    Q4_K_M    {} MHz TSC",
            self.cpus, self.mhz
        )
        .unwrap();
        self.line(38, 68, DIM, s.text());
        self.line(38, 125, TEAL, ">  QUESTION");
        self.line(38, 247, TEAL, "<  ANSWER");
        self.line(
            38,
            716,
            DIM,
            "Enter   send     Esc   cancel     Ctrl+Space   Pinyin     Fallback: English",
        );
        self.show(0, 768)
    }
    fn key(&mut self) -> Option<input::InputEvent> {
        let status = arch::input(0x64);
        if status & 1 == 0 {
            return None;
        }
        let b = arch::input(0x60);
        if status & 32 != 0 {
            return None;
        }
        self.keyboard.feed(b).filter(|e| e.pressed)
    }
    fn read<const PROBE: bool>(&mut self, mut scan: &[u8]) -> Line<128> {
        let mut q = Line::<128>::new();
        let mut ime = PinyinComposer::new();
        let mut zh = false;
        loop {
            self.blank(608, 98);
            self.wrap(612, 665, FG, q.text());
            let mut hint = Line::<128>::new();
            let _ = write!(
                hint,
                "{}   {}/128 B  >  {}   ",
                if zh { "ZH" } else { "EN" },
                q.n,
                ime.composition()
            );
            for (i, c) in ime.candidates().iter().take(6).enumerate() {
                let _ = write!(hint, "{} {}  ", i + 1, c);
            }
            self.line(38, 674, TEAL, hint.text());
            self.show(608, 98);
            let e = loop {
                if PROBE {
                    let (code, rest) = scan.split_first().expect("scan probe missing Enter");
                    scan = rest;
                    if let Some(e) = self.keyboard.feed(*code).filter(|e| e.pressed) {
                        break e;
                    }
                } else {
                    if let Some(e) = self.key() {
                        break e;
                    }
                    // Avoid a continuous stream of port reads while waiting.
                    for _ in 0..256 {
                        core::hint::spin_loop()
                    }
                }
            };
            if e.modifiers.control && matches!(e.key, Key::Ascii(b' ')) {
                zh = !zh;
                ime = PinyinComposer::new();
                continue;
            }
            if zh
                && (!ime.composition().is_empty()
                    || matches!(e.key, Key::Ascii(b'a'..=b'z' | b'A'..=b'Z')))
            {
                if let Some(i) = ime.feed(e).commit_candidate {
                    if let Ok(n) = ime.commit(i, &mut q.bytes[q.n..]) {
                        q.n += n
                    }
                }
                continue;
            }
            match e.key {
                Key::Enter if q.n > 0 => return q,
                Key::Backspace => {
                    if let Some(c) = q.text().chars().last() {
                        q.n -= c.len_utf8()
                    }
                }
                Key::Escape => q.n = 0,
                _ => {
                    if let Some(c) = e.unicode.filter(|c| !c.is_control()) {
                        let _ = q.write_char(c);
                    }
                }
            }
        }
    }
    fn run(&mut self, q: &str, limit: usize, trial: usize) {
        self.blank(154, 86);
        self.wrap(161, 234, FG, q);
        self.show(154, 86);
        self.blank(278, 429);
        self.line(38, 292, DIM, "Generating ...");
        self.show(278, 429);
        let mut first = 0;
        let mut last = 0;
        let mut checked = 0;
        let mut bytes = [0u8; 2048];
        let mut len = 0;
        let mut count = 0;
        let mut ids = [0u32; 96];
        let mut stopped = false;
        let start = cycles();
        // Same engine, token callback and cancellation path for both builds.
        let _ = unsafe {
            direct::answer(
                q.as_bytes(),
                limit,
                |_, _| {
                    let now = cycles();
                    if now - checked > self.mhz * 25000 {
                        checked = now;
                        if matches!(self.key().map(|e| e.key), Some(Key::Escape)) {
                            stopped = true;
                        }
                    }
                    !stopped
                },
                |id, reply| {
                    last = cycles() - start;
                    if count == 0 {
                        first = last
                    }
                    ids[count] = id;
                    count += 1;
                    len = reply.len().min(bytes.len());
                    bytes[..len].copy_from_slice(&reply[..len]);
                },
            )
        };
        let us = (cycles() - start) / self.mhz;
        let first = first / self.mhz;
        let last = last / self.mhz;
        let decode = (count.saturating_sub(1) as u64) * 100_000_000 / (last - first).max(1);
        let total = count as u64 * 100_000_000 / us.max(1);
        let answer = match core::str::from_utf8(&bytes[..len]) {
            Ok(s) => s,
            Err(e) => core::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap(),
        };
        self.blank(278, 429);
        self.wrap(290, 572, FG, answer);
        let mut s = Line::<128>::new();
        write!(
            s,
            "{}   {} tok   TTFT {} ms   total {} ms   decode {}.{:02} tok/s   E2E {}.{:02} tok/s",
            if stopped {
                "STOP"
            } else if count == 0 {
                "EMPTY"
            } else if count == limit {
                "LIMIT"
            } else {
                "DONE"
            },
            count,
            first / 1000,
            us / 1000,
            decode / 100,
            decode % 100,
            total / 100,
            total % 100
        )
        .unwrap();
        self.line(38, 577, TEAL, s.text());
        self.show(278, 429);
        #[cfg(feature = "terminal-bench")]
        {
            let _ = writeln!(
                Serial,
                "TEST {trial} {count} {first} {last} {us} {q}\nIDS {:?}\nANSWER {answer}\nEND",
                &ids[..count]
            );
            if trial == 3 {
                self.capture()
            }
        }
        let _ = trial;
    }
    // Lossless run-length encoding of the actual pixels just copied to GOP.
    #[cfg(feature = "terminal-bench")]
    fn capture(&self) {
        let frame = unsafe { core::slice::from_raw_parts(buffer().cast::<u32>(), 1024 * 768) };
        let _ = writeln!(Serial, "FRAME 1024 768");
        for row in frame.chunks_exact(1024) {
            let mut i = 0;
            while i < 1024 {
                let mut j = i + 1;
                while j < 1024 && row[i] == row[j] {
                    j += 1
                }
                let _ = write!(Serial, "{:x}.{:x},", j - i, row[i]);
                i = j;
            }
            let _ = writeln!(Serial);
        }
        let _ = writeln!(Serial, "ENDFRAME");
    }
}
// Firmware may enter with CR4.OSXSAVE clear. Enable YMM before even
// the Rust prologue can spill a vector. Preserve both UEFI argument registers.
#[unsafe(naked)]
#[unsafe(no_mangle)]
extern "efiapi" fn efi_main(_: uefi::Handle, _: *const uefi::SystemTable) -> usize {
    core::arch::naked_asm!(
        "push rbx","mov r8, rcx","mov r9, rdx","mov eax, 1","cpuid",
        "and ecx, 0x14001000","cmp ecx, 0x14001000","jne 2f",
        "mov eax, 7","xor ecx, ecx","cpuid","test ebx, 32","jz 2f",
        "mov rax, cr4","or rax, 0x40600","mov cr4, rax",
        "xor ecx, ecx","xor edx, edx","mov eax, 7","xsetbv",
        "mov rcx, r8","mov rdx, r9","pop rbx","jmp {entry}",
        "2:","pop rbx","mov rax, 0x8000000000000003","ret",entry=sym enter
    )
}
extern "efiapi" fn enter(image: uefi::Handle, table: *const uefi::SystemTable) -> usize {
    let mut serial = Serial::initialize();
    let _ = writeln!(serial, "AIOS TERMINAL BOOT");
    let f = core::arch::x86_64::__cpuid(1);
    assert!(
        f.ecx & (1 << 12) != 0
            && f.ecx & (1 << 26) != 0
            && core::arch::x86_64::__cpuid_count(7, 0).ebx & 32 != 0
    );
    smp::ap_enable_fpu_avx();
    let mhz = unsafe { uefi::terminal_clock(table) };
    assert!(mhz > 100);
    unsafe { uefi::qwen::prepare(table) };
    let handoff = unsafe { uefi::handoff(image, table) }.unwrap();
    arch::disable_interrupts();
    let info = display::validate(handoff.display.unwrap()).unwrap();
    assert_eq!(
        (info.width(), info.height(), info.stride()),
        (1024, 768, 1024)
    );
    let Some(model) = uefi::qwen::region() else {
        let term = Term {
            info,
            mhz,
            cpus: 1,
            keyboard: KeyboardDecoder::new(),
        };
        term.blank(0, 768);
        term.line(38, 80, TEAL, "AIOS   /   TERMINAL");
        term.line(
            38,
            150,
            FG,
            "Model unavailable. Check RAM and the verified model disk.",
        );
        term.show(0, 768);
        arch::halt()
    };
    smp::ap_enable_fpu_avx();
    unsafe { activate(model, info) };
    let apic: u32;
    unsafe {
        asm!("rdmsr",in("ecx")0x1bu32,out("eax")apic,out("edx") _);
    }
    assert_eq!(apic & 0xc00, 0x800);
    let cpus = smp::init(apic as u64, root());
    let mut term = Term {
        info,
        mhz,
        cpus,
        keyboard: KeyboardDecoder::new(),
    };
    // Enable the first PS/2 port. The terminal polls it after firmware exit.
    for _ in 0..100_000 {
        if arch::input(0x64) & 2 == 0 {
            arch::out(0x64, 0xae);
            break;
        }
        core::hint::spin_loop()
    }
    term.header();
    let _ = writeln!(
        serial,
        "TERMINAL READY cpus={cpus} mhz={mhz} format={:?}",
        info.format()
    );
    #[cfg(feature = "terminal-bench")]
    {
        for trial in 0..=3 {
            for q in [
                "为什么白天的天空是蓝色的？",
                "请写一段关于城市绿地如何缓解热岛效应的论文摘要，限四十字。",
            ] {
                term.run(q, if trial == 0 { 8 } else { 64 }, trial)
            }
        }
        // Exercise the real decoder, editing loop, IME and submission after timing.
        let ascii = term.read::<true>(&[0x1c, 0x2d, 0x01, 0x23, 0x12, 0x0e, 0x17, 0x1c]);
        assert_eq!(ascii.text(), "hi");
        let _ = writeln!(serial, "INPUT ASCII editing PASS");
        let zh = term.read::<true>(&[
            0x1d, 0x39, 0xb9, 0x9d, 0x31, 0x17, 0x23, 0x1e, 0x18, 0x39, 0x1c,
        ]);
        assert_eq!(zh.text(), "你好");
        let _ = writeln!(serial, "INPUT Pinyin PASS");
        let _ = writeln!(serial, "BENCH DONE");
    }
    loop {
        let q = term.read::<false>(&[]);
        term.run(q.text(), 96, 0)
    }
}
