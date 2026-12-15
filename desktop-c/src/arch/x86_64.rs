use core::{arch::asm, fmt};

const COM1: u16 = 0x3f8;

pub(super) fn out(port: u16, value: u8) {
    // SAFETY: kernel is privileged and this module uses the guest COM1 ports.
    unsafe { asm!("out dx, al", in("dx") port, in("al") value, options(nomem, nostack, preserves_flags)) };
}

pub(super) fn input(port: u16) -> u8 {
    let value: u8;
    // SAFETY: kernel is privileged and this module uses the guest COM1 ports.
    unsafe { asm!("in al, dx", in("dx") port, out("al") value, options(nomem, nostack, preserves_flags)) };
    value
}

pub(super) fn io_wait() {
    out(0x80, 0);
}

pub struct Serial;

impl Serial {
    pub fn initialize() -> Self {
        out(COM1 + 1, 0);
        out(COM1 + 3, 0x80);
        out(COM1, 1); // 115200 baud
        out(COM1 + 1, 0);
        out(COM1 + 3, 3); // 8N1
        out(COM1 + 2, 0xc7);
        out(COM1 + 4, 0x03);
        Self
    }

    fn write_byte(byte: u8) -> fmt::Result {
        for _ in 0..100_000 {
            if input(COM1 + 5) & 0x20 != 0 {
                out(COM1, byte);
                return Ok(());
            }
            core::hint::spin_loop();
        }
        Err(fmt::Error)
    }
}

impl fmt::Write for Serial {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for byte in text.bytes() {
            if byte == b'\n' {
                Self::write_byte(b'\r')?;
            }
            Self::write_byte(byte)?;
        }
        Ok(())
    }
}

pub fn disable_interrupts() {
    // SAFETY: single-CPU bootstrap owns the interrupt state after UEFI handoff.
    unsafe { asm!("cli", options(nomem, nostack)) };
}

pub fn halt() -> ! {
    disable_interrupts();
    loop {
        // SAFETY: guest CPU is privileged; interrupts are intentionally disabled.
        unsafe { asm!("hlt", options(nomem, nostack)) };
    }
}
