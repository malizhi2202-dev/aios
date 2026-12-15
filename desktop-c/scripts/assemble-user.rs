#![no_std]

core::arch::global_asm!(include_str!(env!("AIOS_USER_ASM")));
