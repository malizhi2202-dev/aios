use std::{convert::TryInto, env, fs};

fn u16_at(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("u16 field"))
}
fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("u32 field"))
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("u64 field"))
}

fn main() {
    let path = env::args().nth(1).expect("usage: inspect-user-elf FILE");
    let bytes = fs::read(&path).unwrap_or_else(|error| panic!("{}: {}", path, error));
    assert!(bytes.len() >= 64 && &bytes[..4] == b"\x7fELF", "invalid ELF image");
    assert_eq!(bytes[4], 2, "ELF class must be 64-bit");
    assert_eq!(bytes[5], 1, "ELF byte order must be little-endian");
    assert_eq!(u16_at(&bytes, 16), 2, "ELF must be executable");
    assert_eq!(u16_at(&bytes, 18), 62, "ELF machine must be x86-64");
    let entry = u64_at(&bytes, 24);
    let phoff = u64_at(&bytes, 32) as usize;
    let phentsize = u16_at(&bytes, 54) as usize;
    let phnum = u16_at(&bytes, 56) as usize;
    assert_eq!(phentsize, 56, "unexpected program-header size");
    assert!(phnum > 0 && phoff.checked_add(phentsize * phnum).is_some_and(|end| end <= bytes.len()), "invalid program-header table");

    println!("ELF64 x86-64 executable: {path}");
    println!("  entry 0x{entry:016x}");
    println!("  program headers {phnum}");
    let mut executable_entry = false;
    for index in 0..phnum {
        let offset = phoff + index * phentsize;
        if u32_at(&bytes, offset) != 1 { continue; }
        let flags = u32_at(&bytes, offset + 4);
        let file_offset = u64_at(&bytes, offset + 8);
        let address = u64_at(&bytes, offset + 16);
        let file_size = u64_at(&bytes, offset + 32);
        let memory_size = u64_at(&bytes, offset + 40);
        assert!(file_offset.checked_add(file_size).is_some_and(|end| end <= bytes.len() as u64), "load segment outside ELF");
        assert!(memory_size >= file_size, "load segment memory size is smaller than file size");
        assert_ne!(flags & 7, 7, "writable executable segment denied");
        if flags & 1 != 0 && address <= entry && entry < address.saturating_add(file_size) {
            executable_entry = true;
        }
        println!("  LOAD offset=0x{file_offset:x} vaddr=0x{address:x} filesz=0x{file_size:x} memsz=0x{memory_size:x} flags={flags:#x}");
    }
    assert!(executable_entry, "entry is outside an executable load segment");
}
