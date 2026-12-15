use aios::elf::{Error, Image, STACK, START};

const FILE: &[u8] = include_bytes!("../dist/user-check.elf");
fn tweak(at: usize, v: u64) -> Vec<u8> {
    let mut bytes = FILE.to_vec();
    bytes[at..at+8].copy_from_slice(&v.to_le_bytes());
    bytes
}
fn reject(file: &[u8], expected: Error) {
    assert_eq!(Image::parse(file).unwrap_err(), expected);
}
#[test]
fn accepts_separately_linked_executable() { assert!(Image::parse(FILE).is_ok()); }
#[test]
fn header_and_table() {
    for at in [0, 4, 5, 6, 16, 18, 20, 52] {
        let mut bad = FILE.to_vec(); bad[at] ^= 0xff;
        reject(&bad, Error::Header);
    }
    reject(&tweak(32, u64::MAX), Error::Table);
    reject(&FILE[..175], Error::Table);
}
#[test]
fn checked_ranges() {
    reject(&tweak(64+8, u64::MAX), Error::Bounds);
    reject(&tweak(64+40, u64::MAX), Error::Bounds);
    reject(&tweak(64+16, STACK), Error::Bounds);
    reject(&tweak(64+40, 1), Error::Bounds);
    reject(&tweak(64+16, START-4096), Error::Bounds);
    reject(&FILE[..8199], Error::Bounds);
}
#[test]
fn page_policy() {
    reject(&tweak(64+48, 3), Error::Align);
    reject(&tweak(64+8, 4097), Error::Align);
    let mut bad = FILE.to_vec(); bad[64+4] = 7;
    reject(&bad, Error::Flags);
    reject(&tweak(120+16, START), Error::Overlap);
    reject(&tweak(24, START+4096), Error::Entry);
    reject(&tweak(24, START+0x9e), Error::Entry);
}
#[test]
fn gates_unsupported_segments() {
    for ty in [2, 3, 7] {
        let mut bytes=FILE.to_vec(); bytes[120]=ty;
        reject(&bytes, Error::Unsupported);
    }
}

#[test]
fn all_truncations_and_single_byte_flips_are_bounded() {
    for n in 0..FILE.len() {
        if let Ok(image)=Image::parse(&FILE[..n]) {
            assert!(n>=8200);
            assert_eq!(image.segments().count(),2);
        } else {
            assert!(n<8200);
        }
    }
    let mut bytes=FILE.to_vec();
    for at in 0..bytes.len() {
        bytes[at]^=0xff;
        if let Ok(image)=Image::parse(&bytes) {
            let mut last=START;
            for seg in image.segments() {
                assert!(last<=seg.start_page() && seg.end_page()<STACK);
                assert!(!(seg.writable && seg.executable));
                assert!(seg.file.len() as u64<=seg.end-seg.addr);
                last=seg.end_page();
            }
        }
        bytes[at]^=0xff;
    }
}
