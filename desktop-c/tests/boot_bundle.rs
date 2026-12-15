use aios::boot_bundle::{unpack,Error,MAX_FILE};
fn fixture()->Vec<u8>{
    // Independent CRC-32 known vectors: "123456789" => CBF43926, "a" => E8B7BE43, "abc" => 352441C2.
    let mut f=b"AIOSRB02".to_vec();
    for (n,crc) in [(9u32,0xCBF43926u32),(1,0xE8B7BE43),(3,0x352441C2),(1,0x59BC5767)]{
        f.extend(n.to_le_bytes());f.extend(crc.to_le_bytes());
    }
    f.extend(b"123456789aabcZ");f
}
#[test] fn separates_the_four_payloads(){assert_eq!(unpack(&fixture()),Ok([&b"123456789"[..],&b"a"[..],&b"abc"[..],&b"Z"[..]]));}
#[test] fn rejects_bad_magic_and_short_headers(){
    assert_eq!(unpack(b"AIOSRB02"),Err(Error::Header));
    let mut f=fixture();f[7]=b'3';assert_eq!(unpack(&f),Err(Error::Header));
}
#[test] fn rejects_trailing_truncated_empty_and_oversized_payloads(){
    let mut f=fixture();f.pop();assert_eq!(unpack(&f),Err(Error::Bounds));
    let mut f=fixture();f.push(0);assert_eq!(unpack(&f),Err(Error::Bounds));
    for value in [0,u32::MAX]{let mut f=fixture();f[8..12].copy_from_slice(&value.to_le_bytes());assert_eq!(unpack(&f),Err(Error::Bounds));}
    let mut f=fixture();f.resize(MAX_FILE+1,0);assert_eq!(unpack(&f),Err(Error::Bounds));
}
#[test] fn rejects_corruption_in_any_payload(){
    for i in [40,49,50,53]{let mut f=fixture();f[i]^=1;assert_eq!(unpack(&f),Err(Error::Checksum));}
}
