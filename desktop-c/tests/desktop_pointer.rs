use aios::input::{InputService,InputEventRecord};
#[test]
fn pointer_packets_are_signed_and_workbench_only() {
    let mut input=InputService::new();
    for b in [0,0x19,0xf6,4] { input.mouse_byte(b); }
    assert!(input.take_for(1).is_err());
    let record=InputEventRecord::from_event(input.take_for(0).unwrap().unwrap());
    assert_eq!((record.key_kind,record.key_code),(4,1));
    assert_eq!(&record.reserved[..4], &[246,255,252,255]);
    for b in [0xc8,2,3] { input.mouse_byte(b); }
    assert_eq!(input.queued_len(),0);
}

#[test]
fn bursts_preserve_edges_and_latest_position() {
    use aios::input::Key;
    let mut input=InputService::new();
    for _ in 0..500 {for b in [8,1,0] {input.mouse_byte(b);}}
    for b in [9,0,0,9,5,0,8,0,0] {input.mouse_byte(b);}
    assert_eq!(input.overflow_count(),0);
    for key in [Key::Pointer(500,0,0),Key::Pointer(0,0,1),Key::Pointer(5,0,1),Key::Pointer(0,0,0)] {
        assert_eq!(input.take_for(0).unwrap().unwrap().key,key);
    }
    assert_eq!(input.queued_len(),0);
}

#[test]
fn absolute_guest_pointer_maps_edges_and_keeps_clicks() {
    let mut input=InputService::new();
    for x in 0..=1024 {input.absolute(x*64,32768,0,1024,768);}
    input.absolute(65535,32768,1,1024,768);
    input.absolute(65535,32768,0,1024,768);
    for button in [0,1,0] {
        let r=InputEventRecord::from_event(input.take_for(0).unwrap().unwrap());
        assert_eq!(r.key_code,128|button);
        assert_eq!(&r.reserved[..4], &[255,3,128,1]);
    }
    assert_eq!(input.overflow_count(),0);
}
