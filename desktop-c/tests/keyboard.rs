use aios::input::{
    InputError, InputEvent, InputEventRecord, InputQueue, InputService, Key, KeyboardDecoder,
    Modifiers,
};

fn event(key: Key, pressed: bool) -> InputEvent {
    InputEvent {
        key,
        pressed,
        modifiers: Modifiers::default(),
        unicode: None,
    }
}

#[test]
fn only_action_key_presses_need_workbench_redraw() {
    assert!(event(Key::Ascii(b'a'), true).needs_redraw());
    assert!(event(Key::Enter, true).needs_redraw());
    assert!(!event(Key::Ascii(b'a'), false).needs_redraw());
    assert!(!event(Key::Shift, true).needs_redraw());
    assert!(!event(Key::Control, true).needs_redraw());
    assert!(!event(Key::Alt, true).needs_redraw());
    assert!(!event(Key::CapsLock, true).needs_redraw());
}

#[test]
fn set1_ascii_shift_caps_and_release() {
    let mut decoder = KeyboardDecoder::new();

    let shift_down = decoder.feed(0x2a).unwrap();
    assert_eq!(shift_down.key, Key::Shift);
    assert!(shift_down.pressed);
    assert!(shift_down.modifiers.shift);

    let shifted_a = decoder.feed(0x1e).unwrap();
    assert_eq!(shifted_a.key, Key::Ascii(b'a'));
    assert_eq!(shifted_a.unicode, Some('A'));

    let a_up = decoder.feed(0x9e).unwrap();
    assert_eq!(a_up.key, Key::Ascii(b'a'));
    assert!(!a_up.pressed);
    assert_eq!(a_up.unicode, None);

    let shift_up = decoder.feed(0xaa).unwrap();
    assert_eq!(shift_up.key, Key::Shift);
    assert!(!shift_up.pressed);
    assert!(!shift_up.modifiers.shift);

    let caps = decoder.feed(0x3a).unwrap();
    assert_eq!(caps.key, Key::CapsLock);
    assert!(caps.modifiers.caps_lock);
    assert_eq!(decoder.feed(0x1e).unwrap().unicode, Some('A'));

    decoder.feed(0x2a).unwrap();
    assert_eq!(decoder.feed(0x1e).unwrap().unicode, Some('a'));
}

#[test]
fn extended_navigation_keys() {
    let mut decoder = KeyboardDecoder::new();

    assert_eq!(decoder.feed(0xe0), None);
    let up = decoder.feed(0x48).unwrap();
    assert_eq!(up.key, Key::ArrowUp);
    assert!(up.pressed);
    assert_eq!(up.unicode, None);

    assert_eq!(decoder.feed(0xe0), None);
    let up_release = decoder.feed(0xc8).unwrap();
    assert_eq!(up_release.key, Key::ArrowUp);
    assert!(!up_release.pressed);
}

#[test]
fn malformed_prefix_resets_decoder() {
    let mut decoder = KeyboardDecoder::new();

    assert_eq!(decoder.feed(0xe0), None);
    assert_eq!(decoder.feed(0xe1), None);
    let a = decoder.feed(0x1e).unwrap();
    assert_eq!(a.key, Key::Ascii(b'a'));
    assert_eq!(a.unicode, Some('a'));
}

#[test]
fn queue_full_drops_newest_and_preserves_order() {
    let mut queue = InputQueue::<2>::new();
    let first = event(Key::Ascii(b'a'), true);
    let second = event(Key::Ascii(b'b'), true);
    let rejected = event(Key::Ascii(b'c'), true);

    assert!(queue.push(first));
    assert!(queue.push(second));
    assert!(!queue.push(rejected));
    assert_eq!(queue.overflow_count(), 1);
    assert_eq!(queue.pop(), Some(first));
    assert_eq!(queue.pop(), Some(second));
    assert_eq!(queue.pop(), None);
}

#[test]
fn overflow_count_saturates() {
    let mut queue = InputQueue::<1>::new();
    let retained = event(Key::Ascii(b'a'), true);
    assert!(queue.push(retained));

    for _ in 0..=u16::MAX {
        assert!(!queue.push(event(Key::Ascii(b'x'), true)));
    }

    assert_eq!(queue.overflow_count(), u16::MAX);
    assert_eq!(queue.pop(), Some(retained));
}

#[test]
fn ui_wait_only_allows_workbench_slot_and_preserves_queued_event() {
    let mut input = InputService::new();
    input.handle_irq(0x1e, || {});

    assert_eq!(input.take_for(1), Err(InputError::Denied));
    let event = input.take_for(0).unwrap().unwrap();
    assert_eq!(event.key, Key::Ascii(b'a'));
    assert_eq!(event.unicode, Some('a'));
}

#[test]
fn keyboard_irq_acknowledges_each_byte_once() {
    let mut input = InputService::new();
    let mut eoi_count = 0;

    input.handle_irq(0xe0, || eoi_count += 1);
    input.handle_irq(0x48, || eoi_count += 1);

    assert_eq!(eoi_count, 2);
    assert_eq!(input.take_for(0).unwrap().unwrap().key, Key::ArrowUp);
}

#[test]
fn supervisor_input_queue_reports_dropped_newest_event() {
    let mut input = InputService::new();

    for _ in 0..129 {
        input.handle_irq(0x1e, || {});
    }

    assert_eq!(input.queued_len(), 128);
    assert_eq!(input.overflow_count(), 1);
}

#[test]
fn empty_wait_accepts_a_later_irq_event_without_poll_state() {
    let mut input = InputService::new();

    assert_eq!(input.take_for(0).unwrap(), None);
    input.handle_irq(0x30, || {});
    assert_eq!(input.take_for(0).unwrap().unwrap().unicode, Some('b'));
}

#[test]
fn ui_input_record_has_fixed_layout_and_zero_reserved_bytes() {
    let event = InputEvent {
        key: Key::Ascii(b'a'),
        pressed: true,
        modifiers: Modifiers {
            shift: true,
            control: false,
            alt: false,
            caps_lock: true,
        },
        unicode: Some('A'),
    };
    let record = InputEventRecord::from_event(event);

    assert_eq!(core::mem::size_of::<InputEventRecord>(), 16);
    assert_eq!(record.to_bytes(), [1, b'a', 1, 9, b'A', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
}

#[cfg(feature = "guest-qwen")]
#[test]
fn typing_interrupts_generation_without_losing_the_next_submit() {
    let mut input = InputService::new();
    input.handle_irq(0x9c, || {}); // release from previous submit
    assert!(!input.interrupt_generation());
    input.handle_irq(0x1e, || {});
    assert!(input.interrupt_generation());
    input.handle_irq(0x1c, || {});
    assert!(!input.take_for(0).unwrap().unwrap().pressed);
    assert_eq!(input.take_for(0).unwrap().unwrap().unicode, Some('a'));
    assert!(input.interrupt_generation());
    assert_eq!(input.take_for(0).unwrap().unwrap().key, Key::Enter);
    assert!(!input.interrupt_generation());
}

#[cfg(feature = "guest-qwen")]
#[test]
fn cancellation_preserves_pending_keyboard_and_pointer_order() {
    let mut input = InputService::new();
    input.handle_irq(0x1e, || {});
    input.handle_irq(1, || {});
    input.relative(11, -2, 1);
    input.handle_irq(0x81, || {});
    input.handle_irq(0x30, || {});
    assert!(input.take_cancel());
    assert!(!input.take_cancel());
    for key in [Key::Ascii(b'a'), Key::Pointer(11,-2,1), Key::Ascii(b'b')] {
        assert_eq!(input.take_for(0).unwrap().unwrap().key, key);
    }
    assert_eq!(input.queued_len(), 0);
}
