use aios::display::{
    decode_gop, draw_rect, render_draw_commands, render_draw_commands_buffered, uncached_huge_page_range, validate,
    validate_draw_commands, validate_draw_request, BootDisplayInfo, Color, DrawCommand,
    GopModeDescriptor, GopModeInformation, Rect,
};

const USER_START: u64 = 0x80_0000_0000;
const USER_END: u64 = USER_START + 512 * 4096;

fn descriptor(width: u32, height: u32, stride: u32, size: u64, format: u32) -> BootDisplayInfo {
    BootDisplayInfo {
        version: 1,
        base: 0xe000_0000,
        size,
        width,
        height,
        stride,
        format,
    }
}

#[test]
fn framebuffer_descriptor_accepts_supported_bounds() {
    let lower = descriptor(640, 480, 640, 640 * 480 * 4, 0);
    let upper = descriptor(1920, 1080, 1920, 1920 * 1080 * 4, 1);

    assert!(validate(lower).is_ok());
    assert!(validate(upper).is_ok());
}

#[test]
fn framebuffer_descriptor_rejects_zero_overflow_bad_stride_and_oversize() {
    let mut zero = descriptor(640, 480, 640, 640 * 480 * 4, 0);
    zero.base = 0;
    assert!(validate(zero).is_err());

    let mut bad_version = descriptor(640, 480, 640, 640 * 480 * 4, 0);
    bad_version.version = 0;
    assert!(validate(bad_version).is_err());

    let empty = descriptor(640, 480, 640, 0, 0);
    assert!(validate(empty).is_err());

    let mut overflowing_end = descriptor(640, 480, 640, 2048, 0);
    overflowing_end.base = u64::MAX - 1023;
    assert!(validate(overflowing_end).is_err());

    let mut beyond_4gib = descriptor(640, 480, 640, 4096, 0);
    beyond_4gib.base = 0xffff_f001;
    assert!(validate(beyond_4gib).is_err());

    let short_stride = descriptor(640, 480, 639, 639 * 480 * 4, 0);
    assert!(validate(short_stride).is_err());

    let long_stride = descriptor(640, 480, 4097, 4097 * 480 * 4, 0);
    assert!(validate(long_stride).is_err());

    let oversized = descriptor(640, 480, 640, 16 * 1024 * 1024 + 1, 0);
    assert!(validate(oversized).is_err());

    let unsupported_format = descriptor(640, 480, 640, 640 * 480 * 4, 2);
    assert!(validate(unsupported_format).is_err());

    let undersized = descriptor(640, 480, 640, 640 * 480 * 4 - 4, 0);
    assert!(validate(undersized).is_err());
}

#[test]
fn draw_rect_rejects_short_buffer_without_partial_write() {
    let info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let mut surface = vec![0xa5; 3];
    let before = surface.clone();
    let rect = Rect { x: 0, y: 0, width: 1, height: 1 };
    let color = Color { red: 0x12, green: 0x34, blue: 0x56 };

    assert!(draw_rect(&mut surface, info, rect, color).is_err());
    assert_eq!(surface, before);
}

#[test]
fn rgb_and_bgr_pack_expected_bytes() {
    let rgb_info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let bgr_info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 1)).unwrap();
    let mut rgb = vec![0; rgb_info.required_bytes()];
    let mut bgr = vec![0; bgr_info.required_bytes()];
    let rect = Rect { x: 0, y: 0, width: 1, height: 1 };
    let color = Color { red: 0x12, green: 0x34, blue: 0x56 };

    draw_rect(&mut rgb, rgb_info, rect, color).unwrap();
    draw_rect(&mut bgr, bgr_info, rect, color).unwrap();

    assert_eq!(&rgb[..4], &[0x12, 0x34, 0x56, 0]);
    assert_eq!(&bgr[..4], &[0x56, 0x34, 0x12, 0]);
}

#[test]
fn rect_clips_without_writing_padding_or_guard_bytes() {
    let stride = 642;
    let size = stride as usize * 480 * 4;
    let info = validate(descriptor(640, 480, stride, size as u64, 0)).unwrap();
    let mut surface = vec![0xa5; size + 16];
    let last_row = 479 * stride as usize * 4;
    let rect = Rect { x: -1, y: 479, width: 3, height: 2 };
    let color = Color { red: 0x12, green: 0x34, blue: 0x56 };

    draw_rect(&mut surface, info, rect, color).unwrap();

    assert_eq!(&surface[last_row..last_row + 8], &[0x12, 0x34, 0x56, 0, 0x12, 0x34, 0x56, 0]);
    assert_eq!(&surface[last_row + 8..last_row + 12], &[0xa5; 4]);
    let padding = last_row + 640 * 4;
    assert_eq!(&surface[padding..padding + 8], &[0xa5; 8]);
    assert_eq!(&surface[size..], &[0xa5; 16]);
}

fn gop_mode(pixel_format: u32, stride: u32, framebuffer_size: u64) -> GopModeDescriptor {
    GopModeDescriptor {
        info: Some(GopModeInformation {
            version: 0,
            horizontal_resolution: 640,
            vertical_resolution: 480,
            pixel_format,
            pixel_information: [0; 4],
            pixels_per_scan_line: stride,
        }),
        info_size: core::mem::size_of::<GopModeInformation>(),
        framebuffer_base: 0xe000_0000,
        framebuffer_size,
    }
}

#[test]
fn gop_decoder_distinguishes_missing_gop_from_null_mode_and_info() {
    assert_eq!(decode_gop(false, None), Ok(None));
    assert!(decode_gop(true, None).is_err());

    let mut null_info = gop_mode(0, 640, 640 * 480 * 4);
    null_info.info = None;
    assert!(decode_gop(true, Some(null_info)).is_err());
}

#[test]
fn gop_decoder_rejects_short_info_unsupported_format_bad_stride_and_small_framebuffer() {
    let size = 640 * 480 * 4;

    let mut short_info = gop_mode(0, 640, size);
    short_info.info_size = core::mem::size_of::<GopModeInformation>() - 1;
    assert!(decode_gop(true, Some(short_info)).is_err());

    assert!(decode_gop(true, Some(gop_mode(2, 640, size))).is_err());
    assert!(decode_gop(true, Some(gop_mode(0, 639, size))).is_err());
    assert!(decode_gop(true, Some(gop_mode(0, 640, size - 4))).is_err());
}

#[test]
fn gop_decoder_accepts_rgb_and_bgr_mode_snapshots() {
    let size = 640 * 480 * 4;
    let rgb = decode_gop(true, Some(gop_mode(0, 640, size))).unwrap().unwrap();
    let bgr = decode_gop(true, Some(gop_mode(1, 640, size))).unwrap().unwrap();

    assert_eq!(rgb.format, 0);
    assert_eq!(bgr.format, 1);
    assert_eq!(rgb.width, 640);
    assert_eq!(rgb.height, 480);
    assert_eq!(rgb.stride, 640);
}

#[test]
fn framebuffer_uncached_range_covers_each_containing_huge_page() {
    let mut framebuffer = descriptor(640, 480, 640, 2 * 1024 * 1024, 0);
    framebuffer.base = 0xe001_0000;
    let info = validate(framebuffer).unwrap();
    assert_eq!(uncached_huge_page_range(info).unwrap(), (0xe000_0000, 0xe040_0000));
}

fn fill_command(x: i32, y: i32, width: u32, height: u32, color: u32) -> DrawCommand {
    DrawCommand { opcode: 1, x, y, width, height, color, text_ptr: 0, text_len: 0, reserved: 0 }
}

fn text_command(x: i32, y: i32, text: &[u8]) -> DrawCommand {
    DrawCommand {
        opcode: 2, x, y, width: 0, height: 0, color: 0x00ff_ffff,
        text_ptr: USER_START + 0x1000, text_len: text.len() as u32, reserved: 0,
    }
}

#[test]
fn ui_draw_accepts_fill_and_text_commands() {
    let text = b"AIOS Workbench";
    let commands = [
        fill_command(0, 0, 640, 480, 0x0010_2030),
        text_command(8, 8, text),
    ];
    assert!(validate_draw_commands(&commands, &[text.as_slice()], USER_START, USER_END).is_ok());

    let info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let mut surface = vec![0; info.required_bytes()];
    render_draw_commands(&mut surface, info, &commands, &[text.as_slice()], USER_START, USER_END).unwrap();
    assert_eq!(&surface[..4], &[0x10, 0x20, 0x30, 0]);
    let first_title_pixel = (8 * 640 + 10) * 4;
    assert_eq!(&surface[first_title_pixel..first_title_pixel + 4], &[0xff, 0xff, 0xff, 0]);
}

#[test]
fn buffered_draw_preserves_untouched_pixels_and_commits_completed_frame() {
    let info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let mut live = vec![0x42; info.required_bytes()];
    let mut scratch = vec![0; info.required_bytes()];
    let commands = [fill_command(10, 10, 2, 2, 0x0011_2233)];
    render_draw_commands_buffered(&mut live, &mut scratch, info, &commands, &[], USER_START, USER_END).unwrap();
    assert_eq!(&live[..4], &[0x42; 4]);
    assert_eq!(&live[(10 * 640 + 10) * 4..(10 * 640 + 10) * 4 + 4], &[0x11, 0x22, 0x33, 0]);
}

#[test]
fn pinyin_candidates_have_distinct_visible_glyphs() {
    let info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let render = |text: &str| {
        let mut surface = vec![0; info.required_bytes()];
        let commands = [text_command(0, 0, text.as_bytes())];
        render_draw_commands(&mut surface, info, &commands, &[text.as_bytes()], USER_START, USER_END).unwrap();
        surface.truncate(14 * 640 * 4);
        surface
    };
    assert_ne!(render("你"), render("?"));
    assert_ne!(render("你"), render("好"));
    for character in "打开网页你好拟号尼泥任务回显查询工作台同意取消：".chars() {
        assert!(render(&character.to_string()) != render("?"), "missing glyph for {character}");
    }
    for character in "DFGJLM P TUVXYZ0123456789:|+-/>=().,_".chars().filter(|value| *value != ' ') {
        assert!(render(&character.to_string()) != render("?"), "missing ASCII glyph for {character}");
    }
}

#[test]
fn ui_draw_rejects_unknown_opcode_counts_and_unmapped_command_pointer() {
    let mut unknown = fill_command(0, 0, 1, 1, 0);
    unknown.opcode = 99;
    assert!(validate_draw_commands(&[unknown], &[], USER_START, USER_END).is_err());

    assert!(validate_draw_request(USER_START, 0, USER_START, USER_END).is_err());
    assert!(validate_draw_request(USER_START, 33, USER_START, USER_END).is_err());
    assert!(validate_draw_request(USER_END - 16, 1, USER_START, USER_END).is_err());
}

#[test]
fn ui_draw_rejects_unmapped_text_and_invalid_utf8_before_any_write() {
    let text = [0xff];
    let bad_utf8 = [text_command(8, 8, &text)];
    assert!(validate_draw_commands(&bad_utf8, &[text.as_slice()], USER_START, USER_END).is_err());

    let valid_text = b"AIOS";
    let mut bad_pointer = text_command(8, 8, valid_text);
    bad_pointer.text_ptr = USER_END - 2;
    let commands = [fill_command(0, 0, 10, 10, 0x00ff_0000), bad_pointer];
    let info = validate(descriptor(640, 480, 640, 640 * 480 * 4, 0)).unwrap();
    let mut surface = vec![0xa5; info.required_bytes()];
    let before = surface.clone();

    assert!(render_draw_commands(
        &mut surface, info, &commands, &[valid_text.as_slice()], USER_START, USER_END,
    ).is_err());
    assert_eq!(surface, before);
}

#[test]
fn desktop_rounding_type_and_clipping() {
    for format in [0, 1] {
        let info = validate(descriptor(640,480,640,640*480*4,format)).unwrap();
        let mut frame=vec![0;info.required_bytes()];
        let mut card=fill_command(0,0,120,48,0x0cffffff);
        card.opcode=3;
        let mut text=text_command(10,10,"你好".as_bytes());
        text.opcode=4;
        text.color=0x01000000;
        render_draw_commands(&mut frame,info,&[card,text],&["你好".as_bytes()],USER_START,USER_END).unwrap();
        assert_eq!(frame[0],0);
        assert_eq!(frame[60*4],255);
        for x in [10,26] {
            assert!((10..35).any(|y| (x..x+16).any(|i| frame[(y*640+i)*4]<90)));
        }
        text.x=i32::MAX;
        card.y=i32::MIN;
        render_draw_commands(&mut frame,info,&[card,text],&["你好".as_bytes()],USER_START,USER_END).unwrap();
    }
}
