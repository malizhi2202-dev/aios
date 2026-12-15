//! Validated guest framebuffer metadata and a small software rectangle renderer.

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BootDisplayInfo {
    pub version: u32,
    pub base: u64,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DisplayError {
    Version,
    Base,
    Dimensions,
    Stride,
    UnsupportedFormat,
    EmptyBuffer,
    SizeTooLarge,
    SizeTooSmall,
    AddressOverflow,
    AddressOutsideIdentityMap,
    ArithmeticOverflow,
    BufferTooSmall,
    GopNullMode,
    GopNullInfo,
    GopInfoTooSmall,
    GopInfoVersion,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DrawError {
    CommandCount,
    CommandPointer,
    UnknownOpcode,
    InvalidCommand,
    TextPointer,
    TextLength,
    InvalidUtf8,
    TextPayloadCount,
    BufferTooSmall,
    RenderFailure,
}

pub const MAX_DRAW_COMMANDS: usize = 32;
pub const MAX_DRAW_TEXT_BYTES: usize = 128;
pub const DRAW_COMMAND_BYTES: usize = 40;
pub const DRAW_OPCODE_FILL_RECT: u32 = 1;
pub const DRAW_OPCODE_TEXT: u32 = 2;
pub const DRAW_ROUND: u32 = 3;
pub const DRAW_LABEL: u32 = 4;
pub const DRAW_WALLPAPER: u32 = 5;

#[path = "desktop_paint.rs"]
mod desktop_paint;

/// Fixed little-endian x86-64 user ABI. Text payloads remain in user memory
/// until the kernel explicitly copies them into bounded supervisor buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DrawCommand {
    pub opcode: u32,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    /// Packed as 0x00RRGGBB.
    pub color: u32,
    pub text_ptr: u64,
    pub text_len: u32,
    pub reserved: u32,
}

const _: () = assert!(core::mem::size_of::<DrawCommand>() == DRAW_COMMAND_BYTES);

impl DrawCommand {
    pub const EMPTY: Self = Self {
        opcode: 0, x: 0, y: 0, width: 0, height: 0, color: 0,
        text_ptr: 0, text_len: 0, reserved: 0,
    };

    pub fn decode_le(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != DRAW_COMMAND_BYTES { return None; }
        Some(Self {
            opcode: u32::from_le_bytes(bytes[0..4].try_into().ok()?),
            x: i32::from_le_bytes(bytes[4..8].try_into().ok()?),
            y: i32::from_le_bytes(bytes[8..12].try_into().ok()?),
            width: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
            height: u32::from_le_bytes(bytes[16..20].try_into().ok()?),
            color: u32::from_le_bytes(bytes[20..24].try_into().ok()?),
            text_ptr: u64::from_le_bytes(bytes[24..32].try_into().ok()?),
            text_len: u32::from_le_bytes(bytes[32..36].try_into().ok()?),
            reserved: u32::from_le_bytes(bytes[36..40].try_into().ok()?),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PixelFormat {
    Rgbx8888,
    Bgrx8888,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DisplayInfo {
    base: u64,
    size: u64,
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
    required_bytes: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GopModeInformation {
    pub version: u32,
    pub horizontal_resolution: u32,
    pub vertical_resolution: u32,
    pub pixel_format: u32,
    pub pixel_information: [u32; 4],
    pub pixels_per_scan_line: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GopModeDescriptor {
    pub info: Option<GopModeInformation>,
    pub info_size: usize,
    pub framebuffer_base: u64,
    pub framebuffer_size: u64,
}

impl DisplayInfo {
    pub const fn base(self) -> u64 { self.base }
    pub const fn size(self) -> u64 { self.size }
    pub const fn width(self) -> u32 { self.width }
    pub const fn height(self) -> u32 { self.height }
    pub const fn stride(self) -> u32 { self.stride }
    pub const fn format(self) -> PixelFormat { self.format }
    pub const fn required_bytes(self) -> usize { self.required_bytes }
}

pub const MAX_FRAMEBUFFER_BYTES: u64 = 16 * 1024 * 1024;
pub const IDENTITY_MAP_LIMIT: u64 = 1 << 32;
pub const HUGE_PAGE_BYTES: u64 = 2 * 1024 * 1024;

pub fn validate_user_span(address: u64, length: usize, user_start: u64, user_end: u64) -> bool {
    if length == 0 || user_start >= user_end || address < user_start { return false; }
    let Some(end) = address.checked_add(length as u64) else { return false; };
    end <= user_end
}

pub fn validate_draw_request(
    command_address: u64,
    command_count: u64,
    user_start: u64,
    user_end: u64,
) -> Result<usize, DrawError> {
    if command_count == 0 || command_count > MAX_DRAW_COMMANDS as u64 {
        return Err(DrawError::CommandCount);
    }
    let length = usize::try_from(command_count)
        .ok()
        .and_then(|count| count.checked_mul(DRAW_COMMAND_BYTES))
        .ok_or(DrawError::CommandCount)?;
    if !validate_user_span(command_address, length, user_start, user_end) {
        return Err(DrawError::CommandPointer);
    }
    Ok(length)
}

pub fn validate_draw_commands(
    commands: &[DrawCommand],
    text_payloads: &[&[u8]],
    user_start: u64,
    user_end: u64,
) -> Result<(), DrawError> {
    if commands.is_empty() || commands.len() > MAX_DRAW_COMMANDS {
        return Err(DrawError::CommandCount);
    }
    let mut text_index = 0;
    for command in commands {
        if command.reserved != 0 { return Err(DrawError::InvalidCommand); }
        match command.opcode {
            DRAW_OPCODE_FILL_RECT | DRAW_ROUND | DRAW_WALLPAPER => {
                if command.width == 0 || command.height == 0 || command.text_ptr != 0 || command.text_len != 0 {
                    return Err(DrawError::InvalidCommand);
                }
            }
            DRAW_OPCODE_TEXT | DRAW_LABEL => {
                if command.width != 0 || command.height != 0 { return Err(DrawError::InvalidCommand); }
                let length = command.text_len as usize;
                if length == 0 || length > MAX_DRAW_TEXT_BYTES { return Err(DrawError::TextLength); }
                if !validate_user_span(command.text_ptr, length, user_start, user_end) {
                    return Err(DrawError::TextPointer);
                }
                let payload = text_payloads.get(text_index).ok_or(DrawError::TextPayloadCount)?;
                if payload.len() != length { return Err(DrawError::TextLength); }
                core::str::from_utf8(payload).map_err(|_| DrawError::InvalidUtf8)?;
                text_index += 1;
            }
            _ => return Err(DrawError::UnknownOpcode),
        }
    }
    if text_index != text_payloads.len() { return Err(DrawError::TextPayloadCount); }
    Ok(())
}

pub fn render_draw_commands(
    surface: &mut [u8],
    info: DisplayInfo,
    commands: &[DrawCommand],
    text_payloads: &[&[u8]],
    user_start: u64,
    user_end: u64,
) -> Result<(), DrawError> {
    validate_draw_commands(commands, text_payloads, user_start, user_end)?;
    if surface.len() < info.required_bytes { return Err(DrawError::BufferTooSmall); }

    let mut text_index = 0;
    for command in commands {
        let color = Color {
            red: (command.color >> 16) as u8,
            green: (command.color >> 8) as u8,
            blue: command.color as u8,
        };
        match command.opcode {
            DRAW_OPCODE_FILL_RECT => {
                draw_rect(surface, info, Rect {
                    x: command.x, y: command.y, width: command.width, height: command.height,
                }, color).map_err(|_| DrawError::RenderFailure)?;
            }
            DRAW_WALLPAPER => desktop_paint::wallpaper(surface,info),
            DRAW_ROUND => desktop_paint::rounded(surface,info,command),
            DRAW_LABEL => {
                let text = core::str::from_utf8(text_payloads[text_index]).map_err(|_| DrawError::InvalidUtf8)?;
                text_index+=1;
                desktop_paint::label(surface,info,command,text);
            }
            DRAW_OPCODE_TEXT => {
                let text = text_payloads[text_index];
                text_index += 1;
                render_text(surface, info, command.x, command.y, text, color)?;
            }
            _ => return Err(DrawError::UnknownOpcode),
        }
    }
    Ok(())
}

pub fn render_draw_commands_buffered(
    surface: &mut [u8],
    scratch: &mut [u8],
    info: DisplayInfo,
    commands: &[DrawCommand],
    text_payloads: &[&[u8]],
    user_start: u64,
    user_end: u64,
) -> Result<(), DrawError> {
    let size = info.required_bytes;
    if surface.len() < size || scratch.len() < size { return Err(DrawError::BufferTooSmall); }
    scratch[..size].copy_from_slice(&surface[..size]);
    render_draw_commands(scratch, info, commands, text_payloads, user_start, user_end)?;
    surface[..size].copy_from_slice(&scratch[..size]);
    Ok(())
}

fn render_text(
    surface: &mut [u8],
    info: DisplayInfo,
    x: i32,
    y: i32,
    text: &[u8],
    color: Color,
) -> Result<(), DrawError> {
    let text = core::str::from_utf8(text).map_err(|_| DrawError::InvalidUtf8)?;
    let mut cursor_x = i64::from(x);
    for character in text.chars() {
        if let Some(glyph) = crate::cjk_glyphs::glyph16(character) {
            for (row, bits) in glyph.into_iter().enumerate() {
                for column in 0..16 {
                    if bits & (1 << (15 - column)) == 0 { continue; }
                    let (Ok(pixel_x), Ok(pixel_y)) =
                        (i32::try_from(cursor_x + column), i32::try_from(i64::from(y) + row as i64))
                    else { continue; };
                    draw_rect(surface, info, Rect { x: pixel_x, y: pixel_y, width: 1, height: 1 }, color)
                        .map_err(|_| DrawError::RenderFailure)?;
                }
            }
            cursor_x += 18;
            continue;
        }
        let glyph = glyph5x7(character);
        let origin_x = cursor_x;
        for (row, bits) in glyph.into_iter().enumerate() {
            for column in 0..5 {
                if bits & (1 << (4 - column)) == 0 { continue; }
                let pixel_x = origin_x + column as i64 * 2;
                let pixel_y = i64::from(y) + row as i64 * 2;
                let (Ok(pixel_x), Ok(pixel_y)) = (i32::try_from(pixel_x), i32::try_from(pixel_y)) else { continue; };
                draw_rect(surface, info, Rect { x: pixel_x, y: pixel_y, width: 2, height: 2 }, color)
                    .map_err(|_| DrawError::RenderFailure)?;
            }
        }
        cursor_x += 12;
    }
    Ok(())
}

fn glyph5x7(character: char) -> [u8; 7] {
    match character.to_ascii_uppercase() {
        'A' => [14,17,17,31,17,17,17], 'B' => [30,17,17,30,17,17,30],
        'C' => [14,17,16,16,16,17,14], 'D' => [30,17,17,17,17,17,30],
        'E' => [31,16,16,30,16,16,31], 'F' => [31,16,16,30,16,16,16],
        'G' => [14,17,16,23,17,17,14], 'H' => [17,17,17,31,17,17,17],
        'I' => [31,4,4,4,4,4,31], 'J' => [7,2,2,2,18,18,12],
        'K' => [17,18,20,24,20,18,17], 'L' => [16,16,16,16,16,16,31],
        'M' => [17,27,21,21,17,17,17], 'N' => [17,25,25,21,19,19,17],
        'O' => [14,17,17,17,17,17,14], 'P' => [30,17,17,30,16,16,16],
        'Q' => [14,17,17,17,21,18,13], 'R' => [30,17,17,30,20,18,17],
        'S' => [15,16,16,14,1,1,30], 'T' => [31,4,4,4,4,4,4],
        'U' => [17,17,17,17,17,17,14], 'V' => [17,17,17,17,17,10,4],
        'W' => [17,17,17,21,21,21,10], 'X' => [17,17,10,4,10,17,17],
        'Y' => [17,17,10,4,4,4,4], 'Z' => [31,1,2,4,8,16,31],
        '0' => [14,17,19,21,25,17,14], '1' => [4,12,4,4,4,4,14],
        '2' => [14,17,1,2,4,8,31], '3' => [30,1,1,14,1,1,30],
        '4' => [2,6,10,18,31,2,2], '5' => [31,16,30,1,1,17,14],
        '6' => [6,8,16,30,17,17,14], '7' => [31,1,2,4,8,8,8],
        '8' => [14,17,17,14,17,17,14], '9' => [14,17,17,15,1,2,12],
        ':' => [0,4,4,0,4,4,0], '|' => [4,4,4,4,4,4,4],
        '+' => [0,4,4,31,4,4,0], '-' => [0,0,0,31,0,0,0],
        '/' => [1,1,2,4,8,16,16], '>' => [16,8,4,2,4,8,16],
        '=' => [0,31,0,31,0,0,0], '(' => [2,4,8,8,8,4,2],
        ')' => [8,4,2,2,2,4,8], '.' => [0,0,0,0,0,12,12],
        ',' => [0,0,0,0,0,12,8], '_' => [0,0,0,0,0,0,31],
        ' ' => [0; 7],
        '?' => [14,17,1,2,4,0,4],
        _ => [14,17,1,2,4,0,4],
    }
}

pub fn decode_gop(
    protocol_found: bool,
    mode: Option<GopModeDescriptor>,
) -> Result<Option<BootDisplayInfo>, DisplayError> {
    if !protocol_found { return Ok(None); }
    let mode = mode.ok_or(DisplayError::GopNullMode)?;
    if mode.info_size < core::mem::size_of::<GopModeInformation>() {
        return Err(DisplayError::GopInfoTooSmall);
    }
    let info = mode.info.ok_or(DisplayError::GopNullInfo)?;
    if info.version != 0 { return Err(DisplayError::GopInfoVersion); }

    let display = BootDisplayInfo {
        version: 1,
        base: mode.framebuffer_base,
        size: mode.framebuffer_size,
        width: info.horizontal_resolution,
        height: info.vertical_resolution,
        stride: info.pixels_per_scan_line,
        format: info.pixel_format,
    };
    validate(display)?;
    Ok(Some(display))
}

pub fn uncached_huge_page_range(info: DisplayInfo) -> Result<(u64, u64), DisplayError> {
    let end = info.base.checked_add(info.size).ok_or(DisplayError::AddressOverflow)?;
    let mask = HUGE_PAGE_BYTES - 1;
    let start = info.base & !mask;
    let rounded_end = end
        .checked_add(mask)
        .ok_or(DisplayError::AddressOverflow)?
        & !mask;
    if rounded_end > IDENTITY_MAP_LIMIT {
        return Err(DisplayError::AddressOutsideIdentityMap);
    }
    Ok((start, rounded_end))
}

pub fn validate(info: BootDisplayInfo) -> Result<DisplayInfo, DisplayError> {
    if info.version != 1 { return Err(DisplayError::Version); }
    if info.base == 0 { return Err(DisplayError::Base); }

    let format = match info.format {
        0 => PixelFormat::Rgbx8888,
        1 => PixelFormat::Bgrx8888,
        _ => return Err(DisplayError::UnsupportedFormat),
    };

    if !(640..=1920).contains(&info.width) || !(480..=1080).contains(&info.height) {
        return Err(DisplayError::Dimensions);
    }
    if info.stride < info.width || info.stride > 4096 {
        return Err(DisplayError::Stride);
    }
    if info.size == 0 { return Err(DisplayError::EmptyBuffer); }

    let end = info.base.checked_add(info.size).ok_or(DisplayError::AddressOverflow)?;
    if end > IDENTITY_MAP_LIMIT { return Err(DisplayError::AddressOutsideIdentityMap); }
    if info.size > MAX_FRAMEBUFFER_BYTES { return Err(DisplayError::SizeTooLarge); }

    let required = u64::from(info.stride)
        .checked_mul(u64::from(info.height))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DisplayError::ArithmeticOverflow)?;
    if required > info.size { return Err(DisplayError::SizeTooSmall); }
    let required_bytes = usize::try_from(required).map_err(|_| DisplayError::ArithmeticOverflow)?;

    Ok(DisplayInfo {
        base: info.base,
        size: info.size,
        width: info.width,
        height: info.height,
        stride: info.stride,
        format,
        required_bytes,
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Color {
    pub red: u8,
    pub green: u8,
    pub blue: u8,
}

pub fn draw_rect(
    surface: &mut [u8],
    info: DisplayInfo,
    rect: Rect,
    color: Color,
) -> Result<(), DisplayError> {
    if surface.len() < info.required_bytes { return Err(DisplayError::BufferTooSmall); }

    let left = i64::from(rect.x).max(0).min(i64::from(info.width));
    let top = i64::from(rect.y).max(0).min(i64::from(info.height));
    let right = i64::from(rect.x)
        .checked_add(i64::from(rect.width))
        .ok_or(DisplayError::ArithmeticOverflow)?
        .max(0)
        .min(i64::from(info.width));
    let bottom = i64::from(rect.y)
        .checked_add(i64::from(rect.height))
        .ok_or(DisplayError::ArithmeticOverflow)?
        .max(0)
        .min(i64::from(info.height));
    if left >= right || top >= bottom { return Ok(()); }

    let pixel = match info.format {
        PixelFormat::Rgbx8888 => [color.red, color.green, color.blue, 0],
        PixelFormat::Bgrx8888 => [color.blue, color.green, color.red, 0],
    };
    let row_bytes = usize::try_from(info.stride)
        .map_err(|_| DisplayError::ArithmeticOverflow)?
        .checked_mul(4)
        .ok_or(DisplayError::ArithmeticOverflow)?;

    for y in top..bottom {
        let row = usize::try_from(y)
            .map_err(|_| DisplayError::ArithmeticOverflow)?
            .checked_mul(row_bytes)
            .ok_or(DisplayError::ArithmeticOverflow)?;
        for x in left..right {
            let column = usize::try_from(x)
                .map_err(|_| DisplayError::ArithmeticOverflow)?
                .checked_mul(4)
                .ok_or(DisplayError::ArithmeticOverflow)?;
            let start = row.checked_add(column).ok_or(DisplayError::ArithmeticOverflow)?;
            let end = start.checked_add(4).ok_or(DisplayError::ArithmeticOverflow)?;
            if end > surface.len() { return Err(DisplayError::BufferTooSmall); }
            surface[start..end].copy_from_slice(&pixel);
        }
    }
    Ok(())
}

/// Overlay a 20 px pointer without modifying the backing desktop.
pub fn cursor(surface:&mut [u8], scratch:&[u8], info:DisplayInfo, previous:Option<(usize,usize)>, x:usize,y:usize) {
    if surface.len()<info.required_bytes || scratch.len()<info.required_bytes ||
        x>=info.width as usize || y>=info.height as usize {return;}
    if let Some((px,py))=previous.filter(|&(px,py)|px<info.width as usize && py<info.height as usize) {
        for row in py..(py+20).min(info.height as usize) {
            let start=(row*info.stride as usize+px)*4;
            let end=start+4*20.min(info.width as usize-px);
            surface[start..end].copy_from_slice(&scratch[start..end]);
        }
    }
    for (ink,mask) in [(0x05101e32,"◆"),(0x05ffffff,"◌")] {
        let c=DrawCommand{x:x as i32,y:y as i32,color:ink,..DrawCommand::EMPTY};
        desktop_paint::label(surface,info,&c,mask);
    }
}
