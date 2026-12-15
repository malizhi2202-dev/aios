#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Key {
    Pointer(i16, i16, u8),
    Ascii(u8),
    Escape,
    Backspace,
    Tab,
    Enter,
    Shift,
    Control,
    Alt,
    CapsLock,
    ArrowUp,
    ArrowDown,
    ArrowLeft,
    ArrowRight,
    Home,
    End,
    PageUp,
    PageDown,
    Insert,
    Delete,
    Unknown { scan_code: u8, extended: bool },
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Modifiers {
    pub shift: bool,
    pub control: bool,
    pub alt: bool,
    pub caps_lock: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InputEvent {
    pub key: Key,
    pub pressed: bool,
    pub modifiers: Modifiers,
    pub unicode: Option<char>,
}

impl InputEvent {
    pub fn needs_redraw(self) -> bool {
        self.pressed && !matches!(self.key,
            Key::Shift | Key::Control | Key::Alt | Key::CapsLock | Key::Unknown { .. })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct KeyboardDecoder {
    pending_extended: bool,
    left_shift: bool,
    right_shift: bool,
    left_control: bool,
    right_control: bool,
    left_alt: bool,
    right_alt: bool,
    caps_lock: bool,
}

impl KeyboardDecoder {
    pub const fn new() -> Self {
        Self {
            pending_extended: false,
            left_shift: false,
            right_shift: false,
            left_control: false,
            right_control: false,
            left_alt: false,
            right_alt: false,
            caps_lock: false,
        }
    }

    pub fn feed(&mut self, byte: u8) -> Option<InputEvent> {
        if byte == 0xe1 {
            self.pending_extended = false;
            return None;
        }
        if byte == 0xe0 {
            if self.pending_extended {
                self.pending_extended = false;
            } else {
                self.pending_extended = true;
            }
            return None;
        }

        let extended = core::mem::replace(&mut self.pending_extended, false);
        let pressed = byte & 0x80 == 0;
        let scan_code = byte & 0x7f;
        let key = self.decode_key(scan_code, extended, pressed);
        let modifiers = self.modifiers();
        let unicode = if pressed {
            ascii_for_key(key, modifiers).map(char::from)
        } else {
            None
        };

        Some(InputEvent {
            key,
            pressed,
            modifiers,
            unicode,
        })
    }

    fn decode_key(&mut self, scan_code: u8, extended: bool, pressed: bool) -> Key {
        if !extended {
            match scan_code {
                0x2a => {
                    self.left_shift = pressed;
                    return Key::Shift;
                }
                0x36 => {
                    self.right_shift = pressed;
                    return Key::Shift;
                }
                0x1d => {
                    self.left_control = pressed;
                    return Key::Control;
                }
                0x38 => {
                    self.left_alt = pressed;
                    return Key::Alt;
                }
                0x3a => {
                    if pressed {
                        self.caps_lock = !self.caps_lock;
                    }
                    return Key::CapsLock;
                }
                _ => {}
            }
        } else {
            match scan_code {
                0x1d => {
                    self.right_control = pressed;
                    return Key::Control;
                }
                0x38 => {
                    self.right_alt = pressed;
                    return Key::Alt;
                }
                0x48 => return Key::ArrowUp,
                0x50 => return Key::ArrowDown,
                0x4b => return Key::ArrowLeft,
                0x4d => return Key::ArrowRight,
                0x47 => return Key::Home,
                0x4f => return Key::End,
                0x49 => return Key::PageUp,
                0x51 => return Key::PageDown,
                0x52 => return Key::Insert,
                0x53 => return Key::Delete,
                _ => return Key::Unknown { scan_code, extended },
            }
        }

        match scan_code {
            0x01 => Key::Escape,
            0x0e => Key::Backspace,
            0x0f => Key::Tab,
            0x1c => Key::Enter,
            _ => ascii_key(scan_code)
                .map(Key::Ascii)
                .unwrap_or(Key::Unknown { scan_code, extended }),
        }
    }

    fn modifiers(&self) -> Modifiers {
        Modifiers {
            shift: self.left_shift || self.right_shift,
            control: self.left_control || self.right_control,
            alt: self.left_alt || self.right_alt,
            caps_lock: self.caps_lock,
        }
    }
}

fn ascii_key(scan_code: u8) -> Option<u8> {
    Some(match scan_code {
        0x02 => b'1',
        0x03 => b'2',
        0x04 => b'3',
        0x05 => b'4',
        0x06 => b'5',
        0x07 => b'6',
        0x08 => b'7',
        0x09 => b'8',
        0x0a => b'9',
        0x0b => b'0',
        0x0c => b'-',
        0x0d => b'=',
        0x10 => b'q',
        0x11 => b'w',
        0x12 => b'e',
        0x13 => b'r',
        0x14 => b't',
        0x15 => b'y',
        0x16 => b'u',
        0x17 => b'i',
        0x18 => b'o',
        0x19 => b'p',
        0x1a => b'[',
        0x1b => b']',
        0x1e => b'a',
        0x1f => b's',
        0x20 => b'd',
        0x21 => b'f',
        0x22 => b'g',
        0x23 => b'h',
        0x24 => b'j',
        0x25 => b'k',
        0x26 => b'l',
        0x27 => b';',
        0x28 => b'\'',
        0x29 => b'`',
        0x2b => b'\\',
        0x2c => b'z',
        0x2d => b'x',
        0x2e => b'c',
        0x2f => b'v',
        0x30 => b'b',
        0x31 => b'n',
        0x32 => b'm',
        0x33 => b',',
        0x34 => b'.',
        0x35 => b'/',
        0x39 => b' ',
        _ => return None,
    })
}

fn ascii_for_key(key: Key, modifiers: Modifiers) -> Option<u8> {
    let Key::Ascii(base) = key else {
        return None;
    };
    let shifted = modifiers.shift;
    if base.is_ascii_alphabetic() {
        return Some(if shifted ^ modifiers.caps_lock {
            base.to_ascii_uppercase()
        } else {
            base
        });
    }

    if !shifted {
        return Some(base);
    }
    Some(match base {
        b'1' => b'!',
        b'2' => b'@',
        b'3' => b'#',
        b'4' => b'$',
        b'5' => b'%',
        b'6' => b'^',
        b'7' => b'&',
        b'8' => b'*',
        b'9' => b'(',
        b'0' => b')',
        b'-' => b'_',
        b'=' => b'+',
        b'[' => b'{',
        b']' => b'}',
        b';' => b':',
        b'\'' => b'"',
        b'`' => b'~',
        b'\\' => b'|',
        b',' => b'<',
        b'.' => b'>',
        b'/' => b'?',
        other => other,
    })
}

pub struct InputQueue<const N: usize> {
    slots: [Option<InputEvent>; N],
    head: usize,
    len: usize,
    overflow_count: u16,
}

impl<const N: usize> InputQueue<N> {
    pub const fn new() -> Self {
        Self {
            slots: [None; N],
            head: 0,
            len: 0,
            overflow_count: 0,
        }
    }

    pub fn push(&mut self, event: InputEvent) -> bool {
        if N == 0 || self.len == N {
            self.overflow_count = self.overflow_count.saturating_add(1);
            return false;
        }
        let tail = (self.head + self.len) % N;
        self.slots[tail] = Some(event);
        self.len += 1;
        true
    }

    pub fn pop(&mut self) -> Option<InputEvent> {
        if self.len == 0 {
            return None;
        }
        let event = self.slots[self.head].take();
        self.head = (self.head + 1) % N;
        self.len -= 1;
        event
    }

    pub const fn overflow_count(&self) -> u16 {
        self.overflow_count
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<const N: usize> Default for InputQueue<N> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum InputError {
    Denied,
    InvalidCandidate,
    OutputTooSmall,
}

/// Stable 16-byte ring-3 record written by UI_WAIT_EVENT.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InputEventRecord {
    pub key_kind: u8,
    pub key_code: u8,
    pub flags: u8,
    pub modifiers: u8,
    pub unicode: u32,
    pub reserved: [u8; 8],
}

impl InputEventRecord {
    /// Decode the optional Unicode scalar carried by the syscall ABI.
    /// A zero field is the protocol's sentinel for "no character".
    pub fn decoded_unicode(self) -> Option<char> {
        if self.unicode == 0 { None } else { char::from_u32(self.unicode) }
    }

    pub fn from_event(event: InputEvent) -> Self {
        let (key_kind, key_code, extended) = match event.key {
            Key::Pointer(x,y,buttons) => {
                let mut record = Self { key_kind:4, key_code:buttons, flags:1, ..Self::default() };
                record.reserved[..2].copy_from_slice(&x.to_le_bytes());
                record.reserved[2..4].copy_from_slice(&y.to_le_bytes());
                return record;
            }
            Key::Ascii(code) => (1, code, false),
            Key::Escape => (2, 1, false),
            Key::Backspace => (2, 2, false),
            Key::Tab => (2, 3, false),
            Key::Enter => (2, 4, false),
            Key::Shift => (2, 5, false),
            Key::Control => (2, 6, false),
            Key::Alt => (2, 7, false),
            Key::CapsLock => (2, 8, false),
            Key::ArrowUp => (2, 9, true),
            Key::ArrowDown => (2, 10, true),
            Key::ArrowLeft => (2, 11, true),
            Key::ArrowRight => (2, 12, true),
            Key::Home => (2, 13, true),
            Key::End => (2, 14, true),
            Key::PageUp => (2, 15, true),
            Key::PageDown => (2, 16, true),
            Key::Insert => (2, 17, true),
            Key::Delete => (2, 18, true),
            Key::Unknown { scan_code, extended } => (3, scan_code, extended),
        };
        let modifiers = u8::from(event.modifiers.shift)
            | (u8::from(event.modifiers.control) << 1)
            | (u8::from(event.modifiers.alt) << 2)
            | (u8::from(event.modifiers.caps_lock) << 3);
        Self {
            key_kind,
            key_code,
            flags: u8::from(event.pressed) | (u8::from(extended) << 1),
            modifiers,
            unicode: event.unicode.map(u32::from).unwrap_or(0),
            reserved: [0; 8],
        }
    }

    pub fn to_bytes(self) -> [u8; 16] {
        let mut bytes = [0; 16];
        bytes[0] = self.key_kind;
        bytes[1] = self.key_code;
        bytes[2] = self.flags;
        bytes[3] = self.modifiers;
        bytes[4..8].copy_from_slice(&self.unicode.to_le_bytes());
        bytes[8..].copy_from_slice(&self.reserved);
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::InputEventRecord;

    #[test]
    fn zero_unicode_sentinel_is_not_a_nul_character() {
        let record = InputEventRecord {
            key_kind: 2,
            key_code: 5,
            flags: 1,
            modifiers: 1,
            unicode: 0,
            reserved: [0; 8],
        };
        assert_eq!(record.decoded_unicode(), None);
    }

    #[test]
    fn unicode_scalar_decodes_from_input_record() {
        let record = InputEventRecord {
            key_kind: 1,
            key_code: b'e',
            flags: 1,
            modifiers: 0,
            unicode: u32::from(b'e'),
            reserved: [0; 8],
        };
        assert_eq!(record.decoded_unicode(), Some('e'));
    }
}

pub struct InputService {
    mouse: [u8;3],
    used: usize,
    buttons:u8,
    motion_tail:bool,
    decoder: KeyboardDecoder,
    events: InputQueue<128>,
}

impl InputService {
    pub const fn new() -> Self {
        Self {
            mouse:[0;3], used:0,buttons:0,motion_tail:false,
            decoder: KeyboardDecoder::new(),
            events: InputQueue::new(),
        }
    }

    pub fn relative(&mut self,x:i16,y:i16,buttons:u8) {self.pointer(x,y,buttons&7);}

    pub fn mouse_byte(&mut self, byte:u8) {
        if self.used == 0 && byte & 8 == 0 { return; }
        self.mouse[self.used] = byte;
        self.used += 1;
        if self.used != 3 { return; }
        self.used = 0;
        let [flags,x,y] = self.mouse;
        if flags & 0xc0 != 0 { return; }
        let dx = x as i16 - if flags & 16 != 0 {256} else {0};
        let dy = y as i16 - if flags & 32 != 0 {256} else {0};
        self.pointer(dx,-dy,flags&7);
    }

    pub fn absolute(&mut self,x:u32,y:u32,buttons:u8,width:u32,height:u32) {
        let scale=|p:u32,n:u32| ((p.min(65535)*n.min(32767))>>16) as i16;
        self.pointer(scale(x,width),scale(y,height),0x80|(buttons&7));
    }

    fn pointer(&mut self,x:i16,y:i16,buttons:u8) {
        // Never fold across a button edge, a keyboard event or a coordinate-mode change.
        let edge=(buttons&7)!=self.buttons;
        self.buttons=buttons&7;
        if self.motion_tail && !edge && self.events.len>0 {
            let last=(self.events.head+self.events.len-1)%self.events.slots.len();
            if let Some(InputEvent{key:Key::Pointer(dx,dy,b),..})=&mut self.events.slots[last] {
                if *b==buttons {
                    if buttons&128!=0 { *dx=x; *dy=y; }
                    else { *dx=dx.saturating_add(x); *dy=dy.saturating_add(y); }
                    return;
                }
            }
        }
        self.motion_tail=!edge;
        self.events.push(InputEvent {key:Key::Pointer(x,y,buttons), pressed:true,
            modifiers:Modifiers::default(), unicode:None});
    }

    pub fn handle_irq(&mut self, byte: u8, acknowledge: impl FnOnce()) -> Option<InputEvent> {
        let event = self.decoder.feed(byte);
        if let Some(event) = event {
            self.events.push(event);
        }
        acknowledge();
        event
    }

    /// Poll cancellation without eating typing or changing queued pointer edges.
    #[cfg(feature="guest-qwen")]
    pub fn take_cancel(&mut self) -> bool {
        self.poll_stop(false)
    }

    #[cfg(feature="guest-qwen")]
    pub fn interrupt_generation(&mut self) -> bool {
        self.poll_stop(true)
    }

    #[cfg(feature="guest-qwen")]
    fn poll_stop(&mut self, typing: bool) -> bool {
        let mut stop = false;
        for _ in 0..self.events.len() {
            if let Some(event) = self.events.pop() {
                if matches!(event.key, Key::Escape) {
                    stop |= event.pressed;
                } else {
                    // Yield to the editor without consuming the next question.
                    stop |= typing && event.pressed && matches!(event.key, Key::Ascii(_) | Key::Enter);
                    self.events.push(event);
                }
            }
        }
        stop
    }

    pub fn take_for(&mut self, caller_slot: usize) -> Result<Option<InputEvent>, InputError> {
        if caller_slot != 0 {
            return Err(InputError::Denied);
        }
        Ok(self.events.pop())
    }

    pub const fn queued_len(&self) -> usize {
        self.events.len()
    }

    pub const fn overflow_count(&self) -> u16 {
        self.events.overflow_count()
    }
}

impl Default for InputService {
    fn default() -> Self {
        Self::new()
    }
}
