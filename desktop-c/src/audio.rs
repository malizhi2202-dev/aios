//! Bounded, non-allocating PCM queue between a capture device and user mode.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioError {
    AlreadyRecording,
    NotRecording,
    InvalidChunk,
    Overrun,
    InvalidDma,
    UnsupportedFormat,
    OutputTooSmall,
    HandleExhausted,
}

/// One capture lease, bound to a kernel task slot. Handles never repeat during
/// one boot; after exhaustion capture fails closed.
pub struct AudioSession {
    next: u64,
    active: Option<(usize, u64)>,
}

impl Default for AudioSession {
    fn default() -> Self { Self::new() }
}

impl AudioSession {
    pub const fn new() -> Self { Self { next: 1, active: None } }

    pub fn start(&mut self, owner: usize) -> Result<u64, AudioError> {
        if self.active.is_some() { return Err(AudioError::AlreadyRecording); }
        let next = self.next.checked_add(1).ok_or(AudioError::HandleExhausted)?;
        let handle = self.next;
        self.next = next;
        self.active = Some((owner, handle));
        Ok(handle)
    }

    pub fn validate(&self, owner: usize, handle: u64) -> Result<(), AudioError> {
        if self.active == Some((owner, handle)) { Ok(()) }
        else { Err(AudioError::NotRecording) }
    }

    pub fn stop(&mut self, owner: usize, handle: u64) -> Result<(), AudioError> {
        self.validate(owner, handle)?;
        self.active = None;
        Ok(())
    }
}

/// Software read position for one cyclic HDA input DMA buffer. The caller
/// samples the 24 MHz HDA wall clock and LPIB together and must poll at least
/// once per buffer cycle; a missed cycle fences capture until restart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DmaReadCursor {
    capacity: u32,
    bytes_per_second: u32,
    position: u32,
    wallclock: u32,
    unread: u32,
    fenced: bool,
}

impl DmaReadCursor {
    pub fn new(capacity: u32, bytes_per_second: u32, wallclock: u32) -> Result<Self, AudioError> {
        if capacity < 256 || capacity & 1 != 0 || bytes_per_second == 0
            || (u64::from(capacity) * 24_000_000 / u64::from(bytes_per_second)) >= u64::from(u32::MAX)
        { return Err(AudioError::InvalidDma); }
        Ok(Self { capacity, bytes_per_second, position: 0, wallclock, unread: 0, fenced: false })
    }

    pub fn observe(&mut self, position: u32, wallclock: u32) -> Result<u32, AudioError> {
        if self.fenced { return Err(AudioError::Overrun); }
        // VMware can report LPIB == CBL at the exact end of a cyclic BDL.
        // It is the same byte boundary as position zero after wrap.
        let position = if position == self.capacity { 0 } else { position };
        if position >= self.capacity || position & 1 != 0 { return Err(AudioError::InvalidDma); }
        let elapsed = wallclock.wrapping_sub(self.wallclock);
        let cycle_ticks = u64::from(self.capacity) * 24_000_000 / u64::from(self.bytes_per_second);
        if u64::from(elapsed) >= cycle_ticks {
            self.fenced = true;
            return Err(AudioError::Overrun);
        }
        let delta = if position >= self.position { position - self.position }
            else { self.capacity - self.position + position };
        if delta > self.capacity - self.unread {
            self.fenced = true;
            return Err(AudioError::Overrun);
        }
        self.unread += delta;
        self.position = position;
        self.wallclock = wallclock;
        Ok(self.unread)
    }

    pub const fn unread(&self) -> u32 { self.unread }
    pub const fn is_fenced(&self) -> bool { self.fenced }
    pub fn fence(&mut self) { self.fenced = true; }
    pub fn read_position(&self) -> u32 { (self.position + self.capacity - self.unread) % self.capacity }
    pub fn consume(&mut self, bytes: u32) -> Result<(), AudioError> {
        if self.fenced { return Err(AudioError::Overrun); }
        if bytes & 1 != 0 || bytes > self.unread { return Err(AudioError::InvalidChunk); }
        self.unread -= bytes;
        Ok(())
    }
}

/// 31-tap Hamming-window low-pass, 7 kHz cutoff at 48 kHz, Q15 sum 32768.
/// Keeps its phase and history across UI_AUDIO_READ chunks.
pub struct Resample48To16 {
    history: [i16; 31],
    next: usize,
    phase: usize,
}

impl Default for Resample48To16 {
    fn default() -> Self { Self::new() }
}

impl Resample48To16 {
    const COEFFICIENTS: [i32; 31] = [
        51, 17, -58, -146, -134, 84, 426, 555, 114, -838, -1592, -1105,
        1213, 4834, 8186, 9554, 8186, 4834, 1213, -1105, -1592, -838,
        114, 555, 426, 84, -134, -146, -58, 17, 51,
    ];

    pub const fn new() -> Self {
        Self { history: [0; 31], next: 0, phase: 0 }
    }

    pub fn process(&mut self, input: &[i16], output: &mut [i16]) -> Result<usize, AudioError> {
        let required = self.phase.checked_add(input.len())
            .ok_or(AudioError::OutputTooSmall)? / 3;
        if output.len() < required { return Err(AudioError::OutputTooSmall); }
        let mut produced = 0;
        for &sample in input {
            self.history[self.next] = sample;
            self.next = (self.next + 1) % self.history.len();
            self.phase += 1;
            if self.phase == 3 {
                self.phase = 0;
                let mut sum = 0i64;
                for (tap, &coefficient) in Self::COEFFICIENTS.iter().enumerate() {
                    let index = (self.next + self.history.len() - 1 - tap) % self.history.len();
                    sum += i64::from(self.history[index]) * i64::from(coefficient);
                }
                let rounded = if sum >= 0 { (sum + 16_384) / 32_768 }
                    else { (sum - 16_384) / 32_768 };
                output[produced] = rounded.clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
                produced += 1;
            }
        }
        Ok(produced)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HdaCaptureRate { Hz16000, Hz48000 }

impl HdaCaptureRate {
    pub const fn stream_format(self) -> u16 {
        match self {
            Self::Hz16000 => 0x0210,
            Self::Hz48000 => 0x0010,
        }
    }
}

/// Supported PCM parameter bits: bit 2 is 16 kHz, bit 6 is 48 kHz,
/// and bit 17 is 16-bit samples. Prefer direct 16 kHz capture.
pub const fn select_capture_rate(supported_pcm: u32) -> Result<HdaCaptureRate, AudioError> {
    if supported_pcm & (1 << 17) == 0 { return Err(AudioError::UnsupportedFormat); }
    if supported_pcm & (1 << 2) != 0 { Ok(HdaCaptureRate::Hz16000) }
    else if supported_pcm & (1 << 6) != 0 { Ok(HdaCaptureRate::Hz48000) }
    else { Err(AudioError::UnsupportedFormat) }
}

pub fn hda_mmio_huge_page(base: u64) -> Result<u64, AudioError> {
    if !(0x8000_0000..=0xffff_f000).contains(&base) || base & 0xfff != 0 {
        return Err(AudioError::InvalidDma);
    }
    Ok(base & !0x1f_ffff)
}

/// AIOS M3.3 capture profile: 16 kHz, one channel, signed 16-bit PCM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PcmFormat;

impl PcmFormat {
    pub const VOICE_HDA: Self = Self;

    /// HDA base 48 kHz / 3, 16-bit, one channel.
    pub const fn encode(self) -> u16 { 0x0210 }
}

/// Checked physical layout for a contiguous HDA buffer descriptor list and PCM area.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HdaDmaLayout {
    bdl_address: u64,
    data_address: u64,
    entries: u16,
    bytes_per_entry: u32,
    cyclic_bytes: u32,
}

impl HdaDmaLayout {
    pub fn new(bdl_address: u64, data_address: u64, entries: u16, bytes_per_entry: u32)
        -> Result<Self, AudioError>
    {
        let total = u64::from(entries).checked_mul(u64::from(bytes_per_entry))
            .ok_or(AudioError::InvalidDma)?;
        let bdl_end = bdl_address.checked_add(u64::from(entries) * 16)
            .ok_or(AudioError::InvalidDma)?;
        let data_end = data_address.checked_add(total).ok_or(AudioError::InvalidDma)?;
        if bdl_address < 0x1000 || bdl_address % 128 != 0
            || data_address < 0x1000 || data_address % 128 != 0
            || entries < 2 || entries > 256
            || bytes_per_entry == 0 || bytes_per_entry % 128 != 0
            || total > u64::from(u32::MAX)
            || bdl_end > 0x1_0000_0000 || data_end > 0x1_0000_0000
        {
            return Err(AudioError::InvalidDma);
        }
        Ok(Self { bdl_address, data_address, entries, bytes_per_entry,
            cyclic_bytes: total as u32 })
    }

    pub const fn cyclic_bytes(self) -> u32 { self.cyclic_bytes }
    pub const fn last_valid_index(self) -> u16 { self.entries - 1 }
    pub fn descriptor_address(self, index: u16) -> Option<u64> {
        if index < self.entries {
            Some(self.data_address + u64::from(index) * u64::from(self.bytes_per_entry))
        } else { None }
    }
    pub const fn bdl_address(self) -> u64 { self.bdl_address }
    pub const fn bytes_per_entry(self) -> u32 { self.bytes_per_entry }
}

pub struct CaptureRing<const N: usize> {
    bytes: [u8; N],
    head: usize,
    len: usize,
    active: bool,
    overrun: bool,
}

impl<const N: usize> Default for CaptureRing<N> {
    fn default() -> Self { Self::new() }
}

impl<const N: usize> CaptureRing<N> {
    pub const fn new() -> Self {
        Self { bytes: [0; N], head: 0, len: 0, active: false, overrun: false }
    }

    pub fn start(&mut self) -> Result<(), AudioError> {
        if self.active { return Err(AudioError::AlreadyRecording); }
        if N < 2 || N % 2 != 0 { return Err(AudioError::InvalidChunk); }
        self.head = 0;
        self.len = 0;
        self.overrun = false;
        self.active = true;
        Ok(())
    }

    pub fn stop(&mut self) -> Result<(), AudioError> {
        if !self.active { return Err(AudioError::NotRecording); }
        self.active = false;
        self.head = 0;
        self.len = 0;
        self.overrun = false;
        Ok(())
    }

    pub fn push(&mut self, input: &[u8]) -> Result<(), AudioError> {
        if !self.active { return Err(AudioError::NotRecording); }
        if self.overrun { return Err(AudioError::Overrun); }
        if input.len() % 2 != 0 { return Err(AudioError::InvalidChunk); }
        if input.len() > N - self.len {
            self.overrun = true;
            return Err(AudioError::Overrun);
        }
        for &byte in input {
            self.bytes[(self.head + self.len) % N] = byte;
            self.len += 1;
        }
        Ok(())
    }

    pub fn read(&mut self, output: &mut [u8]) -> Result<usize, AudioError> {
        if !self.active { return Err(AudioError::NotRecording); }
        if self.overrun { return Err(AudioError::Overrun); }
        if output.len() % 2 != 0 { return Err(AudioError::InvalidChunk); }
        let count = output.len().min(self.len);
        for byte in output.iter_mut().take(count) {
            *byte = self.bytes[self.head];
            self.head = (self.head + 1) % N;
            self.len -= 1;
        }
        Ok(count)
    }
}
