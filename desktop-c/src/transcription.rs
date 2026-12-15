//! Replaceable user-mode PCM-to-text contract. This fixture provider accepts
//! only three exact synthetic 16 kHz samples; it is not open-vocabulary ASR.

pub const FIXTURE_BYTES: usize = 640;
pub const MAX_RECORDING_BYTES: usize = 320_000;
pub const MAX_TRANSCRIPT_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TranscriptError { InvalidLength, Silence, Unknown, Ambiguous }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TranscriptStatus { FixtureExact }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Transcript {
    bytes: [u8; MAX_TRANSCRIPT_BYTES],
    len: usize,
    pub confidence_percent: u8,
    pub status: TranscriptStatus,
}

impl Transcript {
    fn from_static(text: &str) -> Self {
        let mut bytes = [0; MAX_TRANSCRIPT_BYTES];
        bytes[..text.len()].copy_from_slice(text.as_bytes());
        Self { bytes, len: text.len(), confidence_percent: 100, status: TranscriptStatus::FixtureExact }
    }
    pub fn as_bytes(&self) -> &[u8] { &self.bytes[..self.len] }
    pub fn as_str(&self) -> &str { core::str::from_utf8(self.as_bytes()).unwrap_or("") }
}

pub trait Transcriber {
    fn transcribe(&self, pcm16: &[u8]) -> Result<Transcript, TranscriptError>;
}

pub struct FixtureTranscriber;

impl Transcriber for FixtureTranscriber {
    fn transcribe(&self, pcm16: &[u8]) -> Result<Transcript, TranscriptError> {
        if pcm16.len() < FIXTURE_BYTES || pcm16.len() > MAX_RECORDING_BYTES || pcm16.len() & 1 != 0 {
            return Err(TranscriptError::InvalidLength);
        }
        if pcm16.iter().all(|&byte| byte == 0) { return Err(TranscriptError::Silence); }
        let fixtures = [fixture_pcm16(1), fixture_pcm16(2), fixture_pcm16(3)];
        let mut found = None;
        for offset in (0..=pcm16.len() - FIXTURE_BYTES).step_by(2) {
            for (index, fixture) in fixtures.iter().enumerate() {
                if &pcm16[offset..offset + FIXTURE_BYTES] == fixture {
                    if found.is_some_and(|prior| prior != index) { return Err(TranscriptError::Ambiguous); }
                    found = Some(index);
                }
            }
        }
        match found {
            Some(0) => Ok(Transcript::from_static("回显：你好")),
            Some(1) => Ok(Transcript::from_static("echo:hello")),
            Some(2) => Ok(Transcript::from_static("审批：你好")),
            _ => Err(TranscriptError::Unknown),
        }
    }
}

/// Fixed synthetic test vector. These bytes are not speech or a recorded user.
pub const fn fixture_pcm16(seed: u8) -> [u8; FIXTURE_BYTES] {
    let mut output = [0; FIXTURE_BYTES];
    let mut state = (seed as u32).wrapping_mul(0x9e37_79b9);
    let mut index = 0;
    while index < FIXTURE_BYTES {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        output[index] = (state >> 16) as u8;
        index += 1;
    }
    output
}
