//! AIOS-CAP/v1 — Open, zero-heap, `no_std` App Capability Protocol.
//!
//! Any third-party `.aiospkg` application can declare natural-language actions
//! using compact `AIOSCAP1` binary records. The AIOS Agent Harness discovers
//! them at install/boot time, pre-embeds their intent hints via Qwen3-4B, enforces
//! kernel AR5 permission gating (`ReadOnly` / `Mutate` / `Sensitive`), and invokes
//! them with a uniform `(summary, deeplink, outcome)` contract supporting both:
//! - Mode A: Direct app launch straight to `deeplink`
//! - Mode B: Inline chat/terminal answer + one-click jump button to `deeplink`

use crate::agent_harness::{TextBuf, ToolOutcome};

pub const MAGIC: [u8; 8] = *b"AIOSCAP1";
pub const VERSION: u16 = 1;
pub const RECORD_BYTES: usize = 192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum CapPermission {
    ReadOnly = 0,
    Mutate = 1,
    Sensitive = 2,
}

impl CapPermission {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::ReadOnly),
            1 => Some(Self::Mutate),
            2 => Some(Self::Sensitive),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub struct CapAction {
    pub app_id: TextBuf<32>,
    pub action_id: TextBuf<32>,
    pub intent_hints: TextBuf<64>,
    pub deeplink: TextBuf<48>,
    pub permission: CapPermission,
}

impl CapAction {
    pub const EMPTY: Self = Self {
        app_id: TextBuf::new(),
        action_id: TextBuf::new(),
        intent_hints: TextBuf::new(),
        deeplink: TextBuf::new(),
        permission: CapPermission::ReadOnly,
    };

    pub fn new(
        app_id: &str,
        action_id: &str,
        intent_hints: &str,
        deeplink: &str,
        permission: CapPermission,
    ) -> Self {
        let mut a = Self::EMPTY;
        a.app_id.set(app_id);
        a.action_id.set(action_id);
        a.intent_hints.set(intent_hints);
        a.deeplink.set(deeplink);
        a.permission = permission;
        a
    }

    /// Encode one `AIOS-CAP/v1` action into a fixed 192-byte wire record.
    pub fn encode(&self, dst: &mut [u8; RECORD_BYTES]) {
        dst.fill(0);
        dst[0..8].copy_from_slice(&MAGIC);
        dst[8..10].copy_from_slice(&VERSION.to_le_bytes());
        dst[10] = self.permission as u8;
        put_field(&mut dst[12..44], self.app_id.as_str());
        put_field(&mut dst[44..76], self.action_id.as_str());
        put_field(&mut dst[76..140], self.intent_hints.as_str());
        put_field(&mut dst[140..188], self.deeplink.as_str());
        let crc = fnv32(&dst[..188]);
        dst[188..192].copy_from_slice(&crc.to_le_bytes());
    }

    /// Zero-heap decode + CRC32 integrity check of a 192-byte `AIOS-CAP/v1` record.
    pub fn decode(src: &[u8]) -> Option<Self> {
        if src.len() < RECORD_BYTES || src[0..8] != MAGIC {
            return None;
        }
        if u16::from_le_bytes([src[8], src[9]]) != VERSION {
            return None;
        }
        let expected = u32::from_le_bytes([src[188], src[189], src[190], src[191]]);
        if fnv32(&src[..188]) != expected {
            return None;
        }
        let permission = CapPermission::from_u8(src[10])?;
        let app_id = read_field(&src[12..44])?;
        let action_id = read_field(&src[44..76])?;
        let intent_hints = read_field(&src[76..140])?;
        let deeplink = read_field(&src[140..188])?;
        if app_id.is_empty() || action_id.is_empty() {
            return None;
        }
        Some(Self::new(app_id, action_id, intent_hints, deeplink, permission))
    }
}

/// Uniform response contract returned by any third-party `AIOS-CAP/v1` action.
#[derive(Clone, Copy)]
pub struct CapResponse {
    pub summary: TextBuf<256>,
    pub deeplink: TextBuf<48>,
    pub outcome: ToolOutcome,
}

impl CapResponse {
    pub const fn new() -> Self {
        Self {
            summary: TextBuf::new(),
            deeplink: TextBuf::new(),
            outcome: ToolOutcome::Completed,
        }
    }
}

fn put_field(slot: &mut [u8], text: &str) {
    let b = text.as_bytes();
    let n = b.len().min(slot.len());
    slot[..n].copy_from_slice(&b[..n]);
}

fn read_field(slot: &[u8]) -> Option<&str> {
    let end = slot.iter().position(|&b| b == 0).unwrap_or(slot.len());
    core::str::from_utf8(&slot[..end]).ok()
}

fn fnv32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}
