//! Typed request parser shared by the graphical workbench and terminal shell.
//!
//! Parsing only constructs a proposal. It does not inspect packages, start a
//! task, access a workspace, or change approval state.

pub const MAX_REQUEST_BYTES: usize = 256;
pub const UI_DRAW: u64 = 60;
pub const UI_WAIT_EVENT: u64 = 61;
pub const UI_SUBMIT_REQUEST: u64 = 62;
pub const UI_LIST_TASKS: u64 = 63;
pub const UI_APPROVE: u64 = 64;
pub const UI_CANCEL: u64 = 65;
pub const UI_EXPORT_RESULT: u64 = 66;
pub const UI_AUDIO_START: u64 = 67;
pub const TASK_REQUEST_APPROVAL: u64 = 68;
pub const UI_AUDIO_READ: u64 = 69;
pub const UI_AUDIO_STOP: u64 = 70;
pub const UI_LIST_FILES: u64 = 73;
pub const UI_READ_RESULT: u64 = 71;
pub const WORKBENCH_CALLER_SLOT: usize = 0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UiPolicyError {
    NotUiSyscall,
    PermissionDenied,
}

pub const fn is_ui_syscall(number: u64) -> bool {
    (number >= UI_DRAW && number <= UI_AUDIO_START)
        || number == UI_AUDIO_READ
        || number == UI_AUDIO_STOP
        || number == UI_READ_RESULT || number == UI_LIST_FILES
}

/// Authorize UI syscalls by kernel-assigned caller slot before reading user
/// buffers or looking up task state.
pub const fn authorize_ui_syscall(slot: usize, number: u64) -> Result<(), UiPolicyError> {
    if !is_ui_syscall(number) {
        Err(UiPolicyError::NotUiSyscall)
    } else if slot != WORKBENCH_CALLER_SLOT {
        Err(UiPolicyError::PermissionDenied)
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Intent<'a> {
    pub capability_id: &'static str,
    pub schema_id: &'static str,
    pub payload: &'a [u8],
    pub requires_approval: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntentError {
    EmptyPayload,
    InvalidUtf8,
    TooLong,
    Unsupported,
    Ambiguous,
}

/// Parse the initial explicit Chinese/English request grammar without effects.
pub fn parse_request(bytes: &[u8]) -> Result<Intent<'_>, IntentError> {
    if bytes.len() > MAX_REQUEST_BYTES {
        return Err(IntentError::TooLong);
    }
    core::str::from_utf8(bytes).map_err(|_| IntentError::InvalidUtf8)?;

    let (requires_approval, payload) = if let Some(payload) = bytes.strip_prefix(b"approve:") {
        (true, payload)
    } else if let Some(payload) = bytes.strip_prefix("审批：".as_bytes()) {
        (true, payload)
    } else if let Some(payload) = bytes.strip_prefix(b"echo:") {
        (false, payload)
    } else if let Some(payload) = bytes.strip_prefix("回显：".as_bytes()) {
        (false, payload)
    } else {
        if bytes == b"echo"
            || bytes.starts_with(b"echo ")
            || bytes.starts_with(b"echo\t")
            || bytes == "回显".as_bytes()
            || bytes.starts_with("回显 ".as_bytes())
            || bytes.starts_with("回显\t".as_bytes())
            || bytes == b"approve"
            || bytes.starts_with(b"approve ")
            || bytes.starts_with(b"approve\t")
            || bytes == "审批".as_bytes()
            || bytes.starts_with("审批 ".as_bytes())
            || bytes.starts_with("审批\t".as_bytes())
        {
            return Err(IntentError::Ambiguous);
        }
        return Err(IntentError::Unsupported);
    };

    if payload.is_empty() {
        return Err(IntentError::EmptyPayload);
    }
    Ok(Intent {
        capability_id: "alpha.echo.v1",
        schema_id: "text.v1",
        payload,
        requires_approval,
    })
}
