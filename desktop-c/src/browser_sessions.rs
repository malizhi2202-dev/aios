//! Bounded cookie/session state keyed by both workspace and session ID.

use crate::{
    package_store::TaskIdentity,
    task_workspace::{self, TaskDirectory, WorkspaceId},
};

pub const MAX_BROWSER_SESSIONS: usize = 16;
pub const MAX_COOKIE_BYTES: usize = 128;
pub const MAX_COOKIE_ORIGINS: usize = 4;
pub const MAX_ORIGIN_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Task(task_workspace::Error),
    InvalidSession,
    AlreadyOpen,
    InvalidOrigin,
    Capacity,
    QuotaExceeded,
    NotFound,
    AccessDenied,
    TooLarge,
    BufferTooSmall,
}

#[derive(Clone, Copy)]
struct OriginCookie {
    origin: [u8; MAX_ORIGIN_BYTES],
    origin_len: usize,
    cookie: [u8; MAX_COOKIE_BYTES],
    cookie_len: usize,
}

impl OriginCookie {
    fn matches_origin(&self, origin: &str) -> bool {
        self.origin_len == origin.len()
            && self.origin[..self.origin_len].eq_ignore_ascii_case(origin.as_bytes())
    }
}

#[derive(Clone, Copy)]
struct Session {
    workspace: WorkspaceId,
    id: u64,
    cookies: [Option<OriginCookie>; MAX_COOKIE_ORIGINS],
}

pub struct BrowserSessions {
    entries: [Option<Session>; MAX_BROWSER_SESSIONS],
    count: usize,
}

impl BrowserSessions {
    pub const fn new() -> Self { Self { entries: [None; MAX_BROWSER_SESSIONS], count: 0 } }

    pub fn open(
        &mut self,
        directory: &mut TaskDirectory,
        task: TaskIdentity,
        id: u64,
    ) -> Result<(), Error> {
        if id == 0 { return Err(Error::InvalidSession); }
        let workspace = directory.workspace_for(task).map_err(Error::Task)?;
        if self.entries.iter().flatten()
            .any(|entry| entry.workspace == workspace && entry.id == id)
        {
            return Err(Error::AlreadyOpen);
        }
        let slot = self.entries.iter().position(Option::is_none).ok_or(Error::Capacity)?;
        directory.open_browser_session(task).map_err(map_task_error)?;
        self.entries[slot] = Some(Session { workspace, id, cookies: [None; MAX_COOKIE_ORIGINS] });
        self.count += 1;
        Ok(())
    }

    fn session_index(&self, workspace: WorkspaceId, id: u64) -> Result<usize, Error> {
        if let Some(index) = self.entries.iter().position(|entry| {
            entry.is_some_and(|session| session.workspace == workspace && session.id == id)
        }) {
            return Ok(index);
        }
        if self.entries.iter().flatten().any(|entry| entry.id == id) {
            return Err(Error::AccessDenied);
        }
        Err(Error::NotFound)
    }

    pub fn set_cookie(
        &mut self,
        directory: &TaskDirectory,
        task: TaskIdentity,
        id: u64,
        origin: &str,
        cookie: &[u8],
    ) -> Result<(), Error> {
        let workspace = directory.workspace_for(task).map_err(Error::Task)?;
        let index = self.session_index(workspace, id)?;
        if !valid_origin(origin) { return Err(Error::InvalidOrigin); }
        if cookie.len() > MAX_COOKIE_BYTES { return Err(Error::TooLarge); }
        let session = self.entries[index].as_mut().ok_or(Error::NotFound)?;
        let slot = session.cookies.iter().position(|entry| {
            entry.is_some_and(|stored| stored.matches_origin(origin))
        }).or_else(|| session.cookies.iter().position(Option::is_none)).ok_or(Error::Capacity)?;
        let mut origin_bytes = [0; MAX_ORIGIN_BYTES];
        origin_bytes[..origin.len()].copy_from_slice(origin.as_bytes());
        let mut cookie_bytes = [0; MAX_COOKIE_BYTES];
        cookie_bytes[..cookie.len()].copy_from_slice(cookie);
        session.cookies[slot] = Some(OriginCookie {
            origin: origin_bytes,
            origin_len: origin.len(),
            cookie: cookie_bytes,
            cookie_len: cookie.len(),
        });
        Ok(())
    }

    pub fn cookie(
        &self,
        directory: &TaskDirectory,
        task: TaskIdentity,
        id: u64,
        origin: &str,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let workspace = directory.workspace_for(task).map_err(Error::Task)?;
        let index = self.session_index(workspace, id)?;
        if !valid_origin(origin) { return Err(Error::InvalidOrigin); }
        let session = self.entries[index].as_ref().ok_or(Error::NotFound)?;
        let Some(cookie) = session.cookies.iter().flatten().find(|stored| stored.matches_origin(origin)) else {
            return Ok(0);
        };
        if output.len() < cookie.cookie_len { return Err(Error::BufferTooSmall); }
        output[..cookie.cookie_len].copy_from_slice(&cookie.cookie[..cookie.cookie_len]);
        Ok(cookie.cookie_len)
    }

    pub fn close(
        &mut self,
        directory: &mut TaskDirectory,
        task: TaskIdentity,
        id: u64,
    ) -> Result<(), Error> {
        let workspace = directory.workspace_for(task).map_err(Error::Task)?;
        let index = self.session_index(workspace, id)?;
        directory.close_browser_session(task).map_err(Error::Task)?;
        self.entries[index] = None;
        self.count -= 1;
        Ok(())
    }

    /// Completion path: clear ephemeral browser state while retaining the
    /// task-to-workspace identity for the owner's result export.
    pub fn finish_task(&mut self, directory: &mut TaskDirectory, task: TaskIdentity) -> Result<(), Error> {
        let workspace = directory.workspace_for(task).map_err(Error::Task)?;
        let session_count = self.count_for_workspace(workspace);
        if usize::from(directory.browser_sessions(task).map_err(Error::Task)?) != session_count {
            return Err(Error::Task(task_workspace::Error::InvalidRelease));
        }
        for entry in &mut self.entries {
            if entry.is_some_and(|session| session.workspace == workspace) {
                directory.close_browser_session(task).map_err(map_task_error)?;
                *entry = None;
                self.count -= 1;
            }
        }
        Ok(())
    }

    /// Exit path: revoke the task identity and clear all of its session state.
    pub fn exit_task(&mut self, directory: &mut TaskDirectory, task: TaskIdentity) -> Result<(), Error> {
        self.finish_task(directory, task)?;
        directory.exit(task).map_err(Error::Task)
    }

    pub fn count_for_workspace(&self, workspace: WorkspaceId) -> usize {
        self.entries.iter().flatten().filter(|entry| entry.workspace == workspace).count()
    }
}

impl Default for BrowserSessions {
    fn default() -> Self { Self::new() }
}

fn map_task_error(error: task_workspace::Error) -> Error {
    if error == task_workspace::Error::QuotaExceeded { Error::QuotaExceeded } else { Error::Task(error) }
}

fn valid_origin(origin: &str) -> bool {
    if origin.is_empty() || origin.len() > MAX_ORIGIN_BYTES || !origin.is_ascii()
        || origin.bytes().any(|byte| byte <= b' ' || byte == 0x7f || byte == b'\\' || byte == b'#' || byte == b'?')
    {
        return false;
    }
    let rest = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://"));
    let Some(rest) = rest else { return false; };
    !rest.is_empty() && !rest.contains('/') && !rest.contains('@')
}
