//! Bounded supervisor-owned task/workspace mapping and resource accounting.
//!
//! The scheduler supplies task identities. Callers must never be allowed to
//! choose a task or workspace identity from request bytes.

use crate::package_store::TaskIdentity;

pub const MAX_TASKS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidIdentity,
    Capacity,
    WorkspaceInUse,
    NotFound,
    QuotaExceeded,
    InvalidRelease,
    TaskIdExhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkspaceId(u64);

impl WorkspaceId {
    /// Construct an ID from supervisor state, never from a task request.
    pub const fn from_kernel(value: u64) -> Result<Self, Error> {
        if value == 0 {
            Err(Error::InvalidIdentity)
        } else {
            Ok(Self(value))
        }
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskLimits {
    frame_pages: u32,
    file_bytes: u64,
    browser_sessions: u16,
    capability_calls: u32,
}

impl TaskLimits {
    pub const fn new(
        frame_pages: u32,
        file_bytes: u64,
        browser_sessions: u16,
        capability_calls: u32,
    ) -> Self {
        Self { frame_pages, file_bytes, browser_sessions, capability_calls }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Usage {
    frame_pages: u32,
    file_bytes: u64,
    browser_sessions: u16,
    capability_calls: u32,
}

impl Usage {
    const ZERO: Self = Self { frame_pages: 0, file_bytes: 0, browser_sessions: 0, capability_calls: 0 };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Entry {
    task: TaskIdentity,
    workspace: WorkspaceId,
    limits: TaskLimits,
    usage: Usage,
}

/// Fixed-size mapping owned by the supervisor. `spawn` allocates task IDs;
/// an untrusted task cannot submit its own task identity to this API.
pub struct TaskDirectory {
    entries: [Option<Entry>; MAX_TASKS],
    next_task: TaskIdentity,
}

impl TaskDirectory {
    pub const fn new() -> Self {
        Self { entries: [None; MAX_TASKS], next_task: 1 }
    }

    pub fn spawn(&mut self, workspace: WorkspaceId, limits: TaskLimits) -> Result<TaskIdentity, Error> {
        if self.entries.iter().flatten().any(|entry| entry.workspace == workspace) {
            return Err(Error::WorkspaceInUse);
        }
        let slot = self.entries.iter().position(Option::is_none).ok_or(Error::Capacity)?;
        let task = self.next_task;
        let next_task = task.checked_add(1).ok_or(Error::TaskIdExhausted)?;
        self.entries[slot] = Some(Entry { task, workspace, limits, usage: Usage::ZERO });
        self.next_task = next_task;
        Ok(task)
    }

    /// Atomically reuse a terminal task's live workspace entry for a new
    /// task. Completed workspaces remain addressable while their UI handle is
    /// retained, so slot reuse is the point where that identity is released.
    pub fn spawn_replacing(
        &mut self,
        previous: TaskIdentity,
        workspace: WorkspaceId,
        limits: TaskLimits,
    ) -> Result<TaskIdentity, Error> {
        let slot = self.entries.iter().position(|entry| entry.is_some_and(|entry| entry.task == previous))
            .ok_or(Error::NotFound)?;
        if self.entries.iter().enumerate().any(|(index, entry)| {
            index != slot && entry.is_some_and(|entry| entry.workspace == workspace)
        }) {
            return Err(Error::WorkspaceInUse);
        }
        let task = self.next_task;
        let next_task = task.checked_add(1).ok_or(Error::TaskIdExhausted)?;
        self.entries[slot] = Some(Entry { task, workspace, limits, usage: Usage::ZERO });
        self.next_task = next_task;
        Ok(task)
    }

    fn entry(&self, task: TaskIdentity) -> Result<&Entry, Error> {
        self.entries.iter().flatten().find(|entry| entry.task == task).ok_or(Error::NotFound)
    }

    fn entry_mut(&mut self, task: TaskIdentity) -> Result<&mut Entry, Error> {
        self.entries.iter_mut().flatten().find(|entry| entry.task == task).ok_or(Error::NotFound)
    }

    pub fn workspace_for(&self, task: TaskIdentity) -> Result<WorkspaceId, Error> {
        Ok(self.entry(task)?.workspace)
    }

    pub fn live_tasks(&self) -> usize {
        self.entries.iter().flatten().count()
    }

    pub fn reserve_frames(&mut self, task: TaskIdentity, pages: u32) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        let next = entry.usage.frame_pages.checked_add(pages).ok_or(Error::QuotaExceeded)?;
        if next > entry.limits.frame_pages { return Err(Error::QuotaExceeded); }
        entry.usage.frame_pages = next;
        Ok(())
    }

    pub fn release_frames(&mut self, task: TaskIdentity, pages: u32) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        if pages > entry.usage.frame_pages { return Err(Error::InvalidRelease); }
        entry.usage.frame_pages -= pages;
        Ok(())
    }

    pub fn frame_pages(&self, task: TaskIdentity) -> Result<u32, Error> {
        Ok(self.entry(task)?.usage.frame_pages)
    }

    /// Set the workspace's current stored byte count after preflight. Rejected
    /// changes leave the previous count intact.
    pub fn check_file_bytes(&self, task: TaskIdentity, bytes: u64) -> Result<(), Error> {
        if bytes > self.entry(task)?.limits.file_bytes { return Err(Error::QuotaExceeded); }
        Ok(())
    }

    pub fn set_file_bytes(&mut self, task: TaskIdentity, bytes: u64) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        if bytes > entry.limits.file_bytes { return Err(Error::QuotaExceeded); }
        entry.usage.file_bytes = bytes;
        Ok(())
    }

    pub fn file_bytes(&self, task: TaskIdentity) -> Result<u64, Error> {
        Ok(self.entry(task)?.usage.file_bytes)
    }

    pub fn open_browser_session(&mut self, task: TaskIdentity) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        let next = entry.usage.browser_sessions.checked_add(1).ok_or(Error::QuotaExceeded)?;
        if next > entry.limits.browser_sessions { return Err(Error::QuotaExceeded); }
        entry.usage.browser_sessions = next;
        Ok(())
    }

    pub fn close_browser_session(&mut self, task: TaskIdentity) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        if entry.usage.browser_sessions == 0 { return Err(Error::InvalidRelease); }
        entry.usage.browser_sessions -= 1;
        Ok(())
    }

    pub fn browser_sessions(&self, task: TaskIdentity) -> Result<u16, Error> {
        Ok(self.entry(task)?.usage.browser_sessions)
    }

    pub fn charge_capability_call(&mut self, task: TaskIdentity) -> Result<(), Error> {
        let entry = self.entry_mut(task)?;
        let next = entry.usage.capability_calls.checked_add(1).ok_or(Error::QuotaExceeded)?;
        if next > entry.limits.capability_calls { return Err(Error::QuotaExceeded); }
        entry.usage.capability_calls = next;
        Ok(())
    }

    pub fn capability_calls(&self, task: TaskIdentity) -> Result<u32, Error> {
        Ok(self.entry(task)?.usage.capability_calls)
    }

    /// Remove the live mapping and all charged resources. Task IDs are never
    /// reused, so a stale capability cannot become valid for a later task.
    pub fn exit(&mut self, task: TaskIdentity) -> Result<(), Error> {
        let slot = self.entries.iter().position(|entry| entry.is_some_and(|entry| entry.task == task))
            .ok_or(Error::NotFound)?;
        self.entries[slot] = None;
        Ok(())
    }
}

impl Default for TaskDirectory {
    fn default() -> Self { Self::new() }
}
