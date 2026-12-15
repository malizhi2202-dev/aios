//! Bounded single-CPU task submission and round-robin dispatch state.

use crate::{
    approval_recovery::{self, ApprovalStore, ApprovalToken, EffectState, RecoveredState, RecoveredWorkflow, WorkflowState},
    block::BlockWrite,
    browser_sessions::{self, BrowserSessions},
    package_store::TaskIdentity,
    task_workspace::{self, TaskDirectory, TaskLimits, WorkspaceId, MAX_TASKS},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Task(task_workspace::Error),
    Session(browser_sessions::Error),
    InvalidTransition,
    AlreadyRunning,
    WorkspaceExhausted,
    ApprovalFailure,
    WorkspaceMismatch,
    ResumeMismatch,
    WorkflowRequired,
    WorkflowStoreRequired,
    InvalidUiHandle,
    HandleExhausted,
    ResultTooLarge,
    OutputTooSmall,
    ResultUnavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    Runnable,
    Running,
    AwaitingApproval,
    RecoveryRequired,
    ConflictPaused,
    Completed,
    Cancelled,
}

pub const MAX_RESULT_BYTES: usize = 512;
pub const TASK_SUMMARY_ABI_BYTES: usize = 20;

/// Supervisor-generated handle for the designated guest workbench UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiTaskHandle(u64);

impl UiTaskHandle {
    /// Decode the opaque value supplied by the designated UI. Ownership and
    /// liveness still require supervisor lookup before any operation.
    pub const fn from_raw(value: u64) -> Option<Self> {
        if value == 0 { None } else { Some(Self(value)) }
    }

    pub const fn get(self) -> u64 {
        self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaskSummary {
    pub ui_handle: UiTaskHandle,
    pub workspace: WorkspaceId,
    pub status: TaskStatus,
    pub pending_approval: bool,
    pub result_len: u16,
}

impl TaskSummary {
    pub const EMPTY: Self = Self {
        ui_handle: UiTaskHandle(0),
        workspace: match WorkspaceId::from_kernel(1) {
            Ok(workspace) => workspace,
            Err(_) => panic!("workspace 1 must be valid"),
        },
        status: TaskStatus::Cancelled,
        pending_approval: false,
        result_len: 0,
    };

    pub fn encode_le(&self) -> [u8; TASK_SUMMARY_ABI_BYTES] {
        let mut bytes = [0; TASK_SUMMARY_ABI_BYTES];
        bytes[0..8].copy_from_slice(&self.ui_handle.get().to_le_bytes());
        bytes[8..16].copy_from_slice(&self.workspace.get().to_le_bytes());
        bytes[16] = match self.status {
            TaskStatus::Runnable => 0,
            TaskStatus::Running => 1,
            TaskStatus::AwaitingApproval => 2,
            TaskStatus::RecoveryRequired => 3,
            TaskStatus::ConflictPaused => 4,
            TaskStatus::Completed => 5,
            TaskStatus::Cancelled => 6,
        };
        bytes[17] = u8::from(self.pending_approval);
        bytes[18..20].copy_from_slice(&self.result_len.to_le_bytes());
        bytes
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TaskSlot {
    task: TaskIdentity,
    ui_handle: UiTaskHandle,
    owner_workspace: WorkspaceId,
    workspace: WorkspaceId,
    status: TaskStatus,
    workflow_id: Option<u64>,
    approval_token: Option<ApprovalToken>,
    result: [u8; MAX_RESULT_BYTES],
    result_len: u16,
}

/// Owns supervisor-assigned workspaces and the bounded runnable set. The
/// caller of `dispatch_next` is the existing single-CPU scheduler; no timer
/// or user-controlled identity is introduced here.
pub struct TaskCoordinator {
    directory: TaskDirectory,
    slots: [Option<TaskSlot>; MAX_TASKS],
    cursor: usize,
    current: Option<TaskIdentity>,
    next_workspace: u64,
    next_ui_handle: u64,
}

impl TaskCoordinator {
    pub const fn new() -> Self {
        Self {
            directory: TaskDirectory::new(),
            slots: [None; MAX_TASKS],
            cursor: 0,
            current: None,
            next_workspace: 1,
            next_ui_handle: 1,
        }
    }

    pub fn submit(&mut self, limits: TaskLimits) -> Result<TaskIdentity, Error> {
        self.submit_owned(None, limits)
    }

    /// Submit a child task owned by a supervisor-selected workbench workspace.
    pub fn submit_for(
        &mut self,
        owner_workspace: WorkspaceId,
        limits: TaskLimits,
    ) -> Result<TaskIdentity, Error> {
        self.submit_owned(Some(owner_workspace), limits)
    }

    fn submit_owned(
        &mut self,
        owner_workspace: Option<WorkspaceId>,
        limits: TaskLimits,
    ) -> Result<TaskIdentity, Error> {
        let slot_index = self.slots.iter().position(|slot| {
            slot.is_none_or(|record| matches!(record.status, TaskStatus::Completed | TaskStatus::Cancelled))
        }).ok_or(Error::Task(task_workspace::Error::Capacity))?;
        let next_workspace = self.next_workspace.checked_add(1).ok_or(Error::WorkspaceExhausted)?;
        let (ui_handle, next_ui_handle) = self.reserve_ui_handle()?;
        let workspace = WorkspaceId::from_kernel(self.next_workspace).map_err(Error::Task)?;
        let task = self.spawn_in_slot(slot_index, workspace, limits)?;
        self.next_workspace = next_workspace;
        self.next_ui_handle = next_ui_handle;
        self.slots[slot_index] = Some(TaskSlot {
            task,
            ui_handle,
            owner_workspace: owner_workspace.unwrap_or(workspace),
            workspace,
            status: TaskStatus::Runnable,
            workflow_id: None,
            approval_token: None,
            result: [0; MAX_RESULT_BYTES],
            result_len: 0,
        });
        Ok(task)
    }

    /// Submit a task into a workspace reserved by trusted kernel policy.
    /// The workspace value never comes from the task's request bytes.
    pub fn submit_in_workspace(
        &mut self,
        workspace: WorkspaceId,
        limits: TaskLimits,
    ) -> Result<TaskIdentity, Error> {
        let slot_index = self.slots.iter().position(|slot| {
            slot.is_none_or(|record| matches!(record.status, TaskStatus::Completed | TaskStatus::Cancelled))
        }).ok_or(Error::Task(task_workspace::Error::Capacity))?;
        let next_workspace = if workspace.get() >= self.next_workspace {
            Some(workspace.get().checked_add(1).ok_or(Error::WorkspaceExhausted)?)
        } else {
            None
        };
        let (ui_handle, next_ui_handle) = self.reserve_ui_handle()?;
        let task = self.spawn_in_slot(slot_index, workspace, limits)?;
        if let Some(next_workspace) = next_workspace { self.next_workspace = next_workspace; }
        self.next_ui_handle = next_ui_handle;
        self.slots[slot_index] = Some(TaskSlot {
            task,
            ui_handle,
            owner_workspace: workspace,
            workspace,
            status: TaskStatus::Runnable,
            workflow_id: None,
            approval_token: None,
            result: [0; MAX_RESULT_BYTES],
            result_len: 0,
        });
        Ok(task)
    }

    fn slot_index(&self, task: TaskIdentity) -> Result<usize, Error> {
        self.slots.iter().position(|slot| slot.is_some_and(|record| record.task == task))
            .ok_or(Error::Task(task_workspace::Error::NotFound))
    }

    fn spawn_in_slot(
        &mut self,
        slot_index: usize,
        workspace: WorkspaceId,
        limits: TaskLimits,
    ) -> Result<TaskIdentity, Error> {
        if let Some(previous) = self.slots[slot_index] {
            match self.directory.spawn_replacing(previous.task, workspace, limits) {
                Ok(task) => return Ok(task),
                Err(task_workspace::Error::NotFound) => {}
                Err(error) => return Err(Error::Task(error)),
            }
        }
        self.directory.spawn(workspace, limits).map_err(Error::Task)
    }

    pub fn status(&self, task: TaskIdentity) -> Result<TaskStatus, Error> {
        Ok(self.slots[self.slot_index(task)?].expect("located task slot").status)
    }

    fn reserve_ui_handle(&self) -> Result<(UiTaskHandle, u64), Error> {
        let next = self.next_ui_handle.checked_add(1).ok_or(Error::HandleExhausted)?;
        Ok((UiTaskHandle(self.next_ui_handle), next))
    }

    /// Copy only the caller workspace's tasks, in stable slot order.
    pub fn snapshot_for(&self, owner_workspace: WorkspaceId, out: &mut [TaskSummary]) -> usize {
        let mut written = 0;
        for slot in self.slots.iter().flatten() {
            if slot.owner_workspace != owner_workspace || slot.workspace == owner_workspace {
                continue;
            }
            if written == out.len() {
                break;
            }
            out[written] = TaskSummary {
                ui_handle: slot.ui_handle,
                workspace: slot.workspace,
                status: slot.status,
                pending_approval: slot.approval_token.is_some(),
                result_len: slot.result_len,
            };
            written += 1;
        }
        written
    }

    /// Resolve a workbench handle to its supervisor-owned task identity.
    pub fn resolve_ui_handle(
        &self,
        owner_workspace: WorkspaceId,
        handle: UiTaskHandle,
    ) -> Result<TaskIdentity, Error> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| slot.owner_workspace == owner_workspace
                && slot.workspace != owner_workspace
                && slot.ui_handle == handle)
            .map(|slot| slot.task)
            .ok_or(Error::InvalidUiHandle)
    }

    /// Resolve the persistent workspace for a completed task through its
    /// owner-bound UI handle. The task directory is intentionally torn down
    /// at completion, while the result and its destination workspace remain
    /// available until the bounded coordinator slot is reused.
    pub fn completed_workspace_for_ui(
        &self,
        owner_workspace: WorkspaceId,
        handle: UiTaskHandle,
    ) -> Result<WorkspaceId, Error> {
        self.slots
            .iter()
            .flatten()
            .find(|slot| slot.owner_workspace == owner_workspace
                && slot.workspace != owner_workspace
                && slot.ui_handle == handle
                && slot.status == TaskStatus::Completed)
            .map(|slot| slot.workspace)
            .ok_or(Error::InvalidUiHandle)
    }

    pub fn ui_handle_for_task(&self, task: TaskIdentity) -> Result<UiTaskHandle, Error> {
        Ok(self.slots[self.slot_index(task)?].expect("located task slot").ui_handle)
    }

    /// Retain bounded task output before the supervisor marks the task done.
    pub fn retain_result(&mut self, task: TaskIdentity, bytes: &[u8]) -> Result<(), Error> {
        if bytes.len() > MAX_RESULT_BYTES {
            return Err(Error::ResultTooLarge);
        }
        let index = self.slot_index(task)?;
        if self.current != Some(task) || self.slots[index].unwrap().status != TaskStatus::Running {
            return Err(Error::InvalidTransition);
        }
        let mut slot = self.slots[index].unwrap();
        slot.result[..bytes.len()].copy_from_slice(bytes);
        slot.result_len = bytes.len() as u16;
        self.slots[index] = Some(slot);
        Ok(())
    }

    /// Copy retained output to the designated UI without partial writes.
    pub fn result_for_ui(
        &self,
        owner_workspace: WorkspaceId,
        handle: UiTaskHandle,
        out: &mut [u8],
    ) -> Result<usize, Error> {
        let slot = self.slots
            .iter()
            .flatten()
            .find(|slot| slot.owner_workspace == owner_workspace
                && slot.workspace != owner_workspace
                && slot.ui_handle == handle)
            .ok_or(Error::InvalidUiHandle)?;
        if slot.status != TaskStatus::Completed {
            return Err(Error::ResultUnavailable);
        }
        let length = slot.result_len as usize;
        if out.len() < length {
            return Err(Error::OutputTooSmall);
        }
        out[..length].copy_from_slice(&slot.result[..length]);
        Ok(length)
    }

    pub fn workspace_for(&self, task: TaskIdentity) -> Result<WorkspaceId, Error> {
        self.directory.workspace_for(task).map_err(Error::Task)
    }

    pub fn directory(&self) -> &TaskDirectory { &self.directory }

    /// Kernel-side access for file, network, and package services. User ABI
    /// handlers must never expose mutable access to the task directory.
    pub fn directory_mut(&mut self) -> &mut TaskDirectory { &mut self.directory }

    /// Restore an active workflow from a snapshot loaded through
    /// `ApprovalStore::load_recovered`. Runtime task IDs are allocated anew;
    /// only the trusted workspace and durable workflow identity survive boot.
    pub fn restore_from_workflow(
        &mut self,
        workspace: WorkspaceId,
        snapshot: &RecoveredWorkflow,
        limits: TaskLimits,
        expected_image_sha256: &[u8; 32],
        expected_resume_point_id: u32,
    ) -> Result<Option<TaskIdentity>, Error> {
        self.restore_from_workflow_for(
            workspace,
            workspace,
            snapshot,
            limits,
            expected_image_sha256,
            expected_resume_point_id,
        )
    }

    /// Restore a workflow while binding its UI handle to the trusted caller
    /// workspace that owns the workbench session.
    pub fn restore_from_workflow_for(
        &mut self,
        owner_workspace: WorkspaceId,
        workspace: WorkspaceId,
        snapshot: &RecoveredWorkflow,
        limits: TaskLimits,
        expected_image_sha256: &[u8; 32],
        expected_resume_point_id: u32,
    ) -> Result<Option<TaskIdentity>, Error> {
        if snapshot.workspace_id() != workspace.get() { return Err(Error::WorkspaceMismatch); }
        let recovered = snapshot.recovered_state();
        if matches!(recovered, RecoveredState::State(
            WorkflowState::Cancelled | WorkflowState::Completed | WorkflowState::Receipt
        )) {
            return Ok(None);
        }
        if snapshot.image_sha256() != expected_image_sha256
            || snapshot.resume_point_id() != expected_resume_point_id
        {
            return Err(Error::ResumeMismatch);
        }

        let (status, approval_token) = match recovered {
            RecoveredState::State(WorkflowState::AwaitingApproval) => (
                TaskStatus::AwaitingApproval,
                Some(snapshot.pending_approval_token(workspace.get()).map_err(map_approval_error)?),
            ),
            RecoveredState::State(WorkflowState::Approved) => (TaskStatus::Runnable, None),
            RecoveredState::State(WorkflowState::ConflictPaused) => (TaskStatus::ConflictPaused, None),
            RecoveredState::State(
                WorkflowState::Running | WorkflowState::EffectPrepared | WorkflowState::Dispatching
            ) | RecoveredState::Unknown => (TaskStatus::RecoveryRequired, None),
            RecoveredState::State(WorkflowState::Cancelled | WorkflowState::Completed | WorkflowState::Receipt) => {
                return Ok(None);
            }
        };

        let slot_index = self.slots.iter().position(|slot| {
            slot.is_none_or(|record| matches!(record.status, TaskStatus::Completed | TaskStatus::Cancelled))
        }).ok_or(Error::Task(task_workspace::Error::Capacity))?;
        let next_workspace = if workspace.get() >= self.next_workspace {
            Some(workspace.get().checked_add(1).ok_or(Error::WorkspaceExhausted)?)
        } else {
            None
        };
        let (ui_handle, next_ui_handle) = self.reserve_ui_handle()?;
        let task = self.spawn_in_slot(slot_index, workspace, limits)?;
        if let Some(next_workspace) = next_workspace { self.next_workspace = next_workspace; }
        self.next_ui_handle = next_ui_handle;
        self.slots[slot_index] = Some(TaskSlot {
            task,
            ui_handle,
            owner_workspace,
            workspace,
            status,
            workflow_id: Some(snapshot.workflow_id()),
            approval_token,
            result: [0; MAX_RESULT_BYTES],
            result_len: 0,
        });
        Ok(Some(task))
    }

    /// Persist a running task's approval point before removing it from the
    /// current scheduler slot. The workspace comes from the trusted directory.
    pub fn request_approval<D: BlockWrite>(
        &mut self,
        task: TaskIdentity,
        store: &mut ApprovalStore<'_, D>,
        resume_point_id: u32,
        file_generation: u64,
    ) -> Result<ApprovalToken, Error> {
        let index = self.slot_index(task)?;
        let slot = self.slots[index].expect("located task slot");
        if self.current != Some(task) || slot.status != TaskStatus::Running || slot.workflow_id.is_some() {
            return Err(Error::InvalidTransition);
        }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        let token = store.request_approval(workspace.get(), workspace.get(), resume_point_id, file_generation)
            .map_err(map_approval_error)?;
        let mut slot = slot;
        slot.status = TaskStatus::AwaitingApproval;
        slot.workflow_id = Some(token.workflow_id());
        slot.approval_token = Some(token);
        self.slots[index] = Some(slot);
        self.current = None;
        Ok(token)
    }

    /// Durably record a matching approval before making the task runnable.
    /// This method never dispatches the task itself.
    pub fn approve<D: BlockWrite>(
        &mut self,
        task: TaskIdentity,
        token: ApprovalToken,
        store: &mut ApprovalStore<'_, D>,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        let slot = self.slots[index].expect("located task slot");
        if slot.status != TaskStatus::AwaitingApproval || slot.approval_token != Some(token) {
            return Err(Error::InvalidTransition);
        }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        store.approve(workspace.get(), workspace.get(), token).map_err(map_approval_error)?;
        let mut slot = slot;
        slot.status = TaskStatus::Runnable;
        slot.approval_token = None;
        self.slots[index] = Some(slot);
        Ok(())
    }

    /// Persist cancellation before changing scheduler state or releasing the
    /// task's workspace resources. The journal rejects cancellation after an
    /// effect has been prepared or dispatched.
    pub fn cancel_durable<D: BlockWrite>(
        &mut self,
        task: TaskIdentity,
        sessions: &mut BrowserSessions,
        store: &mut ApprovalStore<'_, D>,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        let slot = self.slots[index].expect("located task slot");
        if slot.workflow_id.is_none() || matches!(slot.status, TaskStatus::Cancelled | TaskStatus::Completed) {
            return Err(Error::WorkflowRequired);
        }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        store.cancel(workspace.get(), workspace.get()).map_err(map_approval_error)?;
        let mut slot = slot;
        slot.status = TaskStatus::Cancelled;
        slot.approval_token = None;
        self.slots[index] = Some(slot);
        if self.current == Some(task) { self.current = None; }
        sessions.exit_task(&mut self.directory, task).map_err(Error::Session)
    }

    pub fn approval_token(&self, task: TaskIdentity) -> Result<Option<ApprovalToken>, Error> {
        Ok(self.slots[self.slot_index(task)?].expect("located task slot").approval_token)
    }

    pub fn has_workflow(&self, task: TaskIdentity) -> Result<bool, Error> {
        Ok(self.slots[self.slot_index(task)?].expect("located task slot").workflow_id.is_some())
    }

    pub fn dispatch_next(&mut self) -> Result<Option<TaskIdentity>, Error> {
        if self.current.is_some() { return Err(Error::AlreadyRunning); }
        for offset in 0..MAX_TASKS {
            let index = (self.cursor + offset) % MAX_TASKS;
            if let Some(mut slot) = self.slots[index] {
                if slot.status == TaskStatus::Runnable {
                    slot.status = TaskStatus::Running;
                    self.slots[index] = Some(slot);
                    self.current = Some(slot.task);
                    self.cursor = (index + 1) % MAX_TASKS;
                    return Ok(Some(slot.task));
                }
            }
        }
        Ok(None)
    }

    pub fn yield_task(&mut self, task: TaskIdentity) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        if self.current != Some(task) || self.slots[index].unwrap().status != TaskStatus::Running {
            return Err(Error::InvalidTransition);
        }
        let mut slot = self.slots[index].unwrap();
        slot.status = TaskStatus::Runnable;
        self.slots[index] = Some(slot);
        self.current = None;
        Ok(())
    }

    pub fn complete(
        &mut self,
        task: TaskIdentity,
        sessions: &mut BrowserSessions,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        if self.slots[index].unwrap().workflow_id.is_some() { return Err(Error::WorkflowStoreRequired); }
        if self.current != Some(task) || self.slots[index].unwrap().status != TaskStatus::Running {
            return Err(Error::InvalidTransition);
        }
        sessions.finish_task(&mut self.directory, task).map_err(Error::Session)?;
        let mut slot = self.slots[index].unwrap();
        slot.status = TaskStatus::Completed;
        self.slots[index] = Some(slot);
        self.current = None;
        Ok(())
    }

    /// Finish a recovered workflow only after its durable external-effect
    /// receipt has been observed. A receipt is terminal and must not be
    /// replaced by a generic Completed journal event.
    pub fn complete_after_receipt<D: BlockWrite>(
        &mut self,
        task: TaskIdentity,
        sessions: &mut BrowserSessions,
        store: &mut ApprovalStore<'_, D>,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        let mut slot = self.slots[index].expect("located task slot");
        if self.current != Some(task) || slot.status != TaskStatus::Running || slot.workflow_id.is_none() {
            return Err(Error::InvalidTransition);
        }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        match store.effect_state(workspace.get(), workspace.get()).map_err(map_approval_error)? {
            EffectState::Receipt(_) => {}
            EffectState::Prepared(_) | EffectState::Unknown(_) => return Err(Error::InvalidTransition),
        }
        sessions.finish_task(&mut self.directory, task).map_err(Error::Session)?;
        slot.status = TaskStatus::Completed;
        slot.workflow_id = None;
        slot.approval_token = None;
        self.slots[index] = Some(slot);
        self.current = None;
        Ok(())
    }

    /// Finish a task after its guest approval gate has been accepted. This
    /// records an approved task completion and does not claim an external
    /// effect receipt.
    pub fn complete_after_approval<D: BlockWrite>(
        &mut self,
        task: TaskIdentity,
        sessions: &mut BrowserSessions,
        store: &mut ApprovalStore<'_, D>,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        let mut slot = self.slots[index].expect("located task slot");
        if self.current != Some(task) || slot.status != TaskStatus::Running || slot.workflow_id.is_none() {
            return Err(Error::InvalidTransition);
        }
        let workspace = self.directory.workspace_for(task).map_err(Error::Task)?;
        match store.load(workspace.get(), workspace.get()).map_err(map_approval_error)? {
            Some(record) if record.state() == WorkflowState::Approved => {}
            _ => return Err(Error::InvalidTransition),
        }
        store.complete(workspace.get(), workspace.get()).map_err(map_approval_error)?;
        sessions.finish_task(&mut self.directory, task).map_err(Error::Session)?;
        slot.status = TaskStatus::Completed;
        slot.workflow_id = None;
        slot.approval_token = None;
        self.slots[index] = Some(slot);
        self.current = None;
        Ok(())
    }

    pub fn cancel(
        &mut self,
        task: TaskIdentity,
        sessions: &mut BrowserSessions,
    ) -> Result<(), Error> {
        let index = self.slot_index(task)?;
        let mut slot = self.slots[index].unwrap();
        if slot.workflow_id.is_some() { return Err(Error::WorkflowStoreRequired); }
        if !matches!(slot.status, TaskStatus::Runnable | TaskStatus::Running)
            || (slot.status == TaskStatus::Running && self.current != Some(task))
        {
            return Err(Error::InvalidTransition);
        }
        sessions.exit_task(&mut self.directory, task).map_err(Error::Session)?;
        slot.status = TaskStatus::Cancelled;
        self.slots[index] = Some(slot);
        if self.current == Some(task) { self.current = None; }
        Ok(())
    }
}

fn map_approval_error(error: approval_recovery::Error) -> Error {
    match error {
        approval_recovery::Error::InvalidTransition | approval_recovery::Error::InvalidToken => Error::InvalidTransition,
        _ => Error::ApprovalFailure,
    }
}

impl Default for TaskCoordinator {
    fn default() -> Self { Self::new() }
}
