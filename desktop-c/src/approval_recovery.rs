//! Bounded, versioned workflow journal records layered over the existing
//! two-sector workspace journal. Persisted workflow events are never silently
//! overwritten; ambiguous external dispatch is derived as Unknown on recovery.

use crate::{
    block::{BlockWrite, DeviceFence},
    journal::PAYLOAD,
    workspace_store::{self, Region, Store as JournalStore},
};
use core::ops::Deref;

const SCHEMA_VERSION: u16 = 1;
const HEADER_BYTES: usize = 48;
const EVENT_BYTES: usize = 24;
const MAX_EVENTS: usize = 18;
const RESERVED_BYTES: usize = 12;
const EVENTS_END: usize = HEADER_BYTES + EVENT_BYTES * MAX_EVENTS;
const _: () = assert!(HEADER_BYTES + EVENT_BYTES * MAX_EVENTS + RESERVED_BYTES == PAYLOAD);

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    InvalidIdentity,
    InvalidTransition,
    InvalidToken,
    Corrupt,
    LogFull,
    Conflict,
    AlreadyExists,
    NotFound,
    Store(workspace_store::Error),
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Started = 1,
    ApprovalRequested = 2,
    Approved = 3,
    Cancelled = 4,
    VersionConflict = 5,
    FileCommitted = 6,
    EffectPrepared = 7,
    EffectDispatching = 8,
    EffectReceipt = 9,
    Completed = 10,
}

impl EventKind {
    fn decode(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::Started,
            2 => Self::ApprovalRequested,
            3 => Self::Approved,
            4 => Self::Cancelled,
            5 => Self::VersionConflict,
            6 => Self::FileCommitted,
            7 => Self::EffectPrepared,
            8 => Self::EffectDispatching,
            9 => Self::EffectReceipt,
            10 => Self::Completed,
            _ => return None,
        })
    }

    const fn state(self) -> WorkflowState {
        match self {
            Self::Started | Self::FileCommitted => WorkflowState::Running,
            Self::ApprovalRequested => WorkflowState::AwaitingApproval,
            Self::Approved => WorkflowState::Approved,
            Self::Cancelled => WorkflowState::Cancelled,
            Self::VersionConflict => WorkflowState::ConflictPaused,
            Self::EffectPrepared => WorkflowState::EffectPrepared,
            Self::EffectDispatching => WorkflowState::Dispatching,
            Self::EffectReceipt => WorkflowState::Receipt,
            Self::Completed => WorkflowState::Completed,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowState {
    Running = 1,
    AwaitingApproval = 2,
    Approved = 3,
    ConflictPaused = 4,
    Cancelled = 5,
    Completed = 6,
    EffectPrepared = 7,
    Dispatching = 8,
    Receipt = 9,
}

impl WorkflowState {
    fn decode(value: u8) -> Option<Self> {
        Some(match value {
            1 => Self::Running,
            2 => Self::AwaitingApproval,
            3 => Self::Approved,
            4 => Self::ConflictPaused,
            5 => Self::Cancelled,
            6 => Self::Completed,
            7 => Self::EffectPrepared,
            8 => Self::Dispatching,
            9 => Self::Receipt,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveredState {
    State(WorkflowState),
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionKey {
    workspace_id: u64,
    workflow_id: u64,
}

impl ActionKey {
    pub const fn new(workspace_id: u64, workflow_id: u64) -> Self { Self { workspace_id, workflow_id } }
    pub const fn workspace_id(self) -> u64 { self.workspace_id }
    pub const fn workflow_id(self) -> u64 { self.workflow_id }
    pub const fn receipt(self, result: i16) -> ActionReceipt { ActionReceipt { key: self, result } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActionReceipt {
    key: ActionKey,
    result: i16,
}

impl ActionReceipt {
    pub const fn key(self) -> ActionKey { self.key }
    pub const fn result(self) -> i16 { self.result }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectState {
    Prepared(ActionKey),
    Unknown(ActionKey),
    Receipt(ActionReceipt),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActionOutcome {
    Unknown(ActionKey),
    Receipt(ActionReceipt),
}

/// The supervisor consumes a dispatch permit only after committing the
/// durable Dispatching event. A reboot destroys the permit and yields Unknown.
#[must_use]
pub struct DispatchPermit {
    key: ActionKey,
}

impl DispatchPermit {
    pub const fn key(&self) -> ActionKey { self.key }
}

pub trait EffectAdapter {
    fn invoke(&mut self, key: ActionKey) -> i16;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApprovalToken {
    workspace_id: u64,
    workflow_id: u64,
    request_ordinal: u64,
}

impl ApprovalToken {
    pub const fn workspace_id(self) -> u64 { self.workspace_id }
    pub const fn workflow_id(self) -> u64 { self.workflow_id }
    pub const fn request_ordinal(self) -> u64 { self.request_ordinal }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Event {
    kind: EventKind,
    state: WorkflowState,
    result: i16,
    reference: u64,
    generation: u64,
}

impl Event {
    const EMPTY: Self = Self {
        kind: EventKind::Started,
        state: WorkflowState::Running,
        result: 0,
        reference: 0,
        generation: 0,
    };

    const fn new(kind: EventKind, result: i16, reference: u64, generation: u64) -> Self {
        Self { kind, state: kind.state(), result, reference, generation }
    }

    fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != EVENT_BYTES || bytes[4..8].iter().any(|byte| *byte != 0) {
            return Err(Error::Corrupt);
        }
        let kind = EventKind::decode(bytes[0]).ok_or(Error::Corrupt)?;
        let state = WorkflowState::decode(bytes[1]).ok_or(Error::Corrupt)?;
        if state != kind.state() { return Err(Error::Corrupt); }
        Ok(Self {
            kind,
            state,
            result: i16::from_le_bytes(bytes[2..4].try_into().map_err(|_| Error::Corrupt)?),
            reference: u64::from_le_bytes(bytes[8..16].try_into().map_err(|_| Error::Corrupt)?),
            generation: u64::from_le_bytes(bytes[16..24].try_into().map_err(|_| Error::Corrupt)?),
        })
    }

    fn encode(self, bytes: &mut [u8]) {
        bytes.fill(0);
        bytes[0] = self.kind as u8;
        bytes[1] = self.state as u8;
        bytes[2..4].copy_from_slice(&self.result.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.reference.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.generation.to_le_bytes());
    }
}

/// A validated in-memory view of one bounded durable workflow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkflowRecord {
    workflow_id: u64,
    resume_point_id: u32,
    image_sha256: [u8; 32],
    event_count: usize,
    events: [Event; MAX_EVENTS],
}

/// A validated workflow snapshot loaded from the workspace's durable journal.
/// The private field prevents callers from passing a merely constructed or
/// decoded record to task restoration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecoveredWorkflow {
    workspace_id: u64,
    record: WorkflowRecord,
}

impl RecoveredWorkflow {
    pub const fn workspace_id(&self) -> u64 { self.workspace_id }
}

impl Deref for RecoveredWorkflow {
    type Target = WorkflowRecord;
    fn deref(&self) -> &Self::Target { &self.record }
}

impl WorkflowRecord {
    pub fn start(
        workflow_id: u64,
        resume_point_id: u32,
        image_sha256: [u8; 32],
        file_generation: u64,
    ) -> Result<Self, Error> {
        if workflow_id == 0 || resume_point_id == 0 { return Err(Error::InvalidIdentity); }
        let mut record = Self {
            workflow_id,
            resume_point_id,
            image_sha256,
            event_count: 1,
            events: [Event::EMPTY; MAX_EVENTS],
        };
        record.events[0] = Event::new(EventKind::Started, 0, 0, file_generation);
        Ok(record)
    }

    pub const fn workflow_id(&self) -> u64 { self.workflow_id }
    pub const fn resume_point_id(&self) -> u32 { self.resume_point_id }
    pub const fn image_sha256(&self) -> &[u8; 32] { &self.image_sha256 }
    pub const fn event_count(&self) -> usize { self.event_count }
    pub const fn state(&self) -> WorkflowState { self.events[self.event_count - 1].state }

    pub const fn recovered_state(&self) -> RecoveredState {
        let latest = self.events[self.event_count - 1];
        if matches!(latest.kind, EventKind::EffectDispatching) {
            RecoveredState::Unknown
        } else {
            RecoveredState::State(latest.state)
        }
    }

    /// Recreate the stable handle for the current approval request after
    /// loading a validated snapshot from this workspace's trusted journal.
    pub fn pending_approval_token(&self, workspace_id: u64) -> Result<ApprovalToken, Error> {
        if workspace_id == 0 { return Err(Error::InvalidIdentity); }
        if self.state() != WorkflowState::AwaitingApproval { return Err(Error::InvalidToken); }
        let (request_ordinal, _) = self.latest_approval().ok_or(Error::InvalidToken)?;
        Ok(ApprovalToken { workspace_id, workflow_id: self.workflow_id, request_ordinal })
    }

    fn latest_approval(&self) -> Option<(u64, u64)> {
        self.events[..self.event_count].iter().rev()
            .find(|event| event.kind == EventKind::ApprovalRequested)
            .map(|event| (event.reference, event.generation))
    }

    fn append(&mut self, event: Event) -> Result<(), Error> {
        if self.event_count >= MAX_EVENTS { return Err(Error::LogFull); }
        self.validate_next(event)?;
        self.events[self.event_count] = event;
        self.event_count += 1;
        Ok(())
    }

    fn validate_next(&self, event: Event) -> Result<(), Error> {
        let previous = self.state();
        let index = self.event_count;
        let valid = match event.kind {
            EventKind::Started => false,
            EventKind::ApprovalRequested => {
                matches!(previous, WorkflowState::Running | WorkflowState::ConflictPaused)
                    && event.reference == (index + 1) as u64
                    && event.result == 0
            }
            EventKind::Approved => {
                previous == WorkflowState::AwaitingApproval
                    && self.latest_approval() == Some((event.reference, event.generation))
                    && event.result == 0
            }
            EventKind::Cancelled => {
                matches!(previous, WorkflowState::Running | WorkflowState::AwaitingApproval | WorkflowState::Approved | WorkflowState::ConflictPaused)
                    && event.reference == if matches!(previous, WorkflowState::AwaitingApproval | WorkflowState::Approved) {
                        self.latest_approval().map(|value| value.0).unwrap_or(u64::MAX)
                    } else { 0 }
                    && event.result == 0
            }
            EventKind::VersionConflict => {
                previous == WorkflowState::Approved
                    && self.latest_approval().is_some_and(|(ordinal, generation)| {
                        event.reference == ordinal && event.generation > generation
                    })
                    && event.result == -116
            }
            EventKind::FileCommitted => {
                previous == WorkflowState::Approved
                    && self.latest_approval().is_some_and(|(ordinal, generation)| {
                        event.reference == ordinal && event.generation > generation
                    })
                    && event.result == 0
            }
            EventKind::EffectPrepared => {
                previous == WorkflowState::Approved
                    && MAX_EVENTS - self.event_count >= 3
                    && self.latest_approval().is_some_and(|(_, generation)| {
                        event.reference == self.workflow_id && event.generation == generation
                    })
                    && event.result == 0
            }
            EventKind::EffectDispatching => {
                previous == WorkflowState::EffectPrepared
                    && MAX_EVENTS - self.event_count >= 2
                    && event.reference == self.workflow_id
                    && event.generation == self.events[self.event_count - 1].generation
                    && event.result == 0
            }
            EventKind::EffectReceipt => {
                previous == WorkflowState::Dispatching
                    && event.reference == self.workflow_id
                    && event.generation == self.events[self.event_count - 1].generation
            }
            EventKind::Completed => matches!(previous, WorkflowState::Running | WorkflowState::Approved)
                && event.reference == 0 && event.result == 0,
        };
        if valid { Ok(()) } else { Err(Error::InvalidTransition) }
    }

    pub fn request_approval(
        &mut self,
        workspace_id: u64,
        resume_point_id: u32,
        file_generation: u64,
    ) -> Result<ApprovalToken, Error> {
        if workspace_id == 0 || resume_point_id == 0 { return Err(Error::InvalidIdentity); }
        let ordinal = self.event_count.checked_add(1).ok_or(Error::LogFull)? as u64;
        self.append(Event::new(EventKind::ApprovalRequested, 0, ordinal, file_generation))?;
        self.resume_point_id = resume_point_id;
        Ok(ApprovalToken { workspace_id, workflow_id: self.workflow_id, request_ordinal: ordinal })
    }

    pub fn approve(&mut self, workspace_id: u64, token: ApprovalToken) -> Result<(), Error> {
        if workspace_id == 0 || token.workspace_id != workspace_id || token.workflow_id != self.workflow_id {
            return Err(Error::InvalidToken);
        }
        let (ordinal, generation) = self.latest_approval().ok_or(Error::InvalidToken)?;
        if token.request_ordinal != ordinal { return Err(Error::InvalidToken); }
        self.append(Event::new(EventKind::Approved, 0, ordinal, generation))
    }

    pub fn cancel(&mut self, workspace_id: u64) -> Result<(), Error> {
        if workspace_id == 0 { return Err(Error::InvalidIdentity); }
        let reference = if matches!(self.state(), WorkflowState::AwaitingApproval | WorkflowState::Approved) {
            self.latest_approval().map(|value| value.0).ok_or(Error::InvalidTransition)?
        } else { 0 };
        self.append(Event::new(EventKind::Cancelled, 0, reference, self.current_generation()))
    }

    pub fn version_conflict(&mut self, approval_ordinal: u64, current_generation: u64) -> Result<(), Error> {
        self.append(Event::new(EventKind::VersionConflict, -116, approval_ordinal, current_generation))
    }

    pub fn file_committed(&mut self, approval_ordinal: u64, new_generation: u64) -> Result<(), Error> {
        self.append(Event::new(EventKind::FileCommitted, 0, approval_ordinal, new_generation))
    }

    pub fn prepare_effect(&mut self, workspace_id: u64, current_generation: u64) -> Result<(), Error> {
        if workspace_id == 0 { return Err(Error::InvalidIdentity); }
        if self.state() != WorkflowState::Approved { return Err(Error::InvalidTransition); }
        let (ordinal, approved_generation) = self.latest_approval().ok_or(Error::InvalidTransition)?;
        if current_generation != approved_generation {
            self.version_conflict(ordinal, current_generation)?;
            return Err(Error::Conflict);
        }
        if MAX_EVENTS - self.event_count < 3 { return Err(Error::LogFull); }
        self.append(Event::new(EventKind::EffectPrepared, 0, self.workflow_id, current_generation))
    }

    pub fn mark_dispatching(&mut self) -> Result<(), Error> {
        let previous = self.events[self.event_count - 1];
        self.append(Event::new(EventKind::EffectDispatching, 0, self.workflow_id, previous.generation))
    }

    pub fn store_receipt(&mut self, result: i16) -> Result<(), Error> {
        let previous = self.events[self.event_count - 1];
        self.append(Event::new(EventKind::EffectReceipt, result, self.workflow_id, previous.generation))
    }

    pub fn complete(&mut self) -> Result<(), Error> {
        self.append(Event::new(EventKind::Completed, 0, 0, self.current_generation()))
    }

    fn current_generation(&self) -> u64 { self.events[self.event_count - 1].generation }

    pub fn encode(&self) -> [u8; PAYLOAD] {
        let mut bytes = [0; PAYLOAD];
        bytes[0..2].copy_from_slice(&SCHEMA_VERSION.to_le_bytes());
        bytes[2] = self.event_count as u8;
        bytes[4..12].copy_from_slice(&self.workflow_id.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.resume_point_id.to_le_bytes());
        bytes[16..48].copy_from_slice(&self.image_sha256);
        for (index, event) in self.events[..self.event_count].iter().enumerate() {
            let start = HEADER_BYTES + index * EVENT_BYTES;
            event.encode(&mut bytes[start..start + EVENT_BYTES]);
        }
        bytes
    }

    pub fn decode(bytes: &[u8; PAYLOAD]) -> Result<Self, Error> {
        if u16::from_le_bytes(bytes[0..2].try_into().map_err(|_| Error::Corrupt)?) != SCHEMA_VERSION
            || bytes[3] != 0
            || bytes[2] == 0
            || usize::from(bytes[2]) > MAX_EVENTS
        {
            return Err(Error::Corrupt);
        }
        let event_count = usize::from(bytes[2]);
        let workflow_id = u64::from_le_bytes(bytes[4..12].try_into().map_err(|_| Error::Corrupt)?);
        let resume_point_id = u32::from_le_bytes(bytes[12..16].try_into().map_err(|_| Error::Corrupt)?);
        if workflow_id == 0 || resume_point_id == 0 { return Err(Error::Corrupt); }
        let mut image_sha256 = [0; 32];
        image_sha256.copy_from_slice(&bytes[16..48]);
        let mut record = Self {
            workflow_id,
            resume_point_id,
            image_sha256,
            event_count,
            events: [Event::EMPTY; MAX_EVENTS],
        };
        for index in 0..event_count {
            let start = HEADER_BYTES + index * EVENT_BYTES;
            record.events[index] = Event::decode(&bytes[start..start + EVENT_BYTES])?;
        }
        let used_end = HEADER_BYTES + event_count * EVENT_BYTES;
        if bytes[used_end..EVENTS_END].iter().any(|byte| *byte != 0)
            || bytes[EVENTS_END..].iter().any(|byte| *byte != 0)
        {
            return Err(Error::Corrupt);
        }
        record.validate_history().map_err(|_| Error::Corrupt)?;
        Ok(record)
    }

    fn validate_history(&self) -> Result<(), Error> {
        if self.event_count == 0 || self.event_count > MAX_EVENTS { return Err(Error::Corrupt); }
        let first = self.events[0];
        if first.kind != EventKind::Started || first.state != WorkflowState::Running
            || first.result != 0 || first.reference != 0
        { return Err(Error::Corrupt); }
        for index in 1..self.event_count {
            let event = self.events[index];
            self.prefix(index).validate_next(event).map_err(|_| Error::Corrupt)?;
        }
        Ok(())
    }

    fn prefix(&self, count: usize) -> Self {
        let mut prefix = self.clone();
        prefix.event_count = count;
        prefix
    }
}

/// Trusted supervisor wrapper that persists complete workflow snapshots in
/// the already-authorized two-sector workspace journal regions.
pub struct ApprovalStore<'a, D> {
    inner: JournalStore<'a, D>,
}

impl<'a, D: BlockWrite> ApprovalStore<'a, D> {
    pub fn new(device: &'a mut D, regions: &'a [Region]) -> Result<Self, Error> {
        Ok(Self { inner: JournalStore::new(device, regions).map_err(Error::Store)? })
    }

    pub fn new_with_fence(
        device: &'a mut D,
        regions: &'a [Region],
        shared_fence: &'a mut DeviceFence,
    ) -> Result<Self, Error> {
        Ok(Self { inner: JournalStore::new_with_fence(device, regions, shared_fence).map_err(Error::Store)? })
    }

    pub fn load(&mut self, trusted_caller: u64, requested: u64) -> Result<Option<WorkflowRecord>, Error> {
        self.inner.read(trusted_caller, requested).map_err(Error::Store)?
            .map(|record| WorkflowRecord::decode(&record.payload)).transpose()
    }

    /// Load an opaque snapshot whose provenance is the validated journal for
    /// the trusted workspace identity supplied by the supervisor.
    pub fn load_recovered(
        &mut self,
        trusted_caller: u64,
        requested: u64,
    ) -> Result<Option<RecoveredWorkflow>, Error> {
        self.load(trusted_caller, requested)
            .map(|record| record.map(|record| RecoveredWorkflow { workspace_id: trusted_caller, record }))
    }

    pub fn start(&mut self, caller: u64, requested: u64, record: &WorkflowRecord) -> Result<u64, Error> {
        if record.event_count != 1 || record.state() != WorkflowState::Running {
            return Err(Error::InvalidTransition);
        }
        if self.load(caller, requested)?.is_some() { return Err(Error::AlreadyExists); }
        let payload = record.encode();
        self.inner.commit(caller, requested, &payload).map_err(Error::Store)
    }

    fn commit_record(&mut self, caller: u64, requested: u64, record: &WorkflowRecord) -> Result<u64, Error> {
        let payload = record.encode();
        self.inner.commit(caller, requested, &payload).map_err(Error::Store)
    }

    pub fn request_approval(
        &mut self,
        caller: u64,
        requested: u64,
        resume_point_id: u32,
        file_generation: u64,
    ) -> Result<ApprovalToken, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        let token = record.request_approval(caller, resume_point_id, file_generation)?;
        self.commit_record(caller, requested, &record)?;
        Ok(token)
    }

    pub fn approve(&mut self, caller: u64, requested: u64, token: ApprovalToken) -> Result<u64, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        record.approve(caller, token)?;
        self.commit_record(caller, requested, &record)
    }

    pub fn cancel(&mut self, caller: u64, requested: u64) -> Result<u64, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        record.cancel(caller)?;
        self.commit_record(caller, requested, &record)
    }

    pub fn version_conflict(
        &mut self,
        caller: u64,
        requested: u64,
        token: ApprovalToken,
        current_generation: u64,
    ) -> Result<u64, Error> {
        if caller == 0 || caller != requested || token.workspace_id != caller { return Err(Error::InvalidToken); }
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        validate_approval_token(&record, caller, token)?;
        record.version_conflict(token.request_ordinal, current_generation)?;
        self.commit_record(caller, requested, &record)
    }

    pub fn file_committed(
        &mut self,
        caller: u64,
        requested: u64,
        token: ApprovalToken,
        new_generation: u64,
    ) -> Result<u64, Error> {
        if caller == 0 || caller != requested || token.workspace_id != caller { return Err(Error::InvalidToken); }
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        validate_approval_token(&record, caller, token)?;
        record.file_committed(token.request_ordinal, new_generation)?;
        self.commit_record(caller, requested, &record)
    }

    /// Persist Prepared only after the approved workspace generation is
    /// revalidated. A mismatch itself is journaled as ConflictPaused.
    pub fn prepare_effect(
        &mut self,
        caller: u64,
        requested: u64,
        current_generation: u64,
    ) -> Result<ActionKey, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        match record.prepare_effect(caller, current_generation) {
            Ok(()) => {
                self.commit_record(caller, requested, &record)?;
                Ok(ActionKey::new(caller, record.workflow_id()))
            }
            Err(Error::Conflict) => {
                self.commit_record(caller, requested, &record)?;
                Err(Error::Conflict)
            }
            Err(error) => Err(error),
        }
    }

    pub fn effect_state(&mut self, caller: u64, requested: u64) -> Result<EffectState, Error> {
        let record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        let key = ActionKey::new(caller, record.workflow_id());
        match record.recovered_state() {
            RecoveredState::State(WorkflowState::EffectPrepared) => Ok(EffectState::Prepared(key)),
            RecoveredState::Unknown => Ok(EffectState::Unknown(key)),
            RecoveredState::State(WorkflowState::Receipt) => {
                let event = record.events[record.event_count - 1];
                Ok(EffectState::Receipt(key.receipt(event.result)))
            }
            _ => Err(Error::InvalidTransition),
        }
    }

    /// Commit Dispatching and return a single-use in-memory permit. If the
    /// process restarts, it has no permit and the persisted state is Unknown.
    pub fn begin_effect_dispatch(
        &mut self,
        caller: u64,
        requested: u64,
    ) -> Result<DispatchPermit, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        if caller == 0 || caller != requested { return Err(Error::InvalidIdentity); }
        if record.state() != WorkflowState::EffectPrepared { return Err(Error::InvalidTransition); }
        let key = ActionKey::new(caller, record.workflow_id());
        record.mark_dispatching()?;
        self.commit_record(caller, requested, &record)?;
        Ok(DispatchPermit { key })
    }

    /// Invoke only with the permit produced by the durable Dispatching commit;
    /// the receipt is committed immediately after the adapter returns.
    pub fn invoke_effect<A: EffectAdapter>(
        &mut self,
        caller: u64,
        requested: u64,
        permit: DispatchPermit,
        adapter: &mut A,
    ) -> Result<ActionReceipt, Error> {
        if caller == 0 || caller != requested || permit.key.workspace_id != caller {
            return Err(Error::InvalidIdentity);
        }
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        if record.workflow_id() != permit.key.workflow_id
            || record.state() != WorkflowState::Dispatching
            || record.recovered_state() != RecoveredState::Unknown
        {
            return Err(Error::InvalidTransition);
        }
        let result = adapter.invoke(permit.key);
        record.store_receipt(result)?;
        self.commit_record(caller, requested, &record)?;
        Ok(permit.key.receipt(result))
    }

    pub fn dispatch_prepared<A: EffectAdapter>(
        &mut self,
        caller: u64,
        requested: u64,
        adapter: &mut A,
    ) -> Result<ActionOutcome, Error> {
        match self.effect_state(caller, requested)? {
            EffectState::Prepared(_) => {
                let permit = self.begin_effect_dispatch(caller, requested)?;
                self.invoke_effect(caller, requested, permit, adapter).map(ActionOutcome::Receipt)
            }
            EffectState::Unknown(key) => Ok(ActionOutcome::Unknown(key)),
            EffectState::Receipt(receipt) => Ok(ActionOutcome::Receipt(receipt)),
        }
    }

    /// Supervisor-only reconciliation from independently verified evidence.
    /// It records a receipt but does not call the adapter.
    pub fn reconcile_receipt(
        &mut self,
        caller: u64,
        requested: u64,
        result: i16,
    ) -> Result<ActionReceipt, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        if caller == 0 || caller != requested || record.recovered_state() != RecoveredState::Unknown {
            return Err(Error::InvalidTransition);
        }
        let key = ActionKey::new(caller, record.workflow_id());
        record.store_receipt(result)?;
        self.commit_record(caller, requested, &record)?;
        Ok(key.receipt(result))
    }

    pub fn complete(&mut self, caller: u64, requested: u64) -> Result<u64, Error> {
        let mut record = self.load(caller, requested)?.ok_or(Error::NotFound)?;
        record.complete()?;
        self.commit_record(caller, requested, &record)
    }
}

fn validate_approval_token(record: &WorkflowRecord, workspace_id: u64, token: ApprovalToken) -> Result<(), Error> {
    if workspace_id == 0 || token.workspace_id != workspace_id || token.workflow_id != record.workflow_id {
        return Err(Error::InvalidToken);
    }
    let (ordinal, _) = record.latest_approval().ok_or(Error::InvalidToken)?;
    if ordinal != token.request_ordinal { return Err(Error::InvalidToken); }
    Ok(())
}
