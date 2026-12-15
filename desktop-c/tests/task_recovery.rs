use aios::{
    approval_recovery::{ApprovalStore, ApprovalToken, EffectAdapter, Error as ApprovalError, RecoveredState, RecoveredWorkflow, WorkflowRecord, WorkflowState},
    block::{BlockRead, BlockWrite, Error as Io, SECTOR},
    browser_sessions::BrowserSessions,
    package_store::TaskIdentity,
    task_coordinator::{Error, TaskCoordinator, TaskStatus, TaskSummary},
    task_workspace::{TaskLimits, WorkspaceId},
    workspace_store::{Region, Store},
};

const IMAGE: [u8; 32] = [0xa5; 32];
const OTHER_IMAGE: [u8; 32] = [0x5a; 32];
const RESUME: u32 = 8;
const GENERATION: u64 = 4;
const WORKSPACE_A: u64 = 11;
const WORKSPACE_B: u64 = 22;
const REGIONS: [Region; 2] = [Region { owner: WORKSPACE_A, first: 2 }, Region { owner: WORKSPACE_B, first: 4 }];

fn limits() -> TaskLimits { TaskLimits::new(4, 128, 2, 20) }
fn workspace(id: u64) -> WorkspaceId { WorkspaceId::from_kernel(id).unwrap() }

struct Disk {
    sectors: [[u8; SECTOR]; 8],
    fail_on_write: usize,
    writes: usize,
}

impl Default for Disk {
    fn default() -> Self { Self { sectors: [[0; SECTOR]; 8], fail_on_write: 0, writes: 0 } }
}

impl BlockRead for Disk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        let Some(sector) = self.sectors.get(lba as usize) else { return Err(Io::Bounds); };
        *out = *sector;
        Ok(())
    }
}

impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        if self.fail_on_write == self.writes {
            return Err(Io::Bounds);
        }
        let Some(sector) = self.sectors.get_mut(lba as usize) else { return Err(Io::Bounds); };
        *sector = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> { Ok(()) }
}

fn started(workflow_id: u64) -> WorkflowRecord {
    WorkflowRecord::start(workflow_id, RESUME, IMAGE, GENERATION).unwrap()
}

fn pending(workflow_id: u64, workspace_id: u64) -> (WorkflowRecord, ApprovalToken) {
    let mut record = started(workflow_id);
    let token = record.request_approval(workspace_id, RESUME, GENERATION).unwrap();
    (record, token)
}

fn approved(workflow_id: u64, workspace_id: u64) -> (WorkflowRecord, ApprovalToken) {
    let (mut record, token) = pending(workflow_id, workspace_id);
    record.approve(workspace_id, token).unwrap();
    (record, token)
}

fn round_trip(record: &WorkflowRecord) -> RecoveredWorkflow {
    let mut disk = Disk::default();
    {
        let mut raw = Store::new(&mut disk, &REGIONS).unwrap();
        raw.commit(WORKSPACE_A, WORKSPACE_A, &record.encode()).unwrap();
    }
    ApprovalStore::new(&mut disk, &REGIONS).unwrap()
        .load_recovered(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap()
}

#[test]
fn pending_approval_survives_cold_restore_while_peer_completes_and_requires_explicit_approval() {
    let mut disk = Disk::default();
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let a = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    let b = coordinator.submit_in_workspace(workspace(WORKSPACE_B), limits()).unwrap();
    let old_runtime_a: TaskIdentity = a;

    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        let a_record = started(7001);
        store.start(WORKSPACE_A, WORKSPACE_A, &a_record).unwrap();
        store.start(WORKSPACE_B, WORKSPACE_B, &started(7002)).unwrap();
        store.complete(WORKSPACE_B, WORKSPACE_B).unwrap();

        assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
        let token = coordinator.request_approval(a, &mut store, RESUME, GENERATION).unwrap();
        assert_eq!(token.workspace_id(), WORKSPACE_A);
        assert_eq!(token.workflow_id(), 7001);
        assert_eq!(coordinator.status(a), Ok(TaskStatus::AwaitingApproval));

        assert_eq!(coordinator.dispatch_next().unwrap(), Some(b));
        coordinator.complete(b, &mut sessions).unwrap();
        assert_eq!(coordinator.status(b), Ok(TaskStatus::Completed));
    }

    let mut restored_store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    let recovered_a = restored_store.load_recovered(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap();
    let recovered_token = recovered_a.pending_approval_token(WORKSPACE_A).unwrap();
    assert_eq!(recovered_token.request_ordinal(), 2);
    assert_eq!(recovered_token, coordinator.approval_token(a).unwrap().unwrap());
    assert_eq!(restored_store.load_recovered(WORKSPACE_B, WORKSPACE_B).unwrap().unwrap().state(), WorkflowState::Completed);

    let mut rebooted = TaskCoordinator::new();
    let owner_workspace = workspace(99);
    let new_a = rebooted.restore_from_workflow_for(
        owner_workspace, workspace(WORKSPACE_A), &recovered_a, limits(), &IMAGE, RESUME,
    ).unwrap().unwrap();
    assert_eq!(rebooted.workspace_for(new_a), Ok(workspace(WORKSPACE_A)));
    assert_eq!(rebooted.status(new_a), Ok(TaskStatus::AwaitingApproval));
    let mut recovered_summary = [TaskSummary::EMPTY; 1];
    assert_eq!(rebooted.snapshot_for(owner_workspace, &mut recovered_summary), 1);
    assert_eq!(recovered_summary[0].workspace, workspace(WORKSPACE_A));
    assert_eq!(rebooted.snapshot_for(workspace(WORKSPACE_A), &mut recovered_summary), 0);
    // Runtime task numbers are local to each coordinator and may repeat after boot.
    assert_eq!(new_a, old_runtime_a);
    assert_eq!(rebooted.dispatch_next().unwrap(), None);

    let no_task_for_completed_peer = rebooted.restore_from_workflow(
        workspace(WORKSPACE_B), &restored_store.load_recovered(WORKSPACE_B, WORKSPACE_B).unwrap().unwrap(), limits(), &IMAGE, RESUME,
    ).unwrap();
    assert_eq!(no_task_for_completed_peer, None);

    rebooted.approve(new_a, recovered_token, &mut restored_store).unwrap();
    assert_eq!(rebooted.status(new_a), Ok(TaskStatus::Runnable));
    let (_, foreign_token) = pending(7001, WORKSPACE_B);
    assert_eq!(rebooted.approve(new_a, foreign_token, &mut restored_store), Err(Error::InvalidTransition));
    assert_eq!(rebooted.approve(new_a, recovered_token, &mut restored_store), Err(Error::InvalidTransition));
    assert_eq!(rebooted.dispatch_next().unwrap(), Some(new_a));
}

#[test]
fn recovery_policy_is_exhaustive_and_uncertain_states_never_dispatch() {
    let (awaiting, token) = pending(7101, WORKSPACE_A);
    let (approved_record, approved_token) = approved(7102, WORKSPACE_A);
    let mut conflict = approved_record.clone();
    conflict.version_conflict(approved_token.request_ordinal(), GENERATION + 1).unwrap();
    let mut prepared = approved(7103, WORKSPACE_A).0;
    prepared.prepare_effect(WORKSPACE_A, GENERATION).unwrap();
    let mut dispatching = approved(7104, WORKSPACE_A).0;
    dispatching.prepare_effect(WORKSPACE_A, GENERATION).unwrap();
    dispatching.mark_dispatching().unwrap();
    assert_eq!(dispatching.recovered_state(), RecoveredState::Unknown);
    let mut cancelled = started(7105);
    cancelled.cancel(WORKSPACE_A).unwrap();
    let mut completed = started(7106);
    completed.complete().unwrap();
    let mut receipt = approved(7107, WORKSPACE_A).0;
    receipt.prepare_effect(WORKSPACE_A, GENERATION).unwrap();
    receipt.mark_dispatching().unwrap();
    receipt.store_receipt(0).unwrap();

    let cases = [
        (started(7100), Some(TaskStatus::RecoveryRequired)),
        (awaiting, Some(TaskStatus::AwaitingApproval)),
        (approved_record, Some(TaskStatus::Runnable)),
        (conflict, Some(TaskStatus::ConflictPaused)),
        (prepared, Some(TaskStatus::RecoveryRequired)),
        (dispatching, Some(TaskStatus::RecoveryRequired)),
        (cancelled, None),
        (completed, None),
        (receipt, None),
    ];

    for (record, expected_status) in cases {
        let recovered = round_trip(&record);
        let mut coordinator = TaskCoordinator::new();
        let restored = coordinator.restore_from_workflow(
            workspace(WORKSPACE_A), &recovered, limits(), &IMAGE, recovered.resume_point_id(),
        ).unwrap();
        match expected_status {
            Some(status) => {
                let task = restored.expect("active durable state allocates a runtime task object");
                assert_eq!(coordinator.status(task), Ok(status));
                assert_eq!(coordinator.dispatch_next().unwrap(), (status == TaskStatus::Runnable).then_some(task));
            }
            None => assert_eq!(restored, None, "terminal durable state allocates no task slot"),
        }
    }

    assert_ne!(token, approved_token);
}

#[test]
fn image_or_resume_mismatch_fails_before_allocating_a_task() {
    let (record, _) = pending(7201, WORKSPACE_A);
    let recovered = round_trip(&record);
    let mut coordinator = TaskCoordinator::new();
    assert_eq!(
        coordinator.restore_from_workflow(workspace(WORKSPACE_A), &recovered, limits(), &OTHER_IMAGE, RESUME),
        Err(Error::ResumeMismatch),
    );
    assert_eq!(coordinator.directory().live_tasks(), 0);
    assert_eq!(
        coordinator.restore_from_workflow(workspace(WORKSPACE_A), &recovered, limits(), &IMAGE, RESUME + 1),
        Err(Error::ResumeMismatch),
    );
    assert_eq!(
        coordinator.restore_from_workflow(workspace(WORKSPACE_B), &recovered, limits(), &IMAGE, RESUME),
        Err(Error::WorkspaceMismatch),
    );
    assert_eq!(coordinator.directory().live_tasks(), 0);
}

#[test]
fn stale_foreign_and_duplicate_tokens_are_rejected() {
    let (mut record, old_token) = pending(7301, WORKSPACE_A);
    assert_eq!(record.approve(WORKSPACE_B, old_token), Err(ApprovalError::InvalidToken));
    record.approve(WORKSPACE_A, old_token).unwrap();
    assert_eq!(record.approve(WORKSPACE_A, old_token), Err(ApprovalError::InvalidTransition));
    record.file_committed(old_token.request_ordinal(), GENERATION + 1).unwrap();
    let new_token = record.request_approval(WORKSPACE_A, RESUME + 1, GENERATION + 1).unwrap();
    assert_ne!(new_token.request_ordinal(), old_token.request_ordinal());
    assert_eq!(record.approve(WORKSPACE_A, old_token), Err(ApprovalError::InvalidToken));
}

#[test]
fn durable_request_and_cancel_failures_leave_scheduler_and_resources_unchanged() {
    let mut disk = Disk { fail_on_write: 2, ..Disk::default() };
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let task = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &started(7401)).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    assert_eq!(coordinator.request_approval(task, &mut store, RESUME, GENERATION), Err(Error::ApprovalFailure));
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Running));
    assert_eq!(coordinator.dispatch_next(), Err(Error::AlreadyRunning));

    drop(store);
    let mut clean_disk = Disk { fail_on_write: 3, ..Disk::default() };
    let mut clean_store = ApprovalStore::new(&mut clean_disk, &REGIONS).unwrap();
    clean_store.start(WORKSPACE_A, WORKSPACE_A, &started(7402)).unwrap();
    let token = coordinator.request_approval(task, &mut clean_store, RESUME, GENERATION).unwrap();
    sessions.open(coordinator.directory_mut(), task, 91).unwrap();
    assert_eq!(coordinator.cancel_durable(task, &mut sessions, &mut clean_store), Err(Error::ApprovalFailure));
    assert_eq!(coordinator.status(task), Ok(TaskStatus::AwaitingApproval));
    assert_eq!(sessions.count_for_workspace(workspace(WORKSPACE_A)), 1);
    assert_eq!(token.request_ordinal(), 2);
}

#[test]
fn cancellation_persists_before_cleanup_and_is_rejected_after_effect_preparation() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &started(7501)).unwrap();
    let mut coordinator = TaskCoordinator::new();
    let task = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    let token = coordinator.request_approval(task, &mut store, RESUME, GENERATION).unwrap();
    sessions.open(coordinator.directory_mut(), task, 92).unwrap();
    coordinator.cancel_durable(task, &mut sessions, &mut store).unwrap();
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Cancelled));
    assert_eq!(sessions.count_for_workspace(workspace(WORKSPACE_A)), 0);
    assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().state(), WorkflowState::Cancelled);
    assert_eq!(store.approve(WORKSPACE_A, WORKSPACE_A, token), Err(ApprovalError::InvalidTransition));

    let mut prepared = approved(7502, WORKSPACE_B).0;
    prepared.prepare_effect(WORKSPACE_B, GENERATION).unwrap();
    let mut raw_store = Store::new(&mut disk, &REGIONS).unwrap();
    raw_store.commit(WORKSPACE_B, WORKSPACE_B, &prepared.encode()).unwrap();
    drop(raw_store);
    let mut recovered_store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    let snapshot = recovered_store.load_recovered(WORKSPACE_B, WORKSPACE_B).unwrap().unwrap();
    let mut rebooted = TaskCoordinator::new();
    let recovered_task = rebooted.restore_from_workflow(
        workspace(WORKSPACE_B), &snapshot, limits(), &IMAGE, RESUME,
    ).unwrap().unwrap();
    let mut peer_sessions = BrowserSessions::new();
    peer_sessions.open(rebooted.directory_mut(), recovered_task, 93).unwrap();
    assert_eq!(rebooted.cancel_durable(recovered_task, &mut peer_sessions, &mut recovered_store), Err(Error::InvalidTransition));
    assert_eq!(rebooted.status(recovered_task), Ok(TaskStatus::RecoveryRequired));
    assert_eq!(peer_sessions.count_for_workspace(workspace(WORKSPACE_B)), 1);
}

#[test]
fn approved_task_can_be_cancelled_durably_before_effect_preparation() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &started(7601)).unwrap();
    let mut coordinator = TaskCoordinator::new();
    let task = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    let token = coordinator.request_approval(task, &mut store, RESUME, GENERATION).unwrap();
    coordinator.approve(task, token, &mut store).unwrap();
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Runnable));

    sessions.open(coordinator.directory_mut(), task, 94).unwrap();
    coordinator.cancel_durable(task, &mut sessions, &mut store).unwrap();
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Cancelled));
    assert_eq!(sessions.count_for_workspace(workspace(WORKSPACE_A)), 0);
    assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().state(), WorkflowState::Cancelled);
    assert_eq!(store.approve(WORKSPACE_A, WORKSPACE_A, token), Err(ApprovalError::InvalidTransition));
}

#[test]
fn restored_workflow_completes_only_after_a_durable_effect_receipt() {
    struct Adapter;
    impl EffectAdapter for Adapter {
        fn invoke(&mut self, _key: aios::approval_recovery::ActionKey) -> i16 { 73 }
    }

    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &started(7701)).unwrap();
    let mut coordinator = TaskCoordinator::new();
    let task = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(coordinator.directory_mut(), task, 101).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    let token = coordinator.request_approval(task, &mut store, RESUME, GENERATION).unwrap();
    coordinator.approve(task, token, &mut store).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));

    assert_eq!(coordinator.complete_after_receipt(task, &mut sessions, &mut store), Err(Error::InvalidTransition));
    store.prepare_effect(WORKSPACE_A, WORKSPACE_A, GENERATION).unwrap();
    let permit = store.begin_effect_dispatch(WORKSPACE_A, WORKSPACE_A).unwrap();
    let receipt = store.invoke_effect(WORKSPACE_A, WORKSPACE_A, permit, &mut Adapter).unwrap();
    assert_eq!(receipt.result(), 73);

    coordinator.complete_after_receipt(task, &mut sessions, &mut store).unwrap();
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Completed));
    assert_eq!(sessions.count_for_workspace(workspace(WORKSPACE_A)), 0);
    assert_eq!(store.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(aios::approval_recovery::EffectState::Receipt(receipt)));
}

#[test]
fn approved_guest_task_completes_as_approved_without_claiming_an_effect_receipt() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let task = coordinator.submit_in_workspace(workspace(WORKSPACE_A), limits()).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &started(task)).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));

    let token = coordinator.request_approval(task, &mut store, RESUME, GENERATION).unwrap();
    coordinator.approve(task, token, &mut store).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));

    coordinator.complete_after_approval(task, &mut sessions, &mut store).unwrap();
    assert_eq!(coordinator.status(task), Ok(TaskStatus::Completed));
    assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().state(), WorkflowState::Completed);
    assert_eq!(sessions.count_for_workspace(workspace(WORKSPACE_A)), 0);
}
