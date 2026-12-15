use aios::{
    approval_recovery::{
        ActionKey, ActionOutcome, ApprovalStore, EffectAdapter, EffectState,
        Error as ApprovalError, WorkflowRecord,
    },
    block::{BlockRead, BlockWrite, Error as Io, SECTOR},
    journal,
    workspace_store::{Error as StoreError, Region, Store},
};

const WORKSPACE_A: u64 = 11;
const WORKSPACE_B: u64 = 22;
const IMAGE: [u8; 32] = [0x29; 32];
const REGIONS: [Region; 2] = [Region { owner: 11, first: 2 }, Region { owner: 22, first: 4 }];

struct Disk {
    sectors: [[u8; SECTOR]; 8],
    writes: usize,
    flushes: usize,
    fail_write_at: Option<usize>,
    fail_flush_at: Option<usize>,
}

impl Default for Disk {
    fn default() -> Self {
        Self { sectors: [[0; SECTOR]; 8], writes: 0, flushes: 0, fail_write_at: None, fail_flush_at: None }
    }
}

impl BlockRead for Disk {
    fn sectors(&self) -> u64 { 8 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        *out = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        if self.fail_write_at == Some(self.writes) { return Err(Io::Device); }
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> {
        self.flushes += 1;
        if self.fail_flush_at == Some(self.flushes) { Err(Io::Timeout) } else { Ok(()) }
    }
}

#[derive(Default)]
struct Adapter { calls: Vec<ActionKey>, result: i16 }
impl EffectAdapter for Adapter {
    fn invoke(&mut self, key: ActionKey) -> i16 {
        self.calls.push(key);
        self.result
    }
}

fn approve(store: &mut ApprovalStore<'_, Disk>, workspace: u64, workflow: u64, generation: u64) {
    let started = WorkflowRecord::start(workflow, 3, IMAGE, generation).unwrap();
    store.start(workspace, workspace, &started).unwrap();
    let token = store.request_approval(workspace, workspace, 9, generation).unwrap();
    store.approve(workspace, workspace, token).unwrap();
}

#[test]
fn normal_receipt_is_durable_and_replay_does_not_invoke_twice() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    approve(&mut store, WORKSPACE_A, 8101, 0);
    let key = store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap();
    assert_eq!(key, ActionKey::new(WORKSPACE_A, 8101));
    assert_eq!(store.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Prepared(key)));

    let mut adapter = Adapter { calls: Vec::new(), result: -37 };
    let expected = ActionOutcome::Receipt(key.receipt(-37));
    assert_eq!(store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(expected));
    assert_eq!(adapter.calls, [key]);
    assert_eq!(store.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Receipt(key.receipt(-37))));
    assert_eq!(store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(expected));
    assert_eq!(adapter.calls, [key], "receipt replay must not reinvoke the adapter");
    assert_eq!(store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0), Err(ApprovalError::InvalidTransition));
}

#[test]
fn effect_preparation_uses_the_last_three_reserved_event_slots() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    store.start(WORKSPACE_A, WORKSPACE_A, &WorkflowRecord::start(8151, 3, IMAGE, 0).unwrap()).unwrap();
    for generation in 0u64..4 {
        let token = store.request_approval(WORKSPACE_A, WORKSPACE_A, u32::try_from(generation + 4).unwrap(), generation).unwrap();
        store.approve(WORKSPACE_A, WORKSPACE_A, token).unwrap();
        store.file_committed(WORKSPACE_A, WORKSPACE_A, token, generation + 1).unwrap();
    }
    let token = store.request_approval(WORKSPACE_A, WORKSPACE_A, 8, 4).unwrap();
    store.approve(WORKSPACE_A, WORKSPACE_A, token).unwrap();
    assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().event_count(), 15);

    let key = store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 4).unwrap();
    assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().event_count(), 16);
    let mut adapter = Adapter { calls: Vec::new(), result: 0 };
    assert_eq!(store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(ActionOutcome::Receipt(key.receipt(0))));
    let final_record = store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap();
    assert_eq!(final_record.event_count(), 18);
    assert_eq!(final_record.state(), aios::approval_recovery::WorkflowState::Receipt);
    assert_eq!(adapter.calls, [key]);
}

#[test]
fn stale_effect_generation_is_persisted_as_conflict_and_never_invoked() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    approve(&mut store, WORKSPACE_A, 8161, 5);
    assert_eq!(store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 6), Err(ApprovalError::Conflict));
    let conflict = store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap();
    assert_eq!(conflict.state(), aios::approval_recovery::WorkflowState::ConflictPaused);
    assert_eq!(conflict.recovered_state(), aios::approval_recovery::RecoveredState::State(aios::approval_recovery::WorkflowState::ConflictPaused));
    let mut adapter = Adapter::default();
    assert_eq!(store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Err(ApprovalError::InvalidTransition));
    assert!(adapter.calls.is_empty());

    let old = conflict.pending_approval_token(WORKSPACE_A).unwrap_err();
    assert_eq!(old, ApprovalError::InvalidToken);
    let token = store.request_approval(WORKSPACE_A, WORKSPACE_A, 10, 6).unwrap();
    assert_eq!(store.approve(WORKSPACE_A, WORKSPACE_A, token), Ok(6));
    assert_eq!(store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 6), Ok(ActionKey::new(WORKSPACE_A, 8161)));
}

#[test]
fn dispatching_recovery_is_unknown_and_never_calls_the_adapter() {
    let mut disk = Disk::default();
    let permit = {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        approve(&mut store, WORKSPACE_A, 8201, 0);
        store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap();
        store.begin_effect_dispatch(WORKSPACE_A, WORKSPACE_A).unwrap()
    };
    drop(permit); // crash after durable Dispatching and before adapter invocation

    let mut recovered = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    let key = ActionKey::new(WORKSPACE_A, 8201);
    assert_eq!(recovered.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Unknown(key)));
    let mut adapter = Adapter::default();
    assert_eq!(recovered.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(ActionOutcome::Unknown(key)));
    assert!(adapter.calls.is_empty());
    assert_eq!(recovered.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Unknown(key)));
}

#[test]
fn receipt_commit_failure_after_invocation_recovers_unknown_without_retry() {
    let mut disk = Disk { fail_write_at: Some(6), ..Disk::default() };
    let mut fence = aios::block::DeviceFence::new();
    let mut adapter = Adapter { calls: Vec::new(), result: 19 };
    let key = ActionKey::new(WORKSPACE_A, 8301);
    {
        let mut store = ApprovalStore::new_with_fence(&mut disk, &REGIONS, &mut fence).unwrap();
        approve(&mut store, WORKSPACE_A, 8301, 0); // journal writes 1..=3
        store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap(); // write 4
        assert!(matches!(
            store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter),
            Err(ApprovalError::Store(StoreError::Journal(journal::Error::Io(Io::Device))))
        )); // Dispatching write 5; adapter call; failed Receipt write 6
    }
    assert_eq!(adapter.calls, [key]);
    assert!(fence.needs_reset());
    fence.clear_after_verified_reset();

    let mut recovered = ApprovalStore::new_with_fence(&mut disk, &REGIONS, &mut fence).unwrap();
    assert_eq!(recovered.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Unknown(key)));
    assert_eq!(recovered.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(ActionOutcome::Unknown(key)));
    assert_eq!(adapter.calls, [key]);
}

#[test]
fn dispatch_checkpoint_failure_prevents_adapter_invocation_and_preserves_prepared_state() {
    let mut disk = Disk { fail_write_at: Some(5), ..Disk::default() };
    let mut fence = aios::block::DeviceFence::new();
    let mut adapter = Adapter { calls: Vec::new(), result: 23 };
    let key = ActionKey::new(WORKSPACE_A, 8401);
    {
        let mut store = ApprovalStore::new_with_fence(&mut disk, &REGIONS, &mut fence).unwrap();
        approve(&mut store, WORKSPACE_A, 8401, 0);
        store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap();
        assert!(matches!(
            store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter),
            Err(ApprovalError::Store(StoreError::Journal(journal::Error::Io(Io::Device))))
        ));
    }
    assert!(adapter.calls.is_empty());
    assert!(fence.needs_reset());
    fence.clear_after_verified_reset();

    let mut recovered = ApprovalStore::new_with_fence(&mut disk, &REGIONS, &mut fence).unwrap();
    assert_eq!(recovered.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Prepared(key)));
    assert_eq!(recovered.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(ActionOutcome::Receipt(key.receipt(23))));
    assert_eq!(adapter.calls, [key]);
}

#[test]
fn receipt_can_be_manually_reconciled_from_unknown_without_an_adapter_call() {
    let mut disk = Disk::default();
    let key = ActionKey::new(WORKSPACE_A, 8501);
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        approve(&mut store, WORKSPACE_A, 8501, 0);
        store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap();
        drop(store.begin_effect_dispatch(WORKSPACE_A, WORKSPACE_A).unwrap());
    }
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    let receipt = store.reconcile_receipt(WORKSPACE_A, WORKSPACE_A, 88).unwrap();
    assert_eq!(receipt, key.receipt(88));
    assert_eq!(store.effect_state(WORKSPACE_A, WORKSPACE_A), Ok(EffectState::Receipt(receipt)));
}

#[test]
fn action_key_is_scoped_by_workspace_and_workflow() {
    let mut disk = Disk::default();
    let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    approve(&mut store, WORKSPACE_A, 8601, 0);
    approve(&mut store, WORKSPACE_B, 8601, 0);
    let key_a = store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0).unwrap();
    let key_b = store.prepare_effect(WORKSPACE_B, WORKSPACE_B, 0).unwrap();
    assert_eq!(key_a.workflow_id(), key_b.workflow_id());
    assert_ne!(key_a, key_b);
    let mut adapter = Adapter::default();
    assert_eq!(store.dispatch_prepared(WORKSPACE_A, WORKSPACE_A, &mut adapter), Ok(ActionOutcome::Receipt(key_a.receipt(0))));
    assert_eq!(store.dispatch_prepared(WORKSPACE_B, WORKSPACE_B, &mut adapter), Ok(ActionOutcome::Receipt(key_b.receipt(0))));
    assert_eq!(adapter.calls, [key_a, key_b]);
}

#[test]
fn unapproved_workflow_and_full_event_history_cannot_prepare_an_action() {
    let mut disk = Disk::default();
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        store.start(WORKSPACE_A, WORKSPACE_A, &WorkflowRecord::start(8701, 3, IMAGE, 0).unwrap()).unwrap();
        assert_eq!(store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 0), Err(ApprovalError::InvalidTransition));
    }

    let mut full = WorkflowRecord::start(8702, 3, IMAGE, 0).unwrap();
    for generation in 0u64..5 {
        let token = full.request_approval(WORKSPACE_A, u32::try_from(generation + 4).unwrap(), generation).unwrap();
        full.approve(WORKSPACE_A, token).unwrap();
        full.file_committed(token.request_ordinal(), generation + 1).unwrap();
    }
    let final_token = full.request_approval(WORKSPACE_A, 12, 5).unwrap();
    full.approve(WORKSPACE_A, final_token).unwrap();
    assert_eq!(full.event_count(), 18);
    let mut raw = Store::new(&mut disk, &REGIONS).unwrap();
    raw.commit(WORKSPACE_A, WORKSPACE_A, &full.encode()).unwrap();
    drop(raw);
    let writes_before = disk.writes;
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        assert_eq!(store.prepare_effect(WORKSPACE_A, WORKSPACE_A, 5), Err(ApprovalError::LogFull));
        assert_eq!(store.load(WORKSPACE_A, WORKSPACE_A).unwrap().unwrap().event_count(), 18);
    }
    assert_eq!(disk.writes, writes_before);
}

#[test]
fn corrupt_outer_journal_fails_closed() {
    let mut disk = Disk::default();
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        approve(&mut store, WORKSPACE_A, 8801, 0);
    }
    disk.sectors[2][0] ^= 1;
    disk.sectors[3][0] ^= 1;
    let mut recovered = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
    assert_eq!(recovered.load(WORKSPACE_A, WORKSPACE_A), Err(ApprovalError::Store(StoreError::Journal(journal::Error::Corrupt))));
}
