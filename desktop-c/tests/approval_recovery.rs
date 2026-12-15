use aios::{
    approval_recovery::{ApprovalStore, Error, EventKind, WorkflowRecord, WorkflowState},
    block::{BlockRead, BlockWrite, Error as Io, SECTOR},
    journal::PAYLOAD,
    workspace_store::{Region, Store},
};

const IMAGE: [u8; 32] = [0x5a; 32];

#[test]
fn v1_record_has_exact_header_event_offsets_and_zero_padding() {
    let record = WorkflowRecord::start(0x1122_3344_5566_7788, 7, IMAGE, 19).unwrap();
    let payload = record.encode();

    assert_eq!(payload.len(), PAYLOAD);
    assert_eq!(&payload[0..2], &1u16.to_le_bytes());
    assert_eq!(payload[2], 1, "persisted snapshot has its Started event");
    assert_eq!(payload[3], 0, "reserved flags are zero");
    assert_eq!(&payload[4..12], &0x1122_3344_5566_7788u64.to_le_bytes());
    assert_eq!(&payload[12..16], &7u32.to_le_bytes());
    assert_eq!(&payload[16..48], &IMAGE);

    let started = &payload[48..72];
    assert_eq!(started[0], EventKind::Started as u8);
    assert_eq!(started[1], WorkflowState::Running as u8);
    assert_eq!(&started[2..4], &0i16.to_le_bytes());
    assert_eq!(&started[4..8], &[0; 4]);
    assert_eq!(&started[8..16], &0u64.to_le_bytes());
    assert_eq!(&started[16..24], &19u64.to_le_bytes());
    assert!(payload[72..].iter().all(|byte| *byte == 0));
}

#[test]
fn approval_token_is_workspace_scoped_and_invalidated_by_decision() {
    let mut record = WorkflowRecord::start(41, 3, IMAGE, 8).unwrap();
    let token = record.request_approval(11, 9, 8).unwrap();
    assert_eq!(token.workspace_id(), 11);
    assert_eq!(token.workflow_id(), 41);
    assert_eq!(token.request_ordinal(), 2);
    assert_eq!(record.resume_point_id(), 9);
    assert_eq!(record.state(), WorkflowState::AwaitingApproval);

    assert_eq!(record.approve(22, token), Err(Error::InvalidToken));
    record.approve(11, token).unwrap();
    assert_eq!(record.state(), WorkflowState::Approved);
    assert_eq!(record.approve(11, token), Err(Error::InvalidTransition));

    let mut cancelled = WorkflowRecord::start(42, 3, IMAGE, 8).unwrap();
    let stale = cancelled.request_approval(11, 4, 8).unwrap();
    cancelled.cancel(11).unwrap();
    assert_eq!(cancelled.state(), WorkflowState::Cancelled);
    assert_eq!(cancelled.approve(11, stale), Err(Error::InvalidTransition));
}

#[test]
fn cold_record_round_trip_preserves_events_and_resume_identity() {
    let mut record = WorkflowRecord::start(53, 2, IMAGE, 4).unwrap();
    let token = record.request_approval(11, 6, 4).unwrap();
    record.approve(11, token).unwrap();

    let bytes = record.encode();
    let recovered = WorkflowRecord::decode(&bytes).unwrap();
    assert_eq!(recovered.workflow_id(), 53);
    assert_eq!(recovered.resume_point_id(), 6);
    assert_eq!(recovered.image_sha256(), &IMAGE);
    assert_eq!(recovered.event_count(), 3);
    assert_eq!(recovered.state(), WorkflowState::Approved);
    assert_eq!(recovered.encode(), bytes);
}

#[test]
fn malformed_schema_event_counts_and_reserved_bytes_fail_closed() {
    let base = WorkflowRecord::start(61, 1, IMAGE, 0).unwrap().encode();

    let mut bad = base;
    bad[0..2].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[2] = 0;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[2] = 19;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[3] = 1;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[4..12].fill(0);
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[12..16].fill(0);
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[49] = WorkflowState::AwaitingApproval as u8;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[2] = 2;
    bad[72] = EventKind::Started as u8;
    bad[73] = WorkflowState::Running as u8;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[52] = 1;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[72] = 1;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));

    let mut bad = base;
    bad[PAYLOAD - 1] = 1;
    assert_eq!(WorkflowRecord::decode(&bad), Err(Error::Corrupt));
}

#[test]
fn history_capacity_rejects_next_transition_without_mutating_snapshot() {
    let mut record = WorkflowRecord::start(71, 1, IMAGE, 0).unwrap();
    for generation in 1..=5 {
        let token = record.request_approval(11, generation as u32, generation).unwrap();
        record.approve(11, token).unwrap();
        record.file_committed(token.request_ordinal(), generation + 1).unwrap();
    }
    let token = record.request_approval(11, 6, 6).unwrap();
    record.approve(11, token).unwrap();
    assert_eq!(record.event_count(), 18);
    assert_eq!(record.state(), WorkflowState::Approved);

    let before = record.encode();
    assert_eq!(record.complete(), Err(Error::LogFull));
    assert_eq!(record.encode(), before);
}

#[derive(Clone)]
struct Disk { sectors: [[u8; SECTOR]; 8] }
impl Default for Disk { fn default() -> Self { Self { sectors: [[0; SECTOR]; 8] } } }
impl BlockRead for Disk {
    fn sectors(&self) -> u64 { 8 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        let Some(sector) = self.sectors.get(lba as usize) else { return Err(Io::Bounds); };
        *out = *sector;
        Ok(())
    }
}
impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        let Some(sector) = self.sectors.get_mut(lba as usize) else { return Err(Io::Bounds); };
        *sector = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> { Ok(()) }
}

const REGIONS: [Region; 2] = [Region { owner: 11, first: 2 }, Region { owner: 22, first: 4 }];

#[test]
fn workspace_records_reopen_and_remain_isolated_after_store_reconstruction() {
    let mut disk = Disk::default();
    let a = WorkflowRecord::start(81, 2, IMAGE, 0).unwrap().encode();
    let b = WorkflowRecord::start(82, 2, [0x33; 32], 0).unwrap().encode();
    {
        let mut store = Store::new(&mut disk, &REGIONS).unwrap();
        assert_eq!(store.commit(11, 11, &a), Ok(1));
        assert_eq!(store.commit(22, 22, &b), Ok(1));
    }
    {
        let mut recovered = Store::new(&mut disk, &REGIONS).unwrap();
        assert_eq!(WorkflowRecord::decode(&recovered.read(11, 11).unwrap().unwrap().payload).unwrap().workflow_id(), 81);
        assert_eq!(WorkflowRecord::decode(&recovered.read(22, 22).unwrap().unwrap().payload).unwrap().workflow_id(), 82);
        assert_eq!(recovered.read(11, 22), Err(aios::workspace_store::Error::Denied));
    }
}

#[test]
fn approval_store_persists_transitions_before_returning_and_rejects_foreign_owner() {
    let mut disk = Disk::default();
    let start = WorkflowRecord::start(91, 2, IMAGE, 4).unwrap();
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        assert_eq!(store.load(11, 11).unwrap(), None, "empty journal is uninitialized");
        assert_eq!(store.start(11, 11, &start), Ok(1));
        assert_eq!(store.start(11, 11, &start), Err(Error::AlreadyExists));
        let token = store.request_approval(11, 11, 8, 4).unwrap();
        assert_eq!(token.request_ordinal(), 2);
        assert_eq!(store.approve(11, 11, token), Ok(3));
        assert_eq!(store.load(11, 22), Err(Error::Store(aios::workspace_store::Error::Denied)));
    }
    {
        let mut reopened = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        let record = reopened.load(11, 11).unwrap().unwrap();
        assert_eq!(record.state(), WorkflowState::Approved);
        assert_eq!(record.resume_point_id(), 8);
        assert_eq!(record.event_count(), 3);
    }
}

#[test]
fn approved_workflow_can_cancel_before_action_preparation() {
    let mut record = WorkflowRecord::start(101, 2, IMAGE, 4).unwrap();
    let token = record.request_approval(11, 8, 4).unwrap();
    record.approve(11, token).unwrap();

    record.cancel(11).unwrap();
    assert_eq!(record.state(), WorkflowState::Cancelled);
    assert_eq!(record.approve(11, token), Err(Error::InvalidTransition));
    assert_eq!(WorkflowRecord::decode(&record.encode()).unwrap().state(), WorkflowState::Cancelled);
}

#[test]
fn approval_store_rejects_starting_a_record_after_it_has_transitions() {
    let mut disk = Disk::default();
    let mut already_pending = WorkflowRecord::start(111, 2, IMAGE, 4).unwrap();
    already_pending.request_approval(11, 8, 4).unwrap();
    {
        let mut store = ApprovalStore::new(&mut disk, &REGIONS).unwrap();
        assert_eq!(store.start(11, 11, &already_pending), Err(Error::InvalidTransition));
        assert_eq!(store.load(11, 11).unwrap(), None);
    }
}
