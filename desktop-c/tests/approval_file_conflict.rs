use aios::{
    approval_recovery::{ApprovalStore, Error as ApprovalError, WorkflowRecord, WorkflowState},
    block::{BlockRead, BlockWrite, Error as Io, SECTOR},
    file_store::{Error as FileError, FileStore, Region as FileRegion},
    workspace_store::Region as JournalRegion,
};

const IMAGE: [u8; 32] = [0x71; 32];
const APPROVAL_REGIONS: [JournalRegion; 2] = [
    JournalRegion { owner: 11, first: 40 },
    JournalRegion { owner: 22, first: 42 },
];
const FILE_REGIONS: [FileRegion; 2] = [
    FileRegion { owner: 11, first: 64, sectors: 34 },
    FileRegion { owner: 22, first: 98, sectors: 34 },
];

#[derive(Clone)]
struct Disk {
    sectors: Vec<[u8; SECTOR]>,
    writes: usize,
    flushes: usize,
}

impl Default for Disk {
    fn default() -> Self { Self { sectors: vec![[0; SECTOR]; 136], writes: 0, flushes: 0 } }
}

impl BlockRead for Disk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        *out = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> { self.flushes += 1; Ok(()) }
}

#[test]
fn stale_approved_file_change_conflicts_then_requires_a_new_reviewed_generation() {
    let mut disk = Disk::default();
    let generation = {
        let mut files = FileStore::new(&mut disk, &FILE_REGIONS).unwrap();
        files.write_if_generation(11, 11, "/approved", b"original", 0).unwrap()
    };
    assert_eq!(generation, 1);

    let (workflow_id, token1) = {
        let mut approvals = ApprovalStore::new(&mut disk, &APPROVAL_REGIONS).unwrap();
        let start = WorkflowRecord::start(9901, 5, IMAGE, generation).unwrap();
        approvals.start(11, 11, &start).unwrap();
        let token = approvals.request_approval(11, 11, 7, generation).unwrap();
        approvals.approve(11, 11, token).unwrap();
        (start.workflow_id(), token)
    };

    {
        let mut files = FileStore::new(&mut disk, &FILE_REGIONS).unwrap();
        assert_eq!(files.write(11, 11, "/unrelated", b"changed"), Ok(2));
        assert_eq!(files.generation(11, 11), Ok(2));
    }
    let disk_before_stale_attempt = (disk.sectors.clone(), disk.writes, disk.flushes);
    {
        let mut files = FileStore::new(&mut disk, &FILE_REGIONS).unwrap();
        assert_eq!(files.write_if_generation(11, 11, "/approved", b"replacement", generation), Err(FileError::Conflict));
        assert_eq!(files.generation(11, 11), Ok(2));
        let mut out = [0; 16];
        assert_eq!(files.read(11, 11, "/approved", 0, &mut out), Ok(8));
        assert_eq!(&out[..8], b"original");
    }
    assert_eq!((disk.sectors.clone(), disk.writes, disk.flushes), disk_before_stale_attempt);

    let token2 = {
        let mut approvals = ApprovalStore::new(&mut disk, &APPROVAL_REGIONS).unwrap();
        assert_eq!(approvals.version_conflict(11, 11, token1, 2), Ok(4));
        assert_eq!(approvals.load(11, 11).unwrap().unwrap().state(), WorkflowState::ConflictPaused);
        assert_eq!(approvals.version_conflict(22, 22, token1, 2), Err(ApprovalError::InvalidToken));
        let token = approvals.request_approval(11, 11, 8, 2).unwrap();
        assert_ne!(token.request_ordinal(), token1.request_ordinal());
        assert_eq!(approvals.approve(11, 11, token1), Err(ApprovalError::InvalidToken));
        approvals.approve(11, 11, token).unwrap();
        token
    };
    assert_eq!(token2.workflow_id(), workflow_id);

    let committed_generation = {
        let mut files = FileStore::new(&mut disk, &FILE_REGIONS).unwrap();
        files.write_if_generation(11, 11, "/approved", b"reviewed", 2).unwrap()
    };
    assert_eq!(committed_generation, 3);
    let mut approvals = ApprovalStore::new(&mut disk, &APPROVAL_REGIONS).unwrap();
    approvals.file_committed(11, 11, token2, committed_generation).unwrap();
    assert_eq!(approvals.load(11, 11).unwrap().unwrap().state(), WorkflowState::Running);
}
