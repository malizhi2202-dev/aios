use aios::{
    approval_recovery::{ApprovalStore, Error as ApprovalError, WorkflowRecord},
    block::{BlockRead, BlockWrite, DeviceFence, Error as Io, SECTOR},
    file_store::{Error as FileError, FileStore, Region as FileRegion},
    task_file_service::{Error as TaskFileError, TaskFileService},
    task_workspace::{TaskDirectory, TaskLimits, WorkspaceId},
    workspace_store::{Error as StoreError, Region as JournalRegion},
};

const IMAGE: [u8; 32] = [0x62; 32];
const APPROVALS: [JournalRegion; 2] = [JournalRegion { owner: 11, first: 40 }, JournalRegion { owner: 22, first: 42 }];
const FILES: [FileRegion; 2] = [
    FileRegion { owner: 11, first: 64, sectors: 34 },
    FileRegion { owner: 22, first: 98, sectors: 34 },
];

struct Disk {
    sectors: Vec<[u8; SECTOR]>,
    writes: usize,
    flushes: usize,
    fail_write_at: Option<usize>,
    fail_flush_at: Option<usize>,
}

impl Default for Disk {
    fn default() -> Self { Self { sectors: vec![[0; SECTOR]; 136], writes: 0, flushes: 0, fail_write_at: None, fail_flush_at: None } }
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
        if self.fail_write_at == Some(self.writes) { return Err(Io::Device); }
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> {
        self.flushes += 1;
        if self.fail_flush_at == Some(self.flushes) { Err(Io::Timeout) } else { Ok(()) }
    }
}

#[test]
fn approval_store_failure_fences_file_store_until_verified_reset() {
    let mut disk = Disk { fail_write_at: Some(1), ..Disk::default() };
    let mut fence = DeviceFence::new();
    {
        let mut approvals = ApprovalStore::new_with_fence(&mut disk, &APPROVALS, &mut fence).unwrap();
        let start = WorkflowRecord::start(9101, 2, IMAGE, 0).unwrap();
        assert!(matches!(approvals.start(11, 11, &start), Err(ApprovalError::Store(StoreError::Journal(aios::journal::Error::Io(Io::Device))))));
    }
    assert!(fence.needs_reset());
    {
        let mut files = FileStore::new_with_fence(&mut disk, &FILES, &mut fence).unwrap();
        assert_eq!(files.generation(11, 11), Err(FileError::NeedsReset));
    }

    fence.clear_after_verified_reset();
    assert!(!fence.needs_reset());
    let mut files = FileStore::new_with_fence(&mut disk, &FILES, &mut fence).unwrap();
    assert_eq!(files.generation(11, 11), Ok(0));
}

#[test]
fn file_store_write_error_fences_approval_store_and_flush_uncertainty_stays_shared() {
    let mut disk = Disk { fail_write_at: Some(1), ..Disk::default() };
    let mut fence = DeviceFence::new();
    {
        let mut files = FileStore::new_with_fence(&mut disk, &FILES, &mut fence).unwrap();
        assert_eq!(files.write(11, 11, "/x", b"x"), Err(FileError::Io(Io::Device)));
    }
    assert!(fence.needs_reset());
    {
        let mut approvals = ApprovalStore::new_with_fence(&mut disk, &APPROVALS, &mut fence).unwrap();
        assert_eq!(approvals.load(11, 11), Err(ApprovalError::Store(StoreError::NeedsReset)));
    }
    fence.clear_after_verified_reset();

    let mut uncertain_disk = Disk { fail_flush_at: Some(1), ..Disk::default() };
    let mut uncertain_fence = DeviceFence::new();
    {
        let mut approvals = ApprovalStore::new_with_fence(&mut uncertain_disk, &APPROVALS, &mut uncertain_fence).unwrap();
        let start = WorkflowRecord::start(9201, 2, IMAGE, 0).unwrap();
        assert!(matches!(approvals.start(11, 11, &start), Err(ApprovalError::Store(StoreError::Journal(aios::journal::Error::Uncertain(Io::Timeout))))));
    }
    assert!(uncertain_fence.needs_reset());
    {
        let mut files = FileStore::new_with_fence(&mut uncertain_disk, &FILES, &mut uncertain_fence).unwrap();
        assert_eq!(files.generation(11, 11), Err(FileError::NeedsReset));
    }
    uncertain_fence.clear_after_verified_reset();
    let mut approvals = ApprovalStore::new_with_fence(&mut uncertain_disk, &APPROVALS, &mut uncertain_fence).unwrap();
    assert_eq!(approvals.load(11, 11).unwrap().unwrap().workflow_id(), 9201);
}

#[test]
fn task_file_service_can_use_the_same_supervisor_owned_fence() {
    let mut disk = Disk { fail_write_at: Some(1), ..Disk::default() };
    let mut fence = DeviceFence::new();
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), TaskLimits::new(4, 8, 1, 4)).unwrap();
    {
        let mut files = TaskFileService::new_with_fence(&mut directory, &mut disk, &FILES, &mut fence).unwrap();
        assert_eq!(files.write(task, "/x", b"x"), Err(TaskFileError::Store(FileError::Io(Io::Device))));
    }
    assert!(fence.needs_reset());
    let mut approvals = ApprovalStore::new_with_fence(&mut disk, &APPROVALS, &mut fence).unwrap();
    assert_eq!(approvals.load(11, 11), Err(ApprovalError::Store(StoreError::NeedsReset)));
}
