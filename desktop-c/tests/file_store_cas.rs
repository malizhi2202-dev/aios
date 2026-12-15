use aios::{
    block::{BlockRead, BlockWrite, Error as Io, SECTOR},
    file_store::{Error, FileStore, Region},
    package_store::TaskIdentity,
    task_file_service::{Error as TaskFileError, TaskFileService},
    task_workspace::{TaskDirectory, TaskLimits, WorkspaceId},
};

const MAP: [Region; 2] = [
    Region { owner: 11, first: 2, sectors: 34 },
    Region { owner: 22, first: 36, sectors: 34 },
];

struct Mem {
    sectors: Vec<[u8; SECTOR]>,
    reads: usize,
    writes: usize,
    flushes: usize,
}

impl Default for Mem {
    fn default() -> Self { Self { sectors: vec![[0; SECTOR]; 72], reads: 0, writes: 0, flushes: 0 } }
}

impl BlockRead for Mem {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), Io> {
        self.reads += 1;
        *out = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for Mem {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> { self.flushes += 1; Ok(()) }
}

#[test]
fn empty_generation_and_current_write_delete_round_trip() {
    let mut disk = Mem::default();
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    assert_eq!(files.generation(11, 11), Ok(0));
    assert_eq!(files.write_if_generation(11, 11, "/draft", b"v1", 0), Ok(1));
    assert_eq!(files.generation(11, 11), Ok(1));

    let mut out = [0; 8];
    assert_eq!(files.read(11, 11, "/draft", 0, &mut out), Ok(2));
    assert_eq!(&out[..2], b"v1");
    assert_eq!(files.delete_if_generation(11, 11, "/draft", 1), Ok(2));
    assert_eq!(files.generation(11, 11), Ok(2));
    assert_eq!(files.file_size(11, 11, "/draft"), Ok(None));
}

#[test]
fn stale_write_delete_and_wrong_workspace_do_not_write_or_change_old_data() {
    let mut disk = Mem::default();
    {
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        files.write(11, 11, "/approved", b"original").unwrap();
        files.write(11, 11, "/unrelated", b"changed elsewhere").unwrap();
    }
    let before_sectors = disk.sectors.clone();
    let before_counts = (disk.writes, disk.flushes);

    {
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        assert_eq!(files.write_if_generation(11, 11, "/approved", b"replacement", 1), Err(Error::Conflict));
        assert_eq!(files.delete_if_generation(11, 11, "/approved", 1), Err(Error::Conflict));
        assert_eq!(files.write_if_generation(11, 22, "/approved", b"intrusion", 2), Err(Error::Denied));
        assert_eq!(files.generation(11, 11), Ok(2));

        let mut out = [0; 16];
        assert_eq!(files.read(11, 11, "/approved", 0, &mut out), Ok(8));
        assert_eq!(&out[..8], b"original");
    }
    assert_eq!((disk.writes, disk.flushes), before_counts);
    assert_eq!(disk.sectors, before_sectors);
}

#[test]
fn unrelated_file_update_conservatively_invalidates_approval_generation() {
    let mut disk = Mem::default();
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    assert_eq!(files.write_if_generation(11, 11, "/reviewed", b"old", 0), Ok(1));
    assert_eq!(files.write(11, 11, "/other", b"peer edit"), Ok(2));
    assert_eq!(files.write_if_generation(11, 11, "/reviewed", b"new", 1), Err(Error::Conflict));
    assert_eq!(files.generation(11, 11), Ok(2));
    let mut out = [0; 8];
    assert_eq!(files.read(11, 11, "/reviewed", 0, &mut out), Ok(3));
    assert_eq!(&out[..3], b"old");
}

#[test]
fn task_file_cas_uses_kernel_task_mapping_and_updates_quota_only_on_success() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), TaskLimits::new(4, 16, 1, 8)).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), TaskLimits::new(4, 16, 1, 8)).unwrap();
    let invalid_task: TaskIdentity = 999;
    let mut disk = Mem::default();
    let mut files = TaskFileService::new(&mut directory, &mut disk, &MAP).unwrap();

    assert_eq!(files.generation(a), Ok(0));
    assert_eq!(files.generation(b), Ok(0));
    assert_eq!(files.write_if_generation(a, "/a", b"one", 0), Ok(1));
    assert_eq!(files.write_if_generation(b, "/b", b"two", 0), Ok(1));
    assert_eq!(files.write_if_generation(a, "/a", b"replacement", 0), Err(TaskFileError::Store(Error::Conflict)));
    assert_eq!(files.delete_if_generation(a, "/a", 0), Err(TaskFileError::Store(Error::Conflict)));
    assert_eq!(files.generation(invalid_task), Err(TaskFileError::Task(aios::task_workspace::Error::NotFound)));
    assert_eq!(files.file_bytes(a), Ok(3));
    assert_eq!(files.file_bytes(b), Ok(3));
}
