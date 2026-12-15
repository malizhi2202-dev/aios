use std::{cell::Cell, rc::Rc};

use aios::{
    block::{BlockRead, BlockWrite, Error as IoError, SECTOR},
    file_store::{Error as FileError, Region as FileRegion},
    task_file_service::{Error as TaskFileError, TaskFileService},
    task_workspace::{Error as TaskError, TaskDirectory, TaskLimits, WorkspaceId},
    browser_sessions::{BrowserSessions, Error as BrowserError},
};

const FILE_REGIONS: [FileRegion; 2] = [
    FileRegion { owner: 11, first: 2, sectors: 8 },
    FileRegion { owner: 22, first: 10, sectors: 8 },
];

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Counts { reads: usize, writes: usize, flushes: usize }

struct Disk { sectors: Vec<[u8; SECTOR]>, counts: Rc<Cell<Counts>> }

impl Disk {
    fn new(counts: Rc<Cell<Counts>>) -> Self { Self { sectors: vec![[0; SECTOR]; 64], counts } }
}

impl BlockRead for Disk {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, out: &mut [u8; SECTOR]) -> Result<(), IoError> {
        let mut counts = self.counts.get(); counts.reads += 1; self.counts.set(counts);
        *out = *self.sectors.get(lba as usize).ok_or(IoError::Bounds)?;
        Ok(())
    }
}

impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, bytes: &[u8; SECTOR]) -> Result<(), IoError> {
        let mut counts = self.counts.get(); counts.writes += 1; self.counts.set(counts);
        *self.sectors.get_mut(lba as usize).ok_or(IoError::Bounds)? = *bytes;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), IoError> {
        let mut counts = self.counts.get(); counts.flushes += 1; self.counts.set(counts);
        Ok(())
    }
}

fn task_limits(file_bytes: u64, browser_sessions: u16) -> TaskLimits {
    TaskLimits::new(4, file_bytes, browser_sessions, 20)
}

#[test]
fn equal_paths_are_private_and_unknown_workspace_is_denied_before_disk_io() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), task_limits(64, 2)).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), task_limits(64, 2)).unwrap();
    let outsider = directory.spawn(WorkspaceId::from_kernel(33).unwrap(), task_limits(64, 2)).unwrap();
    let counts = Rc::new(Cell::new(Counts::default()));
    let mut disk = Disk::new(counts.clone());
    let mut files = TaskFileService::new(&mut directory, &mut disk, &FILE_REGIONS).unwrap();

    files.write(a, "/report.json", b"A report").unwrap();
    files.write(b, "/report.json", b"B report").unwrap();
    let mut out_a = [0u8; 32];
    let mut out_b = [0u8; 32];
    let len_a = files.read(a, "/report.json", 0, &mut out_a).unwrap();
    let len_b = files.read(b, "/report.json", 0, &mut out_b).unwrap();
    assert_eq!(&out_a[..len_a], b"A report");
    assert_eq!(&out_b[..len_b], b"B report");
    assert_eq!(files.read(a, "/only-in-b.txt", 0, &mut out_a), Err(TaskFileError::Store(FileError::NotFound)));

    let before = counts.get();
    assert_eq!(files.write(outsider, "/report.json", b"intrusion"), Err(TaskFileError::Store(FileError::Denied)));
    assert_eq!(counts.get(), before);
}

#[test]
fn file_quota_is_checked_before_commit_and_does_not_block_peer_workspace() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), task_limits(5, 1)).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), task_limits(5, 1)).unwrap();
    let counts = Rc::new(Cell::new(Counts::default()));
    let mut disk = Disk::new(counts.clone());
    let mut files = TaskFileService::new(&mut directory, &mut disk, &FILE_REGIONS).unwrap();

    files.write(a, "/same.txt", b"12345").unwrap();
    let before = counts.get();
    assert_eq!(files.write(a, "/same.txt", b"123456"), Err(TaskFileError::QuotaExceeded));
    let after = counts.get();
    assert_eq!((after.writes, after.flushes), (before.writes, before.flushes));
    assert_eq!(files.file_bytes(a), Ok(5));

    files.write(b, "/same.txt", b"peer!").unwrap();
    assert_eq!(files.file_bytes(b), Ok(5));
    assert_eq!(files.file_bytes(a), Ok(5));
}

#[test]
fn browser_sessions_are_workspace_scoped_and_quota_isolated() {
    let mut directory = TaskDirectory::new();
    let workspace_a = WorkspaceId::from_kernel(11).unwrap();
    let workspace_b = WorkspaceId::from_kernel(22).unwrap();
    let a = directory.spawn(workspace_a, task_limits(64, 1)).unwrap();
    let b = directory.spawn(workspace_b, task_limits(64, 3)).unwrap();
    let mut sessions = BrowserSessions::new();

    sessions.open(&mut directory, a, 1).unwrap();
    sessions.open(&mut directory, b, 2).unwrap();
    sessions.set_cookie(&directory, a, 1, "https://a.example", b"auth=A").unwrap();
    sessions.set_cookie(&directory, b, 2, "https://b.example", b"auth=B").unwrap();
    assert_eq!(sessions.open(&mut directory, a, 3), Err(BrowserError::QuotaExceeded));
    sessions.open(&mut directory, b, 3).unwrap();

    let mut cookie = [0u8; 16];
    let len_a = sessions.cookie(&directory, a, 1, "https://a.example", &mut cookie).unwrap();
    assert_eq!(&cookie[..len_a], b"auth=A");
    let len_b = sessions.cookie(&directory, b, 2, "https://b.example", &mut cookie).unwrap();
    assert_eq!(&cookie[..len_b], b"auth=B");
    assert_eq!(sessions.cookie(&directory, b, 1, "https://a.example", &mut cookie), Err(BrowserError::AccessDenied));
    assert_eq!(sessions.set_cookie(&directory, b, 1, "https://a.example", b"stolen"), Err(BrowserError::AccessDenied));
}

#[test]
fn task_exit_closes_its_sessions_and_frees_the_workspace_slot() {
    let mut directory = TaskDirectory::new();
    let workspace = WorkspaceId::from_kernel(11).unwrap();
    let a = directory.spawn(workspace, task_limits(64, 2)).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), task_limits(64, 2)).unwrap();
    let mut sessions = BrowserSessions::new();
    sessions.open(&mut directory, a, 1).unwrap();
    sessions.open(&mut directory, a, 2).unwrap();
    sessions.open(&mut directory, b, 1).unwrap();

    sessions.exit_task(&mut directory, a).unwrap();
    assert_eq!(directory.workspace_for(a), Err(TaskError::NotFound));
    assert_eq!(directory.browser_sessions(b), Ok(1));
    let replacement = directory.spawn(workspace, task_limits(64, 2)).unwrap();
    assert_ne!(replacement, a);
    sessions.open(&mut directory, replacement, 1).unwrap();
    assert_eq!(directory.browser_sessions(replacement), Ok(1));
}
