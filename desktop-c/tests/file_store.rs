use aios::{block::{BlockRead, BlockWrite, Error as Io, SECTOR}, file_store::{Error, FileStore, PathEntry, Region, MAX_FILES}};

const MAP: [Region; 2] = [
    Region { owner: 11, first: 2, sectors: 34 },
    Region { owner: 22, first: 36, sectors: 34 },
];

struct Mem {
    sectors: Vec<[u8; SECTOR]>,
    reads: usize,
    writes: usize,
    flushes: usize,
    fail_write_at: Option<usize>,
    fail_flush_at: Option<usize>,
    tear_write_at: Option<usize>,
}
impl Default for Mem {
    fn default() -> Self {
        Self { sectors: vec![[0; SECTOR]; 72], reads: 0, writes: 0, flushes: 0,
               fail_write_at: None, fail_flush_at: None, tear_write_at: None }
    }
}
impl BlockRead for Mem {
    fn sectors(&self) -> u64 { self.sectors.len() as u64 }
    fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Io> {
        self.reads += 1;
        *dst = *self.sectors.get(lba as usize).ok_or(Io::Bounds)?;
        Ok(())
    }
}
impl BlockWrite for Mem {
    fn write_sector(&mut self, lba: u64, src: &[u8; SECTOR]) -> Result<(), Io> {
        self.writes += 1;
        if self.fail_write_at == Some(self.writes) { return Err(Io::Device); }
        if self.tear_write_at == Some(self.writes) {
            let target = self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)?;
            target[..173].copy_from_slice(&src[..173]);
            return Err(Io::Device);
        }
        *self.sectors.get_mut(lba as usize).ok_or(Io::Bounds)? = *src;
        Ok(())
    }
    fn flush(&mut self) -> Result<(), Io> {
        self.flushes += 1;
        if self.fail_flush_at == Some(self.flushes) { Err(Io::Timeout) } else { Ok(()) }
    }
}

#[test]
fn same_name_is_private_and_denial_precedes_disk_io() {
    let mut disk = Mem::default();
    {
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        let mut dst = [0xa5; 64];
        assert_eq!(files.read(11, 22, "/notes/today", 0, &mut dst), Err(Error::Denied));
        assert_eq!(files.write(22, 11, "/notes/today", b"x"), Err(Error::Denied));
        assert_eq!(files.delete(11, 22, "/notes/today"), Err(Error::Denied));
    }
    assert_eq!((disk.reads, disk.writes, disk.flushes), (0, 0, 0));
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    assert_eq!(files.write(11, 11, "/notes/today", b"private A"), Ok(1));
    assert_eq!(files.write(22, 22, "/notes/today", b"private B"), Ok(1));
    let mut dst = [0xa5; 64];
    assert_eq!(files.read(11, 11, "/notes/today", 0, &mut dst), Ok(9));
    assert_eq!(&dst[..9], b"private A");
    assert_eq!(files.read(22, 22, "/notes/today", 0, &mut dst), Ok(9));
    assert_eq!(&dst[..9], b"private B");
}

#[test]
fn projected_bytes_counts_replacement_and_new_file_without_mutation() {
    let mut disk = Mem::default();
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    files.write(11, 11, "/same", b"first").unwrap();
    files.write(11, 11, "/other", b"xyz").unwrap();

    assert_eq!(files.projected_bytes(11, 11, "/same", 9), Ok(12));
    assert_eq!(files.projected_bytes(11, 11, "/new", 4), Ok(12));
    assert_eq!(files.projected_bytes(11, 22, "/same", 9), Err(Error::Denied));
    assert_eq!(files.total_bytes(11, 11), Ok(8));
}

#[test]
fn multiple_files_cross_sector_overwrite_delete_list_and_reopen() {
    let mut disk = Mem::default();
    let big = vec![0x5a; 1300];
    {
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        assert_eq!(files.write(11, 11, "/one", &big), Ok(1));
        let mut old = vec![0; big.len()];
        for offset in (0..big.len()).step_by(SECTOR) {
            let end = (offset + SECTOR).min(big.len());
            assert_eq!(files.read(11, 11, "/one", offset as u32, &mut old[offset..end]), Ok(end-offset));
        }
        assert_eq!(old, big);
        assert_eq!(files.write(11, 11, "/two", b"two"), Ok(2));
        assert_eq!(files.write(11, 11, "/one", b"updated"), Ok(3));
        let mut names = [PathEntry::default(); MAX_FILES];
        assert_eq!(files.list(11, 11, &mut names), Ok(2));
        let mut names = [names[0].as_str(), names[1].as_str()];
        names.sort();
        assert_eq!(names, ["/one", "/two"]);
        assert_eq!(files.delete(11, 11, "/two"), Ok(4));
    }
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    let mut dst = [0; 1300];
    assert_eq!(files.read(11, 11, "/one", 0, &mut dst[..SECTOR]), Ok(7));
    assert_eq!(&dst[..7], b"updated");
    assert_eq!(files.read(11, 11, "/two", 0, &mut dst[..SECTOR]), Err(Error::NotFound));
}

#[test]
fn invalid_paths_and_capacity_fail_without_changing_old_version() {
    let mut disk = Mem::default();
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    files.write(11, 11, "/keep", b"keep").unwrap();
    for path in ["", "x", "/", "//x", "/x/", "/./x", "/../x", "/x/../y", "/x\0y", "/12345678901234567890123456789012"] {
        assert_eq!(files.write(11, 11, path, b"bad"), Err(Error::InvalidPath), "{path:?}");
    }
    assert_eq!(files.write(11, 11, "/huge", &[3; 8193]), Err(Error::NoSpace));
    for i in 0..MAX_FILES-1 {
        files.write(11, 11, &format!("/f{i}"), b"x").unwrap();
    }
    assert_eq!(files.write(11, 11, "/extra", b"x"), Err(Error::TooManyFiles));
    let mut short = [0xa5; 3];
    assert_eq!(files.read(11, 11, "/keep", 0, &mut short), Err(Error::BufferTooSmall));
    assert_eq!(short, [0xa5; 3]);
}

#[test]
fn failed_write_or_flush_fences_both_workspaces() {
    for flush in [false, true] {
        let mut disk = Mem::default();
        if flush { disk.fail_flush_at = Some(1); } else { disk.fail_write_at = Some(1); }
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        assert_eq!(files.write(11, 11, "/x", b"x"), Err(if flush { Error::Uncertain(Io::Timeout) } else { Error::Io(Io::Device) }));
        assert_eq!(files.write(22, 22, "/y", b"y"), Err(Error::NeedsReset));
        let mut dst = [0; 8];
        assert_eq!(files.read(11, 11, "/x", 0, &mut dst), Err(Error::NeedsReset));
    }
}

#[test]
fn every_write_and_flush_cut_recovers_old_or_new_without_touching_peer() {
    let mut baseline = Mem::default();
    {
        let mut files = FileStore::new(&mut baseline, &MAP).unwrap();
        files.write(11, 11, "/a", &[0x31; 1300]).unwrap();
        files.write(22, 22, "/a", b"peer").unwrap();
    }
    let new = vec![0x72; 1700];
    let mut probe = Mem { sectors: baseline.sectors.clone(), ..Mem::default() };
    {
        let mut files = FileStore::new(&mut probe, &MAP).unwrap();
        files.write(11, 11, "/a", &new).unwrap();
    }
    let write_calls = probe.writes;
    let flush_calls = probe.flushes;
    assert!(write_calls >= 5 && flush_calls == 2);
    for cut in 1..=write_calls {
        let mut disk = Mem { sectors: baseline.sectors.clone(), tear_write_at: Some(cut), ..Mem::default() };
        {
            let mut files = FileStore::new(&mut disk, &MAP).unwrap();
            assert_eq!(files.write(11, 11, "/a", &new), Err(Error::Io(Io::Device)));
        }
        assert_eq!(&disk.sectors[36..70], &baseline.sectors[36..70]);
        disk.tear_write_at = None;
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        let mut out = [0; SECTOR];
        assert_eq!(files.read(11, 11, "/a", 0, &mut out), Ok(SECTOR));
        assert_eq!(out, [0x31; SECTOR], "write cut {cut}");
    }
    for cut in 1..=flush_calls {
        let mut disk = Mem { sectors: baseline.sectors.clone(), fail_flush_at: Some(cut), ..Mem::default() };
        {
            let mut files = FileStore::new(&mut disk, &MAP).unwrap();
            assert_eq!(files.write(11, 11, "/a", &new), Err(Error::Uncertain(Io::Timeout)));
        }
        disk.fail_flush_at = None;
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        let mut out = [0; SECTOR];
        assert_eq!(files.read(11, 11, "/a", 0, &mut out), Ok(SECTOR));
        assert!(out == [0x31; SECTOR] || out == [0x72; SECTOR], "flush cut {cut}");
    }
}

#[test]
fn corrupt_latest_file_is_reported_without_silent_rollback() {
    let mut disk = Mem::default();
    {
        let mut files = FileStore::new(&mut disk, &MAP).unwrap();
        files.write(11, 11, "/x", b"first").unwrap();
        files.write(11, 11, "/x", b"second").unwrap();
    }
    // The second generation is in bank 1; its first data sector is LBA 20.
    disk.sectors[20][0] ^= 1;
    let mut files = FileStore::new(&mut disk, &MAP).unwrap();
    let mut out = [0xa5; 32];
    assert_eq!(files.read(11, 11, "/x", 0, &mut out), Err(Error::Corrupt));
    assert_eq!(out, [0xa5; 32]);
    assert_eq!(files.write(22, 22, "/x", b"peer"), Ok(1));
}

#[test]
fn invalid_region_map_is_rejected_before_io() {
    let mut disk = Mem::default();
    for bad in [Region { owner: 22, first: 35, sectors: 34 },
                Region { owner: 11, first: 36, sectors: 34 },
                Region { owner: 22, first: 36, sectors: 35 },
                Region { owner: 22, first: u64::MAX, sectors: 34 },
                Region { owner: 0, first: 36, sectors: 34 }] {
        assert!(matches!(FileStore::new(&mut disk, &[MAP[0], bad]), Err(Error::Layout)));
    }
    assert_eq!((disk.reads, disk.writes, disk.flushes), (0, 0, 0));
}

#[test]
fn create_cannot_replace_a_file_or_cross_workspaces() {
    let mut d=Mem::default();
    let mut fs=FileStore::new(&mut d,&MAP).unwrap();
    assert_eq!(fs.create(11,11,"/empty.txt",b""),Ok(1));
    assert_eq!(fs.create(11,11,"/hello.txt",b"hello"),Ok(2));
    assert_eq!(fs.create(11,11,"/hello.txt",b"oops"),Err(Error::Conflict));
    assert_eq!(fs.create(11,22,"/x",b"x"),Err(Error::Denied));
    let mut fs=FileStore::new(&mut d,&MAP).unwrap();
    let mut data=[0;5];
    assert_eq!(fs.read(11,11,"/empty.txt",0,&mut data),Ok(0));
    assert_eq!(fs.read(11,11,"/hello.txt",0,&mut data),Ok(5));
    assert_eq!(&data,b"hello");
}
