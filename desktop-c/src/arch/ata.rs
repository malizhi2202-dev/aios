//! Polled ATA LBA28 PIO, primary master only. Used solely by the virtual-disk test image.
use super::{Serial,x86_64::out};
use aios::block::{BlockRead,Error,SECTOR,View};
use core::{arch::asm,fmt::Write};

const DATA:u16=0x1f0;
const STATUS:u16=DATA+7;
const ALT:u16=0x3f6;
const BSY:u8=0x80;
const DRQ:u8=0x08;
const FAULT:u8=0x21;
const POLLS:usize=100_000;
fn read8(port:u16)->u8{
    let b:u8;
    unsafe{asm!("in al, dx",in("dx") port,out("al") b,options(nomem,nostack,preserves_flags));}
    b
}
fn word()->u16 {
    let w:u16;
    unsafe{asm!("in ax, dx",in("dx") DATA,out("ax") w,options(nomem,nostack,preserves_flags));}
    w
}
fn delay(){for _ in 0..4{let _=read8(ALT);}}
fn wait(data:bool,check_fault:bool)->Result<(),Error>{
    for _ in 0..POLLS {
        let s=read8(STATUS);
        if s==0||s==0xff{return Err(Error::Unsupported);}
        if s&BSY!=0{continue;}
        if check_fault && s&FAULT!=0{return Err(Error::Device);}
        if (s&DRQ!=0)==data{return Ok(());}
    }
    Err(Error::Timeout)
}
struct Ata {capacity:u64}
impl Ata {
    fn probe()->Result<Self,Error>{
        out(ALT,2); // polling only
        out(DATA+6,0xa0);
        delay();
        if matches!(read8(STATUS),0|0xff){return Err(Error::Unsupported);}
        wait(false,false)?;
        for port in DATA+2..=DATA+5 {out(port,0);}
        out(STATUS,0xec);
        delay();
        wait(true,true)?;
        let mut id=[0u16;256];
        for v in &mut id{*v=word();}
        delay();
        wait(false,true)?;
        if id[49]&(1<<9)==0 {return Err(Error::Unsupported);}
        if id[106]&0xd000==0x5000 && (u32::from(id[117]) | u32::from(id[118])<<16)!=256 {
            return Err(Error::Unsupported);
        }
        let capacity=(u64::from(id[60]) | u64::from(id[61])<<16).min(1<<28);
        if capacity==0{return Err(Error::Unsupported);}
        Ok(Self{capacity})
    }
}
impl BlockRead for Ata {
    fn sectors(&self)->u64{self.capacity}
    fn read_sector(&mut self,lba:u64,dst:&mut [u8;SECTOR])->Result<(),Error>{
        if lba>=self.capacity{return Err(Error::Bounds);}
        wait(false,false)?;
        out(DATA+6,0xe0|((lba>>24) as u8&0xf));
        delay();
        wait(false,false)?;
        out(DATA+2,1);
        for i in 0..3 {out(DATA+3+i,(lba>>(i*8)) as u8);}
        out(STATUS,0x20); // READ SECTOR(S); no write commands
        delay();
        wait(true,true)?;
        let mut scratch=[0;SECTOR];
        for slot in scratch.chunks_exact_mut(2){slot.copy_from_slice(&word().to_le_bytes());}
        delay();
        wait(false,true)?;
        dst.copy_from_slice(&scratch);
        Ok(())
    }
}

#[cfg(feature = "package-store-test")]
pub struct PackageDisk(Ata);

#[cfg(feature = "package-store-test")]
impl PackageDisk {
    pub fn probe() -> Result<Self, Error> {
        let disk = Ata::probe()?;
        if disk.capacity < aios::package_store::PACKAGE_REGION_FIRST_LBA + aios::package_store::PACKAGE_REGION_SECTORS {
            return Err(Error::Unsupported);
        }
        Ok(Self(disk))
    }
}

#[cfg(feature = "package-store-test")]
impl BlockRead for PackageDisk {
    fn sectors(&self) -> u64 { self.0.sectors() }
    fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Error> {
        self.0.read_sector(lba, dst)
    }
}

#[cfg(feature = "package-store-test")]
impl aios::block::BlockWrite for PackageDisk {
    fn write_sector(&mut self, lba: u64, src: &[u8; SECTOR]) -> Result<(), Error> {
        let first = aios::package_store::PACKAGE_REGION_FIRST_LBA;
        let end = first + aios::package_store::PACKAGE_REGION_SECTORS;
        if !(first..end).contains(&lba) { return Err(Error::Bounds); }
        write_sector(&self.0, lba, src)
    }

    fn flush(&mut self) -> Result<(), Error> { flush_cache() }
}

#[cfg(any(feature = "package-store-test", feature = "ata-journal-test"))]
fn write_sector(disk: &Ata, lba: u64, src: &[u8; SECTOR]) -> Result<(), Error> {
    if lba >= disk.capacity { return Err(Error::Bounds); }
    wait(false, false)?;
    out(DATA + 6, 0xe0 | ((lba >> 24) as u8 & 0xf));
    delay();
    wait(false, false)?;
    out(DATA + 2, 1);
    for i in 0..3 { out(DATA + 3 + i, (lba >> (i * 8)) as u8); }
    out(STATUS, 0x30);
    delay();
    wait(true, true)?;
    for bytes in src.chunks_exact(2) {
        let word = u16::from_le_bytes([bytes[0], bytes[1]]);
        unsafe {
            asm!("out dx, ax", in("dx") DATA, in("ax") word,
                 options(nomem, nostack, preserves_flags));
        }
    }
    delay();
    wait(false, true)
}

#[cfg(any(feature = "package-store-test", feature = "ata-journal-test"))]
fn flush_cache() -> Result<(), Error> {
    wait(false, true)?;
    out(STATUS, 0xe7);
    delay();
    wait(false, true)
}
pub fn boot_selftest() {
    let mut disk=match Ata::probe() {
        Ok(d)=>d,
        Err(reason)=>{
            let _=writeln!(Serial,"AIOS ATA UNAVAILABLE reason={reason:?}");
            return;
        }
    };
    assert_eq!(disk.sectors(),8192,"this image expects the 4 MiB test-only disk");
    // Volume authority is narrower than the device capacity.
    let mut v=View::new(&mut disk,17,4).unwrap();
    let mut buf=[0;SECTOR];
    v.read_sector(0,&mut buf).unwrap();
    assert_eq!(buf,[0x12;SECTOR]);
    v.read_sector(3,&mut buf).unwrap();
    assert_eq!(buf,[0x34;SECTOR]);
    assert_eq!(v.read_sector(4,&mut buf),Err(Error::Bounds));
    assert_eq!(v.read_sector(u64::MAX,&mut buf),Err(Error::Bounds));
    assert_eq!(buf,[0x34;SECTOR]);
    assert_eq!(disk.read_sector(8192,&mut buf),Err(Error::Bounds));
    let _=writeln!(Serial,"AIOS ATA READ PASS sectors=8192 window=17+4 bounds=3");
}

#[cfg(feature = "ata-journal-test")]
mod fixture {
    use super::*;
    use aios::block::BlockWrite;
    #[cfg(not(any(feature="ata-workspace-test",feature="file-workspace-test")))]
    use aios::journal::{Journal, PAYLOAD};

    #[cfg(not(any(feature="ata-workspace-test",feature="file-workspace-test")))]
    const MARKER: &[u8] = b"AIOS-FSC2-DISPOSABLE-20261128";
    #[cfg(not(any(feature="ata-workspace-test",feature="file-workspace-test")))]
    const MARKER_LBA: u64 = 29;
    #[cfg(not(any(feature="ata-workspace-test",feature="file-workspace-test")))]
    const BASE: u64 = 30;
    #[cfg(not(any(feature="ata-workspace-test",feature="file-workspace-test")))]
    const BODY: [u8; PAYLOAD] = [0xb6; PAYLOAD];
    struct WriteFixture(Ata, core::ops::Range<u64>);

    impl BlockRead for WriteFixture {
        fn sectors(&self) -> u64 { self.0.sectors() }
        fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Error> {
            self.0.read_sector(lba, dst)
        }
    }
    impl BlockWrite for WriteFixture {
        fn write_sector(&mut self, lba: u64, src: &[u8; SECTOR]) -> Result<(), Error> {
            if !self.1.contains(&lba) { return Err(Error::Bounds); }
            wait(false, false)?;
            out(DATA + 6, 0xe0);
            delay();
            wait(false, false)?;
            out(DATA + 2, 1);
            for i in 0..3 { out(DATA + 3 + i, (lba >> (i * 8)) as u8); }
            out(STATUS, 0x30);
            delay();
            wait(true, true)?;
            for bytes in src.chunks_exact(2) {
                let w = u16::from_le_bytes([bytes[0], bytes[1]]);
                unsafe {
                    asm!("out dx, ax", in("dx") DATA, in("ax") w,
                         options(nomem, nostack, preserves_flags));
                }
            }
            delay();
            wait(false, true)
        }
        fn flush(&mut self) -> Result<(), Error> {
            wait(false, true)?;
            out(STATUS, 0xe7);
            delay();
            wait(false, true)
        }
    }

    #[cfg(not(any(feature = "ata-workspace-test",feature="file-workspace-test")))]
    pub(super) fn run() -> Result<(), aios::journal::Error> {
        use aios::journal::Error::Io;
        let mut disk = Ata::probe().map_err(Io)?;
        let mut id = [0; SECTOR];
        if disk.capacity != 8192 { return Err(Io(Error::Unsupported)); }
        disk.read_sector(MARKER_LBA, &mut id).map_err(Io)?;
        if &id[..MARKER.len()] != MARKER || id[MARKER.len()..].iter().any(|b| *b != 0) {
            let _ = writeln!(Serial, "AIOS JOURNAL MARKER REJECTED");
            return Ok(());
        }
        let mut fixture = WriteFixture(disk, BASE..BASE+2);
        for lba in [BASE - 1, BASE + 2, u64::MAX] {
            assert_eq!(fixture.write_sector(lba, &[0xff; SECTOR]), Err(Error::Bounds));
        }
        let mut journal = Journal::new(&mut fixture, BASE)?;
        if let Some(record) = journal.recover()? {
            assert_eq!(record.sequence, 1);
            assert_eq!(record.payload, BODY);
            let _ = writeln!(Serial, "AIOS JOURNAL RESTART RECOVERED seq=1 bounds=3");
        } else {
            assert_eq!(journal.commit(&BODY)?, 1);
            let _ = writeln!(Serial, "AIOS JOURNAL DURABLE seq=1 bounds=3");
        }
        Ok(())
    }
    #[cfg(feature = "ata-workspace-test")]
    pub(super) mod workspace {
        use super::*;
        use aios::{journal::PAYLOAD, workspace_store::{Error as WsError, Region, Store}};
        const TAG: &[u8] = b"AIOS-FSC3B-DISPOSABLE-20261128";
        static MAP: [Region; 2] = [Region{owner:11,first:40}, Region{owner:22,first:42}];
        static mut DISK: Option<WriteFixture> = None;
        static mut STORE: Option<Store<'static, WriteFixture>> = None;

        pub(crate) fn mount() {
            #[cfg(feature = "approval-recovery-test")]
            {
                super::ar5::mount();
                return;
            }
            #[cfg(not(feature = "approval-recovery-test"))]
            {
            let disk = (|| {
                let mut disk = Ata::probe()?;
                if disk.capacity != 8192 { return Err(Error::Unsupported); }
                let mut marker = [0; SECTOR];
                disk.read_sector(39, &mut marker)?;
                if !marker.starts_with(TAG) || marker[TAG.len()..].iter().any(|v| *v != 0) {
                    return Err(Error::Unsupported);
                }
                Ok(WriteFixture(disk,40..44))
            })();
            match disk {
                Ok(disk) => {
                    // One-shot mount before ring 3. After this raw handoff only STORE
                    // owns access to DISK. Dispatch is single-vCPU with IF cleared.
                    unsafe {
                        (&raw mut DISK).write(Some(disk));
                        let storage = (&mut *(&raw mut DISK)).as_mut().unwrap();
                        (&raw mut STORE).write(Some(Store::new(storage,&MAP).unwrap()));
                    }
                    let _ = writeln!(Serial,"AIOS WORKSPACE DEVICE READY");
                }
                Err(reason) => { let _ = writeln!(Serial,"AIOS WORKSPACE DEVICE CLOSED reason={reason:?}"); }
            }
        }

        pub(crate) fn call(caller:u64, requested:u64, op:u64, value:u64) -> u64 {
            let Some(store) = (unsafe { &mut *(&raw mut STORE) }).as_mut() else {
                return (-19i64) as u64;
            };
            if op == 13 { return 0; }
            if caller == 0 || caller != requested { return u64::MAX; }
            let result = match op {
                11 => store.read(caller,requested).map(|record| match record {
                    Some(r) if r.payload.iter().all(|b| *b == r.payload[0]) => u64::from(r.payload[0]),
                    Some(_) => (-5i64) as u64,
                    None => (-2i64) as u64,
                }),
                12 if value <= 255 => store.commit(caller,requested,&[value as u8;PAYLOAD]),
                _ => return (-22i64) as u64,
            };
            match result {
                Ok(r) => r,
                Err(WsError::Denied) => u64::MAX,
                Err(WsError::Journal(aios::journal::Error::Uncertain(_))) => (-1001i64) as u64,
                Err(WsError::NeedsReset) => (-1002i64) as u64,
                Err(_) => (-5i64) as u64,
            }
        }
    }

    #[cfg(feature = "file-workspace-test")]
    pub(super) mod files {
        use super::*;
        use aios::file_store::{Error as FileError, FileStore, PathEntry, Region, MAX_FILES};
        const TAG: &[u8] = b"AIOS-FSC4-DISPOSABLE-20261128";
        static MAP: [Region; 2] = [
            Region { owner: 11, first: 64, sectors: 34 },
            Region { owner: 22, first: 98, sectors: 34 },
        ];
        static mut DISK: Option<WriteFixture> = None;
        static mut STORE: Option<FileStore<'static, WriteFixture>> = None;

        pub(crate) fn mount() {
            let disk = (|| {
                let mut disk = Ata::probe()?;
                if disk.capacity != 8192 { return Err(Error::Unsupported); }
                let mut marker = [0; SECTOR];
                disk.read_sector(63, &mut marker)?;
                if !marker.starts_with(TAG) || marker[TAG.len()..].iter().any(|v| *v != 0) {
                    return Err(Error::Unsupported);
                }
                Ok(WriteFixture(disk, 64..132))
            })();
            match disk {
                Ok(disk) => {
                    // Exclusive one-shot handoff before ring 3. Single vCPU, IF cleared.
                    unsafe {
                        (&raw mut DISK).write(Some(disk));
                        let storage = (&mut *(&raw mut DISK)).as_mut().unwrap();
                        (&raw mut STORE).write(Some(FileStore::new(storage, &MAP).unwrap()));
                    }
                    let _ = writeln!(Serial, "AIOS FILE DEVICE READY");
                }
                Err(reason) => { let _ = writeln!(Serial, "AIOS FILE DEVICE CLOSED reason={reason:?}"); }
            }
            }
        }

        fn code(err: FileError) -> i64 {
            match err {
                FileError::Denied => -1,
                FileError::NotFound => -2,
                FileError::Conflict => -11,
                FileError::InvalidPath | FileError::InvalidLength | FileError::Layout => -22,
                FileError::TooManyFiles | FileError::NoSpace => -28,
                FileError::BufferTooSmall => -34,
                FileError::Corrupt => -117,
                FileError::SequenceExhausted => -75,
                FileError::NeedsReset => -1002,
                FileError::Io(_) => -5,
                FileError::Uncertain(_) => -1001,
            }
        }
        pub(crate) fn call(caller: u64, requested: u64, op: u64, path: &str,
                           data: &mut [u8], offset: u32) -> i64 {
            #[cfg(feature = "approval-recovery-test")]
            { return super::ar5::file_call(caller, requested, op, path, data, offset); }
            #[cfg(not(feature = "approval-recovery-test"))]
            {
            let Some(store) = (unsafe { &mut *(&raw mut STORE) }).as_mut() else { return -19; };
            if caller == 0 || caller != requested { return -1; }
            let result = match op {
                18 => store.write(caller, requested, path, data).map(|n| n as i64),
                19 => store.read(caller, requested, path, offset, data).map(|n| n as i64),
                20 => {
                    if data.len() < MAX_FILES*33 { return -34; }
                    let mut names = [PathEntry::default(); MAX_FILES];
                    store.list(caller, requested, &mut names).map(|count| {
                        data[..MAX_FILES*33].fill(0);
                        for (i, name) in names[..count].iter().enumerate() {
                            let bytes = name.as_str().as_bytes();
                            data[i*33] = bytes.len() as u8;
                            data[i*33+1..i*33+1+bytes.len()].copy_from_slice(bytes);
                        }
                        count as i64
                    })
                }
                21 => store.delete(caller, requested, path).map(|n| n as i64),
                _ => return -38,
            };
            result.unwrap_or_else(code)
            }
        }
        pub(crate) fn ready() -> i64 {
            #[cfg(feature = "approval-recovery-test")]
            { return super::ar5::ready(); }
            #[cfg(not(feature = "approval-recovery-test"))]
            {
            if (unsafe { &*(&raw const STORE) }).is_some() { 0 } else { -19 }
            }
        }

        pub(crate) fn projected_bytes(caller: u64, path: &str, new_length: u64) -> Result<u64, i64> {
            #[cfg(feature = "approval-recovery-test")]
            { return super::ar5::projected_bytes(caller, path, new_length); }
            #[cfg(not(feature = "approval-recovery-test"))]
            {
            let Some(store) = (unsafe { &mut *(&raw mut STORE) }).as_mut() else { return Err(-19); };
            store.projected_bytes(caller, caller, path, new_length).map_err(code)
            }
        }

        pub(crate) fn total_bytes(caller: u64) -> Result<u64, i64> {
            #[cfg(feature = "approval-recovery-test")]
            { return super::ar5::total_bytes(caller); }
            #[cfg(not(feature = "approval-recovery-test"))]
            {
            let Some(store) = (unsafe { &mut *(&raw mut STORE) }).as_mut() else { return Err(-19); };
            store.total_bytes(caller, caller).map_err(code)
            }
        }
    }

    #[cfg(feature = "approval-recovery-test")]
    pub(super) mod ar5 {
        use super::*;
        use aios::{
            approval_recovery::{self, ActionOutcome, ApprovalStore, DispatchPermit, EffectAdapter, EffectState, RecoveredWorkflow, WorkflowRecord},
            block::DeviceFence,
            file_store::{FileStore, Region as FileRegion},
            task_file_service::{Error as TaskFileError, TaskFileService},
            task_coordinator::{Error as CoordinatorError, TaskCoordinator},
            task_workspace::WorkspaceId,
            package_store::TaskIdentity,
            browser_sessions::BrowserSessions,
            workspace_store::Region as JournalRegion,
        };

        const TAG: &[u8] = b"AIOS-M32-AR5-DISPOSABLE-20261130";
        const FILE_REGIONS: [FileRegion; 10] = [
            FileRegion { owner: 11, first: 64, sectors: 34 },
            FileRegion { owner: 22, first: 98, sectors: 34 },
            FileRegion { owner: 12, first: 136, sectors: 34 },
            FileRegion { owner: 13, first: 2304, sectors: 34 },
            FileRegion { owner: 14, first: 2338, sectors: 34 },
            FileRegion { owner: 15, first: 2372, sectors: 34 },
            FileRegion { owner: 16, first: 2406, sectors: 34 },
            FileRegion { owner: 17, first: 2440, sectors: 34 },
            FileRegion { owner: 18, first: 2474, sectors: 34 },
            FileRegion { owner: 19, first: 2508, sectors: 34 },
        ];
        const APPROVAL_REGIONS: [JournalRegion; 10] = [
            JournalRegion { owner: 11, first: 132 },
            JournalRegion { owner: 22, first: 134 },
            JournalRegion { owner: 12, first: 170 },
            JournalRegion { owner: 13, first: 2542 },
            JournalRegion { owner: 14, first: 2544 },
            JournalRegion { owner: 15, first: 2546 },
            JournalRegion { owner: 16, first: 2548 },
            JournalRegion { owner: 17, first: 2550 },
            JournalRegion { owner: 18, first: 2552 },
            JournalRegion { owner: 19, first: 2554 },
        ];

        struct SharedServices {
            disk: Ata,
            fence: DeviceFence,
        }

        struct SharedView<'a> {
            disk: &'a mut Ata,
            first: u64,
            end: u64,
            extra_first: u64,
            extra_end: u64,
        }

        impl BlockRead for SharedView<'_> {
            fn sectors(&self) -> u64 { self.disk.sectors() }
            fn read_sector(&mut self, lba: u64, dst: &mut [u8; SECTOR]) -> Result<(), Error> {
                self.disk.read_sector(lba, dst)
            }
        }

        impl BlockWrite for SharedView<'_> {
            fn write_sector(&mut self, lba: u64, src: &[u8; SECTOR]) -> Result<(), Error> {
                if !(self.first..self.end).contains(&lba)
                    && !(self.extra_first..self.extra_end).contains(&lba)
                { return Err(Error::Bounds); }
                super::write_sector(self.disk, lba, src)
            }
            fn flush(&mut self) -> Result<(), Error> { super::flush_cache() }
        }

        static mut SERVICES: Option<SharedServices> = None;

        fn with_file_store<R>(
            operation: impl FnOnce(&mut FileStore<'_, SharedView<'_>>) -> R,
        ) -> Option<R> {
            let services_ptr = &raw mut SERVICES;
            let services = unsafe { (&mut *services_ptr).as_mut() }?;
            let mut backend = SharedView { disk: &mut services.disk, first: 64, end: 170,
                extra_first: 2304, extra_end: 2542 };
            let mut store = FileStore::new_with_fence(&mut backend, &FILE_REGIONS, &mut services.fence).ok()?;
            Some(operation(&mut store))
        }

        fn with_approval_store<R>(
            operation: impl FnOnce(&mut ApprovalStore<'_, SharedView<'_>>) -> Result<R, approval_recovery::Error>,
        ) -> Result<R, approval_recovery::Error> {
            let services_ptr = &raw mut SERVICES;
            let Some(services) = (unsafe { (&mut *services_ptr).as_mut() }) else {
                return Err(approval_recovery::Error::Store(aios::workspace_store::Error::Layout));
            };
            let mut backend = SharedView { disk: &mut services.disk, first: 132, end: 172,
                extra_first: 2542, extra_end: 2558 };
            let mut store = ApprovalStore::new_with_fence(&mut backend, &APPROVAL_REGIONS, &mut services.fence)?;
            operation(&mut store)
        }

        pub(crate) fn mount() {
            let disk = (|| {
                let mut disk = Ata::probe()?;
                if disk.capacity != 8192 { return Err(Error::Unsupported); }
                let mut marker = [0; SECTOR];
                disk.read_sector(63, &mut marker)?;
                if !marker.starts_with(TAG) || marker[TAG.len()..].iter().any(|byte| *byte != 0) {
                    return Err(Error::Unsupported);
                }
                Ok(disk)
            })();
            match disk {
                Ok(disk) => {
                    unsafe { (&raw mut SERVICES).write(Some(SharedServices { disk, fence: DeviceFence::new() })); }
                    let file_ready = with_file_store(|store| {
                        store.generation(11, 11).is_ok() && store.generation(12, 12).is_ok()
                            && store.generation(13, 13).is_ok() && store.generation(19, 19).is_ok()
                    }).unwrap_or(false);
                    let approval_ready = with_approval_store(|store| {
                        store.load(11, 11)?;
                        store.load(12, 12)?;
                        store.load(13, 13)?;
                        store.load(19, 19)?;
                        Ok(())
                    }).is_ok();
                    if !file_ready || !approval_ready {
                        let _ = writeln!(Serial, "AIOS AR5 DEVICE CLOSED file={file_ready} approval={approval_ready}");
                        return;
                    }
                    let _ = writeln!(Serial, "AIOS AR5 DEVICE READY disk=4MiB file=64..131,136..169,2304..2541 approval=132..135,170..171,2542..2557 shared_fence=1");
                }
                Err(reason) => { let _ = writeln!(Serial, "AIOS AR5 DEVICE CLOSED reason={reason:?}"); }
            }
        }

        fn file_error(error: aios::file_store::Error) -> i64 {
            match error {
                aios::file_store::Error::Denied => -1,
                aios::file_store::Error::NotFound => -2,
                aios::file_store::Error::Conflict => -11,
                aios::file_store::Error::InvalidPath | aios::file_store::Error::InvalidLength
                | aios::file_store::Error::Layout => -22,
                aios::file_store::Error::TooManyFiles | aios::file_store::Error::NoSpace => -28,
                aios::file_store::Error::NeedsReset => -1002,
                aios::file_store::Error::Uncertain(_) => -1001,
                _ => -5,
            }
        }

        fn approval_error(error: approval_recovery::Error) -> i64 {
            match error {
                approval_recovery::Error::InvalidIdentity | approval_recovery::Error::InvalidTransition
                | approval_recovery::Error::InvalidToken => -22,
                approval_recovery::Error::NotFound => -2,
                approval_recovery::Error::AlreadyExists => -17,
                approval_recovery::Error::LogFull => -28,
                approval_recovery::Error::Conflict => -11,
                approval_recovery::Error::Corrupt => -117,
                approval_recovery::Error::Store(aios::workspace_store::Error::Denied) => -1,
                approval_recovery::Error::Store(aios::workspace_store::Error::NeedsReset) => -1002,
                approval_recovery::Error::Store(aios::workspace_store::Error::Journal(aios::journal::Error::Uncertain(_))) => -1001,
                _ => -5,
            }
        }

        fn coordinator_error(error: CoordinatorError) -> i64 {
            match error {
                CoordinatorError::InvalidTransition => -22,
                CoordinatorError::WorkspaceMismatch => -13,
                CoordinatorError::ApprovalFailure => -5,
                _ => -1,
            }
        }

        pub(crate) fn file_call(caller: u64, requested: u64, op: u64, path: &str,
                                data: &mut [u8], offset: u32) -> i64 {
            if caller == 0 || caller != requested { return -1; }
            let Some(result) = with_file_store(|store| {
                match op {
                    17 => store.create(caller, requested, path, data).map(|n| n as i64),
                    18 => store.write(caller, requested, path, data).map(|n| n as i64),
                    19 => store.read(caller, requested, path, offset, data).map(|n| n as i64),
                    20 => {
                        if data.len() < aios::file_store::MAX_FILES * 33 {
                            return Err(aios::file_store::Error::BufferTooSmall);
                        }
                        let mut names = [aios::file_store::PathEntry::default(); aios::file_store::MAX_FILES];
                        store.list(caller, requested, &mut names).map(|count| {
                            data[..aios::file_store::MAX_FILES * 33].fill(0);
                            for (index, name) in names[..count].iter().enumerate() {
                                let bytes = name.as_str().as_bytes();
                                data[index * 33] = bytes.len() as u8;
                                data[index * 33 + 1..index * 33 + 1 + bytes.len()].copy_from_slice(bytes);
                            }
                            count as i64
                        })
                    }
                    21 => store.delete(caller, requested, path).map(|n| n as i64),
                    _ => Err(aios::file_store::Error::InvalidLength),
                }
            }) else { return -19; };
            result.unwrap_or_else(file_error)
        }

        pub(crate) fn ready() -> i64 {
            if unsafe { (&*(&raw const SERVICES)).is_some() } { 0 } else { -19 }
        }

        pub(crate) fn projected_bytes(caller: u64, path: &str, new_length: u64) -> Result<u64, i64> {
            let Some(result) = with_file_store(|store| store.projected_bytes(caller, caller, path, new_length)) else {
                return Err(-19);
            };
            result.map_err(file_error)
        }

        pub(crate) fn total_bytes(caller: u64) -> Result<u64, i64> {
            let Some(result) = with_file_store(|store| store.total_bytes(caller, caller)) else { return Err(-19); };
            result.map_err(file_error)
        }

        pub(crate) fn generation(caller: u64) -> Result<u64, i64> {
            let Some(result) = with_file_store(|store| store.generation(caller, caller)) else { return Err(-19); };
            result.map_err(file_error)
        }

        pub(crate) fn write_if_generation(
            coordinator: &mut TaskCoordinator,
            task: TaskIdentity,
            path: &str,
            bytes: &[u8],
            expected_generation: u64,
        ) -> Result<u64, i64> {
            let services_ptr = &raw mut SERVICES;
            let Some(services) = (unsafe { (&mut *services_ptr).as_mut() }) else { return Err(-19); };
            let mut backend = SharedView { disk: &mut services.disk, first: 64, end: 170,
                extra_first: 2304, extra_end: 2542 };
            let mut files = TaskFileService::new_with_fence(
                coordinator.directory_mut(), &mut backend, &FILE_REGIONS, &mut services.fence,
            ).map_err(|error| match error {
                TaskFileError::Store(error) => file_error(error),
                TaskFileError::QuotaExceeded => -28,
                TaskFileError::Task(_) => -1,
            })?;
            files.write_if_generation(task, path, bytes, expected_generation).map_err(|error| match error {
                TaskFileError::Store(error) => file_error(error),
                TaskFileError::QuotaExceeded => -28,
                TaskFileError::Task(_) => -1,
            })
        }

        pub(crate) fn start(caller: u64, requested: u64, workflow_id: u64, resume: u32,
                            image_hash: [u8; 32]) -> i64 {
            let generation = match generation(caller) { Ok(value) => value, Err(error) => return error };
            let record = match WorkflowRecord::start(workflow_id, resume, image_hash, generation) {
                Ok(record) => record,
                Err(error) => return approval_error(error),
            };
            with_approval_store(|store| store.start(caller, requested, &record))
                .map(|_| 0).unwrap_or_else(approval_error)
        }

        pub(crate) fn request_approval(
            coordinator: &mut TaskCoordinator,
            task: TaskIdentity,
            resume: u32,
        ) -> Result<approval_recovery::ApprovalToken, i64> {
            let workspace = coordinator.workspace_for(task).map_err(coordinator_error)?.get();
            let generation = generation(workspace)?;
            match with_approval_store(|store| Ok(coordinator.request_approval(task, store, resume, generation))) {
                Err(error) => Err(approval_error(error)),
                Ok(Err(error)) => Err(coordinator_error(error)),
                Ok(Ok(token)) => Ok(token),
            }
        }

        pub(crate) fn approve_task(coordinator: &mut TaskCoordinator, task: TaskIdentity) -> Result<(), i64> {
            let token = coordinator.approval_token(task).map_err(coordinator_error)?
                .ok_or(-22i64)?;
            match with_approval_store(|store| Ok(coordinator.approve(task, token, store))) {
                Err(error) => Err(approval_error(error)),
                Ok(Err(error)) => Err(coordinator_error(error)),
                Ok(Ok(())) => Ok(()),
            }
        }

        pub(crate) fn cancel_task(
            coordinator: &mut TaskCoordinator,
            sessions: &mut BrowserSessions,
            task: TaskIdentity,
        ) -> Result<(), i64> {
            if coordinator.approval_token(task).map_err(coordinator_error)?.is_some() {
                match with_approval_store(|store| Ok(coordinator.cancel_durable(task, sessions, store))) {
                    Err(error) => Err(approval_error(error)),
                    Ok(Err(error)) => Err(coordinator_error(error)),
                    Ok(Ok(())) => Ok(()),
                }
            } else {
                coordinator.cancel(task, sessions).map_err(coordinator_error)
            }
        }

        pub(crate) fn complete_after_approval(
            coordinator: &mut TaskCoordinator,
            task: TaskIdentity,
            sessions: &mut BrowserSessions,
        ) -> Result<(), i64> {
            match with_approval_store(|store| Ok(coordinator.complete_after_approval(task, sessions, store))) {
                Err(error) => Err(approval_error(error)),
                Ok(Err(error)) => Err(coordinator_error(error)),
                Ok(Ok(())) => Ok(()),
            }
        }

        pub(crate) fn prepare(caller: u64, requested: u64) -> i64 {
            let generation = match generation(caller) { Ok(value) => value, Err(error) => return error };
            with_approval_store(|store| store.prepare_effect(caller, requested, generation))
                .map(|_| 0).unwrap_or_else(approval_error)
        }

        pub(crate) fn cancel(caller: u64, requested: u64) -> i64 {
            with_approval_store(|store| store.cancel(caller, requested))
                .map(|_| 0).unwrap_or_else(approval_error)
        }

        pub(crate) fn state(caller: u64, requested: u64) -> Result<EffectState, i64> {
            with_approval_store(|store| store.effect_state(caller, requested))
                .map_err(approval_error)
        }

        pub(crate) fn foreign_probe(caller: u64, requested: u64) -> i64 {
            if caller == 0 || caller != requested { return -1; }
            match with_approval_store(|store| store.load(caller, requested)) {
                Err(error) => approval_error(error),
                Ok(_) => 0,
            }
        }

        pub(crate) fn begin_dispatch(caller: u64, requested: u64) -> Result<DispatchPermit, i64> {
            with_approval_store(|store| store.begin_effect_dispatch(caller, requested))
                .map_err(approval_error)
        }

        pub(crate) fn dispatch<A: EffectAdapter>(caller: u64, requested: u64, adapter: &mut A)
            -> Result<ActionOutcome, i64> {
            with_approval_store(|store| store.dispatch_prepared(caller, requested, adapter))
                .map_err(approval_error)
        }

        pub(crate) fn recovered(caller: u64, requested: u64) -> Result<Option<RecoveredWorkflow>, i64> {
            with_approval_store(|store| store.load_recovered(caller, requested))
                .map_err(approval_error)
        }

        pub(crate) fn complete_after_receipt(
            coordinator: &mut TaskCoordinator,
            task: TaskIdentity,
            sessions: &mut BrowserSessions,
        ) -> Result<(), i64> {
            match with_approval_store(|store| Ok(coordinator.complete_after_receipt(task, sessions, store))) {
                Err(error) => Err(approval_error(error)),
                Ok(Err(error)) => Err(coordinator_error(error)),
                Ok(Ok(())) => Ok(()),
            }
        }

    }

}

#[cfg(all(feature = "ata-journal-test", not(any(feature = "ata-workspace-test",feature="file-workspace-test"))))]
pub fn journal_selftest() {
    if let Err(e) = fixture::run() {
        let _ = writeln!(Serial, "AIOS JOURNAL NO ACK reason={e:?}");
    }
}

#[cfg(feature = "ata-workspace-test")]
pub(crate) use fixture::workspace::{call as workspace_call, mount as workspace_mount};
#[cfg(all(feature = "file-workspace-test", not(feature = "approval-recovery-test")))]
pub(crate) use fixture::files::{call as file_call, mount as file_mount, projected_bytes as file_projected_bytes, ready as file_ready, total_bytes as file_total_bytes};
#[cfg(feature = "approval-recovery-test")]
pub(crate) use fixture::ar5::{file_call, mount as file_mount, projected_bytes as file_projected_bytes, ready as file_ready, total_bytes as file_total_bytes};
#[cfg(feature = "approval-recovery-test")]
pub(crate) use fixture::ar5::{approve_task as approval_approve_task, begin_dispatch as approval_begin_dispatch,
    cancel as approval_cancel, cancel_task as approval_cancel_task,
    complete_after_approval as approval_complete_after_approval,
    complete_after_receipt as approval_complete_after_receipt,
    dispatch as approval_dispatch, foreign_probe as approval_foreign_probe, generation as file_generation,
    prepare as approval_prepare, recovered as approval_recovered, request_approval as approval_request,
    start as approval_start, state as approval_state};
#[cfg(feature = "approval-recovery-test")]
pub(crate) use fixture::ar5::write_if_generation as file_write_if_generation;
