use aios::{block::{BlockRead, BlockWrite, Error as DeviceError, SECTOR}, journal::{Error, Journal, PAYLOAD}};
type Sector = [u8; SECTOR];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault { None, Write, FlushLost, FlushPersisted, FlushTorn(usize), Read(u64) }
struct Disk { durable: [Sector; 6], cache: Option<(u64, Sector)>, writes: Vec<u64>, flushes: usize, fault: Fault }
impl Disk {
    fn new() -> Self {
        let mut durable = [[0xa5; SECTOR]; 6];
        durable[2..4].fill([0; SECTOR]);
        Self { durable, cache: None, writes: vec![], flushes: 0, fault: Fault::None }
    }
    fn reboot(&mut self) { self.cache = None; self.fault = Fault::None; }
}
impl BlockRead for Disk {
    fn sectors(&self) -> u64 { 6 }
    fn read_sector(&mut self, lba: u64, out: &mut Sector) -> Result<(), DeviceError> {
        if self.fault == Fault::Read(lba) { return Err(DeviceError::Device); }
        *out = self.cache.filter(|(k, _)| *k == lba).map(|(_, v)| v)
            .unwrap_or(self.durable[lba as usize]);
        Ok(())
    }
}
impl BlockWrite for Disk {
    fn write_sector(&mut self, lba: u64, data: &Sector) -> Result<(), DeviceError> {
        self.writes.push(lba);
        if self.fault == Fault::Write { return Err(DeviceError::Device); }
        self.cache = Some((lba, *data));
        Ok(())
    }
    fn flush(&mut self) -> Result<(), DeviceError> {
        self.flushes += 1;
        let (lba, data) = self.cache.take().expect("flush after write");
        match self.fault {
            Fault::FlushLost => return Err(DeviceError::Timeout),
            Fault::FlushTorn(n) => {
                self.durable[lba as usize][..n].copy_from_slice(&data[..n]);
                return Err(DeviceError::Timeout);
            }
            _ => self.durable[lba as usize] = data,
        }
        if self.fault == Fault::FlushPersisted { Err(DeviceError::Timeout) } else { Ok(()) }
    }
}
fn open(d: &mut Disk) -> Journal<'_, Disk> { Journal::new(d, 2).unwrap() }
fn data(v: u8) -> [u8; PAYLOAD] { [v; PAYLOAD] }
#[test]
fn alternates_two_sectors_and_recovers_latest_after_restart() {
    let mut d = Disk::new();
    assert!(open(&mut d).recover().unwrap().is_none());
    for n in 1..=9 {
        assert_eq!(open(&mut d).commit(&data(n)).unwrap(), u64::from(n));
        d.reboot();
        let recovered = open(&mut d).recover().unwrap().unwrap();
        assert_eq!((recovered.sequence, recovered.payload), (u64::from(n), data(n)));
    }
    assert_eq!(d.writes, [2, 3, 2, 3, 2, 3, 2, 3, 2]);
    assert_eq!(d.flushes, 9);
    assert_eq!(&d.durable[..2], &[[0xa5; SECTOR]; 2]);
    assert_eq!(&d.durable[4..], &[[0xa5; SECTOR]; 2]);
}
#[test]
fn write_error_does_not_flush_or_report_success() {
    let mut d = Disk::new();
    open(&mut d).commit(&data(1)).unwrap();
    d.fault = Fault::Write;
    assert_eq!(open(&mut d).commit(&data(2)), Err(Error::Io(DeviceError::Device)));
    assert_eq!(d.flushes, 1);
    d.reboot();
    assert_eq!(open(&mut d).recover().unwrap().unwrap().payload, data(1));
}
#[test]
fn acknowledged_write_with_failed_flush_never_reports_success() {
    for (fault, expected) in [(Fault::FlushLost, 1), (Fault::FlushPersisted, 2)] {
        let mut d = Disk::new();
        open(&mut d).commit(&data(1)).unwrap();
        d.fault = fault;
        assert_eq!(open(&mut d).commit(&data(2)), Err(Error::Uncertain(DeviceError::Timeout)));
        assert_eq!(d.writes, [2, 3]);
        assert_eq!(d.flushes, 2);
        d.reboot();
        assert_eq!(open(&mut d).recover().unwrap().unwrap().payload, data(expected));
    }
}
#[test]
fn all_nonempty_partial_prefix_writes_keep_the_last_complete_record() {
    for n in 1..SECTOR {
        let mut d = Disk::new();
        open(&mut d).commit(&data(1)).unwrap();
        open(&mut d).commit(&data(2)).unwrap();
        d.fault = Fault::FlushTorn(n);
        assert_eq!(open(&mut d).commit(&data(3)), Err(Error::Uncertain(DeviceError::Timeout)));
        d.reboot();
        assert_eq!(open(&mut d).recover().unwrap().unwrap().payload, data(2), "prefix {n}");
    }
}
#[test]
fn rejected_regions_and_unreadable_state_do_not_write() {
    let mut d = Disk::new();
    for start in [5, 6, u64::MAX - 1, u64::MAX] {
        assert!(matches!(Journal::new(&mut d, start), Err(Error::Io(DeviceError::Bounds))));
    }
    d.fault = Fault::Read(3);
    assert_eq!(open(&mut d).commit(&data(1)), Err(Error::Io(DeviceError::Device)));
    assert!(d.writes.is_empty());
    assert_eq!(d.flushes, 0);
}
#[test]
fn damaged_latest_record_falls_back_but_unknown_media_is_never_formatted() {
    let mut d = Disk::new();
    open(&mut d).commit(&data(1)).unwrap();
    open(&mut d).commit(&data(2)).unwrap();
    d.durable[3][20] ^= 1;
    assert_eq!(open(&mut d).recover().unwrap().unwrap().payload, data(1));
    d.durable[2][20] ^= 1;
    assert!(matches!(open(&mut d).recover(), Err(Error::Corrupt)));
    let bytes = d.durable;
    assert_eq!(open(&mut d).commit(&data(3)), Err(Error::Corrupt));
    assert_eq!(d.durable, bytes);
    assert_eq!(d.writes.len(), 2);
}
#[test]
fn undecidable_write_fences_the_handle_until_device_reinitialization() {
    let mut d = Disk::new();
    d.fault = Fault::FlushLost;
    let mut j = open(&mut d);
    assert_eq!(j.commit(&data(1)), Err(Error::Uncertain(DeviceError::Timeout)));
    assert_eq!(j.commit(&data(2)), Err(Error::NeedsReset));
    assert!(matches!(j.recover(), Err(Error::NeedsReset)));
    assert_eq!(d.writes, [2]);
}
