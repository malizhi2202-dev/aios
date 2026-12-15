use aios::{block::{BlockRead, BlockWrite, Error as Io, SECTOR}, journal::{Error as J, PAYLOAD}, workspace_store::{Error, Region, Store}};

struct Mem { sectors: [[u8; SECTOR]; 8], reads: usize, writes: usize, flushes: usize, write_error: bool, flush_error: bool }
impl Default for Mem {
    fn default() -> Self { Self { sectors:[[0;SECTOR];8], reads:0, writes:0, flushes:0, write_error:false, flush_error:false } }
}
impl BlockRead for Mem {
    fn sectors(&self) -> u64 { 8 }
    fn read_sector(&mut self,lba:u64,out:&mut [u8;SECTOR])->Result<(),Io>{
        self.reads+=1; *out=self.sectors[lba as usize]; Ok(())
    }
}
impl BlockWrite for Mem {
    fn write_sector(&mut self,lba:u64,bytes:&[u8;SECTOR])->Result<(),Io>{
        self.writes+=1; if self.write_error { return Err(Io::Device); }
        self.sectors[lba as usize]=*bytes; Ok(())
    }
    fn flush(&mut self)->Result<(),Io>{
        self.flushes+=1; if self.flush_error { Err(Io::Timeout) } else { Ok(()) }
    }
}
const MAP: [Region;2] = [Region {owner:11, first:2}, Region {owner:22, first:4}];
#[test]
fn disjoint_workspaces_keep_separate_values_and_sequences() {
    let mut d=Mem::default();
    for i in 1..=50u8 {
        let mut s=Store::new(&mut d, &MAP).unwrap();
        assert_eq!(s.commit(11,11,&[i;PAYLOAD]), Ok(i.into()));
        assert_eq!(s.commit(22,22,&[255-i;PAYLOAD]), Ok(i.into()));
        assert_eq!(s.read(11,11).unwrap().unwrap().payload,[i;PAYLOAD]);
        assert_eq!(s.read(22,22).unwrap().unwrap().payload,[255-i;PAYLOAD]);
    }
    for i in [0,1,6,7] { assert_eq!(d.sectors[i],[0;SECTOR]); }
}
#[test]
fn forbidden_requests_do_not_probe_or_modify_the_disk() {
    let mut d=Mem::default();
    let mut s=Store::new(&mut d, &MAP).unwrap();
    for (caller,target) in [(11,22),(22,11),(33,33),(11,33),(0,0)] {
        assert!(matches!(s.read(caller,target),Err(Error::Denied)));
        assert_eq!(s.commit(caller,target,&[7;PAYLOAD]),Err(Error::Denied));
    }
    assert_eq!((d.reads,d.writes,d.flushes),(0,0,0));
}
#[test]
fn overlapping_duplicate_or_overflow_layout_rejected_before_io() {
    let mut d=Mem::default();
    for second in [Region{owner:22,first:3},Region{owner:11,first:6},Region{owner:22,first:7},
                   Region{owner:22,first:u64::MAX},Region{owner:0,first:6}] {
        assert!(matches!(Store::new(&mut d, &[MAP[0],second]),Err(Error::Layout)));
    }
    assert_eq!((d.reads,d.writes,d.flushes),(0,0,0));
}
#[test]
fn corrupt_workspace_does_not_change_or_block_other_workspace() {
    let mut d=Mem::default();
    d.sectors[2]=[3;SECTOR];
    let mut s=Store::new(&mut d, &MAP).unwrap();
    assert_eq!(s.commit(11,11,&[9;PAYLOAD]),Err(Error::Journal(J::Corrupt)));
    assert_eq!(s.commit(22,22,&[8;PAYLOAD]),Ok(1));
    assert_eq!(d.sectors[2],[3;SECTOR]);
    assert_eq!(d.writes,1);
}
#[test]
fn lost_device_guarantee_fences_shared_device_not_only_current_workspace() {
    for flush in [false,true] {
        let mut d=Mem{write_error:!flush,flush_error:flush,..Default::default()};
        let mut s=Store::new(&mut d, &MAP).unwrap();
        assert_eq!(s.commit(11,11,&[9;PAYLOAD]), Err(Error::Journal(
            if flush {J::Uncertain(Io::Timeout)} else {J::Io(Io::Device)})));
        assert_eq!(s.commit(22,22,&[8;PAYLOAD]),Err(Error::NeedsReset));
        assert!(matches!(s.read(11,11),Err(Error::NeedsReset)));
        assert_eq!(d.writes,1);
    }
}
