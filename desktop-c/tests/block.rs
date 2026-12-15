use aios::block::{BlockRead, Error, SECTOR, View};

struct Device { sectors:u64, reads:Vec<u64>, fail:Option<Error> }
impl BlockRead for Device {
    fn sectors(&self)->u64 { self.sectors }
    fn read_sector(&mut self,lba:u64,out:&mut [u8;SECTOR])->Result<(),Error>{
        self.reads.push(lba);
        out.fill(lba as u8);
        self.fail.map_or(Ok(()),Err)
    }
}
fn dev(sectors:u64)->Device{ Device{sectors,reads:vec![],fail:None} }
#[test]
fn maps_first_and_last_relative_sectors(){
    let mut dev=dev(100);
    let mut v=View::new(&mut dev,35,7).unwrap();
    assert_eq!(v.sectors(),7);
    let mut s=[0;SECTOR];
    v.read_sector(0,&mut s).unwrap(); assert_eq!(s,[35;SECTOR]);
    v.read_sector(6,&mut s).unwrap(); assert_eq!(s,[41;SECTOR]);
    assert_eq!(dev.reads,vec![35,41]);
}
#[test]
fn refuses_empty_overflowing_and_outside_views_before_io(){
    let mut dev=dev(u64::MAX);
    for (base,count) in [(0,0),(u64::MAX,1),(u64::MAX-3,4)] {
        assert!(matches!(View::new(&mut dev,base,count),Err(Error::Bounds)));
    }
    let _=View::new(&mut dev,u64::MAX-3,3).unwrap();
    assert!(dev.reads.is_empty());
}
#[test]
fn refuses_read_overrun_without_driver_call_or_buffer_change(){
    let mut dev=dev(32);
    let mut v=View::new(&mut dev,1,3).unwrap();
    let mut out=[42;SECTOR];
    for addr in [3,31,u64::MAX] { assert_eq!(v.read_sector(addr,&mut out),Err(Error::Bounds)); }
    assert_eq!(out,[42;SECTOR]); assert!(dev.reads.is_empty());
}
#[test]
fn failed_device_reads_do_not_publish_partial_data(){
    for error in [Error::Device,Error::Timeout,Error::Unsupported] {
        let mut dev=dev(32);dev.fail=Some(error);
        let mut v=View::new(&mut dev,8,2).unwrap();
        let mut out=[42;SECTOR];
        assert_eq!(v.read_sector(1,&mut out),Err(error));
        assert_eq!(out,[42;SECTOR]); assert_eq!(dev.reads,vec![9]);
    }
}
#[test]
fn nested_views_cannot_expand_parent_authority(){
    let mut dev=dev(32);
    let mut a=View::new(&mut dev,3,8).unwrap();
    assert!(matches!(View::new(&mut a,5,4),Err(Error::Bounds)));
    let mut b=View::new(&mut a,6,2).unwrap();
    let mut out=[0;SECTOR]; b.read_sector(1,&mut out).unwrap();
    assert_eq!(b.read_sector(2,&mut out),Err(Error::Bounds));
    assert_eq!(dev.reads,vec![10]);
}
