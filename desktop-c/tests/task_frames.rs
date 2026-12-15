use aios::{memory::{Frames,PAGE},task_frames::{Error,TaskPool}};
fn bootstrap(pages:u64)->Frames<2>{
    let mut f=Frames::new();
    f.add(PAGE,pages).unwrap();
    f
}
#[test]
fn failed_reservation_preserves_bootstrap_allocator(){
    let mut f=bootstrap(3);
    assert!(matches!(TaskPool::<4>::reserve(&mut f),Err(Error::Exhausted)));
    assert!(matches!(TaskPool::<0>::reserve(&mut f),Err(Error::InvalidCount)));
    assert_eq!(f.available(),3);
    assert_eq!(f.take(),Some(PAGE));
}
#[test]
fn allocation_failure_is_atomic_and_leases_never_overlap(){
    let mut f=bootstrap(5);
    let mut p=TaskPool::<4>::reserve(&mut f).unwrap();
    assert_eq!(f.available(),1);
    let a=p.acquire::<3>(3).unwrap();
    assert_eq!(p.available(),1);
    assert_eq!(p.acquire::<3>(2).unwrap_err(),Error::Exhausted);
    assert_eq!(p.acquire::<3>(0).unwrap_err(),Error::InvalidCount);
    assert_eq!(p.acquire::<3>(4).unwrap_err(),Error::InvalidCount);
    let b=p.acquire::<3>(1).unwrap();
    assert!(a.addresses().iter().all(|x| !b.addresses().contains(x)));
    assert_eq!(b.addresses().len(),1);
    assert_eq!(p.available(),0);
    p.release(a).unwrap();p.release(b).unwrap();
    assert_eq!(p.available(),4);
}
#[test]
fn repeated_lifetimes_return_capacity_without_stealing_live_lease(){
    let mut f=bootstrap(16);
    let mut p=TaskPool::<16>::reserve(&mut f).unwrap();
    let live=p.acquire::<8>(6).unwrap();
    let mut prior=None;
    for _ in 0..4096{
        let a=p.acquire::<9>(9).unwrap();
        assert_eq!(a.addresses().len(),9);
        assert!(a.addresses().iter().all(|x| !live.addresses().contains(x)));
        if let Some(v)=prior { assert_eq!(a.addresses()[0],v); }
        prior=Some(a.addresses()[0]);
        p.release(a).unwrap();
        assert_eq!(p.available(),10);
    }
    p.release(live).unwrap();
    assert_eq!(p.available(),16);
}
#[test]
fn wrong_pool_returns_lease_and_keeps_both_pools_intact(){
    let mut f=bootstrap(8);
    let mut a=TaskPool::<4>::reserve(&mut f).unwrap();
    let mut b=TaskPool::<4>::reserve(&mut f).unwrap();
    let leased=a.acquire::<2>(2).unwrap();
    let (err,leased)=b.release(leased).unwrap_err();
    assert_eq!(err,Error::WrongPool);
    assert_eq!(a.available(),2);
    assert_eq!(b.available(),4);
    a.release(leased).unwrap();
    assert_eq!(a.available(),4);
}
