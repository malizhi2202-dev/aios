use aios::ipc::{Channel, Error};
#[test] fn permit_and_fifo_with_backpressure() {
    let mut c = Channel::<2>::new(0,1);
    c.send(0,1,17).unwrap(); c.send(0,1,19).unwrap();
    assert_eq!(c.send(0,1,21),Err(Error::Full));
    assert_eq!(c.recv(1),Ok(Some(17))); assert_eq!(c.recv(1),Ok(Some(19)));
    assert_eq!(c.recv(1),Ok(None)); c.send(0,1,21).unwrap();
    assert_eq!(c.recv(1),Ok(Some(21)));
}
#[test] fn deny_unpermitted_endpoints_and_close_peer() {
    let mut c = Channel::<1>::new(0,1);
    assert_eq!(c.send(1,0,5),Err(Error::Denied));
    assert_eq!(c.send(0,2,5),Err(Error::Denied));
    assert_eq!(c.recv(0),Err(Error::Denied));
    c.send(0,1,1).unwrap(); c.close(1);
    assert_eq!(c.send(0,1,2),Err(Error::Closed));
    assert_eq!(c.recv(1),Err(Error::Closed));
}
