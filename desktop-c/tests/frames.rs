use aios::memory::{Error, Frames, PAGE};

#[test]
fn ordered_disjoint_regions_and_exhaustion() {
    let mut f = Frames::<4>::new();
    f.add(8 * PAGE, 2).unwrap();
    f.add(2 * PAGE, 1).unwrap();
    assert_eq!(f.available(), 3);
    assert_eq!(f.take(), Some(2 * PAGE));
    assert_eq!(f.take(), Some(8 * PAGE));
    assert_eq!(f.take(), Some(9 * PAGE));
    assert_eq!(f.take(), None);
    assert_eq!(f.available(), 0);
}

#[test]
fn reject_overlap_even_after_allocation() {
    let mut f = Frames::<3>::new();
    f.add(PAGE, 2).unwrap();
    assert_eq!(f.take(), Some(PAGE));
    assert_eq!(f.add(PAGE, 1), Err(Error::Overlap));
    assert_eq!(f.add(2 * PAGE, 2), Err(Error::Overlap));
    f.add(3 * PAGE, 1).unwrap();
    assert_eq!(f.available(), 2);
}

#[test]
fn never_allocate_zero_frame() {
    let mut f = Frames::<2>::new();
    f.add(0, 2).unwrap();
    assert_eq!(f.take(), Some(PAGE));
    assert_eq!(f.take(), None);
}

#[test]
fn invalid_ranges_do_not_mutate_state() {
    let mut f = Frames::<1>::new();
    assert_eq!(f.add(5, 1), Err(Error::Unaligned));
    assert_eq!(f.add(PAGE, u64::MAX), Err(Error::Overflow));
    assert_eq!(f.add(u64::MAX - (PAGE - 1), 1), Err(Error::Overflow));
    f.add(PAGE, 1).unwrap();
    assert_eq!(f.add(3 * PAGE, 1), Err(Error::Full));
    assert_eq!(f.available(), 1);
}

#[test]
fn zero_length_and_reverse_insertion() {
    let mut f = Frames::<2>::new();
    f.add(PAGE, 0).unwrap();
    f.add(3 * PAGE, 2).unwrap();
    f.add(PAGE, 2).unwrap();
    for i in 1..=4 { assert_eq!(f.take(), Some(i * PAGE)); }
    assert_eq!(f.take(), None);
}
