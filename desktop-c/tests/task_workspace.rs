use aios::task_workspace::{Error, TaskDirectory, TaskLimits, WorkspaceId, MAX_TASKS};

fn limits() -> TaskLimits {
    TaskLimits::new(4, 128, 2, 3)
}

#[test]
fn supervisor_assigns_unique_task_ids_and_each_task_has_one_workspace() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();

    assert_ne!(a, b);
    assert_eq!(directory.workspace_for(a), Ok(WorkspaceId::from_kernel(11).unwrap()));
    assert_eq!(directory.workspace_for(b), Ok(WorkspaceId::from_kernel(22).unwrap()));
    assert_eq!(directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()), Err(Error::WorkspaceInUse));
}

#[test]
fn rejects_zero_workspace_and_bounds_live_task_capacity() {
    assert_eq!(WorkspaceId::from_kernel(0), Err(Error::InvalidIdentity));
    let mut directory = TaskDirectory::new();
    for workspace in 1..=MAX_TASKS as u64 {
        directory.spawn(WorkspaceId::from_kernel(workspace).unwrap(), limits()).unwrap();
    }
    assert_eq!(directory.spawn(WorkspaceId::from_kernel(99).unwrap(), limits()), Err(Error::Capacity));
}

#[test]
fn quota_failures_are_atomic_and_each_resource_is_independently_bounded() {
    let mut directory = TaskDirectory::new();
    let task = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();

    directory.reserve_frames(task, 3).unwrap();
    assert_eq!(directory.reserve_frames(task, 2), Err(Error::QuotaExceeded));
    assert_eq!(directory.frame_pages(task), Ok(3));
    directory.release_frames(task, 3).unwrap();
    assert_eq!(directory.release_frames(task, 1), Err(Error::InvalidRelease));

    directory.set_file_bytes(task, 120).unwrap();
    assert_eq!(directory.set_file_bytes(task, 129), Err(Error::QuotaExceeded));
    assert_eq!(directory.file_bytes(task), Ok(120));

    directory.open_browser_session(task).unwrap();
    directory.open_browser_session(task).unwrap();
    assert_eq!(directory.open_browser_session(task), Err(Error::QuotaExceeded));
    directory.close_browser_session(task).unwrap();
    assert_eq!(directory.browser_sessions(task), Ok(1));

    for _ in 0..3 { directory.charge_capability_call(task).unwrap(); }
    assert_eq!(directory.charge_capability_call(task), Err(Error::QuotaExceeded));
    assert_eq!(directory.capability_calls(task), Ok(3));
}

#[test]
fn peer_quota_exhaustion_does_not_change_another_workspace() {
    let mut directory = TaskDirectory::new();
    let a = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    let b = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();

    directory.set_file_bytes(a, 128).unwrap();
    assert_eq!(directory.set_file_bytes(a, 129), Err(Error::QuotaExceeded));
    assert_eq!(directory.file_bytes(b), Ok(0));
    directory.set_file_bytes(b, 64).unwrap();
    assert_eq!(directory.file_bytes(a), Ok(128));
    assert_eq!(directory.file_bytes(b), Ok(64));
}

#[test]
fn exit_revokes_identity_and_reuses_capacity_without_reusing_identity() {
    let mut directory = TaskDirectory::new();
    let first = directory.spawn(WorkspaceId::from_kernel(11).unwrap(), limits()).unwrap();
    directory.reserve_frames(first, 4).unwrap();
    directory.open_browser_session(first).unwrap();
    directory.exit(first).unwrap();

    assert_eq!(directory.workspace_for(first), Err(Error::NotFound));
    assert_eq!(directory.frame_pages(first), Err(Error::NotFound));
    let next = directory.spawn(WorkspaceId::from_kernel(22).unwrap(), limits()).unwrap();
    assert_ne!(first, next);
    assert_eq!(directory.frame_pages(next), Ok(0));
    assert_eq!(directory.browser_sessions(next), Ok(0));
}
