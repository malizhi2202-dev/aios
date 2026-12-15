use aios::{
    browser_sessions::BrowserSessions,
    task_coordinator::{Error, TaskCoordinator, TaskStatus, TaskSummary},
    task_workspace::{TaskLimits, WorkspaceId},
};

fn limits() -> TaskLimits {
    TaskLimits::new(4, 128, 2, 20)
}

#[test]
fn completed_result_is_retained_and_read_by_ui_handle() {
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let owner = WorkspaceId::from_kernel(303).unwrap();
    let task = coordinator.submit_for(owner, limits()).unwrap();
    let mut summaries = [TaskSummary::EMPTY; 1];
    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), 1);
    let handle = summaries[0].ui_handle;

    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    coordinator.retain_result(task, b"done").unwrap();
    coordinator.complete(task, &mut sessions).unwrap();

    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), 1);
    assert_eq!(summaries[0].status, TaskStatus::Completed);
    assert_eq!(summaries[0].result_len, 4);
    let mut result = [0; 4];
    assert_eq!(coordinator.result_for_ui(owner, handle, &mut result), Ok(4));
    assert_eq!(&result, b"done");
}

#[test]
fn result_overflow_and_short_output_do_not_partially_write() {
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let owner = WorkspaceId::from_kernel(404).unwrap();
    let task = coordinator.submit_for(owner, limits()).unwrap();
    let mut summaries = [TaskSummary::EMPTY; 1];
    coordinator.snapshot_for(owner, &mut summaries);
    let handle = summaries[0].ui_handle;
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));

    let too_large = [b'x'; 513];
    assert_eq!(coordinator.retain_result(task, &too_large), Err(Error::ResultTooLarge));
    coordinator.retain_result(task, b"done").unwrap();
    coordinator.complete(task, &mut sessions).unwrap();
    let mut short = [0xaa; 3];
    assert_eq!(coordinator.result_for_ui(owner, handle, &mut short), Err(Error::OutputTooSmall));
    assert_eq!(short, [0xaa; 3]);
}

#[test]
fn foreign_workspace_cannot_read_another_workspaces_result() {
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let owner = WorkspaceId::from_kernel(505).unwrap();
    let foreign = WorkspaceId::from_kernel(606).unwrap();
    let task = coordinator.submit_for(owner, limits()).unwrap();
    let mut summaries = [TaskSummary::EMPTY; 1];
    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), 1);
    let handle = summaries[0].ui_handle;
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    coordinator.retain_result(task, b"private").unwrap();
    coordinator.complete(task, &mut sessions).unwrap();

    let mut result = [0xaa; 16];
    assert_eq!(coordinator.snapshot_for(foreign, &mut summaries), 0);
    assert_eq!(coordinator.result_for_ui(foreign, handle, &mut result), Err(Error::InvalidUiHandle));
    assert_eq!(result, [0xaa; 16]);
}

