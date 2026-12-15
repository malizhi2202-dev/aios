use aios::{
    browser_sessions::BrowserSessions,
    task_coordinator::{Error, TaskCoordinator, TaskStatus},
    task_workspace::{Error as TaskError, TaskLimits, WorkspaceId, MAX_TASKS},
};

#[test]
fn ui_task_handle_raw_decoder_rejects_zero_and_preserves_nonzero_values() {
    use aios::task_coordinator::UiTaskHandle;
    assert_eq!(UiTaskHandle::from_raw(0), None);
    assert_eq!(UiTaskHandle::from_raw(42).unwrap().get(), 42);
}

fn limits() -> TaskLimits { TaskLimits::new(4, 128, 2, 20) }

#[test]
fn concurrent_submissions_make_progress_in_round_robin_order() {
    let mut coordinator = TaskCoordinator::new();
    let a = coordinator.submit(limits()).unwrap();
    let b = coordinator.submit(limits()).unwrap();

    assert_ne!(coordinator.workspace_for(a).unwrap(), coordinator.workspace_for(b).unwrap());
    assert_eq!(coordinator.status(a), Ok(TaskStatus::Runnable));
    assert_eq!(coordinator.status(b), Ok(TaskStatus::Runnable));

    assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
    coordinator.yield_task(a).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(b));
    coordinator.yield_task(b).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
    coordinator.yield_task(a).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(b));
}

#[test]
fn supervisor_can_submit_tasks_into_their_preassigned_workspaces() {
    let mut coordinator = TaskCoordinator::new();
    let workspace_a = WorkspaceId::from_kernel(11).unwrap();
    let workspace_b = WorkspaceId::from_kernel(22).unwrap();
    let a = coordinator.submit_in_workspace(workspace_a, limits()).unwrap();
    let b = coordinator.submit_in_workspace(workspace_b, limits()).unwrap();

    assert_ne!(a, b);
    assert_eq!(coordinator.workspace_for(a), Ok(workspace_a));
    assert_eq!(coordinator.workspace_for(b), Ok(workspace_b));
    assert_eq!(coordinator.submit_in_workspace(workspace_a, limits()), Err(Error::Task(TaskError::WorkspaceInUse)));

    assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
    coordinator.yield_task(a).unwrap();
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(b));
}

#[test]
fn invalid_transitions_and_double_dispatch_are_rejected() {
    let mut coordinator = TaskCoordinator::new();
    let a = coordinator.submit(limits()).unwrap();
    let mut sessions = BrowserSessions::new();
    assert_eq!(coordinator.yield_task(a), Err(Error::InvalidTransition));
    assert_eq!(coordinator.complete(a, &mut sessions), Err(Error::InvalidTransition));
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
    assert_eq!(coordinator.dispatch_next(), Err(Error::AlreadyRunning));
    assert_eq!(coordinator.status(a), Ok(TaskStatus::Running));
}

#[test]
fn capacity_is_bounded_and_cancel_cleans_sessions_before_reuse() {
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let mut tasks = Vec::new();
    for _ in 0..MAX_TASKS { tasks.push(coordinator.submit(limits()).unwrap()); }
    let a = tasks[0];
    let a_workspace = coordinator.workspace_for(a).unwrap();
    sessions.open(coordinator.directory_mut(), a, 41).unwrap();
    assert_eq!(coordinator.submit(limits()), Err(Error::Task(TaskError::Capacity)));

    coordinator.cancel(a, &mut sessions).unwrap();
    assert_eq!(coordinator.status(a), Ok(TaskStatus::Cancelled));
    assert_eq!(sessions.count_for_workspace(a_workspace), 0);
    assert_eq!(coordinator.workspace_for(a), Err(Error::Task(TaskError::NotFound)));

    let next = coordinator.submit(limits()).unwrap();
    assert_ne!(next, a);
    assert_eq!(coordinator.status(next), Ok(TaskStatus::Runnable));
}

#[test]
fn completion_releases_only_that_task_and_preserves_peer_progress() {
    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let a = coordinator.submit(limits()).unwrap();
    let b = coordinator.submit(limits()).unwrap();
    let workspace_b = coordinator.workspace_for(b).unwrap();

    assert_eq!(coordinator.dispatch_next().unwrap(), Some(a));
    coordinator.complete(a, &mut sessions).unwrap();
    assert_eq!(coordinator.status(a), Ok(TaskStatus::Completed));
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(b));
    assert_eq!(coordinator.workspace_for(b), Ok(workspace_b));
}

#[test]
fn snapshot_reports_workspace_status_and_truncates_to_caller_capacity() {
    use aios::task_coordinator::TaskSummary;

    let mut coordinator = TaskCoordinator::new();
    let owner_a = WorkspaceId::from_kernel(101).unwrap();
    let owner_b = WorkspaceId::from_kernel(202).unwrap();
    let a = coordinator.submit_for(owner_a, limits()).unwrap();
    let b = coordinator.submit_for(owner_b, limits()).unwrap();
    let workspace_a = coordinator.workspace_for(a).unwrap();
    let workspace_b = coordinator.workspace_for(b).unwrap();
    let mut summaries = [TaskSummary::EMPTY; 1];

    assert_eq!(coordinator.snapshot_for(owner_a, &mut summaries), 1);
    assert_eq!(summaries[0].workspace, workspace_a);
    assert_eq!(summaries[0].status, TaskStatus::Runnable);
    let handle_a = summaries[0].ui_handle;
    assert_eq!(coordinator.ui_handle_for_task(a), Ok(handle_a));
    let encoded = summaries[0].encode_le();
    assert_eq!(&encoded[0..8], &handle_a.get().to_le_bytes());
    assert_eq!(&encoded[8..16], &workspace_a.get().to_le_bytes());
    assert_eq!(encoded[16], 0);
    assert_eq!(encoded[17], 0);
    assert_eq!(&encoded[18..20], &0u16.to_le_bytes());

    assert_eq!(coordinator.snapshot_for(owner_b, &mut summaries), 1);
    assert_eq!(summaries[0].workspace, workspace_b);
    assert_ne!(handle_a, summaries[0].ui_handle);
    assert_eq!(coordinator.snapshot_for(WorkspaceId::from_kernel(303).unwrap(), &mut summaries), 0);
}

#[test]
fn ui_handles_are_invalidated_when_a_terminal_slot_is_reused() {
    use aios::task_coordinator::TaskSummary;

    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let owner = WorkspaceId::from_kernel(555).unwrap();
    let mut tasks = Vec::new();
    for _ in 0..MAX_TASKS {
        tasks.push(coordinator.submit_for(owner, limits()).unwrap());
    }
    let mut summaries = [TaskSummary::EMPTY; MAX_TASKS];
    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), MAX_TASKS);
    let stale = summaries[0].ui_handle;
    assert_eq!(coordinator.dispatch_next().unwrap(), Some(tasks[0]));
    coordinator.complete(tasks[0], &mut sessions).unwrap();

    let replacement = coordinator.submit_for(owner, limits()).unwrap();
    assert_ne!(replacement, tasks[0]);
    assert_eq!(coordinator.resolve_ui_handle(owner, stale), Err(Error::InvalidUiHandle));
    assert_eq!(
        coordinator.resolve_ui_handle(WorkspaceId::from_kernel(777).unwrap(), summaries[1].ui_handle),
        Err(Error::InvalidUiHandle)
    );
}

#[test]
fn completed_ui_task_keeps_its_workspace_for_owner_bound_export() {
    use aios::task_coordinator::{TaskSummary, UiTaskHandle};

    let mut coordinator = TaskCoordinator::new();
    let mut sessions = BrowserSessions::new();
    let owner = WorkspaceId::from_kernel(606).unwrap();
    let task = coordinator.submit_for(owner, limits()).unwrap();
    let workspace = coordinator.workspace_for(task).unwrap();
    let mut summaries = [TaskSummary::EMPTY; 1];
    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), 1);
    let handle = summaries[0].ui_handle;

    assert_eq!(coordinator.dispatch_next().unwrap(), Some(task));
    coordinator.complete(task, &mut sessions).unwrap();

    assert_eq!(coordinator.workspace_for(task), Ok(workspace));
    assert_eq!(coordinator.completed_workspace_for_ui(owner, handle), Ok(workspace));
    assert_eq!(
        coordinator.completed_workspace_for_ui(WorkspaceId::from_kernel(607).unwrap(), handle),
        Err(Error::InvalidUiHandle)
    );
    assert_eq!(coordinator.completed_workspace_for_ui(owner, UiTaskHandle::from_raw(999).unwrap()), Err(Error::InvalidUiHandle));
}

#[test]
fn snapshot_for_workbench_owner_does_not_list_the_workbench_process_itself() {
    use aios::task_coordinator::TaskSummary;

    let mut coordinator = TaskCoordinator::new();
    let owner = WorkspaceId::from_kernel(909).unwrap();
    let _workbench = coordinator.submit_in_workspace(owner, limits()).unwrap();
    let mut summaries = [TaskSummary::EMPTY; MAX_TASKS];
    assert_eq!(coordinator.snapshot_for(owner, &mut summaries), 0);
}
