use aios::workbench::{authorize_ui_syscall, UiPolicyError};

const UI_CALLS: [u64; 12] = [60, 61, 62, 63, 64, 65, 66, 67, 69, 70, 71, 73];

#[test]
fn designated_workbench_slot_is_the_only_ui_syscall_caller() {
    for syscall in UI_CALLS {
        assert_eq!(authorize_ui_syscall(0, syscall), Ok(()), "syscall {syscall}");
        assert_eq!(
            authorize_ui_syscall(1, syscall),
            Err(UiPolicyError::PermissionDenied),
            "syscall {syscall}"
        );
        assert_eq!(
            authorize_ui_syscall(usize::MAX, syscall),
            Err(UiPolicyError::PermissionDenied),
            "syscall {syscall}"
        );
    }
}

#[test]
fn non_ui_and_task_approval_calls_are_not_misclassified() {
    assert_eq!(authorize_ui_syscall(0, 68), Err(UiPolicyError::NotUiSyscall));
    assert_eq!(authorize_ui_syscall(1, 68), Err(UiPolicyError::NotUiSyscall));
    assert_eq!(authorize_ui_syscall(0, 72), Err(UiPolicyError::NotUiSyscall));
}

