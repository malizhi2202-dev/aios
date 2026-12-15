.intel_syntax noprefix
.section .text
.ifdef WORKSPACE_TEST
.include "user/workspace-smoke.inc"
.endif
.ifdef FILE_WORKSPACE_TEST
.include "user/file-smoke.inc"
.endif
.ifdef PACKAGE_STORE_TEST
.include "user/package-app-abi.inc"
.include "user/package-installer.inc"
.endif
.ifdef TASK_WORKSPACE_TEST
.include "user/task-sdk.inc"
.include "user/task-workspace-smoke.inc"
.ifdef APPROVAL_RECOVERY_TEST
.include "user/approval-recovery-smoke.inc"
.endif
.endif
.global _start
_start:
.ifdef TASK_WORKSPACE_TEST
.ifdef APPROVAL_RECOVERY_TEST
    cmp r9, 1
    je ar5_resume
    cmp r9, 2
    je ar5_receipt_replay
.endif
    call package_install_all
    call task_workspace_a
    task_exit 0
.ifdef APPROVAL_RECOVERY_TEST
ar5_resume:
    call ar5_resume_workflow
    task_exit 0
ar5_receipt_replay:
    call ar5_replay_receipt
    task_exit 0
.endif
bad:
    jmp task_fail
.else
.ifdef PACKAGE_STORE_TEST
    call package_install_all
.endif
.ifdef WORKSPACE_FAULT_TEST
    mov eax, 13
    int 0x80
    test rax, rax
    jne bad
    mov edi, 11
    mov esi, 0x31
    mov eax, 12
    int 0x80
    cmp rax, -5
    je check_fence
    cmp rax, -1001
    jne bad
check_fence:
    mov edi, 11
    mov eax, 11
    int 0x80
    cmp rax, -1002
    jne bad
.else
.ifdef WORKSPACE_TEST
    cmp r9, 1
    je relaunched
    workspace_verify 11, 22, 0x31, 1
.endif
.endif
.ifdef FILE_WORKSPACE_TEST
.ifdef FILE_FAULT_TEST
    mov eax, 22
    int 0x80
    test rax, rax
    jne bad
    mov edi, 11
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_payload]
    mov r8d, 600
    xor r9d, r9d
    mov eax, 18
    int 0x80
    cmp rax, -5
    je file_fenced
    cmp rax, -1001
    jne bad
file_fenced:
    mov edi, 11
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    mov eax, 19
    int 0x80
    cmp rax, -1002
    jne bad
.else
    cmp r9, 1
    je file_relaunched
    file_verify 11, 22, 0x31, 1
.endif
.endif
    xor r12d, r12d
again:
    xor edi, edi
    test r12d, 3
    setz dil
    mov r13d, edi
    mov eax, 8
    int 0x80
    imul r13d, 14
    cmp eax, r13d
    jne bad
.ifdef PACKAGE_STORE_TEST
    cmp r12d, 1
    jne package_uninstall_done
    call package_uninstall_alpha_and_check
package_uninstall_done:
.endif
 .ifdef WORKSPACE_TEST
.ifndef WORKSPACE_FAULT_TEST
    cmp r12d, 2
    jne check_a
    mov eax, 14
    int 0x80
    jmp bad
check_a:
    # Recheck A after two normal B launches (with mapping retained in kernel).
    cmp r12d, 2
    jne before_inc
    workspace_verify 11, 22, 0x31, 0
before_inc:
.endif
.endif
.ifdef FILE_WORKSPACE_TEST
.ifndef FILE_FAULT_TEST
    cmp r12d, 2
    jne file_before_inc
    mov eax, 14
    int 0x80
    jmp bad
file_before_inc:
.endif
.endif
    inc r12d
    cmp r12d, 128
    jb again
    xor edi, edi
    jmp finish
bad:
    mov edi, 1
finish:
    mov eax, 9
    int 0x80
    ud2
.ifdef WORKSPACE_TEST
.ifndef WORKSPACE_FAULT_TEST
relaunched:
    workspace_verify 11, 22, 0x31, 0
    mov r12d, 3
    mov eax, 16
    int 0x80
    test rax, rax
    jne bad
    workspace_verify 11, 22, 0x31, 0
    jmp again
.endif
.endif
.ifdef FILE_WORKSPACE_TEST
.ifndef FILE_FAULT_TEST
file_relaunched:
    file_verify 11, 22, 0x31, 0
    mov r12d, 3
    mov eax, 16
    int 0x80
    test rax, rax
    jne bad
    file_verify 11, 22, 0x31, 0
    jmp again
.endif
.endif
.endif
.section .data
.quad 0x1234
.ifdef PACKAGE_STORE_TEST
package_app_alpha: .asciz "org.example.alpha"
package_app_beta: .asciz "org.example.beta"
package_cap_alpha: .asciz "alpha.echo.v1"
package_request_alpha:
    .ascii "text.v1"
    .zero 25
    .word 1
    .ascii "text.v1"
    .zero 25
    .word 1
package_input_alpha: .ascii "alpha!"
package_expected_alpha: .ascii "!ahpla"
.endif
.ifdef FILE_WORKSPACE_TEST
file_name: .ascii "/notes/today"
file_other: .ascii "/notes/other"
file_bad_path: .ascii "/../x"
file_payload: .fill 600,1,0x31
.endif
.section .bss
.skip 4104
.ifdef PACKAGE_STORE_TEST
package_buffer: .skip 2048
package_list: .skip 128
package_output_alpha: .skip 32
.endif
.ifdef FILE_WORKSPACE_TEST
file_out: .skip 512
file_list: .skip 264
.endif
.section .note.GNU-stack,"",@progbits
