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
.endif
.ifdef TASK_WORKSPACE_TEST
.include "user/task-sdk.inc"
.include "user/task-worker-smoke.inc"
.endif
.global _start
_start:
.ifdef M33_WORKBENCH
    jmp .Lm33_workbench_worker
.endif
.ifdef TASK_WORKSPACE_TEST
    call task_workspace_b
    task_child_exit 0
bad:
    jmp task_fail
.else
    cmp qword ptr [rip + scratch], 0
    jne bad
    cmp qword ptr [rip + tail], 0
    jne bad
    mov qword ptr [rip + scratch], 0x1212
    mov qword ptr [rip + tail], 0x3434
    // Prove that child cannot invoke the parent's spawn syscall.
    mov r8d, edi
    mov eax, 8
    xor edi, edi
    int 0x80
    cmp rax, -1
    jne bad
    test r8d, r8d
    jz good
    // Deliberate access to a supervisor-only address in this owned test guest.
    mov eax, 0x100000
    mov rax, [rax]
    jmp bad
good:
.ifdef PACKAGE_STORE_TEST
    test r9, r9
    jne package_child_done
    package_echo_call package_cap_beta, package_request_beta, package_input_beta, package_output_beta, package_expected_beta, 5, 16
    lea rdi, [rip + package_cap_alpha]
    lea rsi, [rip + package_request_alpha]
    lea rdx, [rip + package_input_alpha]
    mov r8d, 6
    lea r9, [rip + package_output_alpha]
    mov r10d, 32
    mov eax, 31
    int 0x80
    cmp rax, -13
    jne bad
package_child_done:
.endif
.ifdef WORKSPACE_FAULT_TEST
    cmp r9, 1
    jne ws_done
    mov edi, 11
    mov eax, 11
    int 0x80
    cmp rax, -1
    jne bad
    mov edi, 22
    mov esi, 0x72
    mov eax, 12
    int 0x80
    cmp rax, -1002
    jne bad
ws_done:
.else
.ifdef WORKSPACE_TEST
    # r9 is a kernel-supplied test phase; normal instance 1 may initialize,
    # instance 2 must recover through the same interface without any write.
    cmp r9, 1
    jne ws_later
    workspace_verify 22, 11, 0x72, 1
    jmp ws_done
ws_later:
    cmp r9, 2
    jne ws_done
ws_wait_for_a:
    mov eax, 17
    int 0x80
    test rax, rax
    jz ws_wait_for_a
    cmp rax, 1
    jne bad
    workspace_verify 22, 11, 0x72, 0
ws_done:
.endif
.endif
.ifdef FILE_WORKSPACE_TEST
.ifdef FILE_FAULT_TEST
    cmp r9, 1
    jne file_done
    mov edi, 11
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    xor r9d, r9d
    mov eax, 19
    int 0x80
    cmp rax, -1
    jne bad
    mov edi, 22
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_payload]
    mov r8d, 600
    mov eax, 18
    int 0x80
    cmp rax, -1002
    jne bad
file_done:
.else
    cmp r9, 1
    jne file_later
    file_verify 22, 11, 0x72, 1
    jmp file_done
file_later:
    cmp r9, 2
    jne file_done
file_wait_for_a:
    mov eax, 17
    int 0x80
    test rax, rax
    jz file_wait_for_a
    cmp rax, 1
    jne bad
    file_verify 22, 11, 0x72, 0
file_done:
.endif
.endif
    xor edi, edi
    jmp finish
bad:
    mov edi, 1
finish:
    mov eax, 10
    int 0x80
    ud2
.section .data
.quad 0x1234
.ifdef PACKAGE_STORE_TEST
package_cap_beta: .asciz "beta.echo.v1"
package_request_beta:
    .ascii "text.v1"
    .zero 25
    .word 1
    .ascii "json.v1"
    .zero 25
    .word 1
package_input_beta: .ascii "beta?"
package_expected_beta: .ascii "{\"text\":\"beta?\"}"
package_cap_alpha: .asciz "alpha.echo.v1"
package_request_alpha:
    .ascii "text.v1"
    .zero 25
    .word 1
    .ascii "text.v1"
    .zero 25
    .word 1
package_input_alpha: .ascii "alpha!"
.endif
.ifdef FILE_WORKSPACE_TEST
file_name: .ascii "/notes/today"
file_other: .ascii "/notes/other"
file_bad_path: .ascii "/../x"
file_payload: .fill 600,1,0x72
.endif
.section .bss
scratch: .skip 4096
tail: .skip 8
.ifdef PACKAGE_STORE_TEST
package_output_beta: .skip 32
package_output_alpha: .skip 32
.endif
.ifdef FILE_WORKSPACE_TEST
file_out: .skip 512
file_list: .skip 264
.endif
.endif
.ifdef M33_WORKBENCH
.section .text
.Lm33_workbench_worker:
    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    mov rbx, rcx
    test r8, r8
    jz .Lm33_workbench_no_approval
    xor edi, edi
    xor esi, esi
    xor edx, edx
    xor ecx, ecx
    xor r8d, r8d
    xor r9d, r9d
    mov eax, 68
    int 0x80
    test rax, rax
    js .Lm33_workbench_worker_failed
.Lm33_workbench_no_approval:
    // A ring-3 task must not approve a task through the workbench syscall.
    // Probe with a real opaque handle from a different caller slot.
    mov edi, 2
    mov eax, 64
    int 0x80
    cmp rax, -13
    jne .Lm33_workbench_worker_failed
    cmp r13, 2048
    ja .Lm33_workbench_worker_failed
    test rbx, rbx
    jz .Lm33_workbench_worker_failed
    lea rdi, [rip + .Lm33_capability]
    lea rsi, [rip + .Lm33_request]
    mov rdx, r12
    mov r8, r13
    mov r9, r14
    mov r10, rbx
    mov eax, 31
    int 0x80
    test rax, rax
    js .Lm33_workbench_worker_failed
    cmp rax, rbx
    ja .Lm33_workbench_worker_failed
    mov rsi, rax
    xor edi, edi
    mov eax, 9
    int 0x80
    ud2
.Lm33_workbench_worker_failed:
    mov edi, 1
    xor esi, esi
    mov eax, 9
    int 0x80
    ud2

.section .data
.Lm33_capability:
    .asciz "alpha.echo.v1"
.Lm33_request:
    .ascii "text.v1"
    .byte 0
    .zero 24
    .word 1
    .ascii "text.v1"
    .byte 0
    .zero 24
    .word 1
.endif
.section .note.GNU-stack,"",@progbits
