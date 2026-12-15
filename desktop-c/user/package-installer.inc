package_install_all:
    push rbx
    push r12
    push r13
    push r14
    push r15
    xor ebx, ebx
    xor r15d, r15d
package_next:
    mov edi, ebx
    mov eax, 29
    int 0x80
    test rax, rax
    jle package_fail
    mov r13, rax
    test ebx, ebx
    jne package_beta
    lea rdi, [rip + package_app_alpha]
    jmp package_begin
package_beta:
    lea rdi, [rip + package_app_beta]
package_begin:
    mov rsi, r13
    mov eax, 23
    int 0x80
    test rax, rax
    jle package_fail
    mov r15, rax
    xor r12d, r12d
package_chunk:
    mov r14, r13
    sub r14, r12
    cmp r14, 2048
    jbe package_chunk_ready
    mov r14d, 2048
package_chunk_ready:
    mov edi, ebx
    mov rsi, r12
    lea rdx, [rip + package_buffer]
    mov r8, r14
    mov eax, 30
    int 0x80
    cmp rax, r14
    jne package_fail
    mov rdi, r15
    mov rsi, r12
    lea rdx, [rip + package_buffer]
    mov r8, r14
    mov eax, 24
    int 0x80
    test rax, rax
    jne package_fail
    add r12, r14
    cmp r12, r13
    jb package_chunk
    mov rdi, r15
    mov eax, 25
    int 0x80
    test rax, rax
    jle package_fail
    xor r15d, r15d
    inc ebx
    cmp ebx, 2
    jb package_next
    lea rdi, [rip + package_list]
    mov esi, 128
    mov eax, 28
    int 0x80
    cmp rax, 2
    jne package_fail
    package_echo_call package_cap_alpha, package_request_alpha, package_input_alpha, package_output_alpha, package_expected_alpha, 6, 6
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
package_uninstall_alpha_and_check:
    lea rdi, [rip + package_app_alpha]
    mov eax, 27
    int 0x80
    test rax, rax
    jne package_fail
    lea rdi, [rip + package_cap_alpha]
    lea rsi, [rip + package_request_alpha]
    lea rdx, [rip + package_input_alpha]
    mov r8d, 6
    lea r9, [rip + package_output_alpha]
    mov r10d, 32
    mov eax, 31
    int 0x80
    cmp rax, -2
    jne package_fail
    ret
package_fail:
    test r15, r15
    jz package_halt
    mov rdi, r15
    mov eax, 26
    int 0x80
package_halt:
    ud2
