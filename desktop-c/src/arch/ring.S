.text
.global aios_reload
aios_reload:
    push 8
    lea rax, [rip + .Lreload]
    push rax
    retfq
.Lreload:
    mov ax, 0x10
    mov ss, ax
    mov ds, ax
    mov es, ax
    mov ax, 0x28
    ltr ax
    ret

.global aios_first
aios_first:
    mov rbx, rcx
    sub rsp, 40
    call aios_fpu_active_ptr
    cmp qword ptr [rip + AIOS_USE_XSAVE], 0
    jz .Lfirst_fxrstor
    mov rcx, rax
    mov eax, dword ptr [rip + AIOS_USE_XSAVE]
    xor edx, edx
    xrstor [rcx]
    jmp .Lfirst_done
.Lfirst_fxrstor:
    fxrstor [rax]
.Lfirst_done:
    mov rsp, rbx
    jmp .Lrestore
.global aios_irq_timer
aios_irq_timer:
    push 0
    push 0x40
    jmp .Ltrap
.global aios_irq_mouse
aios_irq_mouse:
    push 0
    push 0x2c
    jmp .Ltrap
.global aios_irq_keyboard
aios_irq_keyboard:
    push 0
    push 0x21
    jmp .Ltrap
.global aios_irq_sys
aios_irq_sys:
    push 0
    push 0x80
    jmp .Ltrap
.global aios_irq_pf
aios_irq_pf:
    push 14
    jmp .Ltrap
.global aios_irq_gp
aios_irq_gp:
    push 13
    jmp .Ltrap
.global aios_irq_other
aios_irq_other:
    push 0
    push 255
    jmp .Ltrap
.global aios_irq_spur
aios_irq_spur:
    iretq
.global aios_input_idle_entry
aios_input_idle_entry:
    sti
.Linput_idle:
    hlt
    jmp .Linput_idle
.Ltrap:
    cld
    push rax
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push rbp
    push r8
    push r9
    push r10
    push r11
    push r12
    push r13
    push r14
    push r15
    mov rbx, rsp
    and rsp, -16
    sub rsp, 32
    cmp qword ptr [rbx + 120], 0x80
    jne .Ltrap_normal
    mov rax, [rbx + 112]
    cmp rax, 75
    je .Lsmp_fast
    cmp rax, 76
    jne .Ltrap_normal
.Lsmp_fast:
    mov rcx, rbx
    call aios_dispatch
    mov rsp, rax
    jmp .Lrestore
.Ltrap_normal:
    mov rax, [rbx + 144]
    test al, 3
    jz .Lfpu_save_done
    call aios_fpu_active_ptr
    cmp qword ptr [rip + AIOS_USE_XSAVE], 0
    jz .Ltrap_fxsave
    mov rcx, rax
    mov eax, dword ptr [rip + AIOS_USE_XSAVE]
    xor edx, edx
    xsave [rcx]
    jmp .Lfpu_save_done
.Ltrap_fxsave:
    fxsave [rax]
.Lfpu_save_done:
    mov rcx, rbx
    call aios_dispatch
    mov rbx, rax
    call aios_fpu_active_ptr
    cmp qword ptr [rip + AIOS_USE_XSAVE], 0
    jz .Ltrap_fxrstor
    mov rcx, rax
    mov eax, dword ptr [rip + AIOS_USE_XSAVE]
    xor edx, edx
    xrstor [rcx]
    jmp .Ltrap_fpu_done
.Ltrap_fxrstor:
    fxrstor [rax]
.Ltrap_fpu_done:
    mov rsp, rbx
.Lrestore:
    pop r15
    pop r14
    pop r13
    pop r12
    pop r11
    pop r10
    pop r9
    pop r8
    pop rbp
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    pop rax
    add rsp, 16
    iretq

.global aios_user_start
aios_user_start:
    mov r10, 0x8000001000
    mov [r10], r14
    /* Unknown system call is confined to the syscall ABI. */
    mov eax, 99
    int 0x80
    cmp rax, -38
    jne .Lbad
    test r15, r15
    jnz .Lreceiver
    mov eax, 1
    mov edi, 1
    mov esi, 0x517a
    int 0x80
    test rax, rax
    jne .Lbad
.Lsender_wait:
    pause
    mov eax, 3
    int 0x80
    cmp rax, 2
    jb .Lsender_wait
    cmp [r10], r14
    jne .Lbad
    /* These instructions are deliberately illegal inside our own test guest. */
.global aios_user_port
aios_user_port:
    out 0x80, al
    jmp .Lbad
.global aios_user_after_port
aios_user_after_port:
    mov rax, 0x8000000000
.global aios_user_write_text
aios_user_write_text:
    mov byte ptr [rax], 0
    jmp .Lbad
.global aios_user_after_write
aios_user_after_write:
    mov byte ptr [r10+16], 0xc3
    lea rax, [r10+16]
    call rax
    jmp .Lbad
.global aios_user_after_nx
aios_user_after_nx:
    /* This virtual address is mapped supervisor-only by the guest kernel. */
    mov eax, 0x100000
    mov rax, [rax]
    jmp .Lbad
.Lreceiver:
    mov eax, 1
    xor edi, edi
    mov esi, 1
    int 0x80
    cmp rax, -1
    jne .Lbad
.Lreceiver_wait:
    pause
    mov eax, 2
    int 0x80
    test rax, rax
    jz .Lreceiver_wait
    cmp eax, 0x517a
    jne .Lbad
.Lfault_wait:
    pause
    mov eax, 4
    int 0x80
    test rax, rax
    jz .Lfault_wait
    cmp [r10], r14
    jne .Lbad
    xor edi, edi
    mov eax, 5
    int 0x80
.Lbad:
    mov edi, 1
    mov eax, 5
    int 0x80
    ud2
.global aios_user_end
aios_user_end:
