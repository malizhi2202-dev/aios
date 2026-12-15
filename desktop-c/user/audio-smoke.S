.intel_syntax noprefix
.section .text
.global _start
_start:
    /* Non-Workbench slot is always denied, even before device lookup. */
    /* Slot 0 checks pointer rejection before touching HDA. */
    xor edi, edi
    mov eax, 67
    int 0x80
    cmp rax, -14
    jne .Lfail

    lea rdi, [rip + .Lrate]
    mov eax, 67
    int 0x80
    cmp rax, -19
    je .Lno_device
    test rax, rax
    jle .Lfail
    mov r12, rax
    cmp dword ptr [rip + .Lrate], 16000
    je .Lrate_ok
    cmp dword ptr [rip + .Lrate], 48000
    jne .Lfail
.Lrate_ok:

    mov rdi, r12
    inc rdi
    lea rsi, [rip + .Lpcm]
    mov edx, 4096
    mov eax, 69
    int 0x80
    cmp rax, -19
    jne .Lfail

    mov rdi, r12
    xor esi, esi
    mov edx, 4096
    mov eax, 69
    int 0x80
    cmp rax, -14
    jne .Lfail

    mov rdi, r12
    lea rsi, [rip + .Lpcm]
    mov edx, 4097
    mov eax, 69
    int 0x80
    cmp rax, -22
    jne .Lfail

    mov rdi, r12
    movabs rsi, 0x80001ffffe
    mov edx, 4
    mov eax, 69
    int 0x80
    cmp rax, -14
    jne .Lfail

    mov r13d, 10000
.Lpoll:
    mov rdi, r12
    lea rsi, [rip + .Lpcm]
    mov edx, 4096
    mov eax, 69
    int 0x80
    test rax, rax
    js .Lfail
    test rax, rax
    jnz .Lread_ok
    pause
    dec r13d
    jnz .Lpoll
    jmp .Lfail

.Lread_ok:
    test al, 1
    jnz .Lfail
    mov r14d, 50
.Lwait_overrun:
    mov r13d, 2000000
.Ldelay:
    pause
    dec r13d
    jnz .Ldelay
    mov rdi, r12
    lea rsi, [rip + .Lpcm]
    mov edx, 2
    mov eax, 69
    int 0x80
    cmp rax, -75
    je .Loverrun_ok
    test rax, rax
    js .Lfail
    dec r14d
    jnz .Lwait_overrun
    jmp .Lfail
.Loverrun_ok:
    mov rdi, r12
    mov eax, 70
    int 0x80
    test rax, rax
    jne .Lfail
    mov rdi, r12
    mov eax, 70
    int 0x80
    cmp rax, -19
    jne .Lfail
    jmp .Lpass

.Lno_device:
    /* No sound card must preserve the UI caller and return a stable errno. */
    cmp dword ptr [rip + .Lrate], 0
    jne .Lfail
.Lpass:
    xor edi, edi
    mov eax, 9
    int 0x80
    ud2
.Lfail:
    mov edi, 1
    mov eax, 9
    int 0x80
    ud2

.section .bss
.align 8
.Lrate:
    .zero 8
.align 128
.Lpcm:
    .zero 4096
