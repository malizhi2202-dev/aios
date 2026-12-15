.intel_syntax noprefix
.section .text
.global _start
_start:
    mov r10, rdi
    mov r11, rdx
    xor r9d, r9d
    mov r8, rsi
reverse_loop:
    test r8, r8
    jz reverse_done
    lea rax, [r10 + r8 - 1]
find_scalar_start:
    mov cl, byte ptr [rax]
    and cl, 0xc0
    cmp cl, 0x80
    jne copy_scalar
    cmp rax, r10
    je copy_scalar
    dec rax
    jmp find_scalar_start
copy_scalar:
    mov r12, rax
    sub r12, r10
    mov rcx, r12
copy_scalar_bytes:
    cmp rcx, r8
    jae next_scalar
    mov al, byte ptr [r10 + rcx]
    mov byte ptr [r11 + r9], al
    inc r9
    inc rcx
    jmp copy_scalar_bytes
next_scalar:
    mov r8, r12
    jmp reverse_loop
reverse_done:
    mov rdi, rsi
    mov eax, 32
    int 0x80
    ud2
.section .data
.byte 0x41
.section .bss
.skip 8
.section .note.GNU-stack,"",@progbits
