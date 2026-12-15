.intel_syntax noprefix
.section .text
.fill 16,1,0xcc
.global _start
_start:
    cmp qword ptr [rip + data], 0x1234
    jne bad
    cmp qword ptr [rip + zero], 0
    jne bad
    cmp qword ptr [rip + zero_tail], 0
    jne bad
    mov [rip + zero], r14
    mov eax, 6
    int 0x80
    mov eax, 99
    int 0x80
    cmp rax, -38
    jne bad
    mov eax, 1
    xor edi, edi
    mov esi, 1
    int 0x80
    cmp rax, -1
    jne bad
recv:
    pause
    mov eax, 2
    int 0x80
    test rax, rax
    jz recv
    cmp eax, 0x517a
    jne bad
wait_fault:
    pause
    mov eax, 4
    int 0x80
    test rax, rax
    jz wait_fault
    cmp [rip + zero], r14
    jne bad
    xor edi, edi
    jmp finish
bad:
    mov edi, 1
finish:
    mov eax, 5
    int 0x80
    ud2
.section .data
data: .quad 0x1234
.section .bss
.balign 8
zero: .skip 4096
zero_tail: .skip 8
.section .note.GNU-stack,"",@progbits
