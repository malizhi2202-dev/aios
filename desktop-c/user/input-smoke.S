.intel_syntax noprefix
.section .text
.global _start
_start:
    lea rdi, [rip + .Lcommands]
    mov esi, 5
    mov eax, 60
    int 0x80
    test rax, rax
    jne .Lfail

    lea rdi, [rip + .Levent]
    mov eax, 61
    int 0x80
    test rax, rax
    jne .Lfail
    cmp byte ptr [rip + .Levent], 1
    jne .Lfail
    cmp byte ptr [rip + .Levent + 1], 'a'
    jne .Lfail
    cmp byte ptr [rip + .Levent + 2], 1
    jne .Lfail
    cmp byte ptr [rip + .Levent + 3], 0
    jne .Lfail
    cmp dword ptr [rip + .Levent + 4], 0x61
    jne .Lfail
    cmp qword ptr [rip + .Levent + 8], 0
    jne .Lfail

    xor edi, edi
    mov eax, 9
    int 0x80
    ud2

.Lfail:
    mov edi, 1
    mov eax, 9
    int 0x80
    ud2

.section .data
.align 8
.Lcommands:
    .long 1, 0, 0, 640, 480, 0x00101820
    .quad 0
    .long 0, 0
    .long 1, 36, 40, 568, 180, 0x004e8ecb
    .quad 0
    .long 0, 0
    .long 1, 40, 44, 560, 172, 0x001f2937
    .quad 0
    .long 0, 0
    .long 1, 40, 44, 560, 36, 0x002b6cb0
    .quad 0
    .long 0, 0
    .long 2, 60, 57, 0, 0, 0x00ffffff
    .quad .Ltitle
    .long .Ltitle_end - .Ltitle, 0
.Ltitle:
    .ascii "AIOS Workbench"
.Ltitle_end:

.align 8
.Levent:
    .zero 16
