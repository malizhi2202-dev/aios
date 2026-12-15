.intel_syntax noprefix
.section .text
.global _start
_start:
    lea rsi, [rip + json_output]
    mov rdi, rdx
    mov ecx, 16
    rep movsb
    mov edi, 16
    mov eax, 32
    int 0x80
    ud2
.section .data
.byte 0x42
json_output: .ascii "{\"text\":\"beta?\"}"
.section .bss
.skip 8
.section .note.GNU-stack,"",@progbits
