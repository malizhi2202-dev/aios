.intel_syntax noprefix
.section .text
.ifdef PACKAGE_STORE_TEST
.include "user/package-app-abi.inc"
.include "user/package-installer.inc"
.endif
.global _start
_start:
.ifdef PACKAGE_STORE_TEST
    call package_install_all
.endif
    lea rdi, [rip + .Lcommands]
    mov esi, 5
    mov eax, 60
    int 0x80
    test rax, rax
    je .Ldraw_ok
    mov edi, 1
    mov eax, 9
    int 0x80
    ud2

.Ldraw_ok:
    lea rdi, [rip + .Ltask_summaries]
    mov esi, 4
    mov eax, 63
    int 0x80
    test rax, rax
    je .Ltasks_ok
    mov edi, 1
    mov eax, 9
    int 0x80
    ud2

.Ltasks_ok:
    lea rdi, [rip + .Lrequest]
    mov esi, 10
    mov eax, 62
    int 0x80
    test rax, rax
    jle .Lfailed
    mov r12, rax

    mov r13d, 256
.Lwait_for_task:
    lea rdi, [rip + .Ltask_summaries]
    mov esi, 4
    mov eax, 63
    int 0x80
    cmp rax, 1
    jne .Lfailed
    cmp qword ptr [rip + .Ltask_summaries], r12
    jne .Lfailed
    cmp qword ptr [rip + .Ltask_summaries + 8], 12
    jne .Lfailed
    cmp byte ptr [rip + .Ltask_summaries + 16], 5
    je .Ltask_complete
    dec r13d
    jz .Lfailed
    mov eax, 33
    int 0x80
    jmp .Lwait_for_task
.Ltask_complete:
    cmp byte ptr [rip + .Ltask_summaries + 16], 5
    jne .Lfailed
    cmp byte ptr [rip + .Ltask_summaries + 17], 0
    jne .Lfailed
    cmp word ptr [rip + .Ltask_summaries + 18], 5
    jne .Lfailed
    mov rdi, r12
    lea rsi, [rip + .Lresult]
    mov edx, 512
    mov eax, 71
    int 0x80
    cmp rax, 5
    jne .Lfailed
    lea rsi, [rip + .Lexpected_result]
    lea rdi, [rip + .Lresult]
    mov ecx, 5
    repe cmpsb
    jne .Lfailed
.ifdef M33_DISPLAY_HOLD
    /* Keep VMware's display device active for host-side console inspection. */
.Lhold:
    pause
    jmp .Lhold
.else
    xor edi, edi
    mov eax, 9
    int 0x80
    ud2
.endif

bad:
    jmp .Lfailed
.Lfailed:
    mov edi, 1
    mov eax, 9
    int 0x80
    ud2

.section .data
.align 8
.Lcommands:
    /* Full-screen slate background. */
    .long 1, 0, 0, 640, 480, 0x00101820
    .quad 0
    .long 0, 0
    /* Blue frame and inset panel. */
    .long 1, 36, 40, 568, 180, 0x004e8ecb
    .quad 0
    .long 0, 0
    .long 1, 40, 44, 560, 172, 0x001f2937
    .quad 0
    .long 0, 0
    .long 1, 40, 44, 560, 36, 0x002b6cb0
    .quad 0
    .long 0, 0
    /* Literal title required by the display acceptance gate. */
    .long 2, 60, 57, 0, 0, 0x00ffffff
    .quad .Ltitle
    .long .Ltitle_end - .Ltitle, 0
.Ltitle:
    .ascii "AIOS Workbench"
.Ltitle_end:
.Lrequest:
    .ascii "echo:hello"
.Lrequest_end:
.Lexpected_result:
    .ascii "olleh"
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

.section .bss
.align 8
.Ltask_summaries:
    .space 80
.Lresult:
    .space 512
.ifdef PACKAGE_STORE_TEST
package_buffer: .skip 2048
package_list: .skip 128
package_output_alpha: .skip 32
.endif
