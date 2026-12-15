# Task ABI helpers. Workspace and TaskId values are resolved by the kernel.
.equ AIOS_TASK_SUBMIT, 8
.equ AIOS_TASK_EXIT, 9
.equ AIOS_TASK_YIELD, 33
.equ AIOS_TASK_STATUS, 34
.equ AIOS_TASK_FILE, 42
.equ AIOS_TASK_BROWSER_OPEN, 43
.equ AIOS_TASK_BROWSER_COOKIE, 44
.equ AIOS_TASK_WEB_CAPTURE, 45

.macro task_submit child_argument=1
    mov edi, \child_argument
    mov eax, AIOS_TASK_SUBMIT
    int 0x80
.endm

.macro task_yield
    mov eax, AIOS_TASK_YIELD
    int 0x80
.endm

# The identity argument is a register returned by task_submit.
.macro task_status identity_register
    mov rdi, \identity_register
    mov eax, AIOS_TASK_STATUS
    int 0x80
.endm

.macro task_exit status=0
    mov edi, \status
    mov eax, AIOS_TASK_EXIT
    int 0x80
    ud2
.endm

.macro task_child_exit status=0
    mov edi, \status
    mov eax, 10
    int 0x80
    ud2
.endm

.macro task_file_write path, path_bytes, source, source_bytes, expected_generation=1
    mov edi, 18
    lea rsi, [rip + \path]
    mov edx, \path_bytes
    lea r10, [rip + \source]
    mov r8d, \source_bytes
    xor r9d, r9d
    mov eax, AIOS_TASK_FILE
    int 0x80
    # FileStore write returns the workspace manifest generation.
    cmp rax, \expected_generation
    jne task_fail
.endm

.macro task_file_write_dynamic path, path_bytes, source, length_field, expected_generation
    mov edi, 18
    lea rsi, [rip + \path]
    mov edx, \path_bytes
    lea r10, [rip + \source]
    mov r8d, dword ptr [rip + \length_field]
    xor r9d, r9d
    mov eax, AIOS_TASK_FILE
    int 0x80
    cmp rax, \expected_generation
    jne task_fail
.endm

.macro task_browser_open session_id
    mov edi, \session_id
    mov eax, AIOS_TASK_BROWSER_OPEN
    int 0x80
    test rax, rax
    jne task_fail
.endm

.macro task_browser_cookie session_id, origin, origin_bytes, cookie, cookie_bytes
    mov edi, \session_id
    lea rsi, [rip + \origin]
    mov edx, \origin_bytes
    lea r10, [rip + \cookie]
    mov r8d, \cookie_bytes
    mov eax, AIOS_TASK_BROWSER_COOKIE
    int 0x80
    test rax, rax
    jne task_fail
.endm

.macro task_web_capture session_id, url, url_bytes, title, title_bytes, buffers
    mov edi, \session_id
    lea rsi, [rip + \url]
    mov edx, \url_bytes
    lea r8, [rip + \title]
    mov r9d, \title_bytes
    lea r10, [rip + \buffers]
    mov eax, AIOS_TASK_WEB_CAPTURE
    int 0x80
    test rax, rax
    jne task_fail
.endm

.macro task_web_capture_denied session_id, url, url_bytes, title, title_bytes, buffers, expected
    mov edi, \session_id
    lea rsi, [rip + \url]
    mov edx, \url_bytes
    lea r8, [rip + \title]
    mov r9d, \title_bytes
    lea r10, [rip + \buffers]
    mov eax, AIOS_TASK_WEB_CAPTURE
    int 0x80
    cmp rax, \expected
    jne task_fail
.endm

.macro task_file_verify path, path_bytes, expected, expected_bytes
    mov edi, 19
    lea rsi, [rip + \path]
    mov edx, \path_bytes
    lea r10, [rip + task_file_output]
    mov r8d, 512
    xor r9d, r9d
    mov eax, AIOS_TASK_FILE
    int 0x80
    cmp rax, \expected_bytes
    jne task_fail
    lea rsi, [rip + \expected]
    lea rdi, [rip + task_file_output]
    mov ecx, \expected_bytes
    repe cmpsb
    jne task_fail
.endm

.macro task_alpha_echo capability, request, input, output, expected, input_bytes, output_bytes
    package_echo_call \capability, \request, \input, \output, \expected, \input_bytes, \output_bytes
.endm
