task_workspace_a:
    task_alpha_echo task_cap_a, task_request_a, task_input_a, task_output_a, task_expected_a, 6, 6
    task_browser_open 1
    task_browser_open 2
    task_browser_cookie 1, task_web_origin_a, 20, task_cookie_a, 6
    task_web_capture 1, task_web_url_a, 26, task_title_a, 6, task_web_buffers_a
    task_file_write_dynamic task_csv_path_a, 11, task_csv_output_a, task_csv_bytes_a, 1
    task_file_write_dynamic task_document_path_a, 11, task_document_output_a, task_document_bytes_a, 2
    task_file_verify task_csv_path_a, 11, task_csv_expected_a, 19
    task_file_verify task_document_path_a, 11, task_document_expected_a, 55

    task_submit 1
    test rax, rax
    jle task_fail
    mov r12, rax
.ifdef APPROVAL_RECOVERY_TEST
    # Create a durable workflow, reject a foreign workspace lookup, then
    # pause through the coordinator until the supervisor approves after reboot.
    mov edi, 1
    mov esi, 11
    mov eax, 50
    int 0x80
    test rax, rax
    jne task_fail
    mov edi, 6
    mov esi, 22
    mov eax, 50
    int 0x80
    cmp rax, -1
    jne task_fail
    mov edi, 2
    mov esi, 11
    mov eax, 50
    int 0x80
    test rax, rax
    jne task_fail
    cmp r9, 1
    jne task_fail
    task_status r12
    cmp rax, 2
    jne task_fail
    task_file_verify task_csv_path_a, 11, task_csv_expected_a, 19
    task_file_verify task_document_path_a, 11, task_document_expected_a, 55
.else
    task_yield

    # B has written the same path in workspace B and yielded back to A.
    task_status r12
    cmp rax, 0
    jne task_fail
    task_file_verify task_csv_path_a, 11, task_csv_expected_a, 19
    task_file_verify task_document_path_a, 11, task_document_expected_a, 55
    task_yield

wait_b_completed:
    task_status r12
    cmp rax, 2
    je b_completed
    cmp rax, 3
    je task_fail
    cmp rax, 4
    je task_fail
    cmp rax, 5
    je task_fail
    cmp rax, 6
    je task_fail
    # A single yield may return after a hardware time slice while B is still
    # runnable. Keep yielding until the coordinator records completion.
    task_yield
    jmp wait_b_completed
b_completed:
    task_file_verify task_csv_path_a, 11, task_csv_expected_a, 19
    task_file_verify task_document_path_a, 11, task_document_expected_a, 55
.endif
    ret

task_fail:
    task_exit 1

.section .data
task_cap_a: .asciz "alpha.echo.v1"
task_request_a:
    .ascii "text.v1"
    .zero 25
    .word 1
    .ascii "text.v1"
    .zero 25
    .word 1
task_input_a: .ascii "task-A"
task_expected_a: .ascii "A-ksat"
task_csv_path_a: .ascii "/report.csv"
task_document_path_a: .ascii "/summary.md"
task_web_origin_a: .ascii "https://fixture.test"
task_web_url_a: .ascii "https://fixture.test/table"
task_cookie_a: .ascii "auth=A"
task_title_a: .ascii "Task A"
task_csv_expected_a: .ascii "item,count\nalpha,3\n"
task_document_expected_a: .ascii "# Task A\n\n| item | count |\n| --- | --- |\n| alpha | 3 |\n"
.equ TASK_A_DOCUMENT_BYTES, 55
task_web_buffers_a:
    .quad task_web_page_a, 512
task_web_page_bytes_a: .quad 0
    .quad task_csv_output_a, 128
task_csv_bytes_a: .quad 0
    .quad task_document_output_a, 256
task_document_bytes_a: .quad 0
.section .bss
task_output_a: .skip 32
task_file_output: .skip 512
task_web_page_a: .skip 512
task_csv_output_a: .skip 128
task_document_output_a: .skip 256
.section .text
