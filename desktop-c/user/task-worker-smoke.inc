task_workspace_b:
    task_alpha_echo task_cap_b, task_request_b, task_input_b, task_output_b, task_expected_b, 6, 6
    task_browser_open 1
    task_browser_cookie 1, task_web_origin_b, 20, task_cookie_b, 6
    task_web_capture_denied 2, task_web_url_b, 26, task_title_b, 6, task_web_buffers_b, -13
    task_web_capture 1, task_web_url_b, 26, task_title_b, 6, task_web_buffers_b
    task_file_write_dynamic task_csv_path_b, 11, task_csv_output_b, task_csv_bytes_b, 1
    task_file_write_dynamic task_document_path_b, 11, task_document_output_b, task_document_bytes_b, 2
    task_file_verify task_csv_path_b, 11, task_csv_expected_b, 18
    task_file_verify task_document_path_b, 11, task_document_expected_b, 54
    task_yield
    ret

task_fail:
    task_child_exit 1

.section .data
task_cap_b: .asciz "alpha.echo.v1"
task_request_b:
    .ascii "text.v1"
    .zero 25
    .word 1
    .ascii "text.v1"
    .zero 25
    .word 1
task_input_b: .ascii "task-B"
task_expected_b: .ascii "B-ksat"
task_csv_path_b: .ascii "/report.csv"
task_document_path_b: .ascii "/summary.md"
task_web_origin_b: .ascii "https://fixture.test"
task_web_url_b: .ascii "https://fixture.test/table"
task_cookie_b: .ascii "auth=B"
task_title_b: .ascii "Task B"
task_csv_expected_b: .ascii "item,count\nbeta,7\n"
task_document_expected_b: .ascii "# Task B\n\n| item | count |\n| --- | --- |\n| beta | 7 |\n"
.equ TASK_B_DOCUMENT_BYTES, 54
task_web_buffers_b:
    .quad task_web_page_b, 512
task_web_page_bytes_b: .quad 0
    .quad task_csv_output_b, 128
task_csv_bytes_b: .quad 0
    .quad task_document_output_b, 256
task_document_bytes_b: .quad 0
.section .bss
task_output_b: .skip 32
task_file_output: .skip 512
task_web_page_b: .skip 512
task_csv_output_b: .skip 128
task_document_output_b: .skip 256
.section .text
