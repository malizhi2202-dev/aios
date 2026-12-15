ar5_resume_workflow:
    # A fresh runtime task resumes the pinned user image at the approval point.
    mov edi, 3
    mov esi, 11
    mov eax, 50
    int 0x80
    test rax, rax
    jne task_fail
    # Cancellation is terminally disallowed once the external effect is prepared.
    mov edi, 7
    mov esi, 11
    mov eax, 50
    int 0x80
    cmp rax, -22
    jne task_fail
    mov edi, 4
    mov esi, 11
    mov eax, 50
    int 0x80
    cmp rax, 73
    jne task_fail
    # Receipt replay returns the stored result without a second adapter call.
    mov edi, 8
    mov esi, 11
    mov eax, 50
    int 0x80
    cmp rax, 73
    jne task_fail
    ret

ar5_replay_receipt:
    mov edi, 8
    mov esi, 11
    mov eax, 50
    int 0x80
    cmp rax, 73
    jne task_fail
    ret
