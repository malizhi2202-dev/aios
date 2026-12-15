# C4 test ABI: rax=18 write, 19 read, 20 list, 21 delete, 22 readiness.
# rdi=requested workspace; rsi=path pointer; rdx=path bytes;
# r10=data pointer; r8=data bytes; r9=read offset.
.macro file_verify owner, peer, value, write_first
    mov eax, 22
    int 0x80
    cmp rax, -19
    je .Lfile_done\@
    test rax, rax
    jne bad

    # Trust the kernel task identity; peer denial happens before pointer access.
    mov edi, \peer
    xor esi, esi
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    xor r9d, r9d
    mov eax, 19
    int 0x80
    cmp rax, -1
    jne bad

    # A mapped user task cannot make the kernel copy from supervisor memory.
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    mov r10d, 0x100000
    mov r8d, 1
    xor r9d, r9d
    mov eax, 18
    int 0x80
    cmp rax, -14
    jne bad

    # A writable output buffer is required; user text and unmapped pages fail.
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + _start]
    mov r8d, 512
    xor r9d, r9d
    mov eax, 19
    int 0x80
    cmp rax, -14
    jne bad
    mov edi, \owner
    mov rsi, 0x80001fe000
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    mov eax, 19
    int 0x80
    cmp rax, -14
    jne bad

    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    xor r9d, r9d
    xor r11d, r11d
    mov eax, 19
    int 0x80
.if \write_first
    cmp rax, -2
    jne .Lfile_value\@
    mov r11d, 1
    mov edi, \owner
    # Check malformed path before any write.
    lea rsi, [rip + file_bad_path]
    mov edx, 5
    lea r10, [rip + file_payload]
    mov r8d, 1
    xor r9d, r9d
    mov eax, 18
    int 0x80
    cmp rax, -22
    jne bad
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_payload]
    mov r8d, 600
    mov eax, 18
    int 0x80
    cmp rax, 1
    jne bad
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 512
    xor r9d, r9d
    mov eax, 19
    int 0x80
.endif
.Lfile_value\@:
    cmp rax, 512
    jne bad
    cmp byte ptr [rip + file_out], \value
    jne bad
    cmp byte ptr [rip + file_out + 511], \value
    jne bad
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_out]
    mov r8d, 88
    mov r9d, 512
    mov eax, 19
    int 0x80
    cmp rax, 88
    jne bad
    cmp byte ptr [rip + file_out + 87], \value
    jne bad

.if \write_first
    # Only first creation mutates the second file; reboot and relaunch read back.
    test r11d, r11d
    jz .Lfile_postcreate\@
    mov edi, \owner
    lea rsi, [rip + file_other]
    mov edx, 12
    lea r10, [rip + file_payload]
    mov r8d, 3
    xor r9d, r9d
    mov eax, 18
    int 0x80
    cmp rax, 2
    jne bad
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_list]
    mov r8d, 264
    mov eax, 20
    int 0x80
    cmp rax, 2
    jne bad
    mov edi, \owner
    lea rsi, [rip + file_other]
    mov edx, 12
    xor r8d, r8d
    mov eax, 21
    int 0x80
    cmp rax, 3
    jne bad
.Lfile_postcreate\@:
.endif
    mov edi, \owner
    lea rsi, [rip + file_name]
    mov edx, 12
    lea r10, [rip + file_list]
    mov r8d, 264
    mov eax, 20
    int 0x80
    cmp rax, 1
    jne bad
.Lfile_done\@:
.endm
