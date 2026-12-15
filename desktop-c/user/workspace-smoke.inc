# Test-only storage ABI: RAX operation (11 read, 12 write), RDI requested
# workspace, RSI byte value for write. RAX read 0..255, write 1 on success.
# Operation 13 reports whether the disposable disk is enabled.
.macro workspace_verify owner, peer, value, write_first
    mov eax, 13
    int 0x80
    cmp rax, -19
    je .Lws_done\@
    test rax, rax
    jne bad
    mov edi, \peer
    mov eax, 11
    int 0x80
    cmp rax, -1
    jne bad
    mov edi, \peer
    mov esi, 0xff
    mov eax, 12
    int 0x80
    cmp rax, -1
    jne bad
    mov edi, \owner
    mov eax, 11
    int 0x80
.if \write_first
    cmp rax, -2
    jne .Lws_value\@
    mov edi, \owner
    mov esi, \value
    mov eax, 12
    int 0x80
    cmp rax, 1
    jne bad
    mov edi, \owner
    mov eax, 11
    int 0x80
.endif
.Lws_value\@:
    cmp rax, \value
    jne bad
.Lws_done\@:
.endm
