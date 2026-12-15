.macro package_echo_call cap, req, inp, out, expected, input_length, output_length
    lea rdi, [rip + \cap]
    lea rsi, [rip + \req]
    lea rdx, [rip + \inp]
    mov r8d, \input_length
    lea r9, [rip + \out]
    mov r10d, 32
    mov eax, 31
    int 0x80
    cmp rax, \output_length
    jne bad
    lea rsi, [rip + \expected]
    lea rdi, [rip + \out]
    mov ecx, \output_length
    repe cmpsb
    jne bad
.endm
