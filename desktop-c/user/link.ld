OUTPUT_FORMAT(elf64-x86-64)
ENTRY(_start)
PHDRS { text PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); }
SECTIONS {
    . = 0x8000000000;
    .text : { *(.text .text.*) *(.rodata .rodata.*) *(.eh_frame .eh_frame.*) } :text
    . = ALIGN(0x1000);
    .data : { *(.data .data.*) *(.sdata .sdata.*) } :data
    .bss (NOLOAD) : { *(.bss .bss.*) *(COMMON) } :data
    /DISCARD/ : { *(.note.GNU-stack) }
}
