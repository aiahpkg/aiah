ENTRY(_start)
SECTIONS {
    . = 0x100000;
    .text : { *(.text.entry) *(.text .text.*) *(.ap_trampoline) }
    .rodata : { *(.rodata .rodata.*) }
    .data : { *(.data .data.*) }
    .bss : { *(.bss .bss.*) *(COMMON) }
    ASSERT(. < sampler_logits, "Guest overlaps sampler logits")
    ASSERT(sampler_logits + 1048576 <= sampler_sync, "Sampler logits overlap rendezvous word")
    ASSERT(sampler_sync + 4 <= token_base, "Sampler rendezvous overlaps token input")
    ASSERT(. < token_base, "Guest overlaps token input")
    ASSERT(token_base < model_base, "Token input overlaps the model")
}
