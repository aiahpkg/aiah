.section .text.entry,"ax"
.code32
.globl _start
.balign 4
.long 0x1badb002, 3, -(0x1badb002 + 3)
_start:
    cli
    cld
    mov $stack_top, %esp
    mov %eax, %esi
    mov %ebx, %ebp
    # 4-level paging: identity map 0..3 GiB and alias virtual 3..3.78125 GiB
    # to persistent RAM above 4 GiB and then to spare RAM after the model.
    movl $(pdpt + 3), pml4
    movl $0, pml4 + 4
    movl $(page_directory0 + 3), pdpt
    movl $0, pdpt + 4
    movl $(page_directory1 + 3), pdpt + 8
    movl $0, pdpt + 12
    movl $(page_directory2 + 3), pdpt + 16
    movl $0, pdpt + 20
    movl $(page_directory3 + 3), pdpt + 24
    movl $0, pdpt + 28
    mov $page_directory0, %edi
    xor %ebx, %ebx
    mov $1536, %ecx
1:
    mov %ebx, %eax
    or $0x83, %eax
    mov %eax, (%edi)
    movl $0, 4(%edi)
    add $8, %edi
    add $0x200000, %ebx
    loop 1b
    mov $page_directory3, %edi
    xor %ebx, %ebx
    mov $1, %edx
    # Alias enough RAM for the maximum global KV cache plus its local
    # ring checkpoint. PDE 511 remains reserved for the xAPIC window.
    mov $(CACHE_MAP_BYTES / 0x200000), %ecx
2:
    mov %ebx, %eax
    or $0x83, %eax
    mov %eax, (%edi)
    mov %edx, 4(%edi)
    add $8, %edi
    add $0x200000, %ebx
    # The 3.5 GiB machine has 512 MiB above the PCI hole.
    cmp $(RAM_BYTES - 0xc0000000), %ebx
    jne 3f
    mov $CACHE_LOW_START, %ebx
    xor %edx, %edx
3:  loop 2b
    # Reserve the final 2 MiB virtual page of the 4 GiB address space for
    # the xAPIC MMIO window.
    movl $0xfee0009b, page_directory3 + 4088
    movl $0, page_directory3 + 4092
    # Enable PAE, OSFXSR, OSXMMEXCPT
    mov %cr4, %eax
    or $0x620, %eax
    mov %eax, %cr4
    mov $pml4, %eax
    mov %eax, %cr3
    # Enable IA-32e Long Mode (EFER.LME)
    mov $0xc0000080, %ecx
    rdmsr
    or $0x100, %eax
    wrmsr
    # Enable paging and FPU/SSE
    mov %cr0, %eax
    or $0x80000003, %eax
    and $~12, %eax
    mov %eax, %cr0
    lgdt gdt64_ptr
    ljmp $0x08, $long_mode_start

.code64
long_mode_start:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    xor %ax, %ax
    mov %ax, %fs
    mov %ax, %gs
    fninit
    mov $stack_top, %rsp
    and $-16, %rsp
    mov %esi, %edi
    mov %ebp, %esi
    call gemma_main
1:  hlt
    jmp 1b

.balign 8
gdt64:
    .quad 0
    .quad 0x00af9a000000ffff
    .quad 0x00cf92000000ffff
gdt64_ptr:
    .word 23
    .quad gdt64

.section .bss
.balign 4096
.globl pml4
pml4:
.skip 4096
.balign 4096
.globl pdpt
pdpt:
.skip 4096
.balign 4096
page_directory0:
.skip 4096
page_directory1:
.skip 4096
page_directory2:
.skip 4096
page_directory3:
.skip 4096
.balign 16
.skip 131072
stack_top:

# A position-independent 16-bit SIPI entry copied to physical 0x7000 by the
# BSP. Patch fields are offsets within this copied image.
.section .ap_trampoline,"ax"
.code16
.globl ap_trampoline_start, ap_trampoline_end
.globl ap_trampoline_gdtr, ap_trampoline_pdpt, ap_trampoline_far
.globl ap_trampoline_far64
.globl ap_trampoline_worker
.globl ap_trampoline_stack
.globl ap_trampoline_pm
.globl ap_trampoline_lm
.globl ap_trampoline_index
ap_trampoline_start:
    cli
    xor %ax, %ax
    mov %ax, %ss
    mov $0x6f00, %sp
    mov %cs, %ax
    mov %ax, %ds
    lgdt ap_trampoline_gdtr - ap_trampoline_start
    mov %cr0, %eax
    or $1, %eax
    mov %eax, %cr0
    ljmpl *ap_trampoline_far - ap_trampoline_start
.code32
ap_trampoline_pm:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    mov %cr4, %eax
    or $0x620, %eax
    mov %eax, %cr4
    movl (0x7000 + ap_trampoline_pdpt - ap_trampoline_start), %eax
    mov %eax, %cr3
    mov $0xc0000080, %ecx
    rdmsr
    or $0x100, %eax
    wrmsr
    mov %cr0, %eax
    or $0x80000003, %eax
    and $~12, %eax
    mov %eax, %cr0
    ljmpl *(0x7000 + ap_trampoline_far64 - ap_trampoline_start)
.code64
ap_trampoline_lm:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    fninit
    mov $1, %eax
    lock xadd %eax, (0x7000 + ap_trampoline_index - ap_trampoline_start)
    inc %eax
    shl $17, %eax
    add (0x7000 + ap_trampoline_stack - ap_trampoline_start), %eax
    mov %eax, %esp
    and $-16, %rsp
    mov (0x7000 + ap_trampoline_worker - ap_trampoline_start), %eax
    call *%rax
1:  hlt
    jmp 1b
.balign 8
ap_trampoline_gdt:
    .quad 0
    .quad 0x00cf9a000000ffff
    .quad 0x00cf92000000ffff
    .quad 0x00af9a000000ffff
ap_trampoline_gdtr:
    .word 31
    .long 0
ap_trampoline_pdpt:
    .long 0
ap_trampoline_far:
    .long 0
    .word 0x08
ap_trampoline_far64:
    .long 0
    .word 0x18
ap_trampoline_worker:
    .long 0
ap_trampoline_stack:
    .long 0
ap_trampoline_index:
    .long 0
ap_trampoline_end:
