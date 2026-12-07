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

    # 4-level paging: prefer 1 GiB huge pages (CPUID 0x80000001 EDX[26] pdpe1gb)
    # so the entire 4 GiB model fits in 4 TLB entries (zero guest page walks);
    # fall back cleanly to 2 MiB huge pages on CPUs without pdpe1gb.
    #   0..2 GiB  (pdpt[0..1]): identity-mapped kernel, sampler, tokens, and cache RAM
    #   3..4 GiB  (pdpt[3]):    xAPIC MMIO window at 0xffe00000 -> phys 0xfee00000
    #   4..8 GiB  (pdpt[4..7]): identity-mapped read-only model weights (up to 4 GiB)
    #   8..9 GiB  (pdpt[8]):    identity-mapped read-only companion draft model (up to 1 GiB)
    #   9..10 GiB (pdpt[9]):    identity-mapped writable companion draft cache RAM (1 GiB)
    movl $(pdpt + 3), pml4
    movl $0, pml4 + 4

    # Reserve the final 2 MiB virtual page of 3..4 GiB for the xAPIC MMIO window.
    movl $(page_directory3 + 3), pdpt + 24
    movl $0, pdpt + 28
    movl $0xfee0009b, page_directory3 + 4088
    movl $0, page_directory3 + 4092

    # Check extended CPUID for 1 GiB page support (pdpe1gb).
    movl $0x80000000, %eax
    cpuid
    cmpl $0x80000001, %eax
    jb .Luse_2m_pages
    movl $0x80000001, %eax
    cpuid
    testl $(1 << 26), %edx
    jz .Luse_2m_pages

    # Map 0..2 GiB and 4..10 GiB with 1 GiB huge pages (PS=1, RW=1, P=1 -> 0x83).
    movl $0x00000083, pdpt + 0
    movl $0, pdpt + 4
    movl $0x40000083, pdpt + 8
    movl $0, pdpt + 12
    movl $0x00000083, pdpt + 32
    movl $1, pdpt + 36
    movl $0x40000083, pdpt + 40
    movl $1, pdpt + 44
    movl $0x80000083, pdpt + 48
    movl $1, pdpt + 52
    movl $0xc0000083, pdpt + 56
    movl $1, pdpt + 60
    movl $0x00000083, pdpt + 64
    movl $2, pdpt + 68
    movl $0x40000083, pdpt + 72
    movl $2, pdpt + 76
    jmp .Lpaging_ready

.Luse_2m_pages:
    movl $(page_directory0 + 3), pdpt + 0
    movl $0, pdpt + 4
    movl $(page_directory1 + 3), pdpt + 8
    movl $0, pdpt + 12
    movl $(page_directory4 + 3), pdpt + 32
    movl $0, pdpt + 36
    movl $(page_directory5 + 3), pdpt + 40
    movl $0, pdpt + 44
    movl $(page_directory6 + 3), pdpt + 48
    movl $0, pdpt + 52
    movl $(page_directory7 + 3), pdpt + 56
    movl $0, pdpt + 60
    movl $(page_directory8 + 3), pdpt + 64
    movl $0, pdpt + 68
    movl $(page_directory9 + 3), pdpt + 72
    movl $0, pdpt + 76

    # Identity map 0..2 GiB (1024 x 2 MiB huge pages across pd0..pd1).
    mov $page_directory0, %edi
    xor %ebx, %ebx
    mov $1024, %ecx
1:
    mov %ebx, %eax
    or $0x83, %eax
    mov %eax, (%edi)
    movl $0, 4(%edi)
    add $8, %edi
    add $0x200000, %ebx
    loop 1b

    # Identity map 4..10 GiB (3072 x 2 MiB huge pages across pd4..pd9).
    mov $page_directory4, %edi
    xor %ebx, %ebx
    mov $1, %edx
    mov $3072, %ecx
2:
    mov %ebx, %eax
    or $0x83, %eax
    mov %eax, (%edi)
    mov %edx, 4(%edi)
    add $8, %edi
    add $0x200000, %ebx
    jnc 3f
    inc %edx
3:
    loop 2b

.Lpaging_ready:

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
    call aiah_main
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
page_directory3:
.skip 4096
page_directory4:
.skip 4096
page_directory5:
.skip 4096
page_directory6:
.skip 4096
page_directory7:
.skip 4096
page_directory8:
.skip 4096
page_directory9:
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
    mov ap_trampoline_pdpt - ap_trampoline_start + 0x7000, %eax
    mov %eax, %cr3
    mov $0xc0000080, %ecx
    rdmsr
    or $0x100, %eax
    wrmsr
    mov %cr0, %eax
    or $0x80000003, %eax
    and $~12, %eax
    mov %eax, %cr0
    ljmpl *ap_trampoline_far64 - ap_trampoline_start + 0x7000
.code64
ap_trampoline_lm:
    mov $0x10, %ax
    mov %ax, %ds
    mov %ax, %es
    mov %ax, %ss
    xor %ax, %ax
    mov %ax, %fs
    mov %ax, %gs
    fninit
    mov $1, %eax
    lock xadd %eax, ap_trampoline_index - ap_trampoline_start + 0x7000
    inc %eax
    mov %eax, %edi
    shl $17, %eax
    mov ap_trampoline_stack - ap_trampoline_start + 0x7000, %ebx
    add %eax, %ebx
    mov %ebx, %esp
    and $-16, %rsp
    mov ap_trampoline_worker - ap_trampoline_start + 0x7000, %eax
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
ap_trampoline_far:
    .long 0
    .word 0x08
ap_trampoline_far64:
    .long 0
    .word 0x18
ap_trampoline_pdpt:
    .long 0
ap_trampoline_worker:
    .long 0
ap_trampoline_stack:
    .long 0
ap_trampoline_index:
    .long 0
ap_trampoline_end:
