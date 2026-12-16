// x86-64 reference executor for tests/test_vex_difftest.py (test tooling only).
// run_case(ctx) loads guest state from ctx, jumps to the instruction placed at its
// original address, and armgt_after stores the resulting state back into ctx.
// Layout (see x86_ref.c): gpr[16] at 0, rflags at 128, ymm[16][32] at 136. The x87 state
// travels through the 16-byte aligned FXSAVE image g_fx, which x86_ref.c copies.
    .text
    .globl _run_case
    .globl _armgt_after
_run_case:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, _g_saved_rsp(%rip)
    movq %rdi, _g_ctx(%rip)
    fxrstor64 _g_fx(%rip)
    vmovdqu 136+0*32(%rdi), %ymm0
    vmovdqu 136+1*32(%rdi), %ymm1
    vmovdqu 136+2*32(%rdi), %ymm2
    vmovdqu 136+3*32(%rdi), %ymm3
    vmovdqu 136+4*32(%rdi), %ymm4
    vmovdqu 136+5*32(%rdi), %ymm5
    vmovdqu 136+6*32(%rdi), %ymm6
    vmovdqu 136+7*32(%rdi), %ymm7
    vmovdqu 136+8*32(%rdi), %ymm8
    vmovdqu 136+9*32(%rdi), %ymm9
    vmovdqu 136+10*32(%rdi), %ymm10
    vmovdqu 136+11*32(%rdi), %ymm11
    vmovdqu 136+12*32(%rdi), %ymm12
    vmovdqu 136+13*32(%rdi), %ymm13
    vmovdqu 136+14*32(%rdi), %ymm14
    vmovdqu 136+15*32(%rdi), %ymm15
    pushq 128(%rdi)
    popfq
    movq 0(%rdi), %rax
    movq 8(%rdi), %rcx
    movq 16(%rdi), %rdx
    movq 24(%rdi), %rbx
    movq 40(%rdi), %rbp
    movq 48(%rdi), %rsi
    movq 64(%rdi), %r8
    movq 72(%rdi), %r9
    movq 80(%rdi), %r10
    movq 88(%rdi), %r11
    movq 96(%rdi), %r12
    movq 104(%rdi), %r13
    movq 112(%rdi), %r14
    movq 120(%rdi), %r15
    movq 32(%rdi), %rsp
    movq 56(%rdi), %rdi
    jmp *_g_target(%rip)

_armgt_after:
    movq %rax, _g_scratch(%rip)
    movq _g_ctx(%rip), %rax
    movq %rcx, 8(%rax)
    movq %rdx, 16(%rax)
    movq %rbx, 24(%rax)
    movq %rsp, 32(%rax)
    movq %rbp, 40(%rax)
    movq %rsi, 48(%rax)
    movq %rdi, 56(%rax)
    movq %r8, 64(%rax)
    movq %r9, 72(%rax)
    movq %r10, 80(%rax)
    movq %r11, 88(%rax)
    movq %r12, 96(%rax)
    movq %r13, 104(%rax)
    movq %r14, 112(%rax)
    movq %r15, 120(%rax)
    movq _g_scratch(%rip), %rcx
    movq %rcx, 0(%rax)
    vmovdqu %ymm0, 136+0*32(%rax)
    vmovdqu %ymm1, 136+1*32(%rax)
    vmovdqu %ymm2, 136+2*32(%rax)
    vmovdqu %ymm3, 136+3*32(%rax)
    vmovdqu %ymm4, 136+4*32(%rax)
    vmovdqu %ymm5, 136+5*32(%rax)
    vmovdqu %ymm6, 136+6*32(%rax)
    vmovdqu %ymm7, 136+7*32(%rax)
    vmovdqu %ymm8, 136+8*32(%rax)
    vmovdqu %ymm9, 136+9*32(%rax)
    vmovdqu %ymm10, 136+10*32(%rax)
    vmovdqu %ymm11, 136+11*32(%rax)
    vmovdqu %ymm12, 136+12*32(%rax)
    vmovdqu %ymm13, 136+13*32(%rax)
    vmovdqu %ymm14, 136+14*32(%rax)
    vmovdqu %ymm15, 136+15*32(%rax)
    fxsave64 _g_fx(%rip)
    fninit
    movq _g_saved_rsp(%rip), %rsp
    pushfq
    popq %rcx
    movq %rcx, 128(%rax)
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret

    .data
    .globl _g_target
    .p2align 3
_g_saved_rsp: .quad 0
_g_ctx: .quad 0
_g_scratch: .quad 0
_g_target: .quad 0
    .globl _g_fx
    .p2align 4
_g_fx: .space 512
