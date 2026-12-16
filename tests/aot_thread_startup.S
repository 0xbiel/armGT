// Synthetic PS4 code. Only the ahead-of-time compiled ARM64 output is executed.
// r12 points to stack storage shared with the worker; r15 saves the exit callback.
.text
entry:
    mov %rsi, %r15
    // PAUSE is a hint. Preserve flags and registers across both the
    // straight-line continuation and the repeated waiting path.
    mov $8192,%ecx
    mov $1337,%eax
pause_check:
    sub $1,%ecx
    pause
    jnz pause_check
    cmp $1337,%eax
    jne fail
    mov $840,%eax
    lzcntl %eax,%ecx
    jc fail
    jz fail
    cmp $22,%ecx
    jne fail
    xor %eax,%eax
    tzcntq %rax,%rcx
    jnc fail
    jz fail
    cmp $64,%rcx
    jne fail
    mov $0x8000,%eax
    mov $-1,%rcx
    lzcntw %ax,%cx
    jc fail
    jnz fail
    cmp $-65536,%rcx
    jne fail
    mov $1,%eax
    tzcntl %eax,%ecx
    jc fail
    jnz fail
    test %rcx,%rcx
    jne fail
    mov %rsp,%rax
    mov (%rax),%rdx
    movzbl %ah,%ecx
    shr $8,%rax
    cmp %al,%cl
    jne fail
    sub $104, %rsp
    mov %rsp, %r12
    call check_fp_vectors
    test %eax,%eax
    jne fail
    movl $0xdeadbeef,1(%r12)
    mov $0x316,%edx
    mov $-1,%rbx
    mov $0x7fffffff,%eax
    add $1,%eax
    stc
    bextrl %edx,1(%r12),%ebx
    jc fail
    jo fail
    jz fail
    cmpq $2,%rbx
    jne fail
    mov $0x4000,%edx
    mov $-1,%rbx
    bextrq %rdx,%rbx,%rcx
    cmpq $-1,%rcx
    jne fail
    mov $0xff3f,%edx
    bextrq %rdx,%rbx,%rcx
    cmpq $1,%rcx
    jne fail
    mov $0x0140,%edx
    bextrq %rdx,%rbx,%rcx
    jnz fail
    test %rcx,%rcx
    jne fail
    mov $7,%edx
    bextrq %rdx,%rbx,%rcx
    jnz fail
    // A scalar memory load zeroes the rest of YMM. A three-register move
    // merges the low scalar with the first source and clears the high lane.
    movabs $0x1122334455667788, %rbx
    mov %rbx,1(%r12)
    vpcmpeqb %ymm2,%ymm2,%ymm2
    vmovsd 1(%r12),%xmm2
    vmovdqu %ymm2,16(%r12)
    cmp %rbx,16(%r12)
    jne fail
    cmpq $0,24(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    movq $2,16(%r12)
    movq $3,24(%r12)
    movq $5,32(%r12)
    movq $7,40(%r12)
    vmovdqu 16(%r12),%ymm4
    vmovddup %ymm4,%ymm4
    vmovdqu %ymm4,16(%r12)
    cmpq $2,16(%r12)
    jne fail
    cmpq $2,24(%r12)
    jne fail
    cmpq $5,32(%r12)
    jne fail
    cmpq $5,40(%r12)
    jne fail
    movq $13,1(%r12)
    vmovddup 1(%r12),%xmm4
    vmovdqu %ymm4,16(%r12)
    cmpq $13,16(%r12)
    jne fail
    cmpq $13,24(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    vpcmpeqb %ymm3,%ymm3,%ymm3
    vmovss %xmm2,%xmm3,%xmm3
    vmovdqu %ymm3,16(%r12)
    cmpl $0x55667788,16(%r12)
    jne fail
    cmpl $-1,20(%r12)
    jne fail
    cmpq $-1,24(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    vmovsd %xmm2,17(%r12)
    cmp %rbx,17(%r12)
    jne fail
    cmpb $-1,25(%r12)
    jne fail
    // Packed arithmetic computes both YMM halves. Scalar arithmetic replaces
    // one value, copies the remaining low lane, and clears the high lane.
    movl $0x3fc00000,1(%r12)
    vbroadcastss 1(%r12),%ymm0
    vaddps %ymm0,%ymm0,%ymm1
    vmulps %ymm0,%ymm1,%ymm1
    vmovdqu %ymm1,16(%r12)
    movabs $0x4090000040900000,%rbx
    cmp %rbx,16(%r12)
    jne fail
    cmp %rbx,24(%r12)
    jne fail
    cmp %rbx,32(%r12)
    jne fail
    cmp %rbx,40(%r12)
    jne fail
    vdivss 1(%r12),%xmm1,%xmm1
    vsubss %xmm0,%xmm1,%xmm1
    vmovdqu %ymm1,16(%r12)
    cmpl $0x3fc00000,16(%r12)
    jne fail
    cmpl $0x40900000,20(%r12)
    jne fail
    cmp %rbx,24(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    movabs $0x4000000000000000,%rbx
    mov %rbx,1(%r12)
    vbroadcastsd 1(%r12),%ymm2
    vmulpd %ymm2,%ymm2,%ymm3
    vaddsd 1(%r12),%xmm3,%xmm3
    vmovdqu %ymm3,16(%r12)
    movabs $0x4018000000000000,%rbx
    cmp %rbx,16(%r12)
    jne fail
    movabs $0x4010000000000000,%rbx
    cmp %rbx,24(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    movabs $-16777217,%rbx
    vcvtsi2ss %rbx,%xmm1,%xmm0
    vmovdqu %ymm0,16(%r12)
    cmpl $0xcb800000,16(%r12)
    jne fail
    cmpl $0x40900000,20(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    movl $-7,1(%r12)
    vcvtsi2sdl 1(%r12),%xmm3,%xmm2
    vmovdqu %ymm2,16(%r12)
    movabs $0xc01c000000000000,%rbx
    cmp %rbx,16(%r12)
    jne fail
    movabs $0x4010000000000000,%rbx
    cmp %rbx,24(%r12)
    jne fail
    vucomisd %xmm3,%xmm2
    jnc fail
    jp fail
    jz fail
    vucomisd %xmm2,%xmm2
    jne fail
    movl $0x7fc00001,1(%r12)
    vucomiss 1(%r12),%xmm0
    jnp fail
    jnc fail
    jnz fail
    movabs $0x08070605ff800201,%rbx
    mov %rbx,1(%r12)
    vpmovsxbd 1(%r12),%ymm2
    vmovmskps %ymm2,%ebx
    cmpq $12,%rbx
    jne fail
    vmovdqu %ymm2,16(%r12)
    cmpl $-128,24(%r12)
    jne fail
    cmpl $-1,28(%r12)
    jne fail
    vpsrld $1,%ymm2,%ymm1
    vpblendw $0xaa,%ymm1,%ymm2,%ymm1
    vmovdqu %ymm1,16(%r12)
    cmpl $0x7fffff80,24(%r12)
    jne fail
    cmpl $0x7fffffff,28(%r12)
    jne fail
    cmpl $8,44(%r12)
    jne fail
    vpsrld $32,%ymm2,%ymm1
    vmovdqu %ymm1,16(%r12)
    cmpq $0,24(%r12)
    jne fail
    cmpq $0,40(%r12)
    jne fail
    vpmovzxbd 1(%r12),%ymm0
    vshufps $0x1b,%ymm0,%ymm0,%ymm1
    vmovdqu %ymm1,16(%r12)
    cmpl $255,16(%r12)
    jne fail
    cmpl $128,20(%r12)
    jne fail
    cmpl $8,32(%r12)
    jne fail
    cmpl $5,44(%r12)
    jne fail
    movabs $0x0004ffff80000001,%rbx
    vmovq %rbx,%xmm3
    vpmovzxwd %xmm3,%xmm3
    movl $2,1(%r12)
    vbroadcastss 1(%r12),%xmm1
    vpmulld %xmm1,%xmm3,%xmm3
    vcvtdq2ps %xmm3,%xmm3
    vmovlps %xmm3,17(%r12)
    cmpl $0x40000000,17(%r12)
    jne fail
    cmpl $0x47800000,21(%r12)
    jne fail
    vmovlhps %xmm3,%xmm0,%xmm2
    vinsertps $0xe1,%xmm0,%xmm2,%xmm2
    vmovdqu %ymm2,16(%r12)
    cmpl $0,16(%r12)
    jne fail
    cmpl $2,20(%r12)
    jne fail
    cmpl $255,24(%r12)
    jne fail
    cmpl $0x47800000,28(%r12)
    jne fail
    cmpq $0,32(%r12)
    jne fail
    mov $2,%ecx
    cmp $3,%rcx
    movl $0,4(%r12)
    ja fail
    lea jump_table(%rip),%rdx
    movslq (%rdx,%rcx,4),%rsi
    add %rdx,%rsi
    jmp *%rsi
jump_done:
    // Both a fresh attribute and the main thread describe the same
    // seven guest CPUs. Guest worker pools use the mask's population.
    lea 0(%r12),%rdi
    call *thread_attr_init(%rip)
    test %eax,%eax
    jne fail
    lea 0(%r12),%rdi
    lea 8(%r12),%rsi
    call *thread_attr_getmask(%rip)
    test %eax,%eax
    jne fail
    cmpq $0x7f,8(%r12)
    jne fail
    lea 0(%r12),%rdi
    mov $0x12,%esi
    call *thread_attr_setmask(%rip)
    test %eax,%eax
    jne fail
    lea 0(%r12),%rdi
    lea 8(%r12),%rsi
    call *thread_attr_getmask(%rip)
    test %eax,%eax
    jne fail
    cmpq $0x12,8(%r12)
    jne fail
    call *thread_self(%rip)
    mov %rax,%rdi
    lea 0(%r12),%rsi
    call *thread_attr_current(%rip)
    test %eax,%eax
    jne fail
    lea 0(%r12),%rdi
    lea 8(%r12),%rsi
    call *thread_attr_getmask(%rip)
    test %eax,%eax
    jne fail
    cmpq $0x7f,8(%r12)
    jne fail
    lea 0(%r12),%rdi
    call *thread_attr_destroy(%rip)
    test %eax,%eax
    jne fail
    xor %eax,%eax
    mov %rax, 0(%r12)
    mov %rax, 8(%r12)
    mov %rax, 16(%r12)
    mov %rax, 24(%r12)
    mov %rax, 32(%r12)
    mov %rax,40(%r12)
    mov %rax,48(%r12)
    lea 56(%r12),%rdi
    call *mutex_attr_init(%rip)
    lea 56(%r12),%rdi
    mov $2,%esi
    call *mutex_attr_type(%rip)
    lea 40(%r12),%rdi
    lea 56(%r12),%rsi
    call *mutex_init(%rip)
    lea 56(%r12),%rdi
    call *mutex_attr_destroy(%rip)
    lea 40(%r12),%rdi
    call *mutex_lock(%rip)
    lea 40(%r12),%rdi
    call *mutex_lock(%rip)
    mov %fs:0,%rax
    mov %rax,64(%r12)
    cmpq $55,%fs:-16
    jne fail
    movq $99,%fs:-16
    lea 24(%r12),%rdi
    lea dtor(%rip),%rsi
    call *key_create(%rip)
    test %eax,%eax
    jne fail
    mov 24(%r12),%edi
    mov $123,%esi
    call *key_set(%rip)
    lea 8(%r12),%rdi
    xor %esi,%esi
    lea worker(%rip),%rdx
    mov %r12,%rcx
    call *create(%rip)
    test %eax,%eax
    jne fail
wait_ready:
    cmpl $1,(%r12)
    je release_worker
    lea 48(%r12),%rdi
    lea 40(%r12),%rsi
    call *cond_wait(%rip)
    test %eax,%eax
    jne fail
    jmp wait_ready
release_worker:
    movl $1,4(%r12)
    lea 48(%r12),%rdi
    call *cond_signal(%rip)
    lea 40(%r12),%rdi
    call *mutex_unlock(%rip)
    test %eax,%eax
    jne fail
    lea 40(%r12),%rdi
    call *mutex_unlock(%rip)
    test %eax,%eax
    jne fail
    mov 8(%r12),%rdi
    lea 16(%r12),%rsi
    call *join(%rip)
    test %eax,%eax
    jne fail
    cmpq $77,16(%r12)
    jne fail
    cmpl $1,32(%r12)
    jne fail
    mov 24(%r12),%edi
    call *key_get(%rip)
    cmp $123,%rax
    jne fail
    cmpq $99,%fs:-16
    jne fail
    mov $42,%eax
    jmp *%r15
fail:
    mov $1,%eax
    jmp *%r15
worker:
    push %r12
    mov %rdi,%r12
    mov 24(%r12),%edi
    call *key_get(%rip)
    test %rax,%rax
    jne worker_fail
    mov 24(%r12),%edi
    lea 32(%r12),%rsi
    call *key_set(%rip)
    lea 40(%r12),%rdi
    call *mutex_lock(%rip)
    mov %fs:0,%rax
    cmp 64(%r12),%rax
    je worker_fail
    cmpq $55,%fs:-16
    jne worker_fail
    movq $88,%fs:-16
    movl $1,0(%r12)
    lea 48(%r12),%rdi
    call *cond_signal(%rip)
wait_reply:
    cmpl $1,4(%r12)
    je worker_done
    lea 48(%r12),%rdi
    lea 40(%r12),%rsi
    call *cond_wait(%rip)
    jmp wait_reply
worker_done:
    lea 40(%r12),%rdi
    call *mutex_unlock(%rip)
    mov $77,%eax
    pop %r12
    ret
worker_fail:
    mov $1,%eax
    pop %r12
    ret
dtor:
    cmpq $88,%fs:-16
    jne no_increment
    incl (%rdi)
no_increment:
    ret
check_fp_vectors:
    // MIN/MAX select the second operand on a tie or unordered comparison.
    movabs $0x3f80000000000000,%r10
    vmovq %r10,%xmm0
    movl $0x80000000,1(%r12)
    vmaxss 1(%r12),%xmm0,%xmm2
    vmovq %xmm2,%r11
    movabs $0x3f80000080000000,%rax
    cmp %rax,%r11
    jne fp_vectors_fail
    movl $0x7fc12345,1(%r12)
    vminss 1(%r12),%xmm0,%xmm2
    vmovd %xmm2,%r11d
    cmp $0x7fc12345,%r11d
    jne fp_vectors_fail
    movl $0x41100000,1(%r12)
    vsqrtss 1(%r12),%xmm0,%xmm2
    vmovq %xmm2,%r11
    movabs $0x3f80000040400000,%rax
    cmp %rax,%r11
    jne fp_vectors_fail
    vcvtss2sd %xmm2,%xmm0,%xmm3
    vmovq %xmm3,%r11
    movabs $0x4008000000000000,%rax
    cmp %rax,%r11
    jne fp_vectors_fail
    vmovq %r11,%xmm3
    vcvtsd2ss %xmm3,%xmm0,%xmm2
    vmovq %xmm2,%r11
    movabs $0x3f80000040400000,%rax
    cmp %rax,%r11
    jne fp_vectors_fail
    movabs $0x7ff8123456789abc,%rax
    mov %rax,1(%r12)
    vbroadcastsd 1(%r12),%ymm0
    vminpd %ymm0,%ymm0,%ymm2
    vmovdqu %ymm2,16(%r12)
    cmp %rax,16(%r12)
    jne fp_vectors_fail
    cmp %rax,40(%r12)
    jne fp_vectors_fail
    movl $0x40000000,16(%r12)
    movl $0x40400000,20(%r12)
    movl $0x7f800000,24(%r12)
    movl $0x40e00000,28(%r12)
    vmovdqu 16(%r12),%xmm0
    movl $0x3f800000,1(%r12)
    vbroadcastss 1(%r12),%ymm1
    vdpps $0x39,%xmm1,%xmm0,%xmm2
    vmovdqu %xmm2,16(%r12)
    cmpl $0x40a00000,16(%r12)
    jne fp_vectors_fail
    cmpq $0,20(%r12)
    jne fp_vectors_fail
    cmpl $0x40a00000,28(%r12)
    jne fp_vectors_fail
    vhaddps %xmm1,%xmm0,%xmm2
    vmovdqu %xmm2,16(%r12)
    cmpl $0x40a00000,16(%r12)
    jne fp_vectors_fail
    cmpl $0x7f800000,20(%r12)
    jne fp_vectors_fail
    cmpl $0x40000000,24(%r12)
    jne fp_vectors_fail
    vmovshdup %xmm0,%xmm2
    vmovdqu %xmm2,16(%r12)
    movabs $0x4040000040400000,%rax
    cmp %rax,16(%r12)
    jne fp_vectors_fail
    movabs $0x40e0000040e00000,%rax
    cmp %rax,24(%r12)
    jne fp_vectors_fail
    movl $0x40800000,1(%r12)
    vbroadcastss 1(%r12),%ymm0
    vblendps $0x81,%ymm0,%ymm1,%ymm2
    vmovdqu %ymm2,16(%r12)
    movabs $0x3f80000040800000,%rax
    cmp %rax,16(%r12)
    jne fp_vectors_fail
    movabs $0x408000003f800000,%rax
    cmp %rax,40(%r12)
    jne fp_vectors_fail
    movq $2,16(%r12)
    movq $3,24(%r12)
    movq $5,32(%r12)
    movq $7,40(%r12)
    vmovdqu 16(%r12),%ymm2
    vshufpd $9,%ymm2,%ymm2,%ymm2
    vmovdqu %ymm2,16(%r12)
    cmpq $3,16(%r12)
    jne fp_vectors_fail
    cmpq $2,24(%r12)
    jne fp_vectors_fail
    cmpq $5,32(%r12)
    jne fp_vectors_fail
    cmpq $7,40(%r12)
    jne fp_vectors_fail
    movl $0xc039999a,1(%r12)
    vcvttss2si 1(%r12),%r11d
    mov $0xfffffffe,%eax
    cmp %rax,%r11
    jne fp_vectors_fail
    movabs $0x43e0000000000000,%rax
    mov %rax,1(%r12)
    vcvttsd2si 1(%r12),%r11
    movabs $0x8000000000000000,%rax
    cmp %rax,%r11
    jne fp_vectors_fail
    movl $0x7fc00000,16(%r12)
    movl $0xc039999a,20(%r12)
    movl $0x4f000000,24(%r12)
    movl $0xcf000000,28(%r12)
    vmovdqu 16(%r12),%xmm0
    vcvttps2dq %xmm0,%xmm2
    vmovdqu %xmm2,16(%r12)
    cmpl $0x80000000,16(%r12)
    jne fp_vectors_fail
    cmpl $-2,20(%r12)
    jne fp_vectors_fail
    cmpl $0x80000000,24(%r12)
    jne fp_vectors_fail
    cmpl $0x80000000,28(%r12)
    jne fp_vectors_fail
    vblendvps %xmm0,%xmm2,%xmm0,%xmm3
    vmovdqu %xmm3,16(%r12)
    cmpl $0x7fc00000,16(%r12)
    jne fp_vectors_fail
    cmpl $-2,20(%r12)
    jne fp_vectors_fail
    cmpl $0x4f000000,24(%r12)
    jne fp_vectors_fail
    cmpl $0x80000000,28(%r12)
    jne fp_vectors_fail
    movl $0x7fc00000,16(%r12)
    movl $0x40000000,20(%r12)
    movl $0x3f800000,24(%r12)
    movl $0x40400000,28(%r12)
    vmovdqu 16(%r12),%xmm0
    movl $0x40000000,1(%r12)
    vbroadcastss 1(%r12),%xmm1
    .macro check_cmp predicate, expected
    vcmpps $\predicate,%xmm1,%xmm0,%xmm3
    vmovmskps %xmm3,%r11d
    cmp $\expected,%r11d
    jne fp_vectors_fail
    .endm
    check_cmp 0, 2
    check_cmp 1, 4
    check_cmp 2, 6
    check_cmp 3, 1
    check_cmp 4, 13
    check_cmp 5, 11
    check_cmp 6, 9
    check_cmp 7, 14
    check_cmp 8, 3
    check_cmp 9, 5
    check_cmp 10, 7
    check_cmp 11, 0
    check_cmp 12, 12
    check_cmp 13, 10
    check_cmp 14, 8
    check_cmp 31, 15
    vcmpunordss %xmm1,%xmm0,%xmm3
    vmovdqu %ymm3,16(%r12)
    cmpl $-1,16(%r12)
    jne fp_vectors_fail
    cmpl $0x40000000,20(%r12)
    jne fp_vectors_fail
    cmpq $0,32(%r12)
    jne fp_vectors_fail
    xor %eax,%eax
    ret
fp_vectors_fail:
    mov $1,%eax
    ret
.p2align 3
key_create: .quad 0
key_set: .quad 0
key_get: .quad 0
create: .quad 0
join: .quad 0
thread_self: .quad 0
thread_attr_init: .quad 0
thread_attr_current: .quad 0
thread_attr_getmask: .quad 0
thread_attr_setmask: .quad 0
thread_attr_destroy: .quad 0
mutex_attr_init: .quad 0
mutex_attr_type: .quad 0
mutex_attr_destroy: .quad 0
mutex_init: .quad 0
mutex_lock: .quad 0
mutex_unlock: .quad 0
cond_wait: .quad 0
cond_signal: .quad 0
tls_template: .quad 55, 0
jump_table:
    .long fail-jump_table, fail-jump_table, jump_done-jump_table, fail-jump_table
