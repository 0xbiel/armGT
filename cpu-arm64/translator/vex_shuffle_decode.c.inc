// The caller has consumed the first byte after the opcode map (ModR/M or the
// final opcode in the 0F 38 and 0F 3A maps). Consume further bytes only on a match.
static bool armgt_gen_vex_shuffle(CPUX86State *env, DisasContext *s, int map,
                                  int prefix, int byte, int rex_r)
{
    enum ArmgtShuffle op;
    bool immediate = false, unary = false;
    int modrm = byte;
    if (map == 0x3a && prefix == 1 && (byte == 0x18 || byte == 0x0c)) {
        op = byte == 0x18 ? VexInsertF128 : VexBlendPs;
        modrm = x86_ldub_code(env, s);
        immediate = true;
    } else if (map == 0x38 && prefix == 1 && byte == 0x0c) {
        op = VexPermilPs;
        modrm = x86_ldub_code(env, s);
    } else if (map == 0xc6 && prefix <= 1) {
        op = prefix == 0 ? VexShufflePs : VexShufflePd;
        immediate = true;
    } else if (map == 0x12 && (prefix == 2 || prefix == 3)) {
        op = prefix == 2 ? VexMovSldup : VexMovDdup;
        unary = true;
    } else {
        return false;
    }

    if ((op == VexInsertF128 && !s->vex_l) ||
        (unary && s->vex_v != 0)) {
        gen_illegal_opcode(s);
        return true;
    }
    TCGContext *tcg = s->uc->tcg_ctx;
    const int width = s->vex_l ? 32 : 16;
    int right_reg = (modrm & 7) | REX_B(s);
    if ((modrm >> 6) != 3) {
        right_reg = CPU_NB_REGS;
        int bytes = width;
        if (op == VexInsertF128) bytes = 16;
        if (op == VexMovDdup && width == 16) bytes = 8;
        s->rip_offset = immediate;
        gen_lea_modrm(env, s, modrm);
        for (int i = 0; i < bytes; i += 8) {
            tcg_gen_addi_tl(tcg, s->tmp0, s->A0, i);
            tcg_gen_qemu_ld_i64(tcg, s->tmp1_i64, s->tmp0, s->mem_index, MO_LEQ);
            tcg_gen_st_i64(tcg, s->tmp1_i64, tcg->cpu_env, offsetof(CPUX86State, xmm_t0) + i);
        }
    }
    const unsigned imm = immediate ? x86_ldub_code(env, s) : 0;
    TCGv_i32 dest = tcg_const_i32(tcg, ((modrm >> 3) & 7) | rex_r);
    TCGv_i32 left = tcg_const_i32(tcg, s->vex_v);
    TCGv_i32 right = tcg_const_i32(tcg, right_reg);
    TCGv_i32 control = tcg_const_i32(tcg, (op << 16) | (width << 8) | imm);
    gen_helper_armgt_vex_shuffle(tcg, tcg->cpu_env, dest, left, right, control);
    tcg_temp_free_i32(tcg, control);
    tcg_temp_free_i32(tcg, right);
    tcg_temp_free_i32(tcg, left);
    tcg_temp_free_i32(tcg, dest);
    return true;
}
