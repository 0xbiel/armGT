#include "vex_shuffle.h"

void helper_armgt_vex_shuffle(CPUX86State *env, uint32_t dest, uint32_t left,
                              uint32_t right, uint32_t control)
{
    const enum ArmgtShuffle op = control >> 16;
    const unsigned width = (control >> 8) & 0xff;
    const unsigned imm = control & 0xff;
    const ZMMReg *a = &env->xmm_regs[left];
    const ZMMReg *b = right == CPU_NB_REGS ? &env->xmm_t0 : &env->xmm_regs[right];
    ZMMReg result = {0};
    // Keep input lanes intact until all reads complete when a destination aliases a source.
    for (unsigned i = 0; i < width / 4; ++i) {
        unsigned lane = i & ~3u;
        unsigned element = i & 3;
        switch (op) {
        case VexInsertF128:
            result.ZMM_L(i) = (i / 4 == (imm & 1)) ? b->ZMM_L(element) : a->ZMM_L(i);
            break;
        case VexPermilPs:
            result.ZMM_L(i) = a->ZMM_L(lane + (b->ZMM_L(i) & 3));
            break;
        case VexShufflePs:
            result.ZMM_L(i) = (element < 2 ? a : b)->ZMM_L(lane + ((imm >> (element * 2)) & 3));
            break;
        case VexShufflePd:
            result.ZMM_L(i) = (element < 2 ? a : b)->ZMM_L(lane + 2 * ((imm >> (i / 2)) & 1) + (i & 1));
            break;
        case VexMovDdup:
            result.ZMM_L(i) = b->ZMM_L(lane + (i & 1));
            break;
        case VexMovSldup:
            result.ZMM_L(i) = b->ZMM_L(i & ~1u);
            break;
        case VexBlendPs:
            result.ZMM_L(i) = (imm & (1u << i) ? b : a)->ZMM_L(i);
            break;
        }
    }
    env->xmm_regs[dest] = result;
}
