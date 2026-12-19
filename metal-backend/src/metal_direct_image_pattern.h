#pragma once

#include "metal_direct_volume_light.h"

namespace armgt::metal::volume {

// Strict instruction and operand matching for the bounded image kernels.
// A failed match never advances the cursor.
class ImagePattern {
protected:
    explicit ImagePattern(std::span<const U> words) : code(words) {}
    std::span<const U> code;
    U pc = 0;
    static constexpr U vcc=106, exec=126, zero=128, one=129;

    bool One(F kind, U op, U fields, U mask) {
        if (pc >= code.size()) return false;
        const auto ins = direct::Decode(code,pc);
        if (!ins || ins->format!=kind || ins->opcode!=op || ins->words!=1 || (ins->lo & mask)!=fields)
            return false;
        ++pc;
        return true;
    }
    bool S1(U op, U dst, U a) {
        return One(F::Sop1,op,(dst<<16)|a,0x7f00ff);
    }
    bool S2(U op, U dst, U a, U b) {
        return One(F::Sop2,op,(dst<<16)|(b<<8)|a,0x7fffff);
    }
    bool Load(U op, U dst, U base, U offset) {
        return One(F::Smrd,op,(dst<<15)|(base<<8)|256u|offset,0x3fffff);
    }
    bool Branch(U op, U to) {
        return to>pc && to<=code.size() && One(F::Sopp,op,to-pc-1,65535u);
    }
    bool Wait(bool image=false) {
        return One(F::Sopp,12,image?0xf70:0x7f,65535u);
    }
    bool Unary(U op, U dst, U src) {
        return One(F::Vop1,op,(dst<<17)|src,0x1fe01ff);
    }
    bool Binary(U op, U dst, U a, U b) {
        return One(F::Vop2,op,(dst<<17)|(b<<9)|a,0x1ffffff);
    }
    bool Vector(U op, U dst, U a, U b, U c=0) {
        if (pc+2>code.size()) return false;
        const auto ins=direct::Decode(code,pc);
        if (!ins || ins->format!=F::Vop3 || ins->words!=2 || ins->opcode!=op ||
            (ins->lo&0x1ffffu)!=dst || ins->hi!=(a|(b<<9)|(c<<18))) return false;
        pc+=2;
        return true;
    }
};
} // namespace armgt::metal::volume
