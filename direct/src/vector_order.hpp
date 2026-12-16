#pragma once

#include <armgt/direct/vector.hpp>

namespace armgt::direct::detail {

enum class OrderForm { General, MinNormal, MaxNormal, MaxZero, MedZero, MedBound, Count };

// Classify only facts guaranteed by the ISA encoding. User data and values
// in registers never influence the choice, even if a prior draw was constant.
constexpr OrderForm OrderFor(const Instruction& ins, const VectorOp& operands) {
    const unsigned op = ins.format == Format::Vop2 ? 256u + ins.opcode :
                        ins.format == Format::Vop3 ? ins.opcode : 0u;
    if (op != 271 && op != 272 && op != 343) return OrderForm::General;
    const bool wide = ins.format == Format::Vop3;
    const unsigned neg = wide ? ins.hi >> 29 : 0;
    const unsigned src = operands.src[0];
    const bool literal = !wide && src == 255;
    const unsigned exp = ins.hi >> 23 & 255;
    const bool normal = (src >= 240 && src <= 247) || (literal && exp != 0 && exp != 255);
    if (op == 271) return normal ? OrderForm::MinNormal : OrderForm::General;
    if (op == 272) {
        if ((src == 128 && !(neg & 1)) || (literal && ins.hi == 0)) return OrderForm::MaxZero;
        return normal ? OrderForm::MaxNormal : OrderForm::General;
    }
    if (operands.src[2] != 128 || (neg & 4)) return OrderForm::General;
    const bool negative = (((src & 1) && !(ins.lo & 256)) != bool(neg & 1));
    return normal && !negative ? OrderForm::MedBound : OrderForm::MedZero;
}

} // namespace armgt::direct::detail
