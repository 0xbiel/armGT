#pragma once
#include "bindings.hpp"

#include <algorithm>

namespace armgt::direct::lower {

// A lane-local copy implements READFIRSTLANE only if this invocation is
// active and all active lanes contain the same bits. Track static scalar
// loads through LGKMCNT(0), then through pure unary VGPR operations under
// an unchanged EXEC. Reject divergent sources even for dead reads.
inline std::optional<U> CheckUniformReads(const Frontend& ir,const std::vector<bool>& nonzero) {
    const auto& p=ir.program;
    const U n=static_cast<U>(p.instructions.size());
    std::array<U,104> ready{}; // wait index + 1, or zero for unknown
    std::bitset<104> pending;
    std::bitset<256> uniform;
    std::vector<U> from(n,n);
    for (U i=0; i<n; ++i) {
        const auto& ins=p.instructions[i];
        const auto& op=ir.ops[i];
        const auto target=p.control[i].target;
        if (from[i]!=n) {
            // Keep a scalar definition across a join only if its wait
            // predates every incoming forward branch. Visiting even a
            // conditional clobber has already invalidated the old value.
            for (auto& stamp:ready) if (stamp>from[i]) stamp=0;
            pending.reset();
            uniform.reset();
        }
        if (target!=i+1) {
            if (target<n) from[target]=std::min(from[target],i);
            pending.reset();
            uniform.reset();
        }
        if (ins.format==Format::Sopp && ins.opcode==12 && !(ins.lo&0xf00u)) {
            for (U r=0; r<ready.size(); ++r)
                if (pending[r]) ready[r]=i+1;
            pending.reset();
        }
        const U src=ins.lo&511u;
        if (ins.format==Format::Vop1 && ins.opcode==2 &&
            (i>=nonzero.size() || !nonzero[i] || src<vgpr || !uniform[src-vgpr]))
            return ins.pc;
        // MOV_B32, CVT_I32_F32 and RNDNE_F32 read one unmodified value.
        const bool copy=ins.format==Format::Vop1 &&
            (ins.opcode==1 || ins.opcode==8 || ins.opcode==35) &&
            ((src<ready.size() && ready[src]) || (src>=vgpr && uniform[src-vgpr]));
        for (const auto& w:op.writes) {
            if (w.dst<ready.size()) {
                ready[w.dst]=0;
                pending[w.dst]=ins.format==Format::Smrd && !ir.resources.uses[i].dynamic;
            } else if (w.dst==exec || w.dst==exec+1) uniform.reset();
            else if (w.dst>=vgpr) uniform[w.dst-vgpr]=copy;
        }
        // A fused VINTRP P1 still writes the guest register.
        if (ins.format==Format::Vintrp) uniform.reset((ins.lo>>18)&255u);
    }
    return std::nullopt;
}

} // namespace armgt::direct::lower
