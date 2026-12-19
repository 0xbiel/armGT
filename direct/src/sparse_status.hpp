#pragma once
#include "bindings.hpp"
#include "mask_coverage.hpp"

#include <armgt/direct/vector.hpp>
#include <bitset>

namespace armgt::direct::lower::sparse {

// The scheduler can fill the image wait with independent work. Check all
// values, even dead writes: an instruction that touches a pending register
// must not be used to establish the required wait or clear.
inline bool Independent(const Frontend& ir, U j, const Registers& protected_regs) {
    const auto& c=ir.program.control[j];
    const auto& a=ir.analysis.pc[j];
    if (c.action!=FlowAction::Execute || c.target!=j+1 ||
        ((a.written|a.condition|a.setup)&protected_regs).any()) return false;
    for (U k=0; k<ir.ops[j].writes.size(); ++k)
        if ((ir.analysis.inputs[a.first+k]&protected_regs).any()) return false;
    return true;
}

// Track data/status independently across both successors of each branch.
// A dirty word is safe to overwrite only under a mask covering every lane
// originally sampled. At a join, dirty words union and proven masks intersect.
// A loop only adds dirty bits and loses proof bits, so this reaches a fixed point.
inline bool NoReuse(const Frontend& ir, U sample, U data, U next) {
    const auto& pc = ir.analysis.pc;
    const auto& p = ir.program;
    using Masks = std::bitset<64>;
    struct Node { Masks covers{}; U dirty{}; };
    std::vector<Node> state(ir.ops.size()+1-next);
    std::vector<U> work;
    const auto merge = [&](U j, Node incoming) {
        auto& current = state[j-next];
        if (current.dirty && (incoming.dirty | current.dirty) == current.dirty &&
            (incoming.covers & current.covers) == current.covers) return;
        current.covers = current.dirty ? (current.covers & incoming.covers) : incoming.covers;
        current.dirty |= incoming.dirty;
        if (j < ir.ops.size()) work.push_back(j);
    };
    Masks initial;
    initial.set(exec/2);
    for (U reg=0; reg<104; reg+=2) {
        if (pc[next].needed[reg] && pc[next].needed[reg+1] && SavedCovers(ir,sample,reg))
            initial.set(reg/2);
    }
    // The latency window can include unrelated ALU work. A pair saved
    // before the sample may have been clobbered during that window.
    for (U j=sample; j<next; ++j)
        for (const auto& w : ir.ops[j].writes)
            if (w.dst < 128) initial.reset(w.dst/2);
    merge(next, {initial,3});
    while (!work.empty()) {
        const U j = work.back();
        work.pop_back();
        auto node = state[j-next];
        const auto& a = pc[j];
        const auto& ctrl = p.control[j];
        const auto& d = p.instructions[j];
        const auto& op = ir.ops[j];
        Registers dirty = (Registers(node.dirty)<<data) & a.needed;
        if (dirty.none()) continue;
        if (((a.condition | a.setup) & dirty).any()) return false;
        for (U k=0; k<op.writes.size(); ++k) {
            if ((!node.covers[exec/2] || a.live[op.writes[k].dst]) &&
                (ir.analysis.inputs[a.first+k] & dirty).any()) return false;
        }
        if (node.covers[exec/2] && !op.mask_test) dirty &= ~a.written;
        if (dirty.none()) continue;
        node.dirty = U(dirty[data]) | (U(dirty[data+1])<<1);

        const auto prev = node.covers;
        for (const auto& w : op.writes)
            if (w.dst < 128) node.covers.reset(w.dst/2);
        // Only the validated whole-quad lowering writes an unconditional
        // full EXEC. A raw S_WQM_B64 opcode is not sufficient.
        if (op.whole_quad && a.written[exec] && a.written[exec+1]) {
            node.covers.set(exec/2);
        } else if (d.format == Format::Sop1) {
            const U dst = (d.lo>>16)&127, src = d.lo&255;
            if (!(dst&1) && a.written[dst] && a.written[dst+1]) {
                if (d.opcode == 36 && (dst < 104 || dst == vcc) &&
                    a.written[exec] && a.written[exec+1] && prev[exec/2])
                    node.covers.set(dst/2);
                if (d.opcode == 4 && src < 128 && !(src&1) && prev[src/2])
                    node.covers.set(dst/2);
            }
        }
        if (ctrl.action == FlowAction::End) continue;
        if (ctrl.target < next || ctrl.target > ir.ops.size()) return false;
        merge(ctrl.target,node);
        if (ctrl.target != j+1 && !(d.format == Format::Sopp && d.opcode == 2))
            merge(j+1,node);
    }
    return !state.back().dirty;
}

// TFE may leave the status word untouched on success. Require an adjacent
// zero initialization under the same EXEC. Only the low fault bit is legal:
// restrict the first use to AND 1, CMP_NE 0, CNDMASK with an independent
// replacement. The AND can overwrite the status itself, but not the
// sampled data. No side entry is allowed inside this window.
// Return the actual replacement operand, not a fixed instruction offset.
inline std::optional<U> Prove(const Frontend& ir, U i) {
    const auto& p = ir.program;
    if (i == 0 || i+4 >= p.instructions.size()) return {};
    const auto image = DecodeImage(p.instructions[i]);
    if (!image || image->opcode != 40 || !image->tfe || !image->lwe ||
        image->dmask != 1 || image->vdata >= 255) return {};
    const U data = image->vdata, status = data+1;
    if (status >= image->vaddr && status < image->vaddr+3u) return {};
    Registers pending;
    pending.set(vgpr+data).set(vgpr+status).set(exec).set(exec+1);
    U at=i+1;
    while (at+3 < p.instructions.size() && p.instructions[at].format!=Format::Sopp) {
        switch (p.instructions[at].format) {
        case Format::Sop1: case Format::Sop2:
        case Format::Vop1: case Format::Vop2: case Format::Vop3:
            if (!Independent(ir,at,pending)) return {};
            break;
        default: return {};
        }
        ++at;
    }
    if (at+3 >= p.instructions.size()) return {};
    // A divergent PCF tap is also safe if clear, tap and all consumers
    // use precisely the same EXEC. The AND and select preserve inactive
    // destinations, and the comparison writes zero on inactive lanes.
    // Unrelated work may not change or consume this mask (Independent).
    const bool masked=ir.ops[i].masked;
    if (masked) {
        const auto& binding=ir.layout.bindings[ir.resources.uses[i].resource];
        if (!binding.image || binding.image->IsInactive() || !binding.image->sparse_depth_status)
            return {};
    }
    for (U j = i-1; j <= at+3; ++j) {
        const auto& c = p.control[j];
        if (c.action != FlowAction::Execute || c.target != j+1 ||
            ir.analysis.pc[j].written[exec] || ir.analysis.pc[j].written[exec+1]) return {};
        const bool compare=j==at+2;
        const bool vector=j==i-1 || j==i || j==at+1 || j==at+3;
        if (ir.ops[j].masked != (masked && vector) ||
            ir.ops[j].mask_test != (masked && compare)) return {};
    }
    for (U j = 0; j < p.control.size(); ++j) {
        const U t = p.control[j].target;
        if (t != j+1 && t >= i && t <= at+3) return {};
    }
    const auto& clear = p.instructions[i-1];
    const auto& wait = p.instructions[at];
    const auto& mask = p.instructions[at+1];
    const auto& cmp = p.instructions[at+2];
    const auto& select = p.instructions[at+3];
    const U flag = (mask.lo>>17)&255;
    const U replacement = (select.hi>>9)&511;
    if (clear.format != Format::Vop1 || clear.opcode != 1 || (clear.lo&511) != 128 ||
        ((clear.lo>>17)&255) != status ||
        wait.format != Format::Sopp || wait.opcode != 12 || (wait.lo&15) != 0 ||
        mask.format != Format::Vop2 || mask.opcode != 27 || (mask.lo&511) != 129 ||
        ((mask.lo>>9)&255) != status || flag == data ||
        cmp.format != Format::Vopc || cmp.opcode != 197 || (cmp.lo&511) != 128 ||
        ((cmp.lo>>9)&255) != flag ||
        select.format != Format::Vop3 || select.opcode != 256 ||
        (select.lo & 0x3ff00) || (select.hi>>27) || (select.hi&511) != vgpr+data ||
        ((select.hi>>18)&511) != vcc || replacement == vgpr+data ||
        replacement == vgpr+status || (select.lo&255) == data || (select.lo&255) == status)
        return {};
    if (!NoReuse(ir,i,vgpr+data,at+4)) return {};
    return replacement;
}

} // namespace armgt::direct::lower::sparse
