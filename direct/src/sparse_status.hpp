#pragma once
#include "bindings.hpp"

#include <armgt/direct/vector.hpp>
#include <bitset>

namespace armgt::direct::lower::sparse {

// Can every lane active at the sample be proved active at MOV_B64 EXEC,saved?
// Track pairs known to be subsets of the saved mask. A comparison can only
// clear active lanes, a mask save also narrows EXEC, and joins intersect facts.
inline bool Restores(const Frontend& ir, U sample, U restore) {
    const auto& p = ir.program;
    const auto& pc = ir.analysis.pc;
    const auto& mov = p.instructions[restore];
    const U saved = mov.lo & 255;
    if (mov.format != Format::Sop1 || mov.opcode != 4 || ((mov.lo>>16)&127) != exec ||
        saved >= 104 || (saved&1)) return false;

    U first = restore;
    while (first && !pc[first-1].written[saved] && !pc[first-1].written[saved+1]) --first;
    if (!first || first >= sample) return false;
    const auto& save = p.instructions[first-1];
    if (save.format != Format::Sop1 || save.opcode != 36 ||
        ((save.lo>>16)&127) != saved || p.control[first-1].action != FlowAction::Execute)
        return false;
    for (U j = 0; j < p.control.size(); ++j) {
        const U t = p.control[j].target;
        if ((j < first-1 || j >= sample) && t >= first && t <= sample) return false;
    }

    using Masks = std::bitset<64>;
    struct Node { Masks subset{}; bool seen{}, queued{}; };
    std::vector<Node> state(sample-first+1);
    std::vector<U> work;
    const auto merge = [&](U j, Masks facts) {
        if (j < first || j > sample) return;
        auto& node = state[j-first];
        if (node.seen && (node.subset & facts) == node.subset) return;
        node.subset = node.seen ? node.subset & facts : facts;
        node.seen = true;
        if (!node.queued) { node.queued = true; work.push_back(j); }
    };
    merge(first, Masks{}.set(exec/2).set(saved/2));
    while (!work.empty()) {
        const U j = work.back();
        work.pop_back();
        auto& node = state[j-first];
        node.queued = false;
        if (j == sample) continue;
        const auto& d = p.instructions[j];
        const auto& ctrl = p.control[j];
        auto next = node.subset;
        for (const auto& w : ir.ops[j].writes)
            if (w.dst < 128) next.reset(w.dst/2);
        const U dst = (d.lo>>16)&127, lhs = d.lo&255;
        const bool contained = lhs < 128 && !(lhs&1) && node.subset[lhs/2];
        // A folded lane loop retains its original instruction words, but its
        // interior operations no longer write any scalar registers.
        const bool writes_pair = pc[j].written[dst] && pc[j].written[dst+1];
        const bool writes_exec = pc[j].written[exec] && pc[j].written[exec+1];
        if (writes_pair && writes_exec && d.format == Format::Sop1 && d.opcode == 36 &&
            node.subset[exec/2]) {
            next.set(exec/2).set(dst/2);
        } else if (((d.format == Format::Sop1 && d.opcode == 4) ||
                    (d.format == Format::Sop2 && (d.opcode == 15 || d.opcode == 21))) &&
                   writes_pair && contained) {
            next.set(dst/2);
        } else if (writes_exec && d.format == Format::Vopc && node.subset[exec/2]) {
            const auto v = DecodeVector(d);
            if (v && v->writes_exec) next.set(exec/2);
        }
        merge(ctrl.target, next);
        if (ctrl.action != FlowAction::End && !(d.format == Format::Sopp && d.opcode == 2))
            merge(j+1, next);
    }
    return state.back().seen && state.back().subset[exec/2];
}

// After selecting a fallback on fault, neither the failed comparison's data
// nor upper status bits may reach a live read. A masked overwrite kills the
// original value only if its EXEC covers every lane of the original sample.
inline bool NoReuse(const Frontend& ir, U sample, U data) {
    const auto& pc = ir.analysis.pc;
    Registers dirty;
    dirty.set(data).set(data+1);
    bool restored = false;
    for (U j = sample+5; j < ir.ops.size(); ++j) {
        const auto& a = pc[j];
        dirty &= a.needed;
        if (dirty.none()) return true;
        const auto& op = ir.ops[j];
        if (ir.program.control[j].action != FlowAction::Execute ||
            ((a.condition | a.setup) & dirty).any()) return false;
        for (U k = 0; k < op.writes.size(); ++k)
            if (a.live[op.writes[k].dst] && (ir.analysis.inputs[a.first+k] & dirty).any())
                return false;
        if (a.written[exec] || a.written[exec+1]) {
            if (restored || !Restores(ir, sample, j)) return false;
            restored = true;
        }
        dirty &= ~a.written;
        if (dirty.none()) return true;
    }
    return false;
}

// TFE may leave the status word untouched on success. Require an adjacent
// zero initialization under the same EXEC. Only the low fault bit is legal:
// restrict the first use to AND 1, CMP_NE 0, CNDMASK with an independent
// replacement. No side entry is allowed inside this window.
inline bool Prove(const Frontend& ir, U i) {
    const auto& p = ir.program;
    if (i == 0 || i+4 >= p.instructions.size()) return false;
    const auto image = DecodeImage(p.instructions[i]);
    if (!image || image->opcode != 40 || !image->tfe || !image->lwe ||
        image->dmask != 1 || image->vdata >= 255) return false;
    const U data = image->vdata, status = data+1;
    if (status >= image->vaddr && status < image->vaddr+3u) return false;
    for (U j = i-1; j <= i+4; ++j) {
        const auto& c = p.control[j];
        if (c.action != FlowAction::Execute || c.target != j+1 ||
            ir.ops[j].masked || ir.ops[j].mask_test) return false;
    }
    for (U j = 0; j < p.control.size(); ++j) {
        const U t = p.control[j].target;
        if (t != j+1 && t >= i && t <= i+4) return false;
    }
    const auto& clear = p.instructions[i-1];
    const auto& wait = p.instructions[i+1];
    const auto& mask = p.instructions[i+2];
    const auto& cmp = p.instructions[i+3];
    const auto& select = p.instructions[i+4];
    const U flag = (mask.lo>>17)&255;
    const U replacement = (select.hi>>9)&511;
    if (clear.format != Format::Vop1 || clear.opcode != 1 || (clear.lo&511) != 128 ||
        ((clear.lo>>17)&255) != status ||
        wait.format != Format::Sopp || wait.opcode != 12 || (wait.lo&15) != 0 ||
        mask.format != Format::Vop2 || mask.opcode != 27 || (mask.lo&511) != 129 ||
        ((mask.lo>>9)&255) != status || flag == data || flag == status ||
        cmp.format != Format::Vopc || cmp.opcode != 197 || (cmp.lo&511) != 128 ||
        ((cmp.lo>>9)&255) != flag ||
        select.format != Format::Vop3 || select.opcode != 256 ||
        (select.lo & 0x3ff00) || (select.hi>>27) || (select.hi&511) != vgpr+data ||
        ((select.hi>>18)&511) != vcc || replacement == vgpr+data ||
        replacement == vgpr+status || (select.lo&255) == data || (select.lo&255) == status)
        return false;
    return NoReuse(ir,i,vgpr+data);
}

} // namespace armgt::direct::lower::sparse
