#pragma once
#include "bindings.hpp"

#include <armgt/direct/vector.hpp>
#include <bitset>

namespace armgt::direct::lower {
// Does the saved mask at the issue cover every issuing lane?
// Track pairs known to be subsets of the saved mask. A comparison can only
// clear active lanes, a mask save also narrows EXEC, and joins intersect facts.
inline bool SavedCovers(const Frontend& ir, U issue, U saved) {
    const auto& p = ir.program;
    const auto& pc = ir.analysis.pc;
    U first = issue;
    while (first && !pc[first-1].written[saved] && !pc[first-1].written[saved+1]) --first;
    if (!first || first >= issue) return false;
    const auto& save = p.instructions[first-1];
    if (!pc[first-1].written[saved] || !pc[first-1].written[saved+1] ||
        !pc[first-1].written[exec] || !pc[first-1].written[exec+1] ||
        save.format != Format::Sop1 || save.opcode != 36 ||
        ((save.lo>>16)&127) != saved || p.control[first-1].action != FlowAction::Execute)
        return false;
    for (U j = 0; j < p.control.size(); ++j) {
        const U t = p.control[j].target;
        if ((j < first-1 || j >= issue) && t >= first && t <= issue) return false;
    }

    using Masks = std::bitset<64>;
    struct Node { Masks subset{}; bool seen{}, queued{}; };
    std::vector<Node> state(issue-first+1);
    std::vector<U> work;
    const auto merge = [&](U j, Masks facts) {
        if (j < first || j > issue) return;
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
        if (j == issue) continue;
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


} // namespace armgt::direct::lower

