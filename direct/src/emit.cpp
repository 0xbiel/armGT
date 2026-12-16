#include "lower.hpp"

#include <algorithm>
#include <charconv>
#include <limits>
#include <utility>

namespace armgt::direct::lower {
namespace {

bool Identifier(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_';
}

// Expressions are produced only by our emitters. Reserve sN, vN and scc for
// register references. Match complete identifiers so s10 never aliases s1.
Registers Reads(std::string_view expr) {
    Registers refs;
    for (std::size_t i = 0; i < expr.size();) {
        if (!Identifier(expr[i])) { ++i; continue; }
        const auto first = i++;
        while (i < expr.size() && Identifier(expr[i])) ++i;
        const auto word = expr.substr(first, i - first);
        if (word == "scc") refs.set(scc);
        else if (word.starts_with("lds")) {
            U n{};
            const auto end = word.data() + word.size();
            const auto parsed = std::from_chars(word.data() + 3, end, n);
            if (parsed.ec == std::errc{} && parsed.ptr == end && n < vgpr-spill)
                refs.set(spill+n);
        }
        else if (word.size() >= 2 && (word[0] == 's' || word[0] == 'v')) {
            U n{};
            const auto end = word.data() + word.size();
            const auto parsed = std::from_chars(word.data() + 1, end, n);
            if (parsed.ec == std::errc{} && parsed.ptr == end && n < (word[0]=='s' ? 128u : 256u))
                refs.set(word[0]=='s' ? n : vgpr+n);
        }
    }
    return refs;
}

Text Condition(U op) {
    switch (op) {
    case 2: return "true";
    case 4: return "!scc";
    case 5: return "scc";
    case 6: return "((s106|s107)==0u)";
    case 7: return "((s106|s107)!=0u)";
    case 8: return "((s126|s127)==0u)";
    case 9: return "((s126|s127)!=0u)";
    default: return {};
    }
}

} // namespace

Analysis Analyze(const Program& program, const std::vector<Operation>& ops) {
    const auto count = ops.size();
    Analysis analysis;
    auto& pc = analysis.pc;
    auto& inputs = analysis.inputs;
    pc.resize(count + 1);
    inputs.reserve(count * 2);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& op = ops[i];
        auto& step = pc[i];
        step.first = inputs.size();
        for (const auto& w : op.writes) {
            step.written.set(w.dst);
            inputs.push_back(Reads(w.expr));
        }
        step.setup = Reads(op.setup);
        step.condition = Reads(op.effect);
        const auto action = program.control[i].action;
        if (action == FlowAction::SkipIf || action == FlowAction::BreakIf || action == FlowAction::BackEdge)
            step.condition |= Reads(Condition(program.instructions[i].opcode));
    }
    // Backward liveness with an explicit work list. Only changed inputs flow
    // around back edges. A chain of dead SMRD / scalar descriptor arithmetic
    // then disappears before the Metal compiler ever sees it.
    std::vector<U> head(count+1, ~0u), links(count);
    for (U i = 0; i < count; ++i) {
        const U t = program.control[i].target;
        if (t != i+1) {
            links[i] = head[t];
            head[t] = i;
        }
    }
    std::vector<U> work;
    work.reserve(count);
    std::vector<bool> queued(count, true);
    for (U i = 0; i < count; ++i) work.push_back(i);
    const auto enqueue = [&](U i) {
        if (!queued[i]) {
            queued[i] = true;
            work.push_back(i);
        }
    };
    while (!work.empty()) {
        const U i = work.back();
        work.pop_back();
        queued[i] = false;
        auto& step = pc[i];
        const auto& inst = program.instructions[i];
        const auto& op = ops[i];
        const auto& ctrl = program.control[i];
        Registers live = pc[ctrl.target].needed;
        if (ctrl.action != FlowAction::End &&
            !(inst.format == Format::Sopp && inst.opcode == 2))
            live |= pc[i+1].needed;
        step.live = live & step.written;
        Registers needed = (op.masked ? live : (live & ~step.written)) | step.condition;
        if (step.live.any() || !op.effect.empty()) {
            needed |= step.setup;
            if (op.masked) needed.set(exec).set(exec+1);
            for (std::size_t j=0; j<op.writes.size(); ++j)
                if (step.live[op.writes[j].dst]) needed |= inputs[step.first+j];
        }
        if (needed == step.needed) continue;
        step.needed = needed;
        if (i > 0) enqueue(i-1);
        for (auto prev=head[i]; prev!=~0u; prev=links[prev]) enqueue(prev);
    }
    for (U i=0; i<count; ++i) {
        const auto& step = pc[i];
        analysis.registers |= step.needed | step.live;
        analysis.removed += static_cast<U>(ops[i].writes.size() - step.live.count());
        analysis.retained += static_cast<U>(step.live.count());
    }
    return analysis;
}

namespace {
void Statements(Text& out, const Instruction& ins, const Operation& op, const Access& step,
                const Registers* reads) {
    if (step.live.none() && op.effect.empty()) return;
    if (op.masked && IsQuadBroadcast(ins)) {
        // Every invocation must reach the shuffle, including helpers.
        // Apply the write mask only after the convergent operation.
        const auto& w=op.writes.front();
        out+="{\nconst uint moved="+w.expr+";\nif((s126|s127)!=0u)"+Name(w.dst)+"=moved;\n}\n";
        return;
    }
    if (op.masked) out += "if((s126|s127)!=0u)";
    Registers written, save;
    for (std::size_t j=0; j<op.writes.size(); ++j) {
        const auto dst_reg = op.writes[j].dst;
        if (!step.live[dst_reg]) continue;
        if ((written & reads[j]).any()) save.set(dst_reg);
        written.set(dst_reg);
    }
    const bool scope = op.masked || save.any() || !op.setup.empty();
    if (scope) out += "{\n";
    out += op.setup;
    for (const auto& w : op.writes)
        if (save[w.dst]) out += "const auto old_" + Name(w.dst) + "=" + w.expr + ";\n";
    for (const auto& w : op.writes) {
        if (!step.live[w.dst]) continue;
        const auto name = Name(w.dst);
        out += name + "=";
        if (save[w.dst]) out += "old_" + name;
        else out += w.expr;
        out += ";\n";
    }
    out += op.effect;
    if (scope) out += "}\n";
}

} // namespace

Text Emit(const Program& program, const std::vector<Operation>& ops, const Analysis& analysis,
          bool returns_value) {
    Text out;
    out.reserve(ops.size() * 48);
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const auto& inst = program.instructions[i];
        const auto& ctrl = program.control[i];
        const auto& step = analysis.pc[i];
        for (U j=0; j<ctrl.close; ++j) out += "}\n";
        if (ctrl.loop) out += "do{\n";
        Statements(out, inst, ops[i], step,
                   ops[i].writes.empty() ? nullptr : &analysis.inputs[step.first]);
        switch (ctrl.action) {
        case FlowAction::SkipIf: {
            auto cond=Condition(inst.opcode ^ 1);
            if (ops[i].quad_vote) cond="quad_any("+cond+")";
            out += "if(" + cond + "){\n";
            break;
        }
        case FlowAction::Else: out += "}else{\n"; break;
        case FlowAction::BreakIf: out += "if(" + Condition(inst.opcode) + ")break;\n"; break;
        case FlowAction::BackEdge: out += "}while(" + Condition(inst.opcode) + ");\n"; break;
        case FlowAction::End: out += returns_value ? "return result;\n" : "return;\n"; break;
        default: break;
        }
    }
    return out;
}

} // namespace armgt::direct::lower
