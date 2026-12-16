#include <armgt/direct/flow.hpp>

#include <array>
#include <limits>
#include <utility>

namespace armgt::direct {
namespace {

using U = std::uint32_t;
constexpr U absent = std::numeric_limits<U>::max();

bool End(const Instruction& inst) {
    return inst.format == Format::Sopp && inst.opcode == 1;
}
bool Unconditional(const Instruction& inst) {
    return inst.format == Format::Sopp && inst.opcode == 2;
}
bool Branch(const Instruction& inst) {
    return inst.format == Format::Sopp &&
           (inst.opcode == 2 || (inst.opcode >= 4 && inst.opcode <= 9));
}

struct Region {
    U end;  // exclusive
    bool loop;
    bool exit;
    bool else_arm{};
};

} // namespace

Program AnalyzeFlow(std::span<const U> code) {
    const auto fail = [](FlowError error, U pc) {
        return Program{error, pc, {}, {}, 0};
    };
    if (code.empty() || code.size() > kMaxProgramWords) return fail(FlowError::Size, 0);

    Program result;
    auto& instructions = result.instructions;
    auto& control = result.control;
    std::vector<U> index(code.size(), absent);
    instructions.reserve(code.size());
    for (U pc = 0; pc < code.size();) {
        auto inst = Decode(code, pc);
        if (!inst) return fail(FlowError::Encoding, pc);
        // Only direct branches, NOP, WAITCNT and ENDPGM are supported.
        // Never treat fork, indirect jumps or a trap as fall-through.
        const U op = inst->opcode;
        if ((inst->format == Format::Sopp && op > 9 && op != 12) ||
            (inst->format == Format::Sop1 && op >= 31 && op <= 34) ||
            (inst->format == Format::Sop2 && op == 43) ||
            (inst->format == Format::Sopk && op == 17))
            return fail(FlowError::UnsupportedControl, pc);
        index[pc] = static_cast<U>(instructions.size());
        instructions.push_back(*inst);
        pc += inst->words;
    }

    const U count = static_cast<U>(instructions.size());
    if (!End(instructions.back())) return fail(FlowError::Unterminated, instructions.back().pc);
    control.resize(count);
    std::vector<U> loop_end(count, absent);
    for (U i = 0; i < count; ++i) {
        const auto& inst = instructions[i];
        control[i].target = i + 1;
        if (End(inst)) {
            control[i].action = FlowAction::End;
            control[i].target = count;
        }
        if (!Branch(inst)) continue;
        const auto dest = static_cast<std::int32_t>(inst.pc + 1) +
                          static_cast<std::int16_t>(inst.lo & 0xffffu);
        if (dest < 0 || static_cast<U>(dest) >= index.size() || index[dest] == absent)
            return fail(FlowError::BranchTarget, inst.pc);
        const U target = index[dest];
        control[i].target = target;
        if (target <= i) {
            if (target == i || loop_end[target] != absent)
                return fail(FlowError::Unstructured, inst.pc);
            loop_end[target] = i + 1;
            ++result.loops;
        }
    }

    // Reject data islands instead of treating embedded words as shader code.
    std::vector<bool> reached(count);
    std::vector<U> work{0};
    reached[0] = true;
    const auto visit = [&](U i) {
        if (i < count && !reached[i]) {
            reached[i] = true;
            work.push_back(i);
        }
    };
    for (std::size_t n = 0; n < work.size(); ++n) {
        const U i = work[n];
        visit(control[i].target);
        if (Branch(instructions[i]) && !Unconditional(instructions[i])) visit(i + 1);
    }
    if (work.size() != count) {
        for (U i = 0; i < count; ++i)
            if (!reached[i]) return fail(FlowError::Unreachable, instructions[i].pc);
    }

    // Use a single linear structured walk. Reject crossing intervals instead
    // of falling back to a switch on a mutable program counter in every pixel.
    std::array<Region, kMaxNesting + 1> stack{};
    stack[0].end = count;
    unsigned depth = 0;
    for (U i = 0; i < count; ++i) {
        const auto& inst = instructions[i];
        auto& step = control[i];
        while (depth && stack[depth].end == i && !stack[depth].loop) {
            ++step.close;
            --depth;
        }
        if (loop_end[i] != absent) {
            if (loop_end[i] > stack[depth].end) return fail(FlowError::Unstructured, inst.pc);
            if (depth == kMaxNesting) return fail(FlowError::Nesting, inst.pc);
            stack[++depth] = Region{loop_end[i], true, false};
            step.loop = true;
        }
        if (!Branch(inst)) continue;
        const U target = step.target;
        if (target <= i) {
            if (!depth || !stack[depth].loop || stack[depth].end != i + 1)
                return fail(FlowError::Unstructured, inst.pc);
            if (Unconditional(inst) && !stack[depth].exit)
                return fail(FlowError::NoExit, inst.pc);
            step.action = FlowAction::BackEdge;
            --depth;
        } else if (target == i + 1) {
            step.action = FlowAction::Pass;
        } else if (stack[depth].loop && target == stack[depth].end) {
            step.action = FlowAction::BreakIf;
            stack[depth].exit = true;
        } else if (Unconditional(inst)) {
            // The final unconditional branch in a then-arm skips the else-arm.
            if (!depth || stack[depth].loop || stack[depth].else_arm || stack[depth].end != i + 1)
                return fail(FlowError::Unstructured, inst.pc);
            const auto& parent = stack[depth - 1];
            U close = target;
            if (target > parent.end) {
                // Nested then-arms can all branch to the same merge. Close
                // the inner else just before the enclosing arm's identical
                // jump. Preserve both original targets for CFG liveness.
                if (parent.loop || parent.else_arm ||
                    parent.end <= i + 2 || !Unconditional(instructions[parent.end - 1]) ||
                    control[parent.end - 1].target != target)
                    return fail(FlowError::Unstructured, inst.pc);
                close = parent.end - 1;
            }
            stack[depth].else_arm = true;
            stack[depth].end = close;
            step.action = FlowAction::Else;
        } else {
            if (target > stack[depth].end) return fail(FlowError::Unstructured, inst.pc);
            if (depth == kMaxNesting) return fail(FlowError::Nesting, inst.pc);
            stack[++depth] = Region{target, false, false};
            step.action = FlowAction::SkipIf;
        }
    }
    if (depth) return fail(FlowError::Unstructured, instructions.back().pc);
    return result;
}

} // namespace armgt::direct
