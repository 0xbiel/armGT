#include "armgt/metal_shader_buffer_bounds.hpp"

#include "metal_spirv_module.h"
#include <spirv-tools/optimizer.hpp>
#include <spirv_cross/GLSL.std.450.h>
#include <spirv_cross/spirv.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace armgt {
namespace {

using namespace spirv;

enum class Access { None, Target, Flat };

struct BufferRoot {
    Id variable;
    Id element;
};

std::optional<BufferRoot> FindDwordBuffer(const Module& module, Id set, Id binding) {
    const auto root = DescriptorVariable(module, set, binding);
    if (!root) return std::nullopt;
    const auto* variable = module.Definition(root, SpvOpVariable);
    if (!variable || variable->words[3] != SpvStorageClassStorageBuffer) return std::nullopt;
    const auto* pointer = module.Definition(variable->type, SpvOpTypePointer);
    if (!pointer || pointer->words[2] != SpvStorageClassStorageBuffer) return std::nullopt;
    const auto* structure = module.Definition(pointer->words[3], SpvOpTypeStruct);
    if (!structure || structure->words.size() != 3) return std::nullopt;
    const auto* array = module.Definition(structure->words[2], SpvOpTypeRuntimeArray);
    if (!array || module.ScalarType(array->words[2]) != Scalar::Bits32) return std::nullopt;

    bool stride_four = false;
    bool offset_zero = false;
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpDecorate && i.words.size() == 4 && i.words[1] == array->result &&
            i.words[2] == SpvDecorationArrayStride) stride_four = i.words[3] == 4;
        if (i.Op() == SpvOpMemberDecorate && i.words.size() == 5 && i.words[1] == structure->result &&
            i.words[2] == 0 && i.words[3] == SpvDecorationOffset) offset_zero = i.words[4] == 0;
    }
    if (!stride_four || !offset_zero) return std::nullopt;
    return BufferRoot{root, array->words[2]};
}

struct BufferAccesses {
    std::vector<Access> chains;
    std::vector<bool> target_lengths;
    std::vector<bool> length_checks;
};

std::optional<BufferAccesses> FindBufferAccesses(const Module& module, BufferRoot target,
                                                  std::optional<BufferRoot> flat) {
    const auto ids = module.definitions.size();
    BufferAccesses accesses{std::vector<Access>(ids), std::vector<bool>(ids), std::vector<bool>(ids)};
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpArrayLength && i.words[3] == target.variable) {
            const auto* type = module.Definition(i.type, SpvOpTypeInt);
            if (i.words[4] != 0 || !type || type->words[2] != 32 || type->words[3] != 0) return std::nullopt;
            accesses.target_lengths[i.result] = true;
        }
        if ((i.Op() != SpvOpAccessChain && i.Op() != SpvOpInBoundsAccessChain) || i.words.size() < 4) continue;
        const auto base = i.words[3];
        const auto* buffer = base == target.variable ? &target : flat && base == flat->variable ? &*flat : nullptr;
        if (!buffer) continue;
        if (i.words.size() != 6) return std::nullopt;
        const auto* member = module.Definition(i.words[4], SpvOpConstant);
        const auto* pointer = module.Definition(i.type, SpvOpTypePointer);
        if (!member || member->words.size() != 4 || member->words[3] != 0 || !pointer ||
            pointer->words[2] != SpvStorageClassStorageBuffer || pointer->words[3] != buffer->element) {
            return std::nullopt;
        }
        accesses.chains[i.result] = buffer == &target ? Access::Target : Access::Flat;
    }
    // Inspect typed operands so literal words that happen to match a pointer ID are harmless.
    // An array length may only be observed by a direct unsigned index check.
    // Proving coverage of its index makes that check invariant under truncation.
    std::vector<bool> checked_lengths(ids);
    for (const auto& i : module.instructions) {
        for (const auto operand : i.id_operands) {
            const auto ref = i.words[operand];
            if (ref == target.variable || (flat && ref == flat->variable)) {
                if (i.Op() == SpvOpEntryPoint || i.Op() == SpvOpName || i.Op() == SpvOpDecorate) continue;
                if (operand != 3 || (accesses.chains[i.result] == Access::None &&
                                     !accesses.target_lengths[i.result])) return std::nullopt;
            } else if (accesses.chains[ref] != Access::None) {
                if (i.Op() == SpvOpName || i.Op() == SpvOpDecorate) continue;
                if (i.Op() != SpvOpLoad || operand != 3 || module.ScalarType(i.type) != Scalar::Bits32) {
                    return std::nullopt;
                }
            } else if (accesses.target_lengths[ref]) {
                if (i.Op() != SpvOpULessThan || operand != 4 || module.ScalarType(i.type) != Scalar::Boolean) {
                    return std::nullopt;
                }
                accesses.length_checks[i.result] = true;
                checked_lengths[ref] = true;
            }
        }
    }
    if (checked_lengths != accesses.target_lengths) return std::nullopt;
    return accesses;
}

struct Block {
    std::span<const Instruction> instructions;
    std::vector<Id> predecessors;
    bool reaches_access = false;
    Id merge_opaque_load = 0;
};

struct ControlFlow {
    std::vector<Block> blocks;
    Id entry = 0;
};

Id FindOpaqueLoadMerge(const ControlFlow& flow, const BufferAccesses& accesses, const Block& block) {
    if (block.instructions.size() < 2 || block.instructions.back().Op() != SpvOpBranchConditional) return 0;
    const auto& selection = block.instructions[block.instructions.size() - 2];
    if (selection.Op() != SpvOpSelectionMerge) return 0;
    const auto merge = selection.words[1];
    const auto branch = block.instructions.back().words;
    const auto& yes = flow.blocks[branch[2]];
    const auto& no = flow.blocks[branch[3]];
    const auto& next = flow.blocks[merge];
    if (yes.predecessors.size() != 1 || no.predecessors.size() != 1 || next.predecessors.size() != 2 ||
        yes.instructions.size() != 3 || no.instructions.size() != 1 || next.instructions.size() < 2) return 0;
    const auto& chain = yes.instructions[0];
    const auto& load = yes.instructions[1];
    if ((chain.Op() != SpvOpAccessChain && chain.Op() != SpvOpInBoundsAccessChain) ||
        accesses.chains[chain.result] == Access::Flat || load.Op() != SpvOpLoad || load.words[3] != chain.result ||
        yes.instructions.back().Op() != SpvOpBranch || yes.instructions.back().words[1] != merge ||
        no.instructions.back().Op() != SpvOpBranch || no.instructions.back().words[1] != merge) return 0;
    if (accesses.chains[chain.result] == Access::Target &&
        !std::ranges::any_of(block.instructions, [&](const Instruction& i) {
            return accesses.length_checks[i.result] && i.words[3] == chain.words[5];
        })) return 0;
    const auto& phi = next.instructions.front();
    if (phi.Op() != SpvOpPhi || phi.words.size() != 7 || next.instructions[1].Op() == SpvOpPhi) return 0;
    const auto yes_value = phi.words[4] == branch[2] ? phi.words[3] : phi.words[6] == branch[2] ? phi.words[5] : 0;
    if (yes_value != load.result) return 0;
    // Discarding both paths' load result is conservative and avoids forking for each unrelated check.
    return merge;
}

std::optional<ControlFlow> FindControlFlow(const Module& module, const BufferAccesses& accesses) {
    ControlFlow flow{std::vector<Block>(module.definitions.size())};
    const std::span instructions{module.instructions};
    std::vector<Id> active;
    Id function = 0;
    Id entry_point = 0;
    for (std::size_t i = 0; i < instructions.size(); ++i) {
        const auto& instruction = instructions[i];
        if (instruction.Op() == SpvOpEntryPoint) {
            if (entry_point) return std::nullopt;
            entry_point = instruction.words[2];
        } else if (instruction.Op() == SpvOpFunction) {
            if (function) return std::nullopt;
            function = instruction.result;
        } else if (instruction.Op() == SpvOpLabel) {
            const auto label = instruction.result;
            if (!flow.entry) flow.entry = label;
            const auto start = i + 1;
            while (i + 1 < instructions.size() && instructions[i + 1].Op() != SpvOpLabel &&
                   instructions[i + 1].Op() != SpvOpFunctionEnd) {
                ++i;
                if (accesses.chains[instructions[i].result] == Access::Target ||
                    accesses.length_checks[instructions[i].result]) active.push_back(label);
            }
            if (i < start) return std::nullopt;
            auto& block = flow.blocks[label];
            block.instructions = instructions.subspan(start, i - start + 1);
            const auto& end = instructions[i];
            if (end.Op() == SpvOpBranch) {
                flow.blocks[end.words[1]].predecessors.push_back(label);
            } else if (end.Op() == SpvOpBranchConditional) {
                flow.blocks[end.words[2]].predecessors.push_back(label);
                flow.blocks[end.words[3]].predecessors.push_back(label);
            } else if (end.Op() != SpvOpReturn && end.Op() != SpvOpKill && end.Op() != SpvOpUnreachable &&
                       end.Op() != SpvOpTerminateInvocation) {
                return std::nullopt;
            }
        }
    }
    if (!flow.entry || function != entry_point) return std::nullopt;
    for (auto& block : flow.blocks) block.merge_opaque_load = FindOpaqueLoadMerge(flow, accesses, block);
    while (!active.empty()) {
        const auto label = active.back();
        active.pop_back();
        auto& block = flow.blocks[label];
        if (block.reaches_access) continue;
        block.reaches_access = true;
        active.insert(active.end(), block.predecessors.begin(), block.predecessors.end());
    }
    return flow;
}

enum class ValueKind { Unknown, Undefined, Bits, Boolean, Predicate, NegatedPredicate };

constexpr auto kNoFlatWord = std::numeric_limits<std::uint32_t>::max();

struct Value {
    ValueKind kind = ValueKind::Unknown;
    std::uint32_t word = 0;
    std::uint32_t flat_word = kNoFlatWord;

    bool operator==(const Value&) const = default;
    static Value Bits(std::uint32_t word) { return {ValueKind::Bits, word}; }
    static Value Boolean(bool value) { return {ValueKind::Boolean, value}; }
    static Value Undefined() { return {ValueKind::Undefined}; }

    Value Not() const {
        if (kind == ValueKind::Boolean) return Boolean(!word);
        if (kind == ValueKind::Predicate) return {ValueKind::NegatedPredicate, word};
        if (kind == ValueKind::NegatedPredicate) return {ValueKind::Predicate, word};
        return {};
    }
};

struct Path {
    Id next;
    Id predecessor = 0;
    std::vector<Value> values;
    std::unordered_map<Id, bool> facts;

    Value Resolve(Id id) const {
        const auto value = values[id];
        if (value.kind != ValueKind::Predicate && value.kind != ValueKind::NegatedPredicate) return value;
        const auto fact = facts.find(value.word);
        if (fact == facts.end()) return value;
        return Value::Boolean(fact->second != (value.kind == ValueKind::NegatedPredicate));
    }
};

struct FlatInputs {
    Words words;
    std::vector<bool> used;
    std::optional<MetalShaderFlatWord> single_word;

    Value Use(Value value) {
        if (value.flat_word != kNoFlatWord) {
            used[value.flat_word] = true;
            value.flat_word = kNoFlatWord;
        }
        return value;
    }
};

Value Evaluate(const Instruction& i, const Path& path, const BufferAccesses& accesses, FlatInputs& flat) {
    const auto v = [&](std::size_t position) { return flat.Use(path.Resolve(i.words[position])); };
    switch (i.Op()) {
    case SpvOpUndef: return Value::Undefined();
    case SpvOpAccessChain:
    case SpvOpInBoundsAccessChain:
        if (accesses.chains[i.result] != Access::None) return v(5);
        return {};
    case SpvOpLoad:
        if (accesses.chains[i.words[3]] == Access::Flat) {
            const auto index = v(3);
            if (flat.single_word && index.kind == ValueKind::Bits && index.word == flat.single_word->offset) {
                return Value::Bits(flat.single_word->value);
            }
            if (index.kind == ValueKind::Bits && index.word < flat.words.size()) {
                return {ValueKind::Bits, flat.words[index.word], index.word};
            }
        }
        return {};
    case SpvOpBitcast:
    case SpvOpCopyObject: return path.Resolve(i.words[3]);
    case SpvOpLogicalNot: return v(3).Not();
    case SpvOpLogicalAnd:
    case SpvOpLogicalOr: {
        const bool disjunction = i.Op() == SpvOpLogicalOr;
        const auto a = v(3), b = v(4);
        if (a.kind == ValueKind::Boolean) return bool(a.word) == disjunction ? a : b;
        if (b.kind == ValueKind::Boolean) return bool(b.word) == disjunction ? b : a;
        if (a == b) return a;
        if ((a.kind == ValueKind::Predicate || a.kind == ValueKind::NegatedPredicate) && a == b.Not()) {
            return Value::Boolean(disjunction);
        }
        return {};
    }
    case SpvOpSelect: {
        const auto condition = v(3), yes = v(4), no = v(5);
        if (condition.kind == ValueKind::Boolean) return condition.word ? yes : no;
        if (yes == no) return yes;
        if (yes == Value::Boolean(true) && no == Value::Boolean(false)) return condition;
        if (yes == Value::Boolean(false) && no == Value::Boolean(true)) return condition.Not();
        return {};
    }
    case SpvOpExtInst:
        if (i.extended_set == SPV_EXT_INST_TYPE_GLSL_STD_450 && i.words[4] == GLSLstd450SMin) {
            const auto a = v(5), b = v(6);
            if (a.kind == ValueKind::Bits && b.kind == ValueKind::Bits) {
                return std::bit_cast<std::int32_t>(a.word) < std::bit_cast<std::int32_t>(b.word) ? a : b;
            }
        }
        return {};
    case SpvOpIAdd: case SpvOpISub: case SpvOpIMul: case SpvOpBitwiseAnd:
    case SpvOpShiftLeftLogical: case SpvOpShiftRightLogical:
    case SpvOpIEqual: case SpvOpINotEqual: case SpvOpULessThan:
    case SpvOpUGreaterThan: case SpvOpUGreaterThanEqual: break;
    default: return {};
    }
    const auto a = v(3), b = v(4);
    if (a.kind != ValueKind::Bits || b.kind != ValueKind::Bits) return {};
    switch (i.Op()) {
    case SpvOpIAdd: return Value::Bits(a.word + b.word);
    case SpvOpISub: return Value::Bits(a.word - b.word);
    case SpvOpIMul: return Value::Bits(a.word * b.word);
    case SpvOpBitwiseAnd: return Value::Bits(a.word & b.word);
    case SpvOpShiftLeftLogical: return b.word < 32 ? Value::Bits(a.word << b.word) : Value::Undefined();
    case SpvOpShiftRightLogical: return b.word < 32 ? Value::Bits(a.word >> b.word) : Value::Undefined();
    case SpvOpIEqual: return Value::Boolean(a.word == b.word);
    case SpvOpINotEqual: return Value::Boolean(a.word != b.word);
    case SpvOpULessThan: return Value::Boolean(a.word < b.word);
    case SpvOpUGreaterThan: return Value::Boolean(a.word > b.word);
    case SpvOpUGreaterThanEqual: return Value::Boolean(a.word >= b.word);
    default: return {};
    }
}

std::optional<MetalShaderBufferExtent> Prove(const Module& module, const ControlFlow& flow,
                                             const BufferAccesses& accesses, Words flat_words,
                                             std::optional<MetalShaderFlatWord> single_word = std::nullopt) {
    std::vector<Value> initial(module.definitions.size());
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpConstant && module.ScalarType(i.type) == Scalar::Bits32 && i.words.size() == 4) {
            initial[i.result] = Value::Bits(i.words[3]);
        } else if (i.Op() == SpvOpConstantTrue || i.Op() == SpvOpConstantFalse) {
            initial[i.result] = Value::Boolean(i.Op() == SpvOpConstantTrue);
        }
    }
    std::vector<Path> paths;
    paths.push_back({flow.entry, 0, std::move(initial), {}});
    std::optional<std::uint64_t> extent;
    FlatInputs flat{flat_words, std::vector<bool>(flat_words.size()), single_word};
    std::uint32_t fresh_predicate = 0;
    std::size_t remaining_blocks = 8192;
    std::size_t remaining_instructions = 64 * 1024;
    std::vector<std::pair<Id, Value>> phis;
    // Treat unknown predicates as both paths. A budget failure abandons the whole proof.
    while (!paths.empty()) {
        auto path = std::move(paths.back());
        paths.pop_back();
        const auto& block = flow.blocks[path.next];
        if (!block.reaches_access) continue;
        if (!remaining_blocks || block.instructions.size() > remaining_instructions) return std::nullopt;
        --remaining_blocks;
        remaining_instructions -= block.instructions.size();
        phis.clear();
        std::size_t next = 0;
        for (const auto& i : block.instructions) {
            if (i.Op() != SpvOpPhi) break;
            if (!path.predecessor) {
                phis.emplace_back(i.result, Value{});
                ++next;
                continue;
            }
            const auto incoming = i.words.subspan(3);
            std::size_t edge = 0;
            while (edge < incoming.size() && incoming[edge + 1] != path.predecessor) edge += 2;
            if (edge == incoming.size()) return std::nullopt;
            phis.emplace_back(i.result, path.Resolve(incoming[edge]));
            ++next;
        }
        for (const auto& [id, value] : phis) path.values[id] = value;
        for (const auto& i : block.instructions.subspan(next)) {
            if (!i.result) continue;
            if (i.Op() == SpvOpPhi) return std::nullopt;
            const auto scalar = module.ScalarType(i.type);
            const auto length_check = accesses.length_checks[i.result];
            auto value = length_check ? Value::Boolean(true) : Evaluate(i, path, accesses, flat);
            if (value.kind == ValueKind::Unknown && std::ranges::any_of(i.id_operands, [&](auto offset) {
                    return path.Resolve(i.words[offset]).kind == ValueKind::Undefined;
                })) {
                value = Value::Undefined();
            }
            if (scalar == Scalar::Boolean && value.kind == ValueKind::Unknown) {
                value = {ValueKind::Predicate, ++fresh_predicate};
            }
            if (scalar == Scalar::Other && accesses.chains[i.result] == Access::None &&
                value.kind != ValueKind::Undefined) value = {};
            path.values[i.result] = value;
            if (accesses.chains[i.result] == Access::Target || length_check) {
                const auto index = flat.Use(length_check ? path.Resolve(i.words[3]) : value);
                if (index.kind != ValueKind::Bits ||
                    (length_check && index.word == std::numeric_limits<std::uint32_t>::max())) return std::nullopt;
                extent = std::max(extent.value_or(0), (std::uint64_t{index.word} + 1) * 4);
            }
        }
        const auto& end = block.instructions.back();
        path.predecessor = path.next;
        if (end.Op() == SpvOpBranch) {
            path.next = end.words[1];
            paths.push_back(std::move(path));
        } else if (end.Op() == SpvOpBranchConditional) {
            const auto condition = flat.Use(path.Resolve(end.words[1]));
            if (block.merge_opaque_load) {
                path.next = block.merge_opaque_load;
                path.predecessor = 0;
                paths.push_back(std::move(path));
            } else if (condition.kind == ValueKind::Boolean) {
                path.next = end.words[condition.word ? 2 : 3];
                paths.push_back(std::move(path));
            } else if (condition.kind == ValueKind::Predicate || condition.kind == ValueKind::NegatedPredicate ||
                       condition.kind == ValueKind::Undefined) {
                // Each fork copies the complete SSA value table. Abandon highly branching
                // proofs before their simultaneously live tables can dominate a frame.
                if (paths.size() >= 30) return std::nullopt;
                auto alternate = path;
                const bool inverted = condition.kind == ValueKind::NegatedPredicate;
                path.next = end.words[2];
                alternate.next = end.words[3];
                if (condition.kind != ValueKind::Undefined) {
                    path.facts[condition.word] = !inverted;
                    alternate.facts[condition.word] = inverted;
                }
                paths.push_back(std::move(path));
                paths.push_back(std::move(alternate));
            } else {
                return std::nullopt;
            }
        }
    }
    // A zero trip count may make all target accesses unreachable. A live
    // Metal binding still requires a nonzero length.
    if (!extent && single_word && flow.blocks[flow.entry].reaches_access) extent = sizeof(std::uint32_t);
    if (!extent) return std::nullopt;
    MetalShaderBufferExtent bound{*extent, {}};
    for (std::size_t offset = 0; offset < flat_words.size(); ++offset) {
        if (flat.used[offset]) bound.flat_words.push_back({static_cast<std::uint32_t>(offset), flat_words[offset]});
    }
    return bound;
}

bool ValidReadModuleHeader(Words spirv) {
    return spirv.size() >= 5 && spirv.size() <= 262144 && spirv[0] == SpvMagicNumber && spirv[3] <= 65536;
}

std::optional<MetalShaderBufferExtent> AnalyzeReadExtent(
    const Module& module, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    std::uint32_t flat_set, std::uint32_t flat_binding, Words flat_words, std::size_t loop_dwords) {
    const auto target = FindDwordBuffer(module, descriptor_set, descriptor_binding);
    if (!target) return std::nullopt;
    const auto flat = flat_words.empty() && !loop_dwords
        ? std::nullopt : FindDwordBuffer(module, flat_set, flat_binding);
    if (flat && flat->variable == target->variable) return std::nullopt;
    const auto accesses = FindBufferAccesses(module, *target, flat);
    if (!accesses) return std::nullopt;
    const auto flow = FindControlFlow(module, *accesses);
    if (!flow) return std::nullopt;
    if (!loop_dwords) return Prove(module, *flow, *accesses, flat_words);
    if (!flat || !flow->blocks[flow->entry].reaches_access) return std::nullopt;

    // Identify one candidate from a comparison with an induction variable.
    // This is a filter, not an assumption about the iteration count. Each
    // proof still walks all reachable paths with all other inputs unknown.
    std::optional<std::uint32_t> count;
    for (const auto& i : module.instructions) {
        if (i.Op() != SpvOpULessThan && i.Op() != SpvOpUGreaterThan) continue;
        const bool less = i.Op() == SpvOpULessThan;
        if (!module.Definition(i.words[less ? 3 : 4], SpvOpPhi)) continue;
        const auto* load = module.Definition(i.words[less ? 4 : 3], SpvOpLoad);
        if (!load || accesses->chains[load->words[3]] != Access::Flat) continue;
        const auto* pointer = module.definitions[load->words[3]];
        const auto* index = module.Definition(pointer->words[5], SpvOpConstant);
        if (!index || index->words.size() != 4 || module.ScalarType(index->type) != Scalar::Bits32 ||
            index->words[3] >= loop_dwords) continue;
        if (count && *count != index->words[3]) return std::nullopt;
        count = index->words[3];
    }
    if (!count) return std::nullopt;
    constexpr std::uint32_t max_count = 8;
    std::uint64_t bytes = 0;
    for (std::uint32_t value = 0; value <= max_count; ++value) {
        const auto proof = Prove(module, *flow, *accesses, {}, MetalShaderFlatWord{*count, value});
        if (!proof || proof->byte_size > 64 * 1024) return std::nullopt;
        bytes = std::max(bytes, proof->byte_size);
    }
    return MetalShaderBufferExtent{bytes, {}, MetalShaderFlatWord{*count, max_count}};
}

} // namespace

std::optional<MetalShaderBufferExtent> ProveMetalShaderBufferExtent(
    Words spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    std::uint32_t flat_set, std::uint32_t flat_binding, Words flat_words) {
    if (!ValidReadModuleHeader(spirv)) return std::nullopt;
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return std::nullopt;
    return AnalyzeReadExtent(module, descriptor_set, descriptor_binding, flat_set, flat_binding, flat_words, 0);
}

std::optional<MetalShaderBufferExtent> ProveMetalShaderLoopReadExtent(
    Words spirv, std::uint32_t descriptor_set, std::uint32_t descriptor_binding,
    std::uint32_t flat_set, std::uint32_t flat_binding, std::size_t flat_dwords) {
    std::array targets{MetalShaderLoopTarget{descriptor_set, descriptor_binding}};
    ProveMetalShaderLoopReadExtents(spirv, targets, flat_set, flat_binding, flat_dwords);
    return std::move(targets[0].extent);
}

void ProveMetalShaderLoopReadExtents(Words spirv, std::span<MetalShaderLoopTarget> targets,
        std::uint32_t flat_set, std::uint32_t flat_binding, std::size_t flat_dwords) {
    for (auto& target : targets) target.extent.reset();
    if (targets.empty() || !flat_dwords || !ValidReadModuleHeader(spirv)) return;
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return;
    for (auto& target : targets) {
        target.extent = AnalyzeReadExtent(module, target.descriptor_set, target.descriptor_binding,
                                          flat_set, flat_binding, {}, flat_dwords);
    }
}

namespace {

// An unsigned upper bound, optionally affine in one immutable buffer word.
// max_count also protects intermediate operations that precede a right shift.
struct IndexLimit {
    Id value;
    unsigned axes;
    Id scale = 0;
    Id max_count = UINT32_MAX;
    std::optional<MetalComputeCountWord> count = std::nullopt;
};

std::optional<MetalComputeCountWord> FindCountWord(const Module& module, Id value, Id type) {
    const auto* load = module.Definition(value, SpvOpLoad);
    if (!load || load->type != type || load->words.size() != 4) return std::nullopt;
    const auto* ptr = module.Definition(load->words[3], SpvOpAccessChain);
    if (!ptr || ptr->words.size() != 6) return std::nullopt;
    const auto* offset = module.Definition(ptr->words[5], SpvOpConstant);
    if (!offset || offset->words.size() != 4 || offset->words[3] >= UINT32_MAX / 4) return std::nullopt;
    const Id variable = ptr->words[3];
    Descriptor descriptor;
    bool readonly = false;
    for (const auto& i : module.instructions) {
        if (i.Op() != SpvOpDecorate || i.words[1] != variable) continue;
        if (i.words[2] == SpvDecorationNonWritable) readonly = true;
        if (i.words.size() != 4) continue;
        if (i.words[2] == SpvDecorationDescriptorSet) descriptor.set = i.words[3];
        if (i.words[2] == SpvDecorationBinding) descriptor.binding = i.words[3];
    }
    if (!readonly || !descriptor.set || !descriptor.binding) return std::nullopt;
    const auto buffer = FindDwordBuffer(module, *descriptor.set, *descriptor.binding);
    if (!buffer || buffer->variable != variable || buffer->element != type ||
        !FindBufferAccesses(module, *buffer, std::nullopt)) return std::nullopt;
    return MetalComputeCountWord{*descriptor.set, *descriptor.binding, offset->words[3]};
}

// Check that the only way to the incrementing back edge passes through the
// successful count test in this iteration. Reject joins from outside the body.
bool GuardedBackEdge(const ControlFlow& flow, Id header, Id test, Id body, Id latch, Id exit) {
    if (!body || body == exit || test == header || flow.blocks[test].predecessors.size() != 1 ||
        flow.blocks[test].predecessors.front() != header) return false;
    std::vector<bool> seen(flow.blocks.size());
    std::vector<Id> pending{latch};
    bool guarded = false;
    while (!pending.empty()) {
        const auto label = pending.back();
        pending.pop_back();
        if (label == header || label == exit || label == flow.entry || label == test) return false;
        if (seen[label]) continue;
        seen[label] = true;
        for (const auto pred : flow.blocks[label].predecessors) {
            if (label == body && pred == test) guarded = true;
            else pending.push_back(pred);
        }
    }
    return guarded;
}

std::optional<IndexLimit> LoopIndexLimit(const Module& module, const ControlFlow& flow,
                                         const Instruction& phi, Id header) {
    if (phi.words.size() != 7 || !header) return std::nullopt;
    const auto constant = [&](Id id) -> std::optional<Id> {
        const auto* c = module.Definition(id, SpvOpConstant);
        if (!c || c->words.size() != 4 || c->type != phi.type) return std::nullopt;
        return c->words[3];
    };
    const auto first = constant(phi.words[3]) == 0 ? 3u : 5u;
    if (constant(phi.words[first]) != 0) return std::nullopt;
    const auto back = first == 3 ? 5u : 3u;
    const auto* step = module.Definition(phi.words[back], SpvOpIAdd);
    if (!step || step->type != phi.type || step->words[3] != phi.result ||
        constant(step->words[4]) != 1) return std::nullopt;
    const auto& block = flow.blocks[header];
    const auto latch = phi.words[back + 1];
    if (block.instructions.size() < 2 || block.predecessors.size() != 2 ||
        phi.words[first + 1] == latch || std::ranges::find(block.predecessors, latch) == block.predecessors.end() ||
        std::ranges::find(block.predecessors, phi.words[first + 1]) == block.predecessors.end()) return std::nullopt;
    const auto& merge = block.instructions[block.instructions.size() - 2];
    const auto& branch_block = flow.blocks[latch].instructions;
    if (merge.Op() != SpvOpLoopMerge || merge.words[2] != latch || branch_block.empty()) return std::nullopt;
    const auto& branch = branch_block.back();
    if (branch.Op() != SpvOpBranchConditional || branch.words[2] != header ||
        branch.words[3] != merge.words[1]) return std::nullopt;
    if (module.Definition(branch.words[1], SpvOpConstantTrue)) {
        const auto& enter = block.instructions.back();
        if (enter.Op() != SpvOpBranch) return std::nullopt;
        const auto test = enter.words[1];
        const auto& code = flow.blocks[test].instructions;
        if (code.empty() || code.back().Op() != SpvOpBranchConditional) return std::nullopt;
        const auto check = code.back().words;
        const auto* negation = module.Definition(check[1], SpvOpLogicalNot);
        const auto* lt = module.Definition(negation ? negation->words[3] : check[1], SpvOpULessThan);
        const auto exit = merge.words[1];
        if (!lt || lt->words[3] != phi.result || check[negation ? 2 : 3] != exit ||
            !GuardedBackEdge(flow, header, test, check[negation ? 3 : 2], latch, exit)) return std::nullopt;
        const auto word = FindCountWord(module, lt->words[4], phi.type);
        if (!word) return std::nullopt;
        // i starts at zero. Only i < count permits i+1 to flow back to
        // the header, so i <= count even on the final exit test.
        return IndexLimit{0, 0, 1, UINT32_MAX, word};
    }
    const auto* cmp = module.definitions[branch.words[1]];
    if (!cmp || (cmp->Op() != SpvOpULessThan && cmp->Op() != SpvOpSLessThan) ||
        cmp->words[3] != phi.result) return std::nullopt;
    const auto limit = constant(cmp->words[4]);
    if (!limit || *limit > INT32_MAX) return std::nullopt;
    return IndexLimit{*limit, 0};
}

std::optional<IndexLimit> ComputeIndexLimit(const Module& module, const ControlFlow& flow, Id block,
                                            const Instruction& i, std::span<const std::optional<IndexLimit>> limits,
                                            Id workgroup, const std::array<Id, 3>& groups) {
    const auto* type = module.Definition(i.type, SpvOpTypeInt);
    if (!type || type->words[2] != 32) return std::nullopt;
    switch (i.Op()) {
    case SpvOpConstant: return IndexLimit{i.words[3], 0};
    case SpvOpCopyObject:
    case SpvOpBitcast: return limits[i.words[3]];
    case SpvOpCompositeExtract: {
        if (!workgroup || i.words.size() != 5 || i.words[4] >= groups.size()) return std::nullopt;
        const auto* load = module.Definition(i.words[3], SpvOpLoad);
        if (!load || load->words[3] != workgroup) return std::nullopt;
        return IndexLimit{groups[i.words[4]] - 1, 1u << i.words[4]};
    }
    case SpvOpPhi: return LoopIndexLimit(module, flow, i, block);
    case SpvOpIAdd:
    case SpvOpIMul:
    case SpvOpShiftLeftLogical:
    case SpvOpShiftRightLogical: break;
    default: return std::nullopt;
    }
    const auto a = limits[i.words[3]], b = limits[i.words[4]];
    if (!a || !b || (a->count && b->count && a->count != b->count)) return std::nullopt;
    auto max_count = std::min(a->max_count, b->max_count);
    std::uint64_t bound = a->value, scale = a->scale;
    if (i.Op() == SpvOpIAdd) {
        bound += b->value;
        scale += b->scale;
    } else if (i.Op() == SpvOpIMul) {
        if (scale && b->scale) return std::nullopt;
        scale = scale * b->value + bound * b->scale;
        bound *= b->value;
    } else {
        if (b->value >= 32 || !module.Definition(i.words[4], SpvOpConstant)) return std::nullopt;
        if (i.Op() == SpvOpShiftLeftLogical) {
            bound <<= b->value;
            scale <<= b->value;
        } else {
            bound >>= b->value;
            // Round the slope up, covering any carry from the low constant bits.
            scale = (scale + (std::uint64_t{1} << b->value) - 1) >> b->value;
        }
    }
    if (bound > UINT32_MAX || scale > UINT32_MAX) return std::nullopt;
    if (scale) max_count = std::min(max_count, static_cast<Id>((UINT32_MAX - bound) / scale));
    return IndexLimit{static_cast<Id>(bound), a->axes | b->axes, static_cast<Id>(scale),
                      max_count, a->count ? a->count : b->count};
}

} // namespace

std::optional<MetalComputeReadExtent> ProveMetalComputeReadExtent(
    Words spirv, Id descriptor_set, Id descriptor_binding, const std::array<Id, 3>& groups) {
    if (spirv.size() < 5 || spirv.size() > 262144 || spirv[0] != SpvMagicNumber ||
        !spirv[3] || spirv[3] > 65536 || std::ranges::find(groups, 0u) != groups.end()) return std::nullopt;
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return std::nullopt;
    const auto target = FindDwordBuffer(module, descriptor_set, descriptor_binding);
    if (!target) return std::nullopt;
    const auto accesses = FindBufferAccesses(module, *target, std::nullopt);
    if (!accesses) return std::nullopt;
    const auto flow = FindControlFlow(module, *accesses);
    if (!flow) return std::nullopt;

    // Track an unsigned upper bound for supported SSA values. Inspect every
    // use, including both sides of branches. No path or loop unrolling.
    std::vector<std::optional<IndexLimit>> limits(spirv[3]);
    unsigned axes = 0;
    Id block = 0, workgroup = 0;
    std::uint64_t bytes = 0, stride = 0;
    std::optional<MetalComputeCountWord> count_word;
    Id max_count = UINT32_MAX;
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpEntryPoint && i.words[1] != SpvExecutionModelGLCompute) return std::nullopt;
        if (i.Op() == SpvOpDecorate && i.words.size() == 4 &&
            i.words[2] == SpvDecorationBuiltIn && i.words[3] == SpvBuiltInWorkgroupId) {
            const auto* input = module.Definition(i.words[1], SpvOpVariable);
            if (!input || input->words[3] != SpvStorageClassInput || workgroup) return std::nullopt;
            workgroup = i.words[1];
        }
        if (!i.result) continue;
        if (i.Op() == SpvOpLabel) block = i.result;
        limits[i.result] = ComputeIndexLimit(module, *flow, block, i, limits, workgroup, groups);
        if (accesses->chains[i.result] == Access::Target || accesses->length_checks[i.result]) {
            const auto index = limits[i.words[accesses->length_checks[i.result] ? 3 : 5]];
            if (!index || index->value >= UINT32_MAX / 4) return std::nullopt;
            if (index->count) {
                if ((count_word && count_word != index->count) ||
                    (index->count->descriptor_set == descriptor_set &&
                     index->count->descriptor_binding == descriptor_binding)) return std::nullopt;
                count_word = index->count;
                max_count = std::min(max_count, index->max_count);
                stride = std::max(stride, std::uint64_t{index->scale} * 4);
            }
            axes |= index->axes;
            bytes = std::max(bytes, (std::uint64_t{index->value} + 1) * 4);
        }
    }
    if (!bytes) return std::nullopt;
    auto max_groups = groups;
    for (std::size_t axis = 0; axis < groups.size(); ++axis) {
        if (!(axes & (1u << axis))) max_groups[axis] = UINT32_MAX;
    }
    if (stride) max_count = std::min(max_count, static_cast<Id>((UINT32_MAX - bytes) / stride));
    return MetalComputeReadExtent{bytes, max_groups, count_word, stride, max_count};
}

std::vector<MetalShaderFlatWord> SpecializeMetalFlatBranches(
    std::vector<std::uint32_t>& spirv, Id flat_set, Id flat_binding, Words flat_words,
    std::span<const std::uint32_t> missing_bindings) {
    if (spirv.size() < 5 || spirv.size() > 262144 || spirv[0] != SpvMagicNumber ||
        spirv[3] > 65536) return {};
    Module module{spirv, {}, std::vector<const Instruction*>(spirv[3])};
    if (!module.Parse()) return {};
    const auto flat = FindDwordBuffer(module, flat_set, flat_binding);
    if (!flat || !module.Definition(flat->element, SpvOpTypeInt)) return {};
    const bool read_only = std::ranges::any_of(module.instructions, [&](const Instruction& i) {
        return i.Op() == SpvOpDecorate && i.words.size() == 3 &&
               i.words[1] == flat->variable && i.words[2] == SpvDecorationNonWritable;
    });
    if (!read_only) return {};

    // When `missing_bindings` is supplied, compute which basic blocks touch any resource
    // variable matching those bindings, plus a per-block CFG & merge map, so we ONLY fold
    // branches whose dead side actually contains an unbound image/sampler access.
    const bool filter_missing = !missing_bindings.empty();
    std::unordered_set<Id> missing_blocks;
    std::unordered_map<Id, std::vector<Id>> block_succs;
    std::unordered_map<Id, Id> block_merge;
    if (filter_missing) {
        std::unordered_map<Id, Id> var_set;
        std::unordered_map<Id, Id> var_binding;
        for (const auto& ins : module.instructions) {
            if (ins.Op() == SpvOpDecorate && ins.words.size() == 4) {
                if (ins.words[2] == SpvDecorationDescriptorSet) var_set[ins.words[1]] = ins.words[3];
                else if (ins.words[2] == SpvDecorationBinding) var_binding[ins.words[1]] = ins.words[3];
            }
        }
        std::unordered_set<Id> missing_ids;
        for (const auto& [var, bind] : var_binding) {
            const auto sit = var_set.find(var);
            if (sit != var_set.end() && sit->second == flat_set &&
                std::ranges::find(missing_bindings, bind) != missing_bindings.end()) {
                missing_ids.insert(var);
            }
        }
        if (missing_ids.empty()) return {};

        Id cur_block = 0;
        for (const auto& ins : module.instructions) {
            const auto op = ins.Op();
            if (op == SpvOpLabel && ins.words.size() >= 2) {
                cur_block = ins.words[1];
                continue;
            }
            if (op == SpvOpFunctionEnd) {
                cur_block = 0;
                continue;
            }
            if (!cur_block) continue;
            if ((op == SpvOpSelectionMerge || op == SpvOpLoopMerge) && ins.words.size() >= 3) {
                block_merge[cur_block] = ins.words[1];
            } else if (op == SpvOpBranch && ins.words.size() >= 2) {
                block_succs[cur_block].push_back(ins.words[1]);
            } else if (op == SpvOpBranchConditional && ins.words.size() >= 4) {
                block_succs[cur_block].push_back(ins.words[2]);
                block_succs[cur_block].push_back(ins.words[3]);
            } else if (op == SpvOpSwitch && ins.words.size() >= 3) {
                block_succs[cur_block].push_back(ins.words[2]);
                for (std::size_t k = 4; k < ins.words.size(); k += 2) {
                    block_succs[cur_block].push_back(ins.words[k]);
                }
            }
            const std::size_t first_op = ins.result ? 3u : 1u;
            for (std::size_t k = first_op; k < ins.words.size(); ++k) {
                if (missing_ids.contains(ins.words[k])) {
                    missing_blocks.insert(cur_block);
                    if (ins.result && (op == SpvOpLoad || op == SpvOpAccessChain ||
                                       op == SpvOpInBoundsAccessChain || op == SpvOpSampledImage ||
                                       op == SpvOpCopyObject)) {
                        missing_ids.insert(ins.result);
                    }
                    break;
                }
            }
        }
        if (missing_blocks.empty()) return {};
    }

    const auto dead_reaches_missing = [&](Id branch_block, Id dead_lbl, Id live_lbl) -> bool {
        if (!filter_missing) return true;
        if (dead_lbl == live_lbl) return false;
        const auto mit = block_merge.find(branch_block);
        const Id merge_lbl = mit != block_merge.end() ? mit->second : 0u;
        if (dead_lbl == merge_lbl) return false;
        std::vector<Id> stack{dead_lbl};
        std::unordered_set<Id> visited{dead_lbl};
        while (!stack.empty()) {
            const Id b = stack.back();
            stack.pop_back();
            if (missing_blocks.contains(b)) return true;
            const auto sit = block_succs.find(b);
            if (sit == block_succs.end()) continue;
            for (const Id s : sit->second) {
                if (s == merge_lbl || s == live_lbl) continue;
                if (visited.insert(s).second) stack.push_back(s);
            }
        }
        return false;
    };

    // shadGT lowers a scalar flag comparison to a constant-index flat-buffer load.
    const auto flat_index = [&](Id id) -> std::optional<Id> {
        const auto* load = module.Definition(id, SpvOpLoad);
        if (!load || load->type != flat->element || load->words.size() != 4) return {};
        const auto* chain = module.Definition(load->words[3], SpvOpAccessChain);
        if (!chain || chain->words.size() != 6 || chain->words[3] != flat->variable) return {};
        const auto* member = module.Definition(chain->words[4], SpvOpConstant);
        const auto* index = module.Definition(chain->words[5], SpvOpConstant);
        if (!member || member->words.size() != 4 || member->words[3] != 0 ||
            !index || index->words.size() != 4 || index->words[3] >= flat_words.size()) return {};
        return index->words[3];
    };
    std::vector<MetalShaderFlatWord> guards;
    auto specialized = spirv;
    std::vector<Id> constants;
    std::size_t first_function = 0;
    Id current_block = 0;
    for (const auto& instruction : module.instructions) {
        const auto offset = instruction.words.data() - spirv.data();
        if (instruction.Op() == SpvOpFunction && !first_function) first_function = offset;
        if (instruction.Op() == SpvOpLabel && instruction.words.size() >= 2) {
            current_block = instruction.words[1];
            continue;
        }
        if (instruction.Op() != SpvOpBranchConditional || instruction.words.size() < 4) continue;
        const auto* compare = module.definitions[instruction.words[1]];
        if (!compare || (compare->Op() != SpvOpIEqual && compare->Op() != SpvOpINotEqual)) continue;
        for (unsigned arg = 3; arg <= 4; ++arg) {
            const auto index = flat_index(compare->words[arg]);
            const auto* literal = module.Definition(compare->words[arg == 3 ? 4 : 3], SpvOpConstant);
            if (!index || !literal || literal->type != flat->element || literal->words.size() != 4) continue;
            const auto value = flat_words[*index];
            const bool equal = value == literal->words[3];
            const bool taken = equal == (compare->Op() == SpvOpIEqual);
            const Id live_lbl = taken ? instruction.words[2] : instruction.words[3];
            const Id dead_lbl = taken ? instruction.words[3] : instruction.words[2];
            if (!dead_reaches_missing(current_block, dead_lbl, live_lbl)) break;
            const auto constant = specialized[3]++;
            constants.insert(constants.end(), {(3u << 16) | (taken ? SpvOpConstantTrue : SpvOpConstantFalse),
                                               compare->type, constant});
            specialized[offset + 1] = constant;
            if (std::ranges::find(guards, *index, &MetalShaderFlatWord::offset) == guards.end()) {
                guards.push_back({*index, value});
            }
            break;
        }
    }
    if (guards.empty() || !first_function) return {};
    specialized.insert(specialized.begin() + first_function, constants.begin(), constants.end());
    spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_2);
    optimizer.RegisterPass(spvtools::CreateDeadBranchElimPass());
    optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
    optimizer.RegisterPass(spvtools::CreateRemoveUnusedInterfaceVariablesPass());
    optimizer.RegisterPass(spvtools::CreateDeadVariableEliminationPass());
    std::vector<Id> optimized;
    if (!optimizer.Run(specialized.data(), specialized.size(), &optimized)) return {};
    spirv = std::move(optimized);
    return guards;
}

} // namespace armgt
