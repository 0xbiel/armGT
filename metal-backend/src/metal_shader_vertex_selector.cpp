#include "armgt/metal_shader_buffer_bounds.hpp"
#include "metal_spirv_module.h"

#include <algorithm>

namespace armgt {
namespace {
using namespace spirv;

std::optional<Id> Literal(const Module& module, Id id) {
    const auto* definition = module.definitions[id];
    if (!definition || !module.Definition(definition->type, SpvOpTypeInt)) return {};
    if (definition->Op() == SpvOpConstantNull) return 0;
    if (definition->Op() == SpvOpConstant && definition->words.size() == 4) return definition->words[3];
    return {};
}

std::optional<Id> Decoration(const Module& module, Id id, SpvDecoration decoration) {
    for (const auto& instruction : module.instructions) {
        const auto w = instruction.words;
        if (instruction.Op() == SpvOpDecorate && w.size() == 4 && w[1] == id && w[2] == decoration) return w[3];
    }
    return {};
}

// Lowering a one-channel scaled byte can pass through a vector swizzle and a
// vector bitcast. Follow only the selected component through those operations.
Id VectorComponent(const Module& module, Id id, Id component, bool bitcast = false) {
    const auto* value = module.definitions[id];
    const auto* type = value ? module.Definition(value->type, SpvOpTypeVector) : nullptr;
    if (!type || component >= type->words[3] || module.ScalarType(type->words[2]) != Scalar::Bits32) return 0;
    auto w = value->words;
    if (bitcast) {
        if (value->Op() != SpvOpBitcast) return 0;
        value = module.Definition(w[3], SpvOpCompositeConstruct);
        if (!value) return 0;
        const auto* source_type = module.Definition(value->type, SpvOpTypeVector);
        if (!source_type || source_type->words[3] != type->words[3] ||
            module.ScalarType(source_type->words[2]) != Scalar::Bits32) return 0;
        w = value->words;
    } else if (value->Op() == SpvOpVectorShuffle) {
        const auto* source = module.definitions[w[3]];
        const auto* source_type = source ? module.Definition(source->type, SpvOpTypeVector) : nullptr;
        if (!source_type || 5 + component >= w.size()) return 0;
        const auto first_width = source_type->words[3];
        component = w[5 + component];
        value = module.Definition(w[component < first_width ? 3 : 4], SpvOpCompositeConstruct);
        if (!value) return 0;
        if (component >= first_width) component -= first_width;
        w = value->words;
    }
    return value->Op() == SpvOpCompositeConstruct && component < w.size() - 3 ? w[3 + component] : 0;
}

Id ByteValue(const Module& module, Id value) {
    const auto* to_float = module.Definition(value, SpvOpConvertUToF);
    const auto* to_uint = to_float ? module.Definition(to_float->words[3], SpvOpConvertFToU) : nullptr;
    const auto* extract = to_uint ? module.Definition(to_uint->words[3], SpvOpCompositeExtract) : nullptr;
    if (!extract || extract->words.size() != 5) return 0;
    const auto* scale = module.Definition(VectorComponent(module, extract->words[3], extract->words[4]),
                                         SpvOpConvertUToF);
    const auto* bits = scale ? module.Definition(scale->words[3], SpvOpBitcast) : nullptr;
    extract = bits ? module.Definition(bits->words[3], SpvOpCompositeExtract) : nullptr;
    if (!extract || extract->words.size() != 5) return 0;
    const auto* field = module.Definition(VectorComponent(module, extract->words[3], extract->words[4], true),
                                         SpvOpBitFieldUExtract);
    if (!field || Literal(module, field->words[4]) != 0 || Literal(module, field->words[5]) != 8) return 0;
    const auto* extend = module.Definition(field->words[3], SpvOpUConvert);
    return extend ? extend->words[3] : 0;
}

Id StoredOutput(const Module& module, Id location, Id component) {
    Id output = 0, entry = 0;
    for (const auto& instruction : module.instructions) {
        const auto w = instruction.words;
        if (instruction.Op() == SpvOpGroupDecorate || instruction.Op() == SpvOpGroupMemberDecorate) return 0;
        if (instruction.Op() == SpvOpEntryPoint) {
            if (entry || w[1] != SpvExecutionModelVertex) return 0;
            entry = w[2];
        }
        if (instruction.Op() != SpvOpVariable || w[3] != SpvStorageClassOutput ||
            Decoration(module, instruction.result, SpvDecorationLocation) != location) continue;
        if (output || Decoration(module, instruction.result, SpvDecorationComponent).value_or(0) != 0) return 0;
        output = instruction.result;
    }
    if (!output || !entry) return 0;
    Id block = 0, write_block = 0, return_block = 0, value = 0;
    bool in_entry = false;
    for (const auto& instruction : module.instructions) {
        const auto w = instruction.words;
        if (instruction.Op() == SpvOpFunction) in_entry = instruction.result == entry;
        if (instruction.Op() == SpvOpLabel) block = instruction.result;
        if (instruction.Op() == SpvOpReturn && in_entry) {
            if (return_block) return 0;
            return_block = block;
        }
        for (const auto operand : instruction.id_operands) {
            if (w[operand] == output && instruction.Op() != SpvOpEntryPoint &&
                instruction.Op() != SpvOpName && instruction.Op() != SpvOpDecorate &&
                (instruction.Op() != SpvOpAccessChain || operand != 3 || w.size() != 5 ||
                 !Literal(module, w[4]) || *Literal(module, w[4]) >= 4)) return 0;
            const auto* chain = module.Definition(w[operand], SpvOpAccessChain);
            if (!chain || chain->words[3] != output || chain->words.size() != 5 ||
                Literal(module, chain->words[4]) != component) continue;
            if (instruction.Op() != SpvOpStore || operand != 1 || value || !in_entry) return 0;
            write_block = block;
            value = w[2];
        }
    }
    if (!value || !return_block) return 0;
    if (write_block == return_block) return value;
    Id predecessor = 0;
    for (const auto& instruction : module.instructions) {
        const auto w = instruction.words;
        if (instruction.Op() == SpvOpLabel) block = instruction.result;
        if (instruction.Op() == SpvOpBranch && w[1] == return_block) {
            if (predecessor) return 0;
            predecessor = block;
        }
        if ((instruction.Op() == SpvOpBranchConditional || instruction.Op() == SpvOpSwitch) &&
            std::ranges::any_of(instruction.id_operands, [&](auto pos) { return pos > 1 && w[pos] == return_block; })) return 0;
    }
    return predecessor == write_block ? value : 0;
}

// The predicate may only depend on this byte's array bound and a uniform push-constant bit.
bool IsUniformValidityCheck(const Module& module, Id predicate) {
    const auto* nonzero = module.Definition(predicate, SpvOpINotEqual);
    const auto* mask = nonzero && Literal(module, nonzero->words[4]) == 0 ?
        module.Definition(nonzero->words[3], SpvOpBitwiseAnd) : nullptr;
    const auto* load = mask && Literal(module, mask->words[4]) ? module.Definition(mask->words[3], SpvOpLoad) : nullptr;
    const auto* chain = load ? module.Definition(load->words[3], SpvOpAccessChain) : nullptr;
    const auto* push = chain ? module.Definition(chain->words[3], SpvOpVariable) : nullptr;
    return push && push->words[3] == SpvStorageClassPushConstant &&
        std::ranges::all_of(chain->words.subspan(4), [&](Id index) { return Literal(module, index).has_value(); });
}

} // namespace

std::optional<MetalVertexByteSelector> ProveMetalVertexByteSelector(
    std::span<const std::uint32_t> code, std::uint32_t location, std::uint32_t component) {
    if (component >= 4 || code.size() < 5 || code.size() > 262144 || code[0] != SpvMagicNumber || code[3] > 65536) return {};
    Module module{code, {}, std::vector<const Instruction*>(code[3])};
    if (!module.Parse()) return {};
    const auto* phi = module.Definition(ByteValue(module, StoredOutput(module, location, component)), SpvOpPhi);
    const auto* type = phi ? module.Definition(phi->type, SpvOpTypeInt) : nullptr;
    if (!type || type->words[2] != 8 || type->words[3] || phi->words.size() != 7 || Literal(module, phi->words[5]) != 0) return {};
    const auto* load = module.Definition(phi->words[3], SpvOpLoad);
    const auto* access = load && load->type == phi->type ? module.Definition(load->words[3], SpvOpAccessChain) : nullptr;
    if (!access || access->words.size() != 6 || Literal(module, access->words[4]) != 0) return {};
    const auto root = access->words[3];
    const auto index = access->words[5];
    const auto* mul = module.Definition(index, SpvOpIMul);
    const auto* vertex_index = mul ? module.Definition(mul->words[3], SpvOpLoad) : nullptr;
    const auto stride = mul ? Literal(module, mul->words[4]) : std::nullopt;
    if (!vertex_index || module.ScalarType(mul->type) != Scalar::Bits32 || !stride || !*stride ||
        Decoration(module, vertex_index->words[3], SpvDecorationBuiltIn) != SpvBuiltInVertexIndex) return {};
    const auto* variable = module.Definition(root, SpvOpVariable);
    const auto* pointer = variable ? module.Definition(variable->type, SpvOpTypePointer) : nullptr;
    const auto* structure = pointer ? module.Definition(pointer->words[3], SpvOpTypeStruct) : nullptr;
    const auto* array = structure && structure->words.size() == 3 ?
        module.Definition(structure->words[2], SpvOpTypeRuntimeArray) : nullptr;
    if (!array || variable->words[3] != SpvStorageClassStorageBuffer || array->words[2] != phi->type ||
        Decoration(module, array->result, SpvDecorationArrayStride) != 1) return {};
    const auto member_at_start = std::ranges::any_of(module.instructions, [&](const auto& instruction) {
        const auto w = instruction.words;
        return instruction.Op() == SpvOpMemberDecorate && w.size() == 5 && w[1] == structure->result &&
            w[2] == 0 && w[3] == SpvDecorationOffset && w[4] == 0;
    });
    const auto read_only = std::ranges::any_of(module.instructions, [&](const auto& instruction) {
        const auto w = instruction.words;
        return instruction.Op() == SpvOpDecorate && w.size() == 3 && w[1] == root && w[2] == SpvDecorationNonWritable;
    });
    if (!member_at_start || !read_only) return {};
    Id block = 0;
    unsigned guarded_entries = 0;
    for (const auto& instruction : module.instructions) {
        const auto w = instruction.words;
        if (instruction.Op() == SpvOpLabel) block = instruction.result;
        if (&instruction == load && block != phi->words[4]) return {};
        if (instruction.Op() == SpvOpBranch && (w[1] == phi->words[4] || w[1] == phi->words[6])) return {};
        if (instruction.Op() == SpvOpSwitch && std::ranges::any_of(instruction.id_operands, [&](auto pos) {
                return pos > 1 && (w[pos] == phi->words[4] || w[pos] == phi->words[6]);
            })) return {};
        if (instruction.Op() != SpvOpBranchConditional ||
            (w[2] != phi->words[4] && w[3] != phi->words[4] &&
             w[2] != phi->words[6] && w[3] != phi->words[6])) continue;
        if (w[2] != phi->words[4] || w[3] != phi->words[6]) return {};
        const auto* both = module.Definition(w[1], SpvOpLogicalAnd);
        const auto* bound = both ? module.Definition(both->words[3], SpvOpULessThan) : nullptr;
        const auto* length = bound ? module.Definition(bound->words[4], SpvOpArrayLength) : nullptr;
        if (!length || bound->words[3] != index || length->words[3] != root || length->words[4] != 0 ||
            !IsUniformValidityCheck(module, both->words[4])) return {};
        ++guarded_entries;
    }
    const auto set = Decoration(module, root, SpvDecorationDescriptorSet);
    const auto binding = Decoration(module, root, SpvDecorationBinding);
    if (guarded_entries != 1 || !set || !binding) return {};
    return MetalVertexByteSelector{*set, *binding, *stride};
}

} // namespace armgt
