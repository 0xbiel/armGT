#include "armgt/metal_image_table.hpp"
#include "metal_spirv_module.h"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <initializer_list>

namespace armgt {
namespace {
using namespace spirv;

bool Constant(const Module& m, Id value, Id type, std::uint32_t expected) {
    const auto* c = m.Definition(value, SpvOpConstant);
    return c && c->type == type && c->words.size() == 4 && c->words[3] == expected;
}

// Recognize the shadGT valid_images guard, including the push-constant field
// and the exact bit. An unrelated branch must never become a table lookup.
const Instruction* ValidityWord(const Module& m, Id condition, Id type, Id bit) {
    const auto* test = m.Definition(condition, SpvOpINotEqual);
    if (!test || !Constant(m, test->words[4], type, 0)) return nullptr;
    const auto* masked = m.Definition(test->words[3], SpvOpBitwiseAnd);
    if (!masked || !Constant(m, masked->words[4], type, 1u << bit)) return nullptr;
    const auto* word = m.Definition(masked->words[3], SpvOpLoad);
    if (!word || word->type != type) return nullptr;
    const auto* ptr = m.Definition(word->words[3], SpvOpAccessChain);
    if (!ptr || ptr->words.size() != 6 || !Constant(m, ptr->words[4], type, 8) ||
        !Constant(m, ptr->words[5], type, 0)) return nullptr;
    const auto* variable = m.Definition(ptr->words[3], SpvOpVariable);
    if (!variable || variable->words[3] != SpvStorageClassPushConstant) return nullptr;
    const auto* pointer = m.Definition(variable->type, SpvOpTypePointer);
    if (!pointer) return nullptr;
    const auto* aux = m.Definition(pointer->words[3], SpvOpTypeStruct);
    if (!aux || aux->words.size() != 11) return nullptr;
    const auto* images = m.Definition(aux->words[10], SpvOpTypeVector);
    if (!images || images->words[2] != type || images->words[3] != 2) return nullptr;
    for (const auto& inst : m.instructions) {
        if (inst.Op() == SpvOpMemberDecorate && inst.words[1] == aux->result &&
            inst.words[2] == 8 && inst.words[3] == SpvDecorationOffset && inst.words[4] == 64)
            return ptr;
    }
    return nullptr;
}

std::optional<std::size_t> GuardedSample(const Module& m, Id image) {
    std::size_t at = 0;
    for (const auto& inst : m.instructions) {
        if (inst.Op() == SpvOpEntryPoint || inst.Op() == SpvOpDecorate || inst.Op() == SpvOpName) continue;
        for (const auto operand : inst.id_operands) {
            if (inst.words[operand] != image) continue;
            if (at || inst.Op() != SpvOpLoad || operand != 3) return std::nullopt;
            at = static_cast<std::size_t>(&inst - m.instructions.data());
        }
    }
    // Require a direct image/sampler pair inside the original guard. Retain
    // the original out-of-range value, including any component conversions.
    if (at < 3 || at + 8 >= m.instructions.size()) return std::nullopt;
    const auto* p = &m.instructions[at];
    if (p[-3].Op() != SpvOpSelectionMerge || p[-2].Op() != SpvOpBranchConditional ||
        p[-1].Op() != SpvOpLabel || p[1].Op() != SpvOpLoad || p[2].Op() != SpvOpSampledImage ||
        p[3].Op() != SpvOpImageSampleExplicitLod || p[4].Op() != SpvOpBranch ||
        p[5].Op() != SpvOpLabel || p[6].Op() != SpvOpBranch || p[7].Op() != SpvOpLabel ||
        p[8].Op() != SpvOpPhi || p[8].words.size() != 7 ||
        p[-3].words[1] != p[7].result || p[-2].words[2] != p[-1].result ||
        p[-2].words[3] != p[5].result || p[2].words[3] != p[0].result ||
        p[2].words[4] != p[1].result || p[3].words[3] != p[2].result ||
        p[4].words[1] != p[7].result || p[6].words[1] != p[7].result ||
        p[8].words[3] != p[3].result || p[8].words[4] != p[-1].result ||
        p[8].words[6] != p[5].result) return std::nullopt;
    const auto* type = m.Definition(p[0].type, SpvOpTypeImage);
    if (!type || type->words[3] != SpvDim2D || type->words[4] || type->words[5] ||
        type->words[6] || type->words[7] != 1) return std::nullopt;
    const auto* scalar = m.Definition(type->words[2], SpvOpTypeFloat);
    if (!scalar || scalar->words[2] != 32) return std::nullopt;
    return at;
}

struct Builder {
    std::vector<Id>& words;
    Id Next() { return words[3]++; }

    void Emit(SpvOp op, std::initializer_list<Id> operands) {
        words.push_back(static_cast<Id>(((operands.size() + 1) << 16) | op));
        words.insert(words.end(), operands);
    }

    void Copy(const Instruction& inst, std::span<const Id> extra = {}) {
        words.push_back(inst.words.front() + (static_cast<Id>(extra.size()) << 16));
        words.insert(words.end(), inst.words.begin() + 1, inst.words.end());
        words.insert(words.end(), extra.begin(), extra.end());
    }
};
} // namespace

std::optional<MetalImageTable> ExpandMetalImageTable(
    std::span<const std::uint32_t> code, std::uint32_t binding, std::uint32_t image_index,
    std::uint32_t broadcast_id, std::uint32_t rows) {
    if (rows < 1 || rows > 32 || image_index >= 32 || code.size() < 5 || code.size() > 262144 ||
        code.front() != SpvMagicNumber || code[1] < 0x10400 || code[3] > 65536 ||
        !broadcast_id || broadcast_id >= code[3]) return std::nullopt;
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    if (!tools.Validate(code.data(), code.size())) return std::nullopt;
    Module module{code, {}, std::vector<const Instruction*>(code[3])};
    if (!module.Parse()) return std::nullopt;
    const auto* lane = module.Definition(broadcast_id, SpvOpGroupNonUniformBroadcast);
    if (!lane) return std::nullopt;
    const auto type = lane->type;
    const auto* scalar = module.Definition(type, SpvOpTypeInt);
    if (!scalar || scalar->words[2] != 32 || scalar->words[3] != 0) return std::nullopt;
    const auto image = DescriptorVariable(module, 0, binding);
    const auto* root = module.Definition(image, SpvOpVariable);
    if (!root || root->words[3] != SpvStorageClassUniformConstant) return std::nullopt;
    const auto sample = GuardedSample(module, image);
    if (!sample) return std::nullopt;
    const auto* p = &module.instructions[*sample];
    const auto condition = p[-2].words[1];
    const auto* ptr = ValidityWord(module, condition, type, image_index);
    if (!ptr) return std::nullopt;

    Id last_binding = binding;
    const Instruction* entry = nullptr;
    for (const auto& inst : module.instructions) {
        if (inst.Op() == SpvOpEntryPoint) {
            if (entry || inst.words[1] != SpvExecutionModelTessellationEvaluation) return std::nullopt;
            entry = &inst;
        }
        if (inst.Op() == SpvOpDecorate && inst.words[2] == SpvDecorationBinding) {
            last_binding = std::max(last_binding, inst.words[3]);
        }
    }
    if (!entry || last_binding > 128 - rows) return std::nullopt;

    MetalImageTable table;
    table.bindings.push_back(binding);
    table.spirv.assign(code.begin(), code.begin() + 5);
    Builder b{table.spirv};
    const Id one = b.Next(), mask = b.Next(), invalid = b.Next();
    std::vector<Id> textures, cases, values;
    for (Id row = 1; row < rows; ++row) {
        table.bindings.push_back(last_binding + row);
        textures.push_back(b.Next());
        const auto label = b.Next();
        cases.insert(cases.end(), {row, label});
        values.insert(values.end(), {b.Next(), label});
    }

    bool decorated = false, constants = false;
    for (const auto& inst : module.instructions) {
        if (&inst == entry) {
            b.Copy(inst, textures);
            continue;
        }
        if (!decorated && inst.Op() == SpvOpDecorate) {
            for (std::size_t i = 0; i < textures.size(); ++i) {
                b.Emit(SpvOpDecorate, {textures[i], SpvDecorationDescriptorSet, 0});
                b.Emit(SpvOpDecorate, {textures[i], SpvDecorationBinding, table.bindings[i + 1]});
            }
            decorated = true;
        }
        if (&inst == root) {
            for (auto texture : textures) {
                b.Emit(SpvOpVariable, {root->type, texture, SpvStorageClassUniformConstant});
            }
        }
        if (!constants && inst.Op() == SpvOpFunction) {
            b.Emit(SpvOpConstant, {type, one, 1});
            b.Emit(SpvOpConstant, {type, mask, 31});
            b.Emit(SpvOpConstant, {type, invalid, 32});
            constants = true;
        }
        if (&inst == p - 3) {
            // Shift by at most 31. The switch itself checks the full, unmasked
            // lane index, including table lengths shorter than a mask word.
            const auto addr = b.Next(), flags = b.Next(), shift = b.Next(), shifted = b.Next();
            const auto bit = b.Next(), valid = b.Next(), selector = b.Next();
            b.Emit(SpvOpAccessChain, {ptr->type, addr, ptr->words[3], ptr->words[4], one});
            b.Emit(SpvOpLoad, {type, flags, addr});
            b.Emit(SpvOpBitwiseAnd, {type, shift, broadcast_id, mask});
            b.Emit(SpvOpShiftRightLogical, {type, shifted, flags, shift});
            b.Emit(SpvOpBitwiseAnd, {type, bit, shifted, one});
            b.Emit(SpvOpINotEqual, {module.definitions[condition]->type, valid, bit, ptr->words[5]});
            b.Emit(SpvOpSelect, {type, selector, valid, broadcast_id, invalid});
            b.Copy(inst);
            const auto pos = table.spirv.size();
            b.Emit(SpvOpSwitch, {selector, p[5].result, 0, p[-1].result});
            table.spirv[pos] += static_cast<Id>(cases.size()) << 16;
            table.spirv.insert(table.spirv.end(), cases.begin(), cases.end());
            continue;
        }
        if (&inst == p - 2) continue;
        if (&inst == p + 5) {
            for (std::size_t i = 0; i < textures.size(); ++i) {
                const auto tex = b.Next(), samp = b.Next(), pair = b.Next();
                b.Emit(SpvOpLabel, {cases[2 * i + 1]});
                b.Emit(SpvOpLoad, {p->type, tex, textures[i]});
                b.Emit(SpvOpLoad, {p[1].type, samp, p[1].words[3]});
                b.Emit(SpvOpSampledImage, {p[2].type, pair, tex, samp});
                const auto pos = table.spirv.size();
                b.Copy(p[3]);
                table.spirv[pos + 2] = values[2 * i];
                table.spirv[pos + 3] = pair;
                b.Copy(p[4]);
            }
        }
        if (&inst == p + 8) b.Copy(inst, values);
        else b.Copy(inst);
    }
    if (!tools.Validate(table.spirv)) return std::nullopt;
    return table;
}

} // namespace armgt
