#pragma once

#include <spirv-tools/libspirv.h>
#include <spirv_cross/spirv.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace armgt::spirv {

using Id = std::uint32_t;
using Words = std::span<const std::uint32_t>;

enum class Scalar { Other, Bits32, Boolean };

struct Instruction {
    Words words;
    Id type;
    Id result;
    spv_ext_inst_type_t extended_set;
    std::vector<std::uint16_t> id_operands;

    SpvOp Op() const { return static_cast<SpvOp>(words.front() & 0xffffu); }
};

struct Module {
    Words code;
    std::vector<Instruction> instructions;
    std::vector<const Instruction*> definitions;
    std::size_t offset = 5;

    const Instruction* Definition(Id id, SpvOp op) const {
        const auto* instruction = definitions[id];
        return instruction && instruction->Op() == op ? instruction : nullptr;
    }

    Scalar ScalarType(Id type) const {
        const auto* instruction = definitions[type];
        if (!instruction) return Scalar::Other;
        if (instruction->Op() == SpvOpTypeBool) return Scalar::Boolean;
        if ((instruction->Op() == SpvOpTypeInt || instruction->Op() == SpvOpTypeFloat) &&
            instruction->words[2] == 32) return Scalar::Bits32;
        return Scalar::Other;
    }

    bool Parse() {
        using Context = std::unique_ptr<spv_context_t, decltype(&spvContextDestroy)>;
        const Context context(spvContextCreate(SPV_ENV_VULKAN_1_2), spvContextDestroy);
        if (!context) return false;
        const auto read = [](void* data, const spv_parsed_instruction_t* parsed) -> spv_result_t {
            auto& module = *static_cast<Module*>(data);
            if (parsed->num_words > module.code.size() - module.offset) return SPV_ERROR_INVALID_BINARY;
            Instruction instruction{module.code.subspan(module.offset, parsed->num_words),
                                    parsed->type_id, parsed->result_id, parsed->ext_inst_type, {}};
            for (std::uint16_t i = 0; i < parsed->num_operands; ++i) {
                const auto& operand = parsed->operands[i];
                if (operand.type < SPV_OPERAND_TYPE_ID || operand.type > SPV_OPERAND_TYPE_SCOPE_ID) continue;
                if (instruction.words[operand.offset] >= module.definitions.size()) return SPV_ERROR_INVALID_ID;
                if (operand.type == SPV_OPERAND_TYPE_ID) instruction.id_operands.push_back(operand.offset);
            }
            module.offset += parsed->num_words;
            module.instructions.push_back(std::move(instruction));
            return SPV_SUCCESS;
        };
        if (spvBinaryParse(context.get(), this, code.data(), code.size(), nullptr, read, nullptr) != SPV_SUCCESS) {
            return false;
        }
        for (const auto& instruction : instructions) {
            if (!instruction.result) continue;
            if (definitions[instruction.result]) return false;
            definitions[instruction.result] = &instruction;
        }
        return true;
    }
};

struct Descriptor {
    std::optional<Id> set;
    std::optional<Id> binding;
};

inline Id DescriptorVariable(const Module& module, Id set, Id binding) {
    std::unordered_map<Id, Descriptor> descriptors;
    for (const auto& i : module.instructions) {
        if (i.Op() == SpvOpGroupDecorate || i.Op() == SpvOpGroupMemberDecorate) return 0;
        if (i.Op() != SpvOpDecorate || i.words.size() != 4) continue;
        if (i.words[2] == SpvDecorationDescriptorSet) descriptors[i.words[1]].set = i.words[3];
        if (i.words[2] == SpvDecorationBinding) descriptors[i.words[1]].binding = i.words[3];
    }
    Id root = 0;
    for (const auto& [id, descriptor] : descriptors) {
        if (descriptor.set != set || descriptor.binding != binding) continue;
        if (root) return 0;
        root = id;
    }
    return root;
}

} // namespace armgt::spirv
