#pragma once

#include "gcn_compile_memory.hpp"
#include "shader_recompiler/ir/microinstruction.h"
#include "shader_recompiler/ir/passes/resource_pass.h"

namespace armgt {

// A GCN waterfall loop broadcasts a resource row, then loads each dword
// of the descriptor from that row. Match all eight addresses independently.
// The byte add may be split across both sides of the byte-to-dword shift.
inline std::optional<GcnCompileMemoryScope::ImageTable> DecodeImageTable(
    const Shader::Optimization::SharpReference& sharp, std::uint32_t image) {
    namespace IR = Shader::IR;
    using Op = IR::Opcode;
    if (sharp.num_dwords != 8) return std::nullopt;
    const auto immediate = [](IR::Value v) { return v.IsImmediate() && v.Type() == IR::Type::U32; };
    const auto split_add = [&](IR::Value& v) -> std::uint32_t {
        const auto* add = v.TryInst();
        if (!add || add->GetOpcode() != Op::IAdd32 || !immediate(add->Arg(1))) return 0;
        v = add->Arg(0);
        return add->Arg(1).U32();
    };

    GcnCompileMemoryScope::ImageTable table{};
    for (unsigned w = 0; w < 8; ++w) {
        const auto* load = sharp.dwords[w].TryInst();
        if (!load || load->GetOpcode() != Op::ReadConstBuffer || !immediate(load->Arg(0))) return std::nullopt;
        auto index = load->Arg(1);
        const auto dw = split_add(index);
        const auto* shift = index.TryInst();
        if (!shift || shift->GetOpcode() != Op::ShiftRightLogical32 ||
            !immediate(shift->Arg(1)) || shift->Arg(1).U32() != 2) return std::nullopt;
        auto bytes = shift->Arg(0);
        const auto offset = std::uint64_t{dw} * 4 + split_add(bytes);
        const auto* mul = bytes.TryInst();
        if (!mul || mul->GetOpcode() != Op::IMul32 || !immediate(mul->Arg(1))) return std::nullopt;
        const auto stride = mul->Arg(1).U32();
        const auto* lane = mul->Arg(0).TryInst();
        if (!lane || lane->GetOpcode() != Op::ReadLane || ((offset | stride) & 3) ||
            offset + 4 > stride) return std::nullopt;
        const auto buffer = load->Arg(0).U32();
        if (!w) {
            table = {image, buffer, stride, static_cast<std::uint32_t>(offset), lane};
        } else if (table.row != lane || table.buffer != buffer || table.stride != stride ||
                   offset != std::uint64_t{table.offset} + w * 4) {
            return std::nullopt;
        }
    }
    return table;
}

} // namespace armgt
