#pragma once

#include <armgt/direct/buffer.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_backend.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <span>

namespace armgt::metal {

// Called once per newly declined kernel under ARMGT_DIRECT_PASS_STATS. The
// three inner loops implement indexed VGPR access during a tree walk. Only
// inspect the two adjacent V# loads, never the tree, points or matrix.
inline void ProbeDirectTreeBuffers(const MetalGuestComputeDispatch& d, const MetalGuestShader& shader,
                                   const GuestMemoryMap& memory,
                                   const std::function<bool(GuestMemoryRange)>& readable) {
    using U = std::uint32_t;
    using Group = std::array<U, 3>;
    if (shader.code.size() != 188 || d.pgm_rsrc1 != 0x2c00c7u || d.pgm_rsrc2 != 0x9au ||
        d.workgroup_size != Group{64, 1, 1} || d.group_count != Group{1, 1, 1} ||
        d.group_start != Group{} || d.partial_workgroup_size != Group{} || d.indirect_args_address || !readable)
        return;
    const auto program = direct::AnalyzeFlow(shader.code);
    if (!program || program.loops != 4) return;
    const auto load = [&](U pc, U offset) {
        const auto i = std::ranges::find(program.instructions, pc, &direct::Instruction::pc);
        return i != program.instructions.end() && i->format == direct::Format::Smrd && i->opcode == 2 &&
               (i->lo & 0x3fffffu) == ((4u << 15) | 0x100u | offset);
    };
    const auto buffer = [&](U pc, U op, U base) {
        const auto i = std::ranges::find(program.instructions, pc, &direct::Instruction::pc);
        return i != program.instructions.end() && i->format == direct::Format::Mubuf && i->opcode == op &&
               (i->lo & 0x0203ffffu) == 0x2000u && (i->hi >> 16) == (0x8000u | (base / 4));
    };
    if (!load(58, 1) || !load(165, 5) || !buffer(6, 2, 4) || !buffer(62, 12, 4) ||
        !buffer(167, 15, 4) || !buffer(185, 4, 8)) return;

    const auto& u = d.user_data;
    const auto root = std::uint64_t{u[0]} | (std::uint64_t{u[1]} << 32);
    std::array<U, 8> table{};
    if (!root || (root & 3u) || root > (1ull << 40) - 4 - sizeof(table)) return;
    const auto mapping = memory.MappingGeneration(), sequence = memory.RendererWriteSequence();
    const GuestMemoryRange range{root + 4, sizeof(table)};
    if (!memory.HasUniqueBacking(range) || memory.RangeMayFileAlias(range.address, range.size) || !readable(range) ||
        !memory.VisitCpuSubresource(range.address, range.size,
            [](void* dst, std::span<const std::byte> bytes) noexcept {
                std::memcpy(dst, bytes.data(), bytes.size());
            }, table.data()) ||
        mapping != memory.MappingGeneration() || sequence != memory.RendererWriteSequence()) {
        std::fprintf(stderr, "[armgt-direct-tree] table_ready=0\n");
        return;
    }
    const auto shape = [&](const char* role, std::span<const U, 4> desc) {
        const auto b = direct::DecodeBuffer(desc);
        if (!b || b->unbound || b->address > (1ull << 40) - b->byte_length ||
            !memory.IsValidMapping(b->address, b->byte_length)) {
            std::fprintf(stderr, "[armgt-direct-tree] role=%s valid=0\n", role);
            return;
        }
        std::fprintf(stderr, "[armgt-direct-tree] role=%s stride=%u records=%u data=%u number=%u channels=%x\n",
                     role, b->stride, b->num_records, (desc[3] >> 15) & 15u, (desc[3] >> 12) & 7u, desc[3] & 4095u);
    };
    shape("vertices", std::span{u}.subspan<4, 4>());
    shape("output", std::span{u}.subspan<8, 4>());
    shape("nodes", std::span{table}.first<4>());
    shape("points", std::span{table}.last<4>());
}

} // namespace armgt::metal
