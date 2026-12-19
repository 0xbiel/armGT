#pragma once
#include <armgt/direct/flow.hpp>
#include <armgt/direct/patch.hpp>
#include <cstdint>
#include <span>
#include <optional>
#include <string>
#include <vector>

namespace armgt::direct {
// A row-load offset is within one patch's 4 x 36-byte source. Factor
// offsets use the packed external layout, not the LDS float4 spacing.
enum class QuadOp : std::uint8_t { RowLoad, FactorWrite, FactorMirror };
struct QuadTransfer {
    QuadOp op;
    unsigned instruction;
    unsigned byte_offset;
    unsigned vgpr;
    bool operator==(const QuadTransfer&) const = default;
};
// The results apply only to the same validated PatchLayout, thread mode,
// source program and user-data ABI. Resource and output binding still need
// independent compilation and checks on each draw.
struct QuadAccess {
    Program program;
    std::vector<QuadTransfer> words;
};
enum class QuadStage { Hull, Domain, IndexedDomain };
[[nodiscard]] std::optional<QuadAccess> PlanQuadAccess(std::span<const std::uint32_t> code, QuadStage stage,
                                                       const QuadGroups::Group& group, std::string& error,
                                                       std::uint32_t ls_hs_config = IndexedQuad::config);
} // namespace armgt::direct
