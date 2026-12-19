#pragma once

#include <armgt/direct/resources.hpp>

namespace armgt::direct::detail {

// A lane restore can identify a word of a previously proven SMRD. This is
// an origin, not a second load: it neither binds a new resource nor pins a
// register pair. Only independently proven fixed-lane saves supply entries.
struct RestoredWord {
    std::uint32_t root = kNoSgpr;
    std::uint32_t offset{}; // dwords
};

ResourcePlan AnalyzeLaneResources(std::span<const std::uint32_t> code,
                                  std::span<const Instruction> instructions,
                                  unsigned users, std::span<const RestoredWord> restores,
                                  bool packed_quad_stores=false);

// Fragment descriptor provenance only. The shader lowering must still
// prove scalar-load retirement, bank liveness and EXEC coverage.
ResourcePlan AnalyzeFragmentPrefixLaneResources(std::span<const std::uint32_t> code,
    std::span<const Instruction> instructions, unsigned users);

} // namespace armgt::direct::detail
