#pragma once

#include <armgt/direct/decode.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace armgt::direct {

struct RelativeLoop {
    std::size_t begin, end; // Instruction indices. End is exclusive.
    std::uint32_t index;    // Scaled offset VGPR, exactly 0 or 3 for participating lanes.
    std::uint32_t selector; // Input VGPR, 0 or 1 at the multiply. May be overwritten.
    std::array<std::uint32_t, 3> base, dst;
};

// Given the complete decoded program and allocated register counts, prove a
// lane-grouped read equivalent to three masked, bit-preserving selects.
// At entry snapshot vgpr[index]. For k in [0,3) and each active lane,
//   vgpr[dst[k]] = offset == 0 ? vgpr[base[k]] : vgpr[base[k] + 3].
// The caller retains the original predicates and instructions outside [begin,end).
// On failure keep the original path. Pass the hardware SGPR limit if known.
[[nodiscard]] std::optional<RelativeLoop> MatchRelativeLoop(
    std::span<const Instruction> code, std::size_t begin, std::uint32_t vgpr_count,
    std::uint32_t sgpr_count = 104) noexcept;

} // namespace armgt::direct

