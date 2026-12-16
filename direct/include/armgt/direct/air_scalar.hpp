#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/decode.hpp>

#include <array>
#include <bitset>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace armgt::direct::air {

struct ScalarValue {
    std::uint32_t dst;
    std::string value;
};

// All values except SCC (register 128, i1) are raw i32. An empty string
// means that the source is absent or the selector is unsupported.
[[nodiscard]] std::string Source(Builder& builder,
                                 const std::array<std::string, 512>& regs,
                                 std::uint32_t selector, std::uint32_t literal);

// Build only the requested writes. Every read observes the pre-instruction
// register file. The two mask options require a proof from the caller.
[[nodiscard]] std::optional<std::vector<ScalarValue>> BuildScalar(
    Builder& builder, const Instruction& inst, const std::array<std::string, 512>& regs,
    const std::bitset<512>& live, bool quad_vote = false, bool whole_quad = false);

} // namespace armgt::direct::air

