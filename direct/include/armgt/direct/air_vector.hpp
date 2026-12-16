#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/decode.hpp>

#include <array>
#include <optional>
#include <string>

namespace armgt::direct::air {

struct VectorResult {
    std::string value; // i32 raw bits, absent for mask-only operations
    std::string mask;  // i1, absent when the instruction has no predicate destination
};

// Arguments and outputs are SSA operands or constants. Caller resolves
// old destination inputs and literal selectors from DecodeVector first.
// Special lane/count/relative forms require the caller's execution state.
[[nodiscard]] std::optional<VectorResult> BuildVector(
    Builder& out, const Instruction& ins, const std::array<std::string, 3>& src,
    const std::string& mask);

} // namespace armgt::direct::air
