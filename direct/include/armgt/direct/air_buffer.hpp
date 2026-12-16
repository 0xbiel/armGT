#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/buffer.hpp>

#include <array>
#include <optional>
#include <string>
#include <string_view>

namespace armgt::direct::air {

// Emits one checked raw-buffer read. pointer is an i32 addrspace(1)* SSA
// name. Other inputs are i32 SSA names or decimal i32 constants. The caller
// binds a valid, aligned device pointer and caps byte_length at both the
// descriptor size and the physical mapping. Unused output names are empty.
// Failure leaves the builder unchanged.
[[nodiscard]] std::optional<std::array<std::string, 4>> BuildBuffer(
    Builder& out, const Instruction&, const ResourceUse&, std::string_view pointer,
    std::string_view byte_length, std::string_view stride, std::string_view index = {},
    std::string_view vector_offset = {}, std::string_view scalar_offset = {});

} // namespace armgt::direct::air
