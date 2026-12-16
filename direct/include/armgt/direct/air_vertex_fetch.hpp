#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/vertex_fetch.hpp>

namespace armgt::direct::air::vertex {

// At s_swappc_b64 only. The original vertex and instance IDs are i32
// operands in regs[256] and regs[259]. %args and %memN match the shared
// Direct parameter and buffer ABI. The caller proves the SGPR clobbers
// (s0:s1 and every descriptor destination) are dead until overwritten.
[[nodiscard]] bool EmitFetch(Builder& out, const VertexFetchPlan& plan,
                             std::array<std::string, 512>& regs, std::string& error);

// One IDXEN formatted MUBUF load in the shader body. The caller validates
// the current V# control and merges writes under EXEC, when needed.
[[nodiscard]] bool EmitFormatted(Builder& out, const Instruction& ins, std::uint32_t slot,
    std::uint32_t control, std::array<std::string, 512>& regs, std::string& error);

} // namespace armgt::direct::air::vertex
