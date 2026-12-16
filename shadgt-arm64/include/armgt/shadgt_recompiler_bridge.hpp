#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace armgt {

// Compiles a minimal PS4 GCN compute shader (s_endpgm) to SPIR-V using
// RyGT7's pinned shadGT recompiler running natively on arm64-apple-darwin.
bool CompileMinimalGcnComputeToSpirv(std::vector<std::uint32_t>& out_spirv,
                                     std::string& out_error);

// Compiles arbitrary PS4 GCN compute shader words to SPIR-V natively on arm64.
bool CompileGcnComputeToSpirv(const std::uint32_t* gcn_words,
                              std::size_t word_count,
                              std::uint32_t wg_x,
                              std::uint32_t wg_y,
                              std::uint32_t wg_z,
                              std::vector<std::uint32_t>& out_spirv,
                              std::string& out_error,
                              std::span<const std::uint32_t> user_data = {});

} // namespace armgt
