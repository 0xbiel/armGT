#pragma once

#include "armgt/srt_walker_arm64.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt {

enum class GcnGraphicsStage { Vertex, Fragment };

// Expects a complete, trusted PS4 GCN program supported by shadGT. Configures a
// vertex ID input and a single uncompressed float4 color export, with no user data.
[[nodiscard]] bool CompileGcnGraphicsToSpirv(GcnGraphicsStage stage,
                                             std::span<const std::uint32_t> gcn_words,
                                             std::vector<std::uint32_t>& spirv,
                                             std::string& error);

struct GcnHullProgram {
    std::span<const std::uint32_t> code;
    std::span<const std::uint32_t, SrtLayout::kUserDataDwords> user_data;
    std::uint64_t address;
    std::uint64_t orb_hash;
    std::uint32_t resources1;
    std::uint32_t resources2;
    std::uint32_t ls_hs_config;
    std::uint32_t tess_config;
};

struct GcnHullCompilation {
    struct TessellationConstants {
        std::optional<std::uint32_t> pointer_register;
        std::uint32_t descriptor_dword;
        std::array<std::uint32_t, 9> words;

        [[nodiscard]] bool Matches(std::span<const std::uint32_t, SrtLayout::kUserDataDwords> user_data,
                                   SrtReadContext reader, std::string& error) const;
    };

    std::vector<std::uint32_t> spirv;
    SrtLayout srt;
    std::uint32_t local_stride;
    std::uint32_t output_control_points;
    TessellationConstants tessellation_constants;
};

// Compiles an owned GCN snapshot with the draw's hull registers and CPU-visible guest data.
[[nodiscard]] std::optional<GcnHullCompilation> CompileGcnHullToSpirv(
    const GcnHullProgram& input, SrtReadContext reader, std::string& error);

} // namespace armgt
