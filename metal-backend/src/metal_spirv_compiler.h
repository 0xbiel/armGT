#pragma once

#include "armgt/metal_msl_source.hpp"

#include <spirv_cross/spirv_cross_c.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace armgt {

// Memoized pre-SPIRV-Cross pipeline (decoration cleanup + spirv-opt). Thread-safe. An empty
// result means "use the input words unchanged".
[[nodiscard]] std::shared_ptr<const std::vector<std::uint32_t>> PrepareSpirvForMetalShared(
    std::span<const std::uint32_t> words);

// Apple Silicon Metal's simd_broadcast_first() reads inactive/exited lanes inside divergent loops
// in per-sample MSAA fragment shaders, causing GCN waterfall loops to hang the GPU. Replacing it
// with simd_min() selects an active lane's exact value without the driver/hardware bug.
bool PatchMetalFragmentSubgroupBroadcastFirst(std::string& msl);
// Fragment inputs fs_first_attrN read the first corner of a triangle for attribute N, which the shader
// also blends (see adapt_shader_memory.cmake). They arrive in a flat copy of the attribute, this many
// locations higher. Adds the copies to the vertex or domain shader that feeds the fragment shader.
inline constexpr unsigned kFirstCornerLocation = 40;
void AddFirstCornerOutputs(std::string& producer, std::string_view fragment);
void NormalizeMetalFragmentSource(std::string& msl);

class MetalSpirvCompiler {
public:
    [[nodiscard]] static std::optional<MetalSpirvCompiler> Create(
        std::span<const std::uint32_t> words, SpvExecutionModel model,
        const char* stage, std::string& error);

    [[nodiscard]] bool Check(spvc_result result, std::string_view operation) const;
    [[nodiscard]] bool SetBool(spvc_compiler_option option, bool value) const;
    [[nodiscard]] bool SetUint(spvc_compiler_option option, unsigned value) const;
    [[nodiscard]] std::optional<MetalMslSource> Compile() const;

    spvc_compiler Handle() const { return compiler_; }
    spvc_resources Resources() const { return resources_; }

private:
    MetalSpirvCompiler(spvc_context context, SpvExecutionModel model, const char* stage,
                       std::string& error);

    std::unique_ptr<spvc_context_s, decltype(&spvc_context_destroy)> context_;
    spvc_compiler compiler_ = nullptr;
    spvc_resources resources_ = nullptr;
    spvc_compiler_options options_ = nullptr;
    SpvExecutionModel model_;
    const char* stage_;
    std::string& error_;
    std::string entry_;
};

} // namespace armgt
