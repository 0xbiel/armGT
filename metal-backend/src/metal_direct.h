#pragma once

#import <Metal/Metal.h>
#include "armgt/metal_direct.hpp"
#include "armgt/metal_tessellation_shader.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace armgt {
struct MetalGuestGraphicsProgram;

[[nodiscard]] bool MatchMetalDirectImages(const direct::FragmentInfo&, const MetalShaderInputMemory&,
                                         const MetalGuestGraphicsProgram&);
[[nodiscard]] bool MatchMetalDirectVertex(const direct::air::VertexEntry&, const MetalShaderInputMemory&,
                                         const MetalGuestGraphicsProgram&);

namespace metal {
inline bool DirectRawAddressEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_DIRECT_LIVERPOOL_RAW");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline bool DirectRootAliasEnabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_DIRECT_PS_ROOT_ALIAS");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

inline bool TraceDirect() {
    static const bool trace = [] {
        const char* value = std::getenv("ARMGT_DIRECT_TRACE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return trace;
}
} // namespace metal

[[nodiscard]] std::optional<MetalDirectAir> CompileMetalDirectVertex(
    std::span<const std::uint32_t> words, const MetalGraphicsState& state,
    const MetalShaderInputMemory& memory, const metal::DirectLink& link, std::string& error,
    std::span<const std::uint32_t> pixel_words = {});

[[nodiscard]] bool DescribeMetalDirectFragment(const MetalDirectFragment& fragment,
                                              MetalTessellationMslStage& stage, std::string& error);

// Populate the native vertex binding table only. AIR never enters the MSL cache.
[[nodiscard]] bool PrepareMetalDirectVertexStage(const MetalDirectAir& air,
                                                MetalTessellationMslStage& stage, std::string& error);

// One worker owns this pair. A vertex-cache waiter always gets a nil
// fragment and must load its own (possibly different) fragment module.
struct MetalDirectFunctions {
    id<MTLFunction> vertex = nil;
    id<MTLFunction> fragment = nil;
};

// No cache, dispatch, or draw work. Returns an empty pair on any failure.
[[nodiscard]] MetalDirectFunctions TryMetalDirectCombined(id<MTLDevice> device,
    const MetalDirectAir& vertex, const MetalDirectAir& fragment, std::size_t max_library_bytes);

// Assemble and load on a background pipeline worker only.
[[nodiscard]] id<MTLFunction> LoadMetalDirectFunction(id<MTLDevice> device,
                                                     const MetalDirectAir& air, std::string& error);
} // namespace armgt
