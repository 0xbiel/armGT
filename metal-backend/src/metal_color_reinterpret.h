#pragma once

#import <Metal/Metal.h>

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_guest_texture.hpp"

#include <span>
#include <string>

namespace armgt {

struct MetalColorReinterpretSource {
    const MetalGuestTexture* image;
    id<MTLTexture> texture;
    std::uint32_t level;
    std::uint32_t layer;
    std::span<const GuestMemoryRange> gpu_ranges;
};

struct MetalColorReinterpretPipelines {
    id<MTLComputePipelineState> overlay = nil;
    id<MTLComputePipelineState> detile = nil;
};

// The guest snapshot covers the entire target mip. Each source supplies sorted
// absolute GPU-owned ranges inside both its mip slice and the target mip. Ranges
// must be disjoint across all sources.
// The caller orders this command buffer after all producer writes.
[[nodiscard]] id<MTLTexture> EncodeMetalColorReinterpret(
    id<MTLCommandBuffer> commands, const MetalGuestTexture& target, id<MTLBuffer> guest,
    std::span<const MetalColorReinterpretSource> sources, MetalColorReinterpretPipelines& pipelines,
    std::size_t& remaining_scratch, std::string& error);

} // namespace armgt
