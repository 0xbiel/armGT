#pragma once

#import <Metal/Metal.h>

#include <string>

namespace armgt {

[[nodiscard]] id<MTLTexture> EncodeMetalDepthFloatCopy(
    id<MTLCommandBuffer> commands, id<MTLTexture> depth, NSUInteger slice, MTLSize extent,
    id<MTLComputePipelineState> __strong& pipeline, std::string& error,
    id<MTLTexture> recycled_dst = nil);

} // namespace armgt
