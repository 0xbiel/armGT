#pragma once

#import <Metal/Metal.h>

namespace armgt::metal {

// Only a preceding encoder on this same tracked command buffer can be
// consumed before commit. The buffer itself then publishes both results.
inline bool DirectInlineColorWriter(bool same_producer, bool publication_dependencies, bool failed,
                                    id<MTLCommandBuffer> commands, id<MTLCommandBuffer> writer,
                                    id<MTLTexture> texture) {
    return same_producer && !publication_dependencies && !failed && commands && writer == commands &&
           commands.status <= MTLCommandBufferStatusEnqueued && commands.retainedReferences &&
           texture && texture.device == commands.device &&
           texture.hazardTrackingMode == MTLHazardTrackingModeTracked &&
           (texture.usage & MTLTextureUsageShaderRead);
}

} // namespace armgt::metal
