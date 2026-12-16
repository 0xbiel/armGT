#pragma once

#import <Metal/Metal.h>

#include <cstdint>

namespace armgt {

// ARMGT_METAL_DEFERRED_ENCODE=1: raster render encoders are proxies whose hot calls (state,
// bindings, draws) are recorded into a single-producer ring and replayed on one encode
// thread, which also creates the real encoder. endEncoding returns only after the replay has
// caught up, so the command buffer is free for the caller again exactly as before. Calls the
// proxy does not record drain the ring and run synchronously on the real encoder.
bool DeferredRenderEncodingEnabled();

id<MTLRenderCommandEncoder> MakeDeferredRenderEncoder(id<MTLCommandBuffer> commands,
                                                      MTLRenderPassDescriptor* pass);

struct DeferredEncodeStats {
    std::uint64_t records = 0;      // recorded calls
    std::uint64_t encoders = 0;     // proxy encoders created
    std::uint64_t syncs = 0;        // forwarded (synchronous) calls
    std::uint64_t drain_ns = 0;     // render-thread time spent waiting for the replay
    std::uint64_t full_ns = 0;      // render-thread time spent waiting for ring space
    std::uint64_t replay_ns = 0;    // encode-thread time spent in Metal calls
};
DeferredEncodeStats TakeDeferredEncodeStats();

}  // namespace armgt
