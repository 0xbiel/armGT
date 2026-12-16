#pragma once

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace armgt::metal {

// Only bound reusable resources. In-flight draws and compute submissions
// retain their own allocations until Metal is finished with them.
struct MetalCacheLimits {
    static constexpr std::size_t upload_slab_bytes = 4u << 20;
    std::size_t upload_slabs;
    std::size_t feedback_bytes;
    std::size_t raster_bytes;
    std::size_t compute_bytes;
    std::size_t functions;
    std::size_t window_bytes;
    std::size_t max_window_bytes;
    std::size_t prepared_spirv_bytes;
};

constexpr MetalCacheLimits CacheLimitsFor(bool low_memory) {
    // Keep windows narrow, but retain enough views for the ring of guest
    // buffers used by consecutive frames. Churning those views also pins
    // evicted buffers until their in-flight commands retire.
    if (low_memory) return {6, 36u << 20, 20u << 20, 8u << 20, 384, 1u << 20, 640u << 20, 48u << 20};
    return {24, 128u << 20, 192u << 20, 64u << 20, 4096, 4u << 20, 4096ull << 20, 256u << 20};
}

inline const MetalCacheLimits& CacheLimits() {
    static const auto limits = [] {
        const char* value = std::getenv("ARMGT_LOW_MEMORY");
        return CacheLimitsFor(value && std::strcmp(value, "1") == 0);
    }();
    return limits;
}

} // namespace armgt::metal
