#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

struct MetalImageTable {
    std::vector<std::uint32_t> spirv;
    std::vector<std::uint32_t> bindings;
    static constexpr std::uint32_t kFirstValidityBit = 32;
};

// Lower a post-tessellation sample selected by a GCN lane broadcast to
// individually bound 2D textures. The caller must reserve valid_images[1].
// The descriptor index is still evaluated by the guest shader on the GPU.
std::optional<MetalImageTable> ExpandMetalImageTable(
    std::span<const std::uint32_t> spirv, std::uint32_t binding, std::uint32_t image_index,
    std::uint32_t broadcast_id, std::uint32_t rows);

} // namespace armgt
