#pragma once

#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_color_attachment.hpp>

#include <cstdlib>
#include <cstring>

namespace armgt::metal {

// A failed or deferred draw can leave a complete initial load in its local
// attachment. A CPU seed is readable only within the same graphics epoch.
// It never establishes GPU ownership or a write to the guest allocation.
struct DirectColorSeed {
    std::uint64_t command{}, epoch{}, mapping{}, writes{};

    static bool Enabled() {
        static const bool enabled = [] {
            const auto* value = std::getenv("ARMGT_DIRECT_CPU_COLOR_SEED");
            return value && std::strcmp(value, "1") == 0;
        }();
        return enabled;
    }

    static DirectColorSeed Capture(const GuestMemoryMap& map, std::uint64_t command, std::uint64_t epoch,
                                   bool enabled) {
        if (!enabled) return {};
        return {command, epoch, map.MappingGeneration(), map.RendererWriteSequence()};
    }

    bool Current(const GuestMemoryMap& map, std::uint64_t current_command,
                 std::uint64_t current_epoch, GuestMemoryRange range) const {
        return command && command == current_command && epoch && epoch == current_epoch &&
               mapping == map.MappingGeneration() && !map.IsSubresourceGpuWritten(range.address, range.size) &&
               !map.WrittenSince(writes, range);
    }
};

inline bool DirectSeedLayout(const MetalColorSurface& surface, const MetalGuestTexture& image,
                             std::uint64_t bytes) {
    return surface.order == MetalColorOrder::Rgba && surface.slices == MetalColorSlices{} &&
           surface.sample_count == 1 && surface.fragment_count == 1 && !surface.cmask && !surface.fmask &&
           ((surface.encoding == MetalColorEncoding::Unorm && image.format == MetalGuestTextureFormat::Rgba8Unorm) ||
            (surface.encoding == MetalColorEncoding::Rgba16Float && image.format == MetalGuestTextureFormat::Rgba16Float)) &&
           image.type == MetalGuestTextureType::Texture2D && image.sample_count == 1 && image.layers == 1 &&
           !image.guest_first_layer && image.address == surface.address && image.mips.size() == 1 &&
           !image.mips.front().guest_offset && bytes && image.GuestReadBytes() == bytes &&
           AliasesMetalColorBacking(surface, image);
}

} // namespace armgt::metal
