#pragma once

#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_color_attachment.hpp>

#include <cstdlib>
#include <string_view>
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

// A 128x64 RGBA16F Thin2D macro tile spans 64 KiB. At the same
// guest base the first two 128x128 R16F tiles cover exactly those bytes.
// This proves *visible* coverage, not ownership of the remaining pitch
// padding. The caller must independently prove a full newer GPU store.
inline bool DirectHalfColorCovered(const MetalGuestTexture& src, const MetalGuestTexture& dst) {
    const auto full_tile = [](const MetalGuestTexture& image, unsigned width, unsigned height) {
        if (image.type != MetalGuestTextureType::Texture2D || image.layers != 1 || image.guest_first_layer ||
            image.sample_count != 1 || image.mips.size() != 1 || image.repack_11_11_10) return false;
        const auto& m = image.mips.front();
        return !m.guest_offset && m.depth == 1 && m.width && m.height && m.width >= width && m.height >= height &&
               m.pitch_blocks >= m.width && !(m.pitch_blocks % 128) &&
               image.MipLayout(m) == MetalGuestTextureLayout::Thin2D && m.guest_slice_bytes >= 65536;
    };
    return src.address && src.address == dst.address && src.format == MetalGuestTextureFormat::R16Float &&
           dst.format == MetalGuestTextureFormat::Rgba16Float && full_tile(src, 256, 128) && full_tile(dst, 1, 1) &&
           dst.mips.front().width <= 128 && dst.mips.front().height <= 64;
}

// A completed compute producer has already folded its publication failures
// into Failed(). Its archived padding need not block an independent newer
// color write. This never authorizes sampling the archive itself.
inline std::string_view DirectColorArchiveConflict(std::uint64_t sequence, std::uint64_t before,
        bool available, bool dependencies, bool finished, bool alias) {
    if (!sequence || sequence > before) return "archive-order";
    if (!available) return "archive-unavailable";
    if (dependencies && !finished) return "archive-dependencies";
    if (alias) return "archive-alias";
    return {};
}

// The current attachment must cover the entire sampled view. A packed
// bloom target may share padding with an earlier depth surface, but the
// archived depth is never a source for a color sample.
inline bool DirectColorAfterDepthLayout(const MetalColorSurface& surface,
                                       const MetalGuestTexture& image, std::uint64_t bytes,
                                       bool allow_region = false) {
    const bool scalar = image.format == MetalGuestTextureFormat::R16Float &&
                        surface.encoding == MetalColorEncoding::R16Float;
    const bool packed = image.format == MetalGuestTextureFormat::Rg11b10Float &&
                        surface.encoding == MetalColorEncoding::Rg11b10Float &&
                        surface.tiling == MetalColorTiling::RenderTiled && surface.tile_mode_index == 14 &&
                        !surface.cmask && !surface.fmask;
    // Offscreen FP16 UI layers reuse transient depth memory (R506 2c0103).
    const bool half4 = image.format == MetalGuestTextureFormat::Rgba16Float &&
                       surface.encoding == MetalColorEncoding::Rgba16Float &&
                       surface.order == MetalColorOrder::Rgba && !surface.cmask && !surface.fmask;
    const bool shape_ok = (scalar || packed || half4) && !surface.IsMultisampled() &&
                          surface.slices == MetalColorSlices{} && image.type == MetalGuestTextureType::Texture2D &&
                          image.layers == 1 && image.sample_count == 1 && !image.guest_first_layer &&
                          image.mips.size() == 1;
    if (!shape_ok) return false;
    if (image.GuestReadBytes() == bytes && AliasesMetalColorBacking(surface, image)) return true;
    return allow_region && image.GuestReadBytes() <= bytes && !image.mips.front().guest_offset &&
           AliasesMetalColorSubregion(surface, image);
}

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
