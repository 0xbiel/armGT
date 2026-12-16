#pragma once

#include <armgt/metal_guest_texture.hpp>
#include <cstdlib>
#include <cstring>

namespace armgt {

// Share this process-wide gate with the ordinary upload cache. A texture
// uploaded before its first Direct use must also permit an exact cube view.
inline bool MetalDirectCubeArraysEnabled() noexcept {
    static const bool enabled = [] {
        const auto* v = std::getenv("ARMGT_DIRECT_CUBE_ARRAYS");
        return v && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

inline bool MetalDirectCubeShape(const MetalGuestTexture& image) noexcept {
    return image.type == MetalGuestTextureType::Texture2DArray &&
           image.layers >= 6 && !(image.layers % 6) && !(image.guest_first_layer % 6) &&
           !image.min_lod_fixed && image.sample_count == 1 && !image.mips.empty() &&
           image.mips.front().depth == 1 && image.mips.front().width == image.mips.front().height;
}

// Additional proof required for a non-array sample of a cube array.
inline bool MetalDirectCubeBacking(const MetalGuestTexture& image) noexcept {
    if (image.repack_11_11_10) {
        // Raw format 7 moves guest X/Z to Metal B/R. The shared decoder
        // swaps output slots 0 and 2. Those operations agree only if the
        // original selectors commute with the red/blue permutation.
        using C = MetalGuestSwizzle;
        const auto swap = [](C c) { return c == C::Red ? C::Blue : c == C::Blue ? C::Red : c; };
        const auto& s = image.swizzle;
        if (s[0] != swap(s[2]) || s[1] != swap(s[1]) || s[3] != swap(s[3])) return false;
    }
    return MetalDirectCubeShape(image) && image.layout == MetalGuestTextureLayout::Thin1D &&
           image.format == MetalGuestTextureFormat::Rg11b10Float;
}

// Only request PixelFormatView on complete CPU uploads. This does not
// authorize a shader interface, which still requires a type-11 descriptor.
inline bool MetalDirectCubeUpload(const MetalGuestTexture& image) noexcept {
    if (image.format != MetalGuestTextureFormat::Rgba8Unorm) return MetalDirectCubeBacking(image);
    return !image.repack_11_11_10 && MetalDirectCubeShape(image) &&
           (image.layout == MetalGuestTextureLayout::Linear ||
            image.layout == MetalGuestTextureLayout::Thin1D);
}

} // namespace armgt
