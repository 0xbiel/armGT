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

// Both the preflight and the mixed-image blit look up one 2D producer
// at a time. Leaving the array type here rejects a real 2D mip writer
// before its pitch, slice, layout and GPU ownership can be checked.
inline MetalGuestTexture MetalMixedImageSlice(const MetalGuestTexture& image) {
    auto slice = image;
    slice.mips.resize(1);
    slice.swizzle = {MetalGuestSwizzle::Red, MetalGuestSwizzle::Green,
                     MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha};
    slice.type = MetalGuestTextureType::Texture2D;
    slice.layers = 1;
    return slice;
}

inline void SelectMetalMixedImageSlice(MetalGuestTexture& slice, const MetalGuestTexture& image,
                                       const MetalGuestTextureMip& mip, std::uint32_t layer) {
    slice.layout = image.MipLayout(mip);
    slice.guest_first_layer = image.guest_first_layer + layer;
    slice.mips.front() = mip;
    slice.mips.front().guest_offset += layer * image.GuestLayerBytes(mip);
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

// The small, single-mip reflection input can be assembled from six
// independently retained faces. This does not prove current ownership.
inline bool MetalDirectSmallComputeCube(const MetalGuestTexture& image) noexcept {
    if (image.mips.size() != 1 || image.layers != 6 || !image.address ||
        !MetalDirectCubeBacking(image)) return false;
    const auto& mip = image.mips.front();
    const auto stride = image.GuestLayerBytes(mip);
    return (mip.width == 32 || mip.width == 64) && mip.pitch_blocks == mip.width &&
           stride == image.TightSliceBytes(mip) && stride == std::uint64_t{mip.width} * mip.height * 4;
}

// Only request PixelFormatView on complete CPU uploads. This does not
// authorize a shader interface, which still requires a type-11 descriptor.
inline bool MetalDirectCubeUpload(const MetalGuestTexture& image) noexcept {
    if (image.format == MetalGuestTextureFormat::Rgba8Unorm ||
        image.format == MetalGuestTextureFormat::Bc6hUfloat ||
        image.format == MetalGuestTextureFormat::Bc6hSfloat) {
        return !image.repack_11_11_10 && MetalDirectCubeShape(image) &&
               (image.layout == MetalGuestTextureLayout::Linear ||
                image.layout == MetalGuestTextureLayout::Thin1D ||
                image.layout == MetalGuestTextureLayout::Thin2D);
    }
    return MetalDirectCubeBacking(image);
}

} // namespace armgt
