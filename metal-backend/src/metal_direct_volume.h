#pragma once

#include "metal_direct_mip.h"

namespace armgt::metal {

inline bool DirectComputeVolumeEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_COMPUTE_VOLUME");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled;
}

inline bool DirectColorLutEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_COLOR_LUT");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled && DirectComputeVolumeEnabled();
}

inline bool DirectComputeVolumeFormat(MetalGuestTextureFormat format) {
    return (format == MetalGuestTextureFormat::Rg11b10Float && DirectComputeVolumeEnabled()) ||
           (format == MetalGuestTextureFormat::Rgba16Float && DirectColorLutEnabled());
}

inline bool DirectVolumeArchiveEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_VOLUME_ARCHIVE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled && DirectComputeVolumeEnabled();
}

// A D3 level is one volume, including the guest's tiled Z padding. Keep
// its exact storage description. Do not normalize it into a D2 slice.
[[nodiscard]] inline std::optional<MetalGuestTexture> DirectComputeSampleMip(
        const MetalGuestTexture& image, std::size_t level = 0) {
    if (image.type != MetalGuestTextureType::Texture3D) return DirectSampleMip(image, level);
    if (!DirectComputeVolumeFormat(image.format) || level || image.mips.size() != 1 ||
        image.sample_count != 1 ||
        image.layers != 1 || image.guest_first_layer || image.min_lod_fixed ||
        !IsAddressableMetalGuestTexture(image.address)) return std::nullopt;
    using Layout = MetalGuestTextureLayout;
    const auto& m = image.mips.front();
    // The color transform is a full 64³ table of half-float quads.
    // Storage is unswizzled. DirectComputeView applies the sampled T# once.
    if (image.format == MetalGuestTextureFormat::Rgba16Float &&
        (image.layout != Layout::Thick1D || m.width != 64 || m.height != 64 || m.depth != 64 ||
         m.pitch_blocks != 64 || m.guest_slice_bytes != 64u * 64u * 8u || image.repack_11_11_10))
        return std::nullopt;
    const auto remaining = kLiverpoolGpuAddressLimit - image.address;
    if (m.guest_offset || !m.width || !m.height || !m.depth || m.pitch_blocks < m.width ||
        m.width > kMaxMetalGuestVolumeExtent || m.height > kMaxMetalGuestVolumeExtent ||
        m.depth > kMaxMetalGuestVolumeExtent || image.MipLayout(m) != image.layout ||
        (image.layout != Layout::Linear && image.layout != Layout::Thin1D && image.layout != Layout::Thick1D) ||
        m.guest_slice_bytes < std::uint64_t{m.pitch_blocks} * m.height * image.BytesPerBlock() ||
        m.guest_slice_bytes > remaining || image.GuestLayerBytes(m) > remaining) return std::nullopt;
    return image;
}

} // namespace armgt::metal
