#pragma once

#include "armgt/metal_color_surface.hpp"
#include "armgt/metal_guest_texture.hpp"

#include <array>
#include <string>

namespace armgt {

struct MetalGraphicsState;

inline constexpr std::uint32_t kMetalColorFastClear = 1u << 13;

// Single-layer HDR panoramas can exceed 4096 squared. Bound their complete
// padded allocation and retain the normal limit for other attachments.
inline bool RasterExtentAllowed(const MetalColorSurface& target) {
    if (std::uint64_t{target.width} * target.height <= (1u << 24)) return true;
    if (target.encoding != MetalColorEncoding::Rgba16Float || target.IsMultisampled() ||
        target.slices.End() != 1 || target.width > 8192 || target.height > 8192) return false;
    const auto bytes = target.GuestBackingBytes();
    return bytes && *bytes <= (256ull << 20);
}

struct MetalColorFastClear {
    MetalColorSurface surface;
    std::uint64_t cmask_address;
    std::size_t cmask_bytes;
    // Components expected by the native attachment, after any guest format swizzle.
    std::array<double, 3> rgb;
    double alpha = 1.0;
};

[[nodiscard]] std::optional<MetalColorFastClear> ResolveMetalColorFastClear(
    const MetalGraphicsState& state, std::string& error);

struct MetalColorResolve {
    MetalColorSurface source;
    MetalColorSurface destination;
};

[[nodiscard]] std::optional<MetalColorResolve> ResolveMetalColorResolve(
    const MetalGraphicsState& state, std::string& error);

[[nodiscard]] std::optional<MetalColorSurface> ResolveMetalDrawColor(
    const MetalGraphicsState& state, std::string& error);
[[nodiscard]] std::optional<MetalColorSurface> ResolveMetalDrawColor(
    const MetalGraphicsState& state, std::size_t slot, std::string& error);

// Describes the existing guest bytes of an offscreen render attachment as a single 2D level.
[[nodiscard]] std::optional<MetalGuestTexture> DescribeMetalColorBacking(const MetalColorSurface& surface);

[[nodiscard]] bool AliasesMetalColorBacking(const MetalColorSurface& surface,
                                            const MetalGuestTexture& sample);
[[nodiscard]] bool AliasesMetalColorSubregion(const MetalColorSurface& surface,
                                              const MetalGuestTexture& sample);

// Returns the slices of the backing array addressed by a single-level guest image.
[[nodiscard]] std::optional<MetalColorSlices> ResolveMetalColorSampleSlices(
    const MetalColorSurface& surface, const MetalGuestTexture& sample);

struct MetalColorBackingExtent {
    std::uint32_t width;
    std::uint32_t height;
};

// A common top-left region whose pixels have the same guest byte addresses in both views.
[[nodiscard]] std::optional<MetalColorBackingExtent> IntersectMetalColorBacking(
    const MetalColorSurface& a, const MetalColorSurface& b);

} // namespace armgt
