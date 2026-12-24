#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace armgt {

struct MetalGuestColorTarget {
    std::uint32_t base = 0;
    std::uint32_t pitch = 0;
    std::uint32_t slice = 0;
    std::uint32_t view = 0;
    std::uint32_t info = 0;
    std::uint32_t attrib = 0;
    std::uint32_t extent = 0;
    std::uint32_t cmask_base = 0;
    std::uint32_t cmask_slice = 0;
    std::uint32_t fmask_base = 0;
    std::uint32_t fmask_slice = 0;
    std::array<std::uint32_t, 2> clear_words{};

    // CB_COLOR_INFO.FORMAT = INVALID disables a slot even if BASE and the
    // export/write masks still describe the previous render pass.
    constexpr bool IsBound() const { return base != 0 && ((info >> 2) & 0x1fu) != 0; }

    bool operator==(const MetalGuestColorTarget&) const = default;
};

enum class MetalColorOrder { Rgba, Bgra };
enum class MetalColorEncoding {
    Unorm, Srgb, Unorm10, Srgb10, Rg11b10Float, R32Float,
    Rgba16Float, Rg16Float, R16Float, R8Unorm, Rg8Unorm, R16Unorm, Rgba16Unorm, Rgba32Float,
};
enum class MetalColorTiling { Linear, DisplayTiled, RenderTiled };

// StandardReverse and AlternateReverse store logical alpha in the red lane.
// The fixed-function destination-alpha factor always reads the last lane.
// This clamped RGBA8 equation needs the previous pixel in the fragment stage.
constexpr bool NeedsReversedAlphaFetch(std::uint32_t info, std::uint32_t blend) noexcept {
    constexpr auto enable = 1u << 30;
    constexpr auto separate_alpha = 1u << 29;
    constexpr auto rgb = 6u | (2u << 8);  // src * dst.a + dst * src
    constexpr auto alpha = 5u << 24;      // dst.a * (1 - src.a)
    return blend == (enable | separate_alpha | rgb | alpha) &&
           ((info >> 2) & 31u) == 10u && ((info >> 11) & 3u) >= 2u &&
           (info & (3u << 15)) == (1u << 15); // Clamp enabled, bypass clear.
}

struct MetalColorSlices {
    std::uint32_t first = 0;
    std::uint32_t count = 1;

    bool Valid() const { return first < 2048 && count && count <= 2048 - first; }
    std::uint32_t End() const { return first + count; }
    bool operator==(const MetalColorSlices&) const = default;
};

struct MetalColorMetadataRange {
    std::uint64_t address;
    std::size_t bytes;

    bool Overlaps(const MetalColorMetadataRange& other) const {
        return address <= other.address ? other.address - address < bytes
                                        : address - other.address < other.bytes;
    }
    bool operator==(const MetalColorMetadataRange&) const = default;
};

struct MetalColorSurface {
    std::uint64_t address;
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t pitch; // Pixels per guest row.
    MetalColorOrder order;
    MetalColorEncoding encoding;
    MetalColorTiling tiling;
    std::uint32_t tile_mode_index = 0; // Raw CB_COLOR_ATTRIB tile index for color targets.
    std::uint32_t guest_storage_pixels = 0; // Zero when no CB_COLOR_SLICE is available.

    bool repack_11_11_10 = false;
    MetalColorSlices slices;
    std::uint32_t sample_count = 1;   // Guest coverage samples.
    std::uint32_t fragment_count = 1; // Stored color values per pixel.
    std::optional<MetalColorMetadataRange> cmask{};
    std::optional<MetalColorMetadataRange> fmask{};

    bool IsMultisampled() const { return sample_count > 1; }
    // EQAA can cover four positions while storing two fragments. Match the
    // physical texture for Metal PSOs and reuse, and keep coverage for FMASK.
    std::uint32_t RasterSampleCount() const { return IsMultisampled() ? fragment_count : 1u; }

    bool operator==(const MetalColorSurface&) const = default;
    bool SameBacking(const MetalColorSurface& other) const;
    bool IsScanoutFormat() const {
        return encoding == MetalColorEncoding::Unorm || encoding == MetalColorEncoding::Srgb ||
               encoding == MetalColorEncoding::Unorm10 || encoding == MetalColorEncoding::Srgb10;
    }
    std::uint32_t BytesPerPixel() const {
        switch (encoding) {
        case MetalColorEncoding::R8Unorm: return 1;
        case MetalColorEncoding::R16Float:
        case MetalColorEncoding::R16Unorm:
        case MetalColorEncoding::Rg8Unorm: return 2;
        case MetalColorEncoding::Rgba16Float:
        case MetalColorEncoding::Rgba16Unorm: return 8;
        case MetalColorEncoding::Rgba32Float: return 16;
        default: return 4;
        }
    }
    [[nodiscard]] std::optional<std::size_t> GuestSliceBytes() const;
    [[nodiscard]] std::optional<std::size_t> GuestBackingBytes() const;
    // Where a 2D-tiled, single-slice surface keeps its pixels: each row of macro tiles starts `stride` bytes after
    // the last and uses its first `bytes`. The rest of the backing is padding.
    struct UsedTiles {
        std::size_t stride, bytes, rows;
        bool operator==(const UsedTiles&) const = default;
    };
    [[nodiscard]] std::optional<UsedTiles> UsedMacroTiles() const;
    [[nodiscard]] std::optional<std::size_t> LinearReadBytes() const;
    [[nodiscard]] std::optional<std::size_t> DisplayTiledReadBytes() const;
    // A display buffer whose rows are longer than its visible width needs: GT7's PS4 Pro graphics render to a
    // 3840x2160 image and show its top left part.
    bool ShowsPartOfStorage() const { return tiling == MetalColorTiling::DisplayTiled && pitch >= width + 128; }
    [[nodiscard]] bool AliasesVideoOut(const MetalColorSurface& video) const;
};

[[nodiscard]] std::optional<MetalColorSurface> ResolveMetalColorTarget(
    const MetalGuestColorTarget& target);
[[nodiscard]] std::optional<MetalColorSurface> ResolveMetalVideoOutColor(
    std::uint64_t address, std::uint32_t width, std::uint32_t height, std::uint32_t pitch,
    std::uint32_t pixel_format, std::uint32_t tiling_mode);

} // namespace armgt
