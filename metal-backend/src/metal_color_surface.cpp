#include "armgt/metal_color_surface.hpp"
#include "metal_display_detile.metal"

#include <limits>

namespace armgt {
namespace {

constexpr std::uint32_t kMaxTextureExtent = 16384;
constexpr std::uint64_t kGuestAddressLimit = std::uint64_t{1} << 40;
constexpr std::uint32_t kBytesPerPixel = 4;
constexpr std::uint32_t kPixelsPerSliceTile = 64;
constexpr std::uint32_t kCmaskTileMask = 0x3fffu;
constexpr std::uint32_t kCmaskTileBytes = 128;
constexpr std::uint32_t kFmaskTileMask = 0x3fffffu;
constexpr std::uint32_t kFastClear = 1u << 13;
constexpr std::uint32_t kFmaskCompression = 1u << 14;
constexpr std::uint32_t kUnsupportedMultisampleInfo = (1u << 19) | (0x3fu << 26);
constexpr std::uint32_t kFormat8 = 1;
constexpr std::uint32_t kFormat16 = 2;
constexpr std::uint32_t kFormat8_8 = 3;
constexpr std::uint32_t kFormat32 = 4;
constexpr std::uint32_t kFormat16_16 = 5;
constexpr std::uint32_t kFormat10_11_11 = 6;
constexpr std::uint32_t kFormat11_11_10 = 7;
constexpr std::uint32_t kFormat2_10_10_10 = 9;
constexpr std::uint32_t kFormat8888 = 10;
constexpr std::uint32_t kFormat16_16_16_16 = 12;
constexpr std::uint32_t kFormat32_32_32_32 = 14;
constexpr std::uint32_t kCbNumberUnorm = 0;
constexpr std::uint32_t kCbNumberSrgb = 6;
constexpr std::uint32_t kCbNumberFloat = 7;
constexpr std::uint32_t kTileDepth2DThin64 = 0;
constexpr std::uint32_t kTileDisplayLinearAligned = 8;
constexpr std::uint32_t kTileDisplay2DThin = 10;
constexpr std::uint32_t kTileThin1DThin = 13;
constexpr std::uint32_t kTileThin2DThin = 14;
constexpr std::uint32_t kVideoOutBgraSrgb = 0x80000000;
constexpr std::uint32_t kVideoOutRgbaSrgb = 0x80002200;
constexpr std::uint32_t kVideoOutA2R10G10B10Srgb = 0x88000000;
constexpr std::uint32_t kVideoOutA2R10G10B10 = 0x88060000;
constexpr std::uint32_t kVideoOutTile = 0;
constexpr std::uint32_t kVideoOutLinear = 1;

bool ValidExtent(const MetalColorSurface& surface) {
    return surface.address != 0 && surface.address < kGuestAddressLimit &&
           surface.address % 4 == 0 && surface.width != 0 && surface.height != 0 &&
           surface.width <= surface.pitch && surface.pitch <= kMaxTextureExtent &&
           surface.height <= kMaxTextureExtent;
}

std::optional<std::size_t> CheckedGuestBytes(std::uint64_t address, std::uint64_t size) {
    if (size > kGuestAddressLimit - address || size > std::numeric_limits<std::size_t>::max()) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(size);
}

std::optional<MetalColorMetadataRange> ResolveMetadata(std::uint32_t base, std::uint32_t slice,
                                                       std::uint32_t tile_mask, std::uint32_t tile_bytes) {
    if (!base || (slice & ~tile_mask)) return std::nullopt;
    const auto address = std::uint64_t{base} << 8;
    const auto bytes = CheckedGuestBytes(address, std::uint64_t{slice + 1} * tile_bytes);
    if (!bytes) return std::nullopt;
    return MetalColorMetadataRange{address, *bytes};
}

} // namespace

std::optional<std::size_t> MetalColorSurface::GuestSliceBytes() const {
    if (!ValidExtent(*this) || fragment_count == 0 || fragment_count > 8 ||
        guest_storage_pixels % kPixelsPerSliceTile != 0 ||
        guest_storage_pixels < std::uint64_t{pitch} * height) {
        return std::nullopt;
    }
    return CheckedGuestBytes(address, std::uint64_t{guest_storage_pixels} * BytesPerPixel() *
                                     fragment_count);
}

std::optional<std::size_t> MetalColorSurface::GuestBackingBytes() const {
    const auto stride = GuestSliceBytes();
    if (!stride || !slices.Valid()) return std::nullopt;
    return CheckedGuestBytes(address, std::uint64_t{*stride} * slices.End());
}

std::optional<MetalColorSurface::UsedTiles> MetalColorSurface::UsedMacroTiles() const {
    if (!GuestSliceBytes() || IsMultisampled() || slices != MetalColorSlices{} ||
        (tile_mode_index != kTileDisplay2DThin && tile_mode_index != kTileThin2DThin)) {
        return std::nullopt;
    }
    // 8 pipes. Bank height and aspect depend on the bytes in a micro tile.
    std::uint32_t tile_width = 128, tile_height = 64;
    switch (BytesPerPixel()) {
    case 1: tile_width = 256; tile_height = 128; break;
    case 2: tile_height = 128; break;
    case 4:
    case 8: break;
    case 16: tile_width = 64; break;
    default: return std::nullopt;
    }
    if (pitch % tile_width != 0) return std::nullopt;
    const auto tile_bytes = std::size_t{tile_width} * tile_height * BytesPerPixel();
    return UsedTiles{pitch / tile_width * tile_bytes, (width + tile_width - 1) / tile_width * tile_bytes,
                     (height + tile_height - 1) / tile_height};
}

bool MetalColorSurface::SameBacking(const MetalColorSurface& other) const {
    auto a = *this;
    auto b = other;
    a.slices = {};
    b.slices = {};
    a.cmask = std::nullopt;
    b.cmask = std::nullopt;
    a.fmask = std::nullopt;
    b.fmask = std::nullopt;
    return a == b;
}

std::optional<std::size_t> MetalColorSurface::LinearReadBytes() const {
    if (IsMultisampled() || tiling != MetalColorTiling::Linear || !IsScanoutFormat() ||
        !ValidExtent(*this)) {
        return std::nullopt;
    }
    return CheckedGuestBytes(address, (std::uint64_t{height - 1} * pitch + width) * kBytesPerPixel);
}

std::optional<std::size_t> MetalColorSurface::DisplayTiledReadBytes() const {
    if (IsMultisampled() || tiling != MetalColorTiling::DisplayTiled || !IsScanoutFormat() ||
        !ValidExtent(*this) || pitch % kDisplayTileWidth != 0) {
        return std::nullopt;
    }
    const auto stored_rows = ((height + kDisplayTileHeight - 1) / kDisplayTileHeight) *
                             kDisplayTileHeight;
    return CheckedGuestBytes(address, std::uint64_t{pitch} * stored_rows * kBytesPerPixel);
}

bool MetalColorSurface::AliasesVideoOut(const MetalColorSurface& video) const {
    // The display interprets the same bytes through an sRGB view.
    const bool matching_encoding =
        ((encoding == MetalColorEncoding::Unorm || encoding == MetalColorEncoding::Srgb) &&
         video.encoding == MetalColorEncoding::Srgb) ||
        ((encoding == MetalColorEncoding::Unorm10 || encoding == MetalColorEncoding::Srgb10) &&
         (video.encoding == MetalColorEncoding::Unorm10 ||
          video.encoding == MetalColorEncoding::Srgb10));
    return !IsMultisampled() && !video.IsMultisampled() &&
           slices == MetalColorSlices{} && video.slices == MetalColorSlices{} &&
           address == video.address && pitch == video.pitch &&
           ((width == video.width && height == video.height) ||
            (video.ShowsPartOfStorage() && width >= video.width && height >= video.height)) && order == video.order && tiling == video.tiling &&
           tiling != MetalColorTiling::RenderTiled && matching_encoding;
}

namespace {

std::optional<MetalColorSurface> ResolveMetalColorTargetUncached(const MetalGuestColorTarget& target) {
    const auto format = (target.info >> 2) & 0x1fu;
    const auto number = (target.info >> 8) & 0x7u;
    const auto channels = (target.info >> 11) & 0x3u;
    const bool rgba8 = format == kFormat8888 && (number == kCbNumberUnorm || number == kCbNumberSrgb);
    const bool rgb10a2 = format == kFormat2_10_10_10 && number == kCbNumberUnorm && channels <= 1;
    const bool packed_hdr = (format == kFormat10_11_11 && number == kCbNumberFloat && channels == 0) ||
                            (format == kFormat11_11_10 && number == kCbNumberFloat && channels == 2);
    const bool float32 = format == kFormat32 && number == kCbNumberFloat && channels == 0;
    const bool rgba16f = format == kFormat16_16_16_16 && number == kCbNumberFloat;
    const bool rg16f = format == kFormat16_16 && number == kCbNumberFloat;
    const bool r16f = format == kFormat16 && number == kCbNumberFloat;
    const bool r8unorm = format == kFormat8 && number == kCbNumberUnorm;
    const bool rg8unorm = format == kFormat8_8 && number == kCbNumberUnorm;
    const bool r16unorm = format == kFormat16 && number == kCbNumberUnorm;
    const bool rgba16unorm = format == kFormat16_16_16_16 && number == kCbNumberUnorm;
    const bool rgba32f = format == kFormat32_32_32_32 && number == kCbNumberFloat;
    const bool extra_offscreen = rgba16f || rg16f || r16f || r8unorm || rg8unorm || r16unorm ||
                                 rgba16unorm || rgba32f;
    const bool linear_general = (target.info & (1u << 7)) != 0;
    constexpr std::uint32_t metadata_or_compression = kFastClear | kFmaskCompression | (1u << 28);
    const auto sample_count = 1u << ((target.attrib >> 12) & 7u);
    const auto fragment_count = 1u << ((target.attrib >> 15) & 3u);
    const bool multisampled = sample_count != 1 || fragment_count != 1;
    const auto first_slice = target.view & 0x7ffu;
    const auto last_slice = (target.view >> 13) & 0x7ffu;
    const auto tile = target.attrib & 0x1fu;
    const bool layered = !linear_general && (first_slice != 0 || last_slice != 0);
    // The supported EQAA layout stores two RGBA8 fragments and an 8-bit FMASK per pixel.
    // 2x MSAA packed HDR (sample_count == fragment_count == 2) needs no FMASK compression.
    const auto metadata = target.info & metadata_or_compression;
    const bool supported_eqaa_rgba8 = sample_count == 4 && fragment_count == 2 && rgba8 &&
        number == kCbNumberUnorm && !linear_general && target.view == 0 && tile == kTileThin2DThin &&
        ((target.attrib >> 5) & 0x7fu) == kTileThin2DThin &&
        metadata == (kFastClear | kFmaskCompression) && !(target.info & kUnsupportedMultisampleInfo);
    const bool supported_msaa2_hdr = sample_count == 2 && fragment_count == 2 && packed_hdr &&
        !linear_general && target.view == 0 && tile == kTileThin2DThin &&
        (metadata == 0 || metadata == kFastClear) && !(target.info & kUnsupportedMultisampleInfo);
    const bool supported_msaa = supported_eqaa_rgba8 || supported_msaa2_hdr;
    if ((!rgba8 && !rgb10a2 && !packed_hdr && !float32 && !extra_offscreen) ||
        (target.info & 3u) != 0 || (multisampled ? !supported_msaa : metadata != 0) ||
        (target.attrib & (1u << 17)) != 0 ||
        (!linear_general && (target.info & (1u << 31)) != 0) ||
        (linear_general ? first_slice > 0xffu || last_slice != 0 : first_slice > last_slice) ||
        (layered && ((!packed_hdr && !float32) || (tile != kTileThin1DThin && tile != kTileThin2DThin)))) {
        return std::nullopt;
    }

    const auto tiling = linear_general || tile == kTileDisplayLinearAligned
                           ? MetalColorTiling::Linear
                           : tile == kTileDisplay2DThin ? MetalColorTiling::DisplayTiled
                                                       : MetalColorTiling::RenderTiled;
    const auto pitch = ((target.pitch & 0x7ffu) + 1) * 8;
    const auto storage_pixels = ((target.slice & 0x3fffffu) + 1) * kPixelsPerSliceTile;
    if (packed_hdr || float32) {
        const bool thin1d = tile == kTileThin1DThin;
        const bool thin2d = tile == kTileThin2DThin;
        const bool depth2d = float32 && tile == kTileDepth2DThin64;
        const bool linear = float32 && tile == kTileDisplayLinearAligned;
        if (linear_general || !(thin1d || thin2d || depth2d || linear)) {
            return std::nullopt;
        }
        const auto tile_width = depth2d ? 256u : thin2d ? 128u : thin1d ? 8u : 16u;
        const auto tile_height = depth2d ? 128u : thin2d ? 64u : thin1d ? 8u : 1u;
        if (pitch % tile_width != 0 || storage_pixels % (pitch * tile_height) != 0) {
            return std::nullopt;
        }
    }
    const auto storage_height = storage_pixels / pitch;
    const auto encoding = packed_hdr ? MetalColorEncoding::Rg11b10Float
                         : float32 ? MetalColorEncoding::R32Float
                         : rgba16f ? MetalColorEncoding::Rgba16Float
                         : rg16f ? MetalColorEncoding::Rg16Float
                         : r16f ? MetalColorEncoding::R16Float
                         : r8unorm ? MetalColorEncoding::R8Unorm
                         : rg8unorm ? MetalColorEncoding::Rg8Unorm
                         : r16unorm ? MetalColorEncoding::R16Unorm
                         : rgba16unorm ? MetalColorEncoding::Rgba16Unorm
                         : rgba32f ? MetalColorEncoding::Rgba32Float
                         : rgb10a2 ? MetalColorEncoding::Unorm10
                         : number == kCbNumberUnorm ? MetalColorEncoding::Unorm
                                                   : MetalColorEncoding::Srgb;
    MetalColorSurface surface{
        (std::uint64_t{target.base} << 8) | (linear_general ? first_slice : 0),
        target.extent ? (target.extent & 0xffffu) : pitch,
        target.extent ? (target.extent >> 16) : storage_height,
        pitch,
        channels == 1 ? MetalColorOrder::Bgra : MetalColorOrder::Rgba,
        encoding,
        tiling,
        tile,
        storage_pixels,
        format == kFormat11_11_10,
        linear_general ? MetalColorSlices{} : MetalColorSlices{first_slice, last_slice - first_slice + 1},
        sample_count,
        fragment_count,
    };
    const auto backing_bytes = surface.GuestBackingBytes();
    if (!ValidExtent(surface) || !target.base || surface.height > storage_height ||
        (tiling == MetalColorTiling::Linear && surface.IsScanoutFormat() ?
             !surface.LinearReadBytes() : !backing_bytes)) {
        return std::nullopt;
    }
    if (multisampled) {
        if (metadata & kFastClear) {
            surface.cmask = ResolveMetadata(target.cmask_base, target.cmask_slice, kCmaskTileMask,
                                            kCmaskTileBytes);
        }
        const MetalColorMetadataRange backing{surface.address, *backing_bytes};
        if (metadata & kFmaskCompression) {
            const auto fmask_pitch = (((target.pitch >> 20) & 0x7ffu) + 1) * 8;
            surface.fmask = ResolveMetadata(target.fmask_base, target.fmask_slice, kFmaskTileMask,
                                            kPixelsPerSliceTile);
            // FMASK has its own padded pitch and allocation even when color uses the same tile mode.
            const auto fmask_tile_row_bytes = fmask_pitch * 64u;
            if (!surface.cmask || !surface.fmask || pitch % 128 || storage_pixels % (pitch * 64) ||
                fmask_pitch < surface.width || fmask_pitch % 128 ||
                surface.fmask->bytes % fmask_tile_row_bytes || surface.fmask->bytes / fmask_pitch < storage_height ||
                surface.cmask->bytes < (storage_pixels + 127) / 128 ||
                backing.Overlaps(*surface.cmask) || backing.Overlaps(*surface.fmask) ||
                surface.cmask->Overlaps(*surface.fmask)) {
                return std::nullopt;
            }
        } else if (metadata & kFastClear) {
            if (!surface.cmask || pitch % 128 || storage_pixels % (pitch * 64) ||
                surface.cmask->bytes < (storage_pixels + 127) / 128 ||
                backing.Overlaps(*surface.cmask)) {
                return std::nullopt;
            }
        }
    }
    if (tiling == MetalColorTiling::DisplayTiled) {
        const auto bytes = surface.DisplayTiledReadBytes();
        if (!bytes || *bytes > *backing_bytes) {
            return std::nullopt;
        }
    }
    return surface;
}

} // namespace

std::optional<MetalColorSurface> ResolveMetalColorTarget(const MetalGuestColorTarget& target) {
    struct Slot {
        bool valid = false;
        MetalGuestColorTarget key{};
        std::optional<MetalColorSurface> value{};
    };
    constexpr std::size_t kSlots = 32;
    static thread_local std::array<Slot, kSlots> cache{};
    std::uint64_t h = target.base;
    h = (h * 0x9e3779b97f4a7c15ull) ^ (std::uint64_t{target.info} | (std::uint64_t{target.attrib} << 32));
    h = (h * 0x9e3779b97f4a7c15ull) ^ (std::uint64_t{target.pitch} | (std::uint64_t{target.slice} << 32));
    h ^= (std::uint64_t{target.view} | (std::uint64_t{target.extent} << 32)) ^
         (std::uint64_t{target.cmask_base} << 13) ^ (std::uint64_t{target.fmask_base} << 27);
    auto& slot = cache[static_cast<std::size_t>((h ^ (h >> 16)) & (kSlots - 1))];
    if (slot.valid && slot.key == target) {
        return slot.value;
    }
    slot.key = target;
    slot.value = ResolveMetalColorTargetUncached(target);
    slot.valid = true;
    return slot.value;
}

std::optional<MetalColorSurface> ResolveMetalVideoOutColor(
    std::uint64_t address, std::uint32_t width, std::uint32_t height, std::uint32_t pitch,
    std::uint32_t pixel_format, std::uint32_t tiling_mode) {
    const bool is_bgra8 = pixel_format == kVideoOutBgraSrgb;
    const bool is_rgba8 = pixel_format == kVideoOutRgbaSrgb;
    const bool is_bgr10_srgb = pixel_format == kVideoOutA2R10G10B10Srgb;
    const bool is_bgr10_unorm = pixel_format == kVideoOutA2R10G10B10;
    if ((!is_bgra8 && !is_rgba8 && !is_bgr10_srgb && !is_bgr10_unorm) ||
        (tiling_mode != kVideoOutLinear && tiling_mode != kVideoOutTile) ||
        width > kMaxTextureExtent || (pitch != 0 && pitch < width)) {
        return std::nullopt;
    }

    const bool linear = tiling_mode == kVideoOutLinear;
    // Standard VideoOut tiling derives its storage pitch from the visible width. GT7's PS4 Pro graphics show
    // part of a 3840-pixel-wide image, and pass its pitch.
    const auto tiled_width = ((width + kDisplayTileWidth - 1) / kDisplayTileWidth) * kDisplayTileWidth;
    const bool wider = pitch > tiled_width && pitch <= kMaxTextureExtent && pitch % kDisplayTileWidth == 0;
    const auto row_pitch = linear ? (pitch != 0 ? pitch : width) : wider ? pitch : tiled_width;
    const auto order = is_rgba8 ? MetalColorOrder::Rgba : MetalColorOrder::Bgra;
    const auto encoding = is_bgr10_srgb ? MetalColorEncoding::Srgb10
                         : is_bgr10_unorm ? MetalColorEncoding::Unorm10
                                          : MetalColorEncoding::Srgb;
    const MetalColorSurface surface{
        address, width, height, row_pitch,
        order,
        encoding,
        linear ? MetalColorTiling::Linear : MetalColorTiling::DisplayTiled,
    };
    if (linear ? !surface.LinearReadBytes() : !surface.DisplayTiledReadBytes()) {
        return std::nullopt;
    }
    return surface;
}

} // namespace armgt
