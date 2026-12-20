#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_graphics_pm4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace armgt {
namespace {

std::optional<MetalGuestTextureLayout> OffscreenLayout(const MetalColorSurface& surface) {
    using Layout = MetalGuestTextureLayout;
    if (surface.IsMultisampled()) return std::nullopt;
    if (surface.tiling == MetalColorTiling::Linear) return Layout::Linear;
    switch (surface.tile_mode_index) {
    case 0: return surface.encoding == MetalColorEncoding::R32Float ?
        std::optional{Layout::Depth2DThin64} : std::nullopt;
    case 10: return surface.tiling == MetalColorTiling::DisplayTiled && surface.IsScanoutFormat()
                        ? std::optional{Layout::Display2DThin} : std::nullopt;
    case 13: return Layout::Thin1D;
    case 14: return Layout::Thin2D;
    default: return std::nullopt;
    }
}

std::optional<MetalGuestTextureFormat> OffscreenFormat(MetalColorEncoding encoding) {
    using Format = MetalGuestTextureFormat;
    switch (encoding) {
    case MetalColorEncoding::Unorm: return Format::Rgba8Unorm;
    case MetalColorEncoding::Srgb: return Format::Rgba8Srgb;
    case MetalColorEncoding::Unorm10:
    case MetalColorEncoding::Srgb10: return Format::Rgb10a2Unorm;
    case MetalColorEncoding::Rg11b10Float: return Format::Rg11b10Float;
    case MetalColorEncoding::R32Float: return Format::R32Float;
    case MetalColorEncoding::Rgba16Float: return Format::Rgba16Float;
    case MetalColorEncoding::Rg16Float: return Format::Rg16Float;
    case MetalColorEncoding::R16Float: return Format::R16Float;
    case MetalColorEncoding::R8Unorm: return Format::R8Unorm;
    case MetalColorEncoding::Rg8Unorm: return Format::Rg8Unorm;
    case MetalColorEncoding::R16Unorm: return Format::R16Unorm;
    case MetalColorEncoding::Rgba16Unorm: return Format::Rgba16Unorm;
    case MetalColorEncoding::Rgba32Float: return Format::Rgba32Float;
    default: return std::nullopt;
    }
}

bool MatchingAddressTransform(MetalGuestTextureLayout layout, std::uint32_t a_height,
                              std::uint32_t b_height) {
    // Split depth tiles use the padded height in their address transform.
    return layout != MetalGuestTextureLayout::Depth2DThin64 ||
           (a_height - 1) / 128 == (b_height - 1) / 128;
}

std::optional<double> DecodeUnsignedFloat(std::uint32_t bits, unsigned mantissa_bits) {
    const auto exponent = bits >> mantissa_bits;
    const auto mantissa = bits & ((1u << mantissa_bits) - 1);
    if (exponent == 31) return std::nullopt;
    const auto bias = 15 + static_cast<int>(mantissa_bits);
    if (exponent == 0) return std::ldexp(double(mantissa), 1 - bias);
    return std::ldexp(double((1u << mantissa_bits) | mantissa), static_cast<int>(exponent) - bias);
}

} // namespace

std::optional<MetalColorFastClear> ResolveMetalColorFastClear(
    const MetalGraphicsState& state, std::string& error) {
    constexpr auto kCmaskTileMask = 0x3fffu;
    constexpr auto kCmaskTileBytes = 128u;
    constexpr auto kUnsupportedCmaskMode = (1u << 19) | (3u << 29);
    auto color = state.color;
    if (const auto surface = ResolveMetalColorTarget(color); surface && surface->cmask) {
        if (color.clear_words[1] != 0) {
            error = "Unsupported fast-clear color words";
            return std::nullopt;
        }
        const auto word = color.clear_words[0];
        if (surface->encoding == MetalColorEncoding::Rg11b10Float) {
            const auto r = DecodeUnsignedFloat(word & 0x7ffu, 6);
            const auto g = DecodeUnsignedFloat((word >> 11) & 0x7ffu, 6);
            const auto b = DecodeUnsignedFloat(word >> 22, 5);
            if (!r || !g || !b) {
                error = "Unsupported packed Metal fast-clear color words";
                return std::nullopt;
            }
            return MetalColorFastClear{*surface, surface->cmask->address, surface->cmask->bytes,
                                       {*r, *g, *b}};
        }
        // CLEAR_WORD0 is already in guest storage order. A native BGRA attachment
        // applies the R/B swap itself when storing its logical clear components.
        const auto byte = [word](unsigned shift) { return double((word >> shift) & 0xffu) / 255.0; };
        std::array rgb{byte(0), byte(8), byte(16)};
        if (surface->order == MetalColorOrder::Bgra) std::swap(rgb[0], rgb[2]);
        return MetalColorFastClear{*surface, surface->cmask->address, surface->cmask->bytes,
                                   rgb, byte(24)};
    }
    color.info &= ~kMetalColorFastClear;
    const auto surface = ResolveMetalColorTarget(color);
    const auto pointer = std::uint64_t{state.color_cmask_base} << 8;
    const auto bytes = ((state.color_cmask_slice & kCmaskTileMask) + 1) * kCmaskTileBytes;
    const auto color_bytes = surface ? surface->GuestBackingBytes() : std::nullopt;
    if (!(state.color.info & kMetalColorFastClear) || (state.color.info & kUnsupportedCmaskMode) ||
        !surface || surface->encoding != MetalColorEncoding::Rg11b10Float ||
        surface->tile_mode_index != 14 || surface->repack_11_11_10 ||
        surface->slices != MetalColorSlices{} || !color_bytes ||
        !pointer || (state.color_cmask_slice & ~kCmaskTileMask) ||
        bytes < (*color_bytes + 511) / 512 || bytes > (1ull << 40) - pointer ||
        (pointer < surface->address ? surface->address - pointer < bytes
                                    : pointer - surface->address < *color_bytes)) {
        char detail[256];
        std::snprintf(detail, sizeof(detail), "Unsupported Metal fast-clear attachment "
                      "(cb=%#x info=%#x attrib=%#x cmask=%#llx slice=%#x bytes=%u)",
                      state.color.base, state.color.info, state.color.attrib,
                      static_cast<unsigned long long>(pointer), state.color_cmask_slice, bytes);
        error = detail;
        return std::nullopt;
    }
    const auto word = state.color_clear_words[0];
    const auto r = DecodeUnsignedFloat(word & 0x7ffu, 6);
    const auto g = DecodeUnsignedFloat((word >> 11) & 0x7ffu, 6);
    const auto b = DecodeUnsignedFloat(word >> 22, 5);
    if (!r || !g || !b || state.color_clear_words[1] != 0) {
        error = "Unsupported packed Metal fast-clear color words";
        return std::nullopt;
    }
    return MetalColorFastClear{*surface, pointer, bytes, {*r, *g, *b}};
}

std::optional<MetalColorResolve> ResolveMetalColorResolve(const MetalGraphicsState& state,
                                                        std::string& error) {
    constexpr std::uint32_t kColorModeMask = 0x00ff0078u;
    constexpr std::uint32_t kResolveCopy = 0x00cc0030u;
    constexpr std::uint32_t kComponentSwapMask = 3u << 11;
    const auto& source_target = state.ColorTarget(0);
    const auto& destination_target = state.ColorTarget(1);
    const auto source = ResolveMetalColorTarget(source_target);
    const auto destination = ResolveMetalColorTarget(destination_target);
    const bool needs_eqaa_meta = source && source->sample_count != source->fragment_count;
    if ((state.shaders.color_control & kColorModeMask) != kResolveCopy || !source || !destination ||
        !source->IsMultisampled() || (needs_eqaa_meta && (!source->cmask || !source->fmask)) ||
        destination->IsMultisampled() ||
        source->encoding != destination->encoding || source->order != destination->order ||
        ((source_target.info ^ destination_target.info) & kComponentSwapMask) != 0 ||
        source->width != destination->width || source->height != destination->height ||
        destination->tile_mode_index != 14 || destination->tiling != MetalColorTiling::RenderTiled ||
        destination->slices != MetalColorSlices{} || destination->pitch % 128 != 0 ||
        destination->guest_storage_pixels % (destination->pitch * 64) != 0) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "Unsupported guest Metal color resolve attachments or control "
                      "(ctrl=%#x src=%d[%#x/%#x] dst=%d[%#x/%#x])",
                      state.shaders.color_control, source.has_value() ? 1 : 0,
                      source_target.info, source_target.attrib,
                      destination.has_value() ? 1 : 0, destination_target.info, destination_target.attrib);
        error = detail;
        return std::nullopt;
    }
    const MetalColorMetadataRange read{source->address, *source->GuestBackingBytes()};
    const MetalColorMetadataRange write{destination->address, *destination->GuestBackingBytes()};
    if (read.Overlaps(write) || (source->cmask && source->cmask->Overlaps(write)) ||
        (source->fmask && source->fmask->Overlaps(write))) {
        error = "Overlapping guest Metal color resolve backing";
        return std::nullopt;
    }
    return MetalColorResolve{*source, *destination};
}

std::optional<MetalColorSurface> ResolveMetalDrawColor(const MetalGraphicsState& state,
                                                      std::size_t slot, std::string& error) {
    if (slot >= kMetalColorTargetCount) {
        error = "Guest color attachment slot is out of range";
        return std::nullopt;
    }
    const auto& target = state.ColorTarget(slot);
    std::optional<MetalColorSurface> surface;
    if (target.info & kMetalColorFastClear) {
        if (slot != 0) {
            error = "Metal fast-clear metadata is unavailable for CB" + std::to_string(slot);
            return std::nullopt;
        }
        const auto clear = ResolveMetalColorFastClear(state, error);
        if (!clear) return std::nullopt;
        surface = clear->surface;
    } else {
        surface = ResolveMetalColorTarget(target);
    }
    if (!surface) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "Unsupported guest color attachment layout (slot=%zu base=%#x pitch=%#x slice=%#x "
                      "view=%#x info=%#x[fmt=%u num=%u ch=%u] attrib=%#x[tile=%u] ext=%#x)",
                      slot, target.base, target.pitch, target.slice, target.view,
                      target.info, (target.info >> 2) & 0x1fu,
                      (target.info >> 8) & 0x7u, (target.info >> 11) & 0x3u,
                      target.attrib, target.attrib & 0x1fu, target.extent);
        error = detail;
        return std::nullopt;
    }
    const bool hdr = surface->encoding == MetalColorEncoding::Rg11b10Float;
    const bool float32 = surface->encoding == MetalColorEncoding::R32Float;
    const bool extra_offscreen = !surface->IsScanoutFormat() && !hdr && !float32;
    const auto shift = slot * 4;
    const auto color_export = (state.color_export >> shift) & 0xfu;
    const auto shader_mask = (state.shaders.color_shader_mask >> shift) & 0xfu;
    const auto control = state.shaders.color_control;
    constexpr std::uint32_t color_mode_mask = 0x00ff0078u;
    constexpr std::uint32_t normal_copy = 0x00cc0010u;
    const auto target_mask = (state.color_target_mask >> shift) & 0xfu;
    const bool valid_export = extra_offscreen ? (color_export != 0 && target_mask != 0) :
        float32 ? color_export != 0 && (shader_mask & 1u) != 0 && (target_mask & 1u) != 0 :
        color_export != 0 && target_mask != 0 &&
        (shader_mask != 0 || !hdr);
    if (!valid_export ||
        ((control & color_mode_mask) != normal_copy && (!surface->IsScanoutFormat() || control != 0))) {
        char detail[256];
        std::snprintf(detail, sizeof(detail),
                      "Native raster requires a color export and mask matching the Metal attachment "
                      "(slot=%zu enc=%u export=%#x smask=%#x tmask=%#x ctrl=%#x)",
                      slot, static_cast<unsigned>(surface->encoding), color_export, shader_mask, target_mask, control);
        error = detail;
        return std::nullopt;
    }
    return surface;
}

std::optional<MetalColorSurface> ResolveMetalDrawColor(const MetalGraphicsState& state,
                                                      std::string& error) {
    const auto surface = ResolveMetalDrawColor(state, 0, error);
    if (!surface) return std::nullopt;
    for (std::size_t slot = 1; slot < kMetalColorTargetCount; ++slot) {
        const auto mask = 0xfu << (slot * 4);
        if (state.ColorTarget(slot).IsBound() && (state.color_export & mask) && (state.color_target_mask & mask)) {
            error = "Native raster requires one active color output";
            return std::nullopt;
        }
    }
    return surface;
}

std::optional<MetalGuestTexture> DescribeMetalColorBacking(const MetalColorSurface& surface) {
    const auto format = OffscreenFormat(surface.encoding);
    const auto layout = OffscreenLayout(surface);
    const auto bytes = surface.GuestSliceBytes();
    if (!format || !layout || !bytes || !surface.GuestBackingBytes()) {
        return std::nullopt;
    }
    using Swizzle = MetalGuestSwizzle;
    const auto layers = surface.slices.End();
    return MetalGuestTexture{
        *format, layers == 1 ? MetalGuestTextureType::Texture2D : MetalGuestTextureType::Texture2DArray, *layout,
        surface.address, {Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::Alpha},
        {{0, *bytes, surface.width, surface.height, 1, surface.pitch}}, layers, surface.repack_11_11_10,
    };
}

bool AliasesMetalColorBacking(const MetalColorSurface& surface, const MetalGuestTexture& sample) {
    const auto slices = ResolveMetalColorSampleSlices(surface, sample);
    if (!slices || slices->first != 0 || slices->count != surface.slices.End() ||
        (sample.type == MetalGuestTextureType::Texture2DArray) != (surface.slices.End() > 1)) return false;
    const auto& mip = sample.mips.front();
    return mip.width == surface.width && mip.height == surface.height &&
           surface.GuestSliceBytes() == mip.guest_slice_bytes;
}

bool AliasesMetalColorSubregion(const MetalColorSurface& surface, const MetalGuestTexture& sample) {
    return ResolveMetalColorSampleSlices(surface, sample).has_value();
}

std::optional<MetalColorSlices> ResolveMetalColorSampleSlices(const MetalColorSurface& surface,
                                                              const MetalGuestTexture& sample) {
    const auto surface_fmt = OffscreenFormat(surface.encoding);
    const bool format_matches = surface_fmt == sample.format ||
        ((surface_fmt == MetalGuestTextureFormat::Rgba8Unorm ||
          surface_fmt == MetalGuestTextureFormat::Rgba8Srgb) &&
         (sample.format == MetalGuestTextureFormat::Rgba8Unorm ||
          sample.format == MetalGuestTextureFormat::Rgba8Srgb));
    const bool msaa = sample.type == MetalGuestTextureType::Texture2DMultisample;
    const bool layout_matches = msaa
        ? (surface.IsMultisampled() && surface.tile_mode_index == 14 &&
           sample.layout == MetalGuestTextureLayout::Thin2D && sample.layers == 1 &&
           (sample.sample_count == surface.sample_count || sample.sample_count == surface.fragment_count))
        : (OffscreenLayout(surface) == sample.layout);
    if (!format_matches || !surface.slices.Valid() || !sample.layers ||
        sample.type == MetalGuestTextureType::Texture3D ||
        (sample.type == MetalGuestTextureType::Texture2D && sample.layers != 1) ||
        surface.repack_11_11_10 != sample.repack_11_11_10 ||
        sample.mips.size() != 1 ||
        !layout_matches) {
        return std::nullopt;
    }
    const auto& mip = sample.mips.front();
    const auto stride = surface.GuestSliceBytes();
    if (!stride || mip.guest_offset > std::numeric_limits<std::uint64_t>::max() - sample.address ||
        mip.depth != 1 || !mip.width || !mip.height ||
        mip.width > surface.width || mip.height > surface.height || mip.pitch_blocks != surface.pitch ||
        mip.guest_slice_bytes < std::uint64_t{mip.pitch_blocks} * mip.height * sample.BytesPerBlock() ||
        mip.guest_slice_bytes > *stride || (sample.layers > 1 && mip.guest_slice_bytes != *stride) ||
        !MatchingAddressTransform(sample.layout, mip.height, surface.height)) return std::nullopt;
    const auto address = sample.address + mip.guest_offset;
    if (address < surface.address) return std::nullopt;
    const auto offset = address - surface.address;
    if (offset % *stride != 0) return std::nullopt;
    const auto first = offset / *stride;
    if (first >= surface.slices.End() || sample.layers > surface.slices.End() - first) return std::nullopt;
    // Macro-tiled array layers rotate the bank index every slice, repeating after 16.
    if ((sample.layout == MetalGuestTextureLayout::Thin2D || sample.layout == MetalGuestTextureLayout::Depth2DThin64) &&
        first % 16 != sample.guest_first_layer % 16) return std::nullopt;
    return MetalColorSlices{static_cast<std::uint32_t>(first), sample.layers};
}

std::optional<MetalColorBackingExtent> IntersectMetalColorBacking(const MetalColorSurface& a,
                                                                 const MetalColorSurface& b) {
    const auto layout = OffscreenLayout(a);
    if (!a.GuestBackingBytes() || !b.GuestBackingBytes() || !layout || layout != OffscreenLayout(b) ||
        a.address != b.address || a.pitch != b.pitch || a.encoding != b.encoding || a.order != b.order ||
        a.repack_11_11_10 != b.repack_11_11_10 || !MatchingAddressTransform(*layout, a.height, b.height)) {
        return std::nullopt;
    }
    if ((a.slices.End() > 1 || b.slices.End() > 1) && a.GuestSliceBytes() != b.GuestSliceBytes()) {
        return std::nullopt;
    }
    return MetalColorBackingExtent{std::min(a.width, b.width), std::min(a.height, b.height)};
}

} // namespace armgt
