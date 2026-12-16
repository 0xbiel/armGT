#include "armgt/metal_guest_depth.hpp"

#include <bit>
#include <cstdio>
#include <limits>

namespace armgt {
namespace {

struct StencilFaceWithReference {
    MetalStencilFace face;
    std::uint8_t reference;
};

std::optional<StencilFaceWithReference> DecodeStencilFace(
    std::uint32_t refs, MetalDepthCompare compare, std::uint32_t control, MetalDepthCompare depth_compare) {
    using Compare = MetalDepthCompare;
    using Op = MetalStencilOp;
    const auto test = static_cast<std::uint8_t>(refs);
    const auto read_mask = static_cast<std::uint8_t>(refs >> 8);
    const auto write_mask = static_cast<std::uint8_t>(refs >> 16);
    const auto operand = static_cast<std::uint8_t>(refs >> 24);
    const auto read_ref = test & read_mask;
    if ((compare == Compare::Equal && !read_mask) || (compare == Compare::LessEqual && !read_ref) ||
        (compare == Compare::GreaterEqual && read_ref == read_mask)) compare = Compare::Always;
    if ((compare == Compare::NotEqual && !read_mask) || (compare == Compare::Less && read_ref == read_mask) ||
        (compare == Compare::Greater && !read_ref)) compare = Compare::Never;
    auto constrained = compare == Compare::Always || compare == Compare::Never ? 0u : unsigned(read_mask);
    auto reference = unsigned(test);
    const auto replace = [&](std::uint8_t value) -> std::optional<Op> {
        if (((reference ^ value) & constrained & write_mask) != 0) return std::nullopt;
        reference = (reference & ~unsigned(write_mask)) | (value & write_mask);
        constrained |= write_mask;
        return Op::Replace;
    };
    const auto decode = [&](unsigned shift, bool reachable) -> std::optional<Op> {
        if (!write_mask || !reachable) return Op::Keep;
        const auto bits = operand & write_mask;
        switch ((control >> shift) & 15u) {
        case 0: return Op::Keep;
        case 1: return Op::Zero;
        case 2: return replace(0xff);
        case 3: return replace(test);
        case 4: return bits ? replace(operand) : std::optional{Op::Zero};
        case 5: return Op::IncrementClamp;
        case 6: return Op::DecrementClamp;
        case 7: return Op::Invert;
        case 8: return Op::IncrementWrap;
        case 9: return Op::DecrementWrap;
        case 10:
            if (!bits) return Op::Zero;
            if (bits == write_mask) return Op::Keep;
            break;
        case 11:
            if (!bits) return Op::Keep;
            if (bits == write_mask) return replace(0xff);
            break;
        case 12:
            if (!bits) return Op::Keep;
            if (bits == write_mask) return Op::Invert;
            break;
        case 13:
            if (!bits) return replace(0xff);
            if (bits == write_mask) return Op::Invert;
            break;
        case 14:
            if (!bits) return Op::Invert;
            if (bits == write_mask) return Op::Zero;
            break;
        case 15:
            if (!bits) return Op::Invert;
            if (bits == write_mask) return Op::Keep;
            break;
        }
        return std::nullopt;
    };
    const auto fail = decode(0, compare != Compare::Always);
    const auto pass = decode(4, compare != Compare::Never && depth_compare != Compare::Never);
    const auto depth_fail = decode(8, compare != Compare::Never && depth_compare != Compare::Always);
    if (!fail || !pass || !depth_fail) return std::nullopt;
    const bool writes = *fail != Op::Keep || *pass != Op::Keep || *depth_fail != Op::Keep;
    return StencilFaceWithReference{
        {compare, *fail, *pass, *depth_fail, read_mask, writes ? write_mask : std::uint8_t{0}},
        static_cast<std::uint8_t>(reference),
    };
}

bool HasDepth2DThin64Extent(std::uint32_t width, std::uint32_t height) {
    constexpr auto max_depth_extent = 1u << 14;
    return width && width <= max_depth_extent && width % 256 == 0 &&
           height && height <= max_depth_extent && height % 128 == 0;
}

bool HasDepth2DThin64Layout(const MetalGuestDepthSurface& surface) {
    return surface.format == MetalGuestTextureFormat::Depth32 && surface.tile_mode == 0 && surface.sample_count == 1 &&
           HasDepth2DThin64Extent(surface.width, surface.height);
}

MetalGuestTexture DescribeDepth2DThin64Backing(const MetalGuestDepthSurface& surface, std::uint64_t address,
                                              std::uint64_t stride, std::uint32_t layers,
                                              MetalGuestTextureFormat format) {
    return {
        .format = format,
        .type = layers == 1 ? MetalGuestTextureType::Texture2D : MetalGuestTextureType::Texture2DArray,
        .layout = MetalGuestTextureLayout::Depth2DThin64,
        .address = address,
        .swizzle = {},
        .mips = {{0, stride, surface.width, surface.height, 1, surface.width}},
        .layers = layers,
    };
}

} // namespace

void MetalDepthContents::Initialize(MetalDepthSlices slices) {
    if (!slices.Valid()) return;
    for (auto i = slices.first; i < slices.End(); ++i) slices_.set(i);
}

void MetalDepthContents::Invalidate(MetalDepthSlices slices) {
    if (!slices.Valid()) return;
    for (auto i = slices.first; i < slices.End(); ++i) slices_.reset(i);
}

bool MetalDepthContents::Has(MetalDepthSlices slices) const {
    if (!slices.Valid()) return false;
    for (auto i = slices.first; i < slices.End(); ++i) {
        if (!slices_[i]) return false;
    }
    return true;
}

bool MetalDepthContents::Intersects(MetalDepthSlices slices) const {
    if (!slices.Valid()) return false;
    for (auto i = slices.first; i < slices.End(); ++i) {
        if (slices_[i]) return true;
    }
    return false;
}

std::optional<MetalGuestDepthPass> ResolveMetalGuestDepth(
    const MetalGuestDepthRegisters& regs, std::string& error) {
    error.clear();
    if (!regs.control_written) {
        return MetalGuestDepthPass{};
    }
    const auto reject = [&](const char* reason) -> std::optional<MetalGuestDepthPass> {
        char detail[500];
        std::snprintf(detail, sizeof(detail),
            "Native guest depth %s (render=%#x control=%#x view=%#x z_info=%#x fmt=%u samples=%u tile=%u "
            "read=%#x write=%#x size=%#x slice=%#x extent=%ux%u first=%u last=%u "
            "stencil_info=%#x stencil_read=%#x stencil_write=%#x stencil_ops=%#x front=%#x back=%#x stencil_clear=%#x)",
            reason, regs.render_control, regs.control, regs.view, regs.z_info,
            regs.z_info & 3u, 1u << ((regs.z_info >> 2) & 3u), (regs.z_info >> 20) & 7u,
            regs.z_read_base, regs.z_write_base, regs.size, regs.slice,
            ((regs.size & 0x7ffu) + 1) * 8, (((regs.size >> 11) & 0x7ffu) + 1) * 8,
            regs.view & 0x7ffu, (regs.view >> 13) & 0x7ffu, regs.stencil_info, regs.stencil_read_base,
            regs.stencil_write_base, regs.stencil_control, regs.stencil_ref_front, regs.stencil_ref_back,
            regs.stencil_clear);
        error = detail;
        return std::nullopt;
    };
    // Ignore depth_bounds_enable (bit 3): Metal has no native depth-bounds test and
    // depth-bounds is a conservative early-out hint (matching MoltenVK/shadGT on Apple Silicon).
    if ((regs.control & 0xc0000000u) || (regs.render_control & 0x39eu)) {
        return reject("uses unsupported stencil clear, bounds, copy, or depth color-write state");
    }
    const auto z_format = regs.z_info & 3u;
    const bool depth_valid = regs.z_read_base != 0 && z_format != 0;
    const bool enabled = depth_valid && (regs.control & 2u) != 0;
    const bool clear = depth_valid && (regs.render_control & 1u) != 0;
    const bool write = enabled && (regs.control & 4u) != 0 && !clear;
    MetalGuestDepthPass pass{
        .surface = std::nullopt,
        .compare = enabled ? static_cast<MetalDepthCompare>((regs.control >> 4) & 7u) :
                             MetalDepthCompare::Always,
        .write = write,
        .clear = std::nullopt,
    };
    const auto tile_mode = (regs.z_info >> 20) & 7u;
    const auto width = ((regs.size & 0x7ffu) + 1) * 8;
    const auto height = (((regs.size >> 11) & 0x7ffu) + 1) * 8;
    const auto tile_count = (regs.slice & 0x3fffffu) + 1;
    const auto first_slice = regs.view & 0x7ffu;
    const auto last_slice = (regs.view >> 13) & 0x7ffu;
    constexpr auto htile_enabled = 1u << 29;
    const auto sample_count = 1u << ((regs.z_info >> 2) & 3u);
    const auto texels = std::uint64_t{width} * height;
    const auto slice_texels = std::uint64_t{tile_count} * 64;
    const auto tile_split = (regs.z_info >> 13) & 7u;
    // Liverpool depth tile mode 1 uses a 128-byte split, two microtile rows per
    // bank, and 128x128 macrotiles for both 2-sample Z32 and 2-sample S8.
    const bool depth2d_thin128 = sample_count == 2 && z_format == 3 && tile_mode == 1 && tile_split == 1 &&
        width % 128 == 0 && height % 128 == 0 && slice_texels == texels && !first_slice && !last_slice;
    if ((regs.control & 1u) && (regs.stencil_info & 1u) && regs.stencil_read_base) {
        const auto front = DecodeStencilFace(regs.stencil_ref_front,
            static_cast<MetalDepthCompare>((regs.control >> 8) & 7u), regs.stencil_control, pass.compare);
        const auto back = regs.control & (1u << 7)
            ? DecodeStencilFace(regs.stencil_ref_back, static_cast<MetalDepthCompare>((regs.control >> 20) & 7u),
                                regs.stencil_control >> 12, pass.compare)
            : front;
        if (!front || !back) return reject("requires stencil operations that Metal cannot represent exactly");
        const MetalGuestStencilPass stencil{
            std::uint64_t{regs.stencil_read_base} << 8, width, height, {first_slice, last_slice - first_slice + 1},
            {front->face, back->face}, {front->reference, back->reference}, sample_count,
        };
        if (stencil.Writes() || front->face.compare != MetalDepthCompare::Always ||
            back->face.compare != MetalDepthCompare::Always) {
            constexpr auto stencil8 = 1u;
            constexpr auto tile_stencil_disable = 1u << 29;
            // TILE_STENCIL_DISABLE keeps the S8 plane out of HTILE even when depth uses it.
            const bool thin64 = sample_count == 1 && tile_mode == 0 && HasDepth2DThin64Extent(width, height) &&
                regs.stencil_info == (stencil8 | tile_stencil_disable);
            constexpr auto thin128 = (1u << 20) | (1u << 13);
            const bool valid_msaa = depth2d_thin128 && regs.stencil_info == (stencil8 | tile_stencil_disable | thin128);
            if ((!thin64 && !valid_msaa) || !stencil.slices.Valid() ||
                (stencil.Writes() && (regs.stencil_read_base != regs.stencil_write_base ||
                                     (regs.view & (1u << 25))))) {
                return reject("requires a stencil attachment with unsupported backing");
            }
            pass.stencil = stencil;
        }
    }
    if (!enabled && !clear) return pass;

    if (z_format != 1 && z_format != 3) return reject("uses an unsupported format");
    const bool sparse_d16 = tile_mode == 6 && z_format == 1 && sample_count == 1 && tile_split == 2 &&
        !(regs.z_info & htile_enabled) && HasDepth2DThin64Extent(width, height) && slice_texels == texels &&
        !first_slice && !last_slice && !(regs.z_read_base & 255u) && !pass.stencil;
    if (tile_mode > 5 && !sparse_d16) return reject("uses an unsupported tile mode");
    if (sample_count != 1 && !depth2d_thin128) return reject("requires multisample storage with unsupported backing");
    if (last_slice < first_slice) return reject("has a reversed slice range");
    if ((clear || write) && regs.z_write_base != regs.z_read_base) {
        return reject("uses different read and write bases");
    }
    if ((clear || write) && (regs.view & (1u << 24))) return reject("writes a read-only view");
    if (slice_texels < texels) {
        return reject("has a slice smaller than the declared extent");
    }
    if (clear) {
        const auto value = std::bit_cast<float>(regs.clear_value_bits);
        if (!(value >= 0.0f && value <= 1.0f)) {
            return reject("has an invalid clear value");
        }
        pass.clear = value;
    }
    pass.surface = MetalGuestDepthSurface{
        std::uint64_t{regs.z_read_base} << 8, width, height,
        z_format == 3 ? MetalGuestTextureFormat::Depth32 : MetalGuestTextureFormat::Depth16,
        tile_mode, sample_count,
    };
    pass.slices = {first_slice, last_slice - first_slice + 1};
    pass.guest_slice_bytes = slice_texels * sample_count * (z_format == 3 ? 4 : 2);
    constexpr auto depth_compress_disable = 1u << 6;
    const bool raw_layout = (HasDepth2DThin64Layout(*pass.surface) && !tile_split) || depth2d_thin128 || sparse_d16;
    pass.raw_write = (clear || write) && raw_layout &&
        (!(regs.z_info & htile_enabled) || (regs.render_control & depth_compress_disable));
    return pass;
}

std::optional<MetalGuestTexture> DescribeMetalDepthBacking(
    const MetalGuestDepthSurface& surface, std::uint64_t guest_slice_bytes, std::uint32_t layers) {
    const auto texels = std::uint64_t{surface.width} * surface.height;
    if (surface.IsSparseDepth16() && layers == 1 && surface.address && !(surface.address % 65536) &&
        HasDepth2DThin64Extent(surface.width, surface.height) && guest_slice_bytes == texels * 2) {
        return MetalGuestTexture{
            .format = MetalGuestTextureFormat::R16Unorm, .type = MetalGuestTextureType::Texture2D,
            .layout = MetalGuestTextureLayout::Depth2DThinPrt256, .address = surface.address, .swizzle = {},
            .mips = {{0, guest_slice_bytes, surface.width, surface.height, 1, surface.width}}, .layers = 1,
        };
    }
    if (!HasDepth2DThin64Layout(surface) || !surface.address || !layers || layers > kMetalDepthSliceLimit ||
        guest_slice_bytes < texels * sizeof(float) || guest_slice_bytes % 256 ||
        guest_slice_bytes > (std::numeric_limits<std::uint64_t>::max() - surface.address) / layers) {
        return std::nullopt;
    }
    return DescribeDepth2DThin64Backing(surface, surface.address, guest_slice_bytes, layers,
                                       MetalGuestTextureFormat::R32Float);
}

std::optional<MetalGuestTexture> DescribeMetalStencilBacking(
    const MetalGuestDepthSurface& surface, std::uint64_t stencil_address, std::uint32_t layers) {
    const auto stride = std::uint64_t{surface.width} * surface.height;
    if (surface.tile_mode != 0 || surface.sample_count != 1 ||
        !HasDepth2DThin64Extent(surface.width, surface.height) || !stencil_address ||
        !layers || layers > kMetalDepthSliceLimit ||
        stride > (std::numeric_limits<std::uint64_t>::max() - stencil_address) / layers) return std::nullopt;
    return DescribeDepth2DThin64Backing(surface, stencil_address, stride, layers, MetalGuestTextureFormat::R8Unorm);
}

std::optional<MetalGuestSampledDepth> DecodeMetalGuestSampledDepth(
    std::span<const std::uint32_t, 8> words, MetalGuestTextureFormat format, MetalGuestTextureType type) {
    const auto address = MetalGuestTextureAddress(words[0], words[1]);
    const auto data = (words[1] >> 20) & 63u;
    const auto number = (words[1] >> 26) & 15u;
    const auto tile = (words[3] >> 20) & 31u;
    const auto width = (words[2] & 0x3fffu) + 1;
    const auto height = ((words[2] >> 14) & 0x3fffu) + 1;
    const auto pitch_field = (words[4] >> 13) & 0x3fffu;
    const auto pitch = pitch_field ? pitch_field + 1 : width;
    const bool valid_format = (format == MetalGuestTextureFormat::Depth32 && data == 4 && number == 7) ||
                              (format == MetalGuestTextureFormat::Depth16 && data == 2 && number == 0);
    const auto guest_type = words[3] >> 28;
    const bool array = guest_type == 13;
    const bool array_view = type == MetalGuestTextureType::Texture2DArray;
    const bool sparse_d16 = tile == 6 && format == MetalGuestTextureFormat::Depth16 && !array &&
        !array_view && pitch == width && !(address % 65536) && HasDepth2DThin64Extent(width, height);
    if (!IsAddressableMetalGuestTexture(address) || !valid_format || (guest_type != 9 && !array) || (array_view && !array) ||
        type == MetalGuestTextureType::Texture3D ||
        (tile > 5 && !sparse_d16) || (words[3] & 0x000ff000u) || (words[2] >> 31) || (words[6] & 0x01e00000u)) {
        return std::nullopt;
    }
    const auto first = array ? words[5] & 0x1fffu : 0u;
    const auto last = array_view ? (words[5] >> 13) & 0x1fffu : first;
    const auto layers = (words[4] & 0x1fffu) + 1;
    const auto backing_layers = words[3] & (1u << 25) ? std::bit_ceil(layers) : layers;
    if (first > last || last >= backing_layers) return std::nullopt;
    const MetalDepthSlices slices{first, last - first + 1};
    if (!slices.Valid()) return std::nullopt;
    MetalGuestSampledDepth sample{{address, width, height, format, tile}, slices, type, std::nullopt};
    if (pitch != width) {
        // Liverpool tile mode 0 pads rows to 128 texels and pitch to 256 texels.
        const auto padded_height = (height + 127u) & ~127u;
        if (array || tile != 0 || format != MetalGuestTextureFormat::Depth32 || pitch < width ||
            (words[3] & (1u << 25)) || !HasDepth2DThin64Extent(pitch, padded_height)) {
            return std::nullopt;
        }
        sample.surface.width = pitch;
        sample.surface.height = padded_height;
        sample.crop = MetalGuestSampledDepth::Crop{width, height,
            std::uint64_t{pitch} * padded_height * sizeof(float)};
    }
    return sample;
}

std::uint64_t MetalGuestSampledDepth::FeedbackSliceBytes() const {
    if (crop) return crop->guest_slice_bytes;
    // Only the first layer starts at a known address without DB_DEPTH_SLICE.
    // For complete macrotiles, trailing slice padding is never sampled.
    if (slices.first != 0 || slices.count != 1) return 0;
    const auto texels = std::uint64_t{surface.width} * surface.height;
    if (HasDepth2DThin64Layout(surface)) return texels * sizeof(float);
    if (surface.IsSparseDepth16() && HasDepth2DThin64Extent(surface.width, surface.height)) {
        return texels * sizeof(std::uint16_t);
    }
    return 0;
}

bool AliasesMetalDepthFloatBacking(const MetalGuestDepthSurface& surface, std::uint64_t guest_slice_bytes,
                                   const MetalGuestTexture& image) {
    const MetalDepthSlices slices{image.guest_first_layer, image.layers};
    const bool msaa = image.type == MetalGuestTextureType::Texture2DMultisample;
    const bool valid_single = !msaa && surface.tile_mode == 0 && surface.sample_count == 1 &&
        image.layout == MetalGuestTextureLayout::Depth2DThin64 &&
        (image.type == MetalGuestTextureType::Texture2DArray ||
         (image.type == MetalGuestTextureType::Texture2D && image.layers == 1));
    const bool valid_msaa = msaa && surface.tile_mode == 1 && surface.sample_count > 1 &&
        image.sample_count == surface.sample_count && image.layers == 1 &&
        (image.layout == MetalGuestTextureLayout::Depth2DThin128 ||
         image.layout == MetalGuestTextureLayout::Depth2DThin64);
    if ((!valid_single && !valid_msaa) || surface.format != MetalGuestTextureFormat::Depth32 ||
        image.format != MetalGuestTextureFormat::R32Float ||
        image.address != surface.address || !slices.Valid() || image.mips.size() != 1 ||
        !guest_slice_bytes ||
        guest_slice_bytes > (std::numeric_limits<std::uint64_t>::max() - image.address) / slices.End()) {
        return false;
    }
    const auto& mip = image.mips.front();
    return image.MipLayout(mip) == image.layout &&
           mip.guest_offset == guest_slice_bytes * slices.first && mip.depth == 1 &&
           mip.width && mip.width <= surface.width && mip.height && mip.height <= surface.height &&
           mip.pitch_blocks == surface.width && mip.guest_slice_bytes == guest_slice_bytes;
}

} // namespace armgt
