#include "armgt/metal_guest_texture.hpp"
#include "metal_display_detile.metal"

#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <bit>
#include <cstring>
#include <numeric>
#include <utility>

namespace armgt {
namespace {

using Format = MetalGuestTextureFormat;
using Type = MetalGuestTextureType;
using Layout = MetalGuestTextureLayout;

struct FormatInfo {
    std::uint32_t data_format;
    std::uint32_t number_format;
    std::uint32_t bytes;
    std::uint32_t extent = 1;
};

// Sea Islands SQ_IMG_RSRC_WORD1 fields.
constexpr std::array kFormats{
    FormatInfo{10, 0, 4}, FormatInfo{10, 9, 4}, FormatInfo{41, 0, 16, 4},
    FormatInfo{41, 9, 16, 4}, FormatInfo{6, 7, 4}, FormatInfo{12, 7, 8},
    FormatInfo{11, 4, 8}, FormatInfo{2, 0, 2}, FormatInfo{4, 7, 4},
    FormatInfo{37, 0, 16, 4}, FormatInfo{1, 0, 1}, FormatInfo{4, 7, 4},
    // Extended PS4/GT7 formats:
    FormatInfo{4, 4, 4}, FormatInfo{4, 5, 4}, FormatInfo{2, 7, 2},
    FormatInfo{2, 0, 2}, FormatInfo{2, 4, 2}, FormatInfo{3, 0, 2},
    FormatInfo{5, 7, 4}, FormatInfo{10, 4, 4}, FormatInfo{12, 0, 8},
    FormatInfo{12, 4, 8}, FormatInfo{14, 7, 16}, FormatInfo{14, 4, 16},
    FormatInfo{9, 0, 4}, FormatInfo{35, 0, 8, 4}, FormatInfo{35, 9, 8, 4},
    FormatInfo{37, 9, 16, 4}, FormatInfo{38, 0, 8, 4}, FormatInfo{39, 0, 16, 4},
    FormatInfo{40, 0, 16, 4},
    FormatInfo{1, 4, 1}, FormatInfo{40, 1, 16, 4},
};
static_assert(kFormats.size() == static_cast<unsigned>(Format::Bc6hSfloat) + 1);

constexpr auto kMicroTileExtent = 8u;
constexpr auto kThickTileDepth = 4u;
constexpr auto kThin2DMacroWidth = 128u;
constexpr auto kThin2DMacroHeight = 64u;
constexpr auto kDepth2DMacroWidth = 256u;
constexpr auto kDepth2DMacroHeight = 128u;
constexpr auto kDepth2DThin128MacroWidth = 128u;
constexpr auto kDepth2DThin128MacroHeight = 128u;

constexpr std::uint32_t Thin2DBankHeight(std::uint32_t bytes_per_texel) {
    return std::max(4u / bytes_per_texel, 1u);
}

constexpr std::uint32_t ThinPrtBankHeight(std::uint32_t bytes_per_texel) {
    return std::max(8u / bytes_per_texel, 1u);
}

constexpr std::pair<std::uint32_t, std::uint32_t> TileExtent(Layout layout, std::uint32_t bytes) {
    switch (layout) {
    case Layout::Display2DThin: return {kDisplayTileWidth, kDisplayTileHeight};
    case Layout::Thin2D:
        if (bytes == 1) return {256u, 128u};
        return {kThin2DMacroWidth, kThin2DMacroHeight * Thin2DBankHeight(bytes)};
    case Layout::ThinPrt:
    case Layout::Thin2DPrt:
        switch (bytes) {
        case 1: return {256u, 256u};
        case 2: return {256u, 128u};
        case 4: return {128u, 128u};
        case 8: return {128u, 64u};
        default: return {64u, 64u};
        }
    case Layout::Depth2DThinPrt256:
    case Layout::Depth2DThin64: return {kDepth2DMacroWidth, kDepth2DMacroHeight};
    case Layout::Depth2DThin128: return {kDepth2DThin128MacroWidth, kDepth2DThin128MacroHeight};
    default: return {kMicroTileExtent, kMicroTileExtent};
    }
}

constexpr bool IsThin2DFormat(Format format) {
    const auto& info = kFormats[static_cast<unsigned>(format)];
    return info.extent == 1 && info.bytes <= 8;
}

constexpr std::uint32_t DivUp(std::uint32_t value, std::uint32_t divisor) {
    return (value + divisor - 1) / divisor;
}

constexpr std::uint32_t Align(std::uint32_t value, std::uint32_t alignment) {
    return DivUp(value, alignment) * alignment;
}

constexpr std::array kSwizzles{
    MetalGuestSwizzle::Zero, MetalGuestSwizzle::One, MetalGuestSwizzle::Zero, MetalGuestSwizzle::Zero,
    MetalGuestSwizzle::Red, MetalGuestSwizzle::Green, MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha,
};

std::uint32_t Morton3(std::uint32_t x, std::uint32_t y) {
    const auto spread = [](std::uint32_t bits) {
        return (bits & 1u) | ((bits & 2u) << 1) | ((bits & 4u) << 2);
    };
    return spread(x) | (spread(y) << 1);
}

constexpr std::uint32_t Bit(std::uint32_t value, unsigned bit) {
    return (value >> bit) & 1u;
}

std::uint32_t Bank16(std::uint32_t x, std::uint32_t bank_y) {
    return (Bit(x, 6) ^ Bit(bank_y, 6)) |
           ((Bit(x, 7) ^ Bit(bank_y, 5) ^ Bit(bank_y, 6)) << 1) |
           ((Bit(x, 8) ^ Bit(bank_y, 4)) << 2) | ((Bit(x, 9) ^ Bit(bank_y, 3)) << 3);
}

std::uint32_t Bank8(std::uint32_t x, std::uint32_t bank_y) {
    return (Bit(x, 6) ^ Bit(bank_y, 5)) |
           ((Bit(x, 7) ^ Bit(bank_y, 4) ^ Bit(bank_y, 5)) << 1) |
           ((Bit(x, 8) ^ Bit(bank_y, 3)) << 2);
}

std::uint64_t InterleaveMacroTileOffset(std::uint32_t x, std::uint32_t y, std::uint32_t bank,
                                        std::uint64_t offset) {
    const auto pipe = (Bit(x, 3) ^ Bit(y, 3) ^ Bit(x, 4)) |
                      ((Bit(x, 4) ^ Bit(y, 4)) << 1) | ((Bit(x, 5) ^ Bit(y, 5)) << 2);
    return (offset & 255u) | (pipe << 8) | (bank << 11) | ((offset >> 8) << 15);
}

// Tile modes 16 (ThinThinPrt, PipeConfig P8_32x32_8x16) and 17 (Thin2DThinPrt, PipeConfig P8_32x32_16x16).
// Each macrotile is a self-contained 64 KiB PRT page whose pipe/bank pattern restarts at page boundaries.
std::uint64_t ThinPrtTileBase(std::uint32_t x, std::uint32_t y, std::uint32_t pitch,
                              std::uint32_t bytes_per_texel, bool is_2d_prt) {
    const auto [macro_w, macro_h] = TileExtent(Layout::ThinPrt, bytes_per_texel);
    const auto bank_height = ThinPrtBankHeight(bytes_per_texel);
    const auto page = (y / macro_h) * (pitch / macro_w) + (x / macro_w);
    const auto px = x % macro_w;
    const auto py = y % macro_h;
    const auto tile_row = (py / kMicroTileExtent) % bank_height;
    const auto within = std::uint64_t{tile_row} * kMicroTileExtent * kMicroTileExtent * bytes_per_texel;
    const auto pipe = is_2d_prt
        ? ((Bit(px, 3) ^ Bit(py, 3) ^ Bit(px, 4)) |
           ((Bit(px, 4) ^ Bit(py, 4)) << 1) | ((Bit(px, 5) ^ Bit(py, 5)) << 2))
        : ((Bit(px, 4) ^ Bit(py, 3) ^ Bit(px, 5)) |
           ((Bit(px, 3) ^ Bit(py, 4)) << 1) | ((Bit(px, 5) ^ Bit(py, 5)) << 2));
    if (bytes_per_texel == 16) {
        const auto bank = Bank8(px, py);
        return std::uint64_t{page} * 65536ull +
               ((within & 255u) | (pipe << 8) | (bank << 11) | ((within >> 8) << 14));
    }
    const auto bank = Bank16(px, py / bank_height);
    return std::uint64_t{page} * 65536ull +
           ((within & 255u) | (pipe << 8) | (bank << 11) | ((within >> 8) << 15));
}

// Tile mode 14 uses one microtile column per pipe/bank pair. At 8 and 16 bpp,
// banks contain four and two microtile rows, respectively.
std::uint64_t Thin2DOffset(std::uint32_t x, std::uint32_t y, std::uint32_t pitch,
                           std::uint32_t bytes_per_texel, std::uint32_t guest_layer) {
    const auto bank_height = Thin2DBankHeight(bytes_per_texel);
    const auto [macro_width, macro_height] = TileExtent(Layout::Thin2D, bytes_per_texel);
    const auto macro_tile = (y / macro_height) * (pitch / macro_width) + x / macro_width;
    const auto tile_row = (y / kMicroTileExtent) % bank_height;
    constexpr auto texels_per_tile = kMicroTileExtent * kMicroTileExtent;
    const auto offset = ((std::uint64_t{macro_tile} * bank_height + tile_row) * texels_per_tile +
                         Morton3(x, y)) * bytes_per_texel;
    const auto bank = Bank16(x, y / bank_height) ^ ((7u * guest_layer) & 15u);
    return InterleaveMacroTileOffset(x, y, bank, offset);
}

std::uint64_t Depth2DThin64Offset(std::uint32_t x, std::uint32_t y, std::uint32_t pitch,
                                std::uint32_t height, std::uint32_t guest_layer, std::uint32_t bytes) {
    // At 32 bpp, each 64-byte split of an 8x8 microtile occupies a separate plane
    // and rotates the bank, as in shadGT's ComputeSurfaceAddrFromCoordMacroTiled.
    constexpr auto split_bytes = 64u;
    constexpr auto bank_height = 4u;
    const auto element = Morton3(x, y) * bytes;
    const auto split = element / split_bytes;
    const auto bank = Bank16(x, y / bank_height) ^ ((7u * guest_layer) & 15u) ^ ((9u * split) & 15u);
    const auto macro_tiles_per_row = pitch / kDepth2DMacroWidth;
    const auto macro_tiles_per_split = macro_tiles_per_row * (height / kDepth2DMacroHeight);
    const auto macro_tile = (y / kDepth2DMacroHeight) * macro_tiles_per_row + x / kDepth2DMacroWidth;
    const auto tile_row = (y / kMicroTileExtent) % bank_height;
    const auto offset = (std::uint64_t{split * macro_tiles_per_split + macro_tile} * bank_height +
                         tile_row) * split_bytes + element % split_bytes;
    return InterleaveMacroTileOffset(x, y, bank, offset);
}

constexpr std::uint32_t Thick1DIndex(std::uint32_t x, std::uint32_t y, std::uint32_t z,
                          std::uint32_t bytes) {
    // Matches ComputePixelIndexWithinMicroTile in shadGT's host_shaders/tiling.comp for 8..128 bpp.
    const auto p0 = Bit(x, 0);
    const auto p1 = Bit(y, 0);
    std::uint32_t p2, p3, p4;
    if (bytes <= 2) {
        p2 = Bit(x, 1);
        p3 = Bit(y, 1);
        p4 = Bit(z, 0);
    } else if (bytes == 4) {
        p2 = Bit(x, 1);
        p3 = Bit(z, 0);
        p4 = Bit(y, 1);
    } else {
        p2 = Bit(z, 0);
        p3 = Bit(x, 1);
        p4 = Bit(y, 1);
    }
    return p0 | (p1 << 1) | (p2 << 2) | (p3 << 3) | (p4 << 4) |
           (Bit(z, 1) << 5) | (Bit(x, 2) << 6) | (Bit(y, 2) << 7);
}

template <bool to_guest>
void CopyPackedFloat(const std::byte* source, std::byte* dest) {
    // Guest bits are X:10, Y:11, Z:11. Metal stores R:11, G:11, B:10.
    std::uint32_t packed;
    std::memcpy(&packed, source, sizeof(packed));
    std::uint32_t converted;
    if constexpr (to_guest) {
        converted = (packed >> 22) | (((packed >> 11) & 0x7ffu) << 10) | ((packed & 0x7ffu) << 21);
    } else {
        converted = (packed >> 21) | (((packed >> 10) & 0x7ffu) << 11) | ((packed & 0x3ffu) << 22);
    }
    std::memcpy(dest, &converted, sizeof(converted));
}

} // namespace

std::uint32_t MetalGuestTexture::BlockExtent() const {
    return kFormats[static_cast<unsigned>(format)].extent;
}

std::uint32_t MetalGuestTexture::BytesPerBlock() const {
    return kFormats[static_cast<unsigned>(format)].bytes;
}

std::uint64_t MetalGuestTexture::GuestLayerBytes(const MetalGuestTextureMip& mip) const {
    const auto depth = MipLayout(mip) == Layout::Thick1D ? Align(mip.depth, kThickTileDepth) : mip.depth;
    return mip.guest_slice_bytes * depth;
}

std::uint64_t MetalGuestTexture::GuestReadBytes() const {
    const auto& last = mips.back();
    return last.guest_offset + GuestLayerBytes(last) * layers;
}

std::uint64_t MetalGuestTexture::TightRowBytes(const MetalGuestTextureMip& mip) const {
    return std::uint64_t{DivUp(mip.width, BlockExtent())} * BytesPerBlock();
}

std::uint64_t MetalGuestTexture::TightSliceBytes(const MetalGuestTextureMip& mip) const {
    return TightRowBytes(mip) * DivUp(mip.height, BlockExtent());
}

namespace {

#if defined(__aarch64__)
// Two adjacent pixels form a 64-bit lane. Morton order alternates the two
// rows of each 4x2 rectangle, even when the input span is unaligned.
inline uint64x2x2_t DepthRowPair(const std::byte* quadrant) {
    uint64x2_t left, right;
    std::memcpy(&left, quadrant, sizeof(left));
    std::memcpy(&right, quadrant + sizeof(left), sizeof(right));
    return {vuzp1q_u64(left, right), vuzp2q_u64(left, right)};
}
#endif

template <bool to_guest>
bool CopyTextureLayout(const MetalGuestTexture& image, const MetalGuestTextureMip& mip,
                       std::span<const std::byte> source, std::span<std::byte> dest, std::uint32_t layer) {
    const auto guest_size = image.GuestLayerBytes(mip);
    const auto tight_size = image.TightSliceBytes(mip) * mip.depth;
    if (layer >= image.layers || source.size() != (to_guest ? tight_size : guest_size) ||
        dest.size() != (to_guest ? guest_size : tight_size)) {
        return false;
    }
    const auto width = DivUp(mip.width, image.BlockExtent());
    const auto height = DivUp(mip.height, image.BlockExtent());
    const auto bytes = image.BytesPerBlock();
    const auto tight_row_bytes = std::uint64_t{width} * bytes;
    const auto mip_layout = image.MipLayout(mip);
    const auto [tile_width, tile_height] = TileExtent(mip_layout, bytes);
    const auto guest_rows = mip_layout == Layout::Linear ? height : Align(height, tile_height);
    const auto row_bytes = std::uint64_t{mip.pitch_blocks} * bytes;
    if (!width || !height || !mip.depth || mip.pitch_blocks < width || mip.pitch_blocks % tile_width ||
        mip.guest_slice_bytes < row_bytes * guest_rows ||
        (image.repack_11_11_10 && image.format != Format::Rg11b10Float)) {
        return false;
    }

    const auto copy = [&](std::uint64_t guest_offset, std::uint64_t tight_offset, std::uint64_t count) {
        const auto* input = source.data() + (to_guest ? tight_offset : guest_offset);
        auto* output = dest.data() + (to_guest ? guest_offset : tight_offset);
        if constexpr (to_guest) {
            if (image.repack_11_11_10) {
                for (std::uint64_t offset = 0; offset < count; offset += sizeof(std::uint32_t)) {
                    CopyPackedFloat<true>(input + offset, output + offset);
                }
                return;
            }
        }
        std::memcpy(output, input, count);
    };
    const auto transfer_blocks = [&]<unsigned block_bytes>(const auto& offset_for) {
        std::uint64_t tight_offset = 0;
        for (std::uint32_t z = 0; z < mip.depth; ++z) {
            for (std::uint32_t y = 0; y < height; ++y) {
                // Each supported microtile uses x bit 0 as its least significant block bit.
                std::uint32_t x = 0;
                for (; x + 1 < width; x += 2) {
                    copy(offset_for(x, y, z), tight_offset, 2 * block_bytes);
                    tight_offset += 2 * block_bytes;
                }
                if (x < width) {
                    copy(offset_for(x, y, z), tight_offset, block_bytes);
                    tight_offset += block_bytes;
                }
            }
        }
    };
    const auto transfer = [&](const auto& offset_for) {
        switch (bytes) {
        case 1: return transfer_blocks.template operator()<1>(offset_for);
        case 2: return transfer_blocks.template operator()<2>(offset_for);
        case 4: return transfer_blocks.template operator()<4>(offset_for);
        case 8: return transfer_blocks.template operator()<8>(offset_for);
        case 16: return transfer_blocks.template operator()<16>(offset_for);
        }
    };
    // Precomputed Morton3(lx, ly) for the 4 contiguous 2-block pairs (lx = 0, 2, 4, 6) in an 8x8 microtile.
    static constexpr std::uint8_t kMortonPair[8][4] = {
        { 0,  4, 16, 20},
        { 2,  6, 18, 22},
        { 8, 12, 24, 28},
        {10, 14, 26, 30},
        {32, 36, 48, 52},
        {34, 38, 50, 54},
        {40, 44, 56, 60},
        {42, 46, 58, 62},
    };
    const auto copy_tile_fast = [&]<unsigned block_bytes, unsigned bank_stride = 256>(
                                    std::uint64_t tile_base, std::uint32_t tx, std::uint32_t ty,
                                    std::uint64_t tight_slice_base) {
        const std::uint32_t max_ly = std::min<std::uint32_t>(kMicroTileExtent, height - ty);
        const std::uint32_t max_lx = std::min<std::uint32_t>(kMicroTileExtent, width - tx);
        const std::byte* src_ptr = source.data();
        std::byte* dst_ptr = dest.data();
        const bool repack_write = to_guest && image.repack_11_11_10;
        // Pipe and bank bits stay fixed throughout an 8x8 microtile.
        // Each 256-byte group stays contiguous, including every Morton pair.
        const auto pair_offset = [=](unsigned morton) {
            const auto relative = morton * block_bytes;
            return tile_base + relative % 256u + (relative / 256u) * bank_stride;
        };
        const auto copy_pair = [&](std::uint64_t guest_off, std::uint64_t tight_off, std::uint64_t nbytes) {
            const std::byte* in = src_ptr + (to_guest ? tight_off : guest_off);
            std::byte* out = dst_ptr + (to_guest ? guest_off : tight_off);
            if (repack_write) {
                for (std::uint64_t o = 0; o < nbytes; o += sizeof(std::uint32_t)) {
                    CopyPackedFloat<true>(in + o, out + o);
                }
            } else {
                std::memcpy(out, in, nbytes);
            }
        };
        if (max_lx == kMicroTileExtent && max_ly == kMicroTileExtent && !repack_write) {
            std::uint64_t tight_row = tight_slice_base + std::uint64_t{ty} * tight_row_bytes +
                                      std::uint64_t{tx} * block_bytes;
            for (std::uint32_t ly = 0; ly < kMicroTileExtent; ++ly) {
                const auto* pairs = kMortonPair[ly];
                for (std::uint32_t p = 0; p < 4; ++p) {
                    const auto guest_off = pair_offset(pairs[p]);
                    const std::uint64_t tight_off = tight_row + std::uint64_t{p} * (2u * block_bytes);
                    if constexpr (to_guest) {
                        std::memcpy(dst_ptr + guest_off, src_ptr + tight_off, 2u * block_bytes);
                    } else {
                        std::memcpy(dst_ptr + tight_off, src_ptr + guest_off, 2u * block_bytes);
                    }
                }
                tight_row += tight_row_bytes;
            }
            return;
        }
        std::uint64_t tight_row = tight_slice_base + std::uint64_t{ty} * tight_row_bytes +
                                  std::uint64_t{tx} * block_bytes;
        for (std::uint32_t ly = 0; ly < max_ly; ++ly) {
            const auto* pairs = kMortonPair[ly];
            std::uint32_t lx = 0;
            for (std::uint32_t p = 0; lx + 1 < max_lx; ++p, lx += 2) {
                const auto guest_off = pair_offset(pairs[p]);
                copy_pair(guest_off, tight_row + std::uint64_t{lx} * block_bytes, 2u * block_bytes);
            }
            if (lx < max_lx) {
                const auto guest_off = pair_offset(pairs[lx >> 1]);
                copy_pair(guest_off, tight_row + std::uint64_t{lx} * block_bytes, block_bytes);
            }
            tight_row += tight_row_bytes;
        }
    };
    const auto dispatch_tile_bytes = [&](auto&& fn) {
        switch (bytes) {
        case 1: fn.template operator()<1>(); break;
        case 2: fn.template operator()<2>(); break;
        case 4: fn.template operator()<4>(); break;
        case 8: fn.template operator()<8>(); break;
        case 16: fn.template operator()<16>(); break;
        }
    };
    switch (mip_layout) {
    case Layout::Linear:
        for (std::uint32_t z = 0; z < mip.depth; ++z) {
            for (std::uint32_t y = 0; y < height; ++y) {
                copy(z * mip.guest_slice_bytes + y * row_bytes,
                     (std::uint64_t{z} * height + y) * tight_row_bytes, tight_row_bytes);
            }
        }
        break;
    case Layout::Thin1D:
        dispatch_tile_bytes([&]<unsigned block_bytes>() {
            const std::uint32_t tiles_per_row = mip.pitch_blocks / kMicroTileExtent;
            const std::uint64_t tight_slice_bytes = std::uint64_t{height} * tight_row_bytes;
            for (std::uint32_t z = 0; z < mip.depth; ++z) {
                const std::uint64_t guest_slice = z * mip.guest_slice_bytes;
                const std::uint64_t tight_slice = z * tight_slice_bytes;
                for (std::uint32_t ty = 0; ty < height; ty += kMicroTileExtent) {
                    const std::uint64_t tile_row_idx = std::uint64_t{ty / kMicroTileExtent} * tiles_per_row;
                    for (std::uint32_t tx = 0; tx < width; tx += kMicroTileExtent) {
                        const std::uint64_t tile_base =
                            guest_slice + (tile_row_idx + tx / kMicroTileExtent) * 64u * block_bytes;
                        copy_tile_fast.template operator()<block_bytes>(tile_base, tx, ty, tight_slice);
                    }
                }
            }
        });
        break;
    case Layout::Display2DThin:
        if (bytes != 4 || image.BlockExtent() != 1 || mip.depth != 1 || image.layers != 1) return false;
        transfer([&](auto x, auto y, auto) {
            return std::uint64_t{DisplayTiledWordOffset(x, y, mip.pitch_blocks)} * bytes;
        });
        break;
    case Layout::Thin2D:
        if (!IsThin2DFormat(image.format) || mip.depth != 1) return false;
        dispatch_tile_bytes([&]<unsigned block_bytes>() {
            if constexpr (block_bytes <= 8) {
                const std::uint32_t guest_layer = image.guest_first_layer + layer;
                const std::uint32_t bank_height = Thin2DBankHeight(block_bytes);
                const auto [macro_width, macro_height] = TileExtent(Layout::Thin2D, block_bytes);
                const std::uint32_t macro_cols = mip.pitch_blocks / macro_width;
                const std::uint32_t layer_bank_xor = (7u * guest_layer) & 15u;
                for (std::uint32_t ty = 0; ty < height; ty += kMicroTileExtent) {
                    const std::uint32_t macro_y = (ty / macro_height) * macro_cols;
                    const std::uint32_t tile_row = (ty / kMicroTileExtent) % bank_height;
                    const std::uint32_t bank_y = ty / bank_height;
                    for (std::uint32_t tx = 0; tx < width; tx += kMicroTileExtent) {
                        const std::uint32_t macro_tile = macro_y + tx / macro_width;
                        const std::uint64_t offset0 =
                            (std::uint64_t{macro_tile} * bank_height + tile_row) * 64u * block_bytes;
                        const std::uint32_t bank = Bank16(tx, bank_y) ^ layer_bank_xor;
                        const std::uint64_t tile_base = InterleaveMacroTileOffset(tx, ty, bank, offset0);
                        copy_tile_fast.template operator()<block_bytes, 32768>(tile_base, tx, ty, 0);
                    }
                }
            }
        });
        break;
    case Layout::Depth2DThin64:
        if ((image.format != Format::R32Float && image.format != Format::R8Unorm &&
             image.format != Format::R8Uint) || mip.depth != 1) return false;
        if (bytes == 1) {
            const std::uint32_t guest_layer = image.guest_first_layer + layer;
            for (std::uint32_t ty = 0; ty < height; ty += kMicroTileExtent) {
                for (std::uint32_t tx = 0; tx < width; tx += kMicroTileExtent) {
                    const std::uint64_t tile_base =
                        Depth2DThin64Offset(tx, ty, mip.pitch_blocks, guest_rows, guest_layer, 1);
                    copy_tile_fast.template operator()<1>(tile_base, tx, ty, 0);
                }
            }
        } else {
            // Each 8x8 tile of 32-bit depth splits into four 64-byte quadrants.
            const std::uint32_t guest_layer = image.guest_first_layer + layer;
            const std::uint32_t macro_tiles_per_row = mip.pitch_blocks / kDepth2DMacroWidth;
            const std::uint32_t macro_tiles_per_split =
                macro_tiles_per_row * (guest_rows / kDepth2DMacroHeight);
            // Each split advances by whole macrotiles. The low 15 bits contain
            // the byte offset, pipe and bank, so only the bank rotates there.
            const std::uint64_t split_bytes = std::uint64_t{macro_tiles_per_split} << 15;
            const std::uint32_t layer_bank_xor = (7u * guest_layer) & 15u;
            const std::byte* src_ptr = source.data();
            std::byte* dst_ptr = dest.data();
            for (std::uint32_t ty = 0; ty < height; ty += kMicroTileExtent) {
                const std::uint32_t max_ly = std::min<std::uint32_t>(kMicroTileExtent, height - ty);
                const std::uint32_t macro_y = (ty / kDepth2DMacroHeight) * macro_tiles_per_row;
                const std::uint32_t tile_row = (ty / kMicroTileExtent) % 4u;
                const std::uint32_t bank_y = ty / 4u;
                for (std::uint32_t tx = 0; tx < width; tx += kMicroTileExtent) {
                    const std::uint32_t max_lx = std::min<std::uint32_t>(kMicroTileExtent, width - tx);
                    const std::uint32_t macro_tile = macro_y + tx / kDepth2DMacroWidth;
                    const std::uint32_t bank_base = Bank16(tx, bank_y) ^ layer_bank_xor;
                    const auto base = InterleaveMacroTileOffset(
                        tx, ty, bank_base, (std::uint64_t{macro_tile} * 4u + tile_row) * 64u);
                    const auto quadrant = [&](unsigned split) {
                        return (base ^ (((9u * split) & 15u) << 11)) + split * split_bytes;
                    };
                    const std::array split_base{base, quadrant(1), quadrant(2), quadrant(3)};
                    std::uint64_t tight_row =
                        std::uint64_t{ty} * tight_row_bytes + std::uint64_t{tx} * 4u;
                    if (max_lx == kMicroTileExtent && max_ly == kMicroTileExtent) {
#if defined(__aarch64__)
                        if constexpr (!to_guest) {
                            for (unsigned pair = 0; pair < 4; ++pair) {
                                const auto side = pair & 2u;
                                const auto offset = (pair & 1u) * 32u;
                                const auto left = DepthRowPair(src_ptr + split_base[side] + offset);
                                const auto right = DepthRowPair(src_ptr + split_base[side + 1] + offset);
                                std::memcpy(dst_ptr + tight_row, &left.val[0], 16);
                                std::memcpy(dst_ptr + tight_row + 16, &right.val[0], 16);
                                tight_row += tight_row_bytes;
                                std::memcpy(dst_ptr + tight_row, &left.val[1], 16);
                                std::memcpy(dst_ptr + tight_row + 16, &right.val[1], 16);
                                tight_row += tight_row_bytes;
                            }
                            continue;
                        }
#endif
                        for (std::uint32_t ly = 0; ly < kMicroTileExtent; ++ly) {
                            const auto* pairs = kMortonPair[ly];
                            const std::uint64_t b0 = split_base[(ly >> 2) << 1];
                            const std::uint64_t b1 = split_base[((ly >> 2) << 1) | 1u];
                            if constexpr (to_guest) {
                                std::memcpy(dst_ptr + b0 + std::uint64_t{pairs[0] & 15u} * 4u, src_ptr + tight_row + 0, 8);
                                std::memcpy(dst_ptr + b0 + std::uint64_t{pairs[1] & 15u} * 4u, src_ptr + tight_row + 8, 8);
                                std::memcpy(dst_ptr + b1 + std::uint64_t{pairs[2] & 15u} * 4u, src_ptr + tight_row + 16, 8);
                                std::memcpy(dst_ptr + b1 + std::uint64_t{pairs[3] & 15u} * 4u, src_ptr + tight_row + 24, 8);
                            } else {
                                std::memcpy(dst_ptr + tight_row + 0, src_ptr + b0 + std::uint64_t{pairs[0] & 15u} * 4u, 8);
                                std::memcpy(dst_ptr + tight_row + 8, src_ptr + b0 + std::uint64_t{pairs[1] & 15u} * 4u, 8);
                                std::memcpy(dst_ptr + tight_row + 16, src_ptr + b1 + std::uint64_t{pairs[2] & 15u} * 4u, 8);
                                std::memcpy(dst_ptr + tight_row + 24, src_ptr + b1 + std::uint64_t{pairs[3] & 15u} * 4u, 8);
                            }
                            tight_row += tight_row_bytes;
                        }
                    } else {
                        for (std::uint32_t ly = 0; ly < max_ly; ++ly) {
                            const auto* pairs = kMortonPair[ly];
                            std::uint32_t lx = 0;
                            for (std::uint32_t p = 0; lx + 1 < max_lx; ++p, lx += 2) {
                                const std::uint32_t m = pairs[p];
                                const std::uint64_t guest_off =
                                    split_base[m >> 4] + std::uint64_t{m & 15u} * 4u;
                                copy(guest_off, tight_row + std::uint64_t{lx} * 4u, 8);
                            }
                            if (lx < max_lx) {
                                const std::uint32_t m = pairs[lx >> 1];
                                const std::uint64_t guest_off =
                                    split_base[m >> 4] + std::uint64_t{m & 15u} * 4u;
                                copy(guest_off, tight_row + std::uint64_t{lx} * 4u, 4);
                            }
                            tight_row += tight_row_bytes;
                        }
                    }
                }
            }
        }
        break;
    case Layout::Depth2DThinPrt256:
        // At 16 bits each page has the same 256x128 extent, pipe assignment,
        // four 128-byte tile rows per bank and Morton order as Thin2DPrt.
        if (image.format != Format::R16Unorm) return false;
        [[fallthrough]];
    case Layout::ThinPrt:
    case Layout::Thin2DPrt: {
        if ((bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16) || mip.depth != 1) {
            return false;
        }
        const bool is_2d_prt = mip_layout != Layout::ThinPrt;
        dispatch_tile_bytes([&]<unsigned block_bytes>() {
            // 16-byte blocks span four groups across 8 banks. Smaller
            // blocks use 16 banks and span at most two groups.
            constexpr unsigned stride = block_bytes == 16 ? 16384 : 32768;
            for (std::uint32_t ty = 0; ty < height; ty += kMicroTileExtent) {
                for (std::uint32_t tx = 0; tx < width; tx += kMicroTileExtent) {
                    const auto base = ThinPrtTileBase(tx, ty, mip.pitch_blocks, block_bytes, is_2d_prt);
                    copy_tile_fast.template operator()<block_bytes, stride>(base, tx, ty, 0);
                }
            }
        });
        break;
    }
    case Layout::Thick1D: {
        if (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16) return false;
        dispatch_tile_bytes([&]<unsigned block_bytes>() {
            constexpr auto tile_bytes = 64u * kThickTileDepth * block_bytes;
            for (std::uint32_t z = 0; z < mip.depth; ++z) {
                const auto group = (z - z % kThickTileDepth) * mip.guest_slice_bytes;
                for (std::uint32_t y = 0; y < height; ++y) {
                    // X, Y and Z occupy disjoint address bits within the 8x8x4 tile.
                    auto tile = group + std::uint64_t{y / 8} * (mip.pitch_blocks / 8) * tile_bytes +
                                Thick1DIndex(0, y, z, block_bytes) * block_bytes;
                    auto linear = (std::uint64_t{z} * height + y) * tight_row_bytes;
                    std::uint32_t x = 0;
                    for (; width - x >= 8; x += 8, tile += tile_bytes, linear += 8u * block_bytes) {
                        for (unsigned lane = 0; lane < 8; lane += 2) {
                            copy(tile + Thick1DIndex(lane, 0, 0, block_bytes) * block_bytes,
                                 linear + lane * block_bytes, 2u * block_bytes);
                        }
                    }
                    for (unsigned lane = 0; lane < width - x; ++lane) {
                        copy(tile + Thick1DIndex(lane, 0, 0, block_bytes) * block_bytes,
                             linear + lane * block_bytes, block_bytes);
                    }
                }
            }
        });
        break;
    }
    default:
        return false;
    }
    return true;
}

} // namespace

bool MetalGuestTexture::Detile(const MetalGuestTextureMip& mip, std::span<const std::byte> source,
                               std::span<std::byte> dest, std::uint32_t layer) const {
    if (!CopyTextureLayout<false>(*this, mip, source, dest, layer)) return false;
    if (repack_11_11_10) {
        for (std::size_t offset = 0; offset < dest.size(); offset += sizeof(std::uint32_t)) {
            CopyPackedFloat<false>(dest.data() + offset, dest.data() + offset);
        }
    }
    return true;
}

bool MetalGuestTexture::Retile(const MetalGuestTextureMip& mip, std::span<const std::byte> source,
                               std::span<std::byte> dest, std::uint32_t layer) const {
    return CopyTextureLayout<true>(*this, mip, source, dest, layer);
}

MetalGuestTexture MetalGuestTexture::Unbacked(MetalGuestTextureFormat format, MetalGuestTextureType type) {
    // An inactive binding only needs the shader's sample type. BC formats return
    // floats, but Metal cannot allocate block-compressed multisample textures.
    if (type == Type::Texture2DMultisample && static_cast<unsigned>(format) < kFormats.size() &&
        kFormats[static_cast<unsigned>(format)].extent > 1) {
        format = Format::Rgba8Unorm;
    }
    using Swizzle = MetalGuestSwizzle;
    return {format, type, MetalGuestTextureLayout::Linear, 0,
            {Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::Alpha}, {{0, 0, 1, 1, 1, 1}}, 1,
            false, 0, type == Type::Texture2DMultisample ? 2u : 1u};
}

std::optional<MetalGuestTexture> DecodeMetalGuestTextureUncached(
    std::span<const std::uint32_t, 8> words, Format format, Type type, bool& exceeds_resource_limits) {
    const auto format_index = static_cast<unsigned>(format);
    if (format_index >= kFormats.size()) return std::nullopt;
    const auto [data_format, number_format, bytes, extent] = kFormats[format_index];
    const auto address = MetalGuestTextureAddress(words[0], words[1]);
    const auto guest_type = words[3] >> 28;
    const auto guest_layout = (words[3] >> 20) & 31u;
    constexpr std::uint32_t neo_compression_and_tile_flags = 0x01e00000u;
    const auto raw_format = (words[1] >> 20) & 63u;
    const auto raw_number = (words[1] >> 26) & 15u;
    // BC6H uses the same unsigned float blocks for FLOAT and sRGB descriptors.
    const bool number_matches = raw_number == number_format ||
        (format == Format::Bc6hUfloat && (raw_number == 7 || raw_number == 9));
    const bool repack = format == Format::Rg11b10Float && raw_format == 7;
    const bool is_1d = guest_type == 8 || guest_type == 12;
    const bool is_cube = guest_type == 11;
    const bool is_msaa = guest_type == 14 || guest_type == 15;
    const bool array = guest_type == 12 || guest_type == 13 || is_cube;
    const bool has_layers = array || guest_type == 15;
    const bool volume = guest_type == 10;
    const bool type_matches =
        type == Type::Texture2D ? (guest_type == 8 || guest_type == 9 || array) :
        type == Type::Texture2DArray ? array :
        type == Type::Texture3D ? volume :
        type == Type::Texture2DMultisample && is_msaa;
    if (!IsAddressableMetalGuestTexture(address) || !type_matches || (raw_format != data_format && !repack) ||
        !number_matches || (words[2] >> 31) ||
        (words[6] & neo_compression_and_tile_flags)) {
        return std::nullopt;
    }
    const auto base_level = (words[3] >> 12) & 15u;
    const auto last_level = (words[3] >> 16) & 15u;
    if (is_msaa && (base_level != 0 || last_level > 3)) {
        return std::nullopt;
    }
    const std::uint32_t sample_count = is_msaa ? (1u << last_level) : 1u;
    const std::uint32_t mip_base_level = is_msaa ? 0u : base_level;
    const std::uint32_t mip_last_level = is_msaa ? 0u : last_level;
    const std::uint16_t min_lod_fixed = is_msaa ? 0u : static_cast<std::uint16_t>((words[1] >> 8) & 0xfffu);
    Layout layout;
    switch (guest_layout) {
    case 0:
        if (volume || (format != Format::R32Float && format != Format::R8Uint) || mip_last_level != 0) {
            return std::nullopt;
        }
        layout = Layout::Depth2DThin64;
        break;
    case 1:
        if (!is_msaa || (format != Format::R32Float && format != Format::R8Uint)) {
            return std::nullopt;
        }
        layout = Layout::Depth2DThin128;
        break;
    case 6:
        if (guest_type != 9 || format != Format::R16Unorm || mip_last_level != 0) return std::nullopt;
        layout = Layout::Depth2DThinPrt256;
        break;
    case 8:
        if (volume && extent != 1) return std::nullopt;
        layout = Layout::Linear;
        break;
    case 10:
        if (guest_type != 9 || bytes != 4 || extent != 1 || mip_last_level != 0) return std::nullopt;
        layout = Layout::Display2DThin;
        break;
    case 13:
        layout = Layout::Thin1D;
        break;
    case 14:
        if (volume || !IsThin2DFormat(format)) return std::nullopt;
        layout = Layout::Thin2D;
        break;
    case 16:
        if (volume || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16)) {
            return std::nullopt;
        }
        layout = Layout::ThinPrt;
        break;
    case 17:
        if (volume || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16)) {
            return std::nullopt;
        }
        layout = Layout::Thin2DPrt;
        break;
    case 19:
        if (!volume || (bytes != 1 && bytes != 2 && bytes != 4 && bytes != 8 && bytes != 16)) {
            return std::nullopt;
        }
        layout = Layout::Thick1D;
        break;
    default:
        return std::nullopt;
    }
    auto swizzle = std::array{MetalGuestSwizzle::Red, MetalGuestSwizzle::Green,
                              MetalGuestSwizzle::Blue, MetalGuestSwizzle::Alpha};
    if (format != Format::Depth16 && format != Format::Depth32) {
        if (HasReservedTextureSelector(words[3])) return std::nullopt;
        for (unsigned i = 0; i < swizzle.size(); ++i) {
            const auto component = (words[3] >> (i * 3)) & 7u;
            // Liverpool exposes a single R8/R16/R32 texel through both R and A selectors.
            const bool alpha_alias = component == 7 && (raw_format == 1 || raw_format == 2 || raw_format == 4);
            swizzle[i] = alpha_alias ? MetalGuestSwizzle::Red : kSwizzles[component];
        }
    }
    if (repack) std::swap(swizzle[0], swizzle[2]);

    const auto width = (words[2] & 0x3fffu) + 1;
    const auto height = is_1d ? 1u : (((words[2] >> 14) & 0x3fffu) + 1);
    const auto depth_field = (words[4] & 0x1fffu) + 1;
    const auto pitch_field = (words[4] >> 13) & 0x3fffu;
    const auto pitch = pitch_field ? pitch_field + 1 : width;
    const auto depth = volume ? depth_field : 1u;
    const bool pow2_pad = (words[3] & (1u << 25)) != 0;
    const auto backing_layers = has_layers ? MetalGuestArrayBackingLayers(words) : 1u;
    // Match shadGT's CheckImageDescriptorGeometry on the original base level,
    // before tiling alignment, the view's slice selection, or mip offsets.
    const auto base_bytes = std::uint64_t{DivUp(pitch, extent)} * DivUp(height, extent) *
                            depth * backing_layers * bytes;
    exceeds_resource_limits = base_bytes > (4ull << 30) || backing_layers > kMaxMetalGuestArrayLayers ||
                              (volume && std::max({width, height, depth}) > kMaxMetalGuestVolumeExtent) ||
                              HasNonSquareCubeFaces(words);
    const auto base_layer = has_layers ? (words[5] & 0x1fffu) : 0u;
    const auto raw_last_layer = type == Type::Texture2DArray ? ((words[5] >> 13) & 0x1fffu) : base_layer;
    const auto last_layer = (type == Type::Texture2DArray && array && base_layer < backing_layers)
                                ? std::min<std::uint32_t>(raw_last_layer, backing_layers - 1)
                                : raw_last_layer;
    if (pitch < width || mip_base_level > mip_last_level ||
        (!is_msaa && mip_last_level >= static_cast<unsigned>(std::bit_width(std::max({width, height, depth})))) ||
        base_layer > last_layer || last_layer >= backing_layers) {
        return std::nullopt;
    }
    MetalGuestTexture texture{
        .format = format, .type = type, .layout = layout,
        .address = address, .swizzle = swizzle, .mips = {}, .layers = last_layer - base_layer + 1,
        .repack_11_11_10 = repack, .guest_first_layer = base_layer, .sample_count = sample_count,
        .min_lod_fixed = min_lod_fixed,
    };
    const auto thickness = layout == Layout::Thick1D ? kThickTileDepth : 1u;
    std::uint64_t offset = 0;
    for (std::uint32_t level = 0; level <= mip_last_level; ++level) {
        const auto w = std::max(width >> level, 1u);
        const auto h = std::max(height >> level, 1u);
        const auto d = std::max(depth >> level, 1u);
        auto pitch_blocks = DivUp(std::max(pitch >> level, 1u), extent);
        auto rows = DivUp(h, extent);
        const auto backing_depth = Align(pow2_pad ? std::bit_ceil(d) : d, thickness);
        if (pow2_pad) {
            pitch_blocks = std::bit_ceil(pitch_blocks);
            rows = std::bit_ceil(rows);
        }
        // Match the mip alignment in shadGT's texture_cache/tile.h.
        const auto [macro_width, macro_height] = TileExtent(layout, bytes);
        const bool downgrade =
            (layout == Layout::Thin2D || layout == Layout::ThinPrt || layout == Layout::Thin2DPrt) &&
            level != 0 && (pitch_blocks < macro_width || rows < macro_height);
        const auto mip_layout = downgrade ? Layout::Thin1D : layout;
        if (mip_layout == Layout::Linear) {
            const auto pitch_align = std::max(8u, 64u / bytes);
            const auto slice_align = std::max(64u, 256u / bytes);
            pitch_blocks = Align(pitch_blocks, std::lcm(pitch_align, slice_align / std::gcd(rows, slice_align)));
        } else if (mip_layout == Layout::Thin2D || mip_layout == Layout::ThinPrt ||
                   mip_layout == Layout::Thin2DPrt || mip_layout == Layout::Depth2DThin64 ||
                   mip_layout == Layout::Depth2DThin128 ||
                   mip_layout == Layout::Depth2DThinPrt256 || mip_layout == Layout::Display2DThin) {
            pitch_blocks = Align(pitch_blocks, macro_width);
            rows = Align(rows, macro_height);
        } else {
            rows = Align(rows, kMicroTileExtent);
            pitch_blocks = Align(pitch_blocks, std::lcm(kMicroTileExtent,
                                                        256u / std::gcd(rows * bytes * thickness, 256u)));
        }
        const auto slice_bytes = std::uint64_t{pitch_blocks} * rows * bytes * sample_count;
        if (level >= mip_base_level) {
            texture.mips.push_back({offset + slice_bytes * base_layer, slice_bytes, w, h, d, pitch_blocks,
                                    downgrade ? std::optional{mip_layout} : std::nullopt});
        }
        offset += slice_bytes * backing_depth * backing_layers;
    }
    constexpr auto address_limit = std::uint64_t{1} << 46;
    if (offset > address_limit - address) return std::nullopt;
    return texture;
}

std::optional<MetalGuestTextureFormat> DecodeMetalGuestFloatTextureFormat(std::uint32_t word1) noexcept {
    const auto raw_format = (word1 >> 20) & 63u;
    const auto raw_number = (word1 >> 26) & 15u;
    switch (raw_format) {
    case 1: return raw_number == 0 ? std::optional{Format::R8Unorm} : std::nullopt;
    case 2:
        if (raw_number == 0) return Format::R16Unorm;
        if (raw_number == 7) return Format::R16Float;
        return std::nullopt;
    case 3: return raw_number == 0 ? std::optional{Format::Rg8Unorm} : std::nullopt;
    case 4: return raw_number == 7 ? std::optional{Format::R32Float} : std::nullopt;
    case 5: return raw_number == 7 ? std::optional{Format::Rg16Float} : std::nullopt;
    case 6:
    case 7: return raw_number == 7 ? std::optional{Format::Rg11b10Float} : std::nullopt;
    case 9: return raw_number == 0 ? std::optional{Format::Rgb10a2Unorm} : std::nullopt;
    case 10:
        if (raw_number == 0) return Format::Rgba8Unorm;
        if (raw_number == 9) return Format::Rgba8Srgb;
        return std::nullopt;
    case 12:
        if (raw_number == 0) return Format::Rgba16Unorm;
        if (raw_number == 7) return Format::Rgba16Float;
        return std::nullopt;
    case 14: return raw_number == 7 ? std::optional{Format::Rgba32Float} : std::nullopt;
    case 35:
        if (raw_number == 0) return Format::Bc1Unorm;
        if (raw_number == 9) return Format::Bc1Srgb;
        return std::nullopt;
    case 37:
        if (raw_number == 0) return Format::Bc3Unorm;
        if (raw_number == 9) return Format::Bc3Srgb;
        return std::nullopt;
    case 38: return raw_number == 0 ? std::optional{Format::Bc4Unorm} : std::nullopt;
    case 39: return raw_number == 0 ? std::optional{Format::Bc5Unorm} : std::nullopt;
    case 40:
        if (raw_number == 0 || raw_number == 7) return Format::Bc6hUfloat;
        if (raw_number == 1) return Format::Bc6hSfloat;
        return std::nullopt;
    case 41:
        if (raw_number == 0) return Format::Bc7Unorm;
        if (raw_number == 9) return Format::Bc7Srgb;
        return std::nullopt;
    default:
        return std::nullopt;
    }
}

const MetalGuestTexture* DecodeMetalGuestTextureCached(
    std::span<const std::uint32_t, 8> words, Format format, Type type, bool* exceeds_resource_limits) {
    struct DecodeCacheEntry {
        std::array<std::uint32_t, 8> words{};
        Format format{};
        Type type{};
        bool valid = false;
        bool ok = false;
        bool oversized = false;
        MetalGuestTexture tex{};
    };
    static thread_local std::array<DecodeCacheEntry, 4096> s_cache{};
    std::uint32_t h = words[0] ^ (words[1] * 0x9e3779b1u) ^ (words[2] * 0x85ebca77u) ^
                      (words[3] * 0xc2b2ae3du) ^ (words[4] * 0x27d4eb2fu) ^
                      (words[5] * 0x165667b1u) ^ (words[6] * 0x9e3779b9u) ^
                      (static_cast<std::uint32_t>(format) << 16) ^
                      (static_cast<std::uint32_t>(type) << 24);
    h ^= h >> 16;
    h ^= h >> 11;
    auto& slot = s_cache[h & 4095u];
    if (!slot.valid || slot.format != format || slot.type != type ||
        std::memcmp(slot.words.data(), words.data(), sizeof(slot.words)) != 0) {
        slot.oversized = false;
        auto decoded = DecodeMetalGuestTextureUncached(words, format, type, slot.oversized);
        std::memcpy(slot.words.data(), words.data(), sizeof(slot.words));
        slot.format = format;
        slot.type = type;
        slot.valid = true;
        slot.ok = decoded.has_value();
        if (decoded) slot.tex = std::move(*decoded);
    }
    if (exceeds_resource_limits) *exceeds_resource_limits = slot.oversized;
    return slot.ok ? &slot.tex : nullptr;
}

std::optional<MetalGuestTexture> DecodeMetalGuestTexture(
    std::span<const std::uint32_t, 8> words, Format format, Type type) {
    const auto* cached = DecodeMetalGuestTextureCached(words, format, type);
    if (!cached) return std::nullopt;
    return *cached;
}

std::optional<MetalGuestSampler> DecodeMetalGuestSampler(
    std::span<const std::uint32_t, 4> words, bool depth_comparison, bool lowered_2d_addressing) {
    constexpr std::array<std::optional<MetalGuestClamp>, 8> address_modes{
        MetalGuestClamp::Repeat, MetalGuestClamp::MirrorRepeat, MetalGuestClamp::Edge,
        MetalGuestClamp::MirrorEdge, MetalGuestClamp::Border, std::nullopt, MetalGuestClamp::Border, std::nullopt,
    };
    const auto descriptor = words[0];
    const auto mip = (words[2] >> 26) & 3u;
    const auto max_aniso = (descriptor >> 9) & 7u;
    const auto min = (words[2] >> 22) & 3u;
    const auto mag = (words[2] >> 20) & 3u;
    const auto border = words[3] >> 30;
    const auto reduction = (descriptor >> 29) & 3u;
    const auto z = (words[2] >> 24) & 3u;
    const auto anisotropy = (min >= 2 || mag >= 2) ? (1u << max_aniso) : 1u;
    const auto address_mode = [&](unsigned mode) {
        if (lowered_2d_addressing && (mode == 5 || mode == 7)) {
            return std::optional{MetalGuestClamp::Border};
        }
        return address_modes[mode];
    };
    const auto s = address_mode(descriptor & 7u);
    const auto t = address_mode((descriptor >> 3) & 7u);
    const auto r = lowered_2d_addressing ? MetalGuestClamp::Edge : address_modes[(descriptor >> 6) & 7u];
    if (!s || !t || !r || mip > 2 || max_aniso > 4 || reduction == 3u) {
        return std::nullopt;
    }
    if (reduction) {
        const bool one_tap = !(min & 1u) && !(mag & 1u) && mip != 2 && z <= 1 && anisotropy == 1;
        // Metal ignores reductionMode if any of its three filters is non-linear.
        const bool native = (min & 1u) && (mag & 1u) && mip == 2 && (z == 0 || z == 2) &&
                            anisotropy == 1 && !depth_comparison;
        if (!one_tap && !native) return std::nullopt;
    }
    const auto modes = std::array{*s, *t, *r};
    if (border == 3 && std::ranges::find(modes, MetalGuestClamp::Border) != modes.end()) {
        return std::nullopt;
    }
    const auto min_lod = static_cast<float>(words[1] & 0xfffu) / 256.0f;
    const auto max_lod = static_cast<float>((words[1] >> 12) & 0xfffu) / 256.0f;
    const auto bias = static_cast<std::int32_t>((words[2] & 0x3fffu) ^ 0x2000u) - 0x2000;
    return MetalGuestSampler{
        .address = modes, .mip_filter = static_cast<MetalGuestMipFilter>(mip),
        .border = static_cast<MetalGuestBorder>(border == 3 ? 0 : border),
        .depth_compare = depth_comparison ? std::optional{static_cast<std::uint8_t>((descriptor >> 12) & 7u)}
                                          : std::nullopt,
        .min_lod = min_lod, .max_lod = std::max(min_lod, max_lod), .lod_bias = bias / 256.0f,
        .anisotropy = static_cast<std::uint8_t>(anisotropy),
        .min_linear = (min & 1u) != 0, .mag_linear = (mag & 1u) != 0,
        .reduction = static_cast<MetalGuestReduction>(reduction),
    };
}

} // namespace armgt
