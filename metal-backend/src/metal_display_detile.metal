// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef ARMGT_METAL_DISPLAY_DETILE
#define ARMGT_METAL_DISPLAY_DETILE

namespace armgt {

enum : unsigned { kDisplayTileWidth = 128, kDisplayTileHeight = 64 };

// Display2DThin, 32bpp, one sample, base slice, as used by shadGT's VideoOut.
inline unsigned DisplayTiledWordOffset(unsigned x, unsigned y, unsigned pitch) {
    const unsigned pixel = (x & 3u) | ((y & 1u) << 2) | ((x & 4u) << 1) | ((y & 6u) << 3);
    const unsigned px = x >> 3;
    const unsigned py = y >> 3;
    const unsigned pipe = ((px ^ py ^ (px >> 1)) & 1u) | ((px ^ py) & 6u);
    const unsigned bx = x >> 6;
    const unsigned by = y >> 3;
    const unsigned bank = ((bx ^ (by >> 3)) & 1u) |
                          ((((bx >> 1) ^ (by >> 2) ^ (by >> 3)) & 1u) << 1) |
                          ((((bx >> 2) ^ (by >> 1)) & 1u) << 2) |
                          ((((bx >> 3) ^ by) & 1u) << 3);
    const unsigned tile = (y / kDisplayTileHeight) * (pitch / kDisplayTileWidth) +
                          x / kDisplayTileWidth;
    return pixel | (pipe << 6) | (bank << 9) | (tile << 13);
}

inline unsigned DisplayRgbaWord(unsigned pixel, bool bgra) {
    return bgra ? (pixel & 0xff00ff00u) | ((pixel & 255u) << 16) | ((pixel >> 16) & 255u) :
                  pixel;
}

struct DisplayDetileParams {
    unsigned width;
    unsigned height;
    unsigned pitch;
    unsigned bgra;
};

struct Thin2DColorRetileParams {
    unsigned width;
    unsigned height;
    unsigned pitch;
    unsigned texel_bytes;
    unsigned linear_row_bytes;
};

} // namespace armgt

#ifdef __METAL_VERSION__
#include <metal_stdlib>

kernel void armgt_retile_thin2d_color(
    const device uint* linear [[buffer(0)]],
    device uint* tiled [[buffer(1)]],
    constant armgt::Thin2DColorRetileParams& params [[buffer(2)]],
    metal::uint2 xy [[thread_position_in_grid]]) {
    const uint x = xy.x, y = xy.y;
    if (x >= params.width || y >= params.height) return;
    const uint morton = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) |
                        ((y & 2u) << 2) | ((x & 4u) << 2) | ((y & 4u) << 3);
    constexpr uint macro_pixels = armgt::kDisplayTileWidth * armgt::kDisplayTileHeight;
    const uint address = armgt::DisplayTiledWordOffset(x, y, params.pitch);
    const uint macro_tile = address / macro_pixels;
    const uint pipe_bank = (address % macro_pixels) >> 6;
    const uint compact = (macro_tile * 64 + morton) * params.texel_bytes;
    const uint tiled_word = ((compact & 255) | (pipe_bank << 8) | ((compact >> 8) << 15)) / 4;
    const uint linear_word = (y * params.linear_row_bytes + x * params.texel_bytes) / 4;
    for (uint i = 0; i < params.texel_bytes / 4; ++i) tiled[tiled_word + i] = linear[linear_word + i];
}

kernel void armgt_display_detile(
    const device uint* tiled [[buffer(0)]],
    constant armgt::DisplayDetileParams& params [[buffer(1)]],
    metal::texture2d<float, metal::access::write> output [[texture(0)]],
    metal::uint2 coordinate [[thread_position_in_grid]]) {
    if (coordinate.x >= params.width || coordinate.y >= params.height) {
        return;
    }

    const uint tiled_word = tiled[armgt::DisplayTiledWordOffset(coordinate.x, coordinate.y, params.pitch)];
    if (params.bgra == 2u) {
        const auto rgba = metal::float4(
            float((tiled_word >> 20) & 0x3ffu) * (1.0f / 1023.0f),
            float((tiled_word >> 10) & 0x3ffu) * (1.0f / 1023.0f),
            float(tiled_word & 0x3ffu) * (1.0f / 1023.0f),
            float(tiled_word >> 30) * (1.0f / 3.0f));
        output.write(rgba, coordinate);
        return;
    }
    const uint raw = armgt::DisplayRgbaWord(tiled_word, params.bgra != 0);
    const auto bytes = metal::float4(raw & 255u, (raw >> 8) & 255u, (raw >> 16) & 255u,
                                    raw >> 24);
    output.write(bytes * (1.0f / 255.0f), coordinate);
}
// Tile mode 14, RGBA8, two stored fragments. Its macro tile has the same
// pipe and bank selection as Display2DThin, with Morton-ordered microtiles.
kernel void armgt_store_msaa_rgba8(
    metal::texture2d_ms<float, metal::access::read> source [[texture(0)]],
    device uint* tiled [[buffer(0)]],
    constant armgt::DisplayDetileParams& params [[buffer(1)]],
    metal::uint2 coord [[thread_position_in_grid]]) {
    const uint x = coord.x, y = coord.y;
    if (x >= params.width || y >= params.height) return;
    const uint display = armgt::DisplayTiledWordOffset(x, y, params.pitch);
    const uint morton = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) |
                        ((y & 2u) << 2) | ((x & 4u) << 2) | ((y & 4u) << 3);
    constexpr uint macro_pixels = armgt::kDisplayTileWidth * armgt::kDisplayTileHeight;
    const uint macro_base = (display / macro_pixels) * (2u * macro_pixels);
    const uint pipe_bank = (display % macro_pixels) & ~63u;
    const uint first = macro_base | pipe_bank | morton;
    for (uint sample = 0; sample < 2; ++sample) {
        const uint rgba = metal::pack_float_to_unorm4x8(source.read(coord, sample));
        tiled[first + sample * macro_pixels] = armgt::DisplayRgbaWord(rgba, params.bgra != 0u);
    }
}

// Liverpool tile mode 1 with two interleaved Z or stencil samples and 128-byte splits.
inline uint depth_msaa_offset(metal::uint2 xy, uint width, uint height, uint sample, uint bytes) {
    const uint x = xy.x, y = xy.y;
    const uint pixel = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) |
                       ((y & 2u) << 2) | ((x & 4u) << 2) | ((y & 4u) << 3);
    const uint element = (pixel * 2 + sample) * bytes;
    const uint split = element / 128;
    const uint macro = (y / 128) * (width / 128) + x / 128;
    const uint macros_per_slice = (width / 128) * (height / 128);
    const uint offset = ((split * macros_per_slice + macro) * 2 + ((y / 8) & 1)) * 128 + element % 128;
    const uint px = x >> 3, py = y >> 3;
    const uint pipe = ((px ^ py ^ (px >> 1)) & 1u) | ((px ^ py) & 6u);
    const uint bx = x >> 6, by = y >> 4;
    const uint bank = (((bx ^ (by >> 3)) & 1u) |
                       ((((bx >> 1) ^ (by >> 2) ^ (by >> 3)) & 1u) << 1) |
                       ((((bx >> 2) ^ (by >> 1)) & 1u) << 2) |
                       ((((bx >> 3) ^ by) & 1u) << 3)) ^ ((9 * split) & 15);
    return (offset & 255u) | (pipe << 8) | (bank << 11) | ((offset >> 8) << 15);
}

kernel void armgt_store_msaa_depth(
    metal::depth2d_ms<float, metal::access::read> source [[texture(0)]],
    device float* tiled [[buffer(0)]],
    constant armgt::DisplayDetileParams& params [[buffer(1)]],
    metal::uint2 coord [[thread_position_in_grid]]) {
    if (coord.x >= params.width || coord.y >= params.height) return;
    for (uint sample = 0; sample < 2; ++sample) {
        const uint offset = depth_msaa_offset(coord, params.width, params.height, sample, 4);
        tiled[offset / 4] = source.read(coord, sample);
    }
}

kernel void armgt_store_msaa_stencil(
    metal::texture2d_ms<uint, metal::access::read> source [[texture(0)]],
    device uchar* tiled [[buffer(0)]],
    constant armgt::DisplayDetileParams& params [[buffer(1)]],
    metal::uint2 coord [[thread_position_in_grid]]) {
    if (coord.x >= params.width || coord.y >= params.height) return;
    for (uint sample = 0; sample < 2; ++sample) {
        const uint offset = depth_msaa_offset(coord, params.width, params.height, sample, 1);
        tiled[offset] = uchar(source.read(coord, sample).x);
    }
}

struct StencilSample {
    uint value [[stencil]];
};

fragment StencilSample armgt_load_msaa_stencil(
    metal::float4 position [[position]], uint sample [[sample_id]],
    const device uchar* tiled [[buffer(0)]],
    constant armgt::DisplayDetileParams& params [[buffer(1)]]) {
    const uint offset = depth_msaa_offset(metal::uint2(position.xy), params.width, params.height, sample, 1);
    return {tiled[offset]};
}
#endif

#endif
