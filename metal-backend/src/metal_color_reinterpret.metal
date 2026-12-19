#ifndef ARMGT_METAL_COLOR_REINTERPRET
#define ARMGT_METAL_COLOR_REINTERPRET

namespace armgt {

enum ColorReinterpretTiling : unsigned { ReinterpretLinear, ReinterpretThin1D, ReinterpretThin2D };

struct ColorReinterpretLayout {
    unsigned pitch;
    unsigned tiling;
    unsigned bank_xor;
};

struct ColorReinterpretRange {
    unsigned begin;
    unsigned end;
};

struct ColorReinterpretOverlay {
    ColorReinterpretLayout layout;
    unsigned row_bytes;
    unsigned source_begin;
    unsigned target_begin;
    unsigned overlap_bytes;
    unsigned first_range;
    unsigned range_count;
};

struct ColorReinterpretDetile {
    ColorReinterpretLayout layout;
    unsigned row_words;
    unsigned repack;
    unsigned rgba16;
};

} // namespace armgt

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;

template <uint Bytes>
static uint guest_texel_offset(uint2 xy, armgt::ColorReinterpretLayout layout) {
    const uint x = xy.x, y = xy.y;
    if (layout.tiling == armgt::ReinterpretLinear) return (y * layout.pitch + x) * Bytes;

    const uint morton = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) |
                        ((y & 2u) << 2) | ((x & 4u) << 2) | ((y & 4u) << 3);
    if (layout.tiling == armgt::ReinterpretThin1D) {
        const uint tile = (y / 8) * (layout.pitch / 8) + x / 8;
        return (tile * 64 + morton) * Bytes;
    }

    // Liverpool Thin2D distributes two 16-bit microtile rows per bank.
    constexpr uint bank_height = Bytes >= 4 ? 1 : 4 / Bytes;
    const uint macro = (y / (64 * bank_height)) * (layout.pitch / 128) + x / 128;
    const uint row = (y / 8) % bank_height;
    const uint offset = ((macro * bank_height + row) * 64 + morton) * Bytes;
    const uint px = x >> 3, py = y >> 3;
    const uint pipe = ((px ^ py ^ (px >> 1)) & 1u) | ((px ^ py) & 6u);
    const uint bx = x >> 6, by = (y / bank_height) >> 3;
    const uint bank = ((bx ^ (by >> 3)) & 1u) |
                      ((((bx >> 1) ^ (by >> 2) ^ (by >> 3)) & 1u) << 1) |
                      ((((bx >> 2) ^ (by >> 1)) & 1u) << 2) |
                      ((((bx >> 3) ^ by) & 1u) << 3);
    return (offset & 255u) | (pipe << 8) | ((bank ^ layout.bank_xor) << 11) | ((offset >> 8) << 15);
}

static bool owns_byte(const device armgt::ColorReinterpretRange* ranges, uint count, uint byte) {
    uint first = 0;
    uint last = count;
    while (first < last) {
        const uint mid = first + (last - first) / 2;
        const auto range = ranges[mid];
        if (byte < range.begin) last = mid;
        else if (byte >= range.end) first = mid + 1;
        else return true;
    }
    return false;
}

kernel void armgt_color_reinterpret_overlay(
    const device uchar* linear [[buffer(0)]],
    device uchar* guest [[buffer(1)]],
    const device armgt::ColorReinterpretRange* ranges [[buffer(2)]],
    constant armgt::ColorReinterpretOverlay& params [[buffer(3)]],
    uint2 xy [[thread_position_in_grid]]) {
    const uint source_offset = guest_texel_offset<2>(xy, params.layout);
    const uint linear_offset = xy.y * params.row_bytes + 2 * xy.x;
    for (uint lane = 0; lane < 2; ++lane) {
        const uint relative = source_offset + lane - params.source_begin;
        if (relative >= params.overlap_bytes) continue;
        const uint target = params.target_begin + relative;
        if (owns_byte(ranges + params.first_range, params.range_count, target)) {
            guest[target] = linear[linear_offset + lane];
        }
    }
}

kernel void armgt_color_reinterpret_detile(
    const device uint* guest [[buffer(0)]],
    device uint* linear [[buffer(1)]],
    constant armgt::ColorReinterpretDetile& params [[buffer(2)]],
    uint2 xy [[thread_position_in_grid]]) {
    if (params.rgba16) {
        // Preserve the four half bit patterns, including signed zeros and NaNs.
        const uint source = guest_texel_offset<8>(xy, params.layout) / 4;
        const uint dst = xy.y * params.row_words + 2 * xy.x;
        linear[dst] = guest[source];
        linear[dst + 1] = guest[source + 1];
        return;
    }
    uint packed = guest[guest_texel_offset<4>(xy, params.layout) / 4];
    if (params.repack) {
        packed = (packed >> 21) | (((packed >> 10) & 0x7ffu) << 11) | ((packed & 0x3ffu) << 22);
    }
    linear[xy.y * params.row_words + xy.x] = packed;
}

#endif
#endif
