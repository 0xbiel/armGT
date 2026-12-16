#pragma once

#include "metal_direct_compute.h"

#include <array>
#include <cstring>

namespace depth_test {
using namespace armgt;
using U = std::uint32_t;

// Two 8x8 groups on each axis, clipped to signed inclusive maxima from
// the descriptor table. Store the reciprocal of the corresponding depth.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    std::array<U, 20> table{
        0x10000, 0x1c400000, 31u | (31u << 14), 0x90000004, 0, 0, 0, 0,
        0x20000, 0x1c200000, 14u | (12u << 14), 0x90e00004, 0, 0, 0, 0,
        14, 12, 0, 0};
    MetalGuestShader guest{{
        0x8f068302u, 0x8f078303u, 0xc08a0110u, // shift group IDs, load bounds and mip
        0x4a000006u, 0xd2ba0001u, 7u | (128u << 9) | (257u << 18), 0xbf8c0000u,
        0xd1020008u, 21u | (257u << 9), 0x7d020014u, // signed comparisons against global XY
        0x8d8a086au, 0xbe8c240au, // narrow EXEC to in-bounds lanes
        0xc0c20100u, 0xc0c60108u, 0xbf8c0000u, // load images
        0xf0000100u, 0x10300u, 0x7e040216u, 0xbf8c0000u, 0x7e065503u,
        0xf0240100u, 0x30300u, 0xbf810000u}, 151};

    Fixture() {
        dispatch.shader_address = 0x10000;
        dispatch.user_data = {0x80000, 0};
        dispatch.pgm_rsrc1 = 0x2c0042;
        dispatch.pgm_rsrc2 = 0x984;
        dispatch.workgroup_size = {8, 8, 1};
        dispatch.group_count = {2, 2, 1};
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address != dispatch.user_data[0] || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    }
};
} // namespace depth_test
