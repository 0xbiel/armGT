#pragma once
#include "metal_direct_compute.h"

#include <array>
#include <cstring>

namespace record_test {
using namespace armgt;
using U = std::uint32_t;

// Two independent SMRD tables. The auxiliary descriptor starts at an
// unaligned word index and must be fetched through its own pointer.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    std::array<U, 8> table{0x40000, 12u << 16, 64, 0, 0x60000, 20u << 16, 64, 0};
    std::array<U, 25> aux{};
    MetalGuestShader guest{};
    bool readable = true;

    Fixture() {
        dispatch.shader_address = 0x32000;
        dispatch.pgm_rsrc1 = 0x2c0041;
        dispatch.pgm_rsrc2 = 0x88;
        dispatch.workgroup_size = {64, 1, 1};
        dispatch.group_count = {1, 1, 1};
        dispatch.user_data = {0x80000, 0, 0x90000, 0};
        aux[21] = 0x50000;
        aux[22] = 8u << 16;
        aux[23] = 64;
        // Load s4:11 via s2 and s12:15 via s0. Fetch two uint2s, store
        // xyzw under CMPX_GT_U32(s6,v0), then restore EXEC and store z.
        guest.code = {
            0xc0c20300, 0xc0860115, 0xbf8c0000,
            0xe0342004, 0x80010100, 0xe0342000, 0x80030300, 0xbf8c0000,
            0xbe90047e, 0x7da80006, 0xe0782000, 0x80020100,
            0xbefe0410, 0xe0702010, 0x80020300, 0xbf810000};
        guest.hash = 75;
    }

    bool Read(std::uint64_t address, std::span<std::byte> out) const {
        if (address == 0x90000 && out.size() == sizeof(table)) {
            std::memcpy(out.data(), table.data(), out.size());
            return true;
        }
        if (!readable || address != 0x80000 || out.size() != sizeof(aux)) return false;
        std::memcpy(out.data(), aux.data(), out.size());
        return true;
    }
};
} // namespace record_test
