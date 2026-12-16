#pragma once

#include "metal_direct_compute.h"

#include <array>
#include <cstring>

namespace volume_filter_test {

using namespace armgt;
using U = std::uint32_t;

// A synthetic two-point filter in a nine-load program. Average the first
// and last taps, with a zero border on the positive X face. A padded
// 4x4x4 dispatch extends past all three edges of the 13x11x9 image.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U, 19> table{};
    U branch{}, reload{}, first{}, wait{}, store{};

    explicit Fixture(bool reversed = false) {
        dispatch.shader_address = 0x32000;
        dispatch.user_data[0] = 0x100000;
        dispatch.workgroup_size = {4, 4, 4};
        dispatch.group_count = {4, 3, 3};
        dispatch.pgm_rsrc1 = 0x2c0088;
        dispatch.pgm_rsrc2 = 0x1384;
        for (U i : {0, 8}) {
            table[i] = i ? 0x5000 : 0x4000;
            table[i + 1] = ((reversed ? 7u : 6u) << 20) | (7u << 26);
            table[i + 2] = 12 | (10 << 14);
            table[i + 3] = (10u << 28) | (19u << 20) | (reversed ? 0x32eu : 0x3acu);
            table[i + 4] = 8 | (15 << 13);
        }
        table[16] = 12;
        table[17] = 10;
        table[18] = 8;
        auto& code = guest.code;
        const auto emit = [&](U word) { code.push_back(word); };
        const auto load = [&](U order, U dst, U offset) {
            emit(0xc0000100u | (order << 22) | (dst << 15) | offset);
        };
        const auto scalar = [&](U op, U dst, U a, U b) {
            emit(0x80000000u | (op << 23) | (dst << 16) | (b << 8) | a);
        };
        const auto binary = [&](U op, U dst, U a, U b) {
            emit((op << 25) | (dst << 17) | (b << 9) | a);
        };
        const auto outside = [&](U mask, U limit, U axis) {
            emit(0xd0000000u | (193u << 17) | mask);
            emit(limit | ((axis + 256) << 9));
        };
        emit(0xbe8003ffu | (107u << 16));
        emit(0);
        load(1, 6, 16);
        load(0, 5, 18);
        scalar(30, 2, 2, 130);
        scalar(30, 106, 3, 130);
        scalar(30, 3, 4, 130);
        binary(37, 1, 106, 1);
        binary(37, 2, 3, 2);
        binary(37, 0, 2, 0);
        emit(0xbf8c0000u);
        outside(2, 5, 2);
        outside(106, 7, 1);
        outside(4, 6, 0);
        scalar(17, 106, 106, 2);
        scalar(27, 106, 4, 106);
        emit(0xbe802400u | (106u << 16) | 106u);
        branch = code.size();
        emit(0xbf880000u);
        reload = code.size();
        load(4, 0, 0);
        binary(37, 30, 129, 0);
        emit(0x7e000200u | (31u << 17) | 257);
        emit(0x7e000200u | (32u << 17) | 258);
        emit(0xbf8c0000u);
        first = code.size();
        for (U tap = 0; tap < 9; ++tap) {
            emit(0xf0000700u);
            emit((2u << 16) | ((3 + 3 * tap) << 8) | (tap == 8 ? 30u : 0u));
        }
        wait = code.size();
        emit(0xbf8c0000u);
        for (U i = 0; i < 3; ++i) {
            binary(3, 3 + i, 256 + 27 + i, 3 + i);
            binary(8, 3 + i, 240, 3 + i);
        }
        store = code.size();
        emit(0xf0200700u);
        emit(3u << 8);
        code[branch] |= static_cast<U>(code.size()) - branch - 1;
        emit(0xbf810000u);
    }

    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address != dispatch.user_data[0] || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    }
};

} // namespace volume_filter_test
