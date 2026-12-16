#pragma once
#include "metal_direct_cube_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace armgt::cube_convolve_test {
using U = std::uint32_t;
// Independent program for an axis-aligned cube average. Pick one signed axis
// per face and alternate the two offsets in each float4 from the buffer.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U, 12> table{};
    std::array<U, 44> params{};
    U bounds{}, arm{}, layer{}, broadcast{}, count{}, guard{}, branch{}, index{}, tap{}, mad{}, sample{},
        wait{},
        step{}, back{}, write{};
    static U fp(float x) { return std::bit_cast<U>(x); }
    Fixture() {
        cube_test::Fixture cube;
        cube.SkyCopy();
        std::copy_n(cube.table.begin(), 8, table.begin());
        table[3] = 0xb2d1032eu;
        table[8] = 0x92000;
        table[9] = 16u << 16;
        table[10] = sizeof(params) / 16;
        params[0] = params[1] = 64;
        params[4] = fp(0);
        params[5] = fp(0);
        params[43] = fp(16);
        auto& d = dispatch;
        d.shader_address = 0x30000;
        d.pgm_rsrc1 = 0x2c00c5;
        d.pgm_rsrc2 = 0xb9c;
        d.workgroup_size = {8, 8, 1};
        d.group_count = {8, 8, 6};
        std::copy_n(cube.table.begin() + 8, 8, d.user_data.begin());
        d.user_data[3] = 0xb2d1032eu;
        d.user_data[8] = 2u | (2u << 3) | (2u << 6);
        d.user_data[9] = 0xfff000u;
        d.user_data[10] = (1u << 20) | (1u << 22) | (2u << 24) | (1u << 26);
        d.user_data[12] = 0x90000;
        auto& code = guest.code;
        const auto emit = [&](U x) { code.push_back(x); };
        const auto scalar = [&](U op, U dst, U a, U b) {
            emit(0x80000000u | (op << 23) | (dst << 16) | (b << 8) | a);
        };
        const auto three = [&](U op, U dst, U a, U b, U c) {
            emit(0xd0000000u | (op << 17) | dst);
            emit(a | (b << 9) | (c << 18));
        };
        const auto two = [&](U op, U dst, U a, U b) { emit((op << 25) | (dst << 17) | (b << 9) | a); };
        const auto one = [&](U op, U dst, U a) { emit(0x7e000000u | (dst << 17) | (op << 9) | a); };
        const auto fetch = [&](U op, U dst, U base, U x, bool imm = true) {
            emit(0xc0000000u | (op << 22) | (dst << 15) | (base << 8) | (imm ? 256u : 0u) | x);
        };
        const auto mark = [&] { return static_cast<U>(code.size()); };
        const auto fence = [&] { emit(0xbf8c0000u); };
        fetch(2, 20, 12, 8);
        fence();
        fetch(9, 24, 20, 0);
        fetch(9, 26, 20, 4);
        fetch(8, 17, 20, 43);
        scalar(30, 14, 14, 131);
        scalar(30, 15, 15, 131);
        three(349, 2, 14, 128, 256);
        three(349, 3, 15, 128, 257);
        fence();
        bounds = mark();
        three(195, 28, 24, 258, 0);
        three(195, 106, 25, 259, 0);
        scalar(27, 106, 28, 106);
        arm = mark();
        emit(0xbe800000u | (30u << 16) | (36u << 8) | 106u);
        const auto skip = mark();
        emit(0xbf880000u);
        one(5, 4, 16);
        layer = mark();
        two(3, 4, 26, 4);
        one(8, 4, 260);
        broadcast = mark();
        one(2, 19, 260);
        one(1, 5, 242);
        one(1, 6, 128);
        one(1, 7, 128);
        emit(0xbf010000u | (19u << 8) | 128u);
        const auto choose = mark();
        emit(0xbf840000u);
        for (U j = 1; j < 6; ++j) {
            emit(0xbf000000u | (19u << 8) | (128u + j));
            scalar(11, 28, 126, 128);
            for (U k = 0; k < 3; ++k)
                three(256, 5 + k, 261 + k, j / 2 == k ? 242 + (j & 1) : 128, 28);
        }
        code[choose] |= mark() - choose - 1;
        count = mark();
        one(7, 8, 17);
        for (U k = 0; k < 4; ++k) one(1, 18 + k, 128);
        emit(0xbe800300u | (18u << 16) | 128u);
        guard = mark();
        emit(0x7c000000u | (193u << 17) | (8u << 9) | 18u);
        branch = mark();
        emit(0xbf860000u);
        index = mark();
        scalar(32, 19, 18, 129);
        scalar(38, 19, 19, 144);
        scalar(2, 19, 19, 160);
        tap = mark();
        fetch(10, 28, 20, 19, false);
        mad = mark();
        three(321, 10, 242, 242, 240);
        three(321, 11, 243, 242, 240);
        code.back() |= 2u << 29;
        three(324, 12, 261, 262, 263);
        one(1, 13, 27);
        scalar(14, 19, 18, 129);
        emit(0xbf060000u | (128u << 8) | 19u);
        fence();
        scalar(10, 19, 28, 30);
        scalar(10, 29, 29, 31);
        two(3, 10, 19, 10);
        two(3, 11, 29, 11);
        sample = mark();
        emit(0xf0000f00u | (36u << 18));
        emit((2u << 21) | (14u << 8) | 10u);
        step = mark();
        scalar(2, 18, 18, 129);
        wait = mark();
        fence();
        for (U k = 0; k < 4; ++k) two(3, 18 + k, 270 + k, 18 + k);
        back = mark();
        emit(0xbf820000u | ((guard - back - 1) & 65535u));
        code[branch] |= mark() - branch - 1;
        fetch(3, 0, 12, 0);
        one(6, 22, 264);
        one(42, 22, 278);
        fence();
        scalar(14, 3, 3, 255);
        emit(0x0fffffffu);
        // Preserve the operand order recognized by the reference renderer
        // for the cube-to-array view conversion in armGT Compare.
        scalar(16, 3, 255, 3);
        emit(0xd0000000u);
        scalar(39, 19, 4, 255);
        emit(13u << 16);
        scalar(38, 19, 19, 134);
        scalar(2, 19, 19, 133);
        scalar(14, 19, 19, 255);
        emit(8191);
        scalar(14, 4, 4, 255);
        emit(0xffffe000u);
        scalar(16, 4, 19, 4);
        for (U k = 0; k < 4; ++k) two(8, 18 + k, 278, 18 + k);
        write = mark();
        emit(0xf0004f00u | (8u << 18));
        emit((18u << 8) | 2u);
        code[skip] |= mark() - skip - 1;
        emit(0xbf810000u);
        guest.hash = 0xfdeb;
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address == 0x90000 && bytes.size() == sizeof(table))
            std::memcpy(bytes.data(), table.data(), bytes.size());
        else if (address == 0x92000 && bytes.size() == sizeof(params))
            std::memcpy(bytes.data(), params.data(), bytes.size());
        else
            return false;
        return true;
    }
};
} // namespace armgt::cube_convolve_test
