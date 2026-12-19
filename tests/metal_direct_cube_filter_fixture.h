#pragma once
#include "metal_direct_cube_fixture.h"

#include <array>
#include <bit>
#include <cstring>

namespace armgt::cube_filter_test {
using U = std::uint32_t;
// Independent face-centre convolution. Use a distinct axis per face and a
// sequence of (R,G,B weight, LOD) taps, then normalize their weighted sum.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U, 197> primary{};
    std::array<U, 9> output{};
    U guard{}, skip{}, basis{}, shift{}, tap{}, count{}, sample{}, wait{}, edge{}, write{};
    void SkyTarget(U side = 64) {
        cube_test::Fixture cube;
        cube.SkyCopy(side);
        std::copy_n(cube.table.begin() + 8, 8, primary.begin() + 182);
        std::copy_n(cube.table.begin(), 8, output.begin());
        output[8] = 0;
        dispatch.group_count = {side / 16, side / 16, 6};
        primary[195] = 1;
        primary[196] = side / 2;
    }
    void SkySmallTarget() {
        SkyTarget();
        output[2] = 31u | (31u << 14);
        output[3] = 0xb0d0032eu;
        output[4] = 31u << 13;
        primary[195] = 0;
        primary[196] = 32;
    }
    void SmallTarget() {
        dispatch.group_count = {4, 4, 6};
        output[2] = 31u | (31u << 14);
        output[3] = 0xb0d003acu;
        output[4] = (31u << 13) | 2u;
        primary[195] = 0;
        primary[196] = 32;
    }
    Fixture() {
        cube_test::Fixture cube;
        std::copy_n(cube.table.begin() + 8, 8, primary.begin() + 182);
        std::copy_n(cube.table.begin(), 8, output.begin());
        output[8] = 1;
        dispatch = cube.dispatch;
        dispatch.pgm_rsrc1 = 0x2c0104;
        dispatch.pgm_rsrc2 = 0xb88;
        dispatch.user_data[2] = 0x92000;
        const auto fp = [](float x) { return std::bit_cast<U>(x); };
        for (U j = 0; j < 6; ++j) primary[3 * j + j / 2] = fp((j & 1) ? -1.0f : 1.0f);
        for (U j = 0; j < 32; ++j) {
            primary[54 + 4 * j] = fp(1.0f);
            primary[55 + 4 * j] = fp((j & 1) ? 0.5f : 1.0f);
            primary[56 + 4 * j] = fp((j & 1) ? 0.0f : 1.0f);
            primary[57 + 4 * j] = fp((j % 8) + 0.5f);
        }
        primary[190] = 0;
        primary[191] = 0xfff000u;
        primary[192] = (1u << 20) | (1u << 22) | (2u << 24) | (2u << 26);
        primary[194] = fp(1.0f / 32.0f);
        primary[195] = 1;
        primary[196] = 128;
        auto& code = guest.code;
        const auto emit = [&](U x) { code.push_back(x); };
        const auto scalar = [&](U op, U d, U a, U b) { emit(0x80000000u | (op << 23) | (d << 16) | (b << 8) | a); };
        const auto three = [&](U op, U d, U a, U b, U c) {
            emit(0xd0000000u | (op << 17) | d);
            emit(a | (b << 9) | (c << 18));
        };
        const auto two = [&](U op, U d, U a, U b) { emit((op << 25) | (d << 17) | (b << 9) | a); };
        const auto move = [&](U d, U a) { emit(0x7e000200u | (d << 17) | a); };
        const auto fetch = [&](U n, U d, U base, U x, bool imm = true) {
            emit(0xc0000000u | (n << 22) | (d << 15) | (base << 8) | (imm ? 256u : 0u) | x);
        };
        fetch(0, 7, 0, 196);
        fetch(3, 8, 0, 182);
        fetch(2, 16, 0, 190);
        scalar(30, 4, 4, 131);
        scalar(30, 5, 5, 131);
        three(349, 2, 4, 128, 256);
        three(349, 3, 5, 128, 257);
        two(20, 19, 258, 3);
        emit(0xbf8c0000u);
        guard = code.size();
        emit(0x7c000000u | (212u << 17) | (19u << 9) | 7u);
        skip = code.size();
        emit(0xbf880000u);
        basis = code.size();
        scalar(38, 29, 6, 140);
        fetch(1, 38, 0, 29, false);
        scalar(2, 29, 29, 136);
        fetch(0, 7, 0, 29, false);
        emit(0xbf8c0000u);
        move(9, 38);
        move(10, 39);
        move(11, 7);
        for (U j = 0; j < 3; ++j) move(6 + j, 128);
        emit(0xbe800300u | (36u << 16) | 128u);
        shift = code.size();
        scalar(30, 37, 36, 132);
        scalar(2, 37, 37, 255);
        tap = code.size();
        emit(54 * 4);
        fetch(2, 32, 0, 37, false);
        emit(0xbe800300u | (38u << 16) | 36u);
        scalar(2, 36, 36, 129);
        count = code.size();
        emit(0xbf040000u | (159u << 8) | 38u);
        emit(0xbf8c0000u);
        move(12, 255);
        emit(fp(1.5f));
        move(13, 255);
        emit(fp(1.5f));
        three(324, 14, 265, 266, 267);
        move(15, 35);
        sample = code.size();
        emit(0xf0000700u | (36u << 18));
        emit((4u << 21) | (2u << 16) | (16u << 8) | 12u);
        wait = code.size();
        emit(0xbf8c0000u);
        for (U j = 0; j < 3; ++j) three(321, 6 + j, 32 + j, 272 + j, 262 + j);
        edge = code.size();
        emit(0xbf850000u | ((shift - edge - 1) & 65535u));
        fetch(3, 20, 2, 0);
        fetch(0, 28, 2, 8);
        fetch(1, 30, 0, 194);
        emit(0xbf8c0000u);
        scalar(14, 23, 23, 255);
        emit(0x0fffffffu);
        scalar(16, 23, 23, 255);
        emit(0xd0000000u);
        scalar(39, 29, 24, 255);
        emit(13u << 16);
        scalar(38, 29, 29, 134);
        scalar(2, 29, 29, 133);
        scalar(14, 29, 29, 255);
        emit(8191);
        scalar(14, 24, 24, 255);
        emit(0xffffe000u);
        scalar(16, 24, 24, 29);
        scalar(38, 28, 28, 134);
        three(349, 4, 6, 128, 28);
        move(5, 31);
        for (U j = 0; j < 3; ++j) two(8, 6 + j, 30, 6 + j);
        write = code.size();
        emit(0xf0004700u | (9u << 18));
        emit((5u << 16) | (6u << 8) | 2u);
        code[skip] |= code.size() - skip - 1;
        emit(0xbf810000u);
        guest.hash = 12378;
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address == 0x90000 && bytes.size() == sizeof(primary))
            std::memcpy(bytes.data(), primary.data(), bytes.size());
        else if (address == 0x92000 && bytes.size() == sizeof(output))
            std::memcpy(bytes.data(), output.data(), bytes.size());
        else
            return false;
        return true;
    }
};
} // namespace armgt::cube_filter_test
