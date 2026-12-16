#pragma once
#include "../metal-backend/src/metal_direct_compute.h"

#include <array>
#include <cstring>

namespace armgt::cube_test {
using U = std::uint32_t;
// Independent synthetic cube-to-array program. Decode both descriptors
// once, retain all bounds and face indices, and reuse four clamp values.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U, 22> table{};
    U load = 0, compare = 0, branch = 0, wait = 0, store = 0, clamp = 0, restore = 0;
    void SkyCopy(U side = 64) {
        dispatch.group_count = {side / 16, side / 16, 6};
        const U last = side - 1;
        for (U j : {0u, 8u}) {
            table[j + 1] = 0x1c700000u;
            table[j + 2] = last | (last << 14);
            table[j + 3] = side == 128 ? 0xb2d7032eu : 0xb2d6032eu;
            table[j + 4] = last << 13;
            table[j + 5] = 5u << 13;
        }
        table[16] = table[17] = table[18] = table[19] = 0;
        table[20] = table[21] = side;
    }
    Fixture() {
        dispatch.shader_address = 0x20000;
        dispatch.pgm_rsrc1 = 0x2c00c2;
        dispatch.pgm_rsrc2 = 0xb84;
        dispatch.workgroup_size = {8, 8, 1};
        dispatch.group_count = {16, 16, 6};
        dispatch.user_data[0] = 0x90000;
        for (U j = 0; j < 2; ++j) {
            auto* d = table.data() + j * 8;
            d[0] = j == 0 ? 0x10000 : 0x20000;
            d[1] = 0x1c600000;
            d[2] = 255 | (255 << 14);
            d[3] = 0xb2d803ac;
            d[4] = (255 << 13) | (j == 0 ? 2 : 0);
            d[5] = (j == 0 ? 17 : 5) << 13;
        }
        table[16] = 1;
        table[20] = table[21] = 256;
        auto& code = guest.code;
        const auto emit = [&](U x) { code.push_back(x); };
        const auto scalar = [&](U op, U d, U a, U b) { emit(0x80000000u | (op << 23) | (d << 16) | (b << 8) | a); };
        const auto three = [&](U op, U d, U a, U b, U c) {
            emit(0xd0000000u | (op << 17) | d);
            emit(a | (b << 9) | (c << 18));
        };
        const auto move = [&](U d, U a) { emit(0x7e000200u | (d << 17) | a); };
        const auto fetch = [&](U n, U d, U x) { emit(0xc0000100u | (n << 22) | (d << 15) | x); };
        fetch(4, 16, 0);
        fetch(2, 8, 16);
        fetch(1, 12, 20);
        emit(0xbf8c0000u);
        for (U i : {16u, 24u}) {
            scalar(14, i + 3, i + 3, 255);
            emit(0x0fffffffu);
            scalar(16, i + 3, i + 3, 255);
            emit(0xd0000000u);
            scalar(39, 5, i + 4, 255);
            emit(13u << 16);
            scalar(38, 5, 5, 134);
            scalar(2, 5, 5, 133);
            scalar(14, 5, 5, 255);
            emit(8191u);
            scalar(14, i + 4, i + 4, 255);
            emit(0xffffe000u);
            scalar(16, i + 4, i + 4, 5);
        }
        for (U k : {8u, 10u}) {
            scalar(38, k, k, 134);
            scalar(2, k, k, 4);
        }
        for (U k = 0; k < 2; ++k) {
            scalar(32, 12 + k, 12 + k, 9);
            scalar(30, 2 + k, 2 + k, 132);
            three(349, 2 + k, 2 + k, 128, 256 + k);
        }
        // Component-wise ceiling is 2.0, 4.0, 1.0, 1.0.
        const U limits[4] = {0x40000000u, 0x40800000u, 0x3f800000u, 0x3f800000u};
        for (U k = 0; k < 4; ++k) {
            emit(0xbe8003ffu | ((2 + k) << 16));
            emit(limits[k]);
        }
        for (U q = 0; q < 4; ++q) {
            for (U k = 0; k < 2; ++k) {
                if (q & (1u << k))
                    three(349, 4 + k, 136, 128, 258 + k);
                else
                    move(4 + k, 258 + k);
            }
            compare = code.size();
            three(196, 14, 12, 260, 0);
            emit(0x7c000000u | (196u << 17) | (5u << 9) | 13u);
            scalar(15, 14, 14, 106);
            emit(0xbe86240eu);
            branch = code.size();
            emit(0xbf880000u);
            move(6, 10);
            move(7, 11);
            load = code.size();
            emit(0xf0044f00u);
            emit((6u << 16) | (8u << 8) | 4u);
            wait = code.size();
            emit(0xbf8c0000u);
            clamp = code.size();
            for (U k = 0; k < 4; ++k) three(343, 8 + k, 2 + k, 264 + k, 128);
            move(6, 8);
            move(7, 9);
            store = code.size();
            emit(0xf0244f00u);
            emit((4u << 16) | (8u << 8) | 4u);
            code[branch] |= code.size() - branch - 1;
            if (q < 3) {
                restore = code.size();
                emit(0xbefe0406u);
            }
        }
        emit(0xbf810000u);
        guest.hash = 12377;
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address != 0x90000 || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    }
};
} // namespace armgt::cube_test
