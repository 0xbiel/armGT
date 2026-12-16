#pragma once
#include "metal_direct_compute.h"

#include <array>
#include <bit>
#include <cstring>

namespace tail_test {
using namespace armgt;
using U = std::uint32_t;

// Hand-assembled synthetic six-level box filter. Each lane handles four
// pixels in a quadrant. The first 64 lanes finish the remaining levels.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    std::array<U, 56> table{};
    MetalGuestShader guest{};
    U sampler{}, scale{}, barrier{}, jump{}, load{}, store{}, size{}, component{}, blend{};
    Fixture() {
        dispatch.shader_address = 0x40000;
        dispatch.pgm_rsrc1 = 0x2c0106;
        dispatch.pgm_rsrc2 = 0x41004;
        dispatch.workgroup_size = {8, 8, 4};
        dispatch.user_data = {0x80000, 0};
        for (U j = 0; j < 7; ++j) {
            U dim = j == 6 ? 64 : 32u >> j;
            table[8 * j] = 0x10000 + j * 0x1000;
            table[8 * j + 1] = 0x1c600000;
            table[8 * j + 2] = (dim - 1) | ((dim - 1) << 14);
            table[8 * j + 3] = 0x90d003ac;
        }
        auto& code = guest.code;
        const auto emit = [&](U w) { code.push_back(w); };
        const auto constant = [&](U s, U n) {
            emit(0xbe8003ffu | (s << 16));
            emit(n);
        };
        const auto mad = [&](U dst, U a, U b, U c) {
            emit(0xd2860000u | dst);
            emit(a | (b << 9) | (c << 18));
        };
        const auto binary = [&](U op, U dst, U a, U b) { emit((op << 25) | (dst << 17) | (b << 9) | a); };
        const auto image = [&](U slot, U src, U xy) {
            emit(0xf0200f00u);
            emit((slot << 14) | (src << 8) | xy);
        };
        constexpr U wait = 0xbf8c0000u;
        const auto reduce = [&] {
            for (U k : {16u, 20u, 24u})
                for (U c = 0; c < 4; ++c) {
                    if (k == 16 && c == 0) blend = code.size();
                    binary(3, 12 + c, 256 + 12 + c, k + c);
                }
            for (U c = 0; c < 4; ++c) binary(8, 12 + c, 4, 12 + c);
        };
        const auto publish = [&] {
            emit(0xd9380100u);
            emit((14 << 16) | (12 << 8) | 9);
            emit(wait);
        };
        constant(124, 65536);
        scale = code.size() + 1;
        constant(4, std::bit_cast<U>(0.25f));
        sampler = code.size() + 1;
        constant(32, 0x8036);
        constant(33, 0xfff000);
        constant(34, 0x2500000);
        constant(35, 0);
        emit(wait);
        emit(0xc0c00130u | (8 << 15));  // source
        emit(0xc1000100u | (16 << 15)); // 32 and 16
        binary(27, 3, 129, 2);
        binary(22, 4, 129, 2);
        mad(3, 136, 259, 256);
        mad(4, 136, 260, 257);
        mad(5, 136, 257, 256);
        emit(wait);
        for (U j = 0; j < 4; ++j) {
            mad(6, 132, 259, 129 + (j & 1) * 2);
            mad(7, 132, 260, 129 + (j >> 1) * 2);
            emit(0x7e0c0d06u); // float(v6)
            emit(0x7e0e0d07u); // float(v7)
            emit(0xf09c0f00u);
            emit((8u << 21) | (2u << 16) | ((12 + j * 4) << 8) | 6);
            mad(6, 130, 259, 128 + (j & 1));
            mad(7, 130, 260, 128 + (j >> 1));
            emit(wait);
            store = code.size();
            image(16, 12 + j * 4, 6);
        }
        reduce();
        image(24, 12, 3);
        mad(9, 144, 260, 259);
        binary(26, 9, 132, 9);
        publish();
        barrier = code.size();
        emit(0xbf8a0000u);
        std::array<U, 2> end{};
        for (U j = 0; j < 4; ++j) {
            const U shift = 3 - j, dim = 1u << shift;
            const auto opcode = j == 0 ? 210u : j == 3 ? 212u : 196u;
            size = code.size();
            emit(0x7c000000u | (opcode << 17) | ((j == 0 ? 2u : 5u) << 9) | (j == 0 ? 128u : 128u + dim * dim));
            if (j == 1 || j == 2) emit(0xbeea246au);
            jump = code.size();
            emit(0xbf880000u);
            if (j == 0 || j == 3) end[j == 3] = jump;
            emit(0xc0c00100u | (16 << 15) | (16 + j * 8));
            binary(27, 6, 127 + dim, 5);
            binary(22, 7, 128 + shift, 5);
            mad(9, 128 + 2 * dim, 263, 262);
            binary(26, 9, 133, 9);
            for (U k = 0; k < 4; ++k) {
                U off = (k >> 1) * dim * 4 + (k & 1) * 2;
                load = code.size();
                emit(0xd9dc0000u | ((off + 1) << 8) | off);
                emit(((12 + k * 4) << 24) | 9u);
            }
            emit(wait);
            reduce();
            component = code.size() + 1;
            image(16, 12, 6);
            if (j < 3) {
                binary(26, 9, 132, 5);
                publish();
                if (j) {
                    code[jump] |= code.size() - jump - 1;
                    emit(0xbefe046au);
                }
                emit(0xbf8a0000u);
            }
        }
        for (U pc : end) code[pc] |= code.size() - pc - 1;
        emit(0xbf810000u);
        guest.hash = 12345;
    }
    void ReversePackedLayout() {
        for (U j = 0; j < 7; ++j) {
            table[8 * j + 1] = 0x1c700000;
            table[8 * j + 3] = 0x90d0032e;
        }
    }
    void SharedRg16Layout() {
        for (U j = 0; j < 7; ++j) {
            const U level = j == 6 ? 2 : 3 + j;
            table[8 * j] = 0x10000;
            table[8 * j + 1] = 0x1c500000;
            table[8 * j + 2] = 255 | (255 << 14);
            table[8 * j + 3] = 0x90e8002c | (level << 12);
            table[8 * j + 4] = 255 << 13;
        }
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address != 0x80000 || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    }
};
} // namespace tail_test
