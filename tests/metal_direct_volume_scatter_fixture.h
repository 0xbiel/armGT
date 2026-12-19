#pragma once

#include "metal_direct_compute.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace scatter_test {

using namespace armgt;
using U = std::uint32_t;

// A synthetic scatter pass. Export a sky lookup and a separate RGB
// field (cube A red, cube B green, scalar ramp blue). The empty-light
// path writes two different constants. Redundant moves target v23 only.
struct Fixture {
    MetalGuestShader guest{};
    MetalGuestComputeDispatch dispatch{};
    std::uint64_t blocked{};
    std::array<U, 104> words{};
    std::array<U, 40> in{0x1000, 0x100000,   0x70000000, 0x94800249, 0x1fe000, 0,      0, 0,
                         0x2000, 0xdc700040, 0x700fc03f, 0xb2d1032e, 0x7e000,  0xa000, 0, 0,
                         0x3000, 0xdc700040, 0x700fc03f, 0xb2d1032e, 0x7e000,  0xa000, 0, 0,
                         0x4000, 0x1c600000, 0x700fc03f, 0x94d003ac, 0x7e000,  0,      0, 0,
                         0x5000, 0x1c200000, 0x7000000f, 0x94800004, 0xfe000,  0,      0, 0};
    std::array<U, 16> out{0x6000, 0x1c700000, 0x7007c04f, 0xa130032e, 0x9e027, 0, 0, 0,
                          0x7000, 0x1c700000, 0x7007c04f, 0xa130032e, 0x9e027, 0, 0, 0};

    explicit Fixture(bool half = false) {
        words[52] = words[76] = words[84] = words[96] = std::bit_cast<U>(1.0f);
        words[100] = half ? 40 : 80;
        words[101] = half ? 16 : 32;
        words[102] = 40;
        dispatch.shader_address = 0x10000;
        dispatch.pgm_rsrc1 = 0x2c01c6;
        dispatch.pgm_rsrc2 = 0xba0;
        dispatch.workgroup_size = {8, 8, 1};
        dispatch.group_count = {words[100] / 8, words[101] / 8, 40};
        dispatch.user_data = {0x20000, 0x100000, 26,        0x20077fac, 0x24,    0xfff000, 0xa500000, 0,
                              0x20,    0xfff000, 0x2500000, 0,          0x30000, 0,        0x40000,   0};
        for (U i : {0, 8}) {
            out[i + 2] = 0x70000000u | (words[100] - 1) | ((words[101] - 1) << 14);
            out[i + 4] = (words[100] - 1) << 13 | 39;
        }
        Program();
    }

    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address == blocked) return false;
        const auto read = [&](std::uint64_t base, const auto& src) {
            if (address < base || address - base > sizeof(src) || bytes.size() > sizeof(src) - (address - base))
                return false;
            std::memcpy(bytes.data(), std::as_bytes(std::span(src)).data() + (address - base), bytes.size());
            return true;
        };
        return read(0x20000, words) || read(0x30000, in) || read(0x40000, out);
    }

    void ShadowVolume(bool zero_ramp) {
        in[2] = out[2];
        in[3] = 0xa5300924u;
        in[4] = out[4];
        // Uniform center coordinates for the comparison fixture.
        for (U pc=410; pc<413; ++pc)
            guest.code[pc] = 0x7e000000u | (pc-399) << 17 | 1u << 9 | 240u;
        if (zero_ramp) {
            in[33]=0x100000u;
            in[34]=0x70000000u;
            in[35]=0x94800000u;
            in[36]=0x1fe000u;
        }
    }

    void Program() {
        auto& c = guest.code;
        const auto unary = [](U dst, U op, U src) { return 0x7e000000u | dst << 17 | op << 9 | src; };
        c.assign(630, unary(23, 1, 128));
        const auto load = [&](U pc, U op, U dst, U base, U offset) {
            c[pc] = 0xc0000100u | op << 22 | dst << 15 | base << 8 | offset;
        };
        const auto scalar = [&](U pc, U op, U dst, U a, U b) {
            c[pc] = 0x80000000u | op << 23 | dst << 16 | b << 8 | a;
        };
        const auto move = [&](U pc, U op, U dst, U a) { c[pc] = 0xbe800000u | dst << 16 | op << 8 | a; };
        const auto binary = [&](U pc, U op, U dst, U a, U b) { c[pc] = op << 25 | dst << 17 | b << 9 | a; };
        const auto compare = [&](U pc, U op, U a, U b) { c[pc] = 0x7c000000u | op << 17 | b << 9 | a; };
        const auto jump = [&](U pc, U op, U to) { c[pc] = 0xbf800000u | op << 16 | ((to - pc - 1) & 65535u); };
        const auto image = [&](U pc, U op, U mask, U texture, U data, U coord = 0, U sampler = 0) {
            c[pc] = 0xf0000000u | op << 18 | mask << 8;
            c[pc + 1] = (sampler / 4) << 21 | (texture / 4) << 16 | data << 8 | coord;
        };
        const auto v3 = [&](U pc, U op, U dst, U a, U b, U z = 0) {
            c[pc] = 0xd0000000u | op << 17 | dst;
            c[pc + 1] = a | b << 9 | z << 18;
        };
        move(0, 3, 107, 255);
        c[1] = 0;
        load(2, 10, 28, 0, 100);
        scalar(3, 30, 106, 16, 131);
        scalar(4, 30, 16, 17, 131);
        c[5] = 0xbf8c007f;
        c[6] = 0xbf000000u | (10u << 16) | (18u << 8) | 30u;
        binary(7, 37, 8, 106, 0);
        v3(8, 349, 9, 16, 128, 257);
        compare(10, 193, 29, 9);
        v3(11, 256, 0, 128, 129, 106);
        compare(13, 193, 28, 8);
        scalar(14, 10, 16, 129, 128);
        binary(15, 28, 0, 16, 0);
        v3(16, 197, 16, 128, 256);
        scalar(18, 27, 106, 16, 106);
        move(19, 36, 106, 106);
        jump(20, 8, 629);
        c[21] = unary(10, 1, 18);
        load(22, 8, 16, 0, 76);
        c[23] = unary(0, 1, 128);
        c[24] = unary(1, 1, 128);
        v3(25, 4, 106, 16, 128);
        c[27] = unary(2, 1, 128);
        for (U i = 0; i < 3; ++i)
            c[28 + i] = unary(3 + i, 1, 242);
        jump(32, 6, 622);
        load(34, 8, 16, 0, 84);
        v3(37, 4, 56, 16, 128);
        move(42, 4, 106, 56);
        jump(43, 6, 54);
        c[54] = unary(6, 1, 128);
        c[55] = unary(7, 1, 128);
        c[56] = unary(27, 1, 244);
        c[59] = unary(26, 1, 242);
        c[57] = unary(11, 1, 240);
        c[58] = unary(12, 1, 128);
        v3(122, 4, 16, 242, 128);
        v3(124, 4, 106, 242, 128);
        compare(217, 4, 242, 0);
        scalar(131, 15, 106, 16, 106);
        move(225, 36, 106, 106);
        load(232, 10, 48, 0, 56);
        move(233, 4, 126, 106);
        load(234, 11, 16, 0, 64);
        v3(238, 4, 106, 16, 128);
        jump(249, 6, 384);
        v3(260, 4, 106, 18, 128);
        jump(265, 6, 301);
        compare(301, 2, 242, 26);
        v3(302, 2, 16, 242, 283);
        scalar(304, 15, 106, 16, 106);
        move(305, 36, 106, 106);
        jump(306, 8, 328);
        load(315, 3, 24, 12, 16);
        load(316, 3, 32, 12, 8);
        image(324, 36, 7, 24, 4, 0, 4);
        image(326, 36, 7, 32, 0, 0, 4);
        scalar(328, 21, 126, 106, 126);
        jump(329, 8, 382);
        load(338, 3, 32, 12, 16);
        load(339, 3, 24, 12, 8);
        image(348, 39, 7, 32, 17, 4, 4);
        image(350, 36, 7, 32, 0, 4, 4);
        image(352, 39, 7, 24, 14, 4, 4);
        image(354, 36, 7, 24, 11, 4, 4);
        c[356] = unary(5, 1, 257);
        c[357] = unary(0, 1, 267);
        move(382, 4, 126, 106);
        jump(383, 2, 405);
        load(392, 3, 24, 12, 16);
        load(393, 3, 32, 12, 8);
        image(401, 39, 7, 24, 4, 0, 4);
        image(403, 39, 7, 32, 0, 0, 4);
        c[405] = unary(1, 1, 261);
        scalar(413, 15, 106, 126, 56);
        v3(421, 4, 4, 242, 128);
        jump(423, 6, 441);
        move(424, 36, 106, 4);
        scalar(431, 21, 126, 106, 126);
        jump(432, 8, 440);
        move(440, 4, 126, 106);
        load(441, 3, 24, 12, 0);
        c[442] = 0xb0040190;
        scalar(443, 36, 5, 140, 140);
        scalar(444, 30, 6, 165, 148);
        move(445, 11, 7, 129);
        c[446] = 0xbf8c007f;
        image(447, 39, 1, 24, 3, 11, 4);
        load(449, 10, 32, 0, 52);
        load(450, 10, 36, 0, 24);
        c[451] = unary(11, 1, 240);
        v3(452, 13, 106, 128, 32);
        c[454] = unary(12, 1, 128);
        jump(455, 6, 479);
        compare(467, 13, 128, 3);
        jump(468, 6, 479);
        load(471, 3, 24, 12, 32);
        image(474, 39, 1, 24, 11, 11, 8);
        c[476] = unary(12, 1, 267);
        c[479] = unary(2, 1, 268);
        compare(545, 4, 242, 0);
        move(548, 36, 106, 106);
        scalar(554, 21, 126, 106, 126);
        move(560, 4, 126, 106);
        move(591, 3, 8, 164);
        move(592, 3, 11, 128);
        scalar(593, 36, 9, 140, 140);
        scalar(594, 30, 10, 165, 148);
        load(606, 3, 0, 12, 24);
        c[607] = unary(3, 1, 240);
        c[608] = unary(4, 1, 240);
        image(610, 39, 7, 0, 3, 3, 8);
        load(622, 3, 0, 14, 0);
        load(623, 3, 8, 14, 8);
        c[624] = 0xbf8c007f;
        image(625, 8, 7, 0, 3, 8);
        image(627, 8, 7, 8, 0, 8);
        jump(629, 1, 630);
    }
};

} // namespace scatter_test
