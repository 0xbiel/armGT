#pragma once

#include "metal_direct_compute.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace light_test {

using namespace armgt;
using U = std::uint32_t;

// Authored column integrator with three phases. Accumulate seed green,
// preserve seed blue and export the slice index until the depth-dependent
// cutoff. The other image receives sampled history. Fill both tails with
// a sentinel color. Padding instructions only write an unused register.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U, 6> root{0x30000, 0, 0x40000, 0, 0x50000, 0};
    std::array<U, 128> table{};
    std::array<U, 94> camera{};
    std::array<U, 49> shadow{};
    std::uint64_t blocked = 0;

    explicit Fixture(bool depth = true, bool zero_history = true) {
        dispatch.shader_address = 0x10000;
        dispatch.user_data = {0x20000, 0};
        dispatch.workgroup_size = {8, 8, 1};
        dispatch.group_count = {2, 2, 1};
        dispatch.pgm_rsrc1 = 0x2c01ca;
        dispatch.pgm_rsrc2 = 0x984;
        for (U j = 0; j < 4; ++j) {
            auto* t = table.data() + j * 8;
            t[0] = (j + 1) << 16;
            t[1] = (7u << 20) | (7u << 26);
            t[2] = 12 | (10 << 14);
            t[3] = 10u << 28 | 19u << 20 | 0x32e;
            t[4] = 8 | (15 << 13);
        }
        if (zero_history) {
            table[17] = 1u << 20;
            table[18] = 0;
            table[19] = 10u << 28 | 19u << 20;
            table[20] = 255u << 13;
        }
        table[32] = 0x50000;
        table[33] = (2u << 20) | (7u << 26);
        table[34] = 25 | (21 << 14);
        table[35] = 9u << 28 | 14u << 20 | 1u << 16 | 4u;
        table[36] = 31u << 13;
        table[44] = 0x8092;
        table[45] = 0xfff000;
        table[46] = 0x2500000;
        table[100] = 13;
        table[101] = 11;
        table[102] = 9;
        table[123] = std::bit_cast<U>(4.0f);
        table[125] = 1;
        table[126] = U(depth);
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
        return read(0x20000, root) || read(0x30000, table) || read(0x40000, camera) || read(0x50000, shadow);
    }

    void Program() {
        auto& c = guest.code;
        const auto unary = [](U dst, U op, U src) { return 0x7e000000u | dst << 17 | op << 9 | src; };
        c.assign(744, unary(40, 1, 128));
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
        const auto group = [&](U pc, U axis) {
            c[pc] = 0xd0000000u | 349u << 17 | axis;
            c[pc + 1] = 106u | 128u << 9 | (256u + axis) << 18;
        };
        for (U pc : {7, 12, 29, 59, 67, 76, 96, 101, 149, 302, 304, 585, 715}) c[pc] = 0xbf8c007fu;
        for (U pc : {71, 262, 687}) c[pc] = 0xbf8c0f70u;
        for (U pc : {189, 634}) c[pc] = 0xbf8c0070u;

        move(0, 3, 107, 255);
        c[1] = 0;
        load(2, 1, 44, 0, 0);
        scalar(3, 30, 106, 2, 131);
        group(4, 0);
        scalar(6, 30, 106, 3, 131);
        load(8, 1, 2, 44, 100);
        group(9, 1);
        load(11, 0, 52, 44, 102);
        compare(13, 193, 3, 1);
        c[14] = 0xd0000004u | 193u << 17;
        c[15] = 2u | 256u << 9;
        scalar(16, 27, 106, 4, 106);
        move(17, 36, 106, 106);
        jump(18, 8, 743);
        load(19, 4, 4, 44, 68);
        c[21] = unary(3, 5, 256);
        c[27] = unary(4, 5, 257);
        load(42, 0, 20, 44, 126);
        load(45, 1, 2, 44, 121);
        c[60] = 0xbf000000u | 7u << 16 | 20u << 8 | 128u;
        jump(64, 4, 75);
        load(65, 0, 4, 44, 125);
        load(66, 3, 12, 44, 32);
        c[68] = unary(2, 1, 4);
        image(69, 1, 1, 12, 2);
        c[72] = unary(5, 1, 258);
        jump(74, 2, 78);
        load(75, 0, 4, 44, 123);
        c[77] = unary(5, 1, 4);
        c[78] = unary(2, 1, 242);
        load(86, 1, 2, 0, 2);
        load(88, 1, 46, 44, 118);
        load(89, 0, 58, 44, 120);
        load(90, 4, 4, 44, 0);
        c[91] = unary(54, 2, 258);
        load(97, 0, 2, 2, 93);
        c[102] = unary(24, 8, 261);
        c[103] = unary(25, 1, 130);
        c[122] = unary(53, 2, 258);
        c[123] = unary(59, 2, 258);
        c[124] = unary(55, 2, 258);
        c[127] = unary(56, 2, 258);
        c[130] = unary(57, 2, 258);
        for (U j = 0; j < 3; ++j) {
            c[131 + j] = unary(6 + j, 1, 128);
            c[134 + j] = unary(21 + j, 1, 128);
        }

        // First two slices use a scalar counter.
        move(137, 3, 50, 128);
        move(138, 4, 48, 126);
        c[139] = unary(2, 1, 50);
        compare(140, 145, 50, 25);
        jump(141, 8, 291);
        load(142, 3, 36, 44, 103);
        load(143, 4, 20, 44, 16);
        load(144, 1, 2, 44, 115);
        move(145, 3, 106, 255);
        c[146] = 0;
        c[150] = unary(2, 1, 128);
        c[153] = unary(2, 1, 50);
        image(154, 0, 6, 28, 12);
        load(157, 2, 28, 44, 111);
        load(167, 2, 32, 44, 44);
        load(173, 0, 51, 44, 117);
        load(188, 0, 60, 44, 124);
        binary(190, 3, 6, 268, 6);
        c[191] = unary(7, 1, 269);
        c[207] = unary(5, 5, 50);
        image(208, 39, 7, 20, 9, 3, 32);
        scalar(210, 2, 50, 50, 129);
        c[263] = unary(8, 1, 261);
        for (U j = 0; j < 3; ++j) c[264 + j] = unary(41 + j, 1, 265 + j);
        image(286, 8, 7, 4, 6);
        image(288, 8, 7, 12, 41);
        jump(290, 2, 139);

        // A per-lane counter runs through the selected depth.
        load(291, 1, 50, 0, 4);
        move(292, 4, 126, 48);
        binary(293, 27, 5, 129, 1);
        binary(294, 26, 25, 129, 5);
        c[295] = 0xb0000000u;
        scalar(296, 36, 1, 140, 140);
        scalar(297, 30, 2, 165, 148);
        move(298, 11, 3, 129);
        binary(299, 37, 24, 129, 24);
        compare(300, 147, 258, 24);
        jump(301, 8, 728);
        load(303, 0, 20, 50, 48);
        c[305] = 0xbf000000u | 8u << 16 | 128u << 8 | 20u;
        scalar(306, 11, 36, 126, 128);
        move(307, 4, 106, 36);
        jump(308, 6, 578);
        load(578, 4, 20, 44, 16);
        load(579, 3, 36, 44, 103);
        load(580, 1, 60, 44, 115);
        move(581, 3, 106, 255);
        c[582] = 0;
        image(586, 0, 6, 28, 12);
        load(592, 2, 28, 44, 111);
        load(602, 2, 32, 44, 44);
        binary(604, 37, 32, 129, 2);
        load(613, 0, 36, 44, 117);
        binary(635, 3, 6, 268, 6);
        c[636] = unary(7, 1, 269);
        c[661] = unary(5, 5, 258);
        image(662, 39, 7, 20, 9, 3, 32);
        c[688] = unary(8, 1, 261);
        load(711, 0, 20, 44, 124);
        image(713, 8, 7, 4, 6);
        image(724, 8, 7, 12, 9);
        binary(726, 37, 2, 129, 2);
        jump(727, 2, 300);

        // Fill remaining slices. All channels deliberately differ.
        move(728, 4, 126, 48);
        compare(729, 212, 52, 2);
        jump(730, 8, 743);
        for (U j = 0; j < 3; ++j) {
            c[731 + 2 * j] = unary(3 + j, 1, 255);
            c[732 + 2 * j] = std::bit_cast<U>((j + 1) / 4.0f);
        }
        image(737, 8, 7, 4, 3);
        image(739, 8, 7, 12, 3);
        binary(741, 37, 2, 129, 2);
        jump(742, 2, 729);
        jump(743, 1, 744);
    }
};

} // namespace light_test
