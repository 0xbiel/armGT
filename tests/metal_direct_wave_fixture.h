#pragma once
#include "metal_direct_compute.h"
#include <array>
#include <cstring>
namespace wave_test {
using namespace armgt;
using U = std::uint32_t;

struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    std::array<U, 12> table{
        0x40000u, 0x1c600000u, 7u | (7u << 14), 0x90e003acu, 0, 0, 0, 0,
        0xa0000, 4u << 16, 4, (4u << 15) | (4u << 12) | 4u};
    MetalGuestShader guest{};
    static constexpr U Wait = 0xbf8c0000u;

    Fixture() {
        dispatch.shader_address = 0x10000;
        dispatch.pgm_rsrc1 = 0x2c0102;
        dispatch.pgm_rsrc2 = 0x99c;
        dispatch.workgroup_size = {8, 8, 1};
        dispatch.group_count = {1, 1, 1};
        dispatch.user_data = {0x20000u, 0x1c600000u, 7u | (7u << 14), 0x90e003acu, 0, 0, 0, 0,
                              0x8012u, 0xfff000u, 0x2500000u, 0, 0x80000, 0};
        const auto load = [](U op, U dst, U base, U off) {
            return 0xc0000100u | (op << 22) | (dst << 15) | ((base / 2) << 9) | off;
        };
        auto& words = guest.code;
        guest.hash = 96;
        words = {
            load(3, 16, 12, 0), load(2, 24, 12, 8), Wait, load(10, 28, 24, 0),
            0x7e040b00u, 0x7e060b01u, Wait, // signed local IDs to float
            0x7c000000u | (195u << 17) | 30u, // compare limit <= x
            0xbe802400u | (32u << 16) | 106u, // save EXEC and narrow
            0x7e080280u, 0x7e0a0280u, 0x7e0c0280u, 0x7e0e0280u,
            0xf0200f00u, 0x00040400u, // clear lanes beyond the limit
            0x80000000u | (21u << 23) | (126u << 16) | (126u << 8) | 32u,
            0x7e18021du // move bias
        };
        for (U i : {2u, 3u}) {
            words.push_back(0xd0000000u | (321u << 17) | i);
            words.push_back(28u | ((256u + i) << 9) | (268u << 18)); // mad
        }
        words.insert(words.end(), {0xf09c0f00u, 0x00400402u, Wait});
        for (U step : {1u, 8u}) {
            for (U i = 0; i < 4; ++i) {
                words.push_back(0xd8000000u | (53u << 18) | (step << 10) | 31u);
                words.push_back(((i + 8) << 24) | (i + 4));
            }
            words.push_back(Wait);
            for (U i = 0; i < 4; ++i)
                words.push_back((3u << 25) | ((4 + i) << 17) | ((8 + i) << 9) | (260 + i));
        }
        words.insert(words.end(), {0xf0200f00u, 0x00040400u, 0xbf810000u});
    }
    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (address != dispatch.user_data[12] || bytes.size() != sizeof(table)) return false;
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    }
};


// A synthetic 2x2 reduction. Outside the crop it writes black. Inside,
// only the even/even lane stores the four-lane sum.
struct HalfSize : Fixture {
    U base{}, sign{}, clear_xy{}, parity{}, even{}, final_xy{}, retain{};
    HalfSize() {
        dispatch.group_count = {2, 2, 1};
        dispatch.user_data[2] = 15u | (15u << 14);
        dispatch.pgm_rsrc1 = 0x2c0142;
        const auto plain = guest.code;
        auto& code = guest.code;
        code.resize(4); // Reuse the synthetic table and uniform loads.
        const auto emit = [&](U x) { code.push_back(x); };
        const auto scalar = [&](U op, U dst, U a, U b) {
            emit(0x80000000u | (op << 23) | (dst << 16) | (b << 8) | a);
        };
        const auto wide = [&](U op, U dst, U a, U b, U c = 0) {
            emit(0xd0000000u | (op << 17) | dst);
            emit(a | (b << 9) | (c << 18));
        };
        const auto binary = [&](U op, U dst, U a, U b) { emit((op << 25) | (dst << 17) | (b << 9) | a); };
        const auto save = [&](U dst, U src) { emit(0xbe802400u | (dst << 16) | src); };
        base = code.size();
        for (U j = 0; j < 2; ++j) {
            scalar(30, 34 + j, 14 + j, 131);
            wide(349, 8 + j, 34 + j, 128, 256 + j);
            emit(0x7e000b00u | ((2 + j) << 17) | (8 + j));
        }
        emit(Wait);
        wide(195, 36, 30, 264);
        wide(195, 38, 31, 265);
        scalar(17, 106, 36, 38);
        save(32, 106);
        sign = code.size() + 1;
        for (U j = 0; j < 2; ++j) {
            wide(328, 10 + j, 264 + j, 159, 129);
            wide(349, 10 + j, 264 + j, 128, 266 + j);
            binary(24, 10 + j, 129, 10 + j);
        }
        code.insert(code.end(), plain.begin() + 9, plain.begin() + 13);
        clear_xy = code.size() + 1;
        emit(0xf0200f00u);
        emit(0x0004040au);
        scalar(21, 126, 32, 126);
        parity = code.size();
        for (U j = 0; j < 2; ++j) {
            binary(27, 10 + j, 129, j);
            wide(130, 36 + 2 * j, 128, 266 + j);
        }
        even = code.size();
        scalar(15, 36, 36, 38);
        for (U j = 0; j < 2; ++j) {
            wide(328, 10 + j, 264 + j, 159, 129);
            binary(37, j, 264 + j, 10 + j);
            binary(24, j, 129, j);
        }
        // The original sample + two four-component swizzles and sums.
        code.insert(code.end(), plain.begin() + 16, plain.end() - 3);
        retain = code.size();
        save(32, 36);
        final_xy = code.size() + 1;
        emit(0xf0200f00u);
        emit(0x00040400u);
        emit(0xbf810000u);
    }
};
}
