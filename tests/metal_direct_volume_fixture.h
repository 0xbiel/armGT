#pragma once

#include "metal_direct_compute.h"

#include <array>
#include <bit>
#include <cstring>

namespace volume_test {

using namespace armgt;
using U = std::uint32_t;

// Authored 13 × 11 × 9 gradient. A deliberately padded 8 × 8 grid
// checks both edge guards. Each channel comes from a distinct axis.
struct Fixture {
    MetalGuestComputeDispatch dispatch{};
    MetalGuestShader guest{};
    std::array<U,67> matrix{};
    std::array<U,3> parameters{};
    std::uint64_t blocked{};

    Fixture() {
        dispatch.shader_address = 0x10000;
        dispatch.user_data = {0x20000,0,0x30000,0};
        dispatch.workgroup_size = {8,8,1};
        dispatch.group_count = {2,2,1};
        dispatch.pgm_rsrc1 = 0x2c0102;
        dispatch.pgm_rsrc2 = 0x988;
        matrix[0] = 0x1000;
        matrix[1] = (6u << 20) | (7u << 26);
        matrix[2] = 12 | (10 << 14);
        matrix[3] = (10u << 28) | (19u << 20) | 0x3ac;
        matrix[4] = 8 | (15 << 13);
        matrix[60] = 13;
        matrix[61] = 11;
        matrix[62] = 9;
        matrix[63] = std::bit_cast<U>(0.0625f);
        parameters[0] = std::bit_cast<U>(0.0625f);
        parameters[1] = std::bit_cast<U>(0.0625f);
        auto& code = guest.code;
        const auto emit = [&](U word) { code.push_back(word); };
        const auto load = [&](U dst, U base, U offset, U op) {
            emit(0xc0000100u | (op << 22) | (dst << 15) | (base << 8) | offset);
        };
        const auto unary = [&](U dst, U op, U source) {
            emit(0x7e000000u | (dst << 17) | (op << 9) | source);
        };
        const auto binary = [&](U dst, U op, U x, U y) {
            emit((op << 25) | (dst << 17) | x | (y << 9));
        };
        const auto scalar = [&](U dst, U op, U x, U y) {
            emit(0x80000000u | (op << 23) | (dst << 16) | x | (y << 8));
        };
        const auto jump = [&](U op, U to) {
            emit(0xbf800000u | (op << 16) | ((to - static_cast<U>(code.size()) - 1) & 65535u));
        };
        const auto pad = [&](U end) {
            while (code.size() < end) unary(10,1,128);
        };
        emit(0xbe8003ffu | (107u << 16)); emit(0); // clear high VCC
        scalar(106,30,4,131); scalar(6,30,5,131);
        load(4,0,60,1);
        binary(0,37,106,0);
        emit(0xd0000001u | (349u << 17)); emit(6u | (128u << 9) | (257u << 18));
        emit(0xbf8c0000u);
        emit(0xd0000006u | (193u << 17)); emit(5 | (257u << 9));
        emit(0x7c000000u | (193u << 17) | 4u);
        scalar(106,27,106,6); // neither coordinate out of range
        load(24,0,62,0);
        emit(0xbe802400u | (106u << 16) | 106u);
        jump(8,106);
        unary(6,6,256); unary(7,6,257);
        binary(6,3,240,6); binary(7,3,240,7);
        load(12,0,40,2); pad(24); load(4,0,28,3); pad(30);
        emit(0xbf8c0000u); pad(57);
        emit(0xbe800380u | (106u << 16));
        emit(0xbf000000u | (10u << 16) | (24u << 8) | 106u);
        jump(4,106);
        unary(3,6,106);
        load(20,0,63,2); load(4,0,44,4);
        load(25,2,2,0); load(26,2,0,1); load(28,0,0,3);
        emit(0xbf8c0000u);
        binary(5,8,20,3); // z * matrix[63]
        binary(4,8,27,7); // (y + 0.5) * parameters[1]
        binary(3,8,26,6); // (x + 0.5) * parameters[0]
        pad(101);
        unary(2,1,106);
        emit(0xf0200700u); emit((7u << 16) | (3u << 8));
        scalar(106,2,106,129);
        jump(2,58);
        emit(0xbf810000u);
    }

    bool Read(std::uint64_t address, std::span<std::byte> bytes) const {
        if (blocked == address) return false;
        if (address == dispatch.user_data[0] && bytes.size() == 32)
            std::memcpy(bytes.data(), matrix.data(), bytes.size());
        else if (address == dispatch.user_data[0] + 112 && bytes.size() == 156)
            std::memcpy(bytes.data(), matrix.data() + 28, bytes.size());
        else if (address == dispatch.user_data[2] && bytes.size() == 12)
            std::memcpy(bytes.data(), parameters.data(), bytes.size());
        else return false;
        return true;
    }
};

} // namespace volume_test
