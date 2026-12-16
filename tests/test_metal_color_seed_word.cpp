#include "metal_color_seed_word.h"
#include "test_check.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstring>
#include <vector>

using armgt::metal::UniformRg11SeedWord;
using u32 = std::uint32_t;
using Bytes = std::span<std::byte>;

static_assert(std::endian::native == std::endian::little);
static void Fill(Bytes bytes, u32 raw) {
    for (std::size_t i = 0; i < bytes.size(); i += 4) std::memcpy(bytes.data() + i, &raw, 4);
}
static void CheckColor(u32 r, u32 g, u32 b, bool expected) {
    const u32 native = r | (g << 11) | (b << 22);
    const u32 reordered = (r << 21) | (g << 10) | b;
    std::array<std::byte, 68> storage;
    for (bool repack : {false, true}) {
        Fill(storage, repack ? reordered : native);
        const auto word = UniformRg11SeedWord(storage, repack);
        ARMGT_CHECK(word.has_value() == expected);
        if (word) ARMGT_CHECK(*word == native);
    }
}

int main() {
    // Sweep all bit patterns of every channel independently. Fill all other
    // channels with distinct normals so reversed channel mappings are visible.
    for (u32 v = 0; v < 2048; ++v) {
        const bool legal = !v || (v >= 64 && v < 1984);
        CheckColor(v, 0x486, 0x171, legal);
        CheckColor(0x41f, v, 0x19a, legal);
        if (v < 1024) CheckColor(0x421, 0x339, v, !v || (v >= 32 && v < 992));
    }
    CheckColor(0, 0, 0, false); // The old zero test handles this.
    CheckColor(64, 0, 0, true);
    CheckColor(0, 1983, 0, true);
    CheckColor(0, 0, 991, true);
    const u32 valid = 0x701c0380;
    ARMGT_CHECK(!UniformRg11SeedWord({}, false));
    for (std::size_t offset = 0; offset < 16; ++offset) {
        std::array<std::byte, 640> data{};
        for (std::size_t n : {4, 8, 12, 16, 20, 28, 32, 68, 124, 128, 252, 508, 512, 516}) {
            Bytes bytes = Bytes(data).subspan(offset, n);
            Fill(bytes, valid);
            ARMGT_CHECK(UniformRg11SeedWord(bytes, false) == valid);
            for (std::size_t i = 1; i < 4; ++i) ARMGT_CHECK(!UniformRg11SeedWord(bytes.first(n - i), false));
            if (n == 4) continue;
            for (auto& v : bytes) {
                v ^= std::byte{1};
                ARMGT_CHECK(!UniformRg11SeedWord(bytes, false));
                v ^= std::byte{1};
            }
        }
    }
    std::vector<std::byte> garage(2048 * 1024 * 4);
    Fill(garage, valid);
    ARMGT_CHECK(UniformRg11SeedWord(garage, false) == valid);
    for (std::size_t i : {0, 3, 16, 4096, 0x28802, 4194303, 4194304, 8388602, 8388607}) {
        garage[i] ^= std::byte{1};
        ARMGT_CHECK(!UniformRg11SeedWord(garage, false));
        garage[i] ^= std::byte{1};
    }
}
