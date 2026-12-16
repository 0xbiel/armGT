// Build from the project root without linking either renderer. The fixture
// and its byte oracle are independent of the renderer texture layout helpers.
// clang++ -std=c++20 -Itests -Imetal-backend/include -Idaemon/include -Idirect/include -Iprotocol/include compare/cube_fixture.cpp -o /tmp/cube_fixture
// /tmp/cube_fixture build /tmp/cube-case
// python3 scripts/armgt_compare.py run --workload /tmp/cube-case --output /tmp/cube-out --build BUILD --mode compare --feature ARMGT_DIRECT_COMPUTE_CUBE_CONVOLVE=1
// /tmp/cube_fixture check /tmp/cube-out/direct/cube.bin
// /tmp/cube_fixture check /tmp/cube-out/legacy/cube.bin
// Append "crop" to the build and check commands to verify partial output.
#include "metal_direct_cube_convolve_fixture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using U = std::uint32_t;
using Address = std::uint64_t;
using Words = std::vector<U>;
namespace fs = std::filesystem;
static_assert(std::endian::native == std::endian::little);
constexpr Address base = 0x7201000000ull, cs = base + 0x200, table = base + 0x800, params = base + 0x1000;
constexpr Address src = base + 0x4000, dst = base + 0x30000, snapshot = base + 0x60000;
constexpr U perFace = 64 * 64, mipOffset = 8 * perFace, words = mipOffset + 8 * 32 * 32;
constexpr U bytes = words * sizeof(U), untouched = 0x71717171u;
constexpr U regionSize = 36 * 16384;
static_assert(src + bytes <= dst && dst + bytes <= snapshot && snapshot + bytes <= base + regionSize);

// Guest 10:11:11 storage, with RGB reversed by the descriptor. Exact
// values make a change of even one channel step observable.
U Packed(U face, U mip, U delta) {
    const U n = 2 * face + 14 * mip + delta;
    return ((14u << 5) + n + 2) | (((14u << 6) + n + 3) << 10) | (((14u << 6) + n) << 21);
}

// Thin1D microtiles have Morton ordering inside each 8 by 8 footprint.
U Pixel(U side, U x, U y) {
    const U tile = (y / 8) * (side / 8) + x / 8;
    const auto spread = [](U v) { return (v & 1u) | ((v & 2u) << 1) | ((v & 4u) << 2); };
    return tile * 64 + spread(x) + 2 * spread(y);
}

void Build(const fs::path& directory, bool crop) {
    armgt::cube_convolve_test::Fixture f;
    auto& regs = f.dispatch.user_data;
    regs[0] = src >> 8;
    regs[12] = U(table);
    regs[13] = table >> 32;
    f.table[0] = dst >> 8;
    f.table[8] = U(params);
    f.table[9] |= params >> 32;
    f.params[0] = crop ? 59 : 64;
    f.params[1] = crop ? 47 : 64;
    f.params[5] = f.fp(crop ? 1.0f : 0.0f);
    f.params[43] = f.fp(crop ? 2.0f : 16.0f);
    for (U j = 0; j < 16; ++j) f.params[8 + 2 * j] = f.fp(j % 4 ? 0.25f : -0.25f);
    Words data((dst - base) / sizeof(U) + words);
    const auto at = [&](Address address) { return data.begin() + (address - base) / sizeof(U); };
    if (f.guest.code.size() * sizeof(U) + 28 > table - cs)
        throw std::runtime_error("Shader no longer fits in the command fixture");
    auto orb = std::ranges::copy(f.guest.code, at(cs)).out;
    constexpr std::array<std::uint8_t, 8> tag{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    std::memcpy(&*orb, tag.data(), tag.size());
    orb[2] = (f.guest.code.size() * sizeof(U)) << 8;
    std::ranges::copy(f.table, at(table));
    std::ranges::copy(f.params, at(params));
    std::fill_n(at(dst), words, untouched);
    for (U mip = 0; mip < 2; ++mip) {
        const U n = 64u >> mip;
        for (U face = 0; face < 6; ++face) {
            auto start = at(src) + mip * mipOffset + face * n * n;
            for (U y = 0; y < n; ++y)
                for (U x = 0; x < n; ++x) start[Pixel(n, x, y)] = Packed(face, mip, x < n / 2 ? 0 : 4);
        }
    }
    const auto initial = data.size() * sizeof(U);
    data.insert(data.end(), {0xc0027602u, 0x20cu, U(cs >> 8), U(cs >> 40),
                             0xc0027602u, 0x212u, f.dispatch.pgm_rsrc1, f.dispatch.pgm_rsrc2,
                             0xc0037602u, 0x207u, 8u, 8u, 1u, 0xc00e7602u, 0x240u});
    data.insert(data.end(), regs.begin(), regs.begin() + 14);
    data.insert(data.end(), {0xc0031502u, 8u, 8u, 6u, 1u});
    const auto dispatch = data.size() * sizeof(U);
    data.insert(data.end(), {0xc0055000u, 0u, U(dst), U(dst >> 32), U(snapshot), U(snapshot >> 32), bytes});
    const auto total = data.size() * sizeof(U);

    if (!fs::create_directory(directory)) throw std::runtime_error("Expected a new workload directory");
    std::ofstream binary(directory / "data.bin", std::ios::binary);
    binary.exceptions(std::ios::badbit | std::ios::failbit);
    binary.write(reinterpret_cast<const char*>(data.data()), total);
    binary.close();
    std::ofstream manifest(directory / "workload.json");
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << R"({"version":1,"origin":"synthetic","complete":true,"issues":[],"name":"cube-)"
             << (crop ? "crop" : "full") << R"(","regions":[{"address":)" << base << R"(,"size":)" << regionSize << "}],"
             << R"("steps":[{"op":"write","address":)" << base << R"(,"offset":0,"size":)" << initial
             << R"(},{"op":"gfx","category":"cube-convolution","offset":)" << initial
             << R"(,"size":)" << dispatch - initial << R"(},{"op":"gfx","category":"readback","offset":)"
             << dispatch << R"(,"size":)" << total - dispatch << R"(},{"op":"sync"}],)"
             << R"("outputs":[{"name":"cube","kind":"compute","address":)" << snapshot
             << R"(,"size":)" << bytes << R"(,"format":"bytes"}]})" << '\n';
    manifest.close();
}

void Check(const fs::path& file, bool crop) {
    Words actual(words), expected(words, untouched);
    std::ifstream input(file, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(actual.data()), bytes) || input.peek() != EOF)
        throw std::runtime_error("Expected one 160 KiB cube output");
    // The first pair averages +0 and +4 mantissa steps. Across all
    // sixteen taps each group of four contributes one left and three right.
    for (U face = 0; face < 6; ++face)
        for (U y = 0; y < (crop ? 47u : 64u); ++y)
            for (U x = 0; x < (crop ? 59u : 64u); ++x)
                expected[face * perFace + Pixel(64, x, y)] = Packed(face, crop ? 1 : 0, crop ? 2 : 3);
    if (actual != expected) throw std::runtime_error("Unexpected cube color, padding or untouched mip");
    std::cout << "Matched " << bytes << " bytes including padding and untouched mip\n";
}
} // namespace

int main(int argc, char** argv) try {
    const bool crop = argc == 4 && std::string_view(argv[3]) == "crop";
    if ((argc != 3 && !crop) || (std::string_view(argv[1]) != "build" && std::string_view(argv[1]) != "check"))
        throw std::runtime_error("Usage: cube_fixture build DIRECTORY [crop] | check FILE [crop]");
    if (std::string_view(argv[1]) == "build") Build(argv[2], crop);
    else Check(argv[2], crop);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
