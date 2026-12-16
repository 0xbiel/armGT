#include "armgt/metal_color_surface.hpp"
#include "metal_display_detile.metal"
#include "test_check.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace {

void CheckReferenceOffsets() {
    // Reference addresses from shadGT tiling.comp specialized for Display2DThin at 32bpp.
    constexpr std::array<std::array<unsigned, 3>, 11> reference{{
        {0, 0, 0}, {1, 0, 1}, {0, 1, 4}, {4, 0, 8}, {8, 0, 64},
        {0, 8, 4160}, {64, 0, 512}, {127, 63, 7807}, {128, 0, 9216},
        {0, 64, 124416}, {1919, 1079, 2086463},
    }};
    for (const auto& [x, y, expected] : reference) {
        ARMGT_CHECK(armgt::DisplayTiledWordOffset(x, y, 1920) == expected);
    }
}

void CheckPaddedScanout() {
    constexpr std::uint64_t address = 0x7201000000ull;
    const auto surface = armgt::ResolveMetalVideoOutColor(address, 1366, 769, 1366, 0x80000000u, 0);
    ARMGT_CHECK(surface && surface->pitch == 1408 && !surface->LinearReadBytes());
    constexpr unsigned padded_rows = 832;
    const auto size = surface->DisplayTiledReadBytes();
    ARMGT_CHECK(size && *size == 1408u * padded_rows * 4u);

    std::vector<bool> visited(*size / 4, false);
    for (unsigned y = 0; y < padded_rows; ++y) {
        for (unsigned x = 0; x < surface->pitch; ++x) {
            const auto offset = armgt::DisplayTiledWordOffset(x, y, surface->pitch);
            ARMGT_CHECK(offset < visited.size() && !visited[offset]);
            visited[offset] = true;
        }
    }

    auto malformed = *surface;
    --malformed.pitch;
    ARMGT_CHECK(!malformed.DisplayTiledReadBytes());
    malformed = *surface;
    malformed.address = (std::uint64_t{1} << 40) - 4;
    ARMGT_CHECK(!malformed.DisplayTiledReadBytes());
}

} // namespace

int main() {
    CheckReferenceOffsets();
    CheckPaddedScanout();
    ARMGT_CHECK(armgt::DisplayRgbaWord(0x7f123456u, false) == 0x7f123456u);
    ARMGT_CHECK(armgt::DisplayRgbaWord(0x7f123456u, true) == 0x7f563412u);
}
