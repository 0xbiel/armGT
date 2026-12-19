#pragma once

#include "metal_direct_reflection_atlas.h"

#include <array>

namespace reflection_test {

// Minimum, observed in-game and maximum logical sizes for each backing.
inline constexpr std::array<armgt::metal::DirectReflectionAtlas,8> atlases{{
    {64, 7, 171, 48u<<20}, {64, 7, 205, 48u<<20}, {64, 7, 253, 48u<<20},
    {64, 7, 254, 48u<<20}, {64, 7, 341, 48u<<20},
    {128, 8, 86, 96u<<20}, {128, 8, 137, 96u<<20}, {128, 8, 170, 96u<<20},
}};

} // namespace reflection_test
