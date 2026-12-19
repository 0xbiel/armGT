#pragma once

#include <optional>
#include <bit>
#include <cstddef>

namespace armgt::metal {

// Compute writes one six-face view; the draw samples the entire cube array.
// Keep both sides on the same set of proven shapes. The guest pads the
// *stride* between mip levels, not the number of shader-visible faces.
struct DirectReflectionAtlas {
    unsigned side, levels, cubes;
    std::size_t max_snapshot_bytes;

    constexpr unsigned Faces() const { return cubes * 6; }
    constexpr unsigned BackingLayers() const { return std::bit_ceil(Faces()); }
};

// The number of probes changes with the circuit. Bound by the actual
// padded backing and mip chain, not a list of circuit-specific probe counts.
// Callers still verify the six-face range, format, pitch and guest bytes.
constexpr std::optional<DirectReflectionAtlas> FindDirectReflectionAtlas(
        unsigned side, unsigned levels, unsigned cubes) {
    if (!cubes || cubes > 2048u / 6u) return {};
    DirectReflectionAtlas a{side, levels, cubes, 0};
    if (side == 64 && levels == 7 && (a.BackingLayers() == 1024 || a.BackingLayers() == 2048))
        a.max_snapshot_bytes = 48u << 20;
    else if (side == 128 && levels == 8 && a.BackingLayers() == 1024)
        a.max_snapshot_bytes = 96u << 20;
    else return {};
    return a;
}

// The 32^2 one-mip BGR irradiance array holds one cube per reflection-atlas
// probe, unpadded (cubes * 6 layers). The compute copy already writes it
// (TargetLayout, PreviousBounce); car materials sample one cube of it.
constexpr bool DirectIrradianceCompanion(unsigned side, unsigned levels, unsigned cubes) {
    return side == 32 && levels == 1 &&
           (FindDirectReflectionAtlas(64, 7, cubes).has_value() || FindDirectReflectionAtlas(128, 8, cubes).has_value());
}

} // namespace armgt::metal
