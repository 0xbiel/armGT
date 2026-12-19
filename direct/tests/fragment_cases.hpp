#pragma once

#include <armgt/direct/compiler.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace armgt::direct::validation {

using Word = std::uint32_t;
using Pixel = std::array<float, 4>;
inline constexpr Word kSide = 32;
inline constexpr Word kRecords = 24;
inline constexpr Pixel kClear{0.375f, 0.125f, 0.75f, 0.0f};

enum class Case {
    Fma, Bitfield, Carry, Pack, PackSubnormal, PackFiniteLimit, PackSpecial, PackNearZero,
    MultipleTargets, Branch, LoopBreak, LoopBound,
    Interpolate, Texel, Sample, IndexedBuffer, Discard, Material, Cube, QuadBroadcast, SignedMedian, MaterialQuad,
    InterpolatedQuad, SkippedQuad, MaskedQuad, MaskedAlphaQuad
};

constexpr bool UsesQuadInputs(Case id) {
    return id==Case::InterpolatedQuad || id==Case::SkippedQuad;
}

constexpr bool UsesMaskedQuad(Case id) {
    return id==Case::MaskedQuad || id==Case::MaskedAlphaQuad;
}

struct Fixture {
    Case id;
    const char* name;
    std::vector<Word> program;
    FragmentState state;
    Parameters params{};
    Word attachments{1};
    bool image{}, sampler{}, buffer{};
};

[[nodiscard]] std::vector<Fixture> Cases();
[[nodiscard]] Pixel Texel(Word x, Word y);
[[nodiscard]] Pixel Record(Word i);
[[nodiscard]] Pixel Expected(Case id, Word attachment, Word x, Word y);
[[nodiscard]] bool ValidInterface(const Fixture&, const FragmentInfo&);
[[nodiscard]] bool SameInterface(const FragmentInfo&, const FragmentInfo&);

} // namespace armgt::direct::validation
