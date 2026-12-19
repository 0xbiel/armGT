#pragma once

#include <armgt/direct/image.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::direct {

// Reflection lighting reconstructs a six-face radiance and distance pair
// from tiled surface records. All offsets below are in dwords of the
// per-dispatch flattened resource table, not guest addresses.
struct ReflectionKernel {
    static constexpr unsigned code_words = 1810;
    static constexpr unsigned image_count = 15;
    static constexpr unsigned sampler_count = 5;
    // Two sampler-table entries, the sampler in SGPRs 4:7, and two
    // descriptors constructed in the shader for volumes and cube faces.
    static constexpr std::array<std::array<unsigned,4>,3> inline_samplers{{
        {0x10,0xfff000,0x0a500000,0}, {0x92,0xfff000,0x06f00000,0}, {0x92,0xfff000,0x0a500000,0}
    }};
    static constexpr std::array<unsigned,4> shadow{0x3036,0xfff000,0x02500000,0x80000000};
    static constexpr ImageScalar Scalar(unsigned i) {
        return i>=11 && i<=13 ? ImageScalar::UInt : ImageScalar::Float;
    }
    static constexpr ImageKind Kind(unsigned i) {
        if (i < 2 || (i >= 7 && i <= 11)) return ImageKind::D2Array;
        return i >= 4 && i <= 6 ? ImageKind::D3 : ImageKind::D2;
    }
    static constexpr unsigned params = 16, params_words = 312;
    static constexpr unsigned images = params + params_words;
    static constexpr unsigned samplers = images + image_count * 8;
    static constexpr unsigned targets = samplers + sampler_count * 4;
    // A 64 KiB R16 page covers 256 by 128 texels. Cover the full 14-bit extent,
    // with a row pitch in pages followed by one bit per resident page.
    static constexpr unsigned mask = targets + 2 * 8;
    static constexpr unsigned mask_count = (16384 / 256) * (16384 / 128) / 32;
    // Each depth map may be independently sparse. A zero page pitch
    // means a fully resident image, including a single-channel fallback.
    static constexpr unsigned ShadowMask(unsigned slot) { return mask + (slot - 2) * (1 + mask_count); }
    static constexpr unsigned words = mask + 2 * (1 + mask_count);
    static constexpr unsigned bounds = 300;
    std::string source;
};

[[nodiscard]] std::optional<ReflectionKernel> CompileReflection(std::span<const std::uint32_t> code);

} // namespace armgt::direct
