#pragma once

#include <armgt/direct/image.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::direct {
// The weather program also constructs five sampler descriptors in SGPRs.
// These are not additional slots in the guest sampler table. Each word must
// be a proven constant at the corresponding sample, on every incoming edge.
inline constexpr std::array<std::array<std::uint32_t, 4>, 5> kWeatherSamplers{{
    {0, 0xfff000, 0x0a500000, 0}, {0x60, 0xfff000, 0x02500000, 0},
    {0x190, 0xfff000, 0x02500000, 0x80000000}, {0x24, 0xfff000, 0x02500000, 0},
    {0x190, 0xfff000, 0x01000000, 0x80000000},
}};

template <bool Weather>
struct SkyProgram {
    // The host flattens these words before dispatch. The embedded table has
    // six float3 rows and is independent of the render-target descriptor.
    static constexpr std::uint32_t image_count = Weather ? 17 : 5;
    static constexpr std::uint32_t sampler_count = Weather ? 7 : 3;
    static constexpr std::uint32_t total_samplers = sampler_count + (Weather ? kWeatherSamplers.size() : 0);
    static constexpr std::uint32_t cube_image = image_count - 1, cube_sampler = sampler_count - 1;
    static constexpr std::uint32_t bounds = Weather ? 184 : 0;
    static constexpr std::uint32_t face_base = bounds + 13, cube_mode = bounds + 48;
    static constexpr std::uint32_t images = 16;
    static constexpr std::uint32_t samplers = images + 8 * image_count;
    static constexpr std::uint32_t params = samplers + 4 * sampler_count;
    static constexpr std::uint32_t params_words = Weather ? 417 : 81;
    static constexpr std::uint32_t faces = params + params_words;
    static constexpr std::uint32_t table = faces;
    static constexpr std::uint32_t face_words = 6 * 3;
    static constexpr std::uint32_t words = faces + face_words;
    using Images = std::array<ImageKind, image_count>;
    using Saturate = std::array<std::uint8_t, sampler_count>;
    static constexpr bool Environment(std::uint32_t slot) { return Weather && (slot == 1 || slot == 2); }
    static constexpr bool Accepts(std::uint32_t slot, ImageKind kind) {
        if (slot == cube_image && kind == ImageKind::Cube) return true;
        if (!Weather) return kind == ImageKind::D2 || kind == ImageKind::D2Array;
        if (slot == 0) return kind == ImageKind::D3;
        // Weather may bind a volume in place of the 2D zero placeholder.
        // The sample validator separately proves the inline W sampler.
        if (slot == 10 && kind == ImageKind::D3) return true;
        if (Environment(slot)) return kind == ImageKind::Cube;
        return kind == (slot == 12 ? ImageKind::D2Array : ImageKind::D2);
    }
    std::uint32_t table_offset{};
    bool full_coverage{};
    std::string source;
};
using SkyKernel = SkyProgram<false>;
using WeatherSkyKernel = SkyProgram<true>;
using SkyImages = SkyKernel::Images;
using SkySamplerSaturate = SkyKernel::Saturate;

// Both layouts are single-wave groups with six faces. Saturation bits 0/1
// clamp U/V for ClampHalfBorder. The optional last cube can only be omitted
// if the compiler proves the mode switch and the host verifies at each
// dispatch that params[cube_mode] is finite and not 2.0f.
template <bool Weather = false>
[[nodiscard]] std::optional<SkyProgram<Weather>> CompileSky(
    std::span<const std::uint32_t> code, const typename SkyProgram<Weather>::Images& images,
    const typename SkyProgram<Weather>::Saturate& saturate_axes = {}, bool inactive_cube = false);
} // namespace armgt::direct
