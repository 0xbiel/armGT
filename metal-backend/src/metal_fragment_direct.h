#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace armgt {
struct MetalTessellationMslStage;
struct MetalGuestRasterMslPrograms;
namespace metal::pair {
struct Flat {
    std::uint32_t set{}, binding{};
    std::size_t dwords{};
};

// Feed both actual immutable raster stages from the same translator, device,
// fixed MSL 3.1 safe options and generation. No preprocessing, replacements,
// dual-source blending, fetch emulation, pixel-sampler rewriting or tessellation.
struct Binding {
    std::uint32_t kind{}, set{}, binding{}, index{}, sampler{}, count{};
    std::uint8_t flags{};
    bool operator==(const Binding&) const = default;
};
struct Input {
    std::string_view source;
    std::string_view entry;
    std::span<const Binding> bindings;
    std::uint32_t kind{}, outputs{};
    std::uint8_t flags{};
};

// A successful comparison only permits trying the original dual main0 on
// an actual single color-0 PSO. Force the normal reflection and resource
// checks. Keep the standalone fallback on any device or PSO error.
[[nodiscard]] bool Direct(const Input& single, const Input& dual, std::string_view single_vertex = {},
                          Flat flat = {}) noexcept;
[[nodiscard]] bool Direct(const MetalTessellationMslStage& single, std::uint32_t single_outputs,
                          bool single_dual_source, const MetalTessellationMslStage& dual,
                          std::uint32_t dual_outputs, bool dual_dual_source,
                          std::string_view single_vertex = {}, Flat flat = {}) noexcept;
[[nodiscard]] bool Direct(const MetalGuestRasterMslPrograms& single, const MetalGuestRasterMslPrograms& dual,
                          Flat flat = {}) noexcept;
} // namespace metal::pair
} // namespace armgt
