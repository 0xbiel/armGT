#pragma once

#include "armgt/direct/io.hpp"
#include "armgt/direct/patch.hpp"
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt {
struct MetalGuestDraw;
struct MetalGraphicsState;
struct MetalMslSource;
struct MetalShaderInputMemory;

namespace metal {
using DirectPatchLayout = direct::PatchLayout;
[[nodiscard]] std::optional<DirectPatchLayout> InspectDirectPatchLayout(
    const MetalShaderInputMemory&, const MetalGraphicsState&, std::span<const std::uint32_t> hull,
    std::span<const std::uint32_t> domain);

// Live path: identical layout check, through the backend's coherent reader.
[[nodiscard]] std::optional<DirectPatchLayout> ReadDirectQuadLayout(
    const MetalShaderInputMemory&, const MetalGraphicsState&, std::span<const std::uint32_t> hull,
    std::span<const std::uint32_t> domain);

// Empty for an unrecognized LS entry or an unproven fetch.
[[nodiscard]] std::vector<std::uint32_t> DirectLocalFetchCode(
    const MetalShaderInputMemory&, const MetalGraphicsState&, std::span<const std::uint32_t> local,
    std::vector<std::uint32_t>* controls = nullptr);

// RGB = src + dst * (1 - src.a), separate alpha = src.a.
inline constexpr std::uint32_t kDirectRgBlend = (1u<<30)|(1u<<29)|(1u<<16)|(5u<<8)|1u;
struct DirectColorMasks {
    std::uint32_t target, shader, exports;
    bool rg_zero_alpha{};
    // Nonzero only for the contiguous, unblended floating point profiles.
    // Retain the physical order separately from the logical export masks.
    std::array<std::uint32_t, 4> float_info{};
    [[nodiscard]] unsigned Count() const { return target>>8 ? 4u : target>>4 ? 2u : target ? 1u : 0u; }
    [[nodiscard]] unsigned Outputs() const { return (1u<<Count())-1; }
    [[nodiscard]] bool Dual() const { return Count()==2; }
    [[nodiscard]] bool DepthOnly() const { return !target; }
};

// Validate the physical lanes both during shader linkage and during
// isolated pipeline construction. Packed RGB has no alpha storage.
[[nodiscard]] constexpr bool DirectFloatChannels(std::uint32_t info, std::uint32_t channels) {
    switch (info) {
    case 0x40708: case 0x40710: return channels == 1;
    case 0x40714: return channels == 3;
    case 0x40718: case 0x42718: case 0x4171c: return channels == 7 || channels == 15;
    case 0x40730: case 0x41730: return channels == 15;
    default: return false;
    }
}

// Shared by the fan topology check and color linkage.
[[nodiscard]] std::optional<DirectColorMasks> DirectFloatTargets(const MetalGraphicsState& state);

// Project guest channel masks onto the exact Metal attachment layout.
// This is also required before a VS or PS is submitted for compilation.
[[nodiscard]] std::optional<DirectColorMasks> DirectColors(const MetalGraphicsState& state,
                                                           bool allow_rg_zero_alpha = false,
                                                           bool allow_depth_only = false);
// Extra proof for the optional packed RG16F blend profile. Never infer a
// zero A component from the render-target write mask alone.
[[nodiscard]] bool DirectPackedRgExports(std::span<const std::uint32_t> code);

struct DirectLinkCaps {
    bool barycentrics{};
    bool primitive_id{};
    bool allow_triplet{};
    bool layer_input{};
    bool allow_rg_zero_alpha{};
    bool allow_depth_export{};
    bool allow_depth_only{};
    bool allow_eqaa{};
    bool native_first_vertex{};
    bool allow_msaa_triplet{}; // triangle gather on the 2x MSAA HDR scene
};

// Owned by the one verified VS/PS pair. No guest addresses, descriptors or
// draw arguments are retained. Keep the normal shader identity checks.
struct DirectLink {
    direct::IoState io;
    std::array<std::uint32_t,3> raw_colors{};
    std::array<std::uint32_t,4> float_info{};
    std::uint32_t extra_lds_bytes{};
    std::array<std::uint32_t,4> resources{};
    std::uint32_t vs_output_control{};
    // The shader is evaluated once at pixel center even when the render
    // target stores two fragments. Keep PSO samples distinct from IoState.
    std::uint8_t raster_samples{1};
    bool vertex_layer{};
    bool rg_zero_alpha{};
    // A maximum of 25 groups of one scalar and one double-word vector
    // instruction, two waits, one return and two optional base additions.
    std::array<std::uint32_t,80> fetch{};
    std::uint32_t fetch_words{};
    // One bit per PS input lowered from passthrough to an exact flat P0 read.
    // Preserve the guest's OFFSET[5] for draw-time control comparisons.
    std::uint32_t passthrough_p0{};
};

// Capture in the shader reader. The supplied spans must be the exact native
// code for this draw, including the original VS before any MSL conversion.
[[nodiscard]] std::optional<DirectLink> BuildDirectLink(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
    std::span<const std::uint32_t> vertex_gcn, std::span<const std::uint32_t> pixel_gcn,
    DirectLinkCaps caps, std::string& error,
    std::vector<std::uint32_t>* failed_triplet_fetch = nullptr);

// Call on the exact vertex source passed to the isolated Metal pipeline.
// Ordinary Metal post-link reflection must still verify the resources.
[[nodiscard]] bool VerifyDirectVertex(const DirectLink& link, const MetalMslSource& shader,
                                      std::string& error);

// Check on every draw, including PS resource reuse. Then prove the actual
// vertex buffer, descriptor and submitted immutable indices with Prepare.
[[nodiscard]] bool MatchesDirectLink(const DirectLink& link, const MetalShaderInputMemory& memory,
                                     const MetalGuestDraw& draw);
} // namespace metal
} // namespace armgt
