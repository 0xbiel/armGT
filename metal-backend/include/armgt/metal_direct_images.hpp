#pragma once

#include <armgt/direct/bind.hpp>
#include <armgt/metal_backend.hpp>
#include <armgt/metal_tessellation_shader.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

// The native parameter can differ from its upload backing. In particular,
// a cube backing is a complete 2D array with six consecutive faces per cube.
struct MetalDirectImageShape {
    direct::ImageKind kind{};
    direct::ImageScalar scalar{};
    MetalGuestTextureFormat format{};
    std::array<MetalGuestSwizzle, 4> swizzle{};
    std::uint32_t width{}, height{}, depth{}, levels{}, layers{}, samples{};
    bool operator==(const MetalDirectImageShape&) const = default;
};

struct MetalDirectImageRequirement {
    std::array<std::uint32_t, 8> words{};
    MetalDirectImageShape native{}; // layers counts cubes for Cube/CubeArray
    MetalGuestTextureType backing{};
    std::uint64_t address{};
    // Depth array stride comes from the live depth producer, not the T#.
    // A zero span here never proves residency or backing ownership.
    std::uint64_t guest_bytes{};
    std::uint32_t first_layer{}, backing_layers{};
    bool array{}, comparison{}, status{};
    bool lod_warning{}, prt{};
    // Runtime status comes from sparse_sample_compare. This never asserts
    // a known-zero VGPR and is valid only after Direct's observation proof.
    bool sparse_depth_status{};
    // Set only after checking every use in the actual fragment. The raw
    // words, guest byte span and backing_layers retain the full descriptor.
    bool first_cube_only{};
    [[nodiscard]] std::uint32_t UploadLayers() const noexcept {
        if (!first_cube_only) return backing_layers;
        const auto first = words[5] & 8191u, last = (words[5] >> 13) & 8191u;
        const auto logical = 6u * ((words[4] & 8191u) + 1);
        return native.kind == direct::ImageKind::CubeArray && native.layers == 1 &&
               backing == MetalGuestTextureType::Texture2DArray && (words[3] >> 28) == 11 &&
               !array && !comparison && !status && !prt && !sparse_depth_status &&
               first_layer == first && first < last && !(first % 6) && last + 1 == logical &&
               backing_layers == logical - first && backing_layers > 6 ? 6u : 0u;
    }

    // ABI and transfer extent only. No mapping, view or draw guarantees.
    [[nodiscard]] bool FullColorPrtShape() const noexcept;
    [[nodiscard]] const char* ColorPrtRejection() const noexcept;
};
[[nodiscard]] bool MetalDirectPrtColorEnabled() noexcept;
[[nodiscard]] bool MetalDirectPixelRepeatEligible(const direct::FragmentInfo&) noexcept;
[[nodiscard]] bool MetalDirectPixelRepeat(const direct::FragmentInfo&,
                                          std::span<const std::uint32_t> users) noexcept;

// A current, hazard-free producer must cover every sampled level and layer.
// A constant status requires full residency and, for LWE, no LOD warning.
// Sparse D16 instead requires identical page maps and verified tap semantics.
// PRT requires opt-in and a successful proof even without TFE. Never
// carry the result across a mapping, renderer write, pass or epoch change.
using MetalDirectStatusProof = std::function<bool(const MetalDirectImageRequirement&)>;

struct MetalDirectImageOptions {
    bool allow_resident_prt{};
    // Use the conservative default when the compile callback only knows
    // comparison and DA. MakeMetalDirectImagePlan derives actual uses.
    bool tfe{true}, lwe{true};
    // Allow compilation of a sparse ABI. The compiler proves status uses.
    // The draw still requires an independent current-page and sampler proof.
    bool sparse_depth_status{};
    // Read-only 2D R8_UNORM used solely as an inactive depth comparison.
    bool null_depth_comparison{};
    // Allow exact all-zero descriptors or the independently verified
    // non-array R8 feedback pattern. Still checked at every draw.
    bool null_images{};
    // Permit a BC7 texture2d<float> interface without promising any
    // residency status. StageColorPrt and Ready are mandatory at draw time.
    bool defer_prt_color{};
    // Optional static rejection label, cleared on success. No descriptor data.
    const char** rejection{};
};

[[nodiscard]] std::optional<direct::ImageView> ResolveMetalDirectImage(
    const direct::ResolvedResource&, bool comparison, bool array,
    const MetalDirectStatusProof& = {}, MetalDirectImageOptions = {});

struct MetalDirectImagePlan {
    std::vector<MetalVerifiedShaderImage> images;
    std::vector<MetalVerifiedShaderSampler> samplers;
    // Texture and sampler resource rows only. descriptor_binding is an index
    // into FragmentInfo::bindings and metal_index is the native slot.
    std::vector<MetalTessellationBinding> resources;
    std::vector<MetalDirectImageRequirement> requirements; // in images order
    std::vector<std::array<std::uint32_t, 4>> sampler_words;
    std::vector<std::uint16_t> paired_samplers; // by image, bit per native sampler
    std::vector<direct::Resource> provenance; // in resources order
    std::uint32_t resource_count{};
    struct Omitted {
        std::uint32_t index{}, slot{};
        direct::Resource source;
        std::array<std::uint32_t, 8> words{};
        direct::InactiveImage inactive{};
    };
    std::vector<Omitted> omitted; // still verified every draw

    // Re-check current provenance, descriptor words and any residency proofs.
    // A miss requires a fresh plan or ordinary compilation before encoding.
    [[nodiscard]] bool Matches(const direct::BindingPlan&, const MetalDirectStatusProof& = {}) const;
    // Fast path when caller already proved this plan was built from the same
    // immutable FragmentInfo and bound was produced by ResolveBindings on it.
    [[nodiscard]] bool MatchesCached(const direct::BindingPlan&, const MetalDirectStatusProof& = {}) const;
};

// Optional rejection is a static diagnostic label. It never contains guest data.
[[nodiscard]] std::optional<MetalDirectImagePlan> MakeMetalDirectImagePlan(
    const direct::FragmentInfo&, const direct::BindingPlan&,
    const MetalDirectStatusProof& = {}, bool allow_resident_prt = false, const char** rejection = nullptr);

} // namespace armgt
