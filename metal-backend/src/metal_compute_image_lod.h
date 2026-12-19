#pragma once

#include "armgt/metal_backend.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

// Array coordinate WorkgroupId.z + flat[dword] * scale in the compiled shader.
struct MetalComputeLayerIndex {
    std::uint32_t dword;
    std::uint32_t scale;
    bool operator==(const MetalComputeLayerIndex&) const = default;
};

// Immutable flat-buffer equality/inequality guard proven to hold on every path to an access.
struct MetalComputeFlatCondition {
    std::uint32_t dword;
    std::uint32_t value;
    bool not_equal;
    bool operator==(const MetalComputeFlatCondition&) const = default;
};

struct MetalComputeImageLod {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t level_or_dword;
    bool from_flat_buffer;
    bool write;
    std::optional<MetalComputeLayerIndex> layer;
    std::int32_t level_offset = 0;
    bool sampled = false;
    std::vector<MetalComputeFlatCondition> conditions{};
    // For OpImageSampleExplicitLod: explicit float LOD paired with a sampler descriptor.
    bool has_sampler = false;
    std::uint32_t sampler_set = 0;
    std::uint32_t sampler_binding = 0;
    float explicit_lod = 0.0f;
    bool operator==(const MetalComputeImageLod&) const = default;
};

struct MetalComputeImageMipMasks {
    std::uint32_t initialize = 0;
    std::uint32_t writeback = 0;
    bool operator==(const MetalComputeImageMipMasks&) const = default;
};

using MetalComputeSamplerLookup =
    std::function<const MetalGuestSampler*(std::uint32_t set, std::uint32_t binding)>;

// Evaluates verified accesses for one descriptor binding.
// Returns std::nullopt when the binding is unverified or any active access cannot be bounded
// within [0, min(mip_count, 32)), signaling the caller to fall back to all mip levels.
// For a verified sampled binding whose guarded accesses are all inactive for flat_words,
// returns {0, 0}.
std::optional<MetalComputeImageMipMasks> ResolveComputeImageMipMasks(
    std::span<const MetalComputeImageLod> lods, std::uint32_t descriptor_set,
    std::uint32_t descriptor_binding, bool sampled, bool writable, std::size_t mip_count,
    std::span<const std::uint32_t> flat_words,
    const MetalComputeSamplerLookup& sampler_lookup = {});

struct MetalComputeBoundSource {
    std::uint32_t dword = 0;
    bool from_ssbo = false;
    std::uint32_t descriptor_set = 0;
    std::uint32_t descriptor_binding = 0;
    std::array<std::uint32_t, 2> required_buffer_bits{};
    std::uint32_t scale = 1;
    bool operator==(const MetalComputeBoundSource&) const = default;
};

using MetalComputeSsboDwordLookup =
    std::function<std::optional<std::uint32_t>(std::uint32_t set, std::uint32_t binding, std::uint32_t dword)>;

struct MetalComputeImageCoverage {
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::array<std::uint32_t, 3> group_size{};
    std::array<std::uint32_t, 3> texels_per_thread{1, 1, 1};
    std::array<std::uint32_t, 3> group_divisor{1, 1, 1};
    unsigned dimensions = 2;
    std::optional<std::array<std::uint32_t, 3>> inclusive_bounds;
    std::optional<std::array<std::uint32_t, 3>> exclusive_bounds;
    std::array<std::optional<MetalComputeBoundSource>, 3> dynamic_inclusive_bounds{};
    std::array<std::optional<MetalComputeBoundSource>, 3> dynamic_exclusive_bounds{};
    std::optional<MetalComputeBoundSource> z_offset;
    std::optional<std::uint32_t> z_loop_exclusive_bound;
    std::array<std::uint32_t, 2> required_image_bits{};
    bool single_workgroup_only = false;
    // The generic wave interpreter has a finite block budget. Even a
    // completely covered output needs its seed if the loop could exhaust it.
    std::optional<std::uint32_t> bounded_loop_word;


    bool Covers(const MetalGuestComputeDispatch& dispatch, std::array<std::uint32_t, 3> extent,
                std::span<const std::uint32_t> flat, const MetalShadGtAuxData& aux,
                const MetalComputeSsboDwordLookup& read_ssbo = {}) const;
};

std::optional<std::vector<MetalComputeImageLod>> ResolveComputeImageLods(const MetalVerifiedShaderStage& stage,
    std::optional<MetalComputeImageCoverage>* coverage = nullptr);

std::optional<std::vector<MetalComputeImageLod>> ResolveComputeImageLods(const MetalVerifiedShaderStage& stage,
    std::vector<MetalComputeImageCoverage>* coverages);

struct MetalRasterFullscreenProof {
    bool covers_triangle3 = false;
    bool covers_strip4 = false;
    bool covers_fan4 = false;
    bool triangle3_ccw = false;
    bool strip4_ccw = false;
    bool fan4_ccw = false;
    bool uses_dynamic_buffers = false;
    bool fragment_has_discard = true;
    std::uint32_t fragment_written_locations = 0;
    std::array<std::optional<std::array<float, 4>>, 4> debug_verts{};
    std::shared_ptr<const void> cached_vertex_program;
};

struct MetalRasterDynamicBuffers {
    const MetalShadGtAuxData* aux = nullptr;
    std::uint32_t first_vertex = 0;
    std::function<std::optional<std::uint32_t>(std::uint32_t set, std::uint32_t binding, std::uint32_t dword_index)> read_dword;
    std::function<std::optional<std::uint32_t>(std::uint32_t set, std::uint32_t binding)> buffer_dwords;
};

MetalRasterFullscreenProof AnalyzeRasterFullscreenProgram(
    std::span<const std::uint32_t> vertex_spirv,
    std::span<const std::uint32_t> fragment_spirv,
    const MetalRasterDynamicBuffers* dynamic = nullptr);

MetalRasterFullscreenProof EvaluateRasterFullscreenDynamic(
    const MetalRasterFullscreenProof& base_proof,
    const MetalRasterDynamicBuffers& dynamic);

struct MetalGraphicsDynamicLod {
    enum class Kind : std::uint8_t { Float32, Uint32, Sint32 };
    enum class RoundOp : std::uint8_t { None, Round, RoundEven, Floor, Ceil, Trunc, FAbs };
    std::uint32_t buf_set = 0;
    std::uint32_t buf_binding = 0;
    std::uint32_t byte_offset = 0;
    Kind kind = Kind::Float32;
    float scale = 1.0f;
    float bias = 0.0f;
    float clamp_min = -1e30f;
    float clamp_max = 1e30f;
    RoundOp round_op = RoundOp::None;
    std::uint32_t samp_set = 0;
    std::uint32_t samp_binding = 0;
    std::uint8_t bit_offset = 0;
    std::uint8_t bit_count = 0;
    std::uint32_t vertex_stride_bytes = 0;
    std::uint32_t instance_stride_bytes = 0;
};

struct MetalGraphicsInputLod {
    std::uint32_t location = 0;
    std::uint32_t component = 0;
    float scale = 1.0f;
    float bias = 0.0f;
    float clamp_min = -1e30f;
    float clamp_max = 1e30f;
    MetalGraphicsDynamicLod::RoundOp round_op = MetalGraphicsDynamicLod::RoundOp::None;
    std::uint32_t samp_set = 0;
    std::uint32_t samp_binding = 0;
};

struct MetalVertexOutputLod {
    bool is_const = false;
    bool also_zero = false;
    float const_value = 0.0f;
    MetalGraphicsDynamicLod dynamic{};
};

struct MetalGraphicsBufferGuard {
    enum class Compare : std::uint8_t {
        FloatGreaterThanZero,
        FloatNotGreaterThanZero,
        UintNonZero,
        UintZero,
    };
    std::uint32_t buf_set = 0;
    std::uint32_t buf_binding = 0;
    std::uint32_t byte_offset = 0;
    Compare compare = Compare::UintNonZero;
    bool operator==(const MetalGraphicsBufferGuard&) const = default;
};

struct MetalGraphicsImageSampleUsage {
    std::uint32_t descriptor_set = 0;
    std::uint32_t descriptor_binding = 0;
    std::uint32_t fixed_mip_mask = 0;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> samplers{};
    std::vector<std::tuple<std::uint32_t, std::uint32_t, float>> explicit_samples{};
    std::vector<MetalGraphicsDynamicLod> dynamic_lods{};
    std::vector<MetalGraphicsInputLod> input_lods{};
    std::vector<MetalGraphicsBufferGuard> guards{};
    bool queries_mips = false;
    bool unknown_lod = false;
    std::uint32_t unknown_op = 0;
    std::uint32_t unknown_op_idx = 0;
    std::uint32_t fallback_sample_op = 0;
    std::uint32_t fallback_lod_op = 0;
    // All direct sampler pairings in descriptor set zero, including explicit
    // and dynamic LODs, regardless of which mip levels can be proven.
    MetalVerifiedShaderStage::BindingLookupCache::SamplerMask paired_samplers{};
};

const std::vector<MetalGraphicsImageSampleUsage>* GraphicsImageSampleUsage(
    const MetalVerifiedShaderStage& stage);

std::optional<MetalVertexOutputLod> ResolveVertexOutputLod(
    std::span<const std::uint32_t> vs_spirv, std::uint32_t location, std::uint32_t component);

} // namespace armgt
