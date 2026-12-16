#pragma once

#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_msl_source.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt {

enum class MetalPatchTopology { Triangle, Quad };
enum class MetalPatchPartition { Integer, FractionalEven, FractionalOdd };
enum class MetalPatchWinding { Clockwise, CounterClockwise };

struct MetalTessellationPrograms {
    std::span<const std::uint32_t> vertex;
    std::span<const std::uint32_t> hull;
    std::span<const std::uint32_t> domain;
    std::span<const std::uint32_t> fragment;
    std::uint32_t input_control_points;
    std::optional<MetalIndexFormat> index_format;
    bool flip_vertex_y = true;
};

enum class MetalTessellationResourceKind {
    UniformBuffer, StorageBuffer, PushConstants, Texture, StorageTexture, Sampler, SampledTexture,
};

struct MetalTessellationBinding {
    MetalTessellationResourceKind kind;
    std::uint32_t descriptor_set;
    std::uint32_t descriptor_binding;
    std::uint32_t metal_index;
    std::optional<std::uint32_t> sampler_index;
    std::uint32_t count;
    bool shadgt_aux_data = false;
    bool writable = false;
    bool runtime_array_at_zero = false;
};

struct MetalTessellationMslStage {
    MetalMslSource shader;
    std::vector<MetalTessellationBinding> resources;
    bool uses_buffer_sizes;
};

struct MetalTessellationMslPrograms {
    MetalTessellationMslStage vertex;
    MetalTessellationMslStage hull;
    MetalTessellationMslStage domain;
    MetalTessellationMslStage fragment;
    MetalPatchTopology topology;
    MetalPatchPartition partition;
    MetalPatchWinding winding;
    std::uint32_t input_control_points;
    std::uint32_t output_control_points;
    std::uint32_t vertex_control_point_stride;
    std::uint32_t hull_control_point_stride;
    std::uint32_t patch_constant_stride;
    bool domain_reads_patch_constants;
    bool domain_writes_layer = false;
};

// Separate Metal buffer indices used by the selected SPIRV-Cross lowering.
struct MetalTessellationBufferSlots {
    static constexpr std::uint32_t index = 21;
    static constexpr std::uint32_t control_point_input = 22;
    static constexpr std::uint32_t patch_constant_input = 23;
    static constexpr std::uint32_t sizes = 25;
    static constexpr std::uint32_t factors = 26;
    static constexpr std::uint32_t patch_constant_output = 27;
    static constexpr std::uint32_t control_point_output = 28;
    static constexpr std::uint32_t hull_parameters = 29;
};

struct MetalTessellationDrawPlan {
    std::uint32_t vertex_threads_x;
    std::uint32_t vertex_threads_y;
    std::uint32_t vertex_group_width;
    std::uint32_t hull_threads;
    std::uint32_t hull_group_width;
    std::uint32_t patch_count;
    std::uint32_t tessellation_factor_stride;
    std::uint64_t vertex_output_bytes;
    std::uint64_t hull_output_bytes;
    std::uint64_t patch_constant_bytes;
    std::uint64_t tessellation_factor_bytes;
};

[[nodiscard]] bool MatchesMetalGuestPatchState(const MetalTessellationMslPrograms& programs,
                                                std::uint32_t tess_config,
                                                const MetalGuestPatchGeometry& geometry);

// Both compute stages use exact, non-uniform Metal dispatches.
[[nodiscard]] std::optional<MetalTessellationDrawPlan> PlanMetalTessellationDraw(
    const MetalTessellationMslPrograms& programs, std::uint32_t elements_per_instance,
    std::uint32_t instance_count, std::uint32_t vertex_simd_width, std::uint32_t hull_simd_width,
    std::uint32_t hull_max_threads, std::uint64_t max_buffer_length, std::string& error);

// The local, hull, and domain programs use shadGT's packed float4 control-point ABI.
[[nodiscard]] std::optional<MetalTessellationMslPrograms> PrepareMetalTessellationPrograms(
    const MetalTessellationPrograms& programs, std::string& error);

} // namespace armgt
