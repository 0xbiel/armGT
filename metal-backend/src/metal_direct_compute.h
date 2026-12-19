#pragma once

#include "metal_compute_image_lod.h"

#include <armgt/metal_backend.hpp>
#include <armgt/metal_tessellation_shader.hpp>

#include <utility>
#include <vector>

namespace armgt {

struct GuestMemoryRange;

void ProbeMetalDirectReduction(const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
                               const GuestMemoryMap& memory, const std::function<bool(GuestMemoryRange)>& readable);

struct MetalDirectComputeOptions {
    bool record_math = true;
    bool store_coverage = false;
    bool linear_depth = false;
    bool filtered_mips = false;
    bool wave_reduction = false;
    bool depth_coverage = false;
    bool mip_tail = false;
    bool cube_copy = false;
    bool cube_filter = false;
    bool cube_convolve = false;
    bool sky = false;
    bool volume_filter = false;
    bool volume_seed = false;
    bool volume_light = false;
    bool visibility = false;
    bool visibility_batches = false;
    bool color_lut = false;
};

// Only kernels which read group IDs dynamically can opt out of the
// normal fixed-ID specialization. Use the same grid proof on cache hits.
using MetalDirectComputeGridCheck = bool (*)(const MetalGuestComputeDispatch&);

struct MetalDirectComputeOverwrite {
    MetalComputeImageLod lod;
    MetalComputeImageCoverage coverage;
    std::vector<std::pair<MetalComputeImageLod, MetalComputeImageCoverage>> additional{};
    MetalDirectComputeGridCheck matches_grid = nullptr;
};
[[nodiscard]] MetalDirectComputeOptions MetalDirectComputeEnvironment();

// Compile the immutable guest snapshot to a native Metal kernel. The returned
// stage owns its binding proofs. Live descriptors are checked again for every
// dispatch, including pipeline cache hits.
[[nodiscard]] std::optional<MetalVerifiedComputeProgram> CompileMetalDirectCompute(
    const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
    MetalTessellationMslStage& msl, std::string& error, const MetalShaderInputReader& read = {},
    bool liverpool_raw_buffers = false, MetalDirectComputeOptions options = MetalDirectComputeEnvironment(),
    std::optional<MetalDirectComputeOverwrite>* overwrite = nullptr);

} // namespace armgt
