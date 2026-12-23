#pragma once

#include "armgt/metal_tessellation_shader.hpp"

#include <filesystem>
#include <functional>

namespace armgt {

inline constexpr char kUnsupportedGraphicsWrite[] = "Guest graphics shader requires a writable storage buffer";

namespace metal {
struct FragmentLookup;
}

// Loads and enables append-on-miss persistence for SPIR-V -> MSL stage translations.
void OpenMetalSpirvMslCache(const std::filesystem::path& directory, bool read_only = false,
                           const std::filesystem::path& raster_seed = {});

// Visit previously recorded guest kernels in file order, outside the cache lock.
// Return false from the visitor to cancel a background warmup.
void VisitCachedMetalComputeShaders(const std::function<bool(const MetalMslSource&)>& visitor);

struct MetalRasterPrograms {
    std::span<const std::uint32_t> vertex;
    std::span<const std::uint32_t> fragment;
    bool guest_bindings = false;
    bool flip_vertex_y = true;
    const metal::FragmentLookup* fragment_lookup = nullptr;
};

struct MetalGuestRasterMslPrograms {
    MetalTessellationMslStage vertex;
    std::optional<MetalTessellationMslStage> fragment;
    std::uint32_t fragment_color_outputs = 0; // One bit per primary color location.
    bool fragment_dual_source = false;
};

// Keys reuse the stage store's two hashes, word count and translation options.
// Only stage metadata travels in the replay manifest, never shader source.
struct MetalRasterStageId {
    std::uint64_t h1 = 0;
    std::uint64_t h2 = 0;
    std::uint32_t words = 0;
    std::uint32_t kind_extra = 0;

    bool operator==(const MetalRasterStageId&) const = default;
};

struct MetalRasterStagePair {
    MetalRasterStageId vertex;
    MetalRasterStageId fragment;
    bool operator==(const MetalRasterStagePair&) const = default;
};
[[nodiscard]] MetalRasterStagePair IdentifyRasterStages(const MetalRasterPrograms& programs);
[[nodiscard]] bool RasterStagesOnDisk(const MetalRasterStagePair& stages);
[[nodiscard]] std::optional<MetalGuestRasterMslPrograms> FindRecordedRasterStages(
    const MetalRasterStagePair& stages);

struct MetalGeometryMslPrograms {
    MetalTessellationMslStage export_stage;
    MetalTessellationMslStage geometry_stage;
    MetalGuestRasterMslPrograms raster;
};

struct MetalVerifiedGeometryPrograms;

[[nodiscard]] std::optional<MetalGuestRasterMslPrograms> PrepareMetalGuestRasterPrograms(
    const MetalRasterPrograms& programs, std::string& error);

[[nodiscard]] std::optional<MetalTessellationMslStage> PrepareCompanionFragmentStage(
    std::span<const std::uint32_t> words);

[[nodiscard]] std::optional<MetalGeometryMslPrograms> PrepareMetalGeometryPrograms(
    const MetalVerifiedGeometryPrograms& programs, bool flip_vertex_y, std::string& error);

[[nodiscard]] std::optional<MetalTessellationMslStage> PrepareMetalGuestComputeStage(
    std::span<const std::uint32_t> spirv, std::string& error);

// Runs the memoized SPIR-V preprocessing/optimization for `words` so a later translation
// of the same stage on the render thread skips it. Thread-safe; for worker threads.
void WarmMetalSpirvTranslation(std::span<const std::uint32_t> words);

class MetalSpirvCompiler;

[[nodiscard]] bool ValidateMetalRasterVertex(const MetalSpirvCompiler& shader, std::string& error);
[[nodiscard]] std::optional<bool> CheckMetalRasterFragmentColor(const MetalSpirvCompiler& shader,
                                                                 bool guest, std::string& error);

} // namespace armgt
