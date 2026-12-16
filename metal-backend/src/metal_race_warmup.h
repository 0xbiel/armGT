#pragma once

#include "armgt/metal_backend.hpp"
#include "metal_raster_pipeline.h"

#include <atomic>
#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace armgt {
namespace metal { class ArchiveShapes; }

// Only the immutable pipeline description crosses process boundaries. Descriptor
// checks, guest resource bindings and cube selector proofs belong to the live draw.
struct MetalRaceRecipe {
    struct Color {
        std::uint32_t format, blend, info, write_mask;
        bool operator==(const Color&) const = default;
    };
    MetalRasterStagePair stages;
    std::array<Color, kMetalColorAttachments> colors{};
    std::uint32_t depth, topology, stencil, samples;
    bool operator==(const MetalRaceRecipe&) const = default;

    static MetalRaceRecipe From(const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                                MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
                                bool stencil, NSUInteger samples,
                                const MetalVerifiedRasterPrograms* verified = nullptr);
    std::optional<MetalRasterPipeline> Replay(id<MTLDevice> device, MetalFunctionCache& functions,
                                               std::string& error, MetalPipelineArchives* archives = nullptr,
                                               MTLRenderPipelineDescriptor* __strong* captured = nullptr) const;
};

// Render thread only. PipelineShaderSets supplies the append-only canonical
// index after full code equality checks. One instance lives for that same
// backend session. It holds no guest data, shader words or Metal objects.
class MetalRasterReplayCache {
public:
    static constexpr std::size_t kSlots = 2048;
    // Returns null only when this complete lookup already ran against the
    // current publication. The pointer is valid until the next lookup.
    const MetalRaceRecipe* Lookup(std::size_t canonical, std::uint64_t publication,
                                  const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                                  MTLPixelFormat depth, MTLPrimitiveTopologyClass topology, bool stencil,
                                  NSUInteger samples, const MetalVerifiedRasterPrograms* verified = nullptr);
    // Read an existing stage pair without suppressing a future TakeLive.
    const MetalRasterStagePair* Peek(std::size_t canonical, bool flip) const;
private:
    struct Slot {
        std::optional<std::size_t> canonical;
        std::uint64_t publication{};
        MetalRaceRecipe recipe{};
    };
    std::vector<Slot> slots_;
};

class MetalRaceWarmup {
public:
    static constexpr std::size_t kSectionBudget = 128;
    static constexpr std::size_t kTransitionBudget = 128;
    // History and the current grid compete for time, but a full saved plan
    // must not push the late-arriving grid materials out of the ready set.
    static constexpr std::size_t kMaxPlan = kSectionBudget + kTransitionBudget;
    static constexpr std::size_t kMaxReady = kMaxPlan + 512;
    static std::unique_ptr<MetalRaceWarmup> Open(id<MTLDevice> device, const std::filesystem::path& directory,
                                                 const std::atomic_uint& active_compiles,
                                                 MetalRasterProgramRestore restore = nullptr,
                                                 MetalFragmentTransition transition = nullptr);
    ~MetalRaceWarmup();

    // Both paths are non-blocking with respect to speculative compilation.
    std::optional<MetalRasterPipeline> Take(const MetalRaceRecipe& recipe);
    // Only the renderer has a canonical index. Workers use Take directly.
    std::optional<MetalRasterPipeline> TakeLive(std::size_t canonical, const MetalVerifiedRasterPrograms& verified,
                                               const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                                               MTLPixelFormat depth, MTLPrimitiveTopologyClass topology,
                                               bool stencil, NSUInteger samples);
    // Optional, exact-match disk lookup for asynchronous jobs only.
    id<MTLBinaryArchive> WorkerArchive(id<MTLDevice> device, const MetalRaceRecipe& recipe,
                                       const MetalPipelineArchives* archives);
    // Worker scheduling hint only. Never grants an archive or pipeline.
    const metal::ArchiveShapes* ArchiveHints() const noexcept;
    bool CatalogCandidate(std::size_t canonical, const MetalVerifiedRasterPrograms& verified,
                          const MetalRasterPrograms& programs, const MetalRasterColorLayout& layout,
                          MTLPixelFormat depth, MTLPrimitiveTopologyClass topology, bool stencil,
                          NSUInteger samples) const;
    bool CaptureDescriptors() const;
    void Track(const MetalRaceRecipe& recipe, MetalRasterPipeline& pipeline, std::uint64_t build_ns,
               MTLRenderPipelineDescriptor* descriptor = nil);
    // The async compiler can see an upcoming material before it is drawn.
    // These predictions do not count as actual race observations.
    void Consider(const MetalRasterPipeline& pipeline, const MetalVerifiedRasterPrograms& verified,
                  const MetalGraphicsState& state) const;
    void Encoded(const MetalRasterPipeline& pipeline, std::size_t draws,
                 const MetalVerifiedRasterPrograms* verified = nullptr, const MetalGraphicsState* state = nullptr) const;
    // Called by the rendering thread before program selection. Prepared
    // programs are candidates only. The normal live matcher is authoritative.
    void MergePrograms(std::vector<MetalVerifiedRasterPrograms>& programs);
    bool Loading() const;
    bool CanReplay() const;
    std::string_view PhaseName() const;
    unsigned ReadyCount() const;
    unsigned ArchiveHits() const;

private:
    struct Impl;
    explicit MetalRaceWarmup(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace armgt
