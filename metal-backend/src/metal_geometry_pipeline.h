#pragma once

#include "metal_raster_pipeline.h"

#include <memory>

namespace armgt {

struct MetalVerifiedGeometryPrograms;

struct MetalGeometryDrawStatus {
    id<MTLBuffer> buffer = nil;
    NSUInteger offset = 0;

    // Read after the command buffer completes successfully.
    std::uint32_t IndexCount() const;
    std::uint32_t Error() const;
};

struct MetalGeometryBatchDraw {
    MetalTessellationBuffer assembly{};
    std::uint32_t endpoint_count = 0;
    bool cull_front = false;
    bool cull_back = false;
    bool clockwise = false;
    std::span<const MetalTessellationResource> export_resources;
    std::span<const MetalTessellationResource> geometry_resources;
    std::span<const MetalTessellationResource> fragment_resources;
    float blend_alpha = 0.0f;
    std::optional<MTLScissorRect> scissor;
    MetalDepthBiasState depth_bias{};
    bool depth_clamp = false;
};

class MetalGeometryPipeline {
public:
    ~MetalGeometryPipeline();

    [[nodiscard]] static std::unique_ptr<MetalGeometryPipeline> Create(
        id<MTLDevice> device, const MetalVerifiedGeometryPrograms& programs,
        MTLPixelFormat color_format, MTLPixelFormat depth_format,
        MetalColorPipelineState color_state, bool flip_vertex_y, MetalFunctionCache& functions,
        MetalPipelineArchives& archives, std::string& error, bool stencil = false);

    std::span<const MetalTessellationBinding> ExportBindings() const;
    std::span<const MetalTessellationBinding> GeometryBindings() const;
    std::span<const MetalTessellationBinding> FragmentBindings() const;

    // The assembly packet and guest resources must remain valid until GPU completion.
    // Decrements the remaining frame scratch budget on success. Discard commands on failure.
    [[nodiscard]] bool Encode(id<MTLCommandBuffer> commands, const MetalRasterTarget& target,
                              MetalTessellationBuffer assembly, std::uint32_t endpoint_count,
                              bool cull_front, bool cull_back, bool clockwise,
                              std::span<const MetalTessellationResource> export_resources,
                              std::span<const MetalTessellationResource> geometry_resources,
                              std::span<const MetalTessellationResource> fragment_resources,
                              std::size_t& scratch_budget, MetalGeometryDrawStatus& status,
                              std::string& error, float blend_alpha = 0.0f,
                              std::optional<MTLScissorRect> scissor = std::nullopt,
                              MetalDepthBiasState depth_bias = {},
                              bool depth_clamp = false) const;

    // Batches multiple geometry draws sharing the same pipeline and raster target into one
    // compute encoder + one render pass + one shared scratch/indirect allocation.
    [[nodiscard]] bool EncodeBatch(id<MTLCommandBuffer> commands, const MetalRasterTarget& target,
                                   std::span<const MetalGeometryBatchDraw> draws,
                                   std::size_t& scratch_budget,
                                   std::vector<MetalGeometryDrawStatus>& statuses,
                                   std::string& error) const;

    struct PrecomputedDraw {
        NSUInteger gs_offset = 0;
        NSUInteger index_offset = 0;
        NSUInteger indirect_offset = 0;
        MetalShaderBufferSizes pull_sizes{};
        MetalShaderBufferSizes fragment_sizes{};
    };
    struct PrecomputedBatch {
        id<MTLBuffer> scratch = nil;
        id<MTLBuffer> indirect = nil;
        std::vector<PrecomputedDraw> draws;
    };

    [[nodiscard]] bool ScratchBytes(std::span<const MetalGeometryBatchDraw> draws,
                                    NSUInteger& private_bytes, NSUInteger& indirect_bytes,
                                    std::string& error) const;

    struct ComputeBatch {
        const MetalGeometryPipeline& pipeline;
        std::span<const MetalGeometryBatchDraw> draws;
        NSUInteger scratch_offset;
        NSUInteger indirect_offset;
        PrecomputedBatch& output;
    };
    // Batches share read-only guest inputs and own disjoint scratch and indirect ranges.
    [[nodiscard]] static bool EncodeComputeRun(id<MTLComputeCommandEncoder> compute, NSUInteger array_length,
                                               std::span<const id<MTLTexture>> attachments,
                                               std::span<const ComputeBatch> batches,
                                               id<MTLBuffer> scratch, id<MTLBuffer> indirect,
                                               std::vector<MetalGeometryDrawStatus>& statuses,
                                               std::string& error);

    void EncodeRender(id<MTLRenderCommandEncoder> encoder, const MTLViewport& viewport,
                      id<MTLDepthStencilState> depth_state, MetalStencilReferences stencil_refs,
                      bool has_stencil, const MTLScissorRect& pass_scissor,
                      const PrecomputedBatch& precomputed,
                      std::span<const MetalGeometryBatchDraw> draws) const;

private:
    struct Impl;
    explicit MetalGeometryPipeline(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace armgt
