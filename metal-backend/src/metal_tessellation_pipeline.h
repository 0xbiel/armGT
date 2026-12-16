#pragma once

#include "metal_raster_pipeline.h"
#include "metal_shader_resources.h"
#include "armgt/metal_guest_depth.hpp"

#include <array>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace armgt {

struct MetalTessellationIndexBuffer {
    id<MTLBuffer> buffer;
    NSUInteger offset;
    MetalIndexFormat format;
    std::int32_t base_vertex;
};

enum class MetalTessellationStage { Vertex, Hull, Domain, Fragment };

struct MetalTessellationDraw {
    std::variant<std::uint32_t, MetalTessellationIndexBuffer> vertex_source;
    std::uint32_t elements_per_instance;
    std::uint32_t instance_count = 1;
    std::uint32_t first_instance = 0;
    // Each stage supplies one resource per descriptor array element in Bindings() order.
    std::array<std::span<const MetalTessellationResource>, 4> resources;
    MetalRasterFaceState faces;
    float blend_alpha = 0.0f;
    std::optional<MTLScissorRect> scissor{};
    MetalDepthBiasState depth_bias{};
    bool depth_clamp = false;
};

class MetalTessellationPipeline {
public:
    ~MetalTessellationPipeline();

    // The caller sets attachment formats, sample count, and blending on render_layout.
    [[nodiscard]] static std::unique_ptr<MetalTessellationPipeline> Create(
        id<MTLDevice> device, const MetalTessellationPrograms& programs,
        MTLRenderPipelineDescriptor* render_layout, std::string& error, MetalFunctionCache* functions = nullptr,
        MetalPipelineArchives* archives = nullptr);

    std::span<const MetalTessellationBinding> Bindings(MetalTessellationStage stage) const;
    bool UsesWritableResources() const;
    bool MatchesGuestPatchState(std::uint32_t tess_config, const MetalGuestPatchGeometry& geometry) const;

    [[nodiscard]] std::optional<NSUInteger> ScratchBytes(
        std::span<const MetalTessellationDraw> draws, std::string& error) const;

    // Scratch is a tracked buffer with a 16-byte-aligned offset, reserved until GPU completion.
    // A batch shares one render pass. Draws with writable shader resources are submitted individually.
    // The caller must discard the command buffer if encoding fails.
    [[nodiscard]] bool EncodePass(id<MTLCommandBuffer> commands, MTLRenderPassDescriptor* pass,
                                  MTLViewport viewport, id<MTLDepthStencilState> depth_state,
                                  std::span<const MetalTessellationDraw> draws,
                                  MetalTessellationBuffer scratch, std::string& error,
                                  MetalStencilReferences stencil_refs = {}) const;

    // Split compute + render encoding so consecutive tessellation pipelines targeting the same
    // attachments can share one MTLComputeCommandEncoder and one MTLRenderCommandEncoder.
    struct PreparedDraw {
        MetalTessellationDrawPlan dispatch;
        NSUInteger local_offset;
        NSUInteger hull_offset;
        NSUInteger patch_offset;
        NSUInteger factor_offset;
        std::array<MetalShaderBufferSizes, 4> sizes{};
        std::uint32_t vertex_origin;
    };
    using PreparedBatch = std::vector<PreparedDraw>;
    [[nodiscard]] bool DomainWritesLayer() const;
    [[nodiscard]] bool PrepareBatch(MTLRenderPassDescriptor* pass,
                                    std::span<const MetalTessellationDraw> draws,
                                    MetalTessellationBuffer scratch, PreparedBatch& prepared,
                                    std::string& error) const;
    // One instance per compute encoder. Each dispatch captures the current bindings.
    struct ComputeState {
        __unsafe_unretained id<MTLComputeCommandEncoder> encoder;
        __unsafe_unretained id<MTLComputePipelineState> pipeline = nil;
        std::array<MetalRasterEncoderState::BoundBuf, 31> buffers{};
        std::array<__unsafe_unretained id<MTLTexture>, 128> textures{};
        std::array<__unsafe_unretained id<MTLSamplerState>, 16> samplers{};
        std::optional<MetalShaderBufferSizes> sizes;

        void SetBuffer(__unsafe_unretained id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot);
        void SetPipeline(__unsafe_unretained id<MTLComputePipelineState> next);
    };
    void EncodeLocal(ComputeState& compute, id<MTLBuffer> scratch,
                     std::span<const MetalTessellationDraw> draws, const PreparedBatch& prepared) const;
    void EncodeHull(ComputeState& compute, id<MTLBuffer> scratch,
                    std::span<const MetalTessellationDraw> draws, const PreparedBatch& prepared) const;
    void EncodeRender(id<MTLRenderCommandEncoder> render,
                      MTLViewport viewport, id<MTLDepthStencilState> depth_state,
                      MTLScissorRect pass_scissor, bool has_stencil,
                      std::span<const MetalTessellationDraw> draws,
                      const PreparedBatch& batch,
                      MetalTessellationBuffer scratch,
                      MetalStencilReferences stencil_refs = {}) const;

private:
    struct Impl;
    explicit MetalTessellationPipeline(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

} // namespace armgt
