#pragma once

#include "armgt/metal_color_surface.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_depth.hpp"
#include "metal_color_blend.h"
#include "metal_raster_shader.h"
#include "metal_shader_resources.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace armgt {

class MetalFunctionCache;
class MetalPipelineArchives;
class MetalRaceWarmup;
namespace metal { class DirectVertexLoad; }
struct MetalRaceObservation;
struct RasterSelectorProofs;

struct MetalRasterUniformSlot {
    std::uint32_t descriptor_set;
    std::uint32_t binding;
};

struct MetalRasterMslPrograms {
    MetalMslSource vertex;
    MetalMslSource fragment;
    std::optional<MetalRasterUniformSlot> fragment_uniform;
};

[[nodiscard]] std::optional<MetalRasterMslPrograms> PrepareMetalRasterPrograms(
    const MetalRasterPrograms& programs, std::string& error);

enum class MetalRasterLoad { Clear, Load, DontCare };

inline constexpr std::size_t kMetalColorAttachments = kMetalColorTargetCount;

struct MetalRasterColorAttachment {
    id<MTLTexture> texture = nil;
    MetalColorSlices slices;
    MetalRasterLoad load = MetalRasterLoad::Clear;
    MTLClearColor clear_color{};
};

struct MetalRasterColorLayoutSlot {
    MTLPixelFormat format = MTLPixelFormatInvalid;
    MetalColorPipelineState state;
    auto operator<=>(const MetalRasterColorLayoutSlot&) const = default;
};

using MetalRasterColorLayout = std::array<MetalRasterColorLayoutSlot, kMetalColorAttachments>;
using MetalRasterColorFormats = std::array<MTLPixelFormat, kMetalColorAttachments>;

[[nodiscard]] bool DirectPrimaryWriteMask(const MetalDirectFragment& fragment,
                                          const MetalRasterColorLayout& colors, bool native_vertex);
[[nodiscard]] bool DirectEqaaPipeline(const MetalDirectFragment& fragment, const MetalRasterColorLayout& colors,
                        MTLPixelFormat depth, bool stencil);

struct MetalRasterColorAttachmentView {
    __unsafe_unretained id<MTLTexture> texture = nil;
    MetalColorSlices slices{};
    MetalRasterLoad load = MetalRasterLoad::Clear;
};

// A fullscreen draw is clipped to the intersection of its attachments. A
// per-surface overwrite proof cannot discard pixels outside that intersection.
struct MetalColorRenderArea {
    std::uint32_t width = 0, height = 0;
    bool mixed = false;

    void Include(std::uint32_t w, std::uint32_t h) noexcept {
        mixed |= width && (width != w || height != h);
        if (!width || w < width) width = w;
        if (!height || h < height) height = h;
    }

    std::optional<std::uint32_t> OverwriteRows(std::uint32_t w, std::uint32_t h,
                                                std::optional<std::uint32_t> rows) const noexcept {
        return w == width && h == height ? rows : std::nullopt;
    }
};

struct MetalRasterTarget {
    id<MTLTexture> color;
    id<MTLTexture> depth;
    MTLClearColor clear_color{};
    double clear_depth = 1.0;
    MetalRasterLoad color_load = MetalRasterLoad::Clear;
    MetalRasterLoad depth_load = MetalRasterLoad::Clear;
    id<MTLDepthStencilState> depth_state = nil;
    MetalDepthSlices depth_slices;
    bool depth_write = false;
    bool depth_raw_write = false;
    std::optional<MTLViewport> viewport;
    MetalColorSlices color_slices;
    std::array<MetalRasterColorAttachment, kMetalColorAttachments - 1> extra_colors{};
    id<MTLTexture> stencil = nil;
    MetalDepthSlices stencil_slices;
    MetalStencilReferences stencil_refs;
    bool stencil_write = false;
    std::uint32_t render_width = 0;
    std::uint32_t render_height = 0;
    // Optional coverage storage for a single-sampled color resolve destination.
    id<MTLTexture> multisample_color = nil;

    MetalRasterColorAttachment ColorAttachment(std::size_t slot) const;
    // A deferred full overwrite leaves its color attachment without a writer.
    // Use the target's normal clear value only for those discarded attachments.
    void ClearDiscardedColors() noexcept {
        if (color && color_load == MetalRasterLoad::DontCare) color_load = MetalRasterLoad::Clear;
        for (auto& extra : extra_colors) {
            if (extra.texture && extra.load == MetalRasterLoad::DontCare) extra.load = MetalRasterLoad::Clear;
        }
    }

    MetalRasterColorAttachmentView ColorAttachmentView(std::size_t slot) const noexcept {
        if (slot == 0) return {color, color_slices, color_load};
        const auto& extra = extra_colors[slot - 1];
        return {extra.texture, extra.slices, extra.load};
    }
    id<MTLTexture> ExtentTexture() const;
};

MTLRenderPassDescriptor* MakeMetalRasterPass(const MetalRasterTarget& target, id<MTLDevice> device,
                                             MTLPixelFormat color_format, MTLPixelFormat depth_format,
                                             std::string& error);
MTLRenderPassDescriptor* MakeMetalRasterPass(const MetalRasterTarget& target, id<MTLDevice> device,
                                             const MetalRasterColorFormats& color_formats,
                                             MTLPixelFormat depth_format, std::string& error);
MTLScissorRect MetalRasterPassScissor(MTLRenderPassDescriptor* pass);
struct MetalDepthBiasState {
    bool enabled = false;
    float constant = 0.0f;
    float slope = 0.0f;
    float clamp = 0.0f;
    bool operator==(const MetalDepthBiasState&) const = default;
};
MTLScissorRect ResolveMetalGuestScissor(const MetalGraphicsState& state, MTLScissorRect pass_bounds);
MetalDepthBiasState ResolveMetalDepthBias(const MetalGraphicsState& state);
bool ResolveMetalDepthClamp(const MetalGraphicsState& state);
id<MTLDepthStencilState> CreateMetalDepthState(id<MTLDevice> device, MetalDepthCompare compare,
                                               bool write, const std::optional<MetalStencilState>& stencil = {});
[[nodiscard]] id<MTLTexture> MakeMetalSampledDepthView(id<MTLCommandBuffer> commands, id<MTLTexture> source,
    const MetalGuestSampledDepth& sample, std::size_t& remaining, std::string& error);
void ConfigureDirectQuadRaster(MTLRenderPipelineDescriptor* descriptor);
void SetMetalRasterFaces(id<MTLRenderCommandEncoder> encoder, MetalRasterFaceState faces,
                         MTLScissorRect scissor);

struct MetalRasterIndexBuffer {
    MetalIndexedTriangles draw;
    id<MTLBuffer> buffer;
    NSUInteger offset = 0;
    id<MTLBuffer> indirect_buffer = nil;
    NSUInteger indirect_offset = 0;
};

struct MetalRasterUniformBuffer {
    std::uint32_t descriptor_set;
    std::uint32_t binding;
    id<MTLBuffer> buffer;
    NSUInteger offset;
    NSUInteger length;
};

struct MetalRasterQuad {
    id<MTLBuffer> factors = nil;
    NSUInteger offset = 0;
    std::uint32_t patches = 0;
};

struct MetalRasterDraw {
    std::variant<MetalTriangleList, MetalRasterIndexBuffer> geometry;
    std::optional<MetalRasterUniformBuffer> uniform;
    std::array<std::span<const MetalTessellationResource>, 2> resources{};
    std::array<std::span<const MetalFastResource>, 2> fast_resources{};
    MetalRasterFaceState faces;
    float blend_alpha = 0.0f;
    std::optional<MTLScissorRect> scissor{};
    MetalDepthBiasState depth_bias{};
    bool depth_clamp = false;
    MetalRasterQuad quad{};
};

// Each fast resource span must point into stages (including aliases to an
// earlier draw in the batch). Swapping the entire batch preserves those spans.
struct MetalRasterBatch {
    using Stages = std::array<std::vector<MetalFastResource>, 2>;
    std::vector<MetalRasterDraw> draws;
    std::vector<Stages> stages;
    void Reset(std::size_t count);
};

// One producer, one encoder at a time. Submit only the worker's own batch.
// The encoder and pipeline layouts must survive until Finish, which hands the
// encoder back to the caller for other draws or endEncoding.
class MetalRasterWorker {
public:
    MetalRasterWorker();
    ~MetalRasterWorker();
    MetalRasterWorker(const MetalRasterWorker&) = delete;
    MetalRasterWorker& operator=(const MetalRasterWorker&) = delete;

    MetalRasterBatch batch;
    void Finish();
    void Shutdown();
    [[nodiscard]] bool Active() const;

private:
    friend class MetalRasterPipeline;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::size_t pass_draws_ = 0;
};

struct MetalRasterEncoderState {
    struct BoundBuf {
        __unsafe_unretained id<MTLBuffer> buf = nil;
        NSUInteger off = 0;
    };
    __unsafe_unretained id<MTLRenderPipelineState> pipeline = nil;
    __unsafe_unretained id<MTLDepthStencilState> depth_state = nil;
    bool has_stencil_refs = false;
    std::uint32_t stencil_front = 0;
    std::uint32_t stencil_back = 0;
    bool has_viewport = false;
    MTLViewport viewport{};
    std::optional<float> blend_alpha;
    std::optional<MetalDepthBiasState> depth_bias;
    std::optional<bool> depth_clamp;
    std::optional<MetalRasterFaceState> faces;
    std::optional<MTLScissorRect> scissor;
    std::array<BoundBuf, 31> vs_bufs{};
    std::array<BoundBuf, 31> fs_bufs{};
    std::array<__unsafe_unretained id<MTLTexture>, 31> vs_texs{};
    std::array<__unsafe_unretained id<MTLTexture>, 31> fs_texs{};
    std::array<__unsafe_unretained id<MTLSamplerState>, 16> vs_samps{};
    std::array<__unsafe_unretained id<MTLSamplerState>, 16> fs_samps{};
    BoundBuf fs_uniform{};
    bool has_vs_sizes = false;
    bool has_fs_sizes = false;
    MetalShaderBufferSizes vs_sizes{};
    MetalShaderBufferSizes fs_sizes{};
    // Cached root attachment textures for the current target so consecutive batches in the
    // same render pass avoid redundant Obj-C parentTexture walks.
    bool has_att_roots = false;
    std::array<__unsafe_unretained id<MTLTexture>, kMetalColorAttachments + 2> att_keys{};
    std::array<__unsafe_unretained id<MTLTexture>, kMetalColorAttachments + 2> att_roots{};
    std::size_t att_root_count = 0;
};

class MetalRasterPipeline {
public:
    // Uses Vulkan positive-height viewport coordinates.
    [[nodiscard]] static std::optional<MetalRasterPipeline> Create(
        id<MTLDevice> device, const MetalRasterPrograms& programs, MTLPixelFormat color_format,
        std::string& error, MTLPixelFormat depth_format = MTLPixelFormatDepth32Float,
        MetalColorPipelineState color_state = {},
        MTLPrimitiveTopologyClass topology_class = MTLPrimitiveTopologyClassTriangle,
        bool stencil = false, NSUInteger sample_count = 1);

    [[nodiscard]] static std::optional<MetalRasterPipeline> Create(
        id<MTLDevice> device, const MetalRasterPrograms& programs, const MetalRasterColorLayout& color_layout,
        std::string& error, MTLPixelFormat depth_format = MTLPixelFormatDepth32Float,
        MTLPrimitiveTopologyClass topology_class = MTLPrimitiveTopologyClassTriangle,
        bool stencil = false, MetalFunctionCache* functions = nullptr, NSUInteger sample_count = 1,
        MetalPipelineArchives* archives = nullptr, MetalRaceWarmup* race = nullptr);

    // Supply either legacy vertex SPIR-V or a preverified native AIR vertex.
    // Both paths reflect the actual pair before exposing a pipeline.
    [[nodiscard]] static std::optional<MetalRasterPipeline> CreateDirect(
        id<MTLDevice> device, std::span<const std::uint32_t> vertex_spirv, bool flip,
        MetalDirectFragment fragment, const MetalRasterColorLayout& layout, MTLPixelFormat depth,
        bool stencil, MetalFunctionCache& isolated_functions, std::string& error,
        const MetalDirectAir* native_vertex = nullptr, const metal::DirectVertexLoad* vertex_load = nullptr,
        MTLPrimitiveTopologyClass topology = MTLPrimitiveTopologyClassTriangle);

    // Only the stage-cache hit path is allowed here. Never wait for live compilation.
    [[nodiscard]] static std::optional<MetalRasterPipeline> Replay(
        id<MTLDevice> device, const MetalRasterStagePair& stages, const MetalRasterColorLayout& layout,
        std::string& error, MTLPixelFormat depth, MTLPrimitiveTopologyClass topology, bool stencil,
        MetalFunctionCache& isolated_functions, NSUInteger samples,
        MetalPipelineArchives* archives = nullptr, MTLRenderPipelineDescriptor* __strong* captured = nullptr);

    std::span<const MetalTessellationBinding> VertexBindings() const { return guest_stages_[0].bindings; }
    std::span<const MetalTessellationBinding> FragmentBindings() const { return guest_stages_[1].bindings; }
    RasterSelectorProofs& SelectorProofs(RasterSelectorProofs& fallback) const;

    // The caller retains buffer contents until completion and requests Load for existing contents.
    [[nodiscard]] bool Encode(id<MTLCommandBuffer> command_buffer, const MetalRasterTarget& target,
                              MetalTriangleList triangles, std::string& error,
                              std::optional<MetalRasterUniformBuffer> uniform = std::nullopt) const;
    [[nodiscard]] bool EncodePass(id<MTLCommandBuffer> command_buffer, const MetalRasterTarget& target,
                                  std::span<const MetalRasterDraw> draws, std::string& error) const;
    [[nodiscard]] bool EncodeDraws(id<MTLRenderCommandEncoder> encoder, const MetalRasterTarget& target,
                                   MTLScissorRect pass_scissor,
                                   std::span<const MetalRasterDraw> draws, std::string& error,
                                   bool trusted_device = false,
                                   MetalRasterEncoderState* encoder_state = nullptr,
                                   MetalRasterWorker* worker = nullptr) const;
    const MetalRasterColorFormats& ColorFormats() const { return color_formats_; }
    MTLPixelFormat DepthFormat() const { return depth_format_; }
    bool HasStencil() const { return stencil_; }
    std::uint32_t PixelSamplers() const { return pixel_samplers_; }
    NSUInteger SampleCount() const { return sample_count_; }

private:
    friend class MetalRaceWarmup;
    std::shared_ptr<MetalRaceObservation> race_use_;
    bool race_prepared_ = false;
    static std::optional<MetalRasterPipeline> Build(
        id<MTLDevice> device, const MetalRasterPrograms& programs, const MetalRasterColorLayout& color_layout,
        std::string& error, MTLPixelFormat depth_format, MTLPrimitiveTopologyClass topology_class, bool stencil,
        MetalFunctionCache* functions, NSUInteger sample_count, MetalPipelineArchives* archives,
        std::optional<MetalGuestRasterMslPrograms> guest, MTLRenderPipelineDescriptor* __strong* captured = nullptr,
        bool isolated_fragment = false, id<MTLFunction> native_fragment = nil,
        id<MTLFunction> native_vertex = nil);

    struct FragmentUniform {
        std::uint32_t descriptor_set;
        std::uint32_t binding;
        NSUInteger size = 0;
        NSUInteger alignment = 0;
    };

    struct GuestStage {
        MetalShaderStageLayout layout;
        std::vector<MetalTessellationBinding> bindings;
    };

    MetalRasterPipeline(id<MTLRenderPipelineState> pipeline, id<MTLDepthStencilState> depth_state,
                        MetalRasterColorFormats color_formats, MTLPixelFormat depth_format, bool stencil, NSUInteger sample_count,
                        std::optional<FragmentUniform> fragment_uniform,
                        std::array<GuestStage, 2> guest_stages, bool quad_domain);
    [[nodiscard]] bool ValidateDraw(const MetalRasterDraw& draw, std::string& error,
                                    bool trusted_device = false) const;

    id<MTLRenderPipelineState> pipeline_;
    id<MTLDepthStencilState> depth_state_;
    MetalRasterColorFormats color_formats_;
    MTLPixelFormat depth_format_;
    bool stencil_, quad_domain_;
    std::uint32_t pixel_samplers_ = 0;
    NSUInteger sample_count_;
    std::optional<FragmentUniform> fragment_uniform_;
    std::array<GuestStage, 2> guest_stages_;
};

} // namespace armgt
