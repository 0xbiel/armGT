#include "metal_geometry_pipeline.h"

#include "armgt/metal_backend.hpp"
#include "metal_geometry_compact_source.h"
#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace armgt {
namespace {

constexpr std::uint32_t kWorkgroupWidth = 64;
constexpr std::uint32_t kMaxEndpoints = 8192;
constexpr NSUInteger kScratchAlignment = 16;
constexpr auto kReflection = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

struct IndexedDraw {
    MTLDrawIndexedPrimitivesIndirectArguments arguments;
    std::uint32_t error;
};
static_assert(offsetof(IndexedDraw, error) == 20 && sizeof(IndexedDraw) == 24);

struct CompactParams {
    std::uint32_t primitive_count;
    std::uint32_t record_stride;
    std::uint32_t max_vertices;
    std::uint32_t max_indices;
    std::uint32_t component_count;
    std::uint32_t layer_component;
    std::uint32_t target_layers;
    std::uint32_t assembly_dwords;
    std::uint32_t geometry_dwords;
    std::uint32_t output_dwords;
};
static_assert(sizeof(CompactParams) == 40);

struct GuestStage {
    MetalShaderStageLayout layout;
    std::vector<MetalTessellationBinding> bindings;
};

std::optional<NSUInteger> TakeInternalBinding(MetalTessellationMslStage& msl, std::uint32_t descriptor,
                                             bool writable, std::string& error) {
    const auto binding = std::ranges::find_if(msl.resources, [descriptor](const auto& resource) {
        return resource.descriptor_set == 0 && resource.descriptor_binding == descriptor;
    });
    if (!msl.uses_buffer_sizes || binding == msl.resources.end() ||
        binding->kind != MetalTessellationResourceKind::StorageBuffer || binding->count != 1 ||
        binding->writable != writable || binding->metal_index >= MetalShaderBufferSizes{}.size() ||
        binding->metal_index == MetalTessellationBufferSlots::sizes) {
        error = "Invalid Metal geometry internal storage binding " + std::to_string(descriptor);
        return std::nullopt;
    }
    const auto slot = binding->metal_index;
    msl.resources.erase(binding);
    return slot;
}

bool ReflectReadOnlyStage(MetalTessellationMslStage& msl, NSArray<id<MTLBinding>>* reflection,
                          std::initializer_list<NSUInteger> generated, GuestStage& stage,
                          std::string& error) API_AVAILABLE(macos(13.0)) {
    if (!ReflectMetalShaderStage(msl, reflection, generated, stage.layout, error)) return false;
    if (std::ranges::any_of(stage.layout.arguments, &MetalShaderArgument::writable)) {
        error = "Guest geometry pipeline requires a writable Metal resource";
        return false;
    }
    stage.bindings = std::move(msl.resources);
    return true;
}

id<MTLComputePipelineState> CreateProducer(
    id<MTLDevice> device, MetalTessellationMslStage& msl, const char* label,
    NSUInteger input_slot, NSUInteger output_slot, GuestStage& stage,
    MetalFunctionCache& functions, MetalPipelineArchives& archives, std::string& error) API_AVAILABLE(macos(14.0)) {
    id<MTLFunction> function = functions.Get(device, msl.shader, label, error);
    if (!function) return nil;
    MTLComputePipelineReflection* reflection = nil;
    NSError* metal_error = nil;
    auto* descriptor = [MTLComputePipelineDescriptor new];
    descriptor.computeFunction = function;
    auto pipeline = archives.Compute(device, descriptor, kReflection, &reflection, &metal_error);
    if (!pipeline || !reflection || pipeline.maxTotalThreadsPerThreadgroup < kWorkgroupWidth) {
        SetMetalError(error, std::string(label) + " Metal pipeline creation failed", metal_error);
        return nil;
    }
    if (!ReflectReadOnlyStage(msl, reflection.bindings, {input_slot, output_slot}, stage, error)) {
        return nil;
    }
    return pipeline;
}

} // namespace

struct MetalGeometryPipeline::Impl {
    MetalGeometryComputeLayout layout;
    MTLPixelFormat color_format;
    MTLPixelFormat depth_format;
    bool stencil;
    id<MTLComputePipelineState> export_pipeline;
    id<MTLComputePipelineState> geometry_pipeline;
    id<MTLComputePipelineState> compact_pipeline;
    id<MTLRenderPipelineState> raster_pipeline;
    id<MTLDepthStencilState> default_depth;
    GuestStage export_stage;
    GuestStage geometry_stage;
    GuestStage fragment_stage;
    NSUInteger export_input;
    NSUInteger export_output;
    NSUInteger geometry_input;
    NSUInteger geometry_output;
    NSUInteger pull_input;
    struct PooledBatchBuffers {
        id<MTLBuffer> scratch = nil;
        id<MTLBuffer> indirect = nil;
        id<MTLFence> fence = nil;
        __weak id<MTLCommandBuffer> last_cb = nil;
    };
    std::vector<PooledBatchBuffers> buffer_pool;
};

std::uint32_t MetalGeometryDrawStatus::IndexCount() const {
    if (!buffer || offset + sizeof(IndexedDraw) > buffer.length) return 0;
    const auto* draw = reinterpret_cast<const IndexedDraw*>(
        static_cast<const std::byte*>(buffer.contents) + offset);
    return draw->arguments.indexCount;
}

std::uint32_t MetalGeometryDrawStatus::Error() const {
    if (!buffer || offset + sizeof(IndexedDraw) > buffer.length) {
        return std::numeric_limits<std::uint32_t>::max();
    }
    const auto* draw = reinterpret_cast<const IndexedDraw*>(
        static_cast<const std::byte*>(buffer.contents) + offset);
    return draw->error;
}

MetalGeometryPipeline::MetalGeometryPipeline(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MetalGeometryPipeline::~MetalGeometryPipeline() = default;

std::span<const MetalTessellationBinding> MetalGeometryPipeline::ExportBindings() const {
    return impl_->export_stage.bindings;
}

std::span<const MetalTessellationBinding> MetalGeometryPipeline::GeometryBindings() const {
    return impl_->geometry_stage.bindings;
}

std::span<const MetalTessellationBinding> MetalGeometryPipeline::FragmentBindings() const {
    return impl_->fragment_stage.bindings;
}

std::unique_ptr<MetalGeometryPipeline> MetalGeometryPipeline::Create(
    id<MTLDevice> device, const MetalVerifiedGeometryPrograms& programs, MTLPixelFormat color_format,
    MTLPixelFormat depth_format, MetalColorPipelineState color_state, bool flip_vertex_y,
    MetalFunctionCache& functions, MetalPipelineArchives& archives, std::string& error, bool stencil) {
    const auto& layout = programs.layout;
    if (!device || color_format == MTLPixelFormatInvalid) {
        error = "Metal geometry pipeline requires a device and a color attachment";
        return nullptr;
    }
    if (layout.input_vertex_dwords < 4 || layout.input_vertex_dwords > 128 ||
        layout.input_vertex_dwords % 4 != 0 || layout.max_vertices == 0 || layout.max_vertices > 256 ||
        layout.max_indices > 768 || layout.component_count == 0 || layout.component_count > 128 ||
        layout.layer_component >= layout.component_count) {
        error = "Metal geometry pipeline has an invalid ring or scratch layout";
        return nullptr;
    }
    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            auto msl = PrepareMetalGeometryPrograms(programs, flip_vertex_y, error);
            if (!msl) return nullptr;
            if (!msl->raster.fragment) {
                error = "Metal geometry pipeline requires a fragment shader";
                return nullptr;
            }
            const auto es_input = TakeInternalBinding(msl->export_stage, layout.es_input_binding, false, error);
            if (!es_input) return nullptr;
            const auto es_output = TakeInternalBinding(msl->export_stage, layout.es_output_binding, true, error);
            if (!es_output) return nullptr;
            const auto gs_input = TakeInternalBinding(msl->geometry_stage, layout.gs_input_binding, false, error);
            if (!gs_input) return nullptr;
            const auto gs_output = TakeInternalBinding(msl->geometry_stage, layout.gs_output_binding, true, error);
            if (!gs_output) return nullptr;
            const auto pull_input =
                TakeInternalBinding(msl->raster.vertex, layout.pull_scratch_binding, false, error);
            if (!pull_input) return nullptr;
            if (!msl->raster.vertex.resources.empty()) {
                error = "Metal geometry vertex pull has unexpected guest bindings";
                return nullptr;
            }

            auto state = std::make_unique<Impl>();
            state->layout = layout;
            state->color_format = color_format;
            state->depth_format = depth_format;
            state->stencil = stencil;
            state->export_input = *es_input;
            state->export_output = *es_output;
            state->geometry_input = *gs_input;
            state->geometry_output = *gs_output;
            state->pull_input = *pull_input;
            state->export_pipeline = CreateProducer(device, msl->export_stage, "Export shader",
                                                     *es_input, *es_output, state->export_stage, functions, archives, error);
            if (!state->export_pipeline) return nullptr;
            state->geometry_pipeline = CreateProducer(device, msl->geometry_stage, "Geometry shader",
                                                       *gs_input, *gs_output, state->geometry_stage, functions, archives, error);
            if (!state->geometry_pipeline) return nullptr;

            id<MTLFunction> compact = functions.Get(
                device, {kMetalGeometryCompactSource, "armgt_geometry_compact"}, "Geometry compaction", error);
            if (!compact) return nullptr;
            NSError* metal_error = nil;
            auto* compact_descriptor = [MTLComputePipelineDescriptor new];
            compact_descriptor.computeFunction = compact;
            state->compact_pipeline = archives.Compute(device, compact_descriptor, MTLPipelineOptionNone, nullptr, &metal_error);
            if (!state->compact_pipeline ||
                state->compact_pipeline.maxTotalThreadsPerThreadgroup < kWorkgroupWidth) {
                SetMetalError(error, "Metal geometry compaction pipeline creation failed", metal_error);
                return nullptr;
            }
            auto* descriptor = [MTLRenderPipelineDescriptor new];
            descriptor.vertexFunction = functions.Get(device, msl->raster.vertex.shader,
                                                       "Geometry vertex pull", error);
            if (!descriptor.vertexFunction) return nullptr;
            descriptor.fragmentFunction = functions.Get(device, msl->raster.fragment->shader,
                                                         "Geometry fragment shader", error);
            if (!descriptor.fragmentFunction) return nullptr;
            descriptor.colorAttachments[0].pixelFormat = color_format;
            if (!SetMetalColorBlend(descriptor.colorAttachments[0], color_state.blend, color_state.info,
                                    color_state.write_mask, error)) return nullptr;
            descriptor.depthAttachmentPixelFormat = depth_format;
            descriptor.stencilAttachmentPixelFormat = stencil ? MTLPixelFormatStencil8 : MTLPixelFormatInvalid;
            descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
            MTLRenderPipelineReflection* reflection = nil;
            state->raster_pipeline = archives.Render(device, descriptor, kReflection, &reflection, &metal_error);
            if (!state->raster_pipeline || !reflection) {
                SetMetalError(error, "Metal geometry raster pipeline creation failed", metal_error);
                return nullptr;
            }
            GuestStage pull_stage;
            if (!ReflectReadOnlyStage(msl->raster.vertex, reflection.vertexBindings, {*pull_input},
                                      pull_stage, error) ||
                !ReflectReadOnlyStage(*msl->raster.fragment, reflection.fragmentBindings, {},
                                      state->fragment_stage, error)) return nullptr;
            auto* depth = [MTLDepthStencilDescriptor new];
            depth.depthCompareFunction = depth_format == MTLPixelFormatInvalid
                ? MTLCompareFunctionAlways : MTLCompareFunctionLess;
            depth.depthWriteEnabled = depth_format != MTLPixelFormatInvalid;
            state->default_depth = [device newDepthStencilStateWithDescriptor:depth];
            if (!state->default_depth) {
                error = "Metal geometry depth state creation failed";
                return nullptr;
            }
            return std::unique_ptr<MetalGeometryPipeline>(new MetalGeometryPipeline(std::move(state)));
        }
    }
    error = "Metal geometry pipeline requires macOS 14 for MSL 3.1";
    return nullptr;
}

bool MetalGeometryPipeline::Encode(id<MTLCommandBuffer> commands, const MetalRasterTarget& target,
                                   MetalTessellationBuffer assembly, std::uint32_t endpoint_count,
                                   bool cull_front, bool cull_back, bool clockwise,
                                   std::span<const MetalTessellationResource> export_resources,
                                   std::span<const MetalTessellationResource> geometry_resources,
                                   std::span<const MetalTessellationResource> fragment_resources,
                                   std::size_t& scratch_budget, MetalGeometryDrawStatus& status,
                                   std::string& error, float blend_alpha,
                                   std::optional<MTLScissorRect> guest_scissor,
                                   MetalDepthBiasState depth_bias,
                                   bool depth_clamp) const {
    const MetalGeometryBatchDraw single{
        .assembly = assembly,
        .endpoint_count = endpoint_count,
        .cull_front = cull_front,
        .cull_back = cull_back,
        .clockwise = clockwise,
        .export_resources = export_resources,
        .geometry_resources = geometry_resources,
        .fragment_resources = fragment_resources,
        .blend_alpha = blend_alpha,
        .scissor = guest_scissor,
        .depth_bias = depth_bias,
        .depth_clamp = depth_clamp,
    };
    std::vector<MetalGeometryDrawStatus> statuses;
    statuses.reserve(1);
    if (!EncodeBatch(commands, target, {&single, 1}, scratch_budget, statuses, error)) return false;
    status = statuses.front();
    return true;
}

bool MetalGeometryPipeline::EncodeBatch(id<MTLCommandBuffer> commands, const MetalRasterTarget& target,
                                        std::span<const MetalGeometryBatchDraw> draws,
                                        std::size_t& scratch_budget,
                                        std::vector<MetalGeometryDrawStatus>& statuses,
                                        std::string& error) const {
    error.clear();
    if (draws.empty()) return true;
    id<MTLDevice> device = impl_->raster_pipeline.device;
    if (!commands || commands.device != device || commands.status > MTLCommandBufferStatusEnqueued ||
        !commands.retainedReferences) {
        error = "Metal geometry requires an uncommitted command buffer that retains resources";
        return false;
    }
    if (impl_->stencil != bool(target.stencil)) {
        error = "Metal geometry stencil attachment must match its pipeline format";
        return false;
    }
    auto* pass = MakeMetalRasterPass(target, device, impl_->color_format, impl_->depth_format, error);
    if (!pass) return false;

    const auto& layout = impl_->layout;
    const auto record_stride = 4 + layout.max_vertices * layout.component_count + layout.max_indices;
    const std::array attachments{
        RootMetalTexture(target.color), RootMetalTexture(target.depth), RootMetalTexture(target.stencil),
    };
    constexpr NSUInteger kIndirectStride = (sizeof(IndexedDraw) + kScratchAlignment - 1) & ~(kScratchAlignment - 1);

    struct PreparedDraw {
        std::uint32_t primitives = 0;
        std::uint32_t assembly_bytes = 0;
        std::uint32_t es_bytes = 0;
        std::uint32_t gs_bytes = 0;
        std::uint32_t index_bytes = 0;
        NSUInteger es_offset = 0;
        NSUInteger gs_offset = 0;
        NSUInteger index_offset = 0;
        NSUInteger indirect_offset = 0;
        MetalShaderBufferSizes es_sizes{};
        MetalShaderBufferSizes gs_sizes{};
        MetalShaderBufferSizes pull_sizes{};
        MetalShaderBufferSizes fragment_sizes{};
    };
    std::vector<PreparedDraw> prepared;
    prepared.reserve(draws.size());
    NSUInteger private_bytes = 0;
    const auto align_up = [](NSUInteger v, NSUInteger a) { return (v + a - 1) & ~(a - 1); };
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        if (d.endpoint_count == 0 || d.endpoint_count > kMaxEndpoints || d.endpoint_count % 2 != 0) {
            error = "Metal geometry requires a bounded even endpoint count";
            return false;
        }
        const auto assembly_bytes = static_cast<std::uint32_t>((4 + d.endpoint_count * 4) * sizeof(std::uint32_t));
        if (!d.assembly.buffer || d.assembly.buffer.device != device || d.assembly.length != assembly_bytes ||
            d.assembly.offset % kScratchAlignment != 0 || d.assembly.offset > d.assembly.buffer.length ||
            d.assembly.length > d.assembly.buffer.length - d.assembly.offset) {
            error = "Invalid Metal geometry assembly buffer range";
            return false;
        }
        PreparedDraw p{};
        p.primitives = d.endpoint_count / 2;
        p.assembly_bytes = assembly_bytes;
        p.es_bytes = d.endpoint_count * layout.input_vertex_dwords * sizeof(std::uint32_t);
        p.gs_bytes = p.primitives * record_stride * sizeof(std::uint32_t);
        p.index_bytes = p.primitives * layout.max_indices * sizeof(std::uint32_t);
        p.es_offset = align_up(private_bytes, kScratchAlignment);
        p.gs_offset = align_up(p.es_offset + p.es_bytes, kScratchAlignment);
        p.index_offset = align_up(p.gs_offset + p.gs_bytes, kScratchAlignment);
        private_bytes = p.index_offset + std::max<NSUInteger>(p.index_bytes, sizeof(std::uint32_t));
        p.indirect_offset = i * kIndirectStride;

        if (!ValidateMetalShaderResources(impl_->export_stage.layout, d.export_resources, device, nil,
                                          attachments, p.es_sizes, error) ||
            !ValidateMetalShaderResources(impl_->geometry_stage.layout, d.geometry_resources, device, nil,
                                          attachments, p.gs_sizes, error) ||
            !ValidateMetalShaderResources(impl_->fragment_stage.layout, d.fragment_resources, device, nil,
                                          attachments, p.fragment_sizes, error)) {
            if (error.empty()) error = "Metal geometry guest resource count does not match shader bindings";
            return false;
        }
        p.es_sizes[impl_->export_input] = assembly_bytes;
        p.es_sizes[impl_->export_output] = p.es_bytes;
        p.gs_sizes[impl_->geometry_input] = p.es_bytes;
        p.gs_sizes[impl_->geometry_output] = p.gs_bytes;
        p.pull_sizes[impl_->pull_input] = p.gs_bytes;
        prepared.push_back(p);
    }
    const NSUInteger indirect_bytes = draws.size() * kIndirectStride;
    if (private_bytes > device.maxBufferLength || private_bytes + indirect_bytes > scratch_budget) {
        error = "Metal geometry frame exceeds its scratch allocation limit";
        return false;
    }

    id<MTLBuffer> scratch = nil;
    id<MTLBuffer> indirect = nil;
    id<MTLFence> fence = nil;
    Impl::PooledBatchBuffers* reused = nullptr;
    for (auto& slot : impl_->buffer_pool) {
        id<MTLCommandBuffer> cb = slot.last_cb;
        if (cb != nil && cb.status < MTLCommandBufferStatusCompleted) continue;
        reused = &slot;
        break;
    }
    if (!reused && impl_->buffer_pool.size() < 48) {
        reused = &impl_->buffer_pool.emplace_back();
    }
    if (reused) {
        if (!reused->scratch || reused->scratch.length < private_bytes) {
            const NSUInteger alloc_priv = std::min<NSUInteger>(
                device.maxBufferLength, std::max<NSUInteger>(private_bytes, 65536u));
            reused->scratch = [device newBufferWithLength:alloc_priv
                                                  options:MTLResourceStorageModePrivate |
                                                          MTLResourceHazardTrackingModeTracked];
        }
        if (!reused->indirect || reused->indirect.length < indirect_bytes) {
            const NSUInteger alloc_ind = std::max<NSUInteger>(indirect_bytes, 4096u);
            reused->indirect = [device newBufferWithLength:alloc_ind
                                                   options:MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeTracked];
        }
        reused->last_cb = commands;
        scratch = reused->scratch;
        indirect = reused->indirect;
        fence = [device newFence];
    } else {
        scratch = [device newBufferWithLength:private_bytes
                                      options:MTLResourceStorageModePrivate |
                                              MTLResourceHazardTrackingModeTracked];
        indirect = [device newBufferWithLength:indirect_bytes
                                       options:MTLResourceStorageModeShared |
                                               MTLResourceHazardTrackingModeTracked];
        fence = [device newFence];
    }
    if (!scratch || !indirect || !fence) {
        error = "Could not allocate Metal geometry scratch, indirect arguments, or fence";
        return false;
    }
    const auto group_count = [](std::uint32_t threads) {
        return MTLSizeMake((threads + kWorkgroupWidth - 1) / kWorkgroupWidth, 1, 1);
    };
    const auto group_size = MTLSizeMake(kWorkgroupWidth, 1, 1);
    // Guest bindings are read-only and each draw owns its scratch and indirect ranges.
    // Only the export, geometry and compaction stages depend on one another.
    id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    if (!compute) {
        error = "Could not create the Metal geometry compute encoder";
        return false;
    }
    compute.label = @"Geometry ES, GS, and compaction";
    [compute setComputePipelineState:impl_->export_pipeline];
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        const auto& p = prepared[i];
        BindMetalComputeResources(compute, impl_->export_stage.layout, d.export_resources, p.es_sizes);
        [compute setBuffer:d.assembly.buffer offset:d.assembly.offset atIndex:impl_->export_input];
        [compute setBuffer:scratch offset:p.es_offset atIndex:impl_->export_output];
        [compute dispatchThreadgroups:group_count(d.endpoint_count) threadsPerThreadgroup:group_size];
    }
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [compute setComputePipelineState:impl_->geometry_pipeline];
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        const auto& p = prepared[i];
        BindMetalComputeResources(compute, impl_->geometry_stage.layout, d.geometry_resources, p.gs_sizes);
        [compute setBuffer:scratch offset:p.es_offset atIndex:impl_->geometry_input];
        [compute setBuffer:scratch offset:p.gs_offset atIndex:impl_->geometry_output];
        [compute dispatchThreadgroups:group_count(p.primitives) threadsPerThreadgroup:group_size];
    }
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [compute setComputePipelineState:impl_->compact_pipeline];
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        const auto& p = prepared[i];
        const CompactParams params{
            p.primitives, record_stride, layout.max_vertices, layout.max_indices, layout.component_count,
            layout.layer_component, static_cast<std::uint32_t>(pass.renderTargetArrayLength),
            static_cast<std::uint32_t>(p.assembly_bytes / sizeof(std::uint32_t)),
            p.gs_bytes / 4, p.index_bytes / 4,
        };
        [compute setBuffer:d.assembly.buffer offset:d.assembly.offset atIndex:0];
        [compute setBuffer:scratch offset:p.gs_offset atIndex:1];
        [compute setBuffer:scratch offset:p.index_offset atIndex:2];
        [compute setBuffer:indirect offset:p.indirect_offset atIndex:3];
        [compute setBytes:&params length:sizeof(params) atIndex:4];
        [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group_size];
    }
    [compute updateFence:fence];
    [compute endEncoding];

    id<MTLRenderCommandEncoder> encoder = [commands renderCommandEncoderWithDescriptor:pass];
    if (!encoder) {
        error = "Could not create the Metal geometry render encoder";
        return false;
    }
    encoder.label = @"Geometry indexed vertex pull";
    [encoder waitForFence:fence beforeStages:MTLRenderStageVertex];
    [encoder setRenderPipelineState:impl_->raster_pipeline];
    [encoder setDepthStencilState:target.depth_state ?: impl_->default_depth];
    if (target.stencil) {
        [encoder setStencilFrontReferenceValue:target.stencil_refs.front backReferenceValue:target.stencil_refs.back];
    }
    [encoder setViewport:target.viewport.value_or(MTLViewport{0, 0, double(target.color.width),
                                                              double(target.color.height), 0, 1})];
    const auto pass_scissor = MetalRasterPassScissor(pass);
    std::optional<MetalDepthBiasState> cur_bias;
    std::optional<bool> cur_clamp;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        const auto& p = prepared[i];
        [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:d.blend_alpha];
        const auto cull = static_cast<MetalFaceCull>((d.cull_front ? 1u : 0u) | (d.cull_back ? 2u : 0u));
        MTLScissorRect scissor = pass_scissor;
        if (d.scissor) {
            const auto x0 = std::min(d.scissor->x, pass_scissor.width);
            const auto y0 = std::min(d.scissor->y, pass_scissor.height);
            const auto x1 = std::min(d.scissor->x + d.scissor->width, pass_scissor.width);
            const auto y1 = std::min(d.scissor->y + d.scissor->height, pass_scissor.height);
            scissor = (x1 > x0 && y1 > y0) ? MTLScissorRect{x0, y0, x1 - x0, y1 - y0} : MTLScissorRect{0, 0, 0, 0};
        }
        if (cur_bias != d.depth_bias) {
            if (d.depth_bias.enabled) {
                [encoder setDepthBias:d.depth_bias.constant slopeScale:d.depth_bias.slope clamp:d.depth_bias.clamp];
            } else {
                [encoder setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
            }
            cur_bias = d.depth_bias;
        }
        if (cur_clamp != d.depth_clamp) {
            [encoder setDepthClipMode:d.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            cur_clamp = d.depth_clamp;
        }
        SetMetalRasterFaces(encoder, {cull, d.clockwise}, scissor);
        [encoder setVertexBuffer:scratch offset:p.gs_offset atIndex:impl_->pull_input];
        [encoder setVertexBytes:p.pull_sizes.data() length:sizeof(p.pull_sizes) atIndex:MetalTessellationBufferSlots::sizes];
        BindMetalFragmentResources(encoder, impl_->fragment_stage.layout, d.fragment_resources, p.fragment_sizes);
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                            indexBuffer:scratch indexBufferOffset:p.index_offset
                         indirectBuffer:indirect indirectBufferOffset:p.indirect_offset];
    }
    [encoder endEncoding];
    scratch_budget -= private_bytes + indirect_bytes;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        statuses.push_back(MetalGeometryDrawStatus{indirect, prepared[i].indirect_offset});
    }
    return true;
}

bool MetalGeometryPipeline::ScratchBytes(std::span<const MetalGeometryBatchDraw> draws,
                                         NSUInteger& private_bytes, NSUInteger& indirect_bytes,
                                         std::string& error) const {
    error.clear();
    private_bytes = 0;
    indirect_bytes = 0;
    if (draws.empty()) return true;
    const auto& layout = impl_->layout;
    const auto record_stride = 4 + layout.max_vertices * layout.component_count + layout.max_indices;
    constexpr NSUInteger kIndirectStride = (sizeof(IndexedDraw) + kScratchAlignment - 1) & ~(kScratchAlignment - 1);
    const auto align_up = [](NSUInteger v, NSUInteger a) { return (v + a - 1) & ~(a - 1); };
    for (const auto& d : draws) {
        if (d.endpoint_count == 0 || d.endpoint_count > kMaxEndpoints || d.endpoint_count % 2 != 0) {
            error = "Metal geometry requires a bounded even endpoint count";
            return false;
        }
        const std::uint32_t primitives = d.endpoint_count / 2;
        const std::uint32_t es_bytes = d.endpoint_count * layout.input_vertex_dwords * sizeof(std::uint32_t);
        const std::uint32_t gs_bytes = primitives * record_stride * sizeof(std::uint32_t);
        const std::uint32_t index_bytes = primitives * layout.max_indices * sizeof(std::uint32_t);
        const NSUInteger es_offset = align_up(private_bytes, kScratchAlignment);
        const NSUInteger gs_offset = align_up(es_offset + es_bytes, kScratchAlignment);
        const NSUInteger index_offset = align_up(gs_offset + gs_bytes, kScratchAlignment);
        private_bytes = index_offset + std::max<NSUInteger>(index_bytes, sizeof(std::uint32_t));
    }
    indirect_bytes = draws.size() * kIndirectStride;
    return true;
}

bool MetalGeometryPipeline::EncodeComputeRun(id<MTLComputeCommandEncoder> compute, NSUInteger array_length,
                                             std::span<const id<MTLTexture>> attachments,
                                             std::span<const ComputeBatch> batches, id<MTLBuffer> scratch,
                                             id<MTLBuffer> indirect, std::vector<MetalGeometryDrawStatus>& statuses,
                                             std::string& error) {
    error.clear();
    constexpr NSUInteger kIndirectStride = (sizeof(IndexedDraw) + kScratchAlignment - 1) & ~(kScratchAlignment - 1);
    const auto align_up = [](NSUInteger v, NSUInteger a) { return (v + a - 1) & ~(a - 1); };

    struct PreparedDraw {
        std::uint32_t primitives = 0;
        std::uint32_t assembly_bytes = 0;
        std::uint32_t es_bytes = 0;
        std::uint32_t gs_bytes = 0;
        std::uint32_t index_bytes = 0;
        NSUInteger es_offset = 0;
        NSUInteger gs_offset = 0;
        NSUInteger index_offset = 0;
        NSUInteger indirect_offset = 0;
        MetalShaderBufferSizes es_sizes{};
        MetalShaderBufferSizes gs_sizes{};
        MetalShaderBufferSizes pull_sizes{};
        MetalShaderBufferSizes fragment_sizes{};
    };
    std::vector<PreparedDraw> prepared;
    std::size_t draw_count = 0;
    for (const auto& batch : batches) draw_count += batch.draws.size();
    prepared.reserve(draw_count);
    for (const auto& batch : batches) {
        const auto& pipeline = *batch.pipeline.impl_;
        id<MTLDevice> device = pipeline.raster_pipeline.device;
        const auto& layout = pipeline.layout;
        const auto record_stride = 4 + layout.max_vertices * layout.component_count + layout.max_indices;
        const auto draws = batch.draws;
        batch.output.scratch = scratch;
        batch.output.indirect = indirect;
        batch.output.draws.clear();
        batch.output.draws.reserve(draws.size());
        NSUInteger rel_bytes = 0;
        for (std::size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            if (d.endpoint_count == 0 || d.endpoint_count > kMaxEndpoints || d.endpoint_count % 2 != 0) {
                error = "Metal geometry requires a bounded even endpoint count";
                return false;
            }
            const auto assembly_bytes = static_cast<std::uint32_t>((4 + d.endpoint_count * 4) * sizeof(std::uint32_t));
            if (!d.assembly.buffer || d.assembly.buffer.device != device || d.assembly.length != assembly_bytes ||
                d.assembly.offset % kScratchAlignment != 0 || d.assembly.offset > d.assembly.buffer.length ||
                d.assembly.length > d.assembly.buffer.length - d.assembly.offset) {
                error = "Invalid Metal geometry assembly buffer range";
                return false;
            }
            PreparedDraw p{};
            p.primitives = d.endpoint_count / 2;
            p.assembly_bytes = assembly_bytes;
            p.es_bytes = d.endpoint_count * layout.input_vertex_dwords * sizeof(std::uint32_t);
            p.gs_bytes = p.primitives * record_stride * sizeof(std::uint32_t);
            p.index_bytes = p.primitives * layout.max_indices * sizeof(std::uint32_t);
            const NSUInteger es_rel = align_up(rel_bytes, kScratchAlignment);
            const NSUInteger gs_rel = align_up(es_rel + p.es_bytes, kScratchAlignment);
            const NSUInteger idx_rel = align_up(gs_rel + p.gs_bytes, kScratchAlignment);
            rel_bytes = idx_rel + std::max<NSUInteger>(p.index_bytes, sizeof(std::uint32_t));
            p.es_offset = batch.scratch_offset + es_rel;
            p.gs_offset = batch.scratch_offset + gs_rel;
            p.index_offset = batch.scratch_offset + idx_rel;
            p.indirect_offset = batch.indirect_offset + i * kIndirectStride;

            if (!ValidateMetalShaderResources(pipeline.export_stage.layout, d.export_resources, device, nil,
                                              attachments, p.es_sizes, error) ||
                !ValidateMetalShaderResources(pipeline.geometry_stage.layout, d.geometry_resources, device, nil,
                                              attachments, p.gs_sizes, error) ||
                !ValidateMetalShaderResources(pipeline.fragment_stage.layout, d.fragment_resources, device, nil,
                                              attachments, p.fragment_sizes, error)) {
                if (error.empty()) error = "Metal geometry guest resource count does not match shader bindings";
                return false;
            }
            p.es_sizes[pipeline.export_input] = assembly_bytes;
            p.es_sizes[pipeline.export_output] = p.es_bytes;
            p.gs_sizes[pipeline.geometry_input] = p.es_bytes;
            p.gs_sizes[pipeline.geometry_output] = p.gs_bytes;
            p.pull_sizes[pipeline.pull_input] = p.gs_bytes;
            prepared.push_back(p);
            batch.output.draws.push_back({p.gs_offset, p.index_offset, p.indirect_offset, p.pull_sizes, p.fragment_sizes});
            statuses.push_back({indirect, p.indirect_offset});
        }
    }

    const auto for_each_batch = [&](auto encode) {
        std::span<const PreparedDraw> remaining{prepared};
        for (const auto& batch : batches) {
            encode(*batch.pipeline.impl_, batch.draws, remaining.first(batch.draws.size()));
            remaining = remaining.subspan(batch.draws.size());
        }
    };
    const auto group_count = [](std::uint32_t threads) {
        return MTLSizeMake((threads + kWorkgroupWidth - 1) / kWorkgroupWidth, 1, 1);
    };
    const auto group_size = MTLSizeMake(kWorkgroupWidth, 1, 1);

    for_each_batch([&](const Impl& pipeline, auto draws, auto batch_data) {
        [compute setComputePipelineState:pipeline.export_pipeline];
        for (std::size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            const auto& p = batch_data[i];
            BindMetalComputeResources(compute, pipeline.export_stage.layout, d.export_resources, p.es_sizes);
            [compute setBuffer:d.assembly.buffer offset:d.assembly.offset atIndex:pipeline.export_input];
            [compute setBuffer:scratch offset:p.es_offset atIndex:pipeline.export_output];
            [compute dispatchThreadgroups:group_count(d.endpoint_count) threadsPerThreadgroup:group_size];
        }
    });
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for_each_batch([&](const Impl& pipeline, auto draws, auto batch_data) {
        [compute setComputePipelineState:pipeline.geometry_pipeline];
        for (std::size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            const auto& p = batch_data[i];
            BindMetalComputeResources(compute, pipeline.geometry_stage.layout, d.geometry_resources, p.gs_sizes);
            [compute setBuffer:scratch offset:p.es_offset atIndex:pipeline.geometry_input];
            [compute setBuffer:scratch offset:p.gs_offset atIndex:pipeline.geometry_output];
            [compute dispatchThreadgroups:group_count(p.primitives) threadsPerThreadgroup:group_size];
        }
    });
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];

    for_each_batch([&](const Impl& pipeline, auto draws, auto batch_data) {
        const auto& layout = pipeline.layout;
        const auto record_stride = 4 + layout.max_vertices * layout.component_count + layout.max_indices;
        [compute setComputePipelineState:pipeline.compact_pipeline];
        for (std::size_t i = 0; i < draws.size(); ++i) {
            const auto& d = draws[i];
            const auto& p = batch_data[i];
            const CompactParams params{
                p.primitives, record_stride, layout.max_vertices, layout.max_indices, layout.component_count,
                layout.layer_component, static_cast<std::uint32_t>(array_length),
                static_cast<std::uint32_t>(p.assembly_bytes / sizeof(std::uint32_t)),
                p.gs_bytes / 4, p.index_bytes / 4,
            };
            [compute setBuffer:d.assembly.buffer offset:d.assembly.offset atIndex:0];
            [compute setBuffer:scratch offset:p.gs_offset atIndex:1];
            [compute setBuffer:scratch offset:p.index_offset atIndex:2];
            [compute setBuffer:indirect offset:p.indirect_offset atIndex:3];
            [compute setBytes:&params length:sizeof(params) atIndex:4];
            [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:group_size];
        }
    });
    return true;
}

void MetalGeometryPipeline::EncodeRender(id<MTLRenderCommandEncoder> encoder, const MTLViewport& viewport,
                                         id<MTLDepthStencilState> depth_state, MetalStencilReferences stencil_refs,
                                         bool has_stencil, const MTLScissorRect& pass_scissor,
                                         const PrecomputedBatch& precomputed,
                                         std::span<const MetalGeometryBatchDraw> draws) const {
    [encoder setRenderPipelineState:impl_->raster_pipeline];
    [encoder setDepthStencilState:depth_state ?: impl_->default_depth];
    if (has_stencil) {
        [encoder setStencilFrontReferenceValue:stencil_refs.front backReferenceValue:stencil_refs.back];
    }
    [encoder setViewport:viewport];
    std::optional<MetalDepthBiasState> cur_bias;
    std::optional<bool> cur_clamp;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& d = draws[i];
        const auto& p = precomputed.draws[i];
        [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:d.blend_alpha];
        const auto cull = static_cast<MetalFaceCull>((d.cull_front ? 1u : 0u) | (d.cull_back ? 2u : 0u));
        MTLScissorRect scissor = pass_scissor;
        if (d.scissor) {
            const auto x0 = std::min(d.scissor->x, pass_scissor.width);
            const auto y0 = std::min(d.scissor->y, pass_scissor.height);
            const auto x1 = std::min(d.scissor->x + d.scissor->width, pass_scissor.width);
            const auto y1 = std::min(d.scissor->y + d.scissor->height, pass_scissor.height);
            scissor = (x1 > x0 && y1 > y0) ? MTLScissorRect{x0, y0, x1 - x0, y1 - y0} : MTLScissorRect{0, 0, 0, 0};
        }
        if (cur_bias != d.depth_bias) {
            if (d.depth_bias.enabled) {
                [encoder setDepthBias:d.depth_bias.constant slopeScale:d.depth_bias.slope clamp:d.depth_bias.clamp];
            } else {
                [encoder setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
            }
            cur_bias = d.depth_bias;
        }
        if (cur_clamp != d.depth_clamp) {
            [encoder setDepthClipMode:d.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            cur_clamp = d.depth_clamp;
        }
        SetMetalRasterFaces(encoder, {cull, d.clockwise}, scissor);
        [encoder setVertexBuffer:precomputed.scratch offset:p.gs_offset atIndex:impl_->pull_input];
        [encoder setVertexBytes:p.pull_sizes.data() length:sizeof(p.pull_sizes) atIndex:MetalTessellationBufferSlots::sizes];
        BindMetalFragmentResources(encoder, impl_->fragment_stage.layout, d.fragment_resources, p.fragment_sizes);
        [encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt32
                            indexBuffer:precomputed.scratch indexBufferOffset:p.index_offset
                         indirectBuffer:precomputed.indirect indirectBufferOffset:p.indirect_offset];
    }
}

} // namespace armgt
