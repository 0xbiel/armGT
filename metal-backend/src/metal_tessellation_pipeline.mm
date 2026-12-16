#include "metal_tessellation_pipeline.h"
#include "metal_raster_pipeline.h"

#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace armgt {
namespace {

using Slots = MetalTessellationBufferSlots;
using Kind = MetalTessellationResourceKind;
constexpr auto kBufferCount = MetalShaderBufferSizes{}.size();
constexpr NSUInteger kScratchAlignment = 16;
static_assert(sizeof(MTLTriangleTessellationFactorsHalf) == 8);
static_assert(sizeof(MTLQuadTessellationFactorsHalf) == 12);
constexpr auto kReflection = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;

bool IsBuffer(Kind kind) {
    return kind == Kind::UniformBuffer || kind == Kind::StorageBuffer || kind == Kind::PushConstants;
}

bool FitsBuffer(const MetalTessellationBuffer& view, id<MTLDevice> device) {
    return view.buffer && view.buffer.device == device && view.offset <= view.buffer.length &&
           view.length <= view.buffer.length - view.offset;
}

} // namespace

bool ReflectMetalShaderStage(const MetalTessellationMslStage& msl, NSArray<id<MTLBinding>>* reflected,
                             std::initializer_list<NSUInteger> generated_slots,
                             MetalShaderStageLayout& layout, std::string& error) {
    std::bitset<kBufferCount> implicit_buffers;
    for (const auto slot : generated_slots) {
        implicit_buffers.set(slot);
    }
    layout.uses_buffer_sizes = msl.uses_buffer_sizes;
    layout.has_textures = false;
    if (layout.uses_buffer_sizes) {
        implicit_buffers.set(Slots::sizes);
    }
    auto buffers = implicit_buffers;
    std::bitset<128> textures;
    std::bitset<16> samplers;
    const auto claim = [](auto& slots, std::uint64_t index) {
        if (index >= slots.size() || slots.test(index)) {
            return false;
        }
        slots.set(index);
        return true;
    };
    for (const auto& binding : msl.resources) {
        for (std::uint32_t element = 0; element < binding.count; ++element) {
            const auto slot = std::uint64_t{binding.metal_index} + element;
            const auto sampler = std::uint64_t{binding.sampler_index.value_or(0)} + element;
            const auto kind = binding.kind;
            const bool valid = IsBuffer(kind) ? claim(buffers, slot)
                : kind == Kind::Sampler ? claim(samplers, slot)
                : claim(textures, slot) && (kind != Kind::SampledTexture ||
                                           (binding.sampler_index && claim(samplers, sampler)));
            if (!valid) {
                error = "Shader resource exceeds or overlaps Metal binding slots";
                return false;
            }
            layout.arguments.push_back({
                .kind = kind, .slot = static_cast<NSUInteger>(slot),
                .sampler_slot = static_cast<NSUInteger>(sampler),
                .writable = binding.writable,
            });
        }
    }
    for (id<MTLBinding> binding in reflected) {
        if (!binding.isArgument || !binding.isUsed) {
            continue;
        }
        const auto slot = binding.index;
        if (binding.type == MTLBindingTypeBuffer && slot < implicit_buffers.size() &&
            implicit_buffers.test(slot)) {
            continue;
        }
        bool matched = false;
        for (auto& argument : layout.arguments) {
            if (binding.type == MTLBindingTypeBuffer && IsBuffer(argument.kind) && argument.slot == slot) {
                const auto buffer = (id<MTLBufferBinding>)binding;
                argument.buffer_size = std::max<NSUInteger>(1, buffer.bufferDataSize);
                argument.buffer_alignment = std::max<NSUInteger>(1, buffer.bufferAlignment);
                argument.writable &= binding.access != MTLBindingAccessReadOnly;
                matched = true;
            } else if (binding.type == MTLBindingTypeTexture && !IsBuffer(argument.kind) &&
                       argument.kind != Kind::Sampler && argument.slot >= slot) {
                const auto texture = (id<MTLTextureBinding>)binding;
                if (argument.slot - slot >= std::max<NSUInteger>(1, texture.arrayLength)) {
                    continue;
                }
                argument.texture_type = texture.textureType;
                if (binding.access != MTLBindingAccessWriteOnly) {
                    argument.texture_usage |= MTLTextureUsageShaderRead;
                }
                if (binding.access != MTLBindingAccessReadOnly) {
                    argument.texture_usage |= MTLTextureUsageShaderWrite;
                }
                argument.writable = binding.access != MTLBindingAccessReadOnly;
                layout.has_textures = true;
                matched = true;
            } else if (binding.type == MTLBindingTypeSampler &&
                       ((argument.kind == Kind::Sampler && argument.slot == slot) ||
                        (argument.kind == Kind::SampledTexture && argument.sampler_slot == slot))) {
                matched = true;
            }
        }
        if (!matched) {
            const auto* name = binding.name.UTF8String;
            error = std::string("Unsupported Metal shader argument ") +
                    (name ? name : "(unnamed)") + " at slot " + std::to_string(slot);
            return false;
        }
    }
    return true;
}

id<MTLTexture> RootMetalTexture(id<MTLTexture> texture) {
    while (texture.parentTexture) {
        texture = texture.parentTexture;
    }
    return texture;
}

bool ValidateMetalShaderResourcesUnretained(
    const MetalShaderStageLayout& layout, std::span<const MetalTessellationResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const __unsafe_unretained id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device) {
    if (values.size() != layout.arguments.size()) {
        error = "Metal draw resource count does not match its shader";
        return false;
    }
    const auto valid_texture = [&](__unsafe_unretained id<MTLTexture> texture, const MetalShaderArgument& argument) {
        if (!texture) return false;
        if (!trusted_device && texture.device != device) return false;
        if (!attachments.empty()) {
            for (__unsafe_unretained id<MTLTexture> att : attachments) {
                if (att == texture) return false;
            }
            if (!trusted_device) {
                __unsafe_unretained id<MTLTexture> parent = texture.parentTexture;
                if (parent) {
                    __unsafe_unretained id<MTLTexture> root = RootMetalTexture(parent);
                    for (__unsafe_unretained id<MTLTexture> att : attachments) {
                        if (att == root) return false;
                    }
                }
            }
        }
        if (trusted_device) return true;
        return (!argument.texture_type || texture.textureType == *argument.texture_type) &&
               (texture.usage == MTLTextureUsageUnknown ||
                (texture.usage & argument.texture_usage) == argument.texture_usage);
    };
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& argument = layout.arguments[i];
        const auto& value = values[i];
        bool valid;
        if (IsBuffer(argument.kind)) {
            const auto* buffer = std::get_if<MetalTessellationBuffer>(&value);
            valid = buffer && (trusted_device ? (buffer->buffer != nil) : FitsBuffer(*buffer, device)) &&
                    buffer->buffer != scratch &&
                    buffer->offset % argument.buffer_alignment == 0 &&
                    buffer->length >= argument.buffer_size && buffer->guest_length <= buffer->length &&
                    (!layout.uses_buffer_sizes || buffer->length <= std::numeric_limits<std::uint32_t>::max());
            if (valid && layout.uses_buffer_sizes) {
                sizes[argument.slot] = static_cast<std::uint32_t>(buffer->guest_length ? buffer->guest_length : buffer->length);
            }
        } else if (argument.kind == Kind::Sampler) {
            const auto* sampler = std::get_if<id<MTLSamplerState>>(&value);
            valid = sampler && *sampler && (trusted_device || (*sampler).device == device);
        } else if (argument.kind == Kind::SampledTexture) {
            const auto* sampled = std::get_if<MetalTessellationSampledTexture>(&value);
            valid = sampled && valid_texture(sampled->texture, argument) &&
                    sampled->sampler && (trusted_device || sampled->sampler.device == device);
        } else {
            const auto* texture = std::get_if<id<MTLTexture>>(&value);
            valid = texture && valid_texture(*texture, argument);
        }
        if (!valid) {
            error = "Invalid shader resource at Metal slot " + std::to_string(argument.slot) +
                    " (kind=" + std::to_string(static_cast<unsigned>(argument.kind)) + ")";
            if (const auto* buffer = std::get_if<MetalTessellationBuffer>(&value)) {
                error += " buffer offset=" + std::to_string(buffer->offset) +
                         " length=" + std::to_string(buffer->length) +
                         " required alignment=" + std::to_string(argument.buffer_alignment) +
                         " minimum length=" + std::to_string(argument.buffer_size);
            } else if (const auto* tex = std::get_if<id<MTLTexture>>(&value)) {
                error += " texture type=" + std::to_string((*tex).textureType) +
                         " usage=" + std::to_string((*tex).usage) +
                         " expected type=" + std::to_string(argument.texture_type.value_or(MTLTextureType2D)) +
                         " required usage=" + std::to_string(argument.texture_usage);
            }
            return false;
        }
    }
    return true;
}

bool ValidateMetalShaderResourcesFast(
    const MetalShaderStageLayout& layout, std::span<const MetalFastResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const __unsafe_unretained id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device) {
    if (values.size() != layout.arguments.size()) {
        error = "Metal draw resource count does not match its shader";
        return false;
    }
    const auto valid_texture = [&](__unsafe_unretained id<MTLTexture> texture, const MetalShaderArgument& argument,
                                   bool non_attachment) {
        if (!texture) return false;
        if (trusted_device) {
            if (!non_attachment && !attachments.empty()) {
                for (__unsafe_unretained id<MTLTexture> att : attachments) {
                    if (att == texture) return false;
                }
            }
            return true;
        }
        if (texture.device != device) return false;
        if (!attachments.empty()) {
            for (__unsafe_unretained id<MTLTexture> att : attachments) {
                if (att == texture) return false;
            }
            __unsafe_unretained id<MTLTexture> parent = texture.parentTexture;
            if (parent) {
                __unsafe_unretained id<MTLTexture> root = RootMetalTexture(parent);
                for (__unsafe_unretained id<MTLTexture> att : attachments) {
                    if (att == root) return false;
                }
            }
        }
        return (!argument.texture_type || texture.textureType == *argument.texture_type) &&
               (texture.usage == MTLTextureUsageUnknown ||
                (texture.usage & argument.texture_usage) == argument.texture_usage);
    };
    const bool uses_sizes = layout.uses_buffer_sizes;
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& argument = layout.arguments[i];
        const auto& value = values[i];
        bool valid;
        if (IsBuffer(argument.kind)) {
            const auto align = argument.buffer_alignment;
            const bool aligned = (align & (align - 1)) == 0
                ? ((value.offset & (align - 1)) == 0)
                : (value.offset % align == 0);
            valid = value.tag == MetalFastResource::Tag::Buffer &&
                    (trusted_device
                         ? (value.buffer != nil)
                         : (value.buffer != nil && value.buffer.device == device &&
                            value.offset <= value.buffer.length &&
                            value.length <= value.buffer.length - value.offset)) &&
                    value.buffer != scratch && aligned &&
                    value.length >= argument.buffer_size && value.guest_length <= value.length &&
                    (!uses_sizes || value.length <= std::numeric_limits<std::uint32_t>::max());
            if (valid && uses_sizes) {
                sizes[argument.slot] = static_cast<std::uint32_t>(value.guest_length ? value.guest_length : value.length);
            }
        } else if (argument.kind == Kind::Sampler) {
            valid = value.tag == MetalFastResource::Tag::Sampler && value.sampler != nil &&
                    (trusted_device || value.sampler.device == device);
        } else if (argument.kind == Kind::SampledTexture) {
            valid = value.tag == MetalFastResource::Tag::SampledTexture &&
                    valid_texture(value.texture, argument, value.non_attachment) && value.sampler != nil &&
                    (trusted_device || value.sampler.device == device);
        } else {
            valid = value.tag == MetalFastResource::Tag::Texture &&
                    valid_texture(value.texture, argument, value.non_attachment);
        }
        if (!valid) {
            error = "Invalid shader resource at Metal slot " + std::to_string(argument.slot) +
                    " (kind=" + std::to_string(static_cast<unsigned>(argument.kind)) + ")";
            if (value.tag == MetalFastResource::Tag::Buffer) {
                error += " buffer offset=" + std::to_string(value.offset) +
                         " length=" + std::to_string(value.length) +
                         " required alignment=" + std::to_string(argument.buffer_alignment) +
                         " minimum length=" + std::to_string(argument.buffer_size);
            } else if (value.tag == MetalFastResource::Tag::Texture && value.texture) {
                error += " texture type=" + std::to_string(value.texture.textureType) +
                         " usage=" + std::to_string(value.texture.usage) +
                         " expected type=" + std::to_string(argument.texture_type.value_or(MTLTextureType2D)) +
                         " required usage=" + std::to_string(argument.texture_usage);
            }
            return false;
        }
    }
    return true;
}

bool ValidateMetalShaderResources(
    const MetalShaderStageLayout& layout, std::span<const MetalTessellationResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device) {
    std::array<__unsafe_unretained id<MTLTexture>, 16> unretained{};
    const std::size_t n = std::min(attachments.size(), unretained.size());
    for (std::size_t i = 0; i < n; ++i) unretained[i] = attachments[i];
    return ValidateMetalShaderResourcesUnretained(
        layout, values, device, scratch, {unretained.data(), n}, sizes, error, trusted_device);
}

namespace {

template <typename Buffer, typename Texture, typename Sampler>
void BindResources(const MetalShaderStageLayout& layout, std::span<const MetalTessellationResource> values,
                   Buffer buffer, Texture texture, Sampler sampler) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        const auto& argument = layout.arguments[i];
        const auto& value = values[i];
        if (IsBuffer(argument.kind)) {
            const auto& range = std::get<MetalTessellationBuffer>(value);
            buffer(range.buffer, range.offset, argument.slot);
        } else if (argument.kind == Kind::Sampler) {
            sampler(std::get<id<MTLSamplerState>>(value), argument.slot);
        } else if (argument.kind == Kind::SampledTexture) {
            const auto& sampled = std::get<MetalTessellationSampledTexture>(value);
            texture(sampled.texture, argument.slot);
            sampler(sampled.sampler, argument.sampler_slot);
        } else {
            texture(std::get<id<MTLTexture>>(value), argument.slot);
        }
    }
}

} // namespace

void BindMetalVertexResources(id<MTLRenderCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                              std::span<const MetalTessellationResource> values,
                              const MetalShaderBufferSizes& sizes) {
    BindResources(layout, values,
        [&](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
            [encoder setVertexBuffer:buffer offset:offset atIndex:slot];
        }, [&](id<MTLTexture> texture, NSUInteger slot) {
            [encoder setVertexTexture:texture atIndex:slot];
        }, [&](id<MTLSamplerState> sampler, NSUInteger slot) {
            [encoder setVertexSamplerState:sampler atIndex:slot];
        });
    if (layout.uses_buffer_sizes) {
        [encoder setVertexBytes:sizes.data() length:sizeof(sizes) atIndex:Slots::sizes];
    }
}

void BindMetalFragmentResources(id<MTLRenderCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                                std::span<const MetalTessellationResource> values,
                                const MetalShaderBufferSizes& sizes) {
    BindResources(layout, values,
        [&](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
            [encoder setFragmentBuffer:buffer offset:offset atIndex:slot];
        }, [&](id<MTLTexture> texture, NSUInteger slot) {
            [encoder setFragmentTexture:texture atIndex:slot];
        }, [&](id<MTLSamplerState> sampler, NSUInteger slot) {
            [encoder setFragmentSamplerState:sampler atIndex:slot];
        });
    if (layout.uses_buffer_sizes) {
        [encoder setFragmentBytes:sizes.data() length:sizeof(sizes) atIndex:Slots::sizes];
    }
}

void BindMetalComputeResources(id<MTLComputeCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                               std::span<const MetalTessellationResource> values,
                               const MetalShaderBufferSizes& sizes) {
    BindResources(layout, values,
        [&](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
            [encoder setBuffer:buffer offset:offset atIndex:slot];
        }, [&](id<MTLTexture> texture, NSUInteger slot) {
            [encoder setTexture:texture atIndex:slot];
        }, [&](id<MTLSamplerState> sampler, NSUInteger slot) {
            [encoder setSamplerState:sampler atIndex:slot];
        });
    if (layout.uses_buffer_sizes) {
        [encoder setBytes:sizes.data() length:sizeof(sizes) atIndex:Slots::sizes];
    }
}

namespace {

bool AppendScratch(NSUInteger& cursor, std::uint64_t bytes, NSUInteger limit, NSUInteger& offset) {
    const auto padding = (kScratchAlignment - cursor % kScratchAlignment) % kScratchAlignment;
    if (padding > limit - cursor || bytes > limit - cursor - padding) {
        return false;
    }
    offset = cursor + padding;
    cursor = offset + bytes;
    return true;
}

MTLTessellationPartitionMode PartitionMode(MetalPatchPartition partition) {
    switch (partition) {
    case MetalPatchPartition::Integer: return MTLTessellationPartitionModeInteger;
    case MetalPatchPartition::FractionalEven: return MTLTessellationPartitionModeFractionalEven;
    case MetalPatchPartition::FractionalOdd: return MTLTessellationPartitionModeFractionalOdd;
    }
    return MTLTessellationPartitionModeInteger;
}

} // namespace

struct MetalTessellationPipeline::Impl {
    id<MTLDevice> device;
    id<MTLComputePipelineState> local;
    id<MTLComputePipelineState> hull;
    id<MTLRenderPipelineState> render;
    MTLRenderPipelineDescriptor* render_layout;
    MetalTessellationMslPrograms programs;
    std::optional<MetalIndexFormat> index_format;
    std::array<MetalShaderStageLayout, 4> stages;
    bool domain_reads_factors = false;

    std::optional<PreparedDraw> Plan(const MetalTessellationDraw& draw, NSUInteger& cursor,
                                     NSUInteger limit, std::string& error) const;
};

MetalTessellationPipeline::MetalTessellationPipeline(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

MetalTessellationPipeline::~MetalTessellationPipeline() = default;

std::unique_ptr<MetalTessellationPipeline> MetalTessellationPipeline::Create(
    id<MTLDevice> device, const MetalTessellationPrograms& programs,
    MTLRenderPipelineDescriptor* render_layout, std::string& error, MetalFunctionCache* functions,
    MetalPipelineArchives* archives) {
    error.clear();
    if (!device || !render_layout) {
        error = "Metal tessellation requires a device and a render layout";
        return nullptr;
    }
    if (@available(macOS 14.0, *)) {
        if (![device supportsFamily:MTLGPUFamilyApple4] && ![device supportsFamily:MTLGPUFamilyMac2]) {
            error = "Metal tessellation requires nonuniform compute grids";
            return nullptr;
        }
        auto msl = PrepareMetalTessellationPrograms(programs, error);
        if (!msl) return nullptr;
        MetalPipelineArchives uncached;
        auto& cache = archives ? *archives : uncached;
        auto state = std::make_unique<Impl>();
        state->device = device;
        state->index_format = programs.index_format;

        NSArray<id<MTLBinding>>* local_bindings = nil;
        NSArray<id<MTLBinding>>* hull_bindings = nil;
        const auto function = [&](const MetalMslSource& source, const char* stage) {
            return functions ? functions->Get(device, source, stage, error)
                             : CompileMetalFunction(device, source, stage, error);
        };
        const auto compute = [&](const MetalMslSource& source, const char* stage,
                                 NSArray<id<MTLBinding>>** bindings) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = function(source, stage);
            if (!fn) return nil;
            NSError* detail = nil;
            MTLComputePipelineReflection* reflection = nil;
            auto* descriptor = [MTLComputePipelineDescriptor new];
            descriptor.computeFunction = fn;
            auto result = cache.Compute(device, descriptor, kReflection, &reflection, &detail);
            if (!result || !reflection) {
                SetMetalError(error, std::string(stage) + " Metal compute pipeline creation failed", detail);
                return nil;
            }
            *bindings = reflection.bindings;
            return result;
        };
        state->local = compute(msl->vertex.shader, "Local shader", &local_bindings);
        if (!state->local) return nullptr;
        state->hull = compute(msl->hull.shader, "Hull shader", &hull_bindings);
        if (!state->hull) return nullptr;
        id<MTLFunction> domain = function(msl->domain.shader, "Domain shader");
        if (!domain) return nullptr;
        id<MTLFunction> fragment = nil;
        {
            // The tessellation stage store writes zero outputs and no dual flag.
            metal::FragmentAliasScope alias(msl->fragment, 0, false, metal::FragmentAliasKind::Tessellation);
            fragment = function(msl->fragment.shader, "Fragment shader");
        }
        if (!fragment) return nullptr;

        MTLRenderPipelineDescriptor* layout = [render_layout copy];
        layout.vertexFunction = domain;
        layout.fragmentFunction = fragment;
        layout.vertexDescriptor = nil;
        layout.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        layout.maxTessellationFactor =
            [device supportsFamily:MTLGPUFamilyApple5] || [device supportsFamily:MTLGPUFamilyMac2] ? 64 : 16;
        layout.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
        layout.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeNone;
        layout.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
        layout.tessellationFactorScaleEnabled = NO;
        layout.tessellationPartitionMode = PartitionMode(msl->partition);
        layout.tessellationOutputWindingOrder = msl->winding == MetalPatchWinding::Clockwise
                                                   ? MTLWindingCounterClockwise : MTLWindingClockwise;
        NSError* detail = nil;
        MTLRenderPipelineReflection* reflection = nil;
        state->render = cache.Render(device, layout, kReflection, &reflection, &detail);
        if (!state->render || !reflection) {
            SetMetalError(error, "Metal tessellation render pipeline creation failed", detail);
            return nullptr;
        }
        state->render_layout = layout;
        for (id<MTLBinding> binding in reflection.vertexBindings) {
            if (binding.isUsed && binding.isArgument && binding.type == MTLBindingTypeBuffer &&
                binding.index == Slots::factors && [binding.name isEqualToString:@"spvTessLevel"]) {
                state->domain_reads_factors = true;
            }
        }
        if (!ReflectMetalShaderStage(msl->vertex, local_bindings, {Slots::index, Slots::control_point_output},
                                     state->stages[0], error) ||
            !ReflectMetalShaderStage(msl->hull, hull_bindings,
                                     {Slots::control_point_input, Slots::control_point_output,
                                      Slots::patch_constant_output, Slots::factors, Slots::hull_parameters},
                                     state->stages[1], error) ||
            !ReflectMetalShaderStage(msl->domain, reflection.vertexBindings,
                                     {Slots::control_point_input, Slots::patch_constant_input, Slots::factors},
                                     state->stages[2], error) ||
            !ReflectMetalShaderStage(msl->fragment, reflection.fragmentBindings, {}, state->stages[3], error)) {
            return nullptr;
        }
        for (auto* stage : {&msl->vertex, &msl->hull, &msl->domain, &msl->fragment}) {
            stage->shader = {};
        }
        state->programs = std::move(*msl);
        return std::unique_ptr<MetalTessellationPipeline>(new MetalTessellationPipeline(std::move(state)));
    }
    error = "Metal tessellation requires macOS 14 for MSL 3.1";
    return nullptr;
}

std::span<const MetalTessellationBinding> MetalTessellationPipeline::Bindings(
    MetalTessellationStage stage) const {
    const auto& programs = impl_->programs;
    switch (stage) {
    case MetalTessellationStage::Vertex: return programs.vertex.resources;
    case MetalTessellationStage::Hull: return programs.hull.resources;
    case MetalTessellationStage::Domain: return programs.domain.resources;
    case MetalTessellationStage::Fragment: return programs.fragment.resources;
    }
    return {};
}

bool MetalTessellationPipeline::UsesWritableResources() const {
    return std::ranges::any_of(impl_->stages, [](const MetalShaderStageLayout& stage) {
        return std::ranges::any_of(stage.arguments, &MetalShaderArgument::writable);
    });
}

bool MetalTessellationPipeline::MatchesGuestPatchState(std::uint32_t tess_config,
                                                       const MetalGuestPatchGeometry& geometry) const {
    return MatchesMetalGuestPatchState(impl_->programs, tess_config, geometry);
}

std::optional<MetalTessellationPipeline::PreparedDraw> MetalTessellationPipeline::Impl::Plan(
    const MetalTessellationDraw& draw, NSUInteger& cursor, NSUInteger limit, std::string& error) const {
    const auto dispatch = PlanMetalTessellationDraw(programs, draw.elements_per_instance, draw.instance_count,
        static_cast<std::uint32_t>(local.threadExecutionWidth), static_cast<std::uint32_t>(hull.threadExecutionWidth),
        static_cast<std::uint32_t>(hull.maxTotalThreadsPerThreadgroup), limit, error);
    if (!dispatch) return std::nullopt;
    PreparedDraw result{.dispatch = *dispatch};
    constexpr auto max_index = std::numeric_limits<std::uint32_t>::max();
    if (draw.first_instance > max_index - (draw.instance_count - 1)) {
        error = "Metal tessellation draw exceeds the instance ID range";
        return std::nullopt;
    }
    if (const auto* indices = std::get_if<MetalTessellationIndexBuffer>(&draw.vertex_source)) {
        const auto stride = MetalIndexElementBytes(indices->format);
        const auto bytes = std::uint64_t{stride} * draw.elements_per_instance;
        if (indices->format != index_format || stride == 0 || indices->offset % stride ||
            !FitsBuffer({indices->buffer, indices->offset, bytes}, device)) {
            error = "Metal tessellation draw has an invalid index format or buffer range";
            return std::nullopt;
        }
        result.vertex_origin = static_cast<std::uint32_t>(indices->base_vertex);
    } else {
        result.vertex_origin = std::get<std::uint32_t>(draw.vertex_source);
        if (index_format || result.vertex_origin > max_index - (draw.elements_per_instance - 1)) {
            error = "Metal tessellation draw has an invalid nonindexed vertex range";
            return std::nullopt;
        }
    }
    if (!AppendScratch(cursor, dispatch->vertex_output_bytes, limit, result.local_offset) ||
        !AppendScratch(cursor, dispatch->hull_output_bytes, limit, result.hull_offset) ||
        !AppendScratch(cursor, dispatch->patch_constant_bytes, limit, result.patch_offset) ||
        !AppendScratch(cursor, dispatch->tessellation_factor_bytes, limit, result.factor_offset)) {
        error = "Metal tessellation pass exceeds its scratch buffer range";
        return std::nullopt;
    }
    return result;
}

std::optional<NSUInteger> MetalTessellationPipeline::ScratchBytes(
    std::span<const MetalTessellationDraw> draws, std::string& error) const {
    error.clear();
    NSUInteger cursor = 0;
    for (const auto& draw : draws) {
        if (!impl_->Plan(draw, cursor, impl_->device.maxBufferLength, error)) {
            return std::nullopt;
        }
    }
    return cursor;
}

bool MetalTessellationPipeline::EncodePass(
    id<MTLCommandBuffer> commands, MTLRenderPassDescriptor* pass, MTLViewport viewport,
    id<MTLDepthStencilState> depth_state, std::span<const MetalTessellationDraw> draws,
    MetalTessellationBuffer scratch, std::string& error, MetalStencilReferences stencil_refs) const {
    error.clear();
    const auto& state = *impl_;
    if (!commands || commands.device != state.device || commands.status > MTLCommandBufferStatusEnqueued ||
        !pass || draws.empty() || (depth_state && depth_state.device != state.device) ||
        !FitsBuffer(scratch, state.device) || scratch.offset % kScratchAlignment ||
        scratch.buffer.hazardTrackingMode == MTLHazardTrackingModeUntracked) {
        error = "Metal tessellation pass requires an uncommitted command buffer and tracked scratch on its device";
        return false;
    }
    if (!(viewport.width > 0 && viewport.height > 0) || !std::isfinite(viewport.width) ||
        !std::isfinite(viewport.height) || !std::isfinite(viewport.originX) ||
        !std::isfinite(viewport.originY) || !std::isfinite(viewport.znear) || !std::isfinite(viewport.zfar)) {
        error = "Metal tessellation pass requires a finite, nonempty viewport";
        return false;
    }
    PreparedBatch prepared;
    if (!PrepareBatch(pass, draws, scratch, prepared, error)) return false;
    const bool concurrent = draws.size() > 1;
    const auto dispatch = concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
    id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoderWithDispatchType:dispatch];
    if (!compute) {
        error = "Could not create the Metal tessellation compute encoder";
        return false;
    }
    compute.label = @"tess-compute";
    ComputeState bindings{compute};
    EncodeLocal(bindings, scratch.buffer, draws, prepared);
    if (concurrent) [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];
    EncodeHull(bindings, scratch.buffer, draws, prepared);
    [compute endEncoding];

    if (state.programs.domain_writes_layer && pass.renderTargetArrayLength == 0) {
        pass = [pass copy];
        pass.renderTargetArrayLength = 1;
    }
    id<MTLRenderCommandEncoder> render = [commands renderCommandEncoderWithDescriptor:pass];
    if (!render) {
        error = "Could not create the Metal tessellation render encoder";
        return false;
    }
    render.label = @"tess-render";
    EncodeRender(render, viewport, depth_state, MetalRasterPassScissor(pass), pass.stencilAttachment.texture != nil,
                 draws, prepared, scratch, stencil_refs);
    [render endEncoding];
    return true;
}

bool MetalTessellationPipeline::DomainWritesLayer() const {
    return impl_->programs.domain_writes_layer;
}

bool MetalTessellationPipeline::PrepareBatch(MTLRenderPassDescriptor* pass,
                                             std::span<const MetalTessellationDraw> draws,
                                             MetalTessellationBuffer scratch, PreparedBatch& prepared,
                                             std::string& error) const {
    error.clear();
    const auto& state = *impl_;
    if (!pass || draws.empty() || !FitsBuffer(scratch, state.device) || scratch.offset % kScratchAlignment ||
        scratch.buffer.hazardTrackingMode == MTLHazardTrackingModeUntracked) {
        error = "Metal tessellation compute requires a render pass and tracked scratch";
        return false;
    }
    const auto matches = [&](id<MTLTexture> texture, MTLPixelFormat format) {
        return format == MTLPixelFormatInvalid ? !texture
            : texture && texture.device == state.device && texture.pixelFormat == format &&
              texture.sampleCount == state.render_layout.rasterSampleCount;
    };
    std::array<id<MTLTexture>, 10> attachments{};
    for (NSUInteger i = 0; i < 8; ++i) {
        if (!matches(pass.colorAttachments[i].texture, state.render_layout.colorAttachments[i].pixelFormat)) {
            error = "Metal tessellation color attachment does not match its pipeline";
            return false;
        }
        attachments[i] = RootMetalTexture(pass.colorAttachments[i].texture);
    }
    if (!matches(pass.depthAttachment.texture, state.render_layout.depthAttachmentPixelFormat) ||
        !matches(pass.stencilAttachment.texture, state.render_layout.stencilAttachmentPixelFormat)) {
        error = "Metal tessellation depth or stencil attachment does not match its pipeline";
        return false;
    }
    attachments[8] = RootMetalTexture(pass.depthAttachment.texture);
    attachments[9] = RootMetalTexture(pass.stencilAttachment.texture);
    if (draws.size() > 1 && UsesWritableResources()) {
        error = "Tessellation draws that write guest resources require separate render passes";
        return false;
    }

    prepared.clear();
    prepared.reserve(draws.size());
    NSUInteger cursor = scratch.offset;
    for (const auto& draw : draws) {
        auto item = state.Plan(draw, cursor, scratch.offset + scratch.length, error);
        if (!item) return false;
        if (const auto* indices = std::get_if<MetalTessellationIndexBuffer>(&draw.vertex_source);
            indices && indices->buffer == scratch.buffer) {
            error = "Metal tessellation indices cannot alias the scratch buffer";
            return false;
        }
        for (std::size_t stage = 0; stage < state.stages.size(); ++stage) {
            if (!ValidateMetalShaderResources(state.stages[stage], draw.resources[stage], state.device,
                                              scratch.buffer, attachments, item->sizes[stage], error)) {
                return false;
            }
        }
        prepared.push_back(std::move(*item));
    }

    return true;
}

void MetalTessellationPipeline::ComputeState::SetBuffer(__unsafe_unretained id<MTLBuffer> buffer,
                                                        NSUInteger offset, NSUInteger slot) {
    auto& previous = buffers[slot];
    if (previous.buf != buffer) {
        [encoder setBuffer:buffer offset:offset atIndex:slot];
    } else if (previous.off != offset) {
        [encoder setBufferOffset:offset atIndex:slot];
    }
    previous = {buffer, offset};
}

void MetalTessellationPipeline::ComputeState::SetPipeline(__unsafe_unretained id<MTLComputePipelineState> next) {
    if (pipeline == next) return;
    [encoder setComputePipelineState:next];
    pipeline = next;
}

static void BindTessellationInputs(MetalTessellationPipeline::ComputeState& state,
                                   const MetalShaderStageLayout& layout,
                                   std::span<const MetalTessellationResource> resources,
                                   const MetalShaderBufferSizes& sizes) {
    BindResources(layout, resources,
        [&](id<MTLBuffer> buffer, NSUInteger offset, NSUInteger slot) {
            state.SetBuffer(buffer, offset, slot);
            if (slot == Slots::sizes) state.sizes.reset();
        }, [&](id<MTLTexture> texture, NSUInteger slot) {
            if (state.textures[slot] == texture) return;
            [state.encoder setTexture:texture atIndex:slot];
            state.textures[slot] = texture;
        }, [&](id<MTLSamplerState> sampler, NSUInteger slot) {
            if (state.samplers[slot] == sampler) return;
            [state.encoder setSamplerState:sampler atIndex:slot];
            state.samplers[slot] = sampler;
        });
    if (layout.uses_buffer_sizes && state.sizes != sizes) {
        [state.encoder setBytes:sizes.data() length:sizeof(sizes) atIndex:Slots::sizes];
        state.buffers[Slots::sizes] = {};
        state.sizes = sizes;
    }
}

void MetalTessellationPipeline::EncodeLocal(ComputeState& compute, id<MTLBuffer> scratch,
                                            std::span<const MetalTessellationDraw> draws,
                                            const PreparedBatch& prepared) const {
    compute.SetPipeline(impl_->local);
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        const auto& item = prepared[i];
        const auto& plan = item.dispatch;
        BindTessellationInputs(compute, impl_->stages[0], draw.resources[0], item.sizes[0]);
        if (const auto* indices = std::get_if<MetalTessellationIndexBuffer>(&draw.vertex_source)) {
            compute.SetBuffer(indices->buffer, indices->offset, Slots::index);
        }
        compute.SetBuffer(scratch, item.local_offset, Slots::control_point_output);
        [compute.encoder setStageInRegion:MTLRegionMake2D(item.vertex_origin, draw.first_instance,
                                                 plan.vertex_threads_x, plan.vertex_threads_y)];
        [compute.encoder dispatchThreads:MTLSizeMake(plan.vertex_threads_x, plan.vertex_threads_y, 1)
             threadsPerThreadgroup:MTLSizeMake(plan.vertex_group_width, 1, 1)];
    }
}

void MetalTessellationPipeline::EncodeHull(ComputeState& compute, id<MTLBuffer> scratch,
                                           std::span<const MetalTessellationDraw> draws,
                                           const PreparedBatch& prepared) const {
    compute.SetPipeline(impl_->hull);
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        const auto& item = prepared[i];
        const auto& plan = item.dispatch;
        BindTessellationInputs(compute, impl_->stages[1], draw.resources[1], item.sizes[1]);
        compute.SetBuffer(scratch, item.local_offset, Slots::control_point_input);
        compute.SetBuffer(scratch, item.hull_offset, Slots::control_point_output);
        if (plan.patch_constant_bytes) {
            compute.SetBuffer(scratch, item.patch_offset, Slots::patch_constant_output);
        }
        compute.SetBuffer(scratch, item.factor_offset, Slots::factors);
        const std::array parameters{impl_->programs.input_control_points, plan.patch_count};
        [compute.encoder setBytes:parameters.data() length:sizeof(parameters) atIndex:Slots::hull_parameters];
        compute.buffers[Slots::hull_parameters] = {};
        [compute.encoder dispatchThreads:MTLSizeMake(plan.hull_threads, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(plan.hull_group_width, 1, 1)];
    }
}

void MetalTessellationPipeline::EncodeRender(id<MTLRenderCommandEncoder> render,
                                             MTLViewport viewport, id<MTLDepthStencilState> depth_state,
                                             MTLScissorRect pass_scissor, bool has_stencil,
                                             std::span<const MetalTessellationDraw> draws,
                                             const PreparedBatch& prepared,
                                             MetalTessellationBuffer scratch,
                                             MetalStencilReferences stencil_refs) const {
    const auto& state = *impl_;
    [render setRenderPipelineState:state.render];
    [render setViewport:viewport];
    if (depth_state) {
        [render setDepthStencilState:depth_state];
    }
    if (has_stencil) {
        [render setStencilFrontReferenceValue:stencil_refs.front backReferenceValue:stencil_refs.back];
    }
    std::optional<float> blend_alpha;
    std::optional<MetalDepthBiasState> current_bias;
    std::optional<bool> current_depth_clamp;
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        if (blend_alpha != draw.blend_alpha) {
            [render setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:draw.blend_alpha];
            blend_alpha = draw.blend_alpha;
        }
        if (current_bias != draw.depth_bias) {
            if (draw.depth_bias.enabled) {
                [render setDepthBias:draw.depth_bias.constant
                          slopeScale:draw.depth_bias.slope
                               clamp:draw.depth_bias.clamp];
            } else {
                [render setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
            }
            current_bias = draw.depth_bias;
        }
        if (current_depth_clamp != draw.depth_clamp) {
            [render setDepthClipMode:draw.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            current_depth_clamp = draw.depth_clamp;
        }
        MTLScissorRect scissor = pass_scissor;
        if (draw.scissor) {
            const auto x0 = std::min(draw.scissor->x, pass_scissor.width);
            const auto y0 = std::min(draw.scissor->y, pass_scissor.height);
            const auto x1 = std::min(draw.scissor->x + draw.scissor->width, pass_scissor.width);
            const auto y1 = std::min(draw.scissor->y + draw.scissor->height, pass_scissor.height);
            scissor = (x1 > x0 && y1 > y0) ? MTLScissorRect{x0, y0, x1 - x0, y1 - y0} : MTLScissorRect{0, 0, 0, 0};
        }
        const auto& item = prepared[i];
        SetMetalRasterFaces(render, draw.faces, scissor);
        BindMetalVertexResources(render, state.stages[2], draw.resources[2], item.sizes[2]);
        BindMetalFragmentResources(render, state.stages[3], draw.resources[3], item.sizes[3]);
        [render setVertexBuffer:scratch.buffer offset:item.hull_offset atIndex:Slots::control_point_input];
        if (state.programs.domain_reads_patch_constants) {
            [render setVertexBuffer:scratch.buffer offset:item.patch_offset atIndex:Slots::patch_constant_input];
        }
        if (state.domain_reads_factors) {
            [render setVertexBuffer:scratch.buffer offset:item.factor_offset atIndex:Slots::factors];
        }
        [render setTessellationFactorBuffer:scratch.buffer offset:item.factor_offset instanceStride:0];
        [render drawPatches:state.programs.output_control_points patchStart:0
                 patchCount:item.dispatch.patch_count patchIndexBuffer:nil
             patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
    }
}

} // namespace armgt
