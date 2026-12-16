#pragma once

#import <Metal/Metal.h>

#include "armgt/metal_tessellation_shader.hpp"

#include <array>
#include <initializer_list>
#include <variant>

namespace armgt {

struct MetalTessellationBuffer {
    id<MTLBuffer> buffer;
    NSUInteger offset;
    NSUInteger length;
    bool cpu_snapshot = false;
    NSUInteger guest_length = 0; // Nonzero when Metal needs padding beyond the guest descriptor.
};

struct MetalTessellationSampledTexture {
    id<MTLTexture> texture;
    id<MTLSamplerState> sampler;
};

using MetalTessellationResource = std::variant<
    MetalTessellationBuffer, id<MTLTexture>, id<MTLSamplerState>, MetalTessellationSampledTexture>;

// Zero-ARC trivially-destructible resource descriptor for hot raster batches where the
// caller guarantees object lifetimes across EncodeDraws (e.g. via caches / batch pin list).
struct MetalFastResource {
    enum class Tag : std::uint8_t { Empty, Buffer, Texture, Sampler, SampledTexture };
    Tag tag = Tag::Empty;
    bool cpu_snapshot = false;
    bool non_attachment = false;
    // Sampled textures can carry a sampler, but neither a texture nor a
    // sampler carries buffer metadata. Keep the aligned offset independent
    // because resource validation inspects it before checking the tag.
    union {
        __unsafe_unretained id<MTLBuffer> buffer = nil;
        __unsafe_unretained id<MTLTexture> texture;
    };
    NSUInteger offset = 0;
    NSUInteger length = 0;
    union {
        NSUInteger guest_length = 0;
        __unsafe_unretained id<MTLSamplerState> sampler;
    };

    static MetalFastResource MakeBuffer(__unsafe_unretained id<MTLBuffer> b, NSUInteger off,
                                        NSUInteger len, bool snap = false, NSUInteger glen = 0) noexcept {
        MetalFastResource r;
        r.tag = Tag::Buffer;
        r.cpu_snapshot = snap;
        r.buffer = b;
        r.offset = off;
        r.length = len;
        r.guest_length = glen;
        return r;
    }
    static MetalFastResource MakeTexture(__unsafe_unretained id<MTLTexture> t, bool non_att = false) noexcept {
        MetalFastResource r;
        r.tag = Tag::Texture;
        r.non_attachment = non_att;
        r.texture = t;
        return r;
    }
    static MetalFastResource MakeSampler(__unsafe_unretained id<MTLSamplerState> s) noexcept {
        MetalFastResource r;
        r.tag = Tag::Sampler;
        r.sampler = s;
        return r;
    }
};
static_assert(std::is_trivially_copyable_v<MetalFastResource>);
static_assert(std::is_trivially_destructible_v<MetalFastResource>);
static_assert(sizeof(MetalFastResource) <= 5 * sizeof(NSUInteger));

using MetalShaderBufferSizes = std::array<std::uint32_t, 31>;

struct MetalShaderArgument {
    MetalTessellationResourceKind kind;
    NSUInteger slot;
    NSUInteger sampler_slot;
    NSUInteger buffer_size = 1;
    NSUInteger buffer_alignment = 1;
    std::optional<MTLTextureType> texture_type;
    MTLTextureUsage texture_usage = MTLTextureUsageUnknown;
    bool writable = false;
};

struct MetalShaderStageLayout {
    std::vector<MetalShaderArgument> arguments;
    bool uses_buffer_sizes = false;
    bool has_textures = false;
};

[[nodiscard]] bool ReflectMetalShaderStage(
    const MetalTessellationMslStage& msl, NSArray<id<MTLBinding>>* reflected,
    std::initializer_list<NSUInteger> generated_slots, MetalShaderStageLayout& layout,
    std::string& error) API_AVAILABLE(macos(13.0));

id<MTLTexture> RootMetalTexture(id<MTLTexture> texture);

[[nodiscard]] bool ValidateMetalShaderResources(
    const MetalShaderStageLayout& layout, std::span<const MetalTessellationResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device = false);

[[nodiscard]] bool ValidateMetalShaderResourcesUnretained(
    const MetalShaderStageLayout& layout, std::span<const MetalTessellationResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const __unsafe_unretained id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device = false);

[[nodiscard]] bool ValidateMetalShaderResourcesFast(
    const MetalShaderStageLayout& layout, std::span<const MetalFastResource> values,
    __unsafe_unretained id<MTLDevice> device, __unsafe_unretained id<MTLBuffer> scratch,
    std::span<const __unsafe_unretained id<MTLTexture>> attachments,
    MetalShaderBufferSizes& sizes, std::string& error, bool trusted_device = false);

void BindMetalVertexResources(id<MTLRenderCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                              std::span<const MetalTessellationResource> values,
                              const MetalShaderBufferSizes& sizes);

void BindMetalFragmentResources(id<MTLRenderCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                                std::span<const MetalTessellationResource> values,
                                const MetalShaderBufferSizes& sizes);

void BindMetalComputeResources(id<MTLComputeCommandEncoder> encoder, const MetalShaderStageLayout& layout,
                               std::span<const MetalTessellationResource> values,
                               const MetalShaderBufferSizes& sizes);

} // namespace armgt
