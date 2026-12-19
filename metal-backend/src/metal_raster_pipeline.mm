#include "metal_raster_pipeline.h"
#include "metal_direct.h"
#include "metal_direct_link.h"
#include "metal_direct_ui.h"
#include "metal_direct_eqaa.h"
#include "metal_direct_vertex_cache.h"
#include "metal_direct_vertex_stage.h"
#include "metal_pixel_sampling.h"
#include "metal_fragment_direct.h"
#include "metal_fragment_partners.h"

#include "metal_msl_library.h"
#include "metal_race_warmup.h"
#include "metal_pipeline_archives.h"
#include "metal_pipeline_demand_trace.h"
#include "metal_compile_profile.h"
#include "metal_spirv_compiler.h"

#include <algorithm>
#include <pthread.h>
#include <pthread/qos.h>
#include <thread>
#include <string>
#include <cstring>
#include <cstdlib>
#include <cctype>
#include <atomic>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace armgt {
std::atomic<std::uint64_t> g_depth_only_fragment_dropped{0};
namespace {

// SPIRV-Cross emits the logical export already rearranged into storage
// order. Fetch the prior pixel from the tile so overlapping primitives in
// the same draw see one another's writes. Both reverse layouts store A in R.
// On multisample targets [[color(0)]] fetches the individual sample (MSL §5.5).
bool AddReversedAlphaFetch(MetalMslSource& program) {
    auto& source = program.source;
    constexpr std::string_view attr = " [[color(0)]];";
    const auto output = source.find(attr);
    if (output == std::string::npos || source.find(attr, output + 1) != std::string::npos) return false;
    const auto name_start = source.rfind("float4 ", output);
    if (name_start == std::string::npos) return false;
    const auto name = source.substr(name_start + 7, output - name_start - 7);
    if (name.empty() || !std::ranges::all_of(name, [](unsigned char ch) {
            return std::isalnum(ch) || ch == '_';
        })) return false;
    const auto fragment = source.find("fragment ", output);
    const auto entry = " " + program.entry_point + "(";
    auto pos = source.find(entry, fragment);
    if (pos == std::string::npos) return false;
    pos += entry.size();
    const std::string parameter = "float4 armgtDst [[color(0)]]";
    source.insert(pos, source[pos] == ')' ? parameter : parameter + ", ");

    // Cover early returns as well as the final export. Restrict this lowering
    // to the translator's known return form, including its local result name.
    constexpr std::string_view ret = "return out;";
    const std::string body = "{ float4 armgtSrc = saturate(out." + name + "); "
        "out." + name + " = float4(armgtDst.x * (1.0f - armgtSrc.x), "
        "armgtSrc.yzw * armgtDst.x + armgtDst.yzw * armgtSrc.yzw); return out; }";
    bool found = false;
    while ((pos = source.find("return ", pos)) != std::string::npos) {
        if (source.compare(pos, ret.size(), ret) != 0) return false;
        source.replace(pos, ret.size(), body);
        pos += body.size();
        found = true;
    }
    return found;
}

// A depth-only pass never reads fragment colours, so a fragment function that cannot discard,
// export depth/stencil/coverage or write memory changes nothing but GPU time. GT7's shadow
// cascades keep the full material PS bound (one has 25 texture samples per shadow texel).
// Rasterize such pipelines without a fragment function. ARMGT_KEEP_DEPTH_ONLY_PS=1 keeps it.
bool DepthOnlyFragmentIsInert(const std::string& msl) {
    static const bool keep = [] {
        const char* env = std::getenv("ARMGT_KEEP_DEPTH_ONLY_PS");
        return env && std::strcmp(env, "0") != 0;
    }();
    if (keep) return false;
    for (const char* effect : {"discard_fragment", "[[depth(", "[[stencil]]", "[[sample_mask", "access::write",
                               "access::read_write", "atomic", "imageblock", "raster_order_group"}) {
        if (msl.find(effect) != std::string::npos) return false;
    }
    // SPIRV-Cross declares writable buffers "device T&"; read-only ones are "const device T&".
    for (auto pos = msl.find("device"); pos != std::string::npos; pos = msl.find("device", pos + 6)) {
        const bool word_start = pos == 0 || !(std::isalnum(static_cast<unsigned char>(msl[pos - 1])) || msl[pos - 1] == '_');
        const bool word_end = pos + 6 >= msl.size() ||
                              !(std::isalnum(static_cast<unsigned char>(msl[pos + 6])) || msl[pos + 6] == '_');
        if (!word_start || !word_end) continue;
        if (pos < 6 || msl.compare(pos - 6, 6, "const ") != 0) return false;
    }
    return true;
}

constexpr unsigned kFragmentUniformIndex = 0;

struct ReflectedResource {
    spvc_resource_type type;
    const char* name;
};

constexpr ReflectedResource kReflectedResources[] = {
    {SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, "uniform buffer"},
    {SPVC_RESOURCE_TYPE_STORAGE_BUFFER, "storage buffer"},
    {SPVC_RESOURCE_TYPE_SUBPASS_INPUT, "subpass input"},
    {SPVC_RESOURCE_TYPE_STORAGE_IMAGE, "storage image"},
    {SPVC_RESOURCE_TYPE_SAMPLED_IMAGE, "sampled image"},
    {SPVC_RESOURCE_TYPE_ATOMIC_COUNTER, "atomic counter"},
    {SPVC_RESOURCE_TYPE_PUSH_CONSTANT, "push constant"},
    {SPVC_RESOURCE_TYPE_SEPARATE_IMAGE, "separate image"},
    {SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS, "separate sampler"},
    {SPVC_RESOURCE_TYPE_ACCELERATION_STRUCTURE, "acceleration structure"},
    {SPVC_RESOURCE_TYPE_SHADER_RECORD_BUFFER, "shader record buffer"},
    {SPVC_RESOURCE_TYPE_GL_PLAIN_UNIFORM, "plain uniform"},
    {SPVC_RESOURCE_TYPE_TENSOR, "tensor"},
};

enum class RasterStage { Vertex, Fragment };

std::optional<MetalMslSource> TranslateShader(
    std::span<const std::uint32_t> words, RasterStage shader_stage,
    std::optional<MetalRasterUniformSlot>& fragment_uniform, std::string& error, bool flip_y = true) {
    const bool is_vertex = shader_stage == RasterStage::Vertex;
    const auto model = is_vertex ? SpvExecutionModelVertex : SpvExecutionModelFragment;
    const std::string stage = is_vertex ? "Vertex shader" : "Fragment shader";
    const auto shader = MetalSpirvCompiler::Create(words, model, stage.c_str(), error);
    if (!shader) {
        return std::nullopt;
    }
    const auto compiler = shader->Handle();
    const auto resources = shader->Resources();
    const auto check = [&](spvc_result result, const char* operation) {
        return shader->Check(result, operation);
    };

    const spvc_reflected_resource* list = nullptr;
    std::size_t count = 0;
    for (const auto& resource : kReflectedResources) {
        if (!check(spvc_resources_get_resource_list_for_type(resources, resource.type, &list, &count),
                   "reflect bindings")) {
            error += " (";
            error += resource.name;
            error += ")";
            return std::nullopt;
        }
        if (count == 0) {
            continue;
        }
        const auto id = list[0].id;
        const auto set = spvc_compiler_get_decoration(compiler, id, SpvDecorationDescriptorSet);
        const auto binding = spvc_compiler_get_decoration(compiler, id, SpvDecorationBinding);
        const auto type = spvc_compiler_get_type_handle(compiler, list[0].type_id);
        const bool has_binding = spvc_compiler_has_decoration(compiler, id, SpvDecorationBinding);
        if (!is_vertex && resource.type == SPVC_RESOURCE_TYPE_UNIFORM_BUFFER && count == 1 &&
            has_binding && spvc_compiler_has_decoration(compiler, id, SpvDecorationDescriptorSet) &&
            spvc_type_get_num_array_dimensions(type) == 0) {
            spvc_msl_resource_binding_2 mapping;
            spvc_msl_resource_binding_init_2(&mapping);
            mapping.stage = model;
            mapping.desc_set = set;
            mapping.binding = binding;
            mapping.count = 1;
            mapping.msl_buffer = kFragmentUniformIndex;
            if (!check(spvc_compiler_msl_add_resource_binding_2(compiler, &mapping),
                       "map fragment uniform buffer")) {
                return std::nullopt;
            }
            fragment_uniform = MetalRasterUniformSlot{set, binding};
            continue;
        }
        error = stage + " requires an unsupported " + resource.name;
        if (has_binding) {
            error += " at set " + std::to_string(set) + ", binding " + std::to_string(binding);
        }
        return std::nullopt;
    }

    if (is_vertex ? !ValidateMetalRasterVertex(*shader, error)
                  : !CheckMetalRasterFragmentColor(*shader, false, error)) {
        return std::nullopt;
    }

    // Vulkan's positive-height viewport puts negative NDC Y at the top. Metal puts positive Y there.
    if (!shader->SetBool(SPVC_COMPILER_OPTION_FLIP_VERTEX_Y, is_vertex && flip_y)) {
        return std::nullopt;
    }
    auto msl = shader->Compile();
    if (msl && spvc_compiler_msl_is_rasterization_disabled(compiler)) {
        error = stage + " resulted in rasterization-disabled MSL";
        return std::nullopt;
    }
    return msl;
}

bool CheckMetalBindings(NSArray<id<MTLBinding>>* bindings, const char* stage,
                        id<MTLBufferBinding>* uniform, std::string& error) API_AVAILABLE(macos(13.0)) {
    // SPIRV-Cross can add Metal arguments that have no SPIR-V descriptor.
    for (id<MTLBinding> binding in bindings) {
        if (!binding.isArgument || !binding.isUsed) {
            continue;
        }
        if (uniform && !*uniform && binding.type == MTLBindingTypeBuffer &&
            binding.index == kFragmentUniformIndex && binding.access == MTLBindingAccessReadOnly) {
            *uniform = (id<MTLBufferBinding>)binding;
            continue;
        }
        const char* name = binding.name.UTF8String;
        error = std::string(stage) + " requires unsupported Metal argument " +
                (name ? name : "(unnamed)") + " at index " + std::to_string(binding.index);
        return false;
    }
    return true;
}

bool IsAttachment(id<MTLTexture> texture, id<MTLDevice> device, MTLPixelFormat format) {
    if (format == MTLPixelFormatInvalid) return !texture;
    return texture && texture.device == device && texture.pixelFormat == format &&
           (texture.textureType == MTLTextureType2D ||
            texture.textureType == MTLTextureType2DArray ||
            texture.textureType == MTLTextureType2DMultisample) &&
           texture.storageMode != MTLStorageModeMemoryless &&
           (texture.usage == MTLTextureUsageUnknown || (texture.usage & MTLTextureUsageRenderTarget));
}

} // namespace

MetalRasterColorAttachment MetalRasterTarget::ColorAttachment(std::size_t slot) const {
    return slot == 0 ? MetalRasterColorAttachment{color, color_slices, color_load, clear_color}
                     : extra_colors.at(slot - 1);
}

id<MTLTexture> MetalRasterTarget::ExtentTexture() const {
    if (multisample_color) return multisample_color;
    if (color) return color;
    for (const auto& attachment : extra_colors) {
        if (attachment.texture) return attachment.texture;
    }
    return depth ?: stencil;
}

MTLRenderPassDescriptor* MakeMetalRasterPass(const MetalRasterTarget& target, id<MTLDevice> device,
                                             MTLPixelFormat color_format, MTLPixelFormat depth_format,
                                             std::string& error) {
    const MetalRasterColorFormats formats{color_format};
    return MakeMetalRasterPass(target, device, formats, depth_format, error);
}

MTLRenderPassDescriptor* MakeMetalRasterPass(const MetalRasterTarget& target, id<MTLDevice> device,
                                             const MetalRasterColorFormats& color_formats,
                                             MTLPixelFormat depth_format, std::string& error) {
    id<MTLTexture> extent = target.ExtentTexture();
    if (!extent) {
        error = "Metal raster pass requires an attachment";
        return nil;
    }
    struct BoundSubresource {
        id<MTLTexture> root;
        NSUInteger level;
        NSUInteger first;
        NSUInteger count;
    };
    std::array<BoundSubresource, kMetalColorAttachments + 2> bound{};
    std::size_t binding_count = 0;
    std::uint32_t layers = 0;
    auto width = extent.width;
    auto height = extent.height;
    const auto validate = [&](id<MTLTexture> texture, MTLPixelFormat format, auto slices) {
        if (!IsAttachment(texture, device, format)) {
            error = "Metal raster pass attachments must match its pipeline formats and device";
            return false;
        }
        if (texture && texture.sampleCount != extent.sampleCount) {
            error = "Metal raster pass attachments must share a sample count";
            return false;
        }
        if (!slices.Valid() || slices.End() > (texture ? texture.arrayLength : 1u) ||
            (texture && layers && slices.count != layers)) {
            char detail[224];
            std::snprintf(detail, sizeof(detail),
                          "Metal raster pass has incompatible attachment layer ranges "
                          "(tex=%d %lux%lu fmt=%lu first=%u count=%u arr=%lu layers=%u)",
                          texture != nil,
                          texture ? static_cast<unsigned long>(texture.width) : 0ul,
                          texture ? static_cast<unsigned long>(texture.height) : 0ul,
                          texture ? static_cast<unsigned long>(texture.pixelFormat) : 0ul,
                          slices.first, slices.count,
                          texture ? static_cast<unsigned long>(texture.arrayLength) : 0ul, layers);
            error = detail;
            return false;
        }
        if (!texture) return true;
        auto* root = texture;
        NSUInteger first = slices.first;
        NSUInteger level = 0;
        while (root.parentTexture) {
            first += root.parentRelativeSlice;
            level += root.parentRelativeLevel;
            root = root.parentTexture;
        }
        for (const auto& other : std::span{bound}.first(binding_count)) {
            if (other.root == root && other.level == level &&
                first < other.first + other.count && other.first < first + slices.count) {
                error = "Metal raster pass attachments overlap the same texture subresource";
                return false;
            }
        }
        bound[binding_count++] = {root, level, first, slices.count};
        layers = slices.count;
        width = std::min(width, texture.width);
        height = std::min(height, texture.height);
        return true;
    };
    auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    for (std::size_t slot = 0; slot < color_formats.size(); ++slot) {
        auto attachment = target.ColorAttachment(slot);
        const bool resolve = !slot && target.multisample_color;
        if (resolve) {
            if (!IsAttachment(target.color, device, color_formats[slot]) ||
                target.color.textureType != MTLTextureType2D || target.color.sampleCount != 1 ||
                extent.textureType != MTLTextureType2DMultisample || extent.sampleCount <= 1 ||
                target.color.width != extent.width || target.color.height != extent.height ||
                (attachment.load == MetalRasterLoad::Load && target.color.usage != MTLTextureUsageUnknown &&
                 !(target.color.usage & MTLTextureUsageShaderRead))) {
                error = "Metal raster color resolve requires matching single and multisample textures";
                return nil;
            }
            attachment.texture = target.multisample_color;
        }
        if (!validate(attachment.texture, color_formats[slot], attachment.slices)) return nil;
        if (!attachment.texture) continue;
        auto* color = pass.colorAttachments[slot];
        color.texture = attachment.texture;
        color.slice = attachment.slices.first;
        color.loadAction = attachment.load == MetalRasterLoad::Clear ? MTLLoadActionClear
                         : attachment.load == MetalRasterLoad::DontCare ? MTLLoadActionDontCare
                         : MTLLoadActionLoad;
        color.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (resolve) color.resolveTexture = target.color;
        color.clearColor = attachment.clear_color;
    }
    if (!validate(target.depth, depth_format, target.depth_slices)) return nil;
    if (target.stencil && !validate(target.stencil, MTLPixelFormatStencil8, target.stencil_slices)) return nil;
    if (target.depth_load == MetalRasterLoad::Clear &&
        !(target.clear_depth >= 0.0 && target.clear_depth <= 1.0)) {
        error = "Metal raster pass clear depth must be in [0, 1]";
        return nil;
    }
    if (target.depth) {
        if (target.depth_load == MetalRasterLoad::Clear &&
            (target.depth.width != width || target.depth.height != height)) {
            error = "Metal depth load clear would extend past the raster area";
            return nil;
        }
        pass.depthAttachment.texture = target.depth;
        pass.depthAttachment.slice = target.depth_slices.first;
        pass.depthAttachment.loadAction =
            target.depth_load == MetalRasterLoad::Clear ? MTLLoadActionClear : MTLLoadActionLoad;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = target.clear_depth;
    }
    if (target.stencil) {
        pass.stencilAttachment.texture = target.stencil;
        pass.stencilAttachment.slice = target.stencil_slices.first;
        pass.stencilAttachment.loadAction = MTLLoadActionLoad;
        pass.stencilAttachment.storeAction = MTLStoreActionStore;
    }
    // A vertex stage may export Layer even when its attachment has a single slice.
    pass.renderTargetArrayLength = layers;
    if (target.render_width && target.render_width < width) width = target.render_width;
    if (target.render_height && target.render_height < height) height = target.render_height;
    pass.renderTargetWidth = width;
    pass.renderTargetHeight = height;
    return pass;
}

MTLScissorRect MetalRasterPassScissor(MTLRenderPassDescriptor* pass) {
    MTLScissorRect scissor{0, 0, pass.renderTargetWidth, pass.renderTargetHeight};
    const auto include = [&](MTLRenderPassAttachmentDescriptor* attachment) {
        id<MTLTexture> texture = attachment.texture;
        if (!texture || attachment.level >= texture.mipmapLevelCount) return;
        const auto width = std::max<NSUInteger>(1, texture.width >> attachment.level);
        const auto height = std::max<NSUInteger>(1, texture.height >> attachment.level);
        scissor.width = scissor.width ? std::min(scissor.width, width) : width;
        scissor.height = scissor.height ? std::min(scissor.height, height) : height;
    };
    for (std::size_t slot = 0; slot < kMetalColorAttachments; ++slot) include(pass.colorAttachments[slot]);
    include(pass.depthAttachment);
    include(pass.stencilAttachment);
    return scissor;
}

MTLScissorRect ResolveMetalGuestScissor(const MetalGraphicsState& state, MTLScissorRect pass_bounds) {
    const auto& s = state.scissor;
    if (!s.programmed) return pass_bounds;

    // Decode signed 16-bit screen scissor and 15-bit unsigned window/generic/viewport scissors
    // matching AmdGpu::Scissor / AmdGpu::ViewportScissor and shadGT vk_rasterizer.cpp.
    const auto s16_lo = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int16_t>(v & 0xffffu);
    };
    const auto s16_hi = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int16_t>(v >> 16);
    };
    const auto u15_lo = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int32_t>(v & 0x7fffu);
    };
    const auto u15_hi = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int32_t>((v >> 16) & 0x7fffu);
    };

    const bool enable_offset = (s.window_tl & (1u << 31)) == 0;
    const std::int32_t off_x = enable_offset ? s16_lo(s.window_offset) : 0;
    const std::int32_t off_y = enable_offset ? s16_hi(s.window_offset) : 0;

    std::int32_t tl_x = std::max({s16_lo(s.screen_tl), u15_lo(s.window_tl) + off_x,
                                  u15_lo(s.generic_tl) + off_x});
    std::int32_t tl_y = std::max({s16_hi(s.screen_tl), u15_hi(s.window_tl) + off_y,
                                  u15_hi(s.generic_tl) + off_y});
    std::int32_t br_x = std::min({s16_lo(s.screen_br), u15_lo(s.window_br) + off_x,
                                  u15_lo(s.generic_br) + off_x});
    std::int32_t br_y = std::min({s16_hi(s.screen_br), u15_hi(s.window_br) + off_y,
                                  u15_hi(s.generic_br) + off_y});

    if (s.mode_control & 2u) { // PA_SC_MODE_CNTL_0.VPORT_SCISSOR_ENABLE
        tl_x = std::max(tl_x, u15_lo(s.vport_tl));
        tl_y = std::max(tl_y, u15_hi(s.vport_tl));
        br_x = std::min(std::max<std::int32_t>(0, br_x), u15_lo(s.vport_br));
        br_y = std::min(std::max<std::int32_t>(0, br_y), u15_hi(s.vport_br));
    }

    const std::int32_t min_x = static_cast<std::int32_t>(pass_bounds.x);
    const std::int32_t min_y = static_cast<std::int32_t>(pass_bounds.y);
    const std::int32_t max_x = static_cast<std::int32_t>(pass_bounds.x + pass_bounds.width);
    const std::int32_t max_y = static_cast<std::int32_t>(pass_bounds.y + pass_bounds.height);
    const std::int32_t x0 = std::clamp(tl_x, min_x, max_x);
    const std::int32_t y0 = std::clamp(tl_y, min_y, max_y);
    const std::int32_t x1 = std::clamp(br_x, x0, max_x);
    const std::int32_t y1 = std::clamp(br_y, y0, max_y);
    if (x1 <= x0 || y1 <= y0) {
        return MTLScissorRect{0, 0, 0, 0};
    }
    return MTLScissorRect{
        static_cast<NSUInteger>(x0), static_cast<NSUInteger>(y0),
        static_cast<NSUInteger>(x1 - x0), static_cast<NSUInteger>(y1 - y0),
    };
}

MetalDepthBiasState ResolveMetalDepthBias(const MetalGraphicsState& state) {
    // PA_SU_SC_MODE_CNTL bits 11=front, 12=back, 13=para (NeedsBias).
    constexpr std::uint32_t kPolyOffsetFront = 1u << 11;
    constexpr std::uint32_t kPolyOffsetMask = 7u << 11;
    if ((state.polygon_control & kPolyOffsetMask) == 0) {
        return {};
    }
    const bool front = (state.polygon_control & kPolyOffsetFront) != 0;
    const float constant = front ? state.poly_offset.front_offset : state.poly_offset.back_offset;
    const float slope = (front ? state.poly_offset.front_scale : state.poly_offset.back_scale) / 16.0f;
    return {true, constant, slope, state.poly_offset.clamp};
}

bool ResolveMetalDepthClamp(const MetalGraphicsState& state) {
    // Matches shadGT vk_pipeline_cache.cpp:2837-2838:
    // depth_clamp_enable = !DB_RENDER_OVERRIDE.disable_viewport_clamp (bit 15)
    // depth_clip_enable = !(zclip_near_disable || zclip_far_disable) (bits 26, 27)
    const bool depth_clamp_enable = (state.depth_render_override & (1u << 15)) == 0;
    const bool zclip_disabled = (state.shaders.clipper_control & ((1u << 26) | (1u << 27))) != 0;
    return depth_clamp_enable && zclip_disabled;
}

id<MTLDepthStencilState> CreateMetalDepthState(id<MTLDevice> device, MetalDepthCompare compare,
                                               bool write, const std::optional<MetalStencilState>& stencil) {
    constexpr std::array compares{
        MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
        MTLCompareFunctionLessEqual, MTLCompareFunctionGreater, MTLCompareFunctionNotEqual,
        MTLCompareFunctionGreaterEqual, MTLCompareFunctionAlways,
    };
    auto* descriptor = [MTLDepthStencilDescriptor new];
    descriptor.depthCompareFunction = compares[static_cast<unsigned>(compare)];
    descriptor.depthWriteEnabled = write;
    if (stencil) {
        constexpr std::array ops{
            MTLStencilOperationKeep, MTLStencilOperationZero, MTLStencilOperationReplace,
            MTLStencilOperationIncrementClamp, MTLStencilOperationDecrementClamp, MTLStencilOperationInvert,
            MTLStencilOperationIncrementWrap, MTLStencilOperationDecrementWrap,
        };
        const auto make_face = [&](const MetalStencilFace& face) {
            auto* native = [MTLStencilDescriptor new];
            native.stencilCompareFunction = compares[static_cast<unsigned>(face.compare)];
            native.stencilFailureOperation = ops[static_cast<unsigned>(face.stencil_fail)];
            native.depthFailureOperation = ops[static_cast<unsigned>(face.depth_fail)];
            native.depthStencilPassOperation = ops[static_cast<unsigned>(face.pass)];
            native.readMask = face.read_mask;
            native.writeMask = face.write_mask;
            return native;
        };
        descriptor.frontFaceStencil = make_face(stencil->front);
        descriptor.backFaceStencil = make_face(stencil->back);
    }
    return [device newDepthStencilStateWithDescriptor:descriptor];
}

id<MTLTexture> MakeMetalSampledDepthView(id<MTLCommandBuffer> commands, id<MTLTexture> source,
    const MetalGuestSampledDepth& sample, std::size_t& remaining, std::string& error) {
    const auto& [first, count] = sample.slices;
    if (!sample.crop) {
        const bool array = sample.type == MetalGuestTextureType::Texture2DArray;
        if (array && first == 0 && count == source.arrayLength) return source;
        id<MTLTexture> view = [source newTextureViewWithPixelFormat:source.pixelFormat
            textureType:array ? MTLTextureType2DArray : MTLTextureType2D
                 levels:NSMakeRange(0, 1) slices:NSMakeRange(first, count)];
        if (!view) error = "Could not create sampled Metal depth slice view";
        return view;
    }

    const auto& crop = *sample.crop;
    if (!commands.device || commands.device != source.device || !commands.retainedReferences ||
        commands.status > MTLCommandBufferStatusEnqueued || source.textureType != MTLTextureType2DArray ||
        source.pixelFormat != MTLPixelFormatDepth32Float || first >= source.arrayLength || count != 1 ||
        source.width != sample.surface.width || source.height != sample.surface.height ||
        !crop.width || !crop.height || crop.width > source.width || crop.height > source.height ||
        source.hazardTrackingMode == MTLHazardTrackingModeUntracked) {
        error = "Cropped Metal depth compare view requires a matching tracked Depth32Float array slice";
        return nil;
    }
    const auto bytes = std::size_t{crop.width} * crop.height * sizeof(float);
    if (bytes > remaining) {
        error = "Metal depth compare copy exceeds the allocation limit";
        return nil;
    }
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
        width:crop.width height:crop.height mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.hazardTrackingMode = MTLHazardTrackingModeTracked;
    descriptor.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> view = [commands.device newTextureWithDescriptor:descriptor];
    if (!view) {
        error = "Could not allocate cropped Metal depth compare view";
        return nil;
    }
    id<MTLBlitCommandEncoder> copy = [commands blitCommandEncoder];
    if (!copy) {
        error = "Could not encode cropped Metal depth compare view";
        return nil;
    }
    const auto origin = MTLOriginMake(0, 0, 0);
    [copy copyFromTexture:source sourceSlice:first sourceLevel:0 sourceOrigin:origin
              sourceSize:MTLSizeMake(crop.width, crop.height, 1)
               toTexture:view destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
    [copy endEncoding];
    remaining -= bytes;
    return view;
}

// DirectQuadContext currently accepts only guest 0x4a: fractional odd,
// clockwise in the guest domain. Metal orders the generated triangles in
// the opposite sense. Face culling remains the guest rasterizer's choice.
void ConfigureDirectQuadRaster(MTLRenderPipelineDescriptor* descriptor) {
    descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    descriptor.maxTessellationFactor = 64;
    descriptor.tessellationPartitionMode = MTLTessellationPartitionModeFractionalOdd;
    descriptor.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
    descriptor.tessellationOutputWindingOrder = MTLWindingCounterClockwise;
    descriptor.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeNone;
    descriptor.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
}

void SetMetalRasterFaces(id<MTLRenderCommandEncoder> encoder, MetalRasterFaceState faces,
                         MTLScissorRect scissor) {
    [encoder setFrontFacingWinding:faces.clockwise ? MTLWindingClockwise : MTLWindingCounterClockwise];
    const auto cull = faces.cull == MetalFaceCull::Front ? MTLCullModeFront
                    : faces.cull == MetalFaceCull::Back ? MTLCullModeBack : MTLCullModeNone;
    [encoder setCullMode:cull];
    // An empty scissor suppresses fragments while leaving the vertex stages scheduled.
    [encoder setScissorRect:faces.cull == MetalFaceCull::Both ? MTLScissorRect{} : scissor];
}

std::optional<MetalRasterMslPrograms> PrepareMetalRasterPrograms(const MetalRasterPrograms& programs,
                                                                 std::string& error) {
    error.clear();
    std::optional<MetalRasterUniformSlot> fragment_uniform;
    auto vertex = TranslateShader(programs.vertex, RasterStage::Vertex, fragment_uniform, error, programs.flip_vertex_y);
    if (!vertex) {
        return std::nullopt;
    }
    auto fragment = TranslateShader(programs.fragment, RasterStage::Fragment, fragment_uniform, error);
    if (!fragment) {
        return std::nullopt;
    }
    return MetalRasterMslPrograms{std::move(*vertex), std::move(*fragment), fragment_uniform};
}

MetalRasterPipeline::MetalRasterPipeline(id<MTLRenderPipelineState> pipeline,
                                         id<MTLDepthStencilState> depth_state,
                                         MetalRasterColorFormats color_formats,
                                         MTLPixelFormat depth_format, bool stencil, NSUInteger sample_count,
                                         std::optional<FragmentUniform> fragment_uniform,
                                         std::array<GuestStage, 2> guest_stages, bool quad_domain)
    : pipeline_(pipeline), depth_state_(depth_state), color_formats_(color_formats), depth_format_(depth_format), stencil_(stencil),
      quad_domain_(quad_domain), sample_count_(sample_count), fragment_uniform_(fragment_uniform), guest_stages_(std::move(guest_stages)) {}

std::optional<MetalRasterPipeline> MetalRasterPipeline::Create(
    id<MTLDevice> device, const MetalRasterPrograms& programs, MTLPixelFormat color_format,
    std::string& error, MTLPixelFormat depth_format, MetalColorPipelineState color_state,
    MTLPrimitiveTopologyClass topology_class, bool stencil, NSUInteger sample_count) {
    MetalRasterColorLayout color_layout{};
    color_layout[0] = {color_format, color_state};
    return Create(device, programs, color_layout, error, depth_format, topology_class, stencil, nullptr, sample_count);
}

std::optional<MetalRasterPipeline> MetalRasterPipeline::Create(
    id<MTLDevice> device, const MetalRasterPrograms& programs, const MetalRasterColorLayout& color_layout,
    std::string& error, MTLPixelFormat depth_format, MTLPrimitiveTopologyClass topology_class, bool stencil,
    MetalFunctionCache* functions, NSUInteger sample_count, MetalPipelineArchives* archives, MetalRaceWarmup* race) {
    if (race && programs.guest_bindings && !programs.vertex.empty()) {
        const auto recipe = MetalRaceRecipe::From(programs, color_layout, depth_format, topology_class,
                                                   stencil, sample_count);
        if (auto prepared = race->Take(recipe)) {
            error.clear();
            return prepared;
        }
        const auto start = CompileProfileNowNs();
        MTLRenderPipelineDescriptor* captured = nil;
        const auto build = [&](MetalPipelineArchives* cache) {
            return Build(device, programs, color_layout, error, depth_format, topology_class, stencil, functions,
                         sample_count, cache, std::nullopt, race->CaptureDescriptors() ? &captured : nullptr);
        };
        std::optional<MetalRasterPipeline> result;
        if (auto block = race->WorkerArchive(device, recipe, archives)) {
            // Preserve normal MSL, reflection, resource checks and selector proofs.
            // Make retries a driver archive miss once without archive options.
            const auto loaded = CompileProfileNowNs();
            MetalPipelineArchives local(block);
            result = build(&local);
            const bool retry = !result && local.Hits();
            if (retry) {
                // Even a Metal hit is not a valid pipeline until reflection passes.
                captured = nil;
                result = build(archives);
            }
            if (TraceShaderWork()) {
                static std::atomic_uint records{};
                if (records.fetch_add(1, std::memory_order_relaxed) < 8192)
                    std::fprintf(stderr, "[armgt-live-archive] start=%llu lookup_ns=%llu hits=%zu misses=%zu "
                                         "retry=%u ready=%u flow=%llu\n",
                                 static_cast<unsigned long long>(start),
                                 static_cast<unsigned long long>(loaded - start), local.Hits(), local.Misses(),
                                 unsigned(retry), unsigned(!!result),
                                 metal::PipelineDemandTrace::current ? metal::PipelineDemandTrace::current->start : 0ULL);
            }
        } else {
            result = build(archives);
        }
        if (result) race->Track(recipe, *result, CompileProfileNowNs() - start, captured);
        return result;
    }
    return Build(device, programs, color_layout, error, depth_format, topology_class, stencil, functions,
                 sample_count, archives, std::nullopt);
}

// Every projected channel must be present in the compiled fragment and
// backed by the same typed layout on cache hits and on fresh builds.
static bool DirectFloatLayout(const MetalDirectFragment& fragment, const MetalRasterColorLayout& colors) {
    const auto& link = *fragment.link;
    const auto& io = link.io;
    if (link.raster_samples != 1 || link.rg_zero_alpha || io.z_export_format ||
        io.depth_shader_control != 0x10 || io.target_mask != io.shader_mask ||
        (link.raw_colors[0] != 15 && link.raw_colors[0] != 255 && link.raw_colors[0] != 65535) ||
        link.raw_colors[1] != io.shader_mask || link.raw_colors[2] != io.spi_color_format ||
        (io.target_mask & link.raw_colors[0]) != io.target_mask ||
        !std::holds_alternative<MetalDirectAir>(fragment.code)) return false;
    const auto out = fragment.Outputs();
    const unsigned count = out == 15 ? 4 : out == 3 ? 2 : out == 1 ? 1 : 0;
    if (!count || (count == 4 && (io.target_mask != 0x1337 || io.spi_color_format != 0x4444)) ||
        (count == 2 && ((io.target_mask != 0xff && io.target_mask != 0x71) || io.spi_color_format != 0x44)) ||
        (count == 1 && (io.target_mask > 7 || (io.spi_color_format != 4 &&
                                              !(io.target_mask == 1 && io.spi_color_format == 1))))) return false;
    MetalRasterColorLayout expected{};
    unsigned reverse = 0;
    for (unsigned i = count; i < link.float_info.size(); ++i)
        if (link.float_info[i]) return false;
    for (unsigned i = 0; i < count; ++i) {
        const auto info = link.float_info[i];
        const auto mask = (io.target_mask >> (4 * i)) & 15;
        const auto blend = colors[i].state.blend;
        if ((blend & (1u << 30)) || io.targets[i] != direct::IoTarget::Float ||
            !metal::DirectFloatChannels(info, mask)) return false;
        MTLPixelFormat format;
        switch (info) {
        case 0x40708: format = MTLPixelFormatR16Float; break;
        case 0x40710: format = MTLPixelFormatR32Float; break;
        case 0x40714: format = MTLPixelFormatRG16Float; break;
        case 0x40718: case 0x42718: case 0x4171c: format = MTLPixelFormatRG11B10Float; break;
        case 0x41730: reverse |= 1u << i; [[fallthrough]];
        case 0x40730: format = MTLPixelFormatRGBA16Float; break;
        default: return false;
        }
        expected[i] = {format, {blend, info & 0x187cu, mask}};
    }
    return colors == expected && reverse == (fragment.info ? fragment.info->reversed_float_targets : 0);
}

// Check both cache admission and isolated PSO construction. In particular,
// never widen an RGB-only guest write to RGBA on the native attachment.
bool DirectPrimaryWriteMask(const MetalDirectFragment& fragment, const MetalRasterColorLayout& colors,
                            bool native_vertex) {
    const auto* link = fragment.link.get();
    if (link && link->io.samples != 1 && link->raster_samples != 2) return false;
    if (fragment.info && fragment.info->abgr_source_alpha &&
        (!native_vertex || !link || link->raster_samples != 2)) return false;
    if (fragment.info && fragment.info->abgr_source_factors &&
        (!native_vertex || !link || link->raster_samples != 1 ||
         colors[0].format != MTLPixelFormatRGBA8Unorm || colors[0].state.info != 0x9028 ||
         colors[0].state.write_mask != 15 ||
         (colors[0].state.blend != 0x65010504 && colors[0].state.blend != 0x64000401))) return false;
    if (link && link->float_info[0]) return native_vertex && DirectFloatLayout(fragment, colors);
    if (fragment.Outputs() == 15 || (fragment.info && fragment.info->reversed_float_targets)) return false;
    const auto mask = colors[0].state.write_mask;
    if (mask != 7 && (!link || link->io.target_mask != 7)) return mask == 15;
    MetalRasterColorLayout expected{};
    const auto blend = colors[0].state.blend;
    expected[0] = {MTLPixelFormatRGBA16Float, {blend, 0x30, 7}};
    return native_vertex && link && colors == expected && !(blend & (1u << 30)) &&
        fragment.Outputs() == 1 && std::holds_alternative<MetalDirectAir>(fragment.code) &&
        link->raster_samples == 1 && !link->rg_zero_alpha &&
        (link->raw_colors == std::array{0x77777777u, 15u, 4u} ||
         (link->raw_colors == std::array{7u, 15u, 4u} && !link->vs_output_control &&
          link->io.fused_interpolation_only && link->io.num_interp == 2 &&
          !link->io.input_cntl[0] && link->io.input_cntl[1] == 1 &&
          metal::DirectRgbPolygonProfile(link->resources, blend))) &&
        link->io.target_mask == 7 && link->io.shader_mask == 15 && link->io.spi_color_format == 4 &&
        link->io.assembly == direct::TriangleAssembly::Fan && !link->io.triplet &&
        link->io.input_addr == 1 && link->io.input_ena == 1 && !link->io.baryc &&
        !link->io.z_export_format && link->io.depth_shader_control == 0x10;
}

bool DirectEqaaPipeline(const MetalDirectFragment& fragment, const MetalRasterColorLayout& colors,
                        MTLPixelFormat depth, bool stencil) {
    MetalRasterColorLayout expected{};
    if (const auto* link = fragment.link.get();
        link && link->raster_samples == 2 && link->io.samples == 1 &&
        fragment.Outputs() == 1 && colors[0].format == MTLPixelFormatRG11B10Float &&
        colors[0].state.info == 0x42718u && colors[0].state.write_mask == 15 &&
        std::all_of(colors.begin() + 1, colors.end(),
                    [](const auto& c) { return c.format == MTLPixelFormatInvalid; }) &&
        std::holds_alternative<MetalDirectAir>(fragment.code) &&
        (!fragment.info || (!fragment.info->abgr_source_alpha && !fragment.info->writes_depth &&
                            !fragment.info->raster_depth_only)) &&
        !link->rg_zero_alpha && !link->vertex_layer &&
        (depth == MTLPixelFormatInvalid || depth == MTLPixelFormatDepth32Float) &&
        metal::DirectMsaa2HdrEnabled()) {
        return true;
    }
    if (!fragment.Outputs()) {
        const auto* link = fragment.link.get();
        return link && link->raster_samples == 2 && colors == expected &&
            depth == MTLPixelFormatDepth32Float && !stencil && fragment.info &&
            fragment.info->raster_depth_only && !fragment.info->writes_depth &&
            !fragment.info->abgr_source_alpha && std::holds_alternative<MetalDirectAir>(fragment.code) &&
            !link->rg_zero_alpha && !link->vertex_layer && link->raw_colors == std::array{0u,15u,4u} &&
            !link->io.target_mask && link->io.shader_mask == 15 && link->io.spi_color_format == 4 &&
            link->io.assembly == direct::TriangleAssembly::Strip && link->io.input_addr == 2 &&
            link->io.input_ena == 2 && !link->io.triplet && !link->io.baryc &&
            !link->io.z_export_format && link->io.depth_shader_control == 0x50 &&
            metal::DirectEqaaEnabled() && metal::DirectEqaaBlendEnabled() && metal::DirectEqaaDepthEnabled();
    }
    if (const auto* link = fragment.link.get(); link && link->io.samples != 1) {
        const auto blend = colors[0].state.blend;
        const bool blended = blend == 0x65000504;
        const bool abgr_alpha = fragment.info && fragment.info->abgr_source_alpha;
        expected[0] = {MTLPixelFormatRGBA8Unorm, {blend, 0x9028, 15}};
        return link->raster_samples == 2 && colors == expected && depth == MTLPixelFormatInvalid &&
            (blended || !stencil) &&
            fragment.Outputs() == 1 && std::holds_alternative<MetalDirectAir>(fragment.code) &&
            abgr_alpha == blended &&
            (!fragment.info || (!fragment.info->writes_depth && !fragment.info->may_discard)) &&
            !link->rg_zero_alpha && !link->vertex_layer &&
            link->raw_colors == std::array{link->raw_colors[0] == 15 ? 15u : ~0u, 15u, 4u} &&
            !link->vs_output_control && link->io.SupportedSampleRate() &&
            metal::DirectEqaaSampleProfile(link->resources, blend);
    }
    const bool reverse = fragment.info && fragment.info->abgr_source_alpha;
    if (reverse && (!metal::DirectEqaaEnabled() || !metal::DirectEqaaBlendEnabled())) return false;
    expected[0] = {MTLPixelFormatRGBA8Unorm, reverse ? MetalColorPipelineState{0x65000504, 0x9028, 15}
                                                     : MetalColorPipelineState{0x65010504, 0x8028, 15}};
    const auto* link = fragment.link.get();
    const auto raw = reverse ? std::array{link && link->raw_colors[0] == 15 ? 15u : ~0u, 15u, 4u}
                             : std::array{15u, 0x3fu, 0x44u};
    return link && link->raster_samples == 2 && colors == expected && fragment.Outputs() == 1 &&
        std::holds_alternative<MetalDirectAir>(fragment.code) && !link->rg_zero_alpha &&
        link->raw_colors == raw && link->io.target_mask == 15 && link->io.shader_mask == 15 &&
        link->io.spi_color_format == 4 && link->io.input_addr == 2 &&
        link->io.input_ena == 2 && !link->io.triplet && !link->io.baryc &&
        !link->io.z_export_format && link->io.depth_shader_control == 0x50;
}

std::optional<MetalRasterPipeline> MetalRasterPipeline::CreateDirect(
    id<MTLDevice> device, std::span<const std::uint32_t> vertex_spirv, bool flip,
    MetalDirectFragment fragment, const MetalRasterColorLayout& layout, MTLPixelFormat depth,
    bool stencil, MetalFunctionCache& isolated_functions, std::string& error,
    const MetalDirectAir* native_vertex, const metal::DirectVertexLoad* vertex_load,
    MTLPrimitiveTopologyClass topology) {
    const auto samples = fragment.link ? fragment.link->raster_samples : 1;
    if (samples != 1 && (!native_vertex || !DirectEqaaPipeline(fragment, layout, depth, stencil))) {
        error = "Unsupported Direct multisample layout";
        return std::nullopt;
    }
    const auto outputs = fragment.Outputs();
    const bool writes_depth = fragment.info && fragment.info->writes_depth;
    const bool raster_depth = fragment.info && fragment.info->raster_depth_only;
    const bool depth_only = outputs == 0 && (writes_depth || raster_depth);
    const auto* io = fragment.link ? &fragment.link->io : nullptr;
    if ((writes_depth || raster_depth) && (!native_vertex || !io || depth == MTLPixelFormatInvalid ||
        !std::holds_alternative<MetalDirectAir>(fragment.code) ||
        (raster_depth ? writes_depth || outputs || !direct::IsRasterDepthOnly(
            io->z_export_format, io->depth_shader_control, io->target_mask)
         : depth_only ? io->target_mask || !direct::IsGreaterDepthExport(io->z_export_format, io->depth_shader_control)
                    : outputs != 3 || !direct::IsLessDepthExport(io->z_export_format, io->depth_shader_control)))) {
        error = "Unsupported Direct depth export";
        return std::nullopt;
    }
    if (!device || vertex_spirv.empty() != bool(native_vertex) || (vertex_load && !native_vertex) ||
        !fragment.Valid() || (!depth_only && outputs != 1u && outputs != 3u && outputs != 15u) ||
        (!depth_only && (layout[0].format == MTLPixelFormatInvalid ||
                         !DirectPrimaryWriteMask(fragment, layout, native_vertex != nullptr) ||
                         NeedsReversedAlphaFetch(layout[0].state.info, layout[0].state.blend))) ||
        (outputs == 3u && (layout[1].format == MTLPixelFormatInvalid ||
                           ((!fragment.link || !fragment.link->float_info[0]) && layout[1].state.write_mask != 3) ||
                           NeedsReversedAlphaFetch(layout[1].state.info, layout[1].state.blend))) ||
        std::ranges::any_of(layout.begin() + (depth_only ? 0 : outputs == 15u ? 4 : outputs == 3u ? 2 : 1), layout.end(),
            [](const auto& slot) { return slot.format != MTLPixelFormatInvalid; })) {
        error = "Unsupported Direct fragment or attachment layout";
        return std::nullopt;
    }
    std::optional<MetalGuestRasterMslPrograms> guest;
    id<MTLFunction> vertex = nil, native = nil;
    if (native_vertex) {
        if (!metal::DirectVertexMatches(*native_vertex, fragment, flip)) {
            error = "Direct vertex AIR does not match the linked exports";
            return std::nullopt;
        }
        guest.emplace();
        if (!PrepareMetalDirectVertexStage(*native_vertex, guest->vertex, error)) return std::nullopt;
        if (!metal::DirectVertexShape(guest->vertex)) {
            error = "Unsupported Direct vertex resource layout";
            return std::nullopt;
        }
    } else {
        guest = PrepareMetalGuestRasterPrograms({vertex_spirv, {}, true, flip}, error);
        if (!guest) return std::nullopt;
        if (fragment.link && !metal::VerifyDirectVertex(*fragment.link, guest->vertex.shader, error))
            return std::nullopt;
    }
    guest->fragment.emplace();
    if (!DescribeMetalDirectFragment(fragment, *guest->fragment, error)) return std::nullopt;
    if (native_vertex) {
        const auto* joint = metal::CombineDirectStages()
            ? std::get_if<MetalDirectAir>(&fragment.code) : nullptr;
        const auto stages = vertex_load
            ? vertex_load->GetStages(device,*native_vertex,joint,error)
            : metal::LoadDirectVertexStages(device,*native_vertex,joint,16u<<20,error);
        vertex = stages.vertex;
        native = stages.fragment;
        if (!vertex) return std::nullopt;
        if (!native && joint && vertex_load) native = vertex_load->FindFragment(device);
    }
    if (auto* msl = std::get_if<MetalMslSource>(&fragment.code)) {
        guest->fragment->shader = std::move(*msl);
    } else if (!native) {
        native = LoadMetalDirectFunction(device, std::get<MetalDirectAir>(fragment.code), error);
        if (!native) return std::nullopt;
    }
    guest->fragment_color_outputs = outputs;
    guest->fragment_dual_source = fragment.info &&
                                  (fragment.info->abgr_source_alpha || fragment.info->abgr_source_factors);
    // No legacy fragment translation, pairing, archive recipe or cached
    // reflection. Reflect the actual linked pair, including all VS bindings.
    return Build(device, {.guest_bindings = true}, layout, error, depth,
                 topology, stencil, &isolated_functions, samples,
                 nullptr, std::move(guest), nullptr, true, native, vertex);
}

std::optional<MetalRasterPipeline> MetalRasterPipeline::Replay(
    id<MTLDevice> device, const MetalRasterStagePair& stages, const MetalRasterColorLayout& layout,
    std::string& error, MTLPixelFormat depth, MTLPrimitiveTopologyClass topology, bool stencil,
    MetalFunctionCache& isolated_functions, NSUInteger samples, MetalPipelineArchives* archives,
    MTLRenderPipelineDescriptor* __strong* captured) {
    error.clear();
    if ((depth != MTLPixelFormatInvalid && depth != MTLPixelFormatDepth16Unorm &&
         depth != MTLPixelFormatDepth32Float) ||
        (topology != MTLPrimitiveTopologyClassPoint && topology != MTLPrimitiveTopologyClassLine &&
         topology != MTLPrimitiveTopologyClassTriangle) ||
        (samples != 1 && samples != 2 && samples != 4 && samples != 8)) return std::nullopt;
    auto guest = FindRecordedRasterStages(stages);
    if (!guest) return std::nullopt;
    return Build(device, {.guest_bindings = true}, layout, error, depth, topology, stencil,
                 &isolated_functions, samples, archives, std::move(guest), captured);
}

std::optional<MetalRasterPipeline> MetalRasterPipeline::Build(
    id<MTLDevice> device, const MetalRasterPrograms& programs, const MetalRasterColorLayout& color_layout,
    std::string& error, MTLPixelFormat depth_format, MTLPrimitiveTopologyClass topology_class, bool stencil,
    MetalFunctionCache* functions, NSUInteger sample_count, MetalPipelineArchives* archives,
    std::optional<MetalGuestRasterMslPrograms> guest, MTLRenderPipelineDescriptor* __strong* captured,
    bool isolated_fragment, id<MTLFunction> native_fragment, id<MTLFunction> native_vertex) {
    error.clear();
    if (!device) {
        error = "Metal raster pipeline requires a device";
        return std::nullopt;
    }
    if (native_vertex && (!isolated_fragment || !programs.guest_bindings || !guest ||
        !native_fragment || native_vertex.functionType != MTLFunctionTypeVertex ||
        native_fragment.functionType != MTLFunctionTypeFragment || archives || captured)) {
        error = "Invalid isolated Direct vertex and fragment functions";
        return std::nullopt;
    }
    if (![device supportsTextureSampleCount:sample_count]) {
        error = "Metal raster pipeline sample count is unsupported";
        return std::nullopt;
    }
    MetalRasterColorFormats color_formats{};
    std::uint32_t color_mask = 0;
    for (std::size_t slot = 0; slot < color_layout.size(); ++slot) {
        const auto format = color_layout[slot].format;
        if (format == MTLPixelFormatInvalid) continue;
        if (format != MTLPixelFormatBGRA8Unorm && format != MTLPixelFormatRGBA8Unorm &&
            format != MTLPixelFormatBGRA8Unorm_sRGB && format != MTLPixelFormatRGBA8Unorm_sRGB &&
            format != MTLPixelFormatRG11B10Float && format != MTLPixelFormatR32Float &&
            format != MTLPixelFormatBGR10A2Unorm && format != MTLPixelFormatRGB10A2Unorm &&
            format != MTLPixelFormatRGBA16Float && format != MTLPixelFormatRG16Float &&
            format != MTLPixelFormatR16Float && format != MTLPixelFormatR8Unorm &&
            format != MTLPixelFormatRG8Unorm && format != MTLPixelFormatR16Unorm &&
            format != MTLPixelFormatRGBA16Unorm && format != MTLPixelFormatRGBA32Float) {
            error = "Unsupported Metal raster color attachment format at slot " + std::to_string(slot);
            return std::nullopt;
        }
        color_formats[slot] = format;
        color_mask |= 1u << slot;
    }
    const bool depth_only = color_mask == 0 && (depth_format != MTLPixelFormatInvalid || stencil) &&
                            (programs.guest_bindings || programs.fragment.empty());
    if (!color_mask && !depth_only) {
        error = "Metal raster pipeline requires a color or depth attachment";
        return std::nullopt;
    }

    if (@available(macOS 14.0, *)) {
        @autoreleasepool {
            std::optional<MetalRasterUniformSlot> slot;
            std::optional<MetalMslSource> vertex_msl;
            std::optional<MetalMslSource> fragment_msl;
            if (programs.guest_bindings) {
                if (!guest) {
                    CompileProfileScope prof{CompileProfile().msl_ns, CompileProfile().msl_n};
                    guest = PrepareMetalGuestRasterPrograms(programs, error);
                }
                if (!guest) return std::nullopt;
                if (!depth_only && !guest->fragment) {
                    error = "Metal raster color pipeline requires a fragment shader";
                    return std::nullopt;
                }
                // Warmed and live pipelines take the same path. Transform a local
                // copy so a future load or failed specialization can use the original.
                static const bool pixel_samplers = [] {
                    const char* value = std::getenv("ARMGT_METAL_PIXEL_SAMPLERS");
                    return value && std::strcmp(value, "1") == 0;
                }();
                if (!isolated_fragment && !pixel_samplers && programs.fragment_lookup &&
                    sample_count == 1 && color_mask == 1 && guest->fragment &&
                    guest->fragment_color_outputs == 1 && !guest->fragment_dual_source &&
                    guest->fragment->shader.source.size() >= 35000 && functions &&
                    !NeedsReversedAlphaFetch(color_layout[0].state.info, color_layout[0].state.blend) &&
                    (!archives || archives->Inactive()) &&
                    functions->NeedsSource(device, guest->fragment->shader)) {
                    // A second render pass can use the original color(0,1)
                    // function when color(1) is unbound. Always prove the two
                    // actual generated shaders, including the interpolants,
                    // observed color and resource accesses, on this worker.
                    const auto start = CompileProfileNowNs();
                    const auto& lookup = *programs.fragment_lookup;
                    const auto words = lookup.Find();
                    auto dual = PrepareCompanionFragmentStage(words.Get());
                    const bool equivalent = dual && metal::pair::Direct(
                        *guest->fragment, 1, false, *dual, 3, false, guest->vertex.shader.source,
                        {lookup.set, lookup.binding, lookup.dwords});
                    const auto prepared = CompileProfileNowNs();
                    std::optional<MetalRasterPipeline> result;
                    if (equivalent) {
                        // Use the real dual function key, an independent PSO
                        // and fresh reflection. Never associate this descriptor
                        // with the normal single-output binary archive recipe.
                        auto candidate = *guest;
                        candidate.fragment->shader = std::move(dual->shader);
                        result = Build(device, programs, color_layout, error, depth_format,
                                       topology_class, stencil, functions, sample_count,
                                       nullptr, std::move(candidate), nullptr, true);
                    }
                    if (TraceShaderWork()) {
                        static std::atomic_uint records{};
                        if (records.fetch_add(1, std::memory_order_relaxed) < 4096)
                            std::fprintf(stderr, "[armgt-fragment-partner] start=%llu partner=%u proof=%u "
                                         "ready=%u words=%zu prep_ns=%llu ns=%llu flow=%llu\n",
                                         start, unsigned(!!dual), unsigned(equivalent), unsigned(!!result),
                                         words.size(), prepared - start, CompileProfileNowNs() - start,
                                         metal::PipelineDemandTrace::current ?
                                             metal::PipelineDemandTrace::current->start : 0ULL);
                    }
                    if (result) return result;
                    error.clear();
                }
                if (!isolated_fragment && pixel_samplers && !depth_only && sample_count == 1 && guest->fragment &&
                    metal::pixels::Candidate(guest->fragment->shader.source) &&
                    std::ranges::any_of(guest->fragment->resources, [](const auto& binding) {
                        return binding.kind == MetalTessellationResourceKind::PushConstants &&
                               binding.count == 1 && binding.metal_index == 0 && binding.shadgt_aux_data;
                    })) {
                    auto source = guest->fragment->shader.source;
                    if (const auto mask = metal::pixels::Patch(source)) {
                        auto candidate = *guest;
                        candidate.fragment->shader.source = std::move(source);
                        auto result = Build(device, programs, color_layout, error, depth_format,
                                            topology_class, stencil, functions, sample_count,
                                            archives, std::move(candidate), captured);
                        if (result) {
                            result->pixel_samplers_ = mask;
                            return result;
                        }
                        error.clear(); // Preserve normal compile, PSO and reflection fallback.
                    }
                }
                if (!native_vertex) vertex_msl = std::move(guest->vertex.shader);
                if (guest->fragment && !native_fragment) fragment_msl = std::move(guest->fragment->shader);
                if (depth_only && fragment_msl && DepthOnlyFragmentIsInert(fragment_msl->source)) {
                    fragment_msl.reset();
                    g_depth_only_fragment_dropped.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                vertex_msl = TranslateShader(programs.vertex, RasterStage::Vertex, slot, error, programs.flip_vertex_y);
                if (!vertex_msl) return std::nullopt;
                if (!depth_only) {
                    fragment_msl = TranslateShader(programs.fragment, RasterStage::Fragment, slot, error);
                    if (!fragment_msl) return std::nullopt;
                }
            }

            const auto& color0 = color_layout[0].state;
            const bool fetch_alpha = (color_mask & 1u) && color0.write_mask &&
                NeedsReversedAlphaFetch(color0.info, color0.blend);
            if (fetch_alpha &&
                (color_formats[0] != MTLPixelFormatRGBA8Unorm ||
                 !fragment_msl || !AddReversedAlphaFetch(*fragment_msl))) {
                error = "Reversed destination alpha requires an RGBA8 fragment color export";
                return std::nullopt;
            }
            const auto compile = [&](const MetalMslSource& program, const char* stage) {
                return functions ? functions->Get(device, program, stage, error)
                                 : CompileMetalFunction(device, program, stage, error);
            };
            id<MTLFunction> vertex = native_vertex;
            if (!vertex) vertex = compile(*vertex_msl, "Vertex shader");
            if (!vertex) {
                return std::nullopt;
            }
            id<MTLFunction> fragment = native_fragment;
            if (fragment_msl) {
                std::optional<metal::FragmentAliasScope> alias;
                if (!isolated_fragment && metal::FragmentAliasWorker::Active() && guest &&
                    guest->fragment && !fetch_alpha) {
                    alias.emplace(*guest->fragment, guest->fragment_color_outputs, guest->fragment_dual_source,
                                  metal::FragmentAliasKind::Raster, &*fragment_msl);
                }
                fragment = compile(*fragment_msl, "Fragment shader");
                if (!fragment) return std::nullopt;
            }
            std::optional<FragmentUniform> fragment_uniform;
            if (slot) {
                fragment_uniform = FragmentUniform{slot->descriptor_set, slot->binding};
            }

            MTLRenderPipelineDescriptor* descriptor = [[MTLRenderPipelineDescriptor alloc] init];
            descriptor.vertexFunction = vertex;
            descriptor.fragmentFunction = fragment;
            const auto outputs = guest ? guest->fragment_color_outputs : 1u;
            if (guest && guest->fragment_dual_source && color_mask != 1u) {
                error = "Metal dual-source blending requires a single color attachment at slot 0";
                return std::nullopt;
            }
            for (std::size_t index = 0; index < color_formats.size(); ++index) {
                const auto format = color_formats[index];
                if (format == MTLPixelFormatInvalid) continue;
                auto* attachment = descriptor.colorAttachments[index];
                attachment.pixelFormat = format;
                const auto& state = color_layout[index].state;
                if (state.write_mask > 0xfu) {
                    error = "Guest color write mask exceeds four channels at color slot " + std::to_string(index);
                    return std::nullopt;
                }
                const auto write_mask = (outputs & (1u << index)) ? state.write_mask : 0u;
                const auto fixed_blend = fetch_alpha && index == 0 ? 0u : state.blend;
                if (!SetMetalColorBlend(attachment, fixed_blend, state.info, write_mask, error)) {
                    error += " at color slot " + std::to_string(index);
                    return std::nullopt;
                }
            }
            descriptor.depthAttachmentPixelFormat = depth_format;
            descriptor.stencilAttachmentPixelFormat = stencil ? MTLPixelFormatStencil8 : MTLPixelFormatInvalid;
            descriptor.inputPrimitiveTopology = topology_class;
            if (native_vertex && native_vertex.patchType != MTLPatchTypeNone) {
                if (native_vertex.patchType != MTLPatchTypeQuad || native_vertex.patchControlPointCount != 4) {
                    error = "Unexpected Direct patch signature";
                    return std::nullopt;
                }
                ConfigureDirectQuadRaster(descriptor);
            }
            descriptor.rasterSampleCount = sample_count;

            MTLRenderPipelineReflection* reflection = nil;
            NSError* metal_error = nil;
            struct StageReflectionKey {
                std::uint64_t vh = 0;
                std::uint64_t fh = 0;
                std::uint32_t vlen = 0;
                std::uint32_t flen = 0;
                bool operator==(const StageReflectionKey&) const = default;
            };
            struct StageReflectionKeyHash {
                std::size_t operator()(const StageReflectionKey& k) const noexcept {
                    return static_cast<std::size_t>(k.vh ^ (k.fh * 0x9e3779b97f4a7c15ull) ^
                                                    (std::uint64_t{k.vlen} << 32) ^ k.flen);
                }
            };
            static std::shared_mutex s_refl_mutex;
            static std::unordered_map<StageReflectionKey, std::array<GuestStage, 2>, StageReflectionKeyHash> s_refl_cache;
            const auto hash_msl = [](const MetalMslSource& m) noexcept {
                std::uint64_t h = 0xcbf29ce484222325ull;
                for (unsigned char c : m.entry_point) { h ^= c; h *= 0x100000001b3ull; }
                h ^= 0xffu; h *= 0x100000001b3ull;
                for (unsigned char c : m.source) { h ^= c; h *= 0x100000001b3ull; }
                return h;
            };
            std::optional<StageReflectionKey> refl_key;
            std::array<GuestStage, 2> guest_stages;
            bool refl_hit = false;
            if (guest && !isolated_fragment) {
                refl_key = StageReflectionKey{
                    hash_msl(*vertex_msl),
                    fragment_msl ? hash_msl(*fragment_msl) : 0ull,
                    static_cast<std::uint32_t>(vertex_msl->source.size()),
                    fragment_msl ? static_cast<std::uint32_t>(fragment_msl->source.size()) : 0u,
                };
                std::shared_lock rlock(s_refl_mutex);
                if (const auto it = s_refl_cache.find(*refl_key); it != s_refl_cache.end()) {
                    guest_stages = it->second;
                    refl_hit = true;
                }
            }
            const auto reflection_options = refl_hit
                ? MTLPipelineOptionNone
                : (guest ? MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                         : MTLPipelineOptionBindingInfo);
            MetalPipelineArchives uncached;
            auto pipeline = (archives ? *archives : uncached).Render(
                device, descriptor, reflection_options, refl_hit ? nullptr : &reflection, &metal_error);
            if (!pipeline || (!refl_hit && !reflection)) {
                SetMetalError(error, "Metal raster pipeline creation or binding reflection failed",
                              metal_error);
                return std::nullopt;
            }
            if (guest && !refl_hit) {
                const auto reflect = [&](MetalTessellationMslStage& msl, NSArray<id<MTLBinding>>* bindings,
                                         GuestStage& stage) {
                    if (!ReflectMetalShaderStage(msl, bindings, {}, stage.layout, error)) return false;
                    if (std::ranges::any_of(stage.layout.arguments, &MetalShaderArgument::writable)) {
                        error = "Guest raster shader requires a writable Metal resource";
                        return false;
                    }
                    stage.bindings = std::move(msl.resources);
                    return true;
                };
                // Direct resources are read-only. Check each reflected
                // namespace and slot against the compiled vertex interface.
                if (native_vertex) {
                    for (id<MTLBinding> arg in reflection.vertexBindings) {
                        if (!arg.isArgument || !arg.isUsed) continue;
                        const auto expected = [&](const MetalTessellationBinding& row) {
                            using Kind = MetalTessellationResourceKind;
                            if (row.metal_index != arg.index) return false;
                            switch (arg.type) {
                            case MTLBindingTypeBuffer:
                                return row.kind == Kind::UniformBuffer || row.kind == Kind::StorageBuffer;
                            case MTLBindingTypeTexture: return row.kind == Kind::Texture;
                            case MTLBindingTypeSampler: return row.kind == Kind::Sampler;
                            default: return false;
                            }
                        };
                        if (arg.access != MTLBindingAccessReadOnly ||
                            !std::ranges::any_of(guest->vertex.resources, expected)) {
                            error = "Unsupported reflected Direct vertex access";
                            return std::nullopt;
                        }
                    }
                }
                if (!reflect(guest->vertex, reflection.vertexBindings, guest_stages[0]) ||
                    (guest->fragment && fragment &&
                     !reflect(*guest->fragment, reflection.fragmentBindings, guest_stages[1]))) {
                    return std::nullopt;
                }
                if (refl_key) {
                    std::unique_lock rlock(s_refl_mutex);
                    if (s_refl_cache.size() < 16384) s_refl_cache.try_emplace(*refl_key, guest_stages);
                }
            } else if (!guest) {
                id<MTLBufferBinding> uniform_binding = nil;
                if (!CheckMetalBindings(reflection.vertexBindings, "Vertex shader", nullptr, error) ||
                    !CheckMetalBindings(reflection.fragmentBindings, "Fragment shader",
                                        fragment_uniform ? &uniform_binding : nullptr, error)) {
                    return std::nullopt;
                }
                if (fragment_uniform) {
                    if (!uniform_binding.bufferDataSize || !uniform_binding.bufferAlignment) {
                        error = "Fragment shader uniform buffer has no reflected Metal size or alignment";
                        return std::nullopt;
                    }
                    fragment_uniform->size = uniform_binding.bufferDataSize;
                    fragment_uniform->alignment = uniform_binding.bufferAlignment;
                }
            }

            MTLDepthStencilDescriptor* depth = [[MTLDepthStencilDescriptor alloc] init];
            depth.depthCompareFunction = depth_format == MTLPixelFormatInvalid ? MTLCompareFunctionAlways :
                                                                                 MTLCompareFunctionLess;
            depth.depthWriteEnabled = depth_format != MTLPixelFormatInvalid;
            id<MTLDepthStencilState> depth_state = [device newDepthStencilStateWithDescriptor:depth];
            if (!depth_state) {
                error = "Metal raster pipeline depth state creation failed";
                return std::nullopt;
            }
            if (captured) *captured = descriptor;
            return MetalRasterPipeline(pipeline, depth_state, color_formats, depth_format, stencil, sample_count, fragment_uniform,
                                       std::move(guest_stages), native_vertex && native_vertex.patchType == MTLPatchTypeQuad);
        }
    }
    error = "Metal raster pipeline requires macOS 14 for MSL 3.1";
    return std::nullopt;
}

bool MetalRasterPipeline::Encode(id<MTLCommandBuffer> command_buffer, const MetalRasterTarget& target,
                                 MetalTriangleList triangles, std::string& error,
                                 std::optional<MetalRasterUniformBuffer> uniform) const {
    const MetalRasterDraw draw{triangles, uniform};
    return EncodePass(command_buffer, target, {&draw, 1}, error);
}

namespace {

MTLPrimitiveType ToMetalPrimitive(MetalPrimitiveTopology topology) {
    switch (topology) {
    case MetalPrimitiveTopology::PointList: return MTLPrimitiveTypePoint;
    case MetalPrimitiveTopology::LineList:
    case MetalPrimitiveTopology::LineLoop: return MTLPrimitiveTypeLine;
    case MetalPrimitiveTopology::LineStrip: return MTLPrimitiveTypeLineStrip;
    case MetalPrimitiveTopology::TriangleStrip: return MTLPrimitiveTypeTriangleStrip;
    case MetalPrimitiveTopology::TriangleList:
    case MetalPrimitiveTopology::TriangleFan:
    case MetalPrimitiveTopology::QuadList:
    default: return MTLPrimitiveTypeTriangle;
    }
}

bool ValidMetalVertexCount(MetalPrimitiveTopology topology, std::uint32_t count) {
    switch (topology) {
    case MetalPrimitiveTopology::PointList: return count >= 1;
    case MetalPrimitiveTopology::LineList: return count >= 2 && count % 2 == 0;
    case MetalPrimitiveTopology::LineStrip: return count >= 2;
    case MetalPrimitiveTopology::TriangleList: return count >= 3 && count % 3 == 0;
    case MetalPrimitiveTopology::TriangleStrip: return count >= 3;
    case MetalPrimitiveTopology::QuadList:
    case MetalPrimitiveTopology::TriangleFan:
    case MetalPrimitiveTopology::LineLoop: return false; // Must be expanded before EncodePass
    }
    return false;
}

} // namespace

bool MetalRasterPipeline::ValidateDraw(const MetalRasterDraw& draw, std::string& error,
                                       bool trusted_device) const {
    const auto& quad = draw.quad;
    if (quad_domain_ != bool(quad.patches)) {
        error = "Direct quad draw and vertex stage disagree";
        return false;
    }
    if (quad.patches || quad.factors || quad.offset) {
        const auto* indexed = std::get_if<MetalTriangleList>(&draw.geometry);
        if (!indexed || indexed->first_vertex || indexed->instance_count != 1 || indexed->vertex_count != 3 ||
            indexed->topology != MetalPrimitiveTopology::TriangleList || !quad.patches ||
            !quad.factors || quad.factors.device != pipeline_.device || quad.offset % 4 ||
            quad.offset > quad.factors.length || quad.patches >
                (quad.factors.length - quad.offset) / sizeof(MTLQuadTessellationFactorsHalf)) {
            error = "Invalid Direct quad factor buffer";
            return false;
        }
    }
    if (const auto* triangles = std::get_if<MetalTriangleList>(&draw.geometry)) {
        if (!ValidMetalVertexCount(triangles->topology, triangles->vertex_count) ||
            triangles->instance_count == 0 ||
            std::uint64_t{triangles->first_vertex} + triangles->vertex_count - 1 >
                std::numeric_limits<std::uint32_t>::max()) {
            error = triangles->topology == MetalPrimitiveTopology::TriangleList
                        ? "Metal raster draw requires a whole, nonempty triangle list within the 32-bit vertex range"
                        : "Metal raster draw requires a whole, nonempty primitive within the 32-bit vertex range";
            return false;
        }
    } else {
        const auto& indices = std::get<MetalRasterIndexBuffer>(draw.geometry);
        const NSUInteger index_align = indices.draw.format == MetalIndexFormat::Uint16 ? 2u : 4u;
        const bool indirect_ok = indices.indirect_buffer != nil
            ? ((trusted_device || indices.indirect_buffer.device == pipeline_.device) &&
               indices.indirect_offset % 4 == 0 &&
               indices.indirect_offset <= indices.indirect_buffer.length &&
               20u <= indices.indirect_buffer.length - indices.indirect_offset &&
               indices.offset % index_align == 0 &&
               indices.offset < indices.buffer.length)
            : MetalIndexRangeFits(indices.draw, indices.offset, indices.buffer.length);
        if (indices.draw.topology == MetalPrimitiveTopology::QuadList ||
            indices.draw.topology == MetalPrimitiveTopology::TriangleFan ||
            indices.draw.topology == MetalPrimitiveTopology::LineLoop ||
            !indices.buffer || (!trusted_device && indices.buffer.device != pipeline_.device) || !indirect_ok) {
            error = "Metal indexed draw requires an aligned triangle-list range in a buffer on its device";
            return false;
        }
    }

    const auto& uniform = draw.uniform;
    if (fragment_uniform_) {
        const auto& layout = *fragment_uniform_;
        if (!uniform || uniform->descriptor_set != layout.descriptor_set ||
            uniform->binding != layout.binding) {
            error = "Fragment shader requires a uniform buffer at set " +
                    std::to_string(layout.descriptor_set) + ", binding " + std::to_string(layout.binding);
            return false;
        }
        if (!uniform->buffer || (!trusted_device && uniform->buffer.device != pipeline_.device) ||
            uniform->offset % layout.alignment != 0 || uniform->length < layout.size ||
            uniform->offset > uniform->buffer.length ||
            uniform->length > uniform->buffer.length - uniform->offset) {
            error = "Fragment shader uniform buffer requires an aligned range of sufficient size on its device";
            return false;
        }
    } else if (uniform) {
        error = "Fragment shader has no uniform buffer binding";
        return false;
    }
    return true;
}

namespace {
using DrawBufferSizes = std::array<MetalShaderBufferSizes, 2>;
constexpr std::size_t kMaxWorkerDraws = 128;
constexpr std::size_t kMinPassDraws = 10;
constexpr std::size_t kMaxWorkerCapacity = 512;

struct RasterEncoding {
    __unsafe_unretained id<MTLRenderCommandEncoder> encoder;
    __unsafe_unretained id<MTLRenderPipelineState> pipeline;
    __unsafe_unretained id<MTLDepthStencilState> depth;
    MTLScissorRect scissor;
    MTLViewport viewport;
    bool stencil;
    MetalStencilReferences stencil_refs;
    std::array<const MetalShaderStageLayout*, 2> layouts;
    bool needs_sizes;
};

bool SameResources(std::span<const MetalRasterDraw> draws, std::size_t i, std::size_t stage) {
    if (!i) return false;
    if (!draws[i].fast_resources[stage].empty() || !draws[i - 1].fast_resources[stage].empty()) {
        const auto current = draws[i].fast_resources[stage];
        const auto previous = draws[i - 1].fast_resources[stage];
        return current.data() == previous.data() && current.size() == previous.size();
    }
    const auto current = draws[i].resources[stage];
    const auto previous = draws[i - 1].resources[stage];
    return current.data() == previous.data() && current.size() == previous.size();
}

// Validation and resource resolution happen on the submit thread. Only this
// function issues render commands, with a binding cache local to its encoder.
void EncodeRasterCommands(const RasterEncoding& target, std::span<const MetalRasterDraw> draws,
                          std::span<const DrawBufferSizes> size_tables, MetalRasterEncoderState& st) {
    __unsafe_unretained auto encoder = target.encoder;
    __unsafe_unretained auto ds = target.depth;
    const auto& pass_scissor = target.scissor;
    const auto& vp = target.viewport;
    DrawBufferSizes unused_sizes{};
    if (st.pipeline != target.pipeline) {
        [encoder setRenderPipelineState:target.pipeline];
        st.pipeline = target.pipeline;
    }
    if (st.depth_state != ds) {
        [encoder setDepthStencilState:ds];
        st.depth_state = ds;
    }
    if (target.stencil &&
        (!st.has_stencil_refs || st.stencil_front != target.stencil_refs.front ||
         st.stencil_back != target.stencil_refs.back)) {
        [encoder setStencilFrontReferenceValue:target.stencil_refs.front backReferenceValue:target.stencil_refs.back];
        st.has_stencil_refs = true;
        st.stencil_front = target.stencil_refs.front;
        st.stencil_back = target.stencil_refs.back;
    }
    if (!st.has_viewport || st.viewport.originX != vp.originX || st.viewport.originY != vp.originY ||
        st.viewport.width != vp.width || st.viewport.height != vp.height ||
        st.viewport.znear != vp.znear || st.viewport.zfar != vp.zfar) {
        [encoder setViewport:vp];
        st.has_viewport = true;
        st.viewport = vp;
    }
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        if (st.blend_alpha != draw.blend_alpha) {
            [encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:draw.blend_alpha];
            st.blend_alpha = draw.blend_alpha;
        }
        if (st.depth_bias != draw.depth_bias) {
            if (draw.depth_bias.enabled) {
                [encoder setDepthBias:draw.depth_bias.constant
                           slopeScale:draw.depth_bias.slope
                                clamp:draw.depth_bias.clamp];
            } else {
                [encoder setDepthBias:0.0f slopeScale:0.0f clamp:0.0f];
            }
            st.depth_bias = draw.depth_bias;
        }
        if (st.depth_clamp != draw.depth_clamp) {
            [encoder setDepthClipMode:draw.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            st.depth_clamp = draw.depth_clamp;
        }
        MTLScissorRect scissor = pass_scissor;
        if (draw.scissor) {
            const auto x0 = std::min(draw.scissor->x, pass_scissor.width);
            const auto y0 = std::min(draw.scissor->y, pass_scissor.height);
            const auto x1 = std::min(draw.scissor->x + draw.scissor->width, pass_scissor.width);
            const auto y1 = std::min(draw.scissor->y + draw.scissor->height, pass_scissor.height);
            scissor = (x1 > x0 && y1 > y0) ? MTLScissorRect{x0, y0, x1 - x0, y1 - y0} : MTLScissorRect{0, 0, 0, 0};
        }
        const bool same_faces = st.faces && st.faces->cull == draw.faces.cull &&
                                st.faces->clockwise == draw.faces.clockwise;
        const bool same_scissor = st.scissor &&
                                  st.scissor->x == scissor.x && st.scissor->y == scissor.y &&
                                  st.scissor->width == scissor.width && st.scissor->height == scissor.height;
        if (!same_faces || !same_scissor) {
            SetMetalRasterFaces(encoder, draw.faces, scissor);
            st.faces = draw.faces;
            st.scissor = scissor;
        }
        if (const auto& uniform = draw.uniform) {
            if (st.fs_uniform.buf != uniform->buffer || st.fs_uniform.off != uniform->offset) {
                [encoder setFragmentBuffer:uniform->buffer offset:uniform->offset atIndex:kFragmentUniformIndex];
                st.fs_uniform = {uniform->buffer, uniform->offset};
                if (kFragmentUniformIndex < st.fs_bufs.size()) {
                    st.fs_bufs[kFragmentUniformIndex] = {uniform->buffer, uniform->offset};
                }
            }
        }
        const auto& sizes = target.needs_sizes ? size_tables[i] : unused_sizes;
        const auto bind_stage = [&]<class Resource>(bool is_vs, const MetalShaderStageLayout& layout,
                                                   std::span<const Resource> vals,
                                                   const MetalShaderBufferSizes& sz,
                                                   auto& bufs, auto& texs, auto& samps,
                                                   bool& has_sizes, MetalShaderBufferSizes& last_sizes) {
            using Kind = MetalTessellationResourceKind;
            const auto bind_sampler = [&](NSUInteger slot, __unsafe_unretained id<MTLSamplerState> sampler) {
                if (slot < samps.size() && samps[slot] == sampler) return;
                if (is_vs) [encoder setVertexSamplerState:sampler atIndex:slot];
                else [encoder setFragmentSamplerState:sampler atIndex:slot];
                if (slot < samps.size()) samps[slot] = sampler;
            };
            const auto bind_texture = [&](NSUInteger slot, __unsafe_unretained id<MTLTexture> texture) {
                if (slot < texs.size() && texs[slot] == texture) return;
                if (is_vs) [encoder setVertexTexture:texture atIndex:slot];
                else [encoder setFragmentTexture:texture atIndex:slot];
                if (slot < texs.size()) texs[slot] = texture;
            };
            constexpr bool fast = std::is_same_v<Resource, MetalFastResource>;
            for (std::size_t ai = 0; ai < vals.size(); ++ai) {
                const auto& arg = layout.arguments[ai];
                const auto& value = vals[ai];
                if (arg.kind == Kind::PushConstants || arg.kind == Kind::UniformBuffer ||
                    arg.kind == Kind::StorageBuffer) {
                    const auto& r = [&]() -> const auto& {
                        if constexpr (fast) return value;
                        else return std::get<MetalTessellationBuffer>(value);
                    }();
                    if (arg.slot < bufs.size() && bufs[arg.slot].buf == r.buffer) {
                        if (bufs[arg.slot].off == r.offset) continue;
                        if (is_vs) [encoder setVertexBufferOffset:r.offset atIndex:arg.slot];
                        else [encoder setFragmentBufferOffset:r.offset atIndex:arg.slot];
                    } else {
                        if (is_vs) [encoder setVertexBuffer:r.buffer offset:r.offset atIndex:arg.slot];
                        else [encoder setFragmentBuffer:r.buffer offset:r.offset atIndex:arg.slot];
                    }
                    if (arg.slot < bufs.size()) bufs[arg.slot] = {r.buffer, r.offset};
                    if (!is_vs && arg.slot == kFragmentUniformIndex) st.fs_uniform = {r.buffer, r.offset};
                    if (arg.slot == MetalTessellationBufferSlots::sizes) has_sizes = false;
                } else if (arg.kind == Kind::Sampler) {
                    if constexpr (fast) bind_sampler(arg.slot, value.sampler);
                    else bind_sampler(arg.slot, std::get<id<MTLSamplerState>>(value));
                } else if (arg.kind == Kind::SampledTexture) {
                    const auto& sampled = [&]() -> const auto& {
                        if constexpr (fast) return value;
                        else return std::get<MetalTessellationSampledTexture>(value);
                    }();
                    bind_texture(arg.slot, sampled.texture);
                    bind_sampler(arg.sampler_slot, sampled.sampler);
                } else {
                    if constexpr (fast) bind_texture(arg.slot, value.texture);
                    else bind_texture(arg.slot, std::get<id<MTLTexture>>(value));
                }
            }
            if (layout.uses_buffer_sizes) {
                if (!has_sizes || std::memcmp(last_sizes.data(), sz.data(), sizeof(sz)) != 0) {
                    if (is_vs) [encoder setVertexBytes:sz.data() length:sizeof(sz) atIndex:MetalTessellationBufferSlots::sizes];
                    else [encoder setFragmentBytes:sz.data() length:sizeof(sz) atIndex:MetalTessellationBufferSlots::sizes];
                    last_sizes = sz;
                    has_sizes = true;
                    if (MetalTessellationBufferSlots::sizes < bufs.size()) {
                        bufs[MetalTessellationBufferSlots::sizes] = {};
                    }
                }
            }
        };
        const auto bind_resources = [&](std::size_t stage, auto& bufs, auto& texs, auto& samps,
                                        bool& has_sizes, MetalShaderBufferSizes& last_sizes) {
            const auto& layout = *target.layouts[stage];
            if (layout.arguments.empty() && !layout.uses_buffer_sizes) return;
            if (!draw.fast_resources[stage].empty()) {
                bind_stage(stage == 0, layout, draw.fast_resources[stage], sizes[stage],
                           bufs, texs, samps, has_sizes, last_sizes);
            } else {
                bind_stage(stage == 0, layout, draw.resources[stage], sizes[stage],
                           bufs, texs, samps, has_sizes, last_sizes);
            }
        };
        if (!SameResources(draws, i, 0)) {
            bind_resources(0, st.vs_bufs, st.vs_texs, st.vs_samps, st.has_vs_sizes, st.vs_sizes);
        }
        if (draw.uniform || !SameResources(draws, i, 1)) {
            bind_resources(1, st.fs_bufs, st.fs_texs, st.fs_samps, st.has_fs_sizes, st.fs_sizes);
        }
        if (draw.quad.patches) {
            [encoder setTessellationFactorBuffer:draw.quad.factors offset:draw.quad.offset instanceStride:0];
            [encoder drawPatches:4 patchStart:0 patchCount:draw.quad.patches patchIndexBuffer:nil
                  patchIndexBufferOffset:0 instanceCount:1 baseInstance:0];
        } else if (const auto* triangles = std::get_if<MetalTriangleList>(&draw.geometry)) {
            [encoder drawPrimitives:ToMetalPrimitive(triangles->topology)
                        vertexStart:triangles->first_vertex
                        vertexCount:triangles->vertex_count
                      instanceCount:triangles->instance_count];
        } else {
            const auto& indices = std::get<MetalRasterIndexBuffer>(draw.geometry);
            const auto format = indices.draw.format == MetalIndexFormat::Uint16
                                    ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
            if (indices.indirect_buffer) {
                [encoder drawIndexedPrimitives:ToMetalPrimitive(indices.draw.topology)
                                     indexType:format
                                   indexBuffer:indices.buffer
                             indexBufferOffset:indices.offset
                                indirectBuffer:indices.indirect_buffer
                          indirectBufferOffset:indices.indirect_offset];
            } else {
                [encoder drawIndexedPrimitives:ToMetalPrimitive(indices.draw.topology)
                                    indexCount:indices.draw.count
                                     indexType:format
                                   indexBuffer:indices.buffer
                             indexBufferOffset:indices.offset
                                 instanceCount:indices.draw.instance_count
                                    baseVertex:indices.draw.base_vertex
                                  baseInstance:indices.draw.first_instance];
            }
        }
    }
}

inline void PauseRasterWorker() {
#if defined(__aarch64__)
    __builtin_arm_yield();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}
} // namespace

void MetalRasterBatch::Reset(std::size_t count) {
    // Don't rotate an unusually large synchronous allocation through every slot.
    if (count <= kMaxWorkerDraws && (draws.capacity() >= kMaxWorkerCapacity ||
                                    stages.capacity() >= kMaxWorkerCapacity)) {
        *this = {};
    }
    draws.clear();
    if (draws.capacity() < count) draws.reserve(count);
}

struct MetalRasterWorker::Impl {
    struct Entry {
        RasterEncoding target{};
        MetalRasterBatch batch;
        std::vector<DrawBufferSizes> sizes;
        bool first = false;
    };
    static constexpr std::size_t kSlots = 24;
    static constexpr std::uint64_t kStop = UINT64_MAX;
    std::array<Entry, kSlots> entries;
    // A sampler, texture or UMA window can be evicted while the consumer is
    // still encoding. Pin the Metal objects, rather than a mutable cache slot.
    std::array<__unsafe_unretained id, 1024> seen{};
    std::vector<id> pins;
    __unsafe_unretained id<MTLRenderCommandEncoder> active = nil;

    // One writer per index. A waiter publishes its intent and rechecks the
    // index before parking. The paired seq_cst checks prevent lost wakeups.
    alignas(128) std::atomic<std::uint64_t> head{};
    std::atomic<bool> waiting{};
    std::uint64_t submitted = 0;
    std::uint64_t observed = 0;
    alignas(128) std::atomic<std::uint64_t> tail{};
    std::atomic<bool> sleeping{};
    std::thread thread;

    Impl() : thread([this] { Run(); }) {}
    ~Impl() {
        Finish();
        head.store(kStop);
        head.notify_one();
        thread.join();
    }

    void Pin(__unsafe_unretained id object) {
        if (!object) return;
        const auto key = reinterpret_cast<std::uintptr_t>((__bridge void*)object) >> 4;
        auto& current = seen[(key ^ (key >> 10)) & (seen.size() - 1)];
        if (current != object) {
            pins.push_back(object);
            current = object;
        }
    }

    void Submit(const RasterEncoding& target, MetalRasterBatch& batch,
                std::vector<DrawBufferSizes>& sizes) {
        // Bound the lifetime of pinned objects even for an unusually long pass.
        if (active && (active != target.encoder || pins.size() >= 4096)) Finish();
        const auto next = submitted + 1;
        if (next - observed > kSlots) Wait(next - kSlots);
        auto& entry = entries[submitted % kSlots];
        entry.first = !active;
        entry.target = target;
        active = target.encoder;
        Pin(target.pipeline);
        Pin(target.depth);
        if (target.needs_sizes) entry.sizes.swap(sizes);
        entry.batch.draws.swap(batch.draws);
        entry.batch.stages.swap(batch.stages);
        const auto& draws = entry.batch.draws;
        for (std::size_t i = 0; i < draws.size(); ++i) {
            for (std::size_t stage = 0; stage < 2; ++stage) {
                if (SameResources(draws, i, stage)) continue;
                for (const auto& res : draws[i].fast_resources[stage]) {
                    using Tag = MetalFastResource::Tag;
                    switch (res.tag) {
                    case Tag::Buffer: Pin(res.buffer); break;
                    case Tag::Texture: Pin(res.texture); break;
                    case Tag::Sampler: Pin(res.sampler); break;
                    case Tag::SampledTexture: Pin(res.texture); Pin(res.sampler); break;
                    case Tag::Empty: break;
                    }
                }
            }
        }
        submitted = next;
        head.store(next);
        if (sleeping.load()) head.notify_one();
    }

    void Wait(std::uint64_t goal) {
        observed = tail.load(std::memory_order_acquire);
        if (observed >= goal) return;
        for (unsigned i = 0; i < 1400; ++i) {
            PauseRasterWorker();
            observed = tail.load(std::memory_order_acquire);
            if (observed >= goal) return;
        }
        waiting.store(true);
        while ((observed = tail.load()) < goal) tail.wait(observed);
        waiting.store(false, std::memory_order_relaxed);
    }

    void Finish() {
        if (!active) return;
        Wait(submitted);
        active = nil;
        pins.clear();
        seen.fill(nil);
    }

    void Run() {
        pthread_setname_np("armGT raster");
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::uint64_t done = 0;
        MetalRasterEncoderState state{};
        for (;;) {
            auto end = head.load(std::memory_order_acquire);
            if (end == done) {
                for (unsigned i = 0; i < 5000 && end == done; ++i) {
                    PauseRasterWorker();
                    end = head.load(std::memory_order_acquire);
                }
                if (end == done) {
                    sleeping.store(true);
                    while ((end = head.load()) == done) head.wait(done);
                    sleeping.store(false, std::memory_order_relaxed);
                }
            }
            if (end == kStop) return;
            @autoreleasepool {
                for (; done < end; ++done) {
                    auto& entry = entries[done % kSlots];
                    if (entry.first) state = {};
                    EncodeRasterCommands(entry.target, entry.batch.draws, entry.sizes, state);
                    entry.batch.draws.clear();
                }
            }
            tail.store(done);
            if (waiting.load()) tail.notify_one();
        }
    }
};

MetalRasterWorker::MetalRasterWorker() = default;
MetalRasterWorker::~MetalRasterWorker() = default;

bool MetalRasterWorker::Active() const {
    return impl_ && impl_->active;
}

void MetalRasterWorker::Finish() {
    pass_draws_ = 0;
    if (impl_) impl_->Finish();
}

void MetalRasterWorker::Shutdown() {
    Finish();
    impl_.reset();
    batch = {};
}

bool MetalRasterPipeline::EncodeDraws(id<MTLRenderCommandEncoder> encoder,
                                      const MetalRasterTarget& target,
                                      MTLScissorRect pass_scissor,
                                      std::span<const MetalRasterDraw> draws, std::string& error,
                                      bool trusted_device,
                                      MetalRasterEncoderState* encoder_state,
                                      MetalRasterWorker* worker) const {
    error.clear();
    __unsafe_unretained id<MTLDevice> device = trusted_device ? nil : pipeline_.device;
    if (!pipeline_ || !encoder || draws.empty()) {
        error = "Metal raster draws require a pipeline and active render command encoder";
        return false;
    }
    if (stencil_ != bool(target.stencil)) {
        error = "Metal raster stencil attachment must match its pipeline format";
        return false;
    }
    __unsafe_unretained id<MTLTexture> extent = target.ExtentTexture();
    if (extent.sampleCount != sample_count_) {
        error = "Metal raster target sample count must match its pipeline";
        return false;
    }
    const bool needs_sizes = guest_stages_[0].layout.uses_buffer_sizes ||
                             guest_stages_[1].layout.uses_buffer_sizes;
    static thread_local std::vector<DrawBufferSizes> size_tables;
    if (needs_sizes) size_tables.resize(draws.size());
    DrawBufferSizes unused_sizes{};
    std::optional<MetalRasterEncoderState> local_state;
    MetalRasterEncoderState& st = encoder_state ? *encoder_state : local_state.emplace();
    const bool any_textures = guest_stages_[0].layout.has_textures || guest_stages_[1].layout.has_textures;
    std::span<const __unsafe_unretained id<MTLTexture>> active_attachments{};
    if (any_textures) {
        std::array<__unsafe_unretained id<MTLTexture>, kMetalColorAttachments + 2> cur_keys{};
        for (std::size_t index = 0; index < kMetalColorAttachments; ++index) {
            cur_keys[index] = target.ColorAttachmentView(index).texture;
        }
        cur_keys[kMetalColorAttachments] = target.depth;
        cur_keys[kMetalColorAttachments + 1] = target.stencil;
        if (!st.has_att_roots || st.att_keys != cur_keys) {
            std::size_t att_count = 0;
            for (std::size_t index = 0; index < cur_keys.size(); ++index) {
                if (__unsafe_unretained id<MTLTexture> root = RootMetalTexture(cur_keys[index])) {
                    st.att_roots[att_count++] = root;
                }
            }
            st.att_keys = cur_keys;
            st.att_root_count = att_count;
            st.has_att_roots = true;
        }
        active_attachments = {st.att_roots.data(), st.att_root_count};
    }
    for (std::size_t i = 0; i < draws.size(); ++i) {
        const auto& draw = draws[i];
        if (!ValidateDraw(draw, error, trusted_device)) {
            return false;
        }
        auto& sizes = needs_sizes ? size_tables[i] : unused_sizes;
        for (std::size_t stage = 0; stage < guest_stages_.size(); ++stage) {
            const auto& stage_layout = guest_stages_[stage].layout;
            if (SameResources(draws, i, stage)) {
                if (stage_layout.uses_buffer_sizes) sizes[stage] = size_tables[i - 1][stage];
                continue;
            }
            const auto atts = stage_layout.has_textures
                ? active_attachments
                : std::span<const __unsafe_unretained id<MTLTexture>>{};
            const bool ok = !draw.fast_resources[stage].empty()
                ? ValidateMetalShaderResourcesFast(
                      stage_layout, draw.fast_resources[stage], device, nil, atts,
                      sizes[stage], error, trusted_device)
                : ValidateMetalShaderResourcesUnretained(
                      stage_layout, draw.resources[stage], device, nil, atts,
                      sizes[stage], error, trusted_device);
            if (!ok) {
                return false;
            }
        }
    }

    const auto vp = target.viewport ? *target.viewport
        : MTLViewport{0, 0, double(extent.width), double(extent.height), 0, 1};
    const RasterEncoding encoding{
        encoder, pipeline_, target.depth_state ?: depth_state_, pass_scissor, vp,
        bool(target.stencil), target.stencil_refs,
        {&guest_stages_[0].layout, &guest_stages_[1].layout}, needs_sizes};

    // Keep short passes local. Only move validated, owned batches; one-shot
    // encoders and borrowed resources use the same commands synchronously.
    if (worker) {
        const auto& batch = worker->batch;
        worker->pass_draws_ += draws.size();
        if (trusted_device && encoder_state && worker->pass_draws_ >= kMinPassDraws &&
            draws.size() <= kMaxWorkerDraws && batch.draws.capacity() < kMaxWorkerCapacity &&
            batch.stages.capacity() < kMaxWorkerCapacity && draws.data() == batch.draws.data() &&
            draws.size() == batch.draws.size() &&
            std::ranges::all_of(draws, [](const auto& draw) {
                return draw.resources[0].empty() && draw.resources[1].empty();
            })) {
            if (!worker->impl_) worker->impl_ = std::make_unique<MetalRasterWorker::Impl>();
            // The producer and consumer never share a mutable binding cache.
            // Rebind the first draw in either direction at an ownership change.
            if (st.pipeline) st = {};
            worker->impl_->Submit(encoding, worker->batch, size_tables);
            return true;
        }
        if (worker->Active()) worker->Finish();
    }
    EncodeRasterCommands(encoding, draws, size_tables, st);
    return true;
}

bool MetalRasterPipeline::EncodePass(id<MTLCommandBuffer> command_buffer,
                                     const MetalRasterTarget& target,
                                     std::span<const MetalRasterDraw> draws, std::string& error) const {
    error.clear();
    id<MTLDevice> device = pipeline_.device;
    if (!pipeline_ || !command_buffer || command_buffer.device != device ||
        command_buffer.status > MTLCommandBufferStatusEnqueued || draws.empty()) {
        error = "Metal raster pass requires draws, a pipeline, and an uncommitted command buffer on its device";
        return false;
    }
    if (stencil_ != bool(target.stencil)) {
        error = "Metal raster stencil attachment must match its pipeline format";
        return false;
    }
    if (target.ExtentTexture().sampleCount != sample_count_) {
        error = "Metal raster target sample count must match its pipeline";
        return false;
    }
    auto* pass = MakeMetalRasterPass(target, device, color_formats_, depth_format_, error);
    if (!pass) return false;
    std::array<id<MTLTexture>, kMetalColorAttachments + 2> attachments{};
    for (std::size_t index = 0; index < kMetalColorAttachments; ++index) {
        attachments[index] = RootMetalTexture(pass.colorAttachments[index].texture);
    }
    attachments[kMetalColorAttachments] = RootMetalTexture(target.depth);
    attachments.back() = RootMetalTexture(target.stencil);
    MetalShaderBufferSizes unused_sizes{};
    for (const auto& draw : draws) {
        if (!ValidateDraw(draw, error)) return false;
        for (std::size_t stage = 0; stage < guest_stages_.size(); ++stage) {
            if (!ValidateMetalShaderResources(guest_stages_[stage].layout, draw.resources[stage],
                                              device, nil, attachments, unused_sizes, error)) {
                return false;
            }
        }
    }
    id<MTLRenderCommandEncoder> encoder = [command_buffer renderCommandEncoderWithDescriptor:pass];
    if (!encoder) {
        error = "Metal raster draw could not create the render command encoder";
        return false;
    }
    const bool ok = EncodeDraws(encoder, target, MetalRasterPassScissor(pass), draws, error);
    [encoder endEncoding];
    return ok;
}

} // namespace armgt
