#include "metal_guest_texture_upload.h"
#include "metal_direct_cube.h"
#include "metal_direct_reflection_atlas.h"
#include "metal_msl_library.h"
#import <objc/runtime.h>

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_color_attachment.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <mutex>
#include <numeric>
#include "armgt/metal_guest_depth.hpp"
#include <utility>

#ifdef ARMGT_HAS_XXHASH
#define XXH_INLINE_ALL
#include <xxhash.h>
#endif

namespace armgt {
namespace {

constexpr std::array kFormats{
    MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatBC7_RGBAUnorm,
    MTLPixelFormatBC7_RGBAUnorm_sRGB, MTLPixelFormatRG11B10Float, MTLPixelFormatRGBA16Float,
    MTLPixelFormatRG32Uint, MTLPixelFormatDepth16Unorm, MTLPixelFormatDepth32Float,
    MTLPixelFormatBC3_RGBA, MTLPixelFormatR8Unorm, MTLPixelFormatR32Float,
    MTLPixelFormatR32Uint, MTLPixelFormatR32Sint, MTLPixelFormatR16Float,
    MTLPixelFormatR16Unorm, MTLPixelFormatR16Uint, MTLPixelFormatRG8Unorm,
    MTLPixelFormatRG16Float, MTLPixelFormatRGBA8Uint, MTLPixelFormatRGBA16Unorm,
    MTLPixelFormatRGBA16Uint, MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Uint,
    MTLPixelFormatRGB10A2Unorm, MTLPixelFormatBC1_RGBA, MTLPixelFormatBC1_RGBA_sRGB,
    MTLPixelFormatBC3_RGBA_sRGB, MTLPixelFormatBC4_RUnorm, MTLPixelFormatBC5_RGUnorm,
    MTLPixelFormatBC6H_RGBUfloat,
    MTLPixelFormatR8Uint, MTLPixelFormatBC6H_RGBFloat,
};
static_assert(kFormats.size() == static_cast<unsigned>(MetalGuestTextureFormat::Bc6hSfloat) + 1);

constexpr std::array kTypes{MTLTextureType2D, MTLTextureType2DArray, MTLTextureType3D,
                            MTLTextureType2DMultisample};
constexpr std::array kSwizzles{MTLTextureSwizzleZero, MTLTextureSwizzleOne, MTLTextureSwizzleRed,
                               MTLTextureSwizzleGreen, MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha};

bool IsUnorm8Color(MTLPixelFormat format) {
    return format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatRGBA8Unorm_sRGB ||
           format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB;
}

MTLTextureSwizzleChannels MetalTextureSwizzle(std::array<MetalGuestSwizzle, 4> swizzle) {
    return MTLTextureSwizzleChannelsMake(kSwizzles[static_cast<unsigned>(swizzle[0])],
                                        kSwizzles[static_cast<unsigned>(swizzle[1])],
                                        kSwizzles[static_cast<unsigned>(swizzle[2])],
                                        kSwizzles[static_cast<unsigned>(swizzle[3])]);
}

bool IsIdentityGuestSwizzle(std::array<MetalGuestSwizzle, 4> swizzle) noexcept {
    using Swizzle = MetalGuestSwizzle;
    return swizzle == std::array{Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::Alpha};
}

bool IsIdentityMetalSwizzle(MTLTextureSwizzleChannels s) noexcept {
    return s.red == MTLTextureSwizzleRed && s.green == MTLTextureSwizzleGreen &&
           s.blue == MTLTextureSwizzleBlue && s.alpha == MTLTextureSwizzleAlpha;
}

bool IsComputeCopyableFloatFormat(MTLPixelFormat format) noexcept {
    switch (format) {
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatRG11B10Float:
    case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatR16Unorm:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRG16Float:
    case MTLPixelFormatRGBA16Unorm:
    case MTLPixelFormatRGBA32Float:
    case MTLPixelFormatRGB10A2Unorm:
        return true;
    default:
        return false;
    }
}

template<bool Raw>
id<MTLComputePipelineState> GetArrayCopyComputePipeline(id<MTLDevice> device) {
    static std::mutex mutex;
    static id<MTLDevice> cached_device = nil;
    static id<MTLComputePipelineState> cached_pso = nil;
    std::scoped_lock lock{mutex};
    if (cached_device == device && cached_pso != nil) return cached_pso;
    static const MetalMslSource program{
        .source = std::string(R"msl(
#include <metal_stdlib>
using namespace metal;
using CopyScalar = )msl") + (Raw ? "uint" : "float") + R"msl(;

struct CopyArrayParams {
    uint src_slice;
    uint dst_slice;
    uint src_level;
    uint width;
    uint height;
};

kernel void copy_tex2d_array(texture2d_array<CopyScalar, access::read> src [[texture(0)]],
                             texture2d_array<CopyScalar, access::write> dst [[texture(1)]],
                             constant CopyArrayParams& p [[buffer(0)]],
                             uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.width || gid.y >= p.height) return;
    dst.write(src.read(gid.xy, p.src_slice + gid.z, p.src_level), gid.xy, p.dst_slice + gid.z);
}
)msl",
        .entry_point = "copy_tex2d_array",
    };
    std::string err;
    id<MTLFunction> fn = CompileMetalFunction(device, program, "Metal 2DArray copy", err);
    if (!fn) return nil;
    NSError* ns_err = nil;
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&ns_err];
    if (!pso) return nil;
    cached_device = device;
    cached_pso = pso;
    return cached_pso;
}

id<MTLTexture> UnwrapIdentityBacking(id<MTLTexture> tex, MTLPixelFormat format) noexcept {
    if (!tex) return nil;
    if (IsIdentityMetalSwizzle(tex.swizzle)) return tex;
    id<MTLTexture> parent = tex.parentTexture;
    if (parent && parent.pixelFormat == format && tex.parentRelativeLevel == 0 &&
        tex.parentRelativeSlice == 0 && parent.textureType == tex.textureType &&
        parent.mipmapLevelCount == tex.mipmapLevelCount && parent.arrayLength == tex.arrayLength &&
        IsIdentityMetalSwizzle(parent.swizzle)) {
        return parent;
    }
    return tex;
}

bool CanComputeCopy2DArray(id<MTLTexture> src, id<MTLTexture> dst, MTLPixelFormat format,
                           NSUInteger slice_run) noexcept {
    if (slice_run < 4 || !src || !dst) return false;
    if (!IsComputeCopyableFloatFormat(format)) return false;
    id<MTLTexture> base_src = UnwrapIdentityBacking(src, format);
    id<MTLTexture> base_dst = UnwrapIdentityBacking(dst, format);
    if (!(base_dst.usage & MTLTextureUsageShaderWrite)) return false;
    if (!(base_src.usage & MTLTextureUsageShaderRead)) return false;
    if (!IsIdentityMetalSwizzle(base_src.swizzle) || !IsIdentityMetalSwizzle(base_dst.swizzle)) return false;
    const bool dst_ok = (base_dst.textureType == MTLTextureType2DArray) ||
                        (base_dst.textureType == MTLTextureTypeCubeArray &&
                         (base_dst.usage & MTLTextureUsagePixelFormatView));
    if (!dst_ok) return false;
    if (base_src.textureType == MTLTextureType2DArray) return true;
    return (base_src.textureType == MTLTextureTypeCube || base_src.textureType == MTLTextureTypeCubeArray) &&
           (base_src.usage & MTLTextureUsagePixelFormatView);
}

bool EncodeComputeCopy2DArray(id<MTLCommandBuffer> commands, id<MTLTexture> src, id<MTLTexture> dst,
                              MTLPixelFormat format, NSUInteger src_slice, NSUInteger src_level,
                              NSUInteger dst_slice, NSUInteger dst_level,
                              NSUInteger slice_run, NSUInteger level_run) {
    id<MTLComputePipelineState> pso = format == MTLPixelFormatR32Uint
        ? GetArrayCopyComputePipeline<true>(commands.device) : GetArrayCopyComputePipeline<false>(commands.device);
    if (!pso) return false;
    id<MTLTexture> base_src = UnwrapIdentityBacking(src, format);
    id<MTLTexture> base_dst = UnwrapIdentityBacking(dst, format);
    id<MTLTexture> src_arr = base_src;
    if (base_src.textureType != MTLTextureType2DArray) {
        const NSUInteger total_src_slices =
            (base_src.textureType == MTLTextureTypeCube || base_src.textureType == MTLTextureTypeCubeArray)
                ? base_src.arrayLength * 6u
                : base_src.arrayLength;
        src_arr = [base_src newTextureViewWithPixelFormat:format
                                              textureType:MTLTextureType2DArray
                                                   levels:NSMakeRange(0, base_src.mipmapLevelCount)
                                                   slices:NSMakeRange(0, total_src_slices)];
        if (!src_arr) return false;
    }
    const NSUInteger total_dst_slices =
        (base_dst.textureType == MTLTextureTypeCube || base_dst.textureType == MTLTextureTypeCubeArray)
            ? base_dst.arrayLength * 6u
            : base_dst.arrayLength;
    id<MTLComputeCommandEncoder> enc = [commands computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setTexture:src_arr atIndex:0];
    struct CopyArrayParams {
        std::uint32_t src_slice;
        std::uint32_t dst_slice;
        std::uint32_t src_level;
        std::uint32_t width;
        std::uint32_t height;
    };
    for (NSUInteger lv = 0; lv < level_run; ++lv) {
        const NSUInteger dl = dst_level + lv;
        const NSUInteger sl = src_level + lv;
        const NSUInteger w = std::max<NSUInteger>(1u, base_dst.width >> dl);
        const NSUInteger h = std::max<NSUInteger>(1u, base_dst.height >> dl);
        id<MTLTexture> dst_view = (base_dst.textureType == MTLTextureType2DArray && dl == 0 &&
                                   base_dst.mipmapLevelCount == 1)
            ? base_dst
            : [base_dst newTextureViewWithPixelFormat:format
                                          textureType:MTLTextureType2DArray
                                               levels:NSMakeRange(dl, 1)
                                               slices:NSMakeRange(0, total_dst_slices)];
        if (!dst_view) {
            [enc endEncoding];
            return false;
        }
        const CopyArrayParams params{
            static_cast<std::uint32_t>(src_slice),
            static_cast<std::uint32_t>(dst_slice),
            static_cast<std::uint32_t>(sl),
            static_cast<std::uint32_t>(w),
            static_cast<std::uint32_t>(h),
        };
        [enc setTexture:dst_view atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:0];
        [enc dispatchThreads:MTLSizeMake(w, h, slice_run) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    }
    [enc endEncoding];
    return true;
}

constexpr NSUInteger kMaxBlitsPerEncoder = 24;

bool EncodeChunkedTextureBlit(id<MTLCommandBuffer> commands, id<MTLBlitCommandEncoder> __strong& blit,
                              NSUInteger& blits_in_encoder, id<MTLTexture> copy_source,
                              NSUInteger src_slice, NSUInteger src_level, id<MTLTexture> dst,
                              NSUInteger dst_slice, NSUInteger dst_level,
                              NSUInteger slice_run, NSUInteger level_run, std::string& error) {
    const auto ensure_blit = [&](NSUInteger needed) -> bool {
        if (blit && blits_in_encoder > 0 && blits_in_encoder + needed > kMaxBlitsPerEncoder) {
            [blit endEncoding];
            blit = nil;
            blits_in_encoder = 0;
        }
        if (!blit) {
            blit = [commands blitCommandEncoder];
            blits_in_encoder = 0;
            if (!blit) {
                error = "Could not continue Metal blit encoder for mixed guest texture upload";
                return false;
            }
        }
        return true;
    };
    const auto total_slices = [](id<MTLTexture> t) noexcept -> NSUInteger {
        const bool cube = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray;
        return t.arrayLength * (cube ? 6u : 1u);
    };
    if (src_slice == 0 && dst_slice == 0 && src_level == 0 && dst_level == 0 &&
        copy_source.textureType == dst.textureType &&
        slice_run == total_slices(copy_source) && slice_run == total_slices(dst) &&
        level_run == copy_source.mipmapLevelCount && level_run == dst.mipmapLevelCount) {
        if (!ensure_blit(kMaxBlitsPerEncoder)) return false;
        [blit copyFromTexture:copy_source toTexture:dst];
        blits_in_encoder += kMaxBlitsPerEncoder;
        return true;
    }
    // Chunk multi-slice blits so Apple AGX's per-encoder ResourceOverlappingTracker
    // never sees more than kMaxBlitsPerEncoder sub-blits in a single encoder.
    const NSUInteger max_slices_per_call =
        std::max<NSUInteger>(1u, kMaxBlitsPerEncoder / std::max<NSUInteger>(1u, level_run));
    for (NSUInteger s_off = 0; s_off < slice_run; ) {
        const NSUInteger s_chunk = std::min<NSUInteger>(max_slices_per_call, slice_run - s_off);
        const NSUInteger lv_max = std::max<NSUInteger>(1u, kMaxBlitsPerEncoder / s_chunk);
        for (NSUInteger l_off = 0; l_off < level_run; ) {
            const NSUInteger l_chunk = std::min<NSUInteger>(lv_max, level_run - l_off);
            const NSUInteger cost = s_chunk * l_chunk;
            if (!ensure_blit(cost)) return false;
            [blit copyFromTexture:copy_source
                      sourceSlice:src_slice + s_off
                      sourceLevel:src_level + l_off
                        toTexture:dst
                 destinationSlice:dst_slice + s_off
                 destinationLevel:dst_level + l_off
                       sliceCount:s_chunk
                       levelCount:l_chunk];
            blits_in_encoder += cost;
            l_off += l_chunk;
        }
        s_off += s_chunk;
    }
    return true;
}

} // namespace

// Use the guest layout implementation itself to make the immutable
// permutations. No copy of an in-flight UMA slice ever reaches the CPU.
bool EncodeDirectShadowSlice(id<MTLCommandBuffer> commands, id<MTLBuffer> src, NSUInteger offset,
                             id<MTLTexture> depth, unsigned slice) {
    constexpr unsigned side = 256, count = side*side, bytes = count*4, layers = kMetalDirectShadowLayers;
    if (!commands || !commands.retainedReferences || commands.status > MTLCommandBufferStatusEnqueued ||
        !src || !depth || src.device != commands.device || depth.device != commands.device ||
        src.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
        depth.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
        offset % 4 || offset > src.length || bytes > src.length-offset ||
        depth.textureType != MTLTextureType2DArray || depth.pixelFormat != MTLPixelFormatDepth32Float ||
        depth.width != side || depth.height != side || depth.sampleCount != 1 || depth.isSparse ||
        slice >= layers || slice >= depth.arrayLength) return false;
    static std::mutex lock;
    static id<MTLComputePipelineState> pipeline;
    static id<MTLBuffer> map;
    const auto device = commands.device;
    id<MTLBuffer> indices;
    id<MTLComputePipelineState> pso;
    {
        std::scoped_lock guard(lock);
        if (!pipeline || pipeline.device != device) {
            static const MetalMslSource program{
                .source = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void gather_shadow(device const uint* tiled [[buffer(0)]], device const ushort* indices [[buffer(1)]],
                          device uint* linear [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    linear[i] = tiled[indices[i]];
}
)msl", .entry_point = "gather_shadow"};
            std::string error;
            auto fn = CompileMetalFunction(device,program,"Direct shadow detile",error);
            if (!fn) return false;
            auto compiled = [device newComputePipelineStateWithFunction:fn error:nullptr];
            if (!compiled || compiled.maxTotalThreadsPerThreadgroup < 128) return false;
            const auto layout = DescribeMetalDepthBacking({0x10000,side,side,MetalGuestTextureFormat::Depth32,0},bytes,layers);
            auto table = [device newBufferWithLength:layers*count*2 options:MTLResourceStorageModeShared];
            if (!layout || !table) return false;
            std::vector<std::uint32_t> input(count), output(count);
            std::iota(input.begin(),input.end(),0u);
            auto* dst = static_cast<std::uint16_t*>(table.contents);
            for (unsigned j=0; j<layers; ++j) {
                if (!layout->Detile(layout->mips.front(),std::as_bytes(std::span(input)),
                                    std::as_writable_bytes(std::span(output)),j)) return false;
                for (auto v : output) {
                    if (v >= count) return false;
                    *dst++ = static_cast<std::uint16_t>(v);
                }
            }
            pipeline = compiled;
            map = table;
        }
        indices = map;
        pso = pipeline;
    }
    auto linear = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!linear) return false;
    auto enc = [commands computeCommandEncoder];
    if (!enc) return false;
    [enc setComputePipelineState:pso];
    [enc setBuffer:src offset:offset atIndex:0];
    [enc setBuffer:indices offset:slice*count*2 atIndex:1];
    [enc setBuffer:linear offset:0 atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(count/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding];
    auto copy = [commands blitCommandEncoder];
    if (!copy) return false;
    [copy copyFromBuffer:linear sourceOffset:0 sourceBytesPerRow:side*4 sourceBytesPerImage:bytes
              sourceSize:MTLSizeMake(side,side,1) toTexture:depth destinationSlice:slice
        destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [copy endEncoding];
    return true;
}

MTLPixelFormat MetalGuestTexturePixelFormat(MetalGuestTextureFormat format) noexcept {
    const auto idx = static_cast<unsigned>(format);
    return idx < kFormats.size() ? kFormats[idx] : MTLPixelFormatInvalid;
}

MTLTextureType MetalGuestTextureMetalType(MetalGuestTextureType type) noexcept {
    const auto idx = static_cast<unsigned>(type);
    return idx < kTypes.size() ? kTypes[idx] : MTLTextureType2D;
}

id<MTLTexture> MakeGuestColorSampleView(id<MTLTexture> texture, const MetalGuestTexture& image,
                                      NSUInteger first_slice) {
    using Swizzle = MetalGuestSwizzle;
    constexpr std::array identity{Swizzle::Red, Swizzle::Green, Swizzle::Blue, Swizzle::Alpha};
    if (!texture || image.type == MetalGuestTextureType::Texture3D || !image.layers ||
        first_slice >= texture.arrayLength || image.layers > texture.arrayLength - first_slice) return nil;
    const auto view_type = kTypes[static_cast<unsigned>(image.type)];
    MTLPixelFormat view_format = texture.pixelFormat;
    if (image.format == MetalGuestTextureFormat::Rgba8Srgb) {
        if (view_format == MTLPixelFormatRGBA8Unorm) view_format = MTLPixelFormatRGBA8Unorm_sRGB;
        else if (view_format == MTLPixelFormatBGRA8Unorm) view_format = MTLPixelFormatBGRA8Unorm_sRGB;
    } else if (image.format == MetalGuestTextureFormat::Rgba8Unorm) {
        if (view_format == MTLPixelFormatRGBA8Unorm_sRGB) view_format = MTLPixelFormatRGBA8Unorm;
        else if (view_format == MTLPixelFormatBGRA8Unorm_sRGB) view_format = MTLPixelFormatBGRA8Unorm;
    }
    auto swizzle = image.swizzle;
    if (view_format == MTLPixelFormatBGRA8Unorm || view_format == MTLPixelFormatBGRA8Unorm_sRGB ||
        view_format == MTLPixelFormatBGR10A2Unorm) {
        for (auto& component : swizzle) {
            if (component == Swizzle::Red) component = Swizzle::Blue;
            else if (component == Swizzle::Blue) component = Swizzle::Red;
        }
    }
    if (view_format == texture.pixelFormat && swizzle == identity && view_type == texture.textureType &&
        first_slice == 0 && image.layers == texture.arrayLength) return texture;
    return [texture newTextureViewWithPixelFormat:view_format textureType:view_type
                                          levels:NSMakeRange(0, 1) slices:NSMakeRange(first_slice, image.layers)
                                         swizzle:MetalTextureSwizzle(swizzle)];
}

id<MTLTexture> MakeGuestComputeImageView(id<MTLTexture> texture, const MetalGuestTexture& image,
                                       NSUInteger first_mip, NSUInteger first_slice, bool storage) {
    const auto format = kFormats[static_cast<unsigned>(image.format)];
    const auto type = kTypes[static_cast<unsigned>(image.type)];
    const auto levels = NSMakeRange(first_mip, image.mips.size());
    const auto slices = NSMakeRange(first_slice, image.layers);
    if (storage) {
        return [texture newTextureViewWithPixelFormat:format textureType:type levels:levels slices:slices];
    }
    return [texture newTextureViewWithPixelFormat:format textureType:type levels:levels slices:slices
                                         swizzle:MetalTextureSwizzle(image.swizzle)];
}

id<MTLTexture> MakeDirectStorageLayer(id<MTLTexture> texture, const MetalColorSurface& surface,
                                     const MetalGuestTexture& image) {
    if (!texture || texture.textureType != MTLTextureType2DArray || texture.isSparse ||
        texture.pixelFormat != MTLPixelFormatRG11B10Float || texture.sampleCount != 1 ||
        !(texture.usage & MTLTextureUsageShaderRead) || texture.width != surface.width ||
        texture.height != surface.height || surface.IsMultisampled() ||
        surface.encoding != MetalColorEncoding::Rg11b10Float ||
        image.format != MetalGuestTextureFormat::Rg11b10Float ||
        image.type != MetalGuestTextureType::Texture2D || image.layers != 1 ||
        image.sample_count != 1 || image.mips.size() != 1 || image.min_lod_fixed ||
        image.layout != MetalGuestTextureLayout::Thin1D) return nil;
    const auto& mip = image.mips.front();
    const auto slices = ResolveMetalColorSampleSlices(surface, image);
    if (!slices || slices->count != 1 || slices->first >= texture.arrayLength ||
        mip.width != surface.width || mip.height != surface.height ||
        surface.GuestSliceBytes() != mip.guest_slice_bytes) return nil;
    // The guest layout has already been normalized to RG11B10 in the
    // retained attachment. A storage read uses the raw channels exactly once.
    return MakeGuestComputeImageView(texture, image, 0, slices->first, true);
}

namespace {

std::size_t ResolveSampledFirstMipLevel(const GuestMemoryMap& memory,
                                        const MetalGuestTexture& image,
                                        MTLTextureUsage usage,
                                        std::span<const MetalGuestTextureSliceSource> sources,
                                        bool allow_sparse_probe,
                                        std::uint32_t* out_resident_mask = nullptr) {
    if (out_resident_mask) *out_resident_mask = 0;
    if ((usage & MTLTextureUsageShaderWrite) != 0 || !sources.empty() || image.mips.size() <= 1) {
        return 0;
    }
    std::size_t first_level = 0;
    if (image.min_lod_fixed != 0) {
        first_level = std::min<std::size_t>(image.MinLodLevel(), image.mips.size() - 1);
    }
    if (allow_sparse_probe && IsSparsePrtLayout(image.layout) && image.address != 0) {
        std::uint32_t resident_mask = 0;
        const std::size_t count = std::min<std::size_t>(image.mips.size(), 32);
        for (std::size_t lv = 0; lv < count; ++lv) {
            const auto& mip = image.mips[lv];
            const auto layer_bytes = image.GuestLayerBytes(mip);
            if (!layer_bytes || mip.guest_offset > UINT64_MAX - image.address) continue;
            const auto mip_addr = image.address + mip.guest_offset;
            const auto mip_bytes = layer_bytes * image.layers;
            if (!memory.MappedRanges(mip_addr, mip_bytes).empty()) {
                resident_mask |= (1u << lv);
            }
        }
        if (out_resident_mask) *out_resident_mask = resident_mask;
        if (resident_mask != 0 && (resident_mask & (1u << first_level)) == 0) {
            for (std::size_t lv = first_level + 1; lv < count; ++lv) {
                if ((resident_mask & (1u << lv)) != 0) {
                    first_level = lv;
                    break;
                }
            }
        }
    }
    return first_level;
}

id<MTLTexture> UploadTexture(id<MTLDevice> device, const GuestMemoryMap& memory,
                            const MetalGuestTexture& image, std::size_t& remaining_bytes,
                            std::string& error, MTLTextureUsage usage, id<MTLCommandBuffer> commands,
                            std::span<const MetalGuestTextureSliceSource> sources, std::uint32_t level_mask,
                            bool exact_ownership, std::span<const std::byte> snapshot = {},
                            std::optional<MetalGuestTextureLayers> layers = std::nullopt,
                            std::optional<std::size_t> forced_first_level = std::nullopt,
                            MetalMixedCpuTemplate* cpu_template = nullptr) {
    const auto format_index = static_cast<unsigned>(image.format);
    const auto type_index = static_cast<unsigned>(image.type);
    if (format_index >= kFormats.size() || type_index >= kTypes.size() || image.mips.empty()) {
        error = "Invalid native texture format or dimensions";
        return nil;
    }
    std::uint32_t resident_mask = 0;
    const std::size_t first_level = forced_first_level
        ? *forced_first_level
        : ResolveSampledFirstMipLevel(memory, image, usage, sources, snapshot.empty(), &resident_mask);
    if (image.address &&
        ((image.layout == MetalGuestTextureLayout::ThinPrt || image.layout == MetalGuestTextureLayout::Thin2DPrt) ||
         image.min_lod_fixed != 0)) {
        static std::atomic<std::uint32_t> s_prt_logs{0};
        if (s_prt_logs.load(std::memory_order_relaxed) < 24) {
            if (s_prt_logs.fetch_add(1, std::memory_order_relaxed) < 24) {
                const auto& m0 = image.mips.front();
                std::fprintf(stderr,
                             "[armgt-prt-tex] addr=%#llx %ux%u fmt=%u layout=%u mips=%zu min_lod=%.2f first=%zu res_mask=%#x snap=%d\n",
                             static_cast<unsigned long long>(image.address), m0.width, m0.height,
                             format_index, static_cast<unsigned>(image.layout), image.mips.size(),
                             static_cast<double>(image.min_lod_fixed) / 256.0, first_level,
                             resident_mask, snapshot.empty() ? 0 : 1);
            }
        }
    }
    const auto& first = image.mips[first_level];
    // The view occupies only its selected layers in each guest mip. guest_offset
    // also includes preceding layers and any padding between mip allocations.
    std::uint64_t backing_bytes = 0;
    for (std::size_t lv = first_level; lv < image.mips.size(); ++lv) {
        const auto slice = image.GuestLayerBytes(image.mips[lv]);
        if (!image.layers || slice > (UINT64_MAX - backing_bytes) / image.layers) {
            error = "Guest texture view size overflows";
            return nil;
        }
        backing_bytes += slice * image.layers;
    }
    backing_bytes = std::max<std::uint64_t>(backing_bytes, image.BytesPerBlock());
    const auto format = kFormats[format_index];
    const bool compressed = image.BlockExtent() == 4;
    const bool msaa = image.type == MetalGuestTextureType::Texture2DMultisample;
    if (msaa && image.address) {
        error = "Multisample guest image requires a Metal attachment producer";
        return nil;
    }
    const bool depth = format == MTLPixelFormatDepth16Unorm || format == MTLPixelFormatDepth32Float;
    if (depth && image.address) {
        error = "Tessellation depth image requires a Metal depth producer";
        return nil;
    }
    if (compressed && (!device.supportsBCTextureCompression || (usage & MTLTextureUsageShaderWrite) != 0)) {
        error = "BC-compressed guest images require Metal BC sampling support and read-only usage";
        return nil;
    }
    if (backing_bytes > remaining_bytes || image.layers > kMaxMetalGuestArrayLayers ||
        (image.type == MetalGuestTextureType::Texture3D &&
         (first.width > 2048 || first.height > 2048 || first.depth > 2048))) {
        error = "Tessellation guest image exceeds native texture or frame limits (w=" +
                std::to_string(first.width) + " h=" + std::to_string(first.height) +
                " d=" + std::to_string(first.depth) + " layers=" + std::to_string(image.layers) +
                " bytes=" + std::to_string(backing_bytes) + " rem=" +
                std::to_string(remaining_bytes) + ")";
        return nil;
    }

    const auto range = layers.value_or(MetalGuestTextureLayers{0, image.layers});
    if (image.address &&
        (range.first > image.layers || !range.count || range.count > image.layers - range.first)) {
        error = "Guest texture upload layer range exceeds its view";
        return nil;
    }
    bool all_sources_gpu = !sources.empty() && image.address != 0 && !(usage & MTLTextureUsageShaderWrite);
    if (all_sources_gpu) {
        for (NSUInteger level = first_level; level < image.mips.size() && all_sources_gpu; ++level) {
            if (!(level_mask & (1u << level))) continue;
            for (NSUInteger layer = range.first; layer < range.first + range.count; ++layer) {
                if (!sources[level * image.layers + layer].texture) {
                    all_sources_gpu = false;
                    break;
                }
            }
        }
    }

    auto* descriptor = [MTLTextureDescriptor new];
    descriptor.textureType = kTypes[type_index];
    descriptor.pixelFormat = format;
    descriptor.width = first.width;
    descriptor.height = first.height;
    descriptor.depth = first.depth;
    descriptor.arrayLength = msaa ? 1 : image.layers;
    descriptor.mipmapLevelCount = msaa ? 1 : (image.mips.size() - first_level);
    if (msaa) {
        descriptor.sampleCount = std::max<NSUInteger>(image.sample_count, 2);
    }
    MTLTextureUsage effective_usage = usage;
    if (usage == MTLTextureUsageShaderRead && !first_level && !layers && !snapshot.empty() &&
        sources.empty() && level_mask == ~0u && MetalDirectCubeArraysEnabled() &&
        MetalDirectCubeUpload(image)) {
        effective_usage |= MTLTextureUsagePixelFormatView;
    }
    bool need_post_swizzle_view = false;
    if (!sources.empty() && !compressed && !depth && !msaa &&
        image.type == MetalGuestTextureType::Texture2DArray && image.layers >= 4 &&
        !(usage & MTLTextureUsageRenderTarget) &&
        IsComputeCopyableFloatFormat(format)) {
        effective_usage |= (MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView);
        if (!IsIdentityGuestSwizzle(image.swizzle) &&
            !(usage & MTLTextureUsageShaderWrite)) {
            need_post_swizzle_view = true;
        }
    }
    descriptor.usage = effective_usage;
    descriptor.storageMode = (depth || msaa || all_sources_gpu) ? MTLStorageModePrivate : MTLStorageModeShared;
    if ((effective_usage & MTLTextureUsageShaderWrite) == 0) {
        descriptor.swizzle = MetalTextureSwizzle(image.swizzle);
    }
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    const auto charge = sources.empty() ? backing_bytes : std::max<std::uint64_t>(backing_bytes, texture.allocatedSize);
    if (!texture || charge > remaining_bytes) {
        error = "Could not create native sampled texture";
        return nil;
    }
    // An invalid guest image is guarded by shadGT's valid_images mask.
    if (!image.address) {
        remaining_bytes -= backing_bytes;
        return texture;
    }
    std::vector<std::byte> staging;
    std::vector<std::byte> linear;
    // Mixed CPU/GPU images already record blits into `commands`. Stage their CPU slices in one
    // buffer and let the GPU twiddle them: replaceRegion twiddles on the render thread
    // (agxsTwiddleAddressCommon was the top CPU symbol on heavy tracks).
    struct GpuStagedSlice {
        NSUInteger offset, row_bytes, image_bytes, level, layer, width, height;
    };
    std::vector<GpuStagedSlice> gpu_staged;
    std::vector<std::byte> gpu_staging;
    const bool stage_on_gpu = commands && !sources.empty() && snapshot.empty() &&
        image.type != MetalGuestTextureType::Texture3D;
    // Keep at most one completed template per atlas class. Never wait for
    // it and never retain the command buffer (or its other resources).
    MetalMixedCpuTemplate seed;
    bool build_seed = false, reuse_seed = false;
    if (cpu_template) cpu_template->reused = 0;
    if (cpu_template && stage_on_gpu && exact_ownership && !all_sources_gpu && !first_level &&
        !layers && image.type == MetalGuestTextureType::Texture2DArray &&
        format == MTLPixelFormatRG11B10Float && !(usage & (MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget)) &&
        image.mips.size() <= 8 && level_mask == (1u << image.mips.size()) - 1 && charge <= (96u << 20)) {
        const auto status = cpu_template->status ? cpu_template->status->load(std::memory_order_acquire)
                                                 : MTLCommandBufferStatusError;
        build_seed = status == MTLCommandBufferStatusError || cpu_template->image != image ||
                     cpu_template->texture.device != device;
        reuse_seed = !build_seed && status == MTLCommandBufferStatusCompleted;
        if (build_seed) {
            seed.image = image;
            seed.offsets.assign(sources.size(), UINT32_MAX);
        }
    }
    for (NSUInteger level = first_level; level < image.mips.size(); ++level) {
        if (!(level_mask & (1u << level))) continue;
        const NSUInteger dst_level = level - first_level;
        const auto& mip = image.mips[level];
        const auto layer_bytes = image.GuestLayerBytes(mip);
        const auto region = MTLRegionMake3D(0, 0, 0, mip.width, mip.height, mip.depth);
        NSUInteger checked_end = range.first;
        for (NSUInteger layer = range.first; layer < range.first + range.count; ++layer) {
            if (!sources.empty() && sources[level * image.layers + layer].texture) continue;
            const auto address = image.address + mip.guest_offset + layer * layer_bytes;
            // Validate contiguous CPU planes in place. A failed comparison
            // (including any ownership change) falls back to the individual
            // reads below. Do not retry every suffix of a mismatching run.
            if (reuse_seed && layer >= checked_end && mip.depth == 1 && layer_bytes &&
                !IsSparsePrtLayout(image.layout)) {
                const auto idx = level * image.layers + layer;
                const auto off = cpu_template->offsets[idx];
                if (off != UINT32_MAX) {
                    const auto limit = std::min<NSUInteger>(range.first + range.count,
                        layer + std::max<NSUInteger>(1, (1u << 20) / layer_bytes));
                    checked_end = layer + 1;
                    while (checked_end < limit) {
                        const auto next = level * image.layers + checked_end;
                        if (sources[next].texture || cpu_template->offsets[next] != off + (checked_end-layer)*layer_bytes)
                            break;
                        ++checked_end;
                    }
                    const auto count = checked_end-layer;
                    const auto bytes = std::span<const std::byte>(cpu_template->bytes).subspan(off,count*layer_bytes);
                    if (memory.MatchesCpuSnapshot(address,bytes,true)) {
                        cpu_template->reused += count;
                        layer = checked_end-1;
                        continue;
                    }
                }
            }
            std::span<const std::byte> guest;
            if (snapshot.empty()) {
                staging.resize(layer_bytes);
                bool gpu_written = false;
                bool readable = true;
                if (IsSparsePrtLayout(image.layout)) {
                    gpu_written = memory.IsSubresourceGpuWritten(address, layer_bytes);
                    if (!gpu_written) {
                        memory.CopySparse(address, reinterpret_cast<std::uint8_t*>(staging.data()), layer_bytes);
                    }
                } else {
                    readable = exact_ownership ?
                        memory.ReadSubresource(address, staging.data(), staging.size(), &gpu_written) :
                        memory.ReadNonFaulting(address, staging.data(), staging.size(), &gpu_written);
                }
                if (!readable || gpu_written) {
                    char detail[320];
                    std::snprintf(detail, sizeof(detail), "Guest sampled image requires readable, CPU-owned backing "
                                  "at mip %zu slice %zu (base=%#llx data=%#llx bytes=%#llx extent=%ux%ux%u "
                                  "pitch=%u layers=%u format=%u layout=%u readable=%d gpu_owned=%d)",
                                  static_cast<std::size_t>(level), static_cast<std::size_t>(layer),
                                  static_cast<unsigned long long>(image.address), static_cast<unsigned long long>(address),
                                  static_cast<unsigned long long>(layer_bytes), mip.width, mip.height, mip.depth,
                                  mip.pitch_blocks, image.layers, format_index, static_cast<unsigned>(image.MipLayout(mip)),
                                  readable, gpu_written);
                    error = detail;
                    return nil;
                }
                guest = staging;
            } else {
                guest = snapshot.first(layer_bytes);
                snapshot = snapshot.subspan(layer_bytes);
            }
            if (stage_on_gpu && mip.depth == 1) {
                const auto idx = level * image.layers + layer;
                if (build_seed) {
                    seed.offsets[idx] = static_cast<std::uint32_t>(seed.bytes.size());
                    seed.bytes.insert(seed.bytes.end(), guest.begin(), guest.end());
                } else if (reuse_seed) {
                    const auto off = cpu_template->offsets[idx];
                    if (off != UINT32_MAX && !std::memcmp(cpu_template->bytes.data() + off, guest.data(), guest.size())) {
                        ++cpu_template->reused;
                        continue;
                    }
                }
                const bool detile = image.MipLayout(mip) != MetalGuestTextureLayout::Linear || image.repack_11_11_10;
                const NSUInteger row_bytes = detile ? static_cast<NSUInteger>(image.TightRowBytes(mip))
                                                    : static_cast<NSUInteger>(std::uint64_t{mip.pitch_blocks} * image.BytesPerBlock());
                const NSUInteger bytes = detile ? static_cast<NSUInteger>(image.TightSliceBytes(mip))
                                                : static_cast<NSUInteger>(mip.guest_slice_bytes);
                const NSUInteger offset = (gpu_staging.size() + 255u) & ~NSUInteger{255u};
                gpu_staging.resize(offset + bytes);
                const std::span<std::byte> dst{gpu_staging.data() + offset, bytes};
                if (detile) {
                    if (!image.Detile(mip, guest, dst, static_cast<std::uint32_t>(layer))) {
                        error = "Tessellation image could not be detiled from guest backing";
                        return nil;
                    }
                } else {
                    std::memcpy(dst.data(), guest.data(), std::min<std::size_t>(bytes, guest.size()));
                }
                gpu_staged.push_back({offset, row_bytes, bytes, dst_level, layer, mip.width, mip.height});
                continue;
            }
            if (image.MipLayout(mip) != MetalGuestTextureLayout::Linear || image.repack_11_11_10) {
                const auto slice_bytes = image.TightSliceBytes(mip);
                linear.resize(slice_bytes * mip.depth);
                if (!image.Detile(mip, guest, linear, static_cast<std::uint32_t>(layer))) {
                    error = "Tessellation image could not be detiled from guest backing";
                    return nil;
                }
                [texture replaceRegion:region mipmapLevel:dst_level slice:layer withBytes:linear.data()
                           bytesPerRow:image.TightRowBytes(mip) bytesPerImage:slice_bytes];
            } else {
                [texture replaceRegion:region mipmapLevel:dst_level slice:layer withBytes:guest.data()
                           bytesPerRow:std::uint64_t{mip.pitch_blocks} * image.BytesPerBlock()
                         bytesPerImage:mip.guest_slice_bytes];
            }
        }
    }
    if (reuse_seed && cpu_template->reused) {
        // A whole-array Metal blit expands to one copy per plane. Use a
        // single grid per mip, with integer views to preserve packed HDR
        // bits (including NaN payloads) before patching mutable planes.
        bool copied = false;
        if (CanComputeCopy2DArray(cpu_template->texture, texture, format, image.layers) &&
            (cpu_template->texture.usage & texture.usage & MTLTextureUsagePixelFormatView)) {
            auto src = [cpu_template->texture newTextureViewWithPixelFormat:MTLPixelFormatR32Uint];
            auto dst = [texture newTextureViewWithPixelFormat:MTLPixelFormatR32Uint];
            copied = src && dst && EncodeComputeCopy2DArray(commands, src, dst, MTLPixelFormatR32Uint,
                                                           0, 0, 0, 0, image.layers, image.mips.size());
        }
        if (!copied) {
            id<MTLBlitCommandEncoder> clone = [commands blitCommandEncoder];
            if (!clone) {
                error = "Could not copy mixed atlas template";
                return nil;
            }
            [clone copyFromTexture:cpu_template->texture toTexture:texture];
            [clone endEncoding];
        }
    }
    if (!gpu_staged.empty()) {
        id<MTLBuffer> upload = [device newBufferWithBytes:gpu_staging.data() length:gpu_staging.size()
                                                  options:MTLResourceStorageModeShared |
                                                          MTLResourceCPUCacheModeWriteCombined];
        id<MTLBlitCommandEncoder> staged_blit = upload ? [commands blitCommandEncoder] : nil;
        if (!staged_blit) {
            error = "Could not stage CPU slices for a mixed guest image";
            return nil;
        }
        NSUInteger in_encoder = 0;
        for (const auto& slice : gpu_staged) {
            if (in_encoder >= kMaxBlitsPerEncoder) {
                [staged_blit endEncoding];
                staged_blit = [commands blitCommandEncoder];
                in_encoder = 0;
                if (!staged_blit) {
                    error = "Could not stage CPU slices for a mixed guest image";
                    return nil;
                }
            }
            [staged_blit copyFromBuffer:upload sourceOffset:slice.offset sourceBytesPerRow:slice.row_bytes
                    sourceBytesPerImage:slice.image_bytes sourceSize:MTLSizeMake(slice.width, slice.height, 1)
                              toTexture:texture destinationSlice:slice.layer destinationLevel:slice.level
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            ++in_encoder;
        }
        [staged_blit endEncoding];
    }
    if (!sources.empty()) {
        id<MTLBlitCommandEncoder> blit = nil;
        constexpr MTLOrigin origin{0, 0, 0};
        std::vector<std::uint8_t> copied(sources.size(), 0);
        // Cache reinterpreted pixel-format views once per source texture instead of per slice.
        std::vector<std::pair<id<MTLTexture>, id<MTLTexture>>> fmt_views;
        const auto resolve_copy_source = [&](id<MTLTexture> src) -> id<MTLTexture> {
            if (src.pixelFormat == format) return src;
            if (IsUnorm8Color(src.pixelFormat) && IsUnorm8Color(format) &&
                (src.usage & MTLTextureUsagePixelFormatView)) {
                for (const auto& [orig, view] : fmt_views) {
                    if (orig == src) return view;
                }
                id<MTLTexture> view = [src newTextureViewWithPixelFormat:format];
                if (view) fmt_views.emplace_back(src, view);
                return view;
            }
            return src;
        };
        const auto is_supported_src_type = [](MTLTextureType t) noexcept {
            return t == MTLTextureType2D || t == MTLTextureType2DArray ||
                   t == MTLTextureTypeCube || t == MTLTextureTypeCubeArray;
        };
        const auto src_slice_count = [](id<MTLTexture> t) noexcept -> NSUInteger {
            const bool cube = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray;
            return t.arrayLength * (cube ? 6u : 1u);
        };
        NSUInteger blits_in_encoder = 0;
        const auto ensure_single_blit = [&]() -> bool {
            if (blit && blits_in_encoder >= kMaxBlitsPerEncoder) {
                [blit endEncoding];
                blit = nil;
                blits_in_encoder = 0;
            }
            if (!blit) {
                blit = [commands blitCommandEncoder];
                blits_in_encoder = 0;
                if (!blit) {
                    error = "Could not encode compute image mip copies";
                    return false;
                }
            }
            return true;
        };
        for (NSUInteger level = 0; level < image.mips.size(); ++level) {
            if (!(level_mask & (1u << level))) continue;
            const auto& mip = image.mips[level];
            const NSUInteger dst_mip_w = std::max<NSUInteger>(1u, texture.width >> level);
            const NSUInteger dst_mip_h = std::max<NSUInteger>(1u, texture.height >> level);
            for (NSUInteger layer = range.first; layer < range.first + range.count;) {
                const std::size_t idx = level * image.layers + layer;
                const auto& source = sources[idx];
                if (!source.texture || copied[idx]) {
                    ++layer;
                    continue;
                }
                id<MTLTexture> copy_source = resolve_copy_source(source.texture);
                const NSUInteger src_w = std::max<NSUInteger>(1u, source.texture.width >> source.level);
                const NSUInteger src_h = std::max<NSUInteger>(1u, source.texture.height >> source.level);
                if (!copy_source || copy_source.device != device || copy_source.pixelFormat != format ||
                    !is_supported_src_type(source.texture.textureType) ||
                    source.level >= source.texture.mipmapLevelCount ||
                    source.slice >= src_slice_count(source.texture) || mip.depth != 1 ||
                    mip.width > src_w || mip.height > src_h) {
                    if (blit) [blit endEncoding];
                    error = "Incompatible Metal source for compute image mip " + std::to_string(level) +
                            " slice " + std::to_string(layer);
                    return nil;
                }
                // Coalesce contiguous slice runs (and consecutive full mip levels) from the same
                // source texture into a compute copy or chunked Metal blit call.
                const bool full_mip = (mip.width == src_w && mip.height == src_h &&
                                       mip.width == dst_mip_w && mip.height == dst_mip_h);
                if (full_mip) {
                    NSUInteger slice_run = 1;
                    while (layer + slice_run < range.first + range.count) {
                        const std::size_t next_idx = level * image.layers + (layer + slice_run);
                        const auto& next = sources[next_idx];
                        if (copied[next_idx] || next.texture != source.texture ||
                            next.level != source.level || next.slice != source.slice + slice_run) {
                            break;
                        }
                        ++slice_run;
                    }
                    NSUInteger level_run = 1;
                    while (level + level_run < image.mips.size() &&
                           (level_mask & (1u << (level + level_run))) &&
                           source.level + level_run < source.texture.mipmapLevelCount) {
                        const NSUInteger nl = level + level_run;
                        const auto& nmip = image.mips[nl];
                        const NSUInteger nsw = std::max<NSUInteger>(1u, source.texture.width >> (source.level + level_run));
                        const NSUInteger nsh = std::max<NSUInteger>(1u, source.texture.height >> (source.level + level_run));
                        const NSUInteger ndw = std::max<NSUInteger>(1u, texture.width >> nl);
                        const NSUInteger ndh = std::max<NSUInteger>(1u, texture.height >> nl);
                        if (nmip.depth != 1 || nmip.width != nsw || nmip.height != nsh ||
                            nmip.width != ndw || nmip.height != ndh) {
                            break;
                        }
                        bool all_match = true;
                        for (NSUInteger s = 0; s < slice_run; ++s) {
                            const std::size_t nidx = nl * image.layers + (layer + s);
                            const auto& ns = sources[nidx];
                            if (copied[nidx] || ns.texture != source.texture ||
                                ns.level != source.level + level_run || ns.slice != source.slice + s) {
                                all_match = false;
                                break;
                            }
                        }
                        if (!all_match) break;
                        ++level_run;
                    }
                    if (slice_run > 1 || level_run > 1) {
                        bool done_via_compute = false;
                        if (CanComputeCopy2DArray(copy_source, texture, format, slice_run)) {
                            if (blit) {
                                [blit endEncoding];
                                blit = nil;
                                blits_in_encoder = 0;
                            }
                            done_via_compute = EncodeComputeCopy2DArray(
                                commands, copy_source, texture, format,
                                source.slice, source.level, layer, level, slice_run, level_run);
                        }
                        if (!done_via_compute &&
                            !EncodeChunkedTextureBlit(commands, blit, blits_in_encoder, copy_source,
                                                      source.slice, source.level, texture,
                                                      layer, level, slice_run, level_run, error)) {
                            if (blit) [blit endEncoding];
                            return nil;
                        }
                        for (NSUInteger lv = 0; lv < level_run; ++lv) {
                            for (NSUInteger s = 0; s < slice_run; ++s) {
                                copied[(level + lv) * image.layers + (layer + s)] = 1;
                            }
                        }
                        layer += slice_run;
                        continue;
                    }
                }
                if (!ensure_single_blit()) return nil;
                [blit copyFromTexture:copy_source sourceSlice:source.slice sourceLevel:source.level sourceOrigin:origin
                           sourceSize:MTLSizeMake(mip.width, mip.height, 1)
                            toTexture:texture destinationSlice:layer destinationLevel:level destinationOrigin:origin];
                ++blits_in_encoder;
                copied[idx] = 1;
                ++layer;
            }
        }
        if (blit) [blit endEncoding];
    }
    remaining_bytes -= charge;
    if (build_seed) {
        seed.texture = texture;
        const auto status = std::make_shared<std::atomic<MTLCommandBufferStatus>>(MTLCommandBufferStatusNotEnqueued);
        seed.status = status;
        [commands addCompletedHandler:^(id<MTLCommandBuffer> cb) {
            status->store(cb.status, std::memory_order_release);
        }];
        *cpu_template = std::move(seed);
    }
    if (need_post_swizzle_view) {
        id<MTLTexture> swizzled = [texture newTextureViewWithPixelFormat:format
                                                             textureType:descriptor.textureType
                                                                  levels:NSMakeRange(0, descriptor.mipmapLevelCount)
                                                                  slices:NSMakeRange(0, descriptor.arrayLength)
                                                                 swizzle:MetalTextureSwizzle(image.swizzle)];
        if (swizzled) return swizzled;
    }
    return texture;
}

} // namespace

id<MTLTexture> UploadGuestSampledTexture(id<MTLDevice> device, const GuestMemoryMap& memory,
                                       const MetalGuestTexture& image, std::size_t& remaining_bytes,
                                       std::string& error, MTLTextureUsage usage, std::uint32_t level_mask,
                                       bool exact_ownership, std::optional<MetalGuestTextureLayers> layers) {
    return UploadTexture(device, memory, image, remaining_bytes, error, usage, nil, {}, level_mask,
                         exact_ownership, {}, layers);
}

id<MTLTexture> NewUnmappedR16Binding(id<MTLCommandBuffer> commands, std::uint64_t base,
                                     NSUInteger width, NSUInteger height, NSUInteger pitch,
                                     bool write_only, std::size_t& remaining_bytes, std::string& error) {
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Unorm
                    width:width height:height mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    if (!write_only) {
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        return NewSparseR16Texture(commands, desc, base, pitch, {}, error);
    }
    desc.usage = MTLTextureUsageShaderWrite;
    const auto bytes = [commands.device heapTextureSizeAndAlignWithDescriptor:desc].size;
    if (!bytes || bytes > remaining_bytes) {
        error = "Nonresident R16 scratch exceeds the compute allocation budget";
        return nil;
    }
    auto texture = [commands.device newTextureWithDescriptor:desc];
    if (!texture) {
        error = "Could not allocate nonresident R16 storage scratch";
        return nil;
    }
    remaining_bytes -= bytes;
    return texture;
}

id<MTLTexture> NewSparseR16Texture(id<MTLCommandBuffer> commands, MTLTextureDescriptor* desc,
                                    std::uint64_t base, NSUInteger pitch, std::span<const GuestMemoryRange> ranges,
                                    std::string& error) {
    constexpr NSUInteger page_bytes = 65536;
    if (desc.usage & MTLTextureUsageShaderWrite) {
        error = "A sparse Metal heap cannot provide a writable R16 storage texture";
        return nil;
    }
    const auto device = commands.device;
    const auto tile = [device sparseTileSizeWithTextureType:desc.textureType pixelFormat:desc.pixelFormat
                                                sampleCount:1 sparsePageSize:MTLSparsePageSize64];
    if (tile.width != 256 || tile.height != 128 || tile.depth != 1 || !pitch || pitch % 256) {
        error = "Metal sparse tiles do not match the guest 256x128 D16 pages";
        return nil;
    }
    auto* heap_desc = [MTLHeapDescriptor new];
    heap_desc.type = MTLHeapTypeSparse;
    heap_desc.hazardTrackingMode = MTLHazardTrackingModeTracked;
    heap_desc.sparsePageSize = MTLSparsePageSize64;
    heap_desc.storageMode = MTLStorageModePrivate;
    NSUInteger bytes = 0;
    for (const auto& range : ranges) {
        if (((range.address - base) | range.size) % page_bytes) {
            error = "Guest sparse R16 has a partially mapped 64 KiB tile";
            return nil;
        }
        bytes += range.size;
    }
    heap_desc.size = std::max(page_bytes, bytes);
    auto heap = [device newHeapWithDescriptor:heap_desc];
    auto texture = [heap newTextureWithDescriptor:desc];
    auto encoder = [commands resourceStateCommandEncoder];
    if (!texture || !encoder) {
        [encoder endEncoding];
        error = "Could not allocate a Metal sparse R16 texture";
        return nil;
    }
    const auto columns = pitch / tile.width;
    const auto visible_cols = (desc.width + tile.width - 1) / tile.width;
    const auto visible_rows = (desc.height + tile.height - 1) / tile.height;
    for (const auto& range : ranges) {
        const auto first = (range.address - base) / page_bytes;
        const auto end = first + range.size / page_bytes;
        for (auto page = first; page < end;) {
            const auto x = page % columns;
            const auto count = std::min<std::uint64_t>(end - page, columns - x);
            if (x < visible_cols && page / columns < visible_rows) {
                [encoder updateTextureMapping:texture mode:MTLSparseTextureMappingModeMap
                    region:MTLRegionMake2D(x, page / columns, std::min<NSUInteger>(count, visible_cols - x), 1)
                    mipLevel:0 slice:0];
            }
            page += count;
        }
    }
    [encoder endEncoding];
    // The texture may outlive the frame that first mapped its sparse pages.
    static char sparse_heap_key;
    objc_setAssociatedObject(texture, &sparse_heap_key, heap, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return texture;
}

std::size_t MetalSampledTextureCache::FastSlotFor(const MetalGuestTexture& image) noexcept {
    // Guest allocations are page aligned. Mix the upper address bits before masking.
    const auto block = image.address >> 8;
    const auto hash = ((block ^ (block >> 13) ^ (block >> 26)) * 0x9e3779b97f4a7c15ull) ^
                      (static_cast<std::uint64_t>(image.format) << 1) ^
                      (static_cast<std::uint64_t>(image.guest_first_layer) << 7) ^
                      (image.mips.size() << 4);
    return hash & (kFastCacheSlots - 1);
}

bool MetalSampledTextureCache::PeekCompleteGraphics(
    id<MTLDevice> device, const GuestMemoryMap& memory, const MetalGuestTexture& image,
    __unsafe_unretained id<MTLTexture>& out, bool* out_write_watched) const {
    out = nil;
    if (out_write_watched) *out_write_watched = false;
    if (!device || write_log_owner_ != &memory || !image.address || image.mips.empty() ||
        !image.layers || image.sample_count != 1 || image.min_lod_fixed) return false;
    const Entry* entry_ptr = nullptr;
    if (const auto& fast = fast_cache_[FastSlotFor(image)]; fast.it && (*fast.it)->image == image) {
        entry_ptr = &*(*fast.it);
    } else {
        const auto found = index_.find(image);
        if (found == index_.end()) return false;
        entry_ptr = &*found->second;
    }
    const auto& entry = *entry_ptr;
    if (!entry.texture || entry.cached_device != device ||
        !(entry.write_watched || entry.validated_gfx_epoch == gfx_epoch_) ||
        !entry.index_ranges.empty() || entry.allow_sparse != IsSparsePrtLayout(image.layout)) return false;
    // A sparse CPU upload can have zero-filled holes. WatchedRanges records
    // the original mapped bytes, even if guest memory now maps every page.
    const auto& ranges = entry.WatchedRanges();
    const auto writes = memory.RendererWriteSequence();
    std::size_t n = 0;
    for (const auto& mip : image.mips) {
        const auto layer = image.GuestLayerBytes(mip);
        if (!layer || mip.guest_offset > UINT64_MAX - image.address) return false;
        const auto address = image.address + mip.guest_offset;
        if (layer > (UINT64_MAX - address) / image.layers) return false;
        const auto bytes = layer * image.layers;
        while (n != ranges.size() && address >= ranges[n].address &&
               address - ranges[n].address >= ranges[n].size) ++n;
        if (n == ranges.size() || address < ranges[n].address ||
            bytes > ranges[n].size - (address - ranges[n].address) ||
            (writes != write_log_cursor_ && memory.WrittenSince(write_log_cursor_, {address, bytes}))) return false;
    }
    if (memory.RendererWriteSequence() != writes) return false;
    out = entry.texture;
    if (out_write_watched) *out_write_watched = entry.write_watched;
    return true;
}

bool MetalSampledTextureCache::ResolveGraphicsSynced(
    const GraphicsTicket& ticket, __unsafe_unretained id<MTLTexture>& out) const noexcept {
    if (ticket.owner_ != this || ticket.generation_ != fast_cache_[ticket.slot_].generation) return false;
    const auto& entry = *ticket.entry_;
    if (!(entry.write_watched || entry.validated_gfx_epoch == gfx_epoch_) || !entry.texture) return false;
    entry.Reference();
    out = entry.texture;
    return true;
}

id<MTLTexture> MetalSampledTextureCache::ResolveGraphics(const GraphicsTicket& ticket,
                                                        const GuestMemoryMap& memory) {
    if (ticket.owner_ != this || ticket.generation_ != fast_cache_[ticket.slot_].generation) return nil;
    SyncRendererWrites(memory);
    if (ticket.generation_ != fast_cache_[ticket.slot_].generation) return nil;
    const auto& entry = *ticket.entry_;
    if (!(entry.write_watched || entry.validated_gfx_epoch == gfx_epoch_) || !entry.texture) return nil;
    entry.Reference();
    return entry.texture;
}

static std::size_t SampledTextureCacheMaxBytes() noexcept {
    static const std::size_t kMax = []() -> std::size_t {
        if (const char* env = std::getenv("ARMGT_TEX_CACHE_MB")) {
            const auto mb = std::strtoull(env, nullptr, 10);
            if (mb >= 256) return static_cast<std::size_t>(mb) << 20;
        }
        const std::uint64_t phys = NSProcessInfo.processInfo.physicalMemory;
        // Write-watched entries release their CPU snapshot bytes, so this budget covers mostly
        // GPU textures (~1280 MiB holds more textures than the old 2048 MiB CPU+GPU combined cap).
        return phys <= (24ull << 30) ? (std::size_t{1280} << 20) : (std::size_t{2048} << 20);
    }();
    return kMax;
}

MetalSampledTextureCache::MetalSampledTextureCache()
    : MetalSampledTextureCache(SampledTextureCacheMaxBytes()) {}

MetalSampledTextureCache::MetalSampledTextureCache(std::size_t max_bytes) : max_bytes_(max_bytes) {}

namespace {

// The shadow atlas can be read as D16 for depth compares, or as R16
// when a compute kernel performs its own per-tap residency checks.
bool IsSparseShadowSnapshot(const MetalGuestTexture& image) {
    if ((image.format != MetalGuestTextureFormat::Depth16 && image.format != MetalGuestTextureFormat::R16Unorm) ||
        image.layout != MetalGuestTextureLayout::Depth2DThinPrt256 ||
        image.type != MetalGuestTextureType::Texture2D || image.layers != 1 || image.guest_first_layer ||
        image.sample_count != 1 || image.mips.size() != 1 || !image.address || image.address % 65536) return false;
    const auto& mip = image.mips.front();
    return mip.width && mip.width <= 16384 && mip.width % 256 == 0 &&
           mip.height && mip.height <= 16384 && mip.height % 128 == 0 &&
           !mip.guest_offset && mip.depth == 1 && mip.pitch_blocks == mip.width &&
           mip.guest_slice_bytes == std::uint64_t{mip.width} * mip.height * sizeof(std::uint16_t);
}

id<MTLTexture> UploadSparseDepthSnapshot(id<MTLDevice> device, const MetalGuestTexture& image,
                                        std::span<const std::byte> snapshot,
                                        std::span<const GuestMemoryRange> resident,
                                        std::size_t& remaining, std::string& error) {
    const auto& mip = image.mips.front();
    if (resident.empty() || snapshot.size() != mip.guest_slice_bytes || snapshot.size() > remaining) return nil;
    @autoreleasepool {
        // A shared CPU snapshot can be consumed first by graphics or ACE.
        // Finish this one transfer independently of both queues, including
        // a graphics pass that may already be open. Never wait on that pass.
        id<MTLCommandQueue> queue = [device newCommandQueueWithMaxCommandBufferCount:1];
        id<MTLCommandBuffer> commands = [queue commandBuffer];
        if (!commands) return nil;
        auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth16Unorm
                          width:mip.width height:mip.height mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead;
        // Partial 64 KiB pages cannot be mapped as Metal sparse tiles.
        // The CPU snapshot already contains zeroes for all the holes.
        const bool tiled = std::ranges::all_of(resident, [](const auto& range) {
            return ((range.address | range.size) & 65535) == 0;
        });
        id<MTLTexture> texture = tiled && [device supportsFamily:MTLGPUFamilyApple6]
            ? NewSparseR16Texture(commands, desc, image.address, mip.pitch_blocks, resident, error)
            : [device newTextureWithDescriptor:desc];
        if (!texture) return nil;
        const auto charge = std::max<std::size_t>(snapshot.size(), texture.allocatedSize);
        if (charge > remaining) return nil;
        id<MTLBuffer> staging = [device newBufferWithLength:snapshot.size() options:MTLResourceStorageModeShared];
        if (!staging) return nil;
        auto layout = image;
        layout.format = MetalGuestTextureFormat::R16Unorm;
        if (!layout.Detile(layout.mips.front(), snapshot,
                           {static_cast<std::byte*>(staging.contents), snapshot.size()}, 0)) return nil;
        id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
        if (!blit) return nil;
        [blit copyFromBuffer:staging sourceOffset:0 sourceBytesPerRow:mip.width * sizeof(std::uint16_t)
             sourceBytesPerImage:snapshot.size() sourceSize:MTLSizeMake(mip.width, mip.height, 1)
             toTexture:texture destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) return nil;
        remaining -= charge;
        return texture;
    }
}

} // namespace

id<MTLTexture> MetalSampledTextureCache::Upload(id<MTLDevice> device, const GuestMemoryMap& memory,
                                               const MetalGuestTexture& image,
                                               std::size_t& remaining_bytes, std::string& error,
                                               std::span<const MetalGuestTextureLayers> sampled_layers,
                                               std::size_t* validated_bytes,
                                               bool for_compute,
                                               GraphicsTicket* ticket) {
    if (ticket) *ticket = {};
    const std::size_t max_bytes = max_bytes_;
    const bool shadow_snapshot = IsSparseShadowSnapshot(image);
    const bool depth_snapshot = shadow_snapshot && image.format == MetalGuestTextureFormat::Depth16;
    // Both views cover 98 MiB at 7168², 288 MiB at 12288². Bound the
    // extra room by both the 14-bit image shape and the shared cache budget.
    std::size_t max_snapshot = shadow_snapshot ? std::min<std::size_t>(max_bytes / 2, 512u << 20) : 64u << 20;
    // The 128px reflection atlas has ~69 MiB of logical data. Falling
    // through to the uncached path loses the PixelFormatView usage needed
    // for the cube array, so it cannot be sampled before its first GPU write.
    if (image.repack_11_11_10 && !image.guest_first_layer && MetalDirectCubeArraysEnabled() &&
        MetalDirectCubeBacking(image)) {
        if (const auto atlas = metal::FindDirectReflectionAtlas(image.mips.front().width,
                image.mips.size(), image.layers / 6))
            max_snapshot = std::max(max_snapshot, atlas->max_snapshot_bytes);
    }
    const auto slot_index = FastSlotFor(image);
    auto& fast_slot = fast_cache_[slot_index];
    const auto reuse = [&](const Entry& entry) {
        if (ticket) {
            ticket->owner_ = this;
            ticket->entry_ = &entry;
            ticket->slot_ = slot_index;
            ticket->generation_ = fast_slot.generation;
        }
        return entry.texture;
    };
    if (validated_bytes) *validated_bytes = 0;
    if (!pending_unprotects_.empty()) DrainPendingUnprotects();
    SyncRendererWrites(memory);
    const auto uncached = [&] {
        ++misses_;
        auto texture = UploadGuestSampledTexture(device, memory, image, remaining_bytes, error,
                                                 MTLTextureUsageShaderRead, ~0u, true);
        KeepForBatch(texture);
        return texture;
    };
    if (!image.address || image.mips.empty() || image.mips.size() > 32 || !image.layers ||
        image.layers > kMaxMetalGuestArrayLayers || static_cast<unsigned>(image.format) >= kFormats.size()) return uncached();

    const bool need_lru = entries_.size() >= 2048 || used_bytes_ >= (max_bytes * 3u) / 4u;
    List::iterator found{};
    bool found_entry = false;
    if (fast_slot.it && (**fast_slot.it).image == image) {
        found = *fast_slot.it;
        found_entry = true;
    } else if (const auto idx = index_.find(image); idx != index_.end()) {
        found = idx->second;
        found_entry = true;
        fast_slot.it = found;
    }
    if (found_entry) {
        const auto hit = [&]() {
            if (need_lru && found != entries_.begin()) entries_.splice(entries_.begin(), entries_, found);
            found->Reference();
            ++hits_;
            return reuse(*found);
        };
        const bool same_dev = (found->cached_device == device);
        if (same_dev && found->write_watched) {
            return hit();
        }
        if (same_dev && found->watch_armed && ack_seq_fn_ &&
            ack_seq_fn_() >= found->watch_pending_seq) {
            ++compares_;
            ++compare_stats_.watch_ack;
            const auto compared = found->MatchedBytes(memory, {});
            compare_stats_.bytes += compared;
            if (std::getenv("ARMGT_TRACE_LIVE_PERF") != nullptr &&
                (compared >= 262144 || (compared == 0 && found->bytes.size() >= 262144))) {
                static std::uint32_t s_ack_logs = 0;
                if (s_ack_logs < 16) {
                    ++s_ack_logs;
                    const char* origin_name =
                        found->watch_origin == Entry::WatchOrigin::Insert ? "insert" :
                        found->watch_origin == Entry::WatchOrigin::Rearm ? "rearm" :
                        found->watch_origin == Entry::WatchOrigin::SyncOverflow ? "sync_overflow" :
                        "sync_overlap";
                    std::fprintf(stderr,
                                 "[live-tex-ack] origin=%s addr=%#llx bytes=%zu matched=%zu sparse=%d packed=%d layers=%u mips=%zu\n",
                                 origin_name, static_cast<unsigned long long>(found->image.address),
                                 found->bytes.size(), compared, found->allow_sparse ? 1 : 0,
                                 found->has_packed_mips ? 1 : 0, found->image.layers,
                                 found->image.mips.size());
                }
            }
            if (compared) {
                found->write_watched = true;
                found->validated_epoch = epoch_;
                found->validated_gfx_epoch = gfx_epoch_;
                ReleaseSnapshotBytes(*found);
                if (validated_bytes) *validated_bytes = compared;
                return hit();
            }
            Erase(found);
        } else if (same_dev && found->ValidatedIn(for_compute ? epoch_ : gfx_epoch_, sampled_layers, for_compute)) {
            if (!found->watch_armed && protect_fn_ && RetryBlockedWatch(*found)) {
                found->watch_origin = Entry::WatchOrigin::Rearm;
                ArmWriteWatch(*found);
            }
            return hit();
        } else {
            ++compares_;
            if (found->watch_blocked) ++compare_stats_.blocked;
            else if (found->watch_armed) ++compare_stats_.pending;
            else ++compare_stats_.unarmed;
            const auto compared = same_dev ? found->MatchedBytes(memory, sampled_layers) : 0;
            compare_stats_.bytes += compared;
            if (compared) {
                found->MarkValidated(epoch_, sampled_layers, true);
                found->MarkValidated(gfx_epoch_, sampled_layers, false);
                if (!found->watch_armed && protect_fn_ && RetryBlockedWatch(*found)) {
                    found->watch_origin = Entry::WatchOrigin::Rearm;
                    ArmWriteWatch(*found);
                }
                if (validated_bytes) *validated_bytes = compared;
                return hit();
            }
            Erase(found);
        }
    }
    const bool sparse_prt = IsSparsePrtLayout(image.layout);
    const std::size_t min_lod_level =
        (image.min_lod_fixed != 0 && image.mips.size() > 1)
            ? std::min<std::size_t>(image.MinLodLevel(), image.mips.size() - 1)
            : 0u;
    const std::size_t first_level =
        ResolveSampledFirstMipLevel(memory, image, MTLTextureUsageShaderRead, {}, true);
    if (first_level > min_lod_level && !sparse_prt) return uncached();
    std::vector<GuestRange> ranges;
    std::size_t size = 0;
    for (std::size_t lv = first_level; lv < image.mips.size(); ++lv) {
        const auto& mip = image.mips[lv];
        const auto layer_bytes = image.GuestLayerBytes(mip);
        if (!layer_bytes || layer_bytes > (max_snapshot - size) / image.layers ||
            mip.guest_offset > UINT64_MAX - image.address) return uncached();
        const auto count = static_cast<std::size_t>(layer_bytes * image.layers);
        const auto address = image.address + mip.guest_offset;
        if (count > UINT64_MAX - address) return uncached();
        if (!ranges.empty() && ranges.back().address + ranges.back().size == address)
            ranges.back().size += count;
        else
            ranges.push_back({address, count});
        size += count;
    }
    if (size > remaining_bytes) return uncached();
    if (depth_snapshot && (size > max_bytes / 2 || memory.MappedRanges(image.address, size).empty())) return nil;
    const std::uint64_t ack_before_read = ack_seq_fn_ ? ack_seq_fn_() : 0;
    std::vector<std::byte> bytes(size);
    std::vector<GuestRange> watch_ranges;
    std::vector<GuestMemoryRange> resident;
    std::size_t offset = 0;
    if (sparse_prt) {
        for (const auto& range : ranges) {
            resident.clear();
            if (!memory.ReadSparseCpuBuffer(range.address,
                                            std::span<std::byte>(bytes.data() + offset, range.size),
                                            resident)) {
                return uncached();
            }
            for (const auto& r : resident) {
                if (!r.size) continue;
                if (!watch_ranges.empty() &&
                    watch_ranges.back().address + watch_ranges.back().size == r.address) {
                    watch_ranges.back().size += static_cast<std::size_t>(r.size);
                } else {
                    watch_ranges.push_back({r.address, static_cast<std::size_t>(r.size)});
                }
            }
            offset += range.size;
        }
    } else {
        for (const auto& range : ranges) {
            bool gpu_written = false;
            if (!memory.IsValidMapping(range.address, range.size) ||
                !memory.ReadSubresource(range.address, bytes.data() + offset, range.size, &gpu_written) ||
                gpu_written) return uncached();
            offset += range.size;
        }
    }
    ++misses_;
    // Both queues share a completed CPU snapshot. Color can use shared
    // storage. Depth needs a private texture and a separate upload queue.
    auto texture = depth_snapshot
        ? UploadSparseDepthSnapshot(device, image, bytes, resident, remaining_bytes, error)
        : UploadTexture(device, memory, image, remaining_bytes, error,
                        MTLTextureUsageShaderRead, nil, {}, ~0u, true, bytes, std::nullopt,
                        first_level);
    // A sparse texture's allocatedSize excludes its resident tile heap.
    const auto texture_bytes = texture.allocatedSize + (depth_snapshot ? texture.heap.size : 0);
    if (!texture || bytes.size() > max_bytes || texture_bytes > max_bytes - bytes.size()) {
        KeepForBatch(texture);
        return texture;
    }
    if (sparse_prt && !depth_snapshot) {
        // A cached snapshot bypasses the sparse mip probe in UploadTexture.
        // Count real resident byte ranges before moving them into the entry.
        if (image.layout != MetalGuestTextureLayout::ThinPrt ||
            image.type != MetalGuestTextureType::Texture2D || image.layers != 1 ||
            (image.format != MetalGuestTextureFormat::Bc7Unorm &&
             image.format != MetalGuestTextureFormat::Bc7Srgb)) {
            ++prt_color_stats_.other;
        } else if (first_level || image.min_lod_fixed || image.mips.front().guest_offset) {
            ++prt_color_stats_.trimmed;
        } else if (ranges.size() == 1 && watch_ranges.size() == 1 &&
                   watch_ranges.front().address == image.address &&
                   watch_ranges.front().size == image.GuestReadBytes()) {
            ++prt_color_stats_.full;
        } else {
            ++prt_color_stats_.holes;
        }
    }
    const auto charge = bytes.size() + texture_bytes;
    Entry entry{image, std::move(ranges), std::move(bytes), texture, charge,
                first_level == 0 && !sparse_prt, sparse_prt};
    if (sparse_prt) {
        entry.watch_ranges = std::move(watch_ranges);
        if (first_level > min_lod_level) {
            // Also index unmapped leading mip virtual addresses so mapping a higher-res
            // PRT mip page immediately invalidates this lower-mip cached texture.
            std::vector<GuestRange> idx_ranges;
            for (std::size_t lv = min_lod_level; lv < image.mips.size(); ++lv) {
                const auto& mip = image.mips[lv];
                const auto layer_bytes = image.GuestLayerBytes(mip);
                if (!layer_bytes || mip.guest_offset > UINT64_MAX - image.address) continue;
                const auto count = static_cast<std::size_t>(layer_bytes * image.layers);
                const auto addr = image.address + mip.guest_offset;
                if (count > UINT64_MAX - addr) continue;
                if (!idx_ranges.empty() && idx_ranges.back().address + idx_ranges.back().size == addr) {
                    idx_ranges.back().size += count;
                } else {
                    idx_ranges.push_back({addr, count});
                }
            }
            entry.index_ranges = std::move(idx_ranges);
        }
    }
    return reuse(Insert(std::move(entry), ack_before_read));
}

namespace {

bool IsPackedMipSnapshot(const MetalGuestTexture& image, std::uint64_t address, std::size_t size) {
    if (image.type != MetalGuestTextureType::Texture2DArray || !image.layers ||
        size > UINT64_MAX - address) return false;
    auto remaining = size;
    for (const auto& mip : image.mips) {
        const auto stride = image.GuestLayerBytes(mip);
        if (!stride || stride > remaining / image.layers || mip.guest_offset > UINT64_MAX - image.address ||
            image.address + mip.guest_offset != address + (size - remaining)) return false;
        remaining -= stride * image.layers;
    }
    return remaining == 0;
}

bool ValidSampledLayers(const MetalGuestTexture& image, std::span<const MetalGuestTextureLayers> layers) {
    if (image.type != MetalGuestTextureType::Texture2DArray || layers.empty()) return false;
    std::uint32_t end = 0;
    for (const auto& layer : layers) {
        if (!layer.count || layer.first < end || layer.first >= image.layers ||
            layer.count > image.layers - layer.first) return false;
        end = layer.first + layer.count;
    }
    return true;
}

} // namespace

void MetalSampledTextureCache::Put(const MetalGuestTexture& image, std::uint64_t address,
                                   std::vector<std::byte> bytes, id<MTLTexture> texture) {
    const std::size_t max_bytes = max_bytes_;
    if (!texture || bytes.empty() || bytes.size() > max_bytes) return;
    id<MTLTexture> backing = texture;
    while (backing.parentTexture) backing = backing.parentTexture;
    if (backing.allocatedSize > max_bytes - bytes.size()) return;
    if (const auto idx = index_.find(image); idx != index_.end()) Erase(idx->second);
    const auto charge = bytes.size() + backing.allocatedSize;
    const bool packed_mips = IsPackedMipSnapshot(image, address, bytes.size());
    Insert({image, {{address, bytes.size()}}, std::move(bytes), texture, charge, packed_mips});
}

namespace {

constexpr unsigned kTextureBlockShift = 18;

std::uint64_t LastTextureBlock(std::uint64_t address, std::uint64_t size) {
    return (address + std::min(size - 1, UINT64_MAX - address)) >> kTextureBlockShift;
}

// Mips can share a block even when unused guest layers separate their bytes.
template<typename Ranges, typename Visit>
void VisitTextureBlocks(const Ranges& ranges, Visit visit) {
    std::uint64_t next = 0;
    for (const auto& range : ranges) {
        const auto last = LastTextureBlock(range.address, range.size);
        for (auto block = std::max(next, range.address >> kTextureBlockShift); block <= last; ++block)
            visit(block);
        next = last + 1;
    }
}

struct SnapshotHashState {
    explicit SnapshotHashState(std::size_t contiguous_bytes) noexcept {
#ifdef ARMGT_HAS_XXHASH
        single_size = contiguous_bytes;
        XXH3_INITSTATE(&state);
        XXH3_128bits_reset(&state);
#else
        (void)contiguous_bytes;
#endif
    }

#ifdef ARMGT_HAS_XXHASH
    // This digest only lives between upload and write-watch acknowledgement.
    // Preserve the full 128 bits and hash the same stream across mip boundaries.
    XXH3_state_t state;
    std::size_t single_size;
    std::optional<XXH128_hash_t> single;

    void Update(const std::byte* data, std::size_t len) noexcept {
        if (single_size && len == single_size) {
            single = XXH3_128bits(data, len);
            return;
        }
        single_size = 0;
        XXH3_128bits_update(&state, data, len);
    }

    std::pair<std::uint64_t, std::uint64_t> Digest() const noexcept {
        const auto hash = single ? *single : XXH3_128bits_digest(&state);
        return {hash.low64, hash.high64};
    }
#else
    std::uint64_t lo = 0xcbf29ce484222325ull;
    std::uint64_t hi = 0x9e3779b97f4a7c15ull;

    void Update(const std::byte* data, std::size_t len) noexcept {
        std::size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            std::uint64_t w = 0;
            std::memcpy(&w, data + i, 8);
            lo = (lo ^ w) * 0x100000001b3ull;
            hi = (hi ^ (w + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
            hi ^= hi >> 27;
        }
        if (i < len) {
            std::uint64_t tail = 0;
            std::memcpy(&tail, data + i, len - i);
            tail ^= static_cast<std::uint64_t>(len - i) << 56;
            lo = (lo ^ tail) * 0x100000001b3ull;
            hi = (hi ^ (tail + 0x9e3779b97f4a7c15ull)) * 0xbf58476d1ce4e5b9ull;
            hi ^= hi >> 27;
        }
    }

    std::pair<std::uint64_t, std::uint64_t> Digest() const noexcept { return {lo, hi}; }
#endif

    void UpdateZeros(std::size_t len) noexcept {
        static constexpr std::array<std::byte, 4096> zeros{};
        while (len > 0) {
            const std::size_t chunk = std::min(len, zeros.size());
            Update(zeros.data(), chunk);
            len -= chunk;
        }
    }
};

} // namespace

bool MetalSampledTextureCache::Entry::MatchesRange(const GuestMemoryMap& memory, std::uint64_t address,
                                                   std::size_t size, std::size_t offset) const {
    if (bytes_released) return false;
    const auto stored = std::span<const std::byte>(bytes).subspan(std::min(offset, bytes.size()));
    const auto part = stored.first(std::min(size, stored.size()));
    return memory.MatchesCpuSnapshot(address, part, true, size - part.size(), allow_sparse);
}

std::size_t MetalSampledTextureCache::Entry::MatchedBytes(const GuestMemoryMap& memory,
                                                          std::span<const MetalGuestTextureLayers> sampled_layers) const {
    if (bytes_released) {
        SnapshotHashState h{ranges.size() == 1 ? ranges.front().size : 0};
        std::size_t total = 0;
        static thread_local std::vector<std::byte> scratch;
        for (const auto& range : ranges) {
            if (!range.size) continue;
            // Read directly from the short-lived view. Sparse or split ranges
            // retain the same whole-range hashing and hole semantics.
            if (memory.VisitCpuSubresource(range.address, range.size,
                    [](void* ctx, std::span<const std::byte> bytes) noexcept {
                        static_cast<SnapshotHashState*>(ctx)->Update(bytes.data(), bytes.size());
                    }, &h)) {
                total += range.size;
                continue;
            }
            if (allow_sparse) {
                std::vector<GuestMemoryRange> resident;
                // Verify a large PRT without leaving a map-sized allocation
                // on the render thread after the write watch is armed.
                constexpr std::size_t chunk = 1u << 20;
                scratch.resize(std::min(range.size, chunk));
                for (std::size_t start = 0; start < range.size; start += chunk) {
                    const auto n = std::min(range.size - start, chunk);
                    if (!memory.ReadSparseCpuBuffer(range.address + start, {scratch.data(), n}, resident)) return 0;
                    h.Update(scratch.data(), n);
                }
            } else {
                scratch.resize(range.size);
                bool gpu_written = false;
                if (!memory.IsValidMapping(range.address, range.size) ||
                    !memory.ReadSubresource(range.address, scratch.data(), range.size, &gpu_written) ||
                    gpu_written) {
                    return 0;
                }
                h.Update(scratch.data(), range.size);
            }
            total += range.size;
        }
        const auto [lo, hi] = h.Digest();
        return (lo == snapshot_hash_lo && hi == snapshot_hash_hi) ? total : 0;
    }
    std::size_t offset = 0;
    if (has_packed_mips && ValidSampledLayers(image, sampled_layers)) {
        std::size_t compared = 0;
        for (const auto& mip : image.mips) {
            const auto stride = image.GuestLayerBytes(mip);
            const auto address = image.address + mip.guest_offset;
            for (const auto& layer : sampled_layers) {
                const auto start = stride * layer.first;
                const auto size = stride * layer.count;
                if (!MatchesRange(memory, address + start, size, offset + start)) return 0;
                compared += size;
            }
            offset += stride * image.layers;
        }
        return compared;
    }
    for (const auto& range : ranges) {
        if (!MatchesRange(memory, range.address, range.size, offset)) return 0;
        offset += range.size;
    }
    return offset;
}

bool MetalSampledTextureCache::Entry::ValidatedIn(std::uint64_t epoch,
                                                  std::span<const MetalGuestTextureLayers> sampled_layers,
                                                  bool for_compute) const {
    const auto full_ep = for_compute ? validated_epoch : validated_gfx_epoch;
    if (full_ep == epoch) return true;
    const auto lay_ep = for_compute ? layers_epoch : gfx_layers_epoch;
    const auto& vlayers = for_compute ? validated_layers : validated_gfx_layers;
    if (lay_ep != epoch || !has_packed_mips || !ValidSampledLayers(image, sampled_layers)) return false;
    return std::ranges::all_of(sampled_layers, [&](const auto& layer) {
        return std::ranges::any_of(vlayers, [&](const auto& valid) {
            return valid.first <= layer.first && layer.count <= valid.count &&
                   layer.first - valid.first <= valid.count - layer.count;
        });
    });
}

void MetalSampledTextureCache::Entry::MarkValidated(std::uint64_t epoch,
                                                    std::span<const MetalGuestTextureLayers> sampled_layers,
                                                    bool for_compute) {
    auto& full_ep = for_compute ? validated_epoch : validated_gfx_epoch;
    auto& lay_ep = for_compute ? layers_epoch : gfx_layers_epoch;
    auto& vlayers = for_compute ? validated_layers : validated_gfx_layers;
    if (!has_packed_mips || !ValidSampledLayers(image, sampled_layers)) {
        full_ep = epoch;
        return;
    }
    if (lay_ep != epoch) {
        vlayers.clear();
        lay_ep = epoch;
    }
    constexpr std::size_t kMaxValidatedRanges = 32;
    std::vector<MetalGuestTextureLayers> merged;
    merged.reserve(vlayers.size() + sampled_layers.size());
    std::ranges::merge(vlayers, sampled_layers, std::back_inserter(merged),
                       [](const auto& a, const auto& b) { return a.first < b.first; });
    vlayers.clear();
    for (const auto& layer : merged) {
        if (!vlayers.empty() &&
            layer.first <= vlayers.back().first + vlayers.back().count) {
            auto& back = vlayers.back();
            back.count = std::max(back.first + back.count, layer.first + layer.count) - back.first;
        } else {
            vlayers.push_back(layer);
        }
    }
    if (vlayers.size() > kMaxValidatedRanges) vlayers.clear();
    if (vlayers.size() == 1 && vlayers.front().first == 0 &&
        vlayers.front().count == image.layers) full_ep = epoch;
}

MetalSampledTextureCache::Entry& MetalSampledTextureCache::Insert(Entry entry,
                                                                  std::uint64_t ack_before_read) {
    constexpr std::size_t max_entries = 16384;
    const std::size_t max_bytes = max_bytes_;
    // Large array textures can have hundreds of zero-filled layers after the last used layer.
    // Bound the cost of copying the retained prefix by the storage released.
    static constexpr std::array<std::byte, kPs4PageSize> zero_page{};
    const auto packed_size = entry.bytes.size();
    auto prefix = packed_size;
    while (prefix >= zero_page.size() &&
           std::memcmp(entry.bytes.data() + prefix - zero_page.size(), zero_page.data(), zero_page.size()) == 0) {
        prefix -= zero_page.size();
    }
    if (prefix <= packed_size / 2) {
        std::vector<std::byte>(entry.bytes.begin(), entry.bytes.begin() + prefix).swap(entry.bytes);
        entry.charge -= packed_size - prefix;
    }
    // A fresh snapshot or renderer-produced image matches guest memory in the current epoch.
    entry.validated_epoch = epoch_;
    entry.validated_gfx_epoch = gfx_epoch_;
    entry.watch_origin = Entry::WatchOrigin::Insert;
    entry.cached_device = entry.texture ? entry.texture.device : nil;
    const auto it = entries_.insert(entries_.begin(), std::move(entry));
    index_.emplace(it->image, it);
    VisitTextureBlocks(it->IndexedRanges(), [&](auto block) { address_blocks_[block].push_back(it); });
    used_bytes_ += it->charge;
    ArmWriteWatch(*it, ack_before_read);
    // An armed watch still needs its first comparison after acknowledgement.
    // Keep both hashes for that comparison until the watch takes effect.
    if (it->write_watched || (it->watch_armed && GuestMemoryMap::PreferTransientRead(it->bytes.size()))) {
        ReleaseSnapshotBytes(*it);
    }
    // The upload scratch buffer already existed on entry. Budget only the bytes
    // retained after arming the watch, including a snapshot if arming failed.
    // Both insertion paths check that the new entry fits by itself.
    while (entries_.size() > max_entries || used_bytes_ > max_bytes) {
        auto candidate = std::prev(entries_.end());
        // Age on each pass. Even a fully referenced list yields a victim
        // after at most four rotations. Keep the new entry first and preserve
        // all existing tickets and iterators when moving the candidate.
        if (candidate->references) {
            --candidate->references;
            entries_.splice(std::next(it), entries_, candidate);
        } else {
            Erase(candidate);
        }
    }
    return *it;
}

void MetalSampledTextureCache::ReleaseSnapshotBytes(Entry& entry) noexcept {
    if (entry.bytes_released) return;
    SnapshotHashState h{entry.ranges.size() == 1 ? entry.ranges.front().size : 0};
    std::size_t offset = 0;
    for (const auto& range : entry.ranges) {
        if (!range.size) continue;
        const auto avail = offset < entry.bytes.size() ? std::min(range.size, entry.bytes.size() - offset) : 0u;
        if (avail > 0) h.Update(entry.bytes.data() + offset, avail);
        if (avail < range.size) h.UpdateZeros(range.size - avail);
        offset += range.size;
    }
    const auto [lo, hi] = h.Digest();
    entry.snapshot_hash_lo = lo;
    entry.snapshot_hash_hi = hi;
    const auto freed = entry.bytes.size();
    std::vector<std::byte>().swap(entry.bytes);
    entry.bytes_released = true;
    if (freed > 0) {
        entry.charge -= std::min(entry.charge, freed);
        used_bytes_ -= std::min(used_bytes_, freed);
    }
}

void MetalSampledTextureCache::Erase(List::iterator entry) {
    // Tickets can still name this entry even when a colliding lookup replaced the iterator.
    if (on_entry_invalidate_ && entry->texture) {
        on_entry_invalidate_((__bridge const void*)entry->texture);
    }
    fast_cache_[FastSlotFor(entry->image)].Invalidate();
    KeepForBatch(entry->texture);
    DisarmWriteWatch(*entry);
    VisitTextureBlocks(entry->IndexedRanges(), [&](auto block) {
        auto it = address_blocks_.find(block);
        std::erase(it->second, entry);
        if (it->second.empty()) address_blocks_.erase(it);
    });
    used_bytes_ -= entry->charge;
    index_.erase(entry->image);
    entries_.erase(entry);
    ++state_gen_;
}

void MetalSampledTextureCache::SetWriteWatch(ProtectFn protect, AckSeqFn ack_seq) {
    protect_fn_ = std::move(protect);
    ack_seq_fn_ = std::move(ack_seq);
}

void MetalSampledTextureCache::DrainPendingUnprotects() {
    if (!protect_fn_ || pending_unprotects_.empty()) return;
    std::vector<GuestRange> remaining;
    for (const auto& range : pending_unprotects_) {
        if (protect_fn_(range.address, range.size, 3u) == 0) {
            remaining.push_back(range);
        }
    }
    pending_unprotects_ = std::move(remaining);
}

bool MetalSampledTextureCache::RetryBlockedWatch(Entry& entry) const {
    if (!entry.watch_blocked) return true;
    if (entry.watch_retry_at == std::chrono::steady_clock::time_point::max()) return false;
    if (std::chrono::steady_clock::now() < entry.watch_retry_at) return false;
    entry.watch_blocked = false;
    return true;
}

bool MetalSampledTextureCache::PageNoisy(std::uint64_t page, std::chrono::steady_clock::time_point now,
                                         std::chrono::steady_clock::time_point* quiet_after) const {
    static_assert(NoisyPage::Cooldown(1) == std::chrono::milliseconds(250));
    static_assert(NoisyPage::Cooldown(4) == std::chrono::seconds(2));
    static_assert(NoisyPage::Cooldown(UINT32_MAX) == std::chrono::minutes(1));
    const auto it = noisy_pages_.find(page);
    if (it == noisy_pages_.end()) return false;
    const auto quiet = it->second.QuietAfter();
    if (now >= quiet) return false;
    if (quiet_after) *quiet_after = quiet;
    return true;
}

void MetalSampledTextureCache::ArmWriteWatch(Entry& entry, std::uint64_t ack_before_read) {
    const auto& watch_ranges = entry.WatchedRanges();
    if (!protect_fn_ || !ack_seq_fn_ || entry.watch_armed || watch_ranges.empty()) return;
    const auto now = std::chrono::steady_clock::now();
    std::size_t total_bytes = 0;
    std::vector<std::uint64_t> pages;
    for (const auto& range : watch_ranges) {
        if (!range.size) continue;
        total_bytes += range.size;
        const std::uint64_t first = range.address & ~kPs4PageMask;
        const std::uint64_t last = (range.address + range.size - 1) & ~kPs4PageMask;
        for (std::uint64_t p = first; p <= last; p += kPs4PageSize) {
            if (std::chrono::steady_clock::time_point quiet; PageNoisy(p, now, &quiet)) {
                entry.watch_blocked = true;
                entry.watch_retry_at = quiet;
                return;
            }
            pages.push_back(p);
            if (p == last) break;
        }
    }
    if (total_bytes == 0 || pages.empty()) {
        entry.watch_blocked = true;
        entry.watch_retry_at = std::chrono::steady_clock::time_point::max();
        return;
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    struct ProtectedRun {
        std::uint64_t address;
        std::size_t size;
        std::uint64_t seq;
    };
    std::vector<ProtectedRun> newly_protected;
    std::uint64_t max_page_seq = 0;
    std::size_t i = 0;
    while (i < pages.size()) {
        if (const auto it = watched_pages_.find(pages[i]); it != watched_pages_.end()) {
            max_page_seq = std::max(max_page_seq, it->second.protect_seq);
            ++i;
            continue;
        }
        const std::uint64_t run_start = pages[i];
        std::uint64_t run_end = run_start + kPs4PageSize;
        ++i;
        while (i < pages.size() && pages[i] == run_end && !watched_pages_.contains(pages[i])) {
            run_end += kPs4PageSize;
            ++i;
        }
        const std::uint64_t seq = protect_fn_(run_start, run_end - run_start, 1u);
        if (seq == 0) {
            for (const auto& emitted : newly_protected) {
                if (protect_fn_(emitted.address, emitted.size, 3u) == 0) {
                    pending_unprotects_.push_back({emitted.address, emitted.size});
                }
            }
            return;
        }
        newly_protected.push_back({run_start, static_cast<std::size_t>(run_end - run_start), seq});
        latest_protect_seq_ = std::max(latest_protect_seq_, seq);
        max_page_seq = std::max(max_page_seq, seq);
    }
    for (const auto& run : newly_protected) {
        const std::uint64_t run_last = run.address + run.size - kPs4PageSize;
        for (std::uint64_t p = run.address;; p += kPs4PageSize) {
            watched_pages_[p].protect_seq = run.seq;
            if (p == run_last) break;
        }
    }
    for (const std::uint64_t p : pages) {
        ++watched_pages_[p].refs;
    }
    entry.watch_armed = true;
    entry.watch_pending_seq = max_page_seq;
    // If every page was already read-only and acknowledged BEFORE Upload() read guest memory,
    // no guest CPU write could have raced with our snapshot, so skip the redundant watch_ack memcmp.
    entry.write_watched =
        newly_protected.empty() && ack_before_read > 0 && max_page_seq > 0 && ack_before_read >= max_page_seq;
}

void MetalSampledTextureCache::DisarmWriteWatch(Entry& entry) {
    if (!entry.watch_armed) return;
    entry.watch_armed = false;
    entry.write_watched = false;
    ++state_gen_;
    if (on_entry_invalidate_ && entry.texture) {
        on_entry_invalidate_((__bridge const void*)entry.texture);
    }
    std::vector<std::uint64_t> pages;
    for (const auto& range : entry.WatchedRanges()) {
        if (!range.size) continue;
        const std::uint64_t first = range.address & ~kPs4PageMask;
        const std::uint64_t last = (range.address + range.size - 1) & ~kPs4PageMask;
        for (std::uint64_t p = first; p <= last; p += kPs4PageSize) {
            pages.push_back(p);
            if (p == last) break;
        }
    }
    std::sort(pages.begin(), pages.end());
    pages.erase(std::unique(pages.begin(), pages.end()), pages.end());

    std::vector<std::uint64_t> to_unprotect;
    for (const std::uint64_t p : pages) {
        auto it = watched_pages_.find(p);
        if (it == watched_pages_.end()) continue;
        if (it->second.refs <= 1) {
            watched_pages_.erase(it);
            to_unprotect.push_back(p); // In watched_pages_ means protected by us (faults erase it).
        } else {
            --it->second.refs;
        }
    }
    if (!protect_fn_ || to_unprotect.empty()) return;
    std::size_t i = 0;
    while (i < to_unprotect.size()) {
        const std::uint64_t run_start = to_unprotect[i];
        std::uint64_t run_end = run_start + kPs4PageSize;
        ++i;
        while (i < to_unprotect.size() && to_unprotect[i] == run_end) {
            run_end += kPs4PageSize;
            ++i;
        }
        if (protect_fn_(run_start, run_end - run_start, 3u) == 0) {
            pending_unprotects_.push_back({run_start, static_cast<std::size_t>(run_end - run_start)});
        }
    }
}

void MetalSampledTextureCache::OnGuestCpuWrite(std::uint64_t address, std::uint64_t size) {
    if (!size) return;
    const std::uint64_t first = address & ~kPs4PageMask;
    const std::uint64_t last = (address + size - 1) & ~kPs4PageMask;
    const auto now = std::chrono::steady_clock::now();
    for (std::uint64_t p = first; p <= last; p += kPs4PageSize) {
        auto& noisy = noisy_pages_[p];
        noisy.last_write = now;
        ++noisy.faults;
        watched_pages_.erase(p);
        if (p == last) break;
    }
    // The fault unprotected the written page. Leaving the entry armed let the next validation
    // re-mark it write_watched with no protection behind it, so later writes went unseen.
    // Disarm fully (releasing its other pages); it re-arms after the page's cooldown.
    VisitOverlapping(first, (last - first) + kPs4PageSize, [&](List::iterator entry) {
        DisarmWriteWatch(*entry);
    });
}

void MetalSampledTextureCache::OnMemoryMappingChanged(std::uint64_t address, std::uint64_t size) {
    if (!size) return;
    const std::uint64_t first = address & ~kPs4PageMask;
    const std::uint64_t last = (address + size - 1) & ~kPs4PageMask;
    const std::uint64_t page_count = (last - first) / kPs4PageSize + 1u;
    if (!noisy_pages_.empty()) {
        if (page_count <= noisy_pages_.size() / 4u + 16u) {
            for (std::uint64_t p = first;; p += kPs4PageSize) {
                noisy_pages_.erase(p);
                if (p == last) break;
            }
        } else {
            std::erase_if(noisy_pages_, [&](const auto& kv) { return kv.first >= first && kv.first <= last; });
        }
    }
    if (!watched_pages_.empty()) {
        if (page_count <= watched_pages_.size() / 4u + 16u) {
            for (std::uint64_t p = first;; p += kPs4PageSize) {
                watched_pages_.erase(p);
                if (p == last) break;
            }
        } else {
            watched_pages_.erase_range(first, last);
        }
    }
    VisitOverlapping(first, (last - first) + kPs4PageSize, [&](List::iterator entry) {
        entry->watch_armed = false;
        entry->write_watched = false;
        entry->watch_blocked = false;
        ++state_gen_;
        if (on_entry_invalidate_ && entry->texture) {
            on_entry_invalidate_((__bridge const void*)entry->texture);
        }
    });
}

template<typename Visit>
void MetalSampledTextureCache::VisitOverlapping(std::uint64_t address, std::uint64_t size, Visit visit) {
    if (!size || entries_.empty()) return;
    const auto first = address >> kTextureBlockShift;
    const auto last = LastTextureBlock(address, size);
    std::vector<List::iterator> affected;
    for (auto it = address_blocks_.lower_bound(first); it != address_blocks_.end() && it->first <= last; ++it) {
        for (const auto entry : it->second) {
            for (const auto& range : entry->IndexedRanges()) {
                const bool overlaps = address < range.address ? range.address - address < size :
                                                               address - range.address < range.size;
                if (!overlaps) continue;
                // Report each entry once, from the block holding its first overlapping byte.
                if (it->first == (std::max(address, range.address) >> kTextureBlockShift))
                    affected.push_back(entry);
                break;
            }
        }
    }
    for (const auto entry : affected) visit(entry);
}

void MetalSampledTextureCache::Invalidate(std::uint64_t address, std::uint64_t size) {
    VisitOverlapping(address, size, [&](List::iterator entry) { Erase(entry); });
}

void MetalSampledTextureCache::SyncRendererWrites(const GuestMemoryMap& memory) {
    if (write_log_owner_ != &memory) {
        if (write_log_owner_) Clear();
        write_log_owner_ = &memory;
        write_log_cursor_ = memory.RendererWriteSequence();
        AdvanceEpoch();
        return;
    }
    if (write_log_cursor_ == memory.RendererWriteSequence()) return;
    if (!memory.RendererWritesSince(write_log_cursor_, write_log_scratch_)) {
        if (std::getenv("ARMGT_TRACE_LIVE_PERF") != nullptr) {
            static std::uint32_t s_overflow_logs = 0;
            if (s_overflow_logs < 8) {
                ++s_overflow_logs;
                std::fprintf(stderr, "[live-tex-ack] write_log_overflow entries=%zu\n", entries_.size());
            }
        }
        // Guest page protection cannot observe writes through the renderer's mapping.
        for (auto& entry : entries_) {
            entry.write_watched = false;
            entry.watch_origin = Entry::WatchOrigin::SyncOverflow;
        }
        ++state_gen_;
        ++bulk_clear_gen_;
        AdvanceEpoch();
        return;
    }
    // A logged write only drops the epoch proof. The next use compares bytes as before, so
    // writes outside the sampled layers keep the entry.
    for (const auto& range : write_log_scratch_) {
        VisitOverlapping(range.address, range.size, [&](List::iterator entry) {
            entry->validated_epoch = 0;
            entry->validated_gfx_epoch = 0;
            entry->layers_epoch = 0;
            entry->validated_layers.clear();
            entry->gfx_layers_epoch = 0;
            entry->validated_gfx_layers.clear();
            entry->write_watched = false;
            entry->watch_origin = Entry::WatchOrigin::SyncOverlap;
            ++state_gen_;
            if (on_entry_invalidate_ && entry->texture) {
                on_entry_invalidate_((__bridge const void*)entry->texture);
            }
        });
    }
}

void MetalSampledTextureCache::Clear() {
    for (auto& slot : fast_cache_) slot.Invalidate();
    if (protect_fn_ && !watched_pages_.empty()) {
        std::vector<std::uint64_t> pages;
        pages.reserve(watched_pages_.size());
        for (const auto& [p, wp] : watched_pages_) {
            (void)wp;
            pages.push_back(p);
        }
        std::sort(pages.begin(), pages.end());
        std::size_t i = 0;
        while (i < pages.size()) {
            const std::uint64_t run_start = pages[i];
            std::uint64_t run_end = run_start + kPs4PageSize;
            ++i;
            while (i < pages.size() && pages[i] == run_end) {
                run_end += kPs4PageSize;
                ++i;
            }
            (void)protect_fn_(run_start, run_end - run_start, 3u);
        }
    }
    watched_pages_.clear();
    noisy_pages_.clear();
    pending_unprotects_.clear();
    address_blocks_.clear();
    index_.clear();
    if (defer_eviction_) {
        for (const auto& entry : entries_) KeepForBatch(entry.texture);
    }
    entries_.clear();
    used_bytes_ = 0;
    write_log_owner_ = nullptr;
    ++state_gen_;
    ++bulk_clear_gen_;
}

id<MTLTexture> UploadMixedGuestTexture(id<MTLCommandBuffer> commands, const GuestMemoryMap& memory,
                                            const MetalGuestTexture& image,
                                            std::span<const MetalGuestTextureSliceSource> sources,
                                            std::size_t& remaining_bytes, std::string& error,
                                            bool exact_ownership, std::uint32_t level_mask, MTLTextureUsage usage,
                                            std::optional<MetalGuestTextureLayers> layers,
                                            MetalMixedCpuTemplate* cpu_template) {
    if (!commands.device || commands.status > MTLCommandBufferStatusEnqueued || !commands.retainedReferences ||
        !image.address || image.type == MetalGuestTextureType::Texture3D ||
        image.type == MetalGuestTextureType::Texture2DMultisample || image.layers > kMaxMetalGuestArrayLayers ||
        sources.size() != image.mips.size() * image.layers) {
        error = "Invalid mixed CPU and Metal backing for a compute image";
        return nil;
    }
    return UploadTexture(commands.device, memory, image, remaining_bytes, error,
                         usage, commands, sources, level_mask, exact_ownership, {}, layers, {}, cpu_template);
}

id<MTLTexture> PatchMixedGuestTexture(id<MTLCommandBuffer> commands, const GuestMemoryMap& memory,
                                      const MetalGuestTexture& image, id<MTLTexture> base,
                                      id<MTLTexture> recycled_dst,
                                      std::span<const MetalGuestTexturePatchSlice> patches,
                                      std::size_t& remaining_bytes, std::string& error,
                                      bool exact_ownership) {
    id<MTLDevice> device = commands.device;
    if (!device || commands.status > MTLCommandBufferStatusEnqueued || !commands.retainedReferences ||
        !base || base.device != device || !image.address || image.mips.empty() ||
        image.type == MetalGuestTextureType::Texture3D ||
        image.type == MetalGuestTextureType::Texture2DMultisample ||
        base.mipmapLevelCount != image.mips.size() || base.arrayLength != image.layers) {
        error = "Invalid base texture for mixed texture delta patch";
        return nil;
    }
    const auto format = base.pixelFormat;
    struct CpuPatchCopy {
        std::uint32_t level = 0;
        std::uint32_t layer = 0;
        NSUInteger offset = 0;
        NSUInteger row_bytes = 0;
        NSUInteger slice_bytes = 0;
        NSUInteger width = 0;
        NSUInteger height = 0;
    };
    std::vector<std::byte> cpu_staging;
    std::vector<CpuPatchCopy> cpu_copies;
    // The renderer emits ordered runs of GPU slices. Borrow them directly to
    // avoid retaining and releasing a texture for every slice of a large array.
    const auto by_subresource = [](const auto& a, const auto& b) {
        return std::tie(a.level, a.layer) < std::tie(b.level, b.layer);
    };
    const bool direct = std::ranges::all_of(patches, [&](const auto& patch) {
        return patch.level < image.mips.size() && patch.layer < image.layers && patch.source.texture;
    }) && std::is_sorted(patches.begin(), patches.end(), by_subresource);
    std::vector<MetalGuestTexturePatchSlice> filtered;
    if (!direct) filtered.reserve(patches.size());
    std::vector<std::byte> raw_slice;
    std::vector<std::byte> linear_slice;
    for (const auto& patch : direct ? patches.first(0) : patches) {
        if (patch.level >= image.mips.size() || patch.layer >= image.layers) continue;
        if (patch.source.texture) {
            filtered.push_back(patch);
            continue;
        }
        const auto& mip = image.mips[patch.level];
        if (mip.depth != 1) {
            error = "Mixed texture delta patch requires 2D mip slices";
            return nil;
        }
        const auto layer_bytes = image.GuestLayerBytes(mip);
        const auto address = image.address + mip.guest_offset + patch.layer * layer_bytes;
        raw_slice.resize(layer_bytes);
        bool gpu_written = false;
        const bool readable = memory.ReadSubresource(address, raw_slice.data(), layer_bytes, &gpu_written);
        if (!readable || (exact_ownership && gpu_written)) {
            error = "CPU slice in mixed texture delta patch is unreadable or GPU-owned";
            return nil;
        }
        const std::byte* src_ptr = raw_slice.data();
        NSUInteger row_bytes = 0;
        NSUInteger slice_bytes = 0;
        if (image.MipLayout(mip) != MetalGuestTextureLayout::Linear || image.repack_11_11_10) {
            slice_bytes = static_cast<NSUInteger>(image.TightSliceBytes(mip));
            row_bytes = static_cast<NSUInteger>(image.TightRowBytes(mip));
            linear_slice.resize(slice_bytes);
            if (!image.Detile(mip, raw_slice, linear_slice, patch.layer)) {
                error = "Could not detile CPU slice for mixed texture delta patch";
                return nil;
            }
            src_ptr = linear_slice.data();
        } else {
            row_bytes = static_cast<NSUInteger>(std::uint64_t{mip.pitch_blocks} * image.BytesPerBlock());
            slice_bytes = static_cast<NSUInteger>(mip.guest_slice_bytes);
        }
        const NSUInteger aligned_off = (cpu_staging.size() + 15u) & ~NSUInteger{15u};
        cpu_staging.resize(aligned_off + slice_bytes);
        std::memcpy(cpu_staging.data() + aligned_off, src_ptr, slice_bytes);
        cpu_copies.push_back({patch.level, patch.layer, aligned_off, row_bytes, slice_bytes,
                              mip.width, mip.height});
    }
    id<MTLBuffer> staging_buf = nil;
    if (!cpu_staging.empty()) {
        staging_buf = [device newBufferWithBytes:cpu_staging.data()
                                          length:cpu_staging.size()
                                         options:MTLResourceStorageModeShared];
        if (!staging_buf) {
            error = "Could not allocate staging buffer for mixed texture delta patch";
            return nil;
        }
    }
    id<MTLTexture> dst = nil;
    const bool in_place = (recycled_dst == base);
    if (in_place) {
        dst = base;
    } else if (recycled_dst && recycled_dst.device == device &&
        recycled_dst.textureType == base.textureType && recycled_dst.pixelFormat == format &&
        recycled_dst.width == base.width && recycled_dst.height == base.height &&
        recycled_dst.depth == base.depth && recycled_dst.arrayLength == base.arrayLength &&
        recycled_dst.mipmapLevelCount == base.mipmapLevelCount && recycled_dst.usage == base.usage &&
        recycled_dst.swizzle.red == base.swizzle.red && recycled_dst.swizzle.green == base.swizzle.green &&
        recycled_dst.swizzle.blue == base.swizzle.blue && recycled_dst.swizzle.alpha == base.swizzle.alpha) {
        dst = recycled_dst;
    } else {
        auto* desc = [MTLTextureDescriptor new];
        desc.textureType = base.textureType;
        desc.pixelFormat = format;
        desc.width = base.width;
        desc.height = base.height;
        desc.depth = base.depth;
        desc.arrayLength = base.arrayLength;
        desc.mipmapLevelCount = base.mipmapLevelCount;
        desc.usage = base.usage;
        desc.storageMode = MTLStorageModePrivate;
        desc.swizzle = base.swizzle;
        dst = [device newTextureWithDescriptor:desc];
        if (!dst || dst.allocatedSize > remaining_bytes) {
            error = "Could not allocate destination texture for mixed texture delta patch";
            return nil;
        }
        remaining_bytes -= dst.allocatedSize;
    }
    id<MTLBlitCommandEncoder> blit = nil;
    NSUInteger blits_in_encoder = 0;
    const auto ensure_patch_blit = [&]() -> bool {
        if (blit && blits_in_encoder >= kMaxBlitsPerEncoder) {
            [blit endEncoding];
            blit = nil;
            blits_in_encoder = 0;
        }
        if (!blit) {
            blit = [commands blitCommandEncoder];
            blits_in_encoder = 0;
            if (!blit) {
                error = "Could not encode mixed texture delta patch blit";
                return false;
            }
        }
        return true;
    };
    if (!in_place) {
        if (!ensure_patch_blit()) return nil;
        [blit copyFromTexture:base toTexture:dst];
        blits_in_encoder += kMaxBlitsPerEncoder;
    }

    constexpr MTLOrigin origin{0, 0, 0};
    if (!std::is_sorted(filtered.begin(), filtered.end(), by_subresource)) {
        std::sort(filtered.begin(), filtered.end(), by_subresource);
    }
    const std::span<const MetalGuestTexturePatchSlice> gpu_patches = direct ? patches : filtered;
    if (!gpu_patches.empty()) {
        std::vector<std::uint8_t> done(gpu_patches.size(), 0);
        std::vector<std::pair<id<MTLTexture>, id<MTLTexture>>> fmt_views;
        const auto resolve_copy_source = [&](id<MTLTexture> src) -> id<MTLTexture> {
            if (src.pixelFormat == format) return src;
            if (IsUnorm8Color(src.pixelFormat) && IsUnorm8Color(format) &&
                (src.usage & MTLTextureUsagePixelFormatView)) {
                for (const auto& [orig, view] : fmt_views) {
                    if (orig == src) return view;
                }
                id<MTLTexture> view = [src newTextureViewWithPixelFormat:format];
                if (view) fmt_views.emplace_back(src, view);
                return view;
            }
            return src;
        };
        const auto is_supported_src_type = [](MTLTextureType t) noexcept {
            return t == MTLTextureType2D || t == MTLTextureType2DArray ||
                   t == MTLTextureTypeCube || t == MTLTextureTypeCubeArray;
        };
        const auto src_slice_count = [](id<MTLTexture> t) noexcept -> NSUInteger {
            const bool cube = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray;
            return t.arrayLength * (cube ? 6u : 1u);
        };
        const auto find_patch = [&](std::uint32_t lv, std::uint32_t ly) -> std::size_t {
            const auto it = std::lower_bound(
                gpu_patches.begin(), gpu_patches.end(), std::pair{lv, ly},
                [](const MetalGuestTexturePatchSlice& p, const std::pair<std::uint32_t, std::uint32_t>& k) {
                    return std::pair{p.level, p.layer} < k;
                });
            if (it != gpu_patches.end() && it->level == lv && it->layer == ly) {
                return static_cast<std::size_t>(it - gpu_patches.begin());
            }
            return gpu_patches.size();
        };
        for (std::size_t i = 0; i < gpu_patches.size(); ++i) {
            if (done[i]) continue;
            const auto& p = gpu_patches[i];
            const auto& mip = image.mips[p.level];
            const auto& source = p.source;
            id<MTLTexture> copy_source = resolve_copy_source(source.texture);
            const NSUInteger src_w = std::max<NSUInteger>(1u, source.texture.width >> source.level);
            const NSUInteger src_h = std::max<NSUInteger>(1u, source.texture.height >> source.level);
            const NSUInteger dst_w = std::max<NSUInteger>(1u, dst.width >> p.level);
            const NSUInteger dst_h = std::max<NSUInteger>(1u, dst.height >> p.level);
            if (!copy_source || copy_source.device != device || copy_source.pixelFormat != format ||
                !is_supported_src_type(source.texture.textureType) ||
                source.level >= source.texture.mipmapLevelCount ||
                source.slice >= src_slice_count(source.texture) || mip.depth != 1 ||
                mip.width > src_w || mip.height > src_h) {
                if (blit) [blit endEncoding];
                error = "Incompatible Metal source for mixed texture delta patch";
                return nil;
            }
            const bool full_mip = (mip.width == src_w && mip.height == src_h &&
                                   mip.width == dst_w && mip.height == dst_h);
            if (full_mip) {
                NSUInteger slice_run = 1;
                while (i + slice_run < gpu_patches.size()) {
                    const auto& next = gpu_patches[i + slice_run];
                    if (done[i + slice_run] || next.level != p.level || next.layer != p.layer + slice_run ||
                        next.source.texture != source.texture || next.source.level != source.level ||
                        next.source.slice != source.slice + slice_run) {
                        break;
                    }
                    ++slice_run;
                }
                NSUInteger level_run = 1;
                while (p.level + level_run < image.mips.size() &&
                       source.level + level_run < source.texture.mipmapLevelCount) {
                    const std::uint32_t nl = p.level + static_cast<std::uint32_t>(level_run);
                    const auto& nmip = image.mips[nl];
                    const NSUInteger nsw = std::max<NSUInteger>(1u, source.texture.width >> (source.level + level_run));
                    const NSUInteger nsh = std::max<NSUInteger>(1u, source.texture.height >> (source.level + level_run));
                    const NSUInteger ndw = std::max<NSUInteger>(1u, dst.width >> nl);
                    const NSUInteger ndh = std::max<NSUInteger>(1u, dst.height >> nl);
                    if (nmip.depth != 1 || nmip.width != nsw || nmip.height != nsh ||
                        nmip.width != ndw || nmip.height != ndh) {
                        break;
                    }
                    // A mip run must name the same consecutive slices at every
                    // level. Find its start once, then check adjacent entries.
                    const auto first = find_patch(nl, p.layer);
                    if (gpu_patches.size() - first < slice_run) break;
                    bool all_match = true;
                    for (NSUInteger s = 0; s < slice_run; ++s) {
                        const auto& next = gpu_patches[first + s];
                        if (done[first + s] || next.level != nl || next.layer != p.layer + s ||
                            next.source.texture != source.texture ||
                            next.source.level != source.level + level_run ||
                            next.source.slice != source.slice + s) {
                            all_match = false;
                            break;
                        }
                    }
                    if (!all_match) break;
                    std::fill_n(done.begin() + first, slice_run, 1);
                    ++level_run;
                }
                if (slice_run > 1 || level_run > 1) {
                    bool done_via_compute = false;
                    if (CanComputeCopy2DArray(copy_source, dst, format, slice_run)) {
                        if (blit) {
                            [blit endEncoding];
                            blit = nil;
                            blits_in_encoder = 0;
                        }
                        done_via_compute = EncodeComputeCopy2DArray(
                            commands, copy_source, dst, format,
                            source.slice, source.level, p.layer, p.level, slice_run, level_run);
                    }
                    if (!done_via_compute &&
                        !EncodeChunkedTextureBlit(commands, blit, blits_in_encoder, copy_source,
                                                  source.slice, source.level, dst,
                                                  p.layer, p.level, slice_run, level_run, error)) {
                        if (blit) [blit endEncoding];
                        return nil;
                    }
                    i += slice_run - 1;
                    continue;
                }
            }
            if (!ensure_patch_blit()) return nil;
            [blit copyFromTexture:copy_source
                      sourceSlice:source.slice
                      sourceLevel:source.level
                     sourceOrigin:origin
                       sourceSize:MTLSizeMake(mip.width, mip.height, 1)
                        toTexture:dst
                 destinationSlice:p.layer
                 destinationLevel:p.level
                destinationOrigin:origin];
            ++blits_in_encoder;
            done[i] = 1;
        }
    }
    for (const auto& c : cpu_copies) {
        if (!ensure_patch_blit()) return nil;
        [blit copyFromBuffer:staging_buf
                sourceOffset:c.offset
           sourceBytesPerRow:c.row_bytes
         sourceBytesPerImage:c.slice_bytes
                  sourceSize:MTLSizeMake(c.width, c.height, 1)
                   toTexture:dst
            destinationSlice:c.layer
            destinationLevel:c.level
           destinationOrigin:origin];
        ++blits_in_encoder;
    }
    if (blit) [blit endEncoding];
    return dst;
}

bool ReadBackGuestStorageTexture(id<MTLTexture> texture, const GuestMemoryMap& memory,
                                const MetalGuestTexture& image,
                                std::vector<MetalGuestStorageWriteback>& writes, std::string& error,
                                std::uint32_t level_mask, bool allow_gpu_owned,
                                std::optional<MetalGuestTextureLayers> layers,
                                bool only_gpu_written) {
    const auto range = layers.value_or(MetalGuestTextureLayers{0, image.layers});
    if (range.first > image.layers || !range.count || range.count > image.layers - range.first) {
        error = "Guest storage writeback layer range exceeds its view";
        return false;
    }
    std::vector<std::byte> linear;
    for (NSUInteger level = 0; level < image.mips.size(); ++level) {
        if (!(level_mask & (1u << level))) continue;
        const auto& mip = image.mips[level];
        const auto layer_bytes = image.GuestLayerBytes(mip);
        const auto slice_bytes = image.TightSliceBytes(mip);
        linear.resize(slice_bytes * mip.depth);
        const auto region = MTLRegionMake3D(0, 0, 0, mip.width, mip.height, mip.depth);
        for (std::uint32_t layer = range.first; layer < range.first + range.count; ++layer) {
            const auto address = image.address + mip.guest_offset + layer * layer_bytes;
            if (only_gpu_written && !memory.IsSubresourceGpuWritten(address, layer_bytes)) continue;
            const bool sparse = IsSparsePrtLayout(image.layout);
            MetalGuestStorageWriteback copy{address, std::vector<std::byte>(layer_bytes)};
            const bool exact_coverage = (layer_bytes == slice_bytes * mip.depth);
            bool gpu_owned = false;
            bool mapped = true;
            if (sparse) {
                if (!exact_coverage) memory.CopySparse(address, reinterpret_cast<std::uint8_t*>(copy.bytes.data()), layer_bytes);
                gpu_owned = memory.IsSubresourceGpuWritten(address, layer_bytes);
            } else {
                mapped = exact_coverage ? memory.IsValidMapping(address, layer_bytes)
                    : memory.ReadSubresource(address, copy.bytes.data(), copy.bytes.size(), &gpu_owned);
                if (mapped && exact_coverage && !allow_gpu_owned) {
                    gpu_owned = memory.IsSubresourceGpuWritten(address, layer_bytes);
                }
            }
            if (!mapped || (!allow_gpu_owned && gpu_owned)) {
                char detail[256];
                std::snprintf(detail, sizeof(detail),
                              "Storage image writeback has %s guest backing (base=%#llx level=%zu layer=%u "
                              "address=%#llx bytes=%llu visible=%llu)",
                              mapped ? "GPU-owned" : "unmapped", static_cast<unsigned long long>(image.address),
                              static_cast<std::size_t>(level), layer, static_cast<unsigned long long>(address),
                              static_cast<unsigned long long>(layer_bytes),
                              static_cast<unsigned long long>(linear.size()));
                error = detail;
                return false;
            }
            [texture getBytes:linear.data() bytesPerRow:image.TightRowBytes(mip) bytesPerImage:slice_bytes
                     fromRegion:region mipmapLevel:level slice:layer];
            if (!image.Retile(mip, linear, copy.bytes, layer)) {
                error = "Could not retile the storage image writeback";
                return false;
            }
            if (sparse) {
                for (const auto range : memory.MappedRanges(address, layer_bytes)) {
                    const auto first = copy.bytes.begin() + (range.address - address);
                    writes.push_back({range.address, {first, first + range.size}});
                }
            } else {
                writes.push_back(std::move(copy));
            }
        }
    }
    return true;
}

namespace {

bool UsesSingleReductionTap(const MetalGuestSampler& sampler) {
    return !sampler.min_linear && !sampler.mag_linear &&
           sampler.mip_filter != MetalGuestMipFilter::Linear && sampler.anisotropy == 1;
}

float ReductionLodBias(const MetalGuestSampler& sampler) {
    return sampler.mip_filter == MetalGuestMipFilter::None || sampler.min_lod == sampler.max_lod
        ? 0.0f : sampler.lod_bias;
}

bool SupportsNativeReduction(id<MTLDevice> device) {
    if (@available(macOS 26.0, *)) return [device supportsFamily:MTLGPUFamilyApple10];
    return false;
}

const char* UnsupportedReduction(const MetalGuestSampler& sampler, bool native) {
    if (!UsesSingleReductionTap(sampler) && !native) return "Multi-tap sampler reduction needs Metal GPU family Apple10";
    const float bias = ReductionLodBias(sampler);
    if (bias && (!native || std::trunc(bias * 64) != bias * 64 || bias < -16.0f || bias > 15.984375f)) {
        return "Sampler reduction requires a representable native mip LOD bias";
    }
    return nullptr;
}

} // namespace

bool CanBindMetalGuestSamplerReduction(const MetalGuestSampler& sampler) {
    if (sampler.reduction == MetalGuestReduction::WeightedAverage) return true;
    static const bool native = SupportsNativeReduction(MTLCreateSystemDefaultDevice());
    return !UnsupportedReduction(sampler, native);
}

id<MTLSamplerState> MakeDirectPixelSampler(id<MTLDevice> device, bool linear, std::string& error,
                                          bool transparent_border) {
    auto* descriptor = [MTLSamplerDescriptor new];
    descriptor.normalizedCoordinates = NO;
    const auto mode = transparent_border ? MTLSamplerAddressModeClampToZero :
                                           MTLSamplerAddressModeClampToEdge;
    descriptor.sAddressMode = mode;
    descriptor.tAddressMode = mode;
    descriptor.rAddressMode = MTLSamplerAddressModeClampToEdge;
    descriptor.mipFilter = MTLSamplerMipFilterNotMipmapped;
    descriptor.minFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    descriptor.magFilter = descriptor.minFilter;
    descriptor.maxAnisotropy = 1;
    id<MTLSamplerState> state = [device newSamplerStateWithDescriptor:descriptor];
    if (!state) error = "Could not create Direct pixel-coordinate sampler";
    return state;
}

id<MTLSamplerState> MakeGuestSampler(id<MTLDevice> device, const MetalGuestSampler& sampler,
                                    std::string& error) {
    constexpr std::array address{
        MTLSamplerAddressModeRepeat, MTLSamplerAddressModeMirrorRepeat, MTLSamplerAddressModeClampToEdge,
        MTLSamplerAddressModeMirrorClampToEdge, MTLSamplerAddressModeClampToBorderColor,
    };
    constexpr std::array mip{MTLSamplerMipFilterNotMipmapped, MTLSamplerMipFilterNearest,
                             MTLSamplerMipFilterLinear};
    constexpr std::array border{MTLSamplerBorderColorTransparentBlack, MTLSamplerBorderColorOpaqueBlack,
                                MTLSamplerBorderColorOpaqueWhite};
    constexpr std::array compare{MTLCompareFunctionNever, MTLCompareFunctionLess, MTLCompareFunctionEqual,
                                 MTLCompareFunctionLessEqual, MTLCompareFunctionGreater,
                                 MTLCompareFunctionNotEqual, MTLCompareFunctionGreaterEqual,
                                 MTLCompareFunctionAlways};
    auto* descriptor = [MTLSamplerDescriptor new];
    descriptor.sAddressMode = address[static_cast<unsigned>(sampler.address[0])];
    descriptor.tAddressMode = address[static_cast<unsigned>(sampler.address[1])];
    descriptor.rAddressMode = address[static_cast<unsigned>(sampler.address[2])];
    descriptor.minFilter = sampler.min_linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    descriptor.magFilter = sampler.mag_linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    descriptor.mipFilter = mip[static_cast<unsigned>(sampler.mip_filter)];
    descriptor.borderColor = border[static_cast<unsigned>(sampler.border)];
    descriptor.compareFunction = compare[sampler.depth_compare.value_or(0)];
    descriptor.maxAnisotropy = sampler.anisotropy;
    descriptor.lodMinClamp = sampler.min_lod;
    descriptor.lodMaxClamp = sampler.max_lod;
    float lod_bias = sampler.lod_bias;
    if (sampler.reduction != MetalGuestReduction::WeightedAverage) {
        const bool native = SupportsNativeReduction(device);
        if (const auto* unsupported = UnsupportedReduction(sampler, native)) {
            error = unsupported;
            return nil;
        }
        if (@available(macOS 26.0, *)) {
            if (native && !UsesSingleReductionTap(sampler)) {
                descriptor.reductionMode = sampler.reduction == MetalGuestReduction::Minimum
                    ? MTLSamplerReductionModeMinimum : MTLSamplerReductionModeMaximum;
            }
        }
        lod_bias = ReductionLodBias(sampler);
    }
    // shadGT already applies unnormalized-coordinate semantics in the emitted shader.
    descriptor.normalizedCoordinates = YES;
    if (@available(macOS 26.0, *)) {
        descriptor.lodBias = lod_bias;
    } else if (lod_bias != 0.0f) {
        error = "Guest sampler LOD bias requires macOS 26 or later";
        return nil;
    }
    id<MTLSamplerState> state = [device newSamplerStateWithDescriptor:descriptor];
    if (!state) error = "Could not create native guest sampler";
    return state;
}

} // namespace armgt
