#include "metal_color_reinterpret.h"

#include "metal_color_reinterpret.metal"
#include "metal_color_reinterpret_source.h"
#include "metal_msl_library.h"

#include <algorithm>
#include <optional>
#include <vector>

namespace armgt {
namespace {

constexpr std::uint64_t kBlitAlignment = 256;
constexpr std::uint32_t kMaxTextureExtent = 16384;

struct SourceCopy {
    const MetalColorReinterpretSource* source;
    MTLSize extent;
    std::uint64_t buffer_offset;
    ColorReinterpretOverlay overlay;
};

std::uint64_t Align(std::uint64_t size, std::uint64_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

std::optional<GuestMemoryRange> SliceRange(const MetalGuestTexture& image,
                                            const MetalGuestTextureMip& mip, std::uint32_t layer) {
    const auto size = mip.guest_slice_bytes;
    if (!size || size > UINT32_MAX || mip.guest_offset > UINT64_MAX - image.address) return {};
    const auto address = image.address + mip.guest_offset;
    if ((std::uint64_t{layer} + 1) * size > UINT64_MAX - address) return {};
    return GuestMemoryRange{address + layer * size, size};
}

std::optional<ColorReinterpretLayout> SliceLayout(const MetalGuestTexture& image,
                                                   const MetalGuestTextureMip& mip, std::uint32_t layer) {
    const auto bytes = image.BytesPerBlock();
    if (!mip.width || !mip.height || mip.depth != 1 || mip.width > kMaxTextureExtent ||
        mip.height > kMaxTextureExtent || mip.pitch_blocks < mip.width) return {};

    std::uint32_t tile_width = 1;
    std::uint32_t tile_height = 1;
    ColorReinterpretLayout layout{.pitch = mip.pitch_blocks, .tiling = ReinterpretLinear, .bank_xor = 0};
    switch (image.MipLayout(mip)) {
    case MetalGuestTextureLayout::Linear:
        break;
    case MetalGuestTextureLayout::Thin1D:
        layout.tiling = ReinterpretThin1D;
        tile_width = tile_height = 8;
        break;
    case MetalGuestTextureLayout::Thin2D:
        layout.tiling = ReinterpretThin2D;
        layout.bank_xor = (7u * (image.guest_first_layer + layer)) & 15u;
        tile_width = 128;
        tile_height = 64 * std::max(1u, 4u / bytes);
        break;
    default:
        return {};
    }
    const auto rows = Align(mip.height, tile_height);
    if (mip.pitch_blocks % tile_width || mip.guest_slice_bytes < std::uint64_t{mip.pitch_blocks} * rows * bytes) {
        return {};
    }
    return layout;
}

bool PreparePipelines(id<MTLDevice> device, MetalColorReinterpretPipelines& pipelines, std::string& error) {
    if (pipelines.overlay.device == device && pipelines.detile.device == device) return true;

    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    NSError* metal_error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:@(kMetalColorReinterpretSource) options:options
                                                  error:&metal_error];
    if (!library) {
        SetMetalError(error, "Could not compile Metal color reinterpret shaders", metal_error);
        return false;
    }
    const auto prepare = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> function = [library newFunctionWithName:name];
        if (!function) {
            error = "Could not load Metal color reinterpret shader ";
            error += name.UTF8String;
            return nil;
        }
        NSError* pipeline_error = nil;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function
                                                                                      error:&pipeline_error];
        if (!pipeline) SetMetalError(error, "Could not create Metal color reinterpret pipeline", pipeline_error);
        return pipeline;
    };
    id<MTLComputePipelineState> overlay = prepare(@"armgt_color_reinterpret_overlay");
    if (!overlay) return false;
    id<MTLComputePipelineState> detile = prepare(@"armgt_color_reinterpret_detile");
    if (!detile) return false;
    pipelines = {overlay, detile};
    return true;
}

std::optional<SourceCopy> PrepareSource(const MetalColorReinterpretSource& source, id<MTLDevice> device,
                                         const GuestMemoryRange& target, std::uint64_t buffer_offset,
                                         std::vector<ColorReinterpretRange>& ranges, std::string& error) {
    const auto* image = source.image;
    id<MTLTexture> texture = source.texture;
    const bool array = image && image->type == MetalGuestTextureType::Texture2DArray;
    const auto type = array ? MTLTextureType2DArray : MTLTextureType2D;
    if (!image || image->format != MetalGuestTextureFormat::R16Float || image->repack_11_11_10 ||
        image->type == MetalGuestTextureType::Texture3D || (!array && image->layers != 1) ||
        source.level >= image->mips.size() || source.layer >= image->layers ||
        !texture || texture.device != device || texture.textureType != type ||
        texture.pixelFormat != MTLPixelFormatR16Float || texture.framebufferOnly ||
        texture.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
        source.level >= texture.mipmapLevelCount || source.layer >= texture.arrayLength) {
        error = "Metal color reinterpret requires a tracked R16Float source mip slice on the command buffer's device";
        return {};
    }

    const auto& mip = image->mips[source.level];
    const auto layout = SliceLayout(*image, mip, source.layer);
    const auto slice = SliceRange(*image, mip, source.layer);
    if (!layout || !slice || mip.width > std::max<NSUInteger>(1, texture.width >> source.level) ||
        mip.height > std::max<NSUInteger>(1, texture.height >> source.level)) {
        error = "Metal color reinterpret source mip has an unsupported guest layout or extent";
        return {};
    }

    const auto begin = std::max(target.address, slice->address);
    const auto end = std::min(target.address + target.size, slice->address + slice->size);
    if (begin >= end || source.gpu_ranges.empty() || source.gpu_ranges.size() > UINT32_MAX - ranges.size()) {
        error = "Metal color reinterpret source mip has invalid GPU-owned intersections";
        return {};
    }
    const auto first_range = static_cast<std::uint32_t>(ranges.size());
    auto previous_end = begin;
    for (const auto& range : source.gpu_ranges) {
        if (!range.size || range.address < previous_end || range.address >= end || range.size > end - range.address) {
            error = "Metal color reinterpret ownership exceeds the source and target overlap or is unsorted";
            return {};
        }
        previous_end = range.address + range.size;
        ranges.push_back({static_cast<std::uint32_t>(range.address - target.address),
                          static_cast<std::uint32_t>(previous_end - target.address)});
    }

    return SourceCopy{
        .source = &source,
        .extent = MTLSizeMake(mip.width, mip.height, 1),
        .buffer_offset = buffer_offset,
        .overlay = {
            .layout = *layout,
            .row_bytes = static_cast<std::uint32_t>(Align(2u * mip.width, kBlitAlignment)),
            .source_begin = static_cast<std::uint32_t>(begin - slice->address),
            .target_begin = static_cast<std::uint32_t>(begin - target.address),
            .overlap_bytes = static_cast<std::uint32_t>(end - begin),
            .first_range = first_range,
            .range_count = static_cast<std::uint32_t>(source.gpu_ranges.size()),
        },
    };
}

bool DisjointRanges(std::vector<ColorReinterpretRange> ranges) {
    std::ranges::sort(ranges, {}, &ColorReinterpretRange::begin);
    return std::ranges::adjacent_find(ranges, [](const auto& left, const auto& right) {
        return left.end > right.begin;
    }) == ranges.end();
}

} // namespace

id<MTLTexture> EncodeMetalColorReinterpret(
    id<MTLCommandBuffer> commands, const MetalGuestTexture& target, id<MTLBuffer> guest,
    std::span<const MetalColorReinterpretSource> sources, MetalColorReinterpretPipelines& pipelines,
    std::size_t& remaining_scratch, std::string& error) {
    error.clear();
    id<MTLDevice> device = commands.device;
    if (!device || commands.status > MTLCommandBufferStatusEnqueued || !commands.retainedReferences) {
        error = "Metal color reinterpret requires an uncommitted command buffer with retained references";
        return nil;
    }
    const bool rgba16 = target.format == MetalGuestTextureFormat::Rgba16Float && !target.repack_11_11_10;
    if ((!rgba16 && target.format != MetalGuestTextureFormat::Rg11b10Float) ||
        target.type != MetalGuestTextureType::Texture2D || target.sample_count != 1 ||
        target.layers != 1 || target.mips.size() != 1 || sources.empty()) {
        error = "Metal color reinterpret requires a single RG11B10Float or RGBA16Float 2D mip and at least one producer";
        return nil;
    }
    const auto& mip = target.mips.front();
    const auto layout = SliceLayout(target, mip, 0);
    const auto slice = SliceRange(target, mip, 0);
    if (!layout || !slice || !guest || guest.device != device || guest.length != slice->size ||
        guest.hazardTrackingMode == MTLHazardTrackingModeUntracked) {
        error = "Metal color reinterpret target guest layout, extent or snapshot is unsupported";
        return nil;
    }

    const auto row_bytes = Align(target.BytesPerBlock() * mip.width, kBlitAlignment);
    const auto output_bytes = row_bytes * mip.height;
    auto linear_bytes = output_bytes;
    std::vector<SourceCopy> copies;
    copies.reserve(sources.size());
    std::vector<ColorReinterpretRange> ranges;
    for (const auto& source : sources) {
        const auto copy = PrepareSource(source, device, *slice, linear_bytes, ranges, error);
        if (!copy) return nil;
        const auto bytes = copy->overlay.row_bytes * copy->extent.height;
        if (linear_bytes > device.maxBufferLength || bytes > device.maxBufferLength - linear_bytes) {
            error = "Metal color reinterpret linear buffer exceeds the device limit";
            return nil;
        }
        linear_bytes += bytes;
        copies.push_back(*copy);
    }
    const auto range_bytes = ranges.size() * sizeof(ColorReinterpretRange);
    if (range_bytes > device.maxBufferLength || !DisjointRanges(ranges)) {
        error = "Metal color reinterpret has overlapping producer ranges or too many intersections";
        return nil;
    }
    if (guest.length > remaining_scratch || linear_bytes > remaining_scratch - guest.length ||
        range_bytes > remaining_scratch - guest.length - linear_bytes) {
        error = "Metal color reinterpret scratch exceeds the frame allocation limit";
        return nil;
    }
    if (!PreparePipelines(device, pipelines, error)) return nil;

    const auto pixel_format = rgba16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRG11B10Float;
    auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel_format
                                                                          width:mip.width height:mip.height mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    id<MTLTexture> result = [device newTextureWithDescriptor:descriptor];
    id<MTLBuffer> linear = [device newBufferWithLength:linear_bytes options:MTLResourceStorageModePrivate];
    id<MTLBuffer> ownership = [device newBufferWithBytes:ranges.data() length:range_bytes
                                                 options:MTLResourceStorageModeShared];
    if (!result || !linear || !ownership) {
        error = "Could not allocate Metal color reinterpret resources";
        return nil;
    }

    // Copy through buffers so neither float format passes through a shader conversion.
    id<MTLBlitCommandEncoder> read = [commands blitCommandEncoder];
    if (!read) {
        error = "Could not encode Metal color reinterpret source copies";
        return nil;
    }
    const auto origin = MTLOriginMake(0, 0, 0);
    for (const auto& copy : copies) {
        [read copyFromTexture:copy.source->texture sourceSlice:copy.source->layer sourceLevel:copy.source->level
                 sourceOrigin:origin sourceSize:copy.extent toBuffer:linear destinationOffset:copy.buffer_offset
         destinationBytesPerRow:copy.overlay.row_bytes destinationBytesPerImage:copy.overlay.row_bytes * copy.extent.height];
    }
    [read endEncoding];

    id<MTLComputeCommandEncoder> compute = [commands computeCommandEncoder];
    if (!compute) {
        error = "Could not encode Metal color reinterpret compute work";
        return nil;
    }
    const auto group = MTLSizeMake(8, 8, 1);
    [compute setComputePipelineState:pipelines.overlay];
    [compute setBuffer:guest offset:0 atIndex:1];
    [compute setBuffer:ownership offset:0 atIndex:2];
    for (const auto& copy : copies) {
        [compute setBuffer:linear offset:copy.buffer_offset atIndex:0];
        [compute setBytes:&copy.overlay length:sizeof(copy.overlay) atIndex:3];
        [compute dispatchThreads:copy.extent threadsPerThreadgroup:group];
    }
    [compute memoryBarrierWithScope:MTLBarrierScopeBuffers];

    const auto extent = MTLSizeMake(mip.width, mip.height, 1);
    const ColorReinterpretDetile detile{*layout, static_cast<std::uint32_t>(row_bytes / 4), target.repack_11_11_10, rgba16};
    [compute setComputePipelineState:pipelines.detile];
    [compute setBuffer:guest offset:0 atIndex:0];
    [compute setBuffer:linear offset:0 atIndex:1];
    [compute setBytes:&detile length:sizeof(detile) atIndex:2];
    [compute dispatchThreads:extent threadsPerThreadgroup:group];
    [compute endEncoding];

    id<MTLBlitCommandEncoder> write = [commands blitCommandEncoder];
    if (!write) {
        error = "Could not encode Metal color reinterpret result copy";
        return nil;
    }
    [write copyFromBuffer:linear sourceOffset:0 sourceBytesPerRow:row_bytes sourceBytesPerImage:output_bytes
                sourceSize:extent toTexture:result destinationSlice:0 destinationLevel:0 destinationOrigin:origin];
    [write endEncoding];
    remaining_scratch -= guest.length + linear_bytes + range_bytes;
    return result;
}

} // namespace armgt
