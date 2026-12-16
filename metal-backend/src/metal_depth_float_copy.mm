#include "metal_depth_float_copy.h"

#include "metal_msl_library.h"

#include <cstdint>

namespace armgt {

id<MTLTexture> EncodeMetalDepthFloatCopy(
    id<MTLCommandBuffer> commands, id<MTLTexture> depth, NSUInteger slice, MTLSize extent,
    id<MTLComputePipelineState> __strong& pipeline, std::string& error,
    id<MTLTexture> recycled_dst) {
    error.clear();
    id<MTLDevice> device = commands.device;
    if (!device || commands.status > MTLCommandBufferStatusEnqueued || !commands.retainedReferences) {
        error = "Metal depth copy requires an uncommitted command buffer with retained references";
        return nil;
    }
    if (!extent.width || !extent.height || extent.depth != 1 ||
        extent.width > depth.width || extent.height > depth.height) {
        error = "Metal depth copy extent exceeds the selected slice";
        return nil;
    }
    if (depth.device != device || depth.textureType != MTLTextureType2DArray ||
        depth.pixelFormat != MTLPixelFormatDepth32Float || depth.storageMode != MTLStorageModePrivate ||
        !(depth.usage & MTLTextureUsageShaderRead) ||
        depth.hazardTrackingMode == MTLHazardTrackingModeUntracked || slice >= depth.arrayLength) {
        error = "Metal depth copy requires a shader-readable, tracked Depth32Float array slice on the command buffer's device";
        return nil;
    }

    if (pipeline.device != device) {
        static const MetalMslSource program{
            .source = R"msl(
#include <metal_stdlib>
using namespace metal;

kernel void copy_depth_float(depth2d_array<float, access::read> depth [[texture(0)]],
                             texture2d<float, access::write> color [[texture(1)]],
                             constant uint& slice [[buffer(0)]],
                             uint2 texel [[thread_position_in_grid]]) {
    if (texel.x >= color.get_width() || texel.y >= color.get_height()) return;
    color.write(float4(depth.read(texel, slice), 0.0f, 0.0f, 1.0f), texel);
}
)msl",
            .entry_point = "copy_depth_float",
        };
        id<MTLFunction> kernel = CompileMetalFunction(device, program, "Metal depth copy", error);
        if (!kernel) return nil;
        NSError* metal_error = nil;
        id<MTLComputePipelineState> compiled = [device newComputePipelineStateWithFunction:kernel error:&metal_error];
        if (!compiled) {
            SetMetalError(error, "Could not create Metal depth copy pipeline", metal_error);
            return nil;
        }
        pipeline = compiled;
    }

    id<MTLTexture> color = nil;
    if (recycled_dst && recycled_dst.device == device &&
        recycled_dst.textureType == MTLTextureType2D &&
        recycled_dst.pixelFormat == MTLPixelFormatR32Float &&
        recycled_dst.width == extent.width && recycled_dst.height == extent.height &&
        recycled_dst.mipmapLevelCount == 1 &&
        recycled_dst.storageMode == MTLStorageModePrivate &&
        (recycled_dst.usage & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView)) ==
            (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView)) {
        color = recycled_dst;
    } else {
        auto* descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
            width:extent.width height:extent.height mipmapped:NO];
        descriptor.storageMode = MTLStorageModePrivate;
        descriptor.hazardTrackingMode = MTLHazardTrackingModeTracked;
        descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
        color = [device newTextureWithDescriptor:descriptor];
    }
    if (!color) {
        error = "Could not allocate Metal R32Float depth copy";
        return nil;
    }

    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!encoder) {
        error = "Could not encode Metal R32Float depth copy";
        return nil;
    }
    const auto source_slice = static_cast<std::uint32_t>(slice);
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:depth atIndex:0];
    [encoder setTexture:color atIndex:1];
    [encoder setBytes:&source_slice length:sizeof(source_slice) atIndex:0];
    [encoder dispatchThreads:extent threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];
    return color;
}

} // namespace armgt
