#include "armgt/metal_color_attachment.hpp"
#include "metal_color_reinterpret.h"
#include "metal_direct_inline_color.h"
#include "metal_direct_color_seed.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace armgt;
using Layout = MetalGuestTextureLayout;

constexpr auto kSourceFormat = MetalGuestTextureFormat::R16Float;
constexpr auto kTargetAddress = 0x800a2f0000ull;
constexpr std::array<std::uint16_t, 10> kHalfPatterns{
    0x0000, 0x8000, 0x0001, 0x83ff, 0x7c00, 0xfc00, 0x7c01, 0x7e35, 0xfc01, 0xfeff,
};

std::vector<std::byte> VisibleBytes(const MetalGuestTexture& image, const MetalGuestTextureMip& mip) {
    std::vector<std::byte> mask(image.GuestLayerBytes(mip));
    const std::vector<std::byte> visible(image.TightSliceBytes(mip), std::byte{0xff});
    ARMGT_CHECK(image.Retile(mip, visible, mask));
    return mask;
}

std::vector<GuestMemoryRange> OwnedRanges(std::uint64_t begin, std::uint64_t end) {
    ARMGT_CHECK(end - begin >= 256);
    const auto middle = begin + (end - begin) / 2;
    // Leave holes inside the source and cut through half texels at both range starts and ends.
    const auto second = begin + 30;
    const auto third = middle + 27;
    return {{begin, 17}, {second, middle + 1 - second}, {third, end - 3 - third}};
}

void CheckResult(id<MTLCommandBuffer> commands, id<MTLTexture> result, const MetalGuestTexture& target,
                 std::span<const std::byte> expected) {
    auto device = commands.device;
    const auto& target_mip = target.mips.front();
    const auto row_bytes = target.TightRowBytes(target_mip);
    const auto read_stride = (row_bytes + 255) & ~255ull;
    const auto read_bytes = read_stride * target_mip.height;
    auto readback = [device newBufferWithLength:read_bytes options:MTLResourceStorageModeShared];
    auto read_blit = [commands blitCommandEncoder];
    ARMGT_CHECK(readback && read_blit);
    [read_blit copyFromTexture:result sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                    sourceSize:MTLSizeMake(target_mip.width, target_mip.height, 1) toBuffer:readback
             destinationOffset:0 destinationBytesPerRow:read_stride destinationBytesPerImage:read_bytes];
    [read_blit endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.error) std::fprintf(stderr, "%s\n", commands.error.localizedDescription.UTF8String);
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);

    const auto* actual = static_cast<const std::byte*>(readback.contents);
    for (std::uint32_t y = 0; y < target_mip.height; ++y) {
        const auto row = expected.subspan(y * row_bytes, row_bytes);
        const auto* actual_row = actual + y * read_stride;
        const auto mismatch = std::mismatch(row.begin(), row.end(), actual_row);
        if (mismatch.first != row.end()) {
            const auto byte = mismatch.first - row.begin();
            std::fprintf(stderr, "Packed seed mismatch at (%td, %u) byte %td, expected %02x and got %02x\n",
                         byte / target.BytesPerBlock(), y, byte % target.BytesPerBlock(), std::to_integer<unsigned>(*mismatch.first),
                         std::to_integer<unsigned>(*mismatch.second));
        }
        ARMGT_CHECK(mismatch.first == row.end());
    }
}

void CheckInlinePolicy(id<MTLCommandBuffer> commands, id<MTLTexture> texture) {
    using metal::DirectInlineColorWriter;
    auto queue = commands.commandQueue;
    auto other = [queue commandBuffer];
    auto unretained = [queue commandBufferWithUnretainedReferences];
    auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                        width:8 height:8 mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageShaderWrite;
    auto write_only = [commands.device newTextureWithDescriptor:descriptor];
    descriptor.usage |= MTLTextureUsageShaderRead;
    descriptor.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    auto untracked = [commands.device newTextureWithDescriptor:descriptor];
    ARMGT_CHECK(other && unretained && write_only && untracked);

    ARMGT_CHECK(DirectInlineColorWriter(true, false, false, commands, commands, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(false, false, false, commands, commands, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, true, false, commands, commands, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, true, commands, commands, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, commands, other, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, unretained, unretained, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, nil, nil, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, commands, nil, texture));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, commands, commands, nil));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, commands, commands, write_only));
    ARMGT_CHECK(!DirectInlineColorWriter(true, false, false, commands, commands, untracked));
}

// A single command buffer writes an R16F depth mip and seeds a small color
// target at the same guest base. The only CPU wait is for the final comparison.
void CheckInlineCompute(id<MTLDevice> device, id<MTLCommandQueue> queue,
                        MetalColorReinterpretPipelines& pipelines, bool rgba16) {
    constexpr std::array source_words{0x800a0b00u, 0x1c200040u, (539u << 14) | 959u,
                                      0x92e00facu, 1023u << 13, 0u, 0u, 0u};
    const auto source = DecodeMetalGuestTexture(source_words, kSourceFormat, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(source && source->mips.size() == 1 && source->layout == Layout::Thin2D);
    const auto& mip = source->mips.front();
    const auto target = DescribeMetalColorBacking({
        .address = source->address, .width = rgba16 ? 119u : 30u, .height = rgba16 ? 46u : 16u, .pitch = 1024,
        .order = MetalColorOrder::Rgba,
        .encoding = rgba16 ? MetalColorEncoding::Rgba16Float : MetalColorEncoding::Rg11b10Float,
        .tiling = MetalColorTiling::RenderTiled, .tile_mode_index = 14,
        .guest_storage_pixels = 1024 * (rgba16 ? 128u : 64u), .repack_11_11_10 = !rgba16,
    });
    ARMGT_CHECK(target && target->GuestReadBytes() == (rgba16 ? 1048576 : 262144));
    ARMGT_CHECK(metal::DirectHalfColorCovered(*source, *target) == rgba16);
    if (rgba16) {
        auto small = *source;
        small.mips.front().width = 255;
        ARMGT_CHECK(!metal::DirectHalfColorCovered(small, *target));
        small = *source;
        small.mips.front().height = 127;
        ARMGT_CHECK(!metal::DirectHalfColorCovered(small, *target));
        auto wide = *target;
        wide.mips.front().width = 129;
        ARMGT_CHECK(!metal::DirectHalfColorCovered(*source, wide));
        wide = *target;
        wide.address += 256;
        ARMGT_CHECK(!metal::DirectHalfColorCovered(*source, wide));
        auto visible = VisibleBytes(*source, mip);
        ARMGT_CHECK(std::ranges::all_of(std::span(visible).first(65536), [](auto v){return v == std::byte{0xff};}));
        visible = VisibleBytes(*target, target->mips.front());
        ARMGT_CHECK(std::ranges::all_of(std::span(visible).subspan(65536), [](auto v){return v == std::byte{};}));
    }
    const auto& color_mip = target->mips.front();

    auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                        width:mip.width height:mip.height
                                                                    mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    auto texture = [device newTextureWithDescriptor:descriptor];
    auto commands = [queue commandBuffer];
    ARMGT_CHECK(texture && commands);
    NSError* error = nil;
    auto library = [device newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        kernel void write_mip(texture2d<half, access::write> dst [[texture(0)]],
                              uint2 p [[thread_position_in_grid]]) {
            ushort bits = ushort(0x3c00u | ((p.x * 13u + p.y * 71u) & 1023u));
            dst.write(half4(as_type<half>(bits)), p);
        }
    )" options:nil error:&error];
    if (!library) std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
    ARMGT_CHECK(library);
    auto pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"write_mip"]
                                                         error:&error];
    auto encoder = [commands computeCommandEncoder];
    ARMGT_CHECK(pipeline && encoder);
    [encoder setComputePipelineState:pipeline];
    [encoder setTexture:texture atIndex:0];
    [encoder dispatchThreads:MTLSizeMake(mip.width, mip.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [encoder endEncoding];
    CheckInlinePolicy(commands, texture);

    std::vector<std::uint16_t> pixels(std::size_t{mip.width} * mip.height);
    for (unsigned y = 0; y < mip.height; ++y) {
        for (unsigned x = 0; x < mip.width; ++x) {
            pixels[y * mip.width + x] = 0x3c00u | ((x * 13u + y * 71u) & 1023u);
        }
    }
    std::vector<std::byte> bytes(source->GuestReadBytes(), std::byte{0x5a});
    auto guest = [device newBufferWithBytes:bytes.data() length:target->GuestReadBytes()
                                     options:MTLResourceStorageModeShared];
    ARMGT_CHECK(guest && source->Retile(mip, std::as_bytes(std::span{pixels}), bytes));
    std::vector<std::byte> expected(target->TightSliceBytes(color_mip));
    ARMGT_CHECK(target->Detile(color_mip, std::span{bytes}.first(target->GuestReadBytes()), expected));
    const std::array ranges{GuestMemoryRange{target->address, target->GuestReadBytes()}};
    const std::array sources{MetalColorReinterpretSource{&*source, texture, 0, 0, ranges}};
    std::string message;
    auto remaining = std::size_t{64} * 1024 * 1024;
    auto result = EncodeMetalColorReinterpret(commands, *target, guest, sources, pipelines, remaining, message);
    if (!result) std::fprintf(stderr, "%s\n", message.c_str());
    ARMGT_CHECK(result && result.pixelFormat == (rgba16 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRG11B10Float));
    CheckResult(commands, result, *target, expected);
    ARMGT_CHECK(!metal::DirectInlineColorWriter(true, false, false, commands, commands, texture));
}

void CheckReinterpret(id<MTLDevice> device, id<MTLCommandQueue> queue,
                      MetalColorReinterpretPipelines& pipelines, const MetalColorSurface& target_surface,
                      std::size_t expected_visible_mips) {
    constexpr std::array source_words{0x800a0b00u, 0x1c200040u, (539u << 14) | 959u,
                                      0x92e90facu, 1023u << 13, 0u, 0u, 0u};
    const auto source = DecodeMetalGuestTexture(source_words, kSourceFormat, MetalGuestTextureType::Texture2D);
    const auto target = DescribeMetalColorBacking(target_surface);
    ARMGT_CHECK(source && source->mips.size() == 10 && target && target->mips.size() == 1);
    ARMGT_CHECK(target->address - (source->address + source->mips[1].guest_offset) == 0x40000);
    ARMGT_CHECK(source->MipLayout(source->mips[1]) == Layout::Thin2D &&
                source->MipLayout(source->mips[4]) == Layout::Thin1D);

    const auto& target_mip = target->mips.front();
    const auto target_size = target->GuestReadBytes();
    const auto target_visible = VisibleBytes(*target, target_mip);
    std::vector<std::byte> guest_bytes(target_size);
    for (std::size_t i = 0; i < guest_bytes.size(); ++i) {
        guest_bytes[i] = std::byte{static_cast<std::uint8_t>(i * 131u + i / 19u + 0x52u)};
    }
    auto expected_guest = guest_bytes;

    const auto& base = source->mips.front();
    auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                        width:base.width height:base.height
                                                                    mipmapped:YES];
    descriptor.mipmapLevelCount = source->mips.size();
    descriptor.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    descriptor.storageMode = MTLStorageModeShared;
    auto upload = [device newTextureWithDescriptor:descriptor];
    descriptor.storageMode = MTLStorageModePrivate;
    auto source_texture = [device newTextureWithDescriptor:descriptor];
    auto commands = [queue commandBuffer];
    ARMGT_CHECK(upload && source_texture && commands);
    auto upload_blit = [commands blitCommandEncoder];
    ARMGT_CHECK(upload_blit);

    std::vector<MetalColorReinterpretSource> sources;
    std::array<std::vector<GuestMemoryRange>, 10> ranges;
    std::array<bool, kHalfPatterns.size()> saw_pattern{};
    std::size_t owned_source_padding = 0;
    std::size_t visible_cpu_holes = 0;
    std::size_t padding_cpu_holes = 0;
    std::size_t visible_mips = 0;
    for (std::uint32_t level = 0; level < source->mips.size(); ++level) {
        const auto& mip = source->mips[level];
        const auto mip_address = source->address + mip.guest_offset;
        const auto begin = std::max(mip_address, target->address);
        const auto end = std::min(mip_address + source->GuestLayerBytes(mip), target->address + target_size);
        if (begin >= end) continue;

        std::vector<std::uint16_t> pixels(std::size_t{mip.width} * mip.height);
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            pixels[i] = i % 19 < kHalfPatterns.size() ? kHalfPatterns[i % 19]
                : static_cast<std::uint16_t>(i * 181u + i / 23u + 0x4f1u * level);
        }
        [upload replaceRegion:MTLRegionMake2D(0, 0, mip.width, mip.height) mipmapLevel:level
                    withBytes:pixels.data() bytesPerRow:source->TightRowBytes(mip)];
        [upload_blit copyFromTexture:upload sourceSlice:0 sourceLevel:level sourceOrigin:MTLOriginMake(0, 0, 0)
                         sourceSize:MTLSizeMake(mip.width, mip.height, 1) toTexture:source_texture
                   destinationSlice:0 destinationLevel:level destinationOrigin:MTLOriginMake(0, 0, 0)];

        const auto source_visible = VisibleBytes(*source, mip);
        std::vector<std::byte> tiled(source_visible.size());
        ARMGT_CHECK(source->Retile(mip, std::as_bytes(std::span{pixels}), tiled));
        ranges[level] = OwnedRanges(begin, end);
        sources.push_back({&*source, source_texture, level, 0, ranges[level]});

        bool mip_visible = false;
        auto owner = ranges[level].begin();
        for (auto address = begin; address < end; ++address) {
            if (owner != ranges[level].end() && address >= owner->address + owner->size) ++owner;
            const auto src = address - mip_address;
            const auto dst = address - target->address;
            if (owner == ranges[level].end() || address < owner->address) {
                if (source_visible[src] != std::byte{}) {
                    if (target_visible[dst] != std::byte{}) {
                        ++visible_cpu_holes;
                    } else {
                        ++padding_cpu_holes;
                    }
                }
                continue;
            }
            if (source_visible[src] == std::byte{}) {
                owned_source_padding += target_visible[dst] != std::byte{};
                continue;
            }
            expected_guest[dst] = tiled[src];
            mip_visible |= target_visible[dst] != std::byte{} && tiled[src] != guest_bytes[dst];
            if (src % 2 == 0 && address + 1 < owner->address + owner->size &&
                target_visible[dst] != std::byte{} && target_visible[dst + 1] != std::byte{}) {
                std::uint16_t raw;
                std::memcpy(&raw, tiled.data() + src, sizeof(raw));
                const auto pattern = std::ranges::find(kHalfPatterns, raw);
                if (pattern != kHalfPatterns.end()) saw_pattern[pattern - kHalfPatterns.begin()] = true;
            }
        }
        visible_mips += mip_visible;
    }
    [upload_blit endEncoding];
    ARMGT_CHECK(sources.size() == 9 && sources.front().level == 1 && sources.back().level == 9);
    ARMGT_CHECK(visible_mips == expected_visible_mips);
    ARMGT_CHECK(owned_source_padding && visible_cpu_holes && padding_cpu_holes);
    ARMGT_CHECK(std::ranges::all_of(saw_pattern, [](bool found) { return found; }));

    std::vector<std::byte> expected(target->TightSliceBytes(target_mip));
    ARMGT_CHECK(target->Detile(target_mip, expected_guest, expected));
    std::string error;
    id<MTLBuffer> guest = [device newBufferWithBytes:guest_bytes.data() length:guest_bytes.size()
                                            options:MTLResourceStorageModeShared];
    auto remaining = std::size_t{64} * 1024 * 1024;
    auto result = EncodeMetalColorReinterpret(commands, *target, guest, sources, pipelines, remaining, error);
    if (!result) std::fprintf(stderr, "%s\n", error.c_str());
    ARMGT_CHECK(result && result.pixelFormat == MTLPixelFormatRG11B10Float);

    CheckResult(commands, result, *target, expected);
}

} // namespace

int main() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        ARMGT_CHECK(device && queue);
        MetalColorReinterpretPipelines pipelines{};
        CheckInlineCompute(device, queue, pipelines, false);
        CheckInlineCompute(device, queue, pipelines, true);
        const MetalColorSurface macro_tiled{
            .address = kTargetAddress,
            .width = 480,
            .height = 270,
            .pitch = 1024,
            .order = MetalColorOrder::Rgba,
            .encoding = MetalColorEncoding::Rg11b10Float,
            .tiling = MetalColorTiling::RenderTiled,
            .tile_mode_index = 14,
            .guest_storage_pixels = 1024 * 320,
            .repack_11_11_10 = true,
        };
        // The wider target exposes the tail mips that land in Run253's pitch padding.
        CheckReinterpret(device, queue, pipelines, macro_tiled, 2);
        auto micro_tiled = macro_tiled;
        micro_tiled.width = 1021;
        micro_tiled.height = 109;
        micro_tiled.tile_mode_index = 13;
        micro_tiled.guest_storage_pixels = 1024 * 112;
        micro_tiled.repack_11_11_10 = false;
        CheckReinterpret(device, queue, pipelines, micro_tiled, 9);
    }
}
