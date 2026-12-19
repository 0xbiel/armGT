// Synthetic private Metal textures. Only aggregate counters
// cross the GPU boundary. No window or guest resources are involved.
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "metal_direct_producer_probe.h"
#include "metal_direct_signal.h"
#include "test_check.hpp"

#include <dispatch/dispatch.h>

#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace armgt::metal;

void TestProducerHistory() {
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_SIGNAL", "1", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_PASS_PROBE", "unused", 1));
    DirectProducerProbe probe{};
    const auto record = [&](unsigned base, unsigned level = 0, unsigned chain = 0, unsigned width = 960) {
        armgt::MetalGuestDraw draw{};
        draw.count = 4;
        auto& state = draw.state;
        state.color_target_mask = state.color_export = state.shaders.color_shader_mask = 15;
        state.color.base = base;
        state.color.extent = width | ((width == 1920 ? 1080u : 540u) << 16);
        DirectProducerProbe::Failure failure{{}, std::uint64_t{level} << 8, std::uint64_t{chain} << 8, 3};
        probe.Record(level ? DirectPassStats::Blocked : DirectPassStats::Encoded, draw, 0, nullptr, &failure);
    };
    ARMGT_CHECK(!probe.Previous(0));
    record(1);
    record(2, 1);
    record(3);
    record(4, 2, 3, 1920);
    // The failed mip came from draw 2, even though the chain base was
    // written more recently. Without a level match, report the base.
    ARMGT_CHECK(probe.written == 4 && probe.Previous(0) == 2 && probe.Previous(2) == 3);
    ARMGT_CHECK(!probe.Previous(3));
    record(5, 9, 3);
    ARMGT_CHECK(probe.Previous(0) == 2 && !probe.Previous(5));
    record(6, 5, 0, 20);
    ARMGT_CHECK(probe.written == 5);
    for (unsigned i = 0; i < probe.recent.size() + 5; ++i) record(99);
    record(8, 1, 3);
    ARMGT_CHECK(!probe.Previous(0));
    record(9, 8);
    record(99, 9);
    ARMGT_CHECK(probe.Previous(0) == 1 && probe.Previous(1) == 2 && !probe.Previous(probe.recent.size()));
    probe.written = 0;
    record(1, 99);
    ARMGT_CHECK(!probe.Previous(0));
    ARMGT_CHECK(!unsetenv("ARMGT_DIRECT_PASS_PROBE"));
}

id<MTLTexture> Texture(id<MTLDevice> device, NSUInteger width, NSUInteger height,
                       MTLPixelFormat format = MTLPixelFormatBGRA8Unorm,
                       MTLTextureUsage usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                 width:width height:height mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = usage;
    auto texture = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(texture);
    return texture;
}

void Clear(id<MTLCommandBuffer> cmd, id<MTLTexture> texture, MTLClearColor color) {
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    auto target = pass.colorAttachments[0];
    target.texture = texture;
    target.loadAction = MTLLoadActionClear;
    target.storeAction = MTLStoreActionStore;
    target.clearColor = color;
    auto encoder = [cmd renderCommandEncoderWithDescriptor:pass];
    ARMGT_CHECK(encoder);
    [encoder endEncoding];
}

void Test(id<MTLDevice> device) {
    DirectSignal signal;
    ARMGT_CHECK(!signal.Due(1));
    auto queue = [device newCommandQueue];
    auto cmd = [queue commandBuffer];
    auto screen = Texture(device, 256, 144);
    ARMGT_CHECK(cmd && !signal.Encode(cmd, screen, 1));
    ARMGT_CHECK(unsetenv("ARMGT_DIRECT_SIGNAL") == 0 && !signal.Prepare(device, true));
    ARMGT_CHECK(setenv("ARMGT_DIRECT_SIGNAL", "0", 1) == 0 && !signal.Prepare(device, true));
    ARMGT_CHECK(setenv("ARMGT_DIRECT_SIGNAL", "1", 1) == 0 && !signal.Prepare(device, false));
    ARMGT_CHECK(setenv("ARMGT_DIRECT_PASS_STATS", "1", 1) == 0);
    ARMGT_CHECK(signal.Prepare(device, true));
    ARMGT_CHECK(!signal.Due(0) && signal.Due(4) && !signal.Due(5) && signal.Due(120) && !signal.Due(121));
    ARMGT_CHECK(!signal.Encode(cmd, screen, 0) && !signal.Encode(cmd, screen, 5));
    ARMGT_CHECK(!signal.Encode(cmd, screen, 119) && !signal.Encode(cmd, screen, 121));
    ARMGT_CHECK(!signal.Encode(cmd, nil, 1));
    ARMGT_CHECK(!signal.Encode(cmd, Texture(device, 8, 8, MTLPixelFormatRGBA8Uint), 1));
    ARMGT_CHECK(!signal.Encode(cmd, Texture(device, 8, 8, MTLPixelFormatBGRA8Unorm,
                                             MTLTextureUsageRenderTarget), 1));

    auto group = dispatch_group_create();
    const auto sample = [&](id<MTLTexture> t, unsigned frame, unsigned total, unsigned active, unsigned lit,
                            unsigned nonfinite = 0, unsigned varied = 0, unsigned bright = 0, unsigned cyan = 0) {
        dispatch_group_enter(group);
        const bool scheduled = signal.Encode(cmd, t, frame, ^(DirectSignalCounts result) {
            ARMGT_CHECK(result.samples == total && result.nonblack == active && result.lit == lit);
            ARMGT_CHECK(result.nonfinite == nonfinite && result.varied == varied);
            ARMGT_CHECK(result.bright == bright && result.cyan == cyan);
            dispatch_group_leave(group);
        });
        ARMGT_CHECK(scheduled);
    };
    // Interleave writes and probes in one command buffer. Each probe must
    // observe its own point in the stream and keep independent counters.
    constexpr unsigned grid = 128 * 72;
    Clear(cmd, screen, MTLClearColorMake(0, 0, 0, 1));
    sample(screen, 1, grid, 0, 0);
    Clear(cmd, screen, MTLClearColorMake(0, 1.0 / 255, 0, 0));
    sample(screen, 2, grid, grid, 0);
    Clear(cmd, screen, MTLClearColorMake(1, 0, 0, 0));
    sample(screen, 3, grid, grid, grid);
    auto small = Texture(device, 13, 7, MTLPixelFormatRGBA16Float);
    Clear(cmd, small, MTLClearColorMake(-1, 0, 1.0 / 32, 0));
    sample(small, 4, 91, 91, 91);

    auto corner = Texture(device, 128, 72);
    Clear(cmd, corner, MTLClearColorMake(0, 0, 1, 1));
    Clear(cmd, screen, MTLClearColorMake(0, 0, 0, 0));
    auto blit = [cmd blitCommandEncoder];
    ARMGT_CHECK(blit);
    [blit copyFromTexture:corner sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                sourceSize:MTLSizeMake(128,72,1) toTexture:screen destinationSlice:0
          destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
    [blit endEncoding];
    sample(screen, 120, grid, grid / 4, grid / 4, 0, grid / 4);

    // The scanout can be a packed ten-bit texture. Odd dimensions still
    // use the complete regular grid. Negative HDR channels remain black.
    auto packed = Texture(device, 257, 145, MTLPixelFormatBGR10A2Unorm);
    Clear(cmd, packed, MTLClearColorMake(0, 0, 1.0 / 255, 1));
    sample(packed, 240, grid, grid, 0);
    Clear(cmd, small, MTLClearColorMake(-1, 0, -0.01, 1));
    sample(small, 360, 91, 0, 0);
    auto hdr = Texture(device, 1920, 1080, MTLPixelFormatRG11B10Float);
    Clear(cmd, hdr, MTLClearColorMake(0, 0, 0, 1));
    sample(hdr, 480, grid, 0, 0);
    Clear(cmd, hdr, MTLClearColorMake(0.125, 0, 0, 1));
    sample(hdr, 600, grid, grid, grid);

    Clear(cmd, hdr, MTLClearColorMake(1, 16, 4, 1));
    sample(hdr, 720, grid, grid, grid, 0, 0, grid, grid);
    Clear(cmd, hdr, MTLClearColorMake(2, 16, 4, 1));
    sample(hdr, 840, grid, grid, grid, 0, 0, grid, 0);
    auto control = Texture(device, 1, 1, MTLPixelFormatR8Unorm);
    Clear(cmd, control, MTLClearColorMake(1, 0, 0, 1));
    sample(control, 1, 1, 1, 1);
    auto desc = [MTLTextureDescriptor new];
    desc.textureType = MTLTextureType3D;
    desc.width = desc.height = desc.depth = 64;
    desc.pixelFormat = MTLPixelFormatRGBA16Float;
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    auto table = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(table);
    std::vector<std::uint16_t> texels(64 * 64 * 64 * 4);
    // Half red and half black. A quarter also has an invalid green channel.
    for (unsigned i = 0; i < 64 * 64 * 32; ++i) {
        texels[i * 4] = 0x3c00;
        if (i < 64 * 64 * 16) texels[i * 4 + 1] = 0x7e00;
    }
    [table replaceRegion:MTLRegionMake3D(0, 0, 0, 64, 64, 64) mipmapLevel:0 slice:0
               withBytes:texels.data() bytesPerRow:64 * 8 bytesPerImage:64 * 64 * 8];
    sample(table, 120, 4096, 2048, 2048, 1024, 2048);
    desc.depth = 16;
    auto short_table = [device newTextureWithDescriptor:desc];
    ARMGT_CHECK(short_table && !signal.Encode(cmd, short_table, 1));
    DirectCompositeSignal probe{signal, 120, 539};
    probe.Add(2, table);
    probe.Add(3, short_table);
    probe.Add(3, control);
    ARMGT_CHECK(!probe.count);
    std::array<float, 37> params{};
    params[32] = 0.25f;
    params[33] = 1.0f;
    const auto bytes = std::as_bytes(std::span(params));
    probe.Classify(bytes);
    ARMGT_CHECK(std::string_view(probe.controls.fade) == "unknown");
    probe.Add(0, hdr);
    probe.Add(2, control);
    probe.Add(3, table);
    probe.Add(4, hdr);
    probe.output = screen;
    ARMGT_CHECK(probe.count == 4);
    probe.Classify(bytes.first(bytes.size() - 1));
    ARMGT_CHECK(std::string_view(probe.controls.gain) == "unknown");
    probe.Classify(bytes);
    ARMGT_CHECK(std::string_view(probe.controls.overlay) == "zero" &&
                std::string_view(probe.controls.fade) == "fraction" &&
                std::string_view(probe.controls.gain) == "one");
    ARMGT_CHECK(probe.Encode(cmd));
    params[32] = -1;
    params[33] = std::numeric_limits<float>::quiet_NaN();
    probe.Classify(bytes);
    ARMGT_CHECK(std::string_view(probe.controls.fade) == "outside" &&
                std::string_view(probe.controls.gain) == "nonfinite");

    DirectCompositeSeries series;
    ARMGT_CHECK(!series.Next(0) && !series.Next(540));
    for (unsigned i = 1; i < 720; ++i) {
        auto seq = series.Next(539);
        ARMGT_CHECK(seq == i && signal.Due(seq) == (i <= 4 || i % 120 == 0));
    }
    DirectCompositeSignal composite{signal, series.Next(539), 539};
    ARMGT_CHECK(composite.sequence == 720);
    composite.Add(0, screen);
    composite.Add(1, nil);
    ARMGT_CHECK(!composite.count && !composite.Encode(cmd));
    composite.Add(0, hdr);
    composite.Add(4, Texture(device, 640, 360, MTLPixelFormatRGBA16Float));
    Clear(cmd, composite.inputs[1].view, MTLClearColorMake(0, 0, 0, 1));
    ARMGT_CHECK(composite.count == 2 && composite.inputs[1].slot == 4 && composite.Encode(cmd));
    // A second composite in the same command buffer gets its own sequence.
    DirectCompositeSignal second{signal, series.Next(573), 573};
    second.Add(4, hdr);
    ARMGT_CHECK(second.sequence == 1 && second.Encode(cmd));
    composite.sequence = series.Next(539);
    ARMGT_CHECK(composite.sequence == 721 && !composite.Encode(cmd));
    for (unsigned i = 2; i <= 120; ++i) {
        auto seq = series.Next(573);
        ARMGT_CHECK(seq == i && signal.Due(seq) == (i <= 4 || i == 120));
    }
    series = {};
    ARMGT_CHECK(series.Next(539) == 1 && series.Next(573) == 1);
    for (unsigned i = 0; i < 6; ++i) composite.Add(i, hdr);
    ARMGT_CHECK(composite.count == composite.inputs.size());

    ARMGT_CHECK(!signal.Prepare(device, false) && !signal.Encode(cmd, screen, 480));
    [cmd commit];
    ARMGT_CHECK(dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)) == 0);
    ARMGT_CHECK(cmd.status == MTLCommandBufferStatusCompleted);
}
} // namespace

int main() {
    @autoreleasepool {
        TestProducerHistory();
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 77;
        Test(device);
        std::puts("[PASS] test_metal_direct_signal");
    }
}
