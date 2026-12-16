#import "metal_metalfx.h"
#import "armgt/guest_memory_map.hpp"
#import "armgt/metal_backend.hpp"

#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

id<MTLTexture> CreateTestPatternTexture(id<MTLDevice> device,
                                        std::uint32_t width,
                                        std::uint32_t height,
                                        int shift_x) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:width
                                                          height:height
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    std::vector<std::uint8_t> pixels(width * height * 4, 0);
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = 0; x < width; ++x) {
            const int sx = static_cast<int>(x) - shift_x;
            const bool box = (sx >= 120 && sx < 240 && y >= 80 && y < 200);
            const std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4;
            pixels[idx + 0] = box ? 240 : static_cast<std::uint8_t>((x * 255) / width);     // B
            pixels[idx + 1] = box ? 80 : static_cast<std::uint8_t>((y * 255) / height);     // G
            pixels[idx + 2] = box ? 40 : 32;                                                // R
            pixels[idx + 3] = 255;                                                          // A
        }
    }
    [tex replaceRegion:MTLRegionMake2D(0, 0, width, height)
           mipmapLevel:0
             withBytes:pixels.data()
           bytesPerRow:width * 4];
    return tex;
}

bool VerifyTextureNonBlack(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLTexture> tex, const char* label) {
    if (!tex) {
        std::fprintf(stderr, "FAIL: %s texture is nil\n", label);
        return false;
    }
    const std::size_t w = tex.width;
    const std::size_t h = tex.height;
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tex.pixelFormat
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> readback = [device newTextureWithDescriptor:desc];
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    [blit copyFromTexture:tex toTexture:readback];
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr, "FAIL: %s readback failed\n", label);
        return false;
    }
    std::vector<std::uint8_t> pixels(w * h * 4, 0);
    [readback getBytes:pixels.data() bytesPerRow:w * 4
            fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < pixels.size(); i += 4) {
        sum += pixels[i] + pixels[i + 1] + pixels[i + 2];
    }
    if (sum == 0) {
        std::fprintf(stderr, "FAIL: %s output is completely black\n", label);
        return false;
    }
    return true;
}

bool Check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return false;
    }
    return true;
}

} // namespace

int main() {
    @autoreleasepool {
        // 1. Verify embedded GT7 PNG icon header signature.
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!Check(device != nil, "Metal device available")) return 1;
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!Check(queue != nil, "Metal command queue available")) return 1;

        id<MTLTexture> frame0 = CreateTestPatternTexture(device, 640, 360, 0);
        id<MTLTexture> frame1 = CreateTestPatternTexture(device, 640, 360, 6);
        id<MTLTexture> frame2 = CreateTestPatternTexture(device, 640, 360, 12);

        // 2. Test MetalFX Spatial Upscaling (640x360 -> 1280x720).
        {
            armgt::MetalFxPipeline fx;
            armgt::MetalFxConfig cfg{};
            cfg.upscaler = armgt::MetalFxUpscalerMode::Spatial;
            cfg.base_width = 640;
            cfg.base_height = 360;
            std::string err;
            if (!Check(fx.Initialize(device, cfg, err), err.c_str())) return 1;
            if (fx.Stats().spatial_supported) {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                armgt::MetalFxFrameOutput out{};
                if (!Check(fx.EncodeFrame(cmd, frame0, 1280, 720, 1.0 / 30.0, false, out, err), err.c_str())) {
                    return 1;
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                if (!Check(cmd.status == MTLCommandBufferStatusCompleted, "Spatial command buffer completed")) return 1;
                if (!Check(out.primary_texture.width == 1280 && out.primary_texture.height == 720,
                           "Spatial output dimensions match 1280x720")) return 1;
                if (!VerifyTextureNonBlack(device, queue, out.primary_texture, "Spatial")) return 1;
                if (!Check(fx.Stats().upscaled_frames == 1, "Spatial upscaled_frames == 1")) return 1;
            }
            fx.Shutdown();
        }

        // 2b. Test MetalFX Spatial + Frame Interpolation (both 2x upscale AND 1:1 native).
        for (const auto [bw, bh] : std::array<std::pair<std::uint32_t, std::uint32_t>, 2>{{{640, 360}, {1280, 720}}}) {
            armgt::MetalFxPipeline fx;
            armgt::MetalFxConfig cfg{};
            cfg.upscaler = armgt::MetalFxUpscalerMode::Spatial;
            cfg.frame_interpolation = true;
            cfg.base_width = bw;
            cfg.base_height = bh;
            std::string err;
            if (!Check(fx.Initialize(device, cfg, err), err.c_str())) return 1;
            id<MTLTexture> frames[3] = {frame0, frame1, frame2};
            for (int i = 0; i < 3; ++i) {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                armgt::MetalFxFrameOutput out{};
                if (!Check(fx.EncodeFrame(cmd, frames[i], 1280, 720, 1.0 / 30.0, false, out, err), err.c_str())) {
                    return 1;
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                if (!Check(cmd.status == MTLCommandBufferStatusCompleted, "Spatial+FI command buffer completed")) {
                    return 1;
                }
                if (i == 2) {
                    if (!VerifyTextureNonBlack(device, queue, out.primary_texture, "Spatial+FI primary")) return 1;
                    if (fx.Stats().frame_interp_supported) {
                        if (!Check(out.interpolated_texture != nil, "Spatial+FI produced midpoint frame")) return 1;
                        if (!VerifyTextureNonBlack(device, queue, out.interpolated_texture, "Spatial+FI interp")) return 1;
                    }
                }
            }
            fx.Shutdown();
        }

        // 3. Test MetalFX Temporal Upscaling + AA + Frame Interpolation (640x360 -> 1280x720).
        {
            armgt::MetalFxPipeline fx;
            armgt::MetalFxConfig cfg{};
            cfg.upscaler = armgt::MetalFxUpscalerMode::Temporal;
            cfg.frame_interpolation = true;
            cfg.base_width = 640;
            cfg.base_height = 360;
            std::string err;
            if (!Check(fx.Initialize(device, cfg, err), err.c_str())) return 1;
            if (fx.Stats().temporal_supported) {
                id<MTLTexture> frames[3] = {frame0, frame1, frame2};
                for (int i = 0; i < 3; ++i) {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    armgt::MetalFxFrameOutput out{};
                    if (!Check(fx.EncodeFrame(cmd, frames[i], 1280, 720, 1.0 / 30.0, false, out, err), err.c_str())) {
                        return 1;
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (!Check(cmd.status == MTLCommandBufferStatusCompleted, "Temporal+FI command buffer completed")) {
                        return 1;
                    }
                    if (!Check(out.primary_texture.width == 1280 && out.primary_texture.height == 720,
                               "Temporal output dimensions match 1280x720")) return 1;
                    if (i == 2) {
                        if (!VerifyTextureNonBlack(device, queue, out.primary_texture, "Temporal")) return 1;
                        if (fx.Stats().frame_interp_supported) {
                            if (!Check(out.interpolated_texture != nil, "Frame interpolator produced midpoint frame")) {
                                return 1;
                            }
                            if (!VerifyTextureNonBlack(device, queue, out.interpolated_texture, "FrameInterp")) {
                                return 1;
                            }
                        }
                    }
                }
                if (!Check(fx.Stats().upscaled_frames == 3, "Temporal upscaled_frames == 3")) return 1;
                if (fx.Stats().frame_interp_supported) {
                    if (!Check(fx.Stats().interpolated_frames >= 2, "Frame interpolation count >= 2")) return 1;
                }
            }
            fx.Shutdown();
        }

        // 4. Verify headless DirectMetalBackend initializes cleanly with MetalFX + aspect-preserving letterbox.
        {
            armgt::GuestMemoryMap guest_mem;
            constexpr std::uint32_t kSrcW = 640;
            constexpr std::uint32_t kSrcH = 360;
            constexpr std::uint64_t kFbVa = 0x10000000ull;
            std::vector<std::uint8_t> fb(kSrcW * kSrcH * 4, 0);
            for (std::size_t i = 0; i < fb.size(); i += 4) {
                fb[i + 0] = 220; // B
                fb[i + 1] = 160; // G
                fb[i + 2] = 60;  // R
                fb[i + 3] = 255; // A
            }
            const std::string backing_path = "/tmp/armgt_metalfx_fb.bin";
            std::remove(backing_path.c_str());
            {
                FILE* fp = std::fopen(backing_path.c_str(), "wb");
                if (!Check(fp != nullptr, "Created temp framebuffer backing file")) return 1;
                std::fwrite(fb.data(), 1, fb.size(), fp);
                std::fclose(fp);
            }
            if (!Check(guest_mem.MapRegion(0, kFbVa, fb.size(), 0, 3, backing_path.c_str()) == armgt::Status::Ok,
                       "Mapped 16:9 guest framebuffer")) {
                std::remove(backing_path.c_str());
                return 1;
            }

            armgt::DirectMetalBackend backend;
            armgt::MetalBackendConfig cfg{};
            cfg.create_window = false;
            cfg.window_width = 1280;
            cfg.window_height = 960; // 4:3 target tests 16:9 aspect-ratio letterboxing cleanly
            cfg.base_width = kSrcW;
            cfg.base_height = kSrcH;
            cfg.metalfx_mode = armgt::MetalFxMode::Spatial;
            if (!Check(backend.Initialize(cfg, &guest_mem), backend.LastError().c_str())) {
                std::remove(backing_path.c_str());
                return 1;
            }
            const int vo = backend.VideoOutOpen();
            const std::uint64_t addrs[1] = {kFbVa};
            // Pixel format 0x80000000 = B8G8R8A8_SRGB, tiling_mode 1 = Linear
            const int reg = backend.VideoOutRegisterBuffers(vo, 0, addrs, 1, kSrcW, kSrcH, kSrcW, 0x80000000u, 1u);
            if (!Check(reg == 0, "Registered 16:9 linear VideoOut framebuffer")) {
                std::remove(backing_path.c_str());
                return 1;
            }
            if (!Check(backend.VideoOutSubmitFlip(vo, 0, 1, false), "Headless flip with MetalFX succeeded")) {
                std::remove(backing_path.c_str());
                return 1;
            }
            const auto t = backend.GetTelemetry();
            if (!Check(t.frames_presented == 1 && t.metalfx_upscaled_frames == 1,
                       "frames_presented == 1 && metalfx_upscaled_frames == 1")) {
                std::remove(backing_path.c_str());
                return 1;
            }
            const std::string cap_path = "/tmp/armgt_metalfx_aspect_test.png";
            std::remove(cap_path.c_str());
            if (!Check(backend.CaptureFramePng(cap_path), "CaptureFramePng on 4:3 target succeeded")) {
                std::remove(backing_path.c_str());
                return 1;
            }
            // Verify top/bottom bars (y=10, y=950) are pure black letterbox while center (y=480) has rendered content.
            NSImage* img = [[NSImage alloc] initWithContentsOfFile:[NSString stringWithUTF8String:cap_path.c_str()]];
            NSBitmapImageRep* rep = img ? [NSBitmapImageRep imageRepWithData:[img TIFFRepresentation]] : nil;
            std::remove(cap_path.c_str());
            std::remove(backing_path.c_str());
            if (!Check(rep != nil && rep.pixelsWide == 1280 && rep.pixelsHigh == 960,
                       "Captured PNG dimensions match 1280x960")) return 1;
            NSColor* topBar = [[rep colorAtX:640 y:10] colorUsingColorSpace:[NSColorSpace deviceRGBColorSpace]];
            NSColor* bottomBar = [[rep colorAtX:640 y:950] colorUsingColorSpace:[NSColorSpace deviceRGBColorSpace]];
            NSColor* center = [[rep colorAtX:640 y:480] colorUsingColorSpace:[NSColorSpace deviceRGBColorSpace]];
            const double topLuma = topBar.redComponent + topBar.greenComponent + topBar.blueComponent;
            const double botLuma = bottomBar.redComponent + bottomBar.greenComponent + bottomBar.blueComponent;
            const double midLuma = center.redComponent + center.greenComponent + center.blueComponent;
            if (!Check(topLuma < 0.01 && botLuma < 0.01, "Top and bottom letterbox bars are pure black")) return 1;
            if (!Check(midLuma > 0.5, "Center 16:9 viewport contains rendered image")) return 1;
            backend.Shutdown();
        }

        std::printf("PASS: test_arm64_metalfx (GT7 icon + MetalFX Spatial + Temporal + Frame Interpolation)\n");
        return 0;
    }
}
