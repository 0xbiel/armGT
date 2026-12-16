// Headless regression for the opt-in packed RG16F blend. All shader inputs
// and expected colors are synthetic and never use guest assets.
#include "metal_direct_cache.h"
#include "test_check.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_graphics_pm4.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <string_view>

namespace {
using namespace armgt;
using namespace armgt::metal;
using U = std::uint32_t;
constexpr U width = 16, height = 8;
using Pixels = std::array<U, width * height>;
using Pair = std::array<Pixels, 2>;

constexpr char source[] = R"MSL(
#include <metal_stdlib>
using namespace metal;
vertex float4 triangle(uint i [[vertex_id]]) {
    return float4(float2(uint2((i << 1) & 2, i & 2)) * 2.0f - 1.0f, 0, 1);
}
struct Out { float4 a [[color(0)]]; float4 b [[color(1)]]; };
fragment Out reference() {
    Out o{};
    o.a = float4(0.125f, 0.25f, 0.25f, 0.5f);
    o.b.x = 0.25f;
    o.b.y = -0.125f;
    return o;
}
)MSL";

MetalRasterColorLayout Layout() {
    MetalRasterColorLayout colors{};
    colors[0] = {MTLPixelFormatRG11B10Float, {0x60010501, 0x18, 15}};
    colors[1] = {MTLPixelFormatRG16Float, {0x60010501, 0x14, 3}};
    return colors;
}

MetalDirectAir Compile() {
    GuestMemoryMap map;
    MetalShaderInputMemory memory(map);
    MetalGuestDraw draw{};
    auto& s = draw.state;
    s.programs[unsigned(MetalGuestGraphicsStage::Vs)].words[0] = 256;
    s.programs[unsigned(MetalGuestGraphicsStage::Ps)].words[0] = 512;
    s.primitive = 4;
    s.shaders.color_control = 0xcc0010;
    s.color_target_mask = 0xff;
    s.shaders.color_shader_mask = 0x3f;
    s.color_export = 0x44;
    s.shaders.color_info[0] = s.ColorTarget(0).info = 0x42718;
    s.shaders.color_info[1] = s.ColorTarget(1).info = 0x40714;
    s.shaders.blend_control[0] = s.shaders.blend_control[1] = 0x60010501;
    constexpr auto exp = [](U target, U enable, U flags) {
        return (62u << 26) | (flags << 10) | (target << 4) | enable;
    };
    constexpr U end = 0xbf810000;
    constexpr std::array vs{exp(12, 15, 2), 0x03020100u, end};
    // Packed half2 constants for RG0, BA0, RG1. No BA1 source exists.
    constexpr std::array ps{0x7e0002ffu, 0x34003000u, 0x7e0202ffu, 0x38003400u,
                            0x7e0402ffu, 0xb0003400u, exp(1, 3, 5), 2u, exp(0, 15, 3), 0x100u, end};
    std::string error;
    const auto link = BuildDirectLink(memory, draw, vs, ps, {.allow_rg_zero_alpha = true}, error);
    ARMGT_CHECK(link && link->rg_zero_alpha && MatchesDirectLink(*link, memory, draw));
    const MetalDirectInputs inputs{&memory, std::make_shared<const DirectLink>(*link)};
    ARMGT_CHECK(!CompileMetalDirectFragment(ps, s, error));
    auto bad = ps;
    bad[6] = exp(1, 15, 5);
    ARMGT_CHECK(!CompileMetalDirectFragment(bad, s, error, inputs));
    auto stage = CompileMetalDirectFragment(ps, s, error, inputs);
    ARMGT_CHECK(stage && stage->Valid() && stage->link == inputs.link && stage->Outputs() == 3);
    const auto key = [&](const MetalRasterColorLayout& colors) {
        return DirectPipelineKey::Make(vs, *stage, colors, MTLPixelFormatInvalid, false, false);
    };
    const auto valid = key(Layout());
    ARMGT_CHECK(valid && valid->rg_zero_alpha && valid->air);
    auto changed = Layout();
    changed[1].state.blend ^= 1;
    ARMGT_CHECK(!key(changed));
    changed = Layout();
    changed[1].format = MTLPixelFormatRGBA16Float;
    ARMGT_CHECK(!key(changed));
    return std::get<MetalDirectAir>(std::move(stage->code));
}

// All values are exactly representable. The positive 11/10-bit floats
// have the same exponent bias as half with 6/5 explicit mantissa bits.
Pair Pattern(bool blended) {
    Pair p{};
    const auto half = [](float f) { return U(std::bit_cast<std::uint16_t>(_Float16(f))); };
    for (U i = 0; i < width * height; ++i) {
        const float x = float(i % width + 1) / 16, y = float(i / width + 1) / 16;
        const float z = float(i % 8 + 1) / 8;
        const U r = half(blended ? 0.125f + x * 0.5f : x);
        const U g = half(blended ? 0.25f + y * 0.5f : y);
        const U b = half(blended ? 0.25f + z * 0.5f : z);
        p[0][i] = (r >> 4) | ((g >> 4) << 11) | ((b >> 5) << 22);
        p[1][i] = half(blended ? 0.25f + x : x) | (half(blended ? -0.125f - y : -y) << 16);
    }
    return p;
}

Pair Draw(id<MTLCommandQueue> queue, id<MTLFunction> vs, id<MTLFunction> fs) {
    auto pipeline = [MTLRenderPipelineDescriptor new];
    pipeline.vertexFunction = vs;
    pipeline.fragmentFunction = fs;
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    const auto colors = Layout();
    const auto region = MTLRegionMake2D(0, 0, width, height);
    auto pixels = Pattern(false);
    for (U i = 0; i < 2; ++i) {
        auto dst = pipeline.colorAttachments[i];
        dst.pixelFormat = colors[i].format;
        const auto& c = colors[i].state;
        std::string error;
        ARMGT_CHECK(SetMetalColorBlend(dst, c.blend, c.info, c.write_mask, error));
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dst.pixelFormat
            width:width height:height mipmapped:NO];
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageRenderTarget;
        auto a = pass.colorAttachments[i];
        a.texture = [queue.device newTextureWithDescriptor:d];
        ARMGT_CHECK(a.texture);
        [a.texture replaceRegion:region mipmapLevel:0 withBytes:pixels[i].data() bytesPerRow:width * 4];
        a.loadAction = MTLLoadActionLoad;
        a.storeAction = MTLStoreActionStore;
    }
    NSError* error = nil;
    auto pso = [queue.device newRenderPipelineStateWithDescriptor:pipeline error:&error];
    if (!pso) std::fprintf(stderr, "Blend pipeline failed %s\n", error.localizedDescription.UTF8String);
    ARMGT_CHECK(pso);
    auto cmd = [queue commandBuffer];
    auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
    ARMGT_CHECK(enc);
    [enc setRenderPipelineState:pso];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    ARMGT_CHECK(cmd.status == MTLCommandBufferStatusCompleted);
    for (U i = 0; i < 2; ++i)
        [pass.colorAttachments[i].texture getBytes:pixels[i].data() bytesPerRow:width * 4
                                        fromRegion:region mipmapLevel:0];
    return pixels;
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const auto air = Compile();
        if (argc == 2 && std::string_view(argv[1]) == "--cpu-only") {
            std::puts("Direct packed RG16F CPU preparation and key guards passed");
            return 0;
        }
        if (!MetalDirectAvailable()) return 77;
        auto device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return 77;
        auto queue = [device newCommandQueue];
        NSError* error = nil;
        auto ref = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:nil error:&error];
        if (!ref) std::fprintf(stderr, "Reference MSL failed %s\n", error.localizedDescription.UTF8String);
        auto vs = [ref newFunctionWithName:@"triangle"];
        auto fs = [ref newFunctionWithName:@"reference"];
        std::string reason;
        auto direct = LoadMetalDirectFunction(device, air, reason);
        if (!direct) std::fprintf(stderr, "Direct AIR failed %s\n", reason.c_str());
        ARMGT_CHECK(queue && vs && fs && direct);
        const auto reference = Draw(queue, vs, fs);
        const auto actual = Draw(queue, vs, direct);
        const auto expected = Pattern(true);
        for (U target = 0; target < 2; ++target) {
            for (U i = 0; i < width * height; ++i) {
                const auto a = actual[target][i], b = reference[target][i], c = expected[target][i];
                if (a == b && b == c) continue;
                std::fprintf(stderr, "target=%u x=%u y=%u AIR=%08x MSL=%08x CPU=%08x\n",
                             target, i % width, i / width, a, b, c);
                return 1;
            }
        }
        std::printf("Direct RG11B10F + RG16F matched reference and CPU at %u pixels per target\n", width * height);
    }
}
