// Headless end-to-end Direct correctness test. All GCN, resources, vertex
// code and CPU results are authored here, independently of any game.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "fragment_cases.hpp"
#include <armgt/direct/air.hpp>
#include <armgt/direct/tools.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::validation;
using U = Word;
using Surface = std::array<Pixel, kSide * kSide>;
using Result = std::vector<Surface>;
constexpr auto kFormat = MTLPixelFormatRGBA32Float;
static_assert(sizeof(Pixel) == 16);

constexpr auto kVertex = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Plain { float4 position [[position]]; };
struct Interpolated {
    float4 position [[position]];
    float4 p0 [[user(locn0)]];
};
struct QuadInputs {
    float4 position [[position]];
    float4 p0 [[user(locn0)]];
    float4 p1 [[user(locn1)]];
};
inline float4 triangle(uint id) {
    float2 c=float2(float((id<<1u)&2u),float(id&2u));
    return float4(c*2.0f-1.0f,0.0f,1.0f);
}
vertex Plain direct_vs(uint id [[vertex_id]]) {
    return Plain{triangle(id)};
}
vertex Interpolated direct_interp_vs(uint id [[vertex_id]]) {
    float4 p=triangle(id);
    float2 uv=0.5f+float2(0.5f,-0.5f)*p.xy;
    return Interpolated{p,float4(uv,uv.x+uv.y,1.0f)};
}
vertex QuadInputs direct_quad_vs(uint id [[vertex_id]]) {
    float4 p=triangle(id);
    float2 uv=0.5f+float2(0.5f,-0.5f)*p.xy;
    return QuadInputs{p,float4(uv,uv.x+uv.y,1.0f),float4(2*uv.x-uv.y,0.0f,0.0f,0.0f)};
}
)MSL";

NSString* String(std::string_view view) {
    return [[NSString alloc] initWithBytes:view.data() length:view.size() encoding:NSUTF8StringEncoding];
}

void Diagnostic(const char* stage, const char* fixture, NSError* error) {
    const char* why = error.localizedDescription.UTF8String;
    std::fprintf(stderr, "FAIL %s %s: %.2048s\n", fixture, stage, why ? why : "no object returned");
}

id<MTLLibrary> SourceLibrary(id<MTLDevice> device, std::string_view source, const char* fixture) {
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO; // Only the pre-macOS 15 API is available.
#pragma clang diagnostic pop
    }
    NSError* error = nil;
    auto library = [device newLibraryWithSource:String(source) options:options error:&error];
    if (!library) Diagnostic("MSL library", fixture, error);
    return library;
}

id<MTLLibrary> AirLibrary(id<MTLDevice> device, const MetalTools& tools, const air::Module& module) {
    ToolLimits limits;
    limits.timeout = std::chrono::seconds(15);
    const auto built = tools.Assemble(module.ir, limits);
    if (!built) {
        std::fprintf(stderr, "FAIL AIR assembler/linker error=%u %.2048s\n",
                     unsigned(built.error), built.diagnostic.c_str());
        return nil;
    }
    // Default dispatch data storage owns a copy of the bytes.
    auto data = dispatch_data_create(built.bytes.data(), built.bytes.size(), nullptr,
                                     DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    if (!data) {
        std::fprintf(stderr, "FAIL AIR dispatch data\n");
        return nil;
    }
    NSError* error = nil;
    auto library = [device newLibraryWithData:data error:&error];
    if (!library) Diagnostic("AIR library", "batch", error);
    return library;
}

id<MTLTexture> Texture(id<MTLDevice> device, MTLTextureUsage usage) {
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormat
                               width:kSide height:kSide mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = usage;
    return [device newTextureWithDescriptor:desc];
}

struct Inputs {
    id<MTLTexture> texture = nil;
    id<MTLSamplerState> sampler = nil;
    id<MTLBuffer> buffer = nil;

    bool Init(id<MTLDevice> device) {
        texture = Texture(device, MTLTextureUsageShaderRead);
        if (!texture) return false;
        Surface pixels;
        for (U y = 0; y < kSide; ++y)
            for (U x = 0; x < kSide; ++x) pixels[y * kSide + x] = Texel(x, y);
        [texture replaceRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0
                     withBytes:pixels.data() bytesPerRow:sizeof(Pixel) * kSide];
        auto desc = [MTLSamplerDescriptor new];
        desc.normalizedCoordinates = YES;
        desc.minFilter = desc.magFilter = MTLSamplerMinMagFilterNearest;
        desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
        desc.sAddressMode = desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        sampler = [device newSamplerStateWithDescriptor:desc];
        // The last eight records are physically present but outside the
        // logical descriptor. Distinct poison ensures a missing guard fails.
        std::array<Pixel, kSide> rows;
        for (U i = 0; i < kSide; ++i)
            rows[i] = i < kRecords ? Record(i) : Pixel{23, 29, 31, 37};
        buffer = [device newBufferWithBytes:rows.data() length:sizeof(rows)
                             options:MTLResourceStorageModeShared];
        return sampler && buffer;
    }

    void Bind(id<MTLRenderCommandEncoder> encoder, const Fixture& f, const FragmentInfo& info) const {
        auto params = f.params;
        for (const auto& b : info.bindings) {
            switch (b.resource.kind) {
            case ResourceKind::Image:
                [encoder setFragmentTexture:texture atIndex:b.slot];
                break;
            case ResourceKind::Sampler:
                [encoder setFragmentSamplerState:sampler atIndex:b.slot];
                break;
            case ResourceKind::Buffer:
                params.bytes[b.slot] = kRecords * sizeof(Pixel);
                params.stride[b.slot] = sizeof(Pixel);
                [encoder setFragmentBuffer:buffer offset:0 atIndex:b.slot];
                break;
            case ResourceKind::RootMemory: {
                // A nonzero value with bit zero clear distinguishes LG_U32 from BITCMP1.
                const U flag=f.id==Case::InterpolatedQuad ? 2u : 0u;
                [encoder setFragmentBytes:&flag length:sizeof(flag) atIndex:b.slot];
                break;
            }
            }
        }
        if (info.uses_parameters)
            [encoder setFragmentBytes:&params length:sizeof(params) atIndex:0];
    }
};

struct Renderer {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLFunction> vertex = nil;
    id<MTLFunction> interpolated = nil;
    id<MTLFunction> quad = nil;
    Inputs inputs;

    bool Init(id<MTLDevice> dev) {
        device = dev;
        queue = [device newCommandQueue];
        auto library = SourceLibrary(device, kVertex, "vertex");
        vertex = [library newFunctionWithName:@"direct_vs"];
        interpolated = [library newFunctionWithName:@"direct_interp_vs"];
        quad = [library newFunctionWithName:@"direct_quad_vs"];
        return queue && vertex && interpolated && quad && inputs.Init(device);
    }

    bool Draw(const char* path, const Fixture& f, const FragmentInfo& info, id<MTLLibrary> library,
              std::string_view entry, Result& pixels) const {
        auto descriptor = [MTLRenderPipelineDescriptor new];
        descriptor.vertexFunction = (UsesQuadInputs(f.id) || UsesMaskedQuad(f.id)) ? quad :
                                    f.id == Case::Interpolate ? interpolated : vertex;
        descriptor.fragmentFunction = [library newFunctionWithName:String(entry)];
        if (!descriptor.fragmentFunction) {
            std::fprintf(stderr, "FAIL %s %s missing entry %.*s\n", f.name, path,
                         int(entry.size()), entry.data());
            return false;
        }
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        for (U i = 0; i < f.attachments; ++i) {
            descriptor.colorAttachments[i].pixelFormat = kFormat;
            auto attachment = pass.colorAttachments[i];
            attachment.texture = Texture(device, MTLTextureUsageRenderTarget);
            if (!attachment.texture) return false;
            attachment.loadAction = MTLLoadActionClear;
            attachment.storeAction = MTLStoreActionStore;
            attachment.clearColor = MTLClearColorMake(kClear[0], kClear[1], kClear[2], kClear[3]);
        }
        NSError* error = nil;
        auto pso = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
        if (!pso) {
            Diagnostic(path, f.name, error);
            return false;
        }
        auto command = [queue commandBuffer];
        command.label = String(f.name);
        auto enc = [command renderCommandEncoderWithDescriptor:pass];
        if (!enc) return false;
        [enc setRenderPipelineState:pso];
        inputs.Bind(enc, f, info);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        auto done = dispatch_semaphore_create(0);
        [command addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
        [command commit];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 15 * NSEC_PER_SEC)) != 0) {
            std::fprintf(stderr, "FAIL %s %s timed out\n", f.name, path);
            return false;
        }
        if (command.status != MTLCommandBufferStatusCompleted) {
            Diagnostic(path, f.name, command.error);
            return false;
        }
        pixels.resize(f.attachments);
        for (U i = 0; i < f.attachments; ++i) {
            for (auto& p : pixels[i]) p.fill(std::numeric_limits<float>::quiet_NaN());
            [pass.colorAttachments[i].texture getBytes:pixels[i].data()
                         bytesPerRow:sizeof(Pixel) * kSide
                          fromRegion:MTLRegionMake2D(0, 0, kSide, kSide) mipmapLevel:0];
        }
        return true;
    }
};


struct Checks {
    std::size_t pixels{}, mismatches{}, surfaces{};
    bool Compare(const Fixture& f, const char* label, const Result& output,
                 const Result* reference = nullptr) {
        if (output.size() != f.attachments || (reference && reference->size() != f.attachments))
            return false;
        const auto before = mismatches;
        // The ALU and resource controls are exactly representable in binary32.
        // Only raster interpolation permits a small absolute error.
        const bool interpolated = f.id == Case::Interpolate ||
                                  ((f.id == Case::InterpolatedQuad || UsesMaskedQuad(f.id)) && !reference);
        const float tolerance = interpolated ? 2e-6f : 0.0f;
        for (U target = 0; target < f.attachments; ++target) {
            ++surfaces;
            for (U y = 0; y < kSide; ++y) {
                for (U x = 0; x < kSide; ++x) {
                    const U at = y * kSide + x;
                    const auto expected = reference ? (*reference)[target][at] : Expected(f.id, target, x, y);
                    const auto actual = output[target][at];
                    ++pixels;
                    for (U c = 0; c < 4; ++c) {
                        if (std::isfinite(actual[c]) && std::isfinite(expected[c]) &&
                            std::fabs(actual[c] - expected[c]) <= tolerance) continue;
                        if (mismatches == before)
                            std::fprintf(stderr, "FAIL %s %s MRT%u (%u,%u) %c expected=%.9g got=%.9g\n",
                                         f.name, label, target, x, y, "rgba"[c], expected[c], actual[c]);
                        ++mismatches;
                        break;
                    }
                }
            }
        }
        return mismatches == before;
    }
    void Print(const char* label) const {
        std::printf("%s surfaces=%zu pixels=%zu mismatches=%zu\n", label, surfaces, pixels, mismatches);
    }
};

bool Preflight(const std::vector<Fixture>& cases, std::vector<Fragment>& msl, air::Module& module) {
    std::vector<air::Request> requests;
    for (const auto& f : cases) {
        msl.push_back(CompileFragment(f.program, f.state));
        requests.push_back({f.program, f.state});
    }
    module = air::Build(requests);
    if (module.entries.size() != cases.size()) {
        std::fprintf(stderr, "FAIL AIR count=%zu cases=%zu\n", module.entries.size(), cases.size());
        return false;
    }
    bool ok = true;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto& f = cases[i];
        const auto& a = module.entries[i];
        if (!msl[i] || !ValidInterface(f, msl[i]) || a.name.empty() || !ValidInterface(f, a) ||
            !SameInterface(msl[i], a)) {
            const auto& s = msl[i];
            std::fprintf(stderr, "FAIL %s MSL error=%u pc=%u %s AIR error=%u pc=%u %s "
                                 "outputs=%x/%x resources=%zu/%zu params=%d/%d\n",
                         f.name, unsigned(s.failure), s.error_pc, s.reason.c_str(),
                         unsigned(a.failure), a.error_pc, a.reason.c_str(), s.outputs, a.outputs,
                         s.bindings.size(), a.bindings.size(), int(s.uses_parameters), int(a.uses_parameters));
            ok = false;
        }
    }
    if (ok && module) std::printf("PASS CPU compilation and binding checks cases=%zu\n", cases.size());
    return ok && bool(module);
}

int Run(bool check_only) {
    const auto cases = Cases();
    std::vector<Fragment> sources;
    air::Module module;
    if (!Preflight(cases, sources, module)) return 1;
    if (check_only) return 0;

    auto device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory) {
        std::fprintf(stderr, "SKIP headless readback needs a unified-memory Metal device\n");
        return 77;
    }
    std::printf("device=%s target=%ux%u RGBA32Float\n", device.name.UTF8String, kSide, kSide);
    Renderer render;
    if (!render.Init(device)) {
        std::fprintf(stderr, "FAIL Metal vertex setup or resources\n");
        return 1;
    }

    bool failed = false;
    id<MTLLibrary> binary = nil;
    if (@available(macOS 27.2, *)) {
        if (auto tools = MetalTools::Discover()) {
            binary = AirLibrary(device, *tools, module);
            if (!binary) failed = true;
        } else {
            std::fprintf(stderr, "SKIP AIR Apple Metal assembler or linker unavailable\n");
        }
    } else {
        std::fprintf(stderr, "SKIP AIR requires macOS 27.2 or later\n");
    }
    Checks msl, ir, cross;
    unsigned skipped = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        @autoreleasepool {
            const auto& f = cases[i];
            if ((f.id == Case::Interpolate || UsesMaskedQuad(f.id) || UsesQuadInputs(f.id)) &&
                !device.supportsShaderBarycentricCoordinates) {
                std::fprintf(stderr, "SKIP %s unsupported barycentrics\n", f.name);
                ++skipped;
                continue;
            }
            const auto& a = module.entries[i];
            Result msl_pixels, air_pixels;
            auto source = SourceLibrary(device, sources[i].msl, f.name);
            const bool have_msl = source && render.Draw("MSL", f, sources[i], source, kFragmentEntry, msl_pixels);
            const bool have_air = binary && render.Draw("AIR", f, a, binary, a.name, air_pixels);
            const bool s = have_msl && msl.Compare(f, "MSL/CPU", msl_pixels);
            const bool b = have_air && ir.Compare(f, "AIR/CPU", air_pixels);
            const bool c = have_msl && have_air && cross.Compare(f, "AIR/MSL", air_pixels, &msl_pixels);
            const bool ok = s && (!binary || (b && c));
            std::printf("%s %s MSL=%s AIR=%s targets=%u\n", ok ? "PASS" : "FAIL", f.name,
                        s ? "pass" : "fail", !binary ? "unavailable" : b ? "pass" : "fail", f.attachments);
            if (!ok) failed = true;
        }
    }
    msl.Print("MSL/CPU");
    if (binary) {
        ir.Print("AIR/CPU");
        cross.Print("AIR/MSL");
    }
    if (failed) return 1;
    if (!binary || skipped) return 77;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--check")) {
        std::fprintf(stderr, "usage: test_direct_fragment_metal [--check]\n");
        return 2;
    }
    @autoreleasepool {
        return Run(argc == 2);
    }
}
