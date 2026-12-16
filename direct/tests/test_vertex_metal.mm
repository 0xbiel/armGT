// Native Direct VS vs independently authored control VS and analytic CPU
// rasterization. The native pipeline receives no control vertices or shim.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "vertex_cases.hpp"
#include <armgt/direct/tools.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::vertex_test;
using Surface = std::array<Pixel, kPixels>;
using Outputs = std::vector<Surface>;
constexpr auto kFormat = MTLPixelFormatRGBA32Float;

constexpr auto kControl = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct VertexRow { float4 clip; float4 attr; };
struct RefOut {
    float4 position [[position, invariant]];
    float4 colour [[user(locn0)]];
};
struct SliceOut {
    float4 position [[position, invariant]];
    uint layer [[render_target_array_index]];
};
vertex RefOut reference_vs(uint id [[vertex_id]], constant VertexRow* rows [[buffer(0)]]) {
    return {rows[id].clip, rows[id].attr};
}
vertex SliceOut reference_layer(uint id [[vertex_id]], constant VertexRow* rows [[buffer(0)]],
                                constant uint& layer [[buffer(1)]]) {
    return {rows[id].clip, layer};
}
struct Targets {
    float4 colour [[color(0)]];
    float4 geometry [[color(1)]];
};
inline Targets probe(float4 p, float4 c) {
    return {c,float4(p.xy/32.0f,p.zw)};
}
fragment Targets constant_fs(float4 p [[position]]) {
    return probe(p,float4(0.25f,0.0f,0.75f,1.0f));
}
struct Regular {
    float4 p [[position]];
    float4 rgba [[user(locn0)]];
};
fragment Targets varying_fs(Regular in [[stage_in]]) {
    return probe(in.p,in.rgba);
}
struct Sparse {
    float4 p [[position]];
    float4 x [[user(locn3)]];
    float4 y [[user(locn5)]];
};
fragment Targets sparse_fs(Sparse in [[stage_in]]) {
    // Unwritten sparse components should be initialized by the VS.
    bool cleared = all(in.x.xy == 0.0f) && all(in.y.yzw == 0.0f);
    return probe(in.p,float4(in.x.zw/255.0f,in.y.x,cleared?1.0f:0.0f));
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

id<MTLLibrary> AirLibrary(id<MTLDevice> device, const MetalTools& tools, const air::VertexModule& module) {
    ToolLimits limits;
    limits.timeout = std::chrono::seconds(15);
    const auto built = tools.Assemble(module.ir, limits);
    if (!built) {
        std::fprintf(stderr, "FAIL AIR assembler/linker error=%u %.2048s\n", unsigned(built.error),
                     built.diagnostic.c_str());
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

struct Renderer {
    id<MTLDevice> device{};
    id<MTLCommandQueue> queue{};
    id<MTLLibrary> control{};

    bool Init(id<MTLDevice> d) {
        device = d;
        queue = [device newCommandQueue];
        control = SourceLibrary(device, kControl, "reference-vs");
        return queue && control;
    }

    id<MTLRenderPipelineState> Pipeline(const Fixture& f, id<MTLLibrary> library,
                                        const air::VertexEntry* entry) const {
        NSString* vertex = entry                   ? String(entry->name)
                           : f.kind == Case::Layer ? @"reference_layer"
                                                   : @"reference_vs";
        NSString* fragment = (f.kind == Case::Layer || (entry && f.kind == Case::Pm4)) ? @"constant_fs"
                             : (entry && f.kind == Case::Sparse)                       ? @"sparse_fs"
                                                                                       : @"varying_fs";
        auto descriptor = [MTLRenderPipelineDescriptor new];
        descriptor.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        descriptor.vertexFunction = [library newFunctionWithName:vertex];
        descriptor.fragmentFunction = [control newFunctionWithName:fragment];
        if (!descriptor.vertexFunction || descriptor.vertexFunction.functionType != MTLFunctionTypeVertex ||
            !descriptor.fragmentFunction ||
            descriptor.fragmentFunction.functionType != MTLFunctionTypeFragment) {
            std::fprintf(stderr, "FAIL %s function lookup %s %s\n", f.name, vertex.UTF8String,
                         fragment.UTF8String);
            return nil;
        }
        descriptor.colorAttachments[0].pixelFormat = kFormat;
        descriptor.colorAttachments[1].pixelFormat = kFormat;
        NSError* error = nil;
        auto state = [device newRenderPipelineStateWithDescriptor:descriptor error:&error];
        if (!state) Diagnostic(entry ? "native PSO" : "reference PSO", f.name, error);
        return state;
    }

    bool Draw(const Fixture& f, const Frame& frame, const air::VertexEntry* native,
              id<MTLRenderPipelineState> state, Outputs& pixels) const {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto texture = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:kFormat
                                                                          width:kSide
                                                                         height:kSide
                                                                      mipmapped:NO];
        texture.usage = MTLTextureUsageRenderTarget;
        texture.storageMode = MTLStorageModeShared;
        if (f.Layers() > 1) {
            pass.renderTargetArrayLength = f.Layers();
            texture.textureType = MTLTextureType2DArray;
            texture.arrayLength = f.Layers();
        }
        for (U i = 0; i < 2; ++i) {
            auto attachment = pass.colorAttachments[i];
            attachment.texture = [device newTextureWithDescriptor:texture];
            if (!attachment.texture) return false;
            attachment.loadAction = MTLLoadActionClear;
            attachment.storeAction = MTLStoreActionStore;
            attachment.clearColor = MTLClearColorMake(kClear[0], kClear[1], kClear[2], kClear[3]);
        }

        const std::array<std::uint16_t, 6> indices{
            65535, frame.indices[0], frame.indices[1], frame.indices[2], frame.indices[3], 65535};
        auto index_buffer = [device newBufferWithBytes:indices.data()
                                                length:sizeof(indices)
                                               options:MTLResourceStorageModeShared];
        if (!index_buffer || !state) return false;
        std::optional<BindingPlan> plan;
        id<MTLBuffer> raw = nil;
        if (native) {
            plan = Bind(f, frame, *native);
            if (!plan) return false;
            if (!plan->resources.empty()) {
                raw = [device newBufferWithBytes:frame.data.data()
                                          length:frame.data.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
                if (!raw) return false;
                for (const auto& r : plan->resources) {
                    if (r.dummy && f.kind == Case::GuardedEmpty && r.slot == 2) continue;
                    const auto offset = r.address - frame.base;
                    if (offset > raw.length || r.byte_length > raw.length - offset) return false;
                }
            }
        }
        auto command = [queue commandBuffer];
        auto enc = [command renderCommandEncoderWithDescriptor:pass];
        if (!enc) return false;
        [enc setRenderPipelineState:state];
        if (native) {
            if (native->uses_parameters)
                [enc setVertexBytes:&plan->parameters length:sizeof(plan->parameters) atIndex:0];
            for (const auto& r : plan->resources) {
                // Deliberately bind nonzero data to an empty fetch. A zero
                // logical range must win over any backing bytes in the slot.
                if (r.dummy && f.kind == Case::GuardedEmpty && r.slot == 2)
                    [enc setVertexBytes:frame.data.data() length:16 atIndex:r.slot];
                else
                    [enc setVertexBuffer:raw offset:r.address - frame.base atIndex:r.slot];
            }
        } else {
            [enc setVertexBytes:frame.expected.data() length:sizeof(frame.expected) atIndex:0];
            if (f.Layers() > 1) [enc setVertexBytes:&frame.layer length:sizeof(frame.layer) atIndex:1];
        }
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:3
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:index_buffer
                 indexBufferOffset:4
                     instanceCount:1
                        baseVertex:0
                      baseInstance:frame.first_instance];
        [enc endEncoding];
        auto done = dispatch_semaphore_create(0);
        [command addCompletedHandler:^(id<MTLCommandBuffer>) {
            dispatch_semaphore_signal(done);
        }];
        [command commit];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 15LL * NSEC_PER_SEC)) ||
            command.status != MTLCommandBufferStatusCompleted) {
            Diagnostic(native ? "native draw" : "reference draw", f.name, command.error);
            return false;
        }

        pixels.resize(f.Layers() * 2);
        for (U layer = 0; layer < f.Layers(); ++layer)
            for (U target = 0; target < 2; ++target) {
                auto& surface = pixels[2 * layer + target];
                for (auto& pixel : surface)
                    pixel.fill(std::numeric_limits<float>::quiet_NaN());
                auto target_texture = pass.colorAttachments[target].texture;
                [target_texture getBytes:surface.data()
                             bytesPerRow:sizeof(Pixel) * kSide
                           bytesPerImage:sizeof(Surface)
                              fromRegion:MTLRegionMake2D(0, 0, kSide, kSide)
                             mipmapLevel:0
                                   slice:layer];
            }
        return true;
    }
};

struct Checks {
    U total{}, bad{};
    float max_error{};
    bool Compare(const char* label, const Fixture& f, const Frame& frame, U revision, const Outputs& actual,
                 const Outputs* reference = nullptr) {
        if (actual.size() != 2 * f.Layers() || (reference && reference->size() != actual.size()))
            return false;
        const auto before = bad;
        for (U layer = 0; layer < f.Layers(); ++layer)
            for (U y = 0; y < kSide; ++y)
                for (U x = 0; x < kSide; ++x) {
                    const auto expected = Expected(frame, x, y, layer);
                    for (U target = 0; target < 2; ++target) {
                        const U n = y * kSide + x, surface = 2 * layer + target;
                        const auto& value = actual[surface][n];
                        const auto& wanted = reference ? (*reference)[surface][n]
                                             : target  ? expected.position
                                                       : expected.colour;
                        const float tolerance = wanted == kClear ? 0.0f : 2.0e-5f;
                        ++total;
                        for (U c = 0; c < 4; ++c) {
                            const float delta = std::abs(value[c] - wanted[c]);
                            max_error = std::max(max_error, delta);
                            if (delta <= tolerance) continue; // NaN must fail.
                            if (bad++ == before)
                                std::fprintf(
                                    stderr,
                                    "FAIL %s %s revision=%u x=%u y=%u layer=%u mrt=%u component=%u "
                                    "got=%g expected=%g\n",
                                    label, f.name, revision, x, y, layer, target, c, value[c], wanted[c]);
                            break;
                        }
                    }
                }
        return bad == before;
    }
    void Print(const char* label) const {
        std::printf("%s target-pixels=%u differing=%u max-error=%.7g\n", label, total, bad, max_error);
    }
};

int Run(bool check_only) {
    const auto cases = Cases();
    std::vector<air::VertexModule> modules;
    if (!Preflight(cases, modules)) return 1;
    if (check_only) return 0;
    if (@available(macOS 27.2, *)) {
    } else {
        std::fprintf(stderr, "SKIP AIR requires macOS 27.2 or later\n");
        return 77;
    }
    auto tools = MetalTools::Discover();
    if (!tools) {
        std::fprintf(stderr, "SKIP missing Apple Metal assembler or linker\n");
        return 77;
    }
    auto device = MTLCreateSystemDefaultDevice();
    if (!device || !device.hasUnifiedMemory) {
        std::fprintf(stderr, "SKIP headless readback requires a shared-memory Metal device\n");
        return 77;
    }
    Renderer renderer;
    if (!renderer.Init(device)) return 1;
    std::printf("device=%s targets=2 %ux%u RGBA32Float\n", device.name.UTF8String, kSide, kSide);
    Checks control, native, cross;
    bool failed = false;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        @autoreleasepool {
            const auto& f = cases[i];
            const auto& module = modules[i];
            auto library = AirLibrary(device, *tools, module);
            auto baseline = renderer.Pipeline(f, renderer.control, nullptr);
            auto air = library ? renderer.Pipeline(f, library, &module.entry) : nil;
            bool ok = baseline && air;
            if (ok) {
                for (U revision = 0; revision < f.draws; ++revision) {
                    const auto frame = MakeFrame(f, revision);
                    Outputs reference, result;
                    const bool a = renderer.Draw(f, frame, nullptr, baseline, reference);
                    const bool b = renderer.Draw(f, frame, &module.entry, air, result);
                    const bool r = a && control.Compare("MSL/CPU", f, frame, revision, reference);
                    const bool v = b && native.Compare("AIR/CPU", f, frame, revision, result);
                    const bool c =
                        a && b && cross.Compare("AIR/MSL", f, frame, revision, result, &reference);
                    if (!r || !v || !c) ok = false;
                }
            }
            if (!ok) failed = true;
            std::printf("%s %s draws=%u layers=%u\n", ok ? "PASS" : "FAIL", f.name, f.draws, f.Layers());
        }
    }
    control.Print("MSL/CPU");
    native.Print("AIR/CPU");
    cross.Print("AIR/MSL");
    return failed || !native.total ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc > 2 || (argc == 2 && std::string_view(argv[1]) != "--check")) {
        std::fprintf(stderr, "usage: test_direct_vertex_metal [--check]\n");
        return 2;
    }
    @autoreleasepool {
        return Run(argc == 2);
    }
}
