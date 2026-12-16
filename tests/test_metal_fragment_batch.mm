#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_compile_profile.h"
#include "metal_fragment_batch.h"
#include "metal_fragment_hints.h"
#include "metal_msl_library.h"
#include "metal_raster_shader.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

using namespace armgt;

namespace {
using Plan = metal::FragmentBatch;
using Hints = metal::FragmentHints;
using Scope = metal::FragmentHintScope;
using Source = MetalMslSource;
std::array<Source, 4> shaders;
Source Synthetic(unsigned i) {
    std::string source = R"(#pragma clang diagnostic ignored "-Wmissing-prototypes"
#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;
struct Uniforms {
    uint4 words;
    float4 values;
};
inline float mix_value(float a, float b) {
    return (a * 3.125f) + (b * )" +
                         std::to_string(i + 1) + R"(.5625f);
}
fragment uint4 main0(float4 pos [[position]], constant Uniforms& u [[buffer(0)]],
    texture2d<uint,access::read> img [[texture(0)]],
    depth2d<float> depth_image [[texture(1)]], sampler sh [[sampler(0)]])
{
    const uint2 p = uint2(pos.xy);
    const uint4 texel = img.read(p);
    const float x = as_type<float>(texel.x);
    const float z = depth_image.sample_compare(sh, pos.xy / float2(32.0f,24.0f), float(texel.y & 7u)*0.125f);
    const float val = mix_value(x,u.values.z);
    const uint test = isnan(x) ? u.words.z : as_type<uint>(precise::min(precise::max(x,-6.0f),6.0f));
    return uint4(texel.x ^ u.words.y, as_type<uint>(val), test, as_type<uint>(z));
}
)";
    source.insert(source.find("fragment uint4"), 50 * 1024, '\n');
    return {std::move(source), "main0"};
}
Hints MakeHints() {
    Hints result;
    result.eligible = [] { return true; };
    for (unsigned i = 1; i < 4; i++) {
        MetalShaderWords::Words data(5000, 0u);
        data.front() = i;
        result.Offer(MetalShaderWords{std::move(data)}, 0);
    }
    ARMGT_CHECK(result.count == 3);
    return result;
}

// Exercise the real stage store and translator lookup without a cross-compiler
// dependency. Only synthetic identifiers and this test's own MSL are persisted.
void WriteStages(const std::filesystem::path& directory) {
    OpenMetalSpirvMslCache({});
    std::ofstream out(directory / "armgt_spirv_msl_v1.bin", std::ios::binary);
    const auto write = [&](const auto& value) { out.write(reinterpret_cast<const char*>(&value), sizeof(value)); };
    write(0x4D534C31u);
    const auto schedule = MakeHints();
    for (unsigned i = 0; i < schedule.count; ++i) {
        const auto& src = shaders[i + 1];
        const auto& words = schedule.stages[i].Get();
        const auto key = IdentifyRasterStages({words, words, true, true}).fragment;
        ARMGT_CHECK(key.words == words.size());
        write(key);
        write(std::array<std::uint32_t, 4>{static_cast<std::uint32_t>(src.entry_point.size()),
                                           static_cast<std::uint32_t>(src.source.size()), 0u, 1u});
        out.put(0);
        out << src.entry_point << src.source;
    }
    out.close();
    ARMGT_CHECK(out.good());
    OpenMetalSpirvMslCache(directory);
    for (unsigned i = 0; i < schedule.count; ++i) {
        std::string error;
        auto found = PrepareGuestFragmentHint(schedule.stages[i].Get(), error);
        ARMGT_CHECK(found && found->source == shaders[i + 1].source &&
                    found->entry_point == shaders[i + 1].entry_point);
    }
}
void CheckParser() {
    for (unsigned i = 0; i < 4; i++)
        shaders[i] = Synthetic(i);
    std::array<Plan::Unit, 4> parts;
    for (unsigned i = 0; i < 4; i++) {
        auto item = Plan::Parse(shaders[i]);
        ARMGT_CHECK(item);
        parts[i] = *item;
    }
    auto joined = Plan::Assemble(parts);
    ARMGT_CHECK(joined.size() <= Plan::TotalMax);
    for (const auto& item : parts)
        ARMGT_CHECK(joined.find(item.entry) != std::string::npos);
    ARMGT_CHECK(Plan::Assemble(std::span(parts).first(1)).empty());
    ARMGT_CHECK(!joined.empty());
    {
        auto wrong = parts;
        wrong[1] = wrong[2];
        ARMGT_CHECK(Plan::Assemble(wrong).empty());
        wrong = parts;
        wrong[1].digest[5] = '"';
        ARMGT_CHECK(Plan::Assemble(wrong).empty());
        wrong = parts;
        wrong[1].digest.clear();
        ARMGT_CHECK(Plan::Assemble(wrong).empty());
        auto otherOrder = parts;
        std::reverse(otherOrder.begin(), otherOrder.end());
        auto reordered = Plan::Assemble(otherOrder);
        ARMGT_CHECK(!reordered.empty() && reordered != joined);
        for (const auto& unit : parts) {
            ARMGT_CHECK(reordered.find(unit.HostName()) != std::string::npos);
            ARMGT_CHECK(joined.find(unit.HostName()) != std::string::npos);
        }
    }
    parts[1].prefix = "\n";
    ARMGT_CHECK(Plan::Assemble(parts).empty());
    auto mutation = [&](std::string_view from, std::string_view to) {
        auto bad = shaders[0];
        auto p = bad.source.find(from);
        ARMGT_CHECK(p != std::string::npos);
        bad.source.replace(p, from.size(), to);
        ARMGT_CHECK(!Plan::Parse(bad));
    };
    mutation("#include <metal_stdlib>", "#define mask 1");
    mutation("inline float", "using namespace other;\ninline float");
    mutation("main0(", "other(");
    mutation("inline float", "__attribute__((always_inline)) inline float");
    mutation("fragment ", "vertex ");
    mutation("fragment ", "[[host_name(\"x\")]] fragment ");
    mutation("inline float", "extern float");
    mutation("return uint4(", "return armgt_batch_x(");
    mutation("uint4 main0", "uint4 main0() {}\nfragment uint4 main0");
    mutation("inline float", "// invalid\ninline float");
    mutation("texel.x ^", "texel.x ^ {");
    mutation("texel.x ^", "texel.x ^ }");
    mutation("return uint4(", "return function_constant(");
    mutation("inline float", "fragment\tfloat other();\ninline float");
    mutation("return uint4(", "return armgt_fragment_title(");
    mutation("inline float", "inline \vfloat");
    mutation("inline float", "inline /*x*/float");
    mutation("inline float", "[[visible]] inline float");
    auto small = shaders[0];
    small.source.erase(small.source.find("fragment"));
    ARMGT_CHECK(!Plan::Parse(small));
    auto oversize = shaders[0];
    oversize.source.append(Plan::SingleMax, '\n');
    ARMGT_CHECK(!Plan::Parse(oversize));
    auto testLookahead = MakeHints();
    ARMGT_CHECK(!Scope::Available());
    {
        Scope s(testLookahead);
        ARMGT_CHECK(Scope::Available());
        ARMGT_CHECK(Scope::Consume() == &testLookahead);
        ARMGT_CHECK(!Scope::Available());
    }
    puts("fragment parser and scope tests passed");
}
id<MTLFunction> GetFunction(MetalFunctionCache& cache, id<MTLDevice> dev, unsigned slot, bool grouped = false) {
    Hints h;
    if (grouped)
        h = MakeHints();
    Scope s(h);
    std::string err;
    auto fn = cache.Get(dev, shaders[slot], "Fragment shader", err);
    ARMGT_CHECK(fn && err.empty() && fn.functionType == MTLFunctionTypeFragment);
    return fn;
}
bool IsBatched(id<MTLFunction> fn, unsigned slot) {
    auto part = Plan::Parse(shaders[slot]);
    if (!part || !fn)
        return false;
    return [fn.name isEqualToString:[NSString stringWithUTF8String:part->HostName().c_str()]];
}

id<MTLFunction> Request(MetalFunctionCache& cache, id<MTLDevice> dev, Hints& schedule) {
    Scope scope(schedule);
    std::string err;
    auto fn = cache.Get(dev, shaders[0], "Fragment shader", err);
    ARMGT_CHECK(fn && err.empty() && fn.functionType == MTLFunctionTypeFragment);
    return fn;
}

void CheckCancellation(id<MTLDevice> dev) {
    auto& p = CompileProfile();
    // The eligibility callback is the exact production gate. It runs once
    // initially, before each optional translation, at launch and at publication.
    for (unsigned end_at : {1u, 3u, 5u, 6u}) {
        MetalFunctionCache cache;
        const auto first = p.lib_n.load();
        auto schedule = MakeHints();
        unsigned checks = 0;
        schedule.eligible = [&] { return ++checks < end_at; };
        auto owner = Request(cache, dev, schedule);
        ARMGT_CHECK(checks == end_at);
        ARMGT_CHECK(IsBatched(owner, 0) == (end_at == 6));
        for (unsigned i = 1; i < 4; ++i)
            ARMGT_CHECK([GetFunction(cache, dev, i).name isEqualToString:@"main0"]);
        ARMGT_CHECK(p.lib_n.load() == first + 4);
    }
    puts("countdown cancellation passed before translation, before launch and before publication");
}

void CheckPreemption(id<MTLDevice> dev) {
    auto& p = CompileProfile();
    enum Test { BeforeLaunch, TakePrimary, TakeExtra, ReplaceDevice };
    for (auto scenario : {BeforeLaunch, TakePrimary, TakeExtra, ReplaceDevice}) {
        MetalFunctionCache cache;
        const auto first = p.lib_n.load();
        std::atomic<bool> entered{false}, resume{false};
        auto schedule = MakeHints();
        unsigned checks = 0;
        schedule.eligible = [&] {
            if (++checks == (scenario == BeforeLaunch ? 5 : 6)) {
                entered = true;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
                while (!resume && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                ARMGT_CHECK(resume);
            }
            return true;
        };
        std::thread worker([&] {
            @autoreleasepool {
                id<MTLFunction> f = Request(cache, dev, schedule);
                ARMGT_CHECK(IsBatched(f, 0) == (scenario != BeforeLaunch));
            }
        });
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
        while (!entered && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ARMGT_CHECK(entered);
        // Recreate the same device association before the old owner finishes.
        if (scenario == ReplaceDevice)
            cache.Clear();
        const unsigned taken = scenario == TakePrimary ? 0u : 1u;
        id<MTLFunction> raced = GetFunction(cache, dev, taken);
        ARMGT_CHECK([raced.name isEqualToString:@"main0"]);
        resume = true;
        worker.join();
        ARMGT_CHECK(GetFunction(cache, dev, taken) == raced);
        for (unsigned slot = 0; slot < 4; ++slot) {
            auto fn = GetFunction(cache, dev, slot);
            const bool grouped = scenario == TakeExtra && slot != 1;
            ARMGT_CHECK(IsBatched(fn, slot) == grouped);
        }
        const unsigned expected = scenario == TakeExtra ? 2 : (scenario == BeforeLaunch ? 4 : 5);
        ARMGT_CHECK(p.lib_n.load() == first + expected);
    }
    puts("pending ticket, active owner, extra preemption and same-device generation checks passed");
}

void CheckFallback(id<MTLDevice> dev, const std::filesystem::path& directory) {
    auto& p = CompileProfile();
    {
        // A valid but unrecognized primary compiles normally. No extra entry
        // may be satisfied by an unrelated function or a partial group.
        MetalFunctionCache cache;
        const auto first = p.lib_n.load();
        const auto original = shaders[0];
        shaders[0].source.insert(0, "#define TEST_PRIVATE_MACRO 1\n");
        ARMGT_CHECK(!Plan::Parse(shaders[0]));
        ARMGT_CHECK([GetFunction(cache, dev, 0, true).name isEqualToString:@"main0"]);
        for (unsigned slot = 1; slot < 4; ++slot)
            ARMGT_CHECK([GetFunction(cache, dev, slot).name isEqualToString:@"main0"]);
        ARMGT_CHECK(p.lib_n.load() == first + 4);
        shaders[0] = original;
    }
    {
        // A recognized but invalid extra rejects the entire library. The
        // owner retries as a single source and all tickets must be released.
        MetalFunctionCache cache;
        const auto first = p.lib_n.load();
        const auto original = shaders[2];
        shaders[2].source.insert(shaders[2].source.find("const uint2 p ="), "not_a_builtin();\n");
        ARMGT_CHECK(Plan::Parse(shaders[2]));
        WriteStages(directory);
        ARMGT_CHECK([GetFunction(cache, dev, 0, true).name isEqualToString:@"main0"]);
        shaders[2] = original;
        WriteStages(directory);
        for (unsigned slot = 1; slot < 4; ++slot)
            ARMGT_CHECK([GetFunction(cache, dev, slot).name isEqualToString:@"main0"]);
        ARMGT_CHECK(p.lib_n.load() == first + 5);
    }
    {
        MetalFunctionCache cache;
        auto existing = GetFunction(cache, dev, 1);
        ARMGT_CHECK(IsBatched(GetFunction(cache, dev, 0, true), 0));
        ARMGT_CHECK(GetFunction(cache, dev, 1) == existing);
        ARMGT_CHECK(IsBatched(GetFunction(cache, dev, 3), 3));
        cache.Clear();
        ARMGT_CHECK([GetFunction(cache, dev, 0).name isEqualToString:@"main0"]);
    }
}
void CheckPixels(id<MTLDevice> dev) {
    constexpr unsigned W = 32, H = 24;
    using Block = std::array<std::uint32_t, W * H * 4>;
    Block input{}, expected{}, actual{};
    for (unsigned i = 0; i < W * H; i++) {
        const std::uint32_t words[] = {0u,          0x80000000u, 0x7f800000u, 0xff800000u, 0x7fc01234u, 0xbf800000u,
                                       0x3f800000u, 0x41881234u, 0xc17abcd0u, 0x00800000u, 0x00002100u, 0x3e845031u};
        input[4 * i] = words[i % (sizeof(words) / sizeof(words[0]))];
        input[4 * i + 1] = i;
    }
    const std::uint32_t params[] = {0xabcdef33, 0x55aa7713, 0x39123333, 0,
                                    0x3f800000, 0x42ae3e49, 0x3e99999a, 0x80000000};
    auto surface = [&](MTLPixelFormat format, MTLTextureUsage usage, MTLStorageMode storage) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
        d.usage = usage;
        d.storageMode = storage;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:d];
        ARMGT_CHECK(tex);
        return tex;
    };
    id<MTLTexture> src = surface(MTLPixelFormatRGBA32Uint, MTLTextureUsageShaderRead, MTLStorageModeShared);
    id<MTLTexture> dst = surface(MTLPixelFormatRGBA32Uint, MTLTextureUsageRenderTarget, MTLStorageModeShared);
    id<MTLTexture> depth = surface(MTLPixelFormatDepth32Float,
                                   MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, MTLStorageModePrivate);
    [src replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:input.data() bytesPerRow:16 * W];
    auto sampler = [MTLSamplerDescriptor new];
    sampler.compareFunction = MTLCompareFunctionLessEqual;
    id<MTLSamplerState> sample = [dev newSamplerStateWithDescriptor:sampler];
    ARMGT_CHECK(sample);
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    ARMGT_CHECK(queue);
    {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 0.5;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:pass];
        [encoder endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    auto options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion3_1;
    if (@available(macOS 15.0, *))
        options.mathMode = MTLMathModeSafe;
    NSString* vertex = @"#include <metal_stdlib>\nusing namespace metal;\n"
                        "struct View { float4 position [[position]]; };\n"
                        "vertex View vmain(uint id [[vertex_id]]) { const float2 a[3] = { {-1,-1},{3,-1},{-1,3} };"
                        " return {float4(a[id],0,1)}; }\n";
    id<MTLLibrary> lib = [dev newLibraryWithSource:vertex options:options error:nil];
    id<MTLFunction> vs = [lib newFunctionWithName:@"vmain"];
    ARMGT_CHECK(vs);
    auto render = [&](id<MTLFunction> fn, Block& output) {
        MTLRenderPipelineDescriptor* desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fn;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Uint;
        MTLRenderPipelineReflection* reflection = nil;
        id<MTLRenderPipelineState> pso =
            [dev newRenderPipelineStateWithDescriptor:desc
                                              options:MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo
                                           reflection:&reflection
                                                error:nil];
        ARMGT_CHECK(pso && reflection);
        unsigned bindings = 0;
        for (id<MTLBinding> arg in reflection.fragmentBindings) {
            if (!arg.isUsed)
                continue;
            if (arg.type == MTLBindingTypeBuffer && arg.index == 0)
                bindings |= 1;
            else if (arg.type == MTLBindingTypeTexture && arg.index == 0)
                bindings |= 2;
            else if (arg.type == MTLBindingTypeTexture && arg.index == 1)
                bindings |= 4;
            else if (arg.type == MTLBindingTypeSampler && arg.index == 0)
                bindings |= 8;
            else
                ARMGT_CHECK(false);
        }
        ARMGT_CHECK(bindings == 15);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = dst;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
        ARMGT_CHECK(enc);
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:params length:sizeof(params) atIndex:0];
        [enc setFragmentTexture:src atIndex:0];
        [enc setFragmentTexture:depth atIndex:1];
        [enc setFragmentSamplerState:sample atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ARMGT_CHECK(cb.status == MTLCommandBufferStatusCompleted);
        [dst getBytes:output.data() bytesPerRow:16 * W fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        for (unsigned i = 0; i < W * H; i++)
            ARMGT_CHECK(output[4 * i] == (input[4 * i] ^ params[1]));
        ARMGT_CHECK(output[3] != output[4 * 7 + 3]);
    };
    MetalFunctionCache base, group;
    auto& p = CompileProfile();
    auto start = p.lib_n.load();
    for (unsigned i = 0; i < 4; i++) {
        auto plain = GetFunction(base, dev, i);
        auto batched = GetFunction(group, dev, i, i == 0);
        ARMGT_CHECK([plain.name isEqualToString:@"main0"]);
        ARMGT_CHECK(IsBatched(batched, i));
        render(plain, expected);
        render(batched, actual);
        ARMGT_CHECK(std::memcmp(expected.data(), actual.data(), sizeof(expected)) == 0);
    }
    ARMGT_CHECK(p.lib_n.load() == start + 5);
    std::printf("4/4 fragment bindings matched and %u pixels bit-identical\n", W * H * 4);
}

} // namespace

int main() {
    @autoreleasepool {
        setenv("ARMGT_METAL_FRAGMENT_BATCH", "4", 1);
        unsetenv("ARMGT_STAGE_CACHE_MIB");
        unsetenv("ARMGT_METAL_MATH_MODE");
        unsetenv("ARMGT_MSL_CONSTANT_BUFFERS");
        CheckParser();
        if (@available(macOS 15.0, *)) {
            auto device = MTLCreateSystemDefaultDevice();
            if (!device)
                return 77;
            NSString* tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
            const std::filesystem::path directory{tmp.fileSystemRepresentation};
            ARMGT_CHECK(std::filesystem::create_directory(directory));
            WriteStages(directory);
            CheckFallback(device, directory);
            CheckCancellation(device);
            CheckPreemption(device);
            CheckPixels(device);
            OpenMetalSpirvMslCache({});
            std::filesystem::remove_all(directory);
            return 0;
        }
        return 77;
    }
}
