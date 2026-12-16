#import <Metal/Metal.h>

#include "metal_compile_profile.h"
#include "metal_fragment_direct_fixture.h"
#include "metal_fragment_partners.h"
#include "metal_msl_library.h"
#include "metal_raster_pipeline.h"
#include "metal_stage_file.h"
#include "test_check.hpp"

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {
using namespace armgt;
using namespace armgt::stage_file;
using metal::FragmentLookup;
using metal::FragmentPartners;
namespace fs = std::filesystem;

struct Cache {
    fs::path dir;
    Cache() {
        auto name = (fs::temp_directory_path() / "armgt-shared.XXXXXX").string();
        ARMGT_CHECK(mkdtemp(name.data()));
        dir = name;
    }
    ~Cache() {
        OpenMetalSpirvMslCache({});
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

// Use invented stage identities and a private read-only stage store. Both
// paths run through Create, library ownership, reflection and actual encoding.
void Record(std::ofstream& f, MetalRasterStageId key, const MetalTessellationMslStage& stage,
            std::uint32_t outputs) {
    const auto& msl = stage.shader;
    const StageRecordHeader h{key, std::uint32_t(msl.entry_point.size()), std::uint32_t(msl.source.size()),
                              std::uint32_t(stage.resources.size()), outputs, 0};
    f.write(reinterpret_cast<const char*>(&h), kStageHeaderBytes);
    f << msl.entry_point << msl.source;
    for (const auto& b : stage.resources) {
        const StageDiskBinding item{std::uint32_t(b.kind), b.descriptor_set, b.descriptor_binding,
                                    b.metal_index, 0, b.count, 8};
        f.write(reinterpret_cast<const char*>(&item), sizeof(item));
    }
    ARMGT_CHECK(f);
}

MetalVerifiedRasterPrograms Verified(std::uint32_t stage) {
    MetalVerifiedRasterPrograms v;
    v.vertex.srt.emplace();
    v.vertex.has_only_raster_effects = true;
    v.vertex.program.spirv = {100, 101};
    auto& ps = v.fragment.emplace();
    ps.program.gcn = {9, 8, 7, 6};
    ps.program.spirv = {102, stage};
    ps.has_only_raster_effects = true;
    ps.color_write_masks.fill(0);
    ps.color_write_masks[0] = 15;
    if (stage == 3) ps.color_write_masks[1] = 3;
    auto& flat = ps.srt.emplace();
    flat.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, 0};
    flat.dword_count = 16;
    return v;
}

using Words = std::vector<std::uint32_t>;
Words Render(id<MTLDevice> dev, const MetalRasterPipeline& pipeline, MTLPixelFormat format) {
    constexpr NSUInteger width = 64, height = 48;
    auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                             width:width height:height mipmapped:NO];
    descriptor.storageMode = MTLStorageModeShared;
    descriptor.usage = MTLTextureUsageRenderTarget;
    auto texture = [dev newTextureWithDescriptor:descriptor];
    std::array<float, 16> flat{};
    flat[3] = 0.4f;
    flat[9] = 1.0f;
    auto buffer = [dev newBufferWithBytes:flat.data() length:sizeof(flat) options:MTLResourceStorageModeShared];
    auto queue = [dev newCommandQueue];
    auto command = [queue commandBuffer];
    ARMGT_CHECK(texture && buffer && command);
    MetalRasterTarget target{texture, nil, MTLClearColorMake(0, 0, 0, 0)};
    MetalTessellationResource binding = MetalTessellationBuffer{buffer, 0, sizeof(flat)};
    MetalRasterDraw draw{MetalTriangleList{0, 3}};
    draw.resources[1] = {&binding, 1};
    std::string error;
    const bool encoded = pipeline.EncodePass(command, target, {&draw, 1}, error);
    if (!encoded) std::fprintf(stderr, "Shared output fixture: %s\n", error.c_str());
    ARMGT_CHECK(encoded);
    [command commit];
    [command waitUntilCompleted];
    ARMGT_CHECK(command.status == MTLCommandBufferStatusCompleted);
    const auto stride = width * (format == MTLPixelFormatRGBA32Float ? 4 : 1);
    Words bytes(stride * height);
    [texture getBytes:bytes.data() bytesPerRow:stride * 4 fromRegion:MTLRegionMake2D(0, 0, width, height)
           mipmapLevel:0];
    // The first region is an early return and part of the rest is discarded.
    ARMGT_CHECK(bytes.front() && bytes[stride * (height - 1)]);
    ARMGT_CHECK(bytes[stride / 2] == 0 || bytes[stride * (height - 1) + stride / 2] == 0);
    return bytes;
}

void Run(id<MTLDevice> dev) {
    const Cache cache;
    const auto single = Verified(1), two = Verified(3), changed = Verified(7);
    FragmentPartners hints;
    hints.Observe(two);
    const FragmentLookup lookup{&hints, single};
    const auto programs = [](const MetalVerifiedRasterPrograms& v, const FragmentLookup* l = nullptr) {
        return MetalRasterPrograms{v.vertex.program.spirv, v.fragment->program.spirv, true, true, l};
    };
    const auto one = metal::pair::fixture::Programs(false);
    const auto both = metal::pair::fixture::Programs(true);
    auto wrong = one;
    auto& text = wrong.fragment->shader.source;
    const auto at = text.find(", 0.125f, 1.0f);");
    ARMGT_CHECK(at != std::string::npos);
    text.replace(at + 2, 6, "0.750f");
    ARMGT_CHECK(metal::pair::Direct(one, both, {0, 0, 16}));
    ARMGT_CHECK(!metal::pair::Direct(wrong, both, {0, 0, 16}));
    {
        std::ofstream out(cache.dir / "armgt_spirv_msl_v1.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(&kMslMagic), sizeof(kMslMagic));
        const auto ids = IdentifyRasterStages(programs(single));
        Record(out, ids.vertex, one.vertex, 0);
        Record(out, ids.fragment, *one.fragment, 1);
        Record(out, IdentifyRasterStages(programs(two)).fragment, *both.fragment, 3);
        Record(out, IdentifyRasterStages(programs(changed)).fragment, *wrong.fragment, 1);
    }
    OpenMetalSpirvMslCache(cache.dir, true);
    for (auto format : {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRG11B10Float, MTLPixelFormatRGBA32Float}) {
        MetalFunctionCache funcs;
        MetalRasterColorLayout colors{};
        colors[0].format = format;
        const auto create = [&](const MetalRasterPrograms& p) {
            std::string error;
            auto pipeline = MetalRasterPipeline::Create(dev, p, colors, error, MTLPixelFormatInvalid,
                MTLPrimitiveTopologyClassTriangle, false, &funcs);
            if (!pipeline) std::fprintf(stderr, "Shared output build: %s\n", error.c_str());
            ARMGT_CHECK(pipeline && error.empty());
            return *pipeline;
        };
        ARMGT_CHECK(!funcs.NeedsSource(dev, one.fragment->shader));
        metal::FragmentAliasWorker worker;
        ARMGT_CHECK(funcs.NeedsSource(dev, one.fragment->shader));
        const auto old = CompileProfile().lib_n.load();
        const auto shared = create(programs(single, &lookup));
        ARMGT_CHECK(CompileProfile().lib_n.load() == old + 2);
        ARMGT_CHECK(funcs.NeedsSource(dev, one.fragment->shader));
        ARMGT_CHECK(!funcs.NeedsSource(dev, both.fragment->shader));
        colors[1].format = MTLPixelFormatRGBA8Unorm;
        (void)create(programs(two));
        ARMGT_CHECK(CompileProfile().lib_n.load() == old + 2);
        colors[1].format = MTLPixelFormatInvalid;
        const auto reference = create(programs(single));
        ARMGT_CHECK(CompileProfile().lib_n.load() == old + 3);
        const FragmentLookup other{&hints, changed};
        const auto separate = create(programs(changed, &other));
        ARMGT_CHECK(CompileProfile().lib_n.load() == old + 4);
        const auto expected = Render(dev, reference, format);
        ARMGT_CHECK(expected == Render(dev, shared, format));
        ARMGT_CHECK(expected != Render(dev, separate, format));
    }
}
} // namespace

int main() {
    @autoreleasepool {
        auto dev = MTLCreateSystemDefaultDevice();
        ARMGT_CHECK(dev);
        Run(dev);
    }
}
