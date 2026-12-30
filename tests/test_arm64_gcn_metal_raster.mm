#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_depth.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_selection.hpp"
#include "armgt/metal_stage_budget.hpp"
#include "armgt/metal_stage_payload.hpp"
#include "armgt/shadgt_graphics_bridge.hpp"
#include "armgt/shadgt_metal_graphics.hpp"
#include "gcn_shader_reader.hpp"
#include "metal_async_draw.h"
#include "metal_compile_profile.h"
#include "metal_msl_library.h"
#include "metal_pipeline_archives.h"
#include "metal_pipeline_catalog.h"
#include "metal_race_warmup.h"
#include "metal_raster_selectors.h"
#include "metal_raster_pipeline.h"
#include "metal_queue_wait.h"
#include "shadgt_metal_fragment_transition.hpp"
#include "shadgt_metal_sampled_image.hpp"
#include "test_check.hpp"

#include <ImageIO/ImageIO.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

void TestShaderTableReadPage() {
    using namespace armgt;
    struct Source {
        GuestMemoryMap map;
        std::array<std::uint8_t, 97> data{};
        int calls = 0;
    } source;
    constexpr std::uint64_t base = 0x12340000;
    const auto read = [](void* ctx, std::uint64_t address, std::span<std::byte> bytes,
                         MetalShaderReadPage* page) {
        auto& src = *static_cast<Source*>(ctx);
        ++src.calls;
        const auto offset = address - base;
        if (offset >= src.data.size() || bytes.size() > src.data.size() - offset ||
            src.map.IsSubresourceGpuWritten(base, src.data.size())) return false;
        if (page) *page = {base, src.data, src.map.MappingGeneration(), src.map.RendererWriteSequence()};
        std::memcpy(bytes.data(), src.data.data() + offset, bytes.size());
        return true;
    };
    const MetalShaderInputMemory memory{source.map, read, &source};
    std::vector<GuestMemoryRange> reads;
    const SrtRecordingReader fetch{memory, reads};
    const SrtRecordingReader layout{memory, reads};
    std::array<std::byte, 4> bytes{};
    const auto load = [&](const SrtRecordingReader& reader, std::uint64_t address) {
        auto ctx = reader.Context();
        return ctx.read(ctx.context, address, bytes);
    };
    source.data[12] = 45;
    ARMGT_CHECK(load(fetch, base + 8) == SrtReadStatus::Ok);
    ARMGT_CHECK(load(layout, base + 8) == SrtReadStatus::Ok);
    ARMGT_CHECK(source.calls == 2 && reads.size() == 2);
    ARMGT_CHECK(load(layout, base + 12) == SrtReadStatus::Ok && bytes[0] == std::byte{45});
    source.data[1] = 17;
    ARMGT_CHECK(load(layout, base + 1) == SrtReadStatus::Ok && bytes[0] == std::byte{17});
    ARMGT_CHECK(source.calls == 2 && reads.size() == 2);
    ARMGT_CHECK(reads[0].address == base + 8 && reads[0].size == 4);
    ARMGT_CHECK(reads[1].address == base + 1 && reads[1].size == 15);
    const auto context = layout.Context();
    ARMGT_CHECK(context.borrow(context.context, base + 1, 23) == source.data.data() + 1);
    ARMGT_CHECK(reads[1].address == base + 1 && reads[1].size == 23);
    ARMGT_CHECK(!context.borrow(context.context, base - 1, 4));
    ARMGT_CHECK(!context.borrow(context.context, base + 1, source.data.size()));
    ARMGT_CHECK(load(layout, base + source.data.size() - 3) == SrtReadStatus::Unreadable);
    ARMGT_CHECK(load(layout, base + 1) == SrtReadStatus::Ok && source.calls == 4);
    source.map.MarkGpuWritten(base + 1, 4);
    ARMGT_CHECK(!context.borrow(context.context, base + 1, 23));
    ARMGT_CHECK(load(layout, base + 1) == SrtReadStatus::Unreadable && source.calls == 5);
    source.map.ClearGpuWritten(base + 1, 4);
    ARMGT_CHECK(load(layout, base + 2) == SrtReadStatus::Ok && source.calls == 6);
    ARMGT_CHECK(load(layout, base - 1) == SrtReadStatus::Unreadable && source.calls == 7);
    ARMGT_CHECK(memory.Read(base, bytes) && source.calls == 8);

    for (std::size_t i = 0; i < source.data.size(); ++i) source.data[i] = static_cast<std::uint8_t>(i);
    ARMGT_CHECK(load(layout, base) == SrtReadStatus::Ok && source.calls == 9);
    const auto page_reader = layout.Context();
    for (std::size_t size = 1; size <= source.data.size(); ++size) {
        std::array<std::byte, 99> guarded;
        guarded.fill(std::byte{0xff});
        const auto offset = source.data.size() - size;
        auto dest = std::span{guarded}.subspan(1, size);
        ARMGT_CHECK(page_reader.read(page_reader.context, base + offset, dest) == SrtReadStatus::Ok);
        ARMGT_CHECK(!std::memcmp(dest.data(), source.data.data() + offset, size));
        ARMGT_CHECK(guarded.front() == std::byte{0xff} && guarded[1 + size] == std::byte{0xff});
    }
    ARMGT_CHECK(source.calls == 9 && reads.back().address == base && reads.back().size == source.data.size());
}

// Authored GFX7 instructions. The initial vcc_hi move uses a literal zero.
// v0 contains the vertex ID. The triangle spans (-0.75, -0.75), (0.75, -0.75),
// and (-0.75, 0.25) at a depth of 0.25.
constexpr std::uint32_t kVertexGcn[]{
    0xbeeb03ff, 0x00000000, // s_mov_b32 vcc_hi, literal 0
    0x7e0602ff, 0x3f400000, // v_mov_b32 v3, 0.75
    0x7e0802ff, 0x3e800000, // v_mov_b32 v4, 0.25
    0x7e0a02ff, 0xbf400000, // v_mov_b32 v5, -0.75
    0x7d840081,             // v_cmp_eq_u32 vcc, 1, v0
    0x00020705,             // v_cndmask_b32 v1, v5, v3, vcc
    0x7d840082,             // v_cmp_eq_u32 vcc, 2, v0
    0x00040905,             // v_cndmask_b32 v2, v5, v4, vcc
    0x7e0a02f2,             // v_mov_b32 v5, 1.0
    0xf80008cf, 0x05040201, // exp pos0 v1, v2, v4, v5 done
    0xbf810000,             // s_endpgm
};

constexpr std::uint32_t kFragmentGcn[]{
    0xbeeb03ff, 0x00000000, // s_mov_b32 vcc_hi, literal 0
    0x7e0002ff, 0x3e800000, // v_mov_b32 v0, 0.25
    0x7e020280,             // v_mov_b32 v1, 0
    0x7e0402ff, 0x3f400000, // v_mov_b32 v2, 0.75
    0x7e0602f2,             // v_mov_b32 v3, 1.0
    0xf800180f, 0x03020100, // exp mrt0 v0, v1, v2, v3 done vm
    0xbf810000,             // s_endpgm
};

constexpr NSUInteger kExtent = 32;
constexpr NSUInteger kRowPitch = 256;
constexpr std::uint64_t kGuestBase = 0x7201000000ull;
constexpr auto kFragmentAddress = kGuestBase + 0x100;
constexpr auto kIndexAddress = kGuestBase + 0x200;
constexpr auto kAlternateFragmentAddress = kGuestBase + 0x300;
constexpr auto kScanoutAddress = kGuestBase + 0x1000;
using Pixel = std::array<std::uint8_t, 4>;

id<MTLTexture> MakeAttachment(id<MTLDevice> device, MTLPixelFormat format) {
    MTLTextureDescriptor* descriptor =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                           width:kExtent
                                                          height:kExtent
                                                       mipmapped:NO];
    descriptor.storageMode = MTLStorageModePrivate;
    descriptor.usage = MTLTextureUsageRenderTarget;
    id<MTLTexture> texture = [device newTextureWithDescriptor:descriptor];
    ARMGT_CHECK(texture);
    return texture;
}

void ExpectPixel(id<MTLBuffer> readback, NSUInteger x, NSUInteger y, Pixel expected) {
    const auto* bytes = static_cast<const std::uint8_t*>(readback.contents) + y * kRowPitch + x * 4;
    const Pixel actual{bytes[0], bytes[1], bytes[2], bytes[3]};
    if (actual != expected) {
        std::fprintf(stderr, "BGRA pixel (%lu, %lu) read [%u, %u, %u, %u], expected [%u, %u, %u, %u]\n",
                     x, y, actual[0], actual[1], actual[2], actual[3],
                     expected[0], expected[1], expected[2], expected[3]);
    }
    ARMGT_CHECK(actual == expected);
    std::printf("BGRA pixel (%lu, %lu) = [%u, %u, %u, %u]\n",
                x, y, actual[0], actual[1], actual[2], actual[3]);
}

std::vector<std::uint32_t> Compile(armgt::GcnGraphicsStage stage,
                                   std::span<const std::uint32_t> words) {
    std::vector<std::uint32_t> spirv;
    std::string error;
    const bool compiled = armgt::CompileGcnGraphicsToSpirv(stage, words, spirv, error);
    if (!compiled) {
        std::fprintf(stderr, "GCN compilation failed: %s\n", error.c_str());
    }
    ARMGT_CHECK(compiled);
    return spirv;
}

void WriteGuestGcn(armgt::GuestMemoryMap& memory, std::uint64_t address,
                   std::span<const std::uint32_t> code) {
    std::array<std::uint8_t, 28> orb{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const auto packed_length = static_cast<std::uint32_t>(code.size_bytes()) << 8;
    std::memcpy(orb.data() + 8, &packed_length, sizeof(packed_length));
    ARMGT_CHECK(memory.WriteDirect(address, code.data(), code.size_bytes()));
    ARMGT_CHECK(memory.WriteDirect(address + code.size_bytes(), orb.data(), orb.size()));
}

void CheckGuestFragmentOutputs(armgt::GuestMemoryMap& memory, const armgt::MetalGuestDraw& draw) {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    auto mrt = draw;
    auto& state = mrt.state;
    auto& guest = state.programs[static_cast<std::size_t>(Stage::Ps)];
    auto target = state.ColorTarget(0);
    target.base += 0x40;
    state.ColorTarget(1) = target;
    state.shaders.color_base[1] = target.base;
    state.shaders.color_info[1] = target.info;
    target.base += 0x40;
    state.ColorTarget(3) = target;
    state.shaders.color_base[3] = target.base;
    state.shaders.color_info[3] = target.info;
    state.color_export = 0x9099u;
    state.color_target_mask = 0x10ffu;
    constexpr std::array gcn{
        0xbeeb03ffu, 0u, 0x7e0002f2u,          // Set v0 to 1.0.
        0xf800000fu, 0u,                       // Export RGBA to MRT0.
        0xf8000010u, 0u,                       // Disabled export to MRT1.
        0xf800183fu, 0u,                       // Export RGBA to MRT3.
        0xbf810000u,
    };
    WriteGuestGcn(memory, guest.Address(), gcn);
    std::string error;
    const auto compile = [&] { return CompileMetalRasterPrograms(memory, mrt, error); };
    const auto prepare = [&](const MetalVerifiedRasterPrograms& program) {
        return PrepareMetalGuestRasterPrograms(
            {program.vertex.program.spirv, program.fragment->program.spirv, true}, error);
    };
    auto programs = compile();
    ARMGT_CHECK(programs && programs->fragment);
    const auto& masks = programs->fragment->color_write_masks;
    ARMGT_CHECK(masks[0] == 0xf && masks[1] == 0 && masks[3] == 1);
    const auto msl = prepare(*programs);
    ARMGT_CHECK(msl && msl->fragment_color_outputs == 0x9 && !msl->fragment_dual_source);
    ARMGT_CHECK(msl->fragment->shader.source.find("[[color(3)") != std::string::npos);

    // AlternateReverse stores guest A/R/G/B into Metal R/G/B/A. Guest red writes Metal green.
    const auto reverse_info = (target.info & ~(3u << 11)) | (3u << 11);
    state.ColorTarget(3).info = state.shaders.color_info[3] = reverse_info;
    const auto reversed = compile();
    ARMGT_CHECK(reversed && reversed->fragment && reversed->fragment->color_write_masks[3] == 2);
    state.ColorTarget(3).info = state.shaders.color_info[3] = target.info;

    // Draws with different secondary views need separate render passes.
    std::array consecutive{mrt, mrt};
    const auto select = [&] {
        return SelectMetalGraphicsBatches(memory, consecutive, {&*programs, 1}, {}, error);
    };
    auto batches = select();
    ARMGT_CHECK(batches && batches->size() == 1 && batches->front().draw_count == 2);
    consecutive[1].state.ColorTarget(3).view = 1u << 13;
    batches = select();
    ARMGT_CHECK(batches && batches->size() == 2 && batches->back().first_draw == 1);

    // A sample of the secondary target requires a fresh feedback snapshot.
    consecutive[1] = mrt;
    constexpr std::uint32_t descriptor_dword = 6;
    programs->fragment->images.push_back({0, 0, descriptor_dword,
        MetalGuestTextureFormat::Rgba8Unorm, MetalGuestTextureType::Texture2D, {}});
    auto& sample = consecutive[1].state.programs[static_cast<std::size_t>(Stage::Ps)];
    // A texture starting one 256-byte unit into CB3 still reads its stored pixels.
    const std::array sampled_view{target.base + 1, 10u << 20, 7u | (7u << 14),
                                  (9u << 28) | (8u << 20) | 0xfacu, 7u << 13, 0u, 0u, 0u};
    std::ranges::copy(sampled_view, sample.words.begin() + 4 + descriptor_dword);
    batches = select();
    ARMGT_CHECK(batches && batches->size() == 2 && batches->back().first_draw == 1);
    sample.words[4 + descriptor_dword] += 0x200u;
    batches = select();
    ARMGT_CHECK(batches && batches->size() == 1 && batches->front().draw_count == 2);

    // The same second GCN export becomes source 1 when blend factors select it.
    auto dual_gcn = gcn;
    dual_gcn[5] = 0xf800001fu;
    dual_gcn[7] = 0xf8001830u;
    WriteGuestGcn(memory, guest.Address(), dual_gcn);
    state.color_target_mask = 0xfu;
    state.shaders.blend_control[0] = (1u << 30) | 15u;
    const auto dual = compile();
    ARMGT_CHECK(dual && dual->fragment && dual->fragment->color_write_masks[1] == 0);
    const auto dual_msl = prepare(*dual);
    ARMGT_CHECK(dual_msl && dual_msl->fragment_color_outputs == 1 && dual_msl->fragment_dual_source);
    WriteGuestGcn(memory, guest.Address(), gcn);
    ARMGT_CHECK(!compile() && error.find("both source exports") != std::string::npos);
    state.color_target_mask = 0x100fu;
    ARMGT_CHECK(!compile() && error.find("dual-source") != std::string::npos);

    // Reverse RGBA8 stores guest alpha in the red lane. The attachment
    // pipeline fetches that channel, so this stays a single-source shader.
    constexpr std::array rgba_gcn{
        0xbeeb03ffu, 0u, 0x7e0002f2u, // Set v0 to 1.0.
        0xf800180fu, 0u,              // Export RGBA to MRT0.
        0xbf810000u,
    };
    WriteGuestGcn(memory, guest.Address(), rgba_gcn);
    auto reversed_alpha = draw;
    auto& alpha_state = reversed_alpha.state;
    alpha_state.ColorTarget(0).info = alpha_state.shaders.color_info[0] = 0xf028;
    alpha_state.shaders.blend_control[0] = 0x65000206;
    alpha_state.color_export = 9;
    alpha_state.color_target_mask = 0xf;
    const auto alpha_program = CompileMetalRasterPrograms(memory, reversed_alpha, error);
    if (!alpha_program) {
        std::fprintf(stderr, "Reverse alpha shader compilation failed: %s\n", error.c_str());
    }
    ARMGT_CHECK(alpha_program && alpha_program->fragment);
    const auto alpha_msl = prepare(*alpha_program);
    ARMGT_CHECK(alpha_msl && !alpha_msl->fragment_dual_source);
    alpha_state.shaders.blend_control[0] ^= 1u;
    ARMGT_CHECK(!CompileMetalRasterPrograms(memory, reversed_alpha, error) &&
                error.find("remapped alpha") != std::string::npos);
}

armgt::MetalGuestRasterMslPrograms CheckGuestRasterBindings(armgt::GuestMemoryMap& memory) {
    using namespace armgt;
    using Stage = MetalGuestGraphicsStage;
    constexpr auto vertex_address = kGuestBase + 0x400;
    constexpr auto fragment_address = kGuestBase + 0x500;
    constexpr auto fetch_address = kGuestBase + 0x600;
    constexpr auto position_address = kGuestBase + 0x700;
    // Fetch XYZW via V#, then export it as both position and PARAM3.
    constexpr std::array vertex{
        0xbeeb03ffu, 0u, 0xbe882100u, 0xf80000cfu, 0x04030201u,
        0xf8000a3fu, 0x04030201u, 0xbf810000u,
    };
    constexpr std::array fetch{0xe00c2000u, 0x80010100u, 0xbf8c0f70u, 0xbe802008u};
    // Interpolate input 0 across XYZW and export it to CB0.
    constexpr std::array fragment{
        0xbeeb03ffu, 0u, 0xc8080000u, 0xc8090001u, 0xc80c0100u, 0xc80d0101u,
        0xc8100200u, 0xc8110201u, 0xc8140300u, 0xc8150301u, 0xf800180fu, 0x05040302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, vertex_address, vertex);
    WriteGuestGcn(memory, fragment_address, fragment);
    ARMGT_CHECK(memory.WriteDirect(fetch_address, fetch.data(), sizeof(fetch)));
    constexpr std::array positions{
        -0.75f, -0.75f, 0.25f, 1.0f,
         0.75f, -0.75f, 0.25f, 1.0f,
        -0.75f,  0.25f, 0.25f, 1.0f,
    };
    ARMGT_CHECK(memory.WriteDirect(position_address, positions.data(), sizeof(positions)));

    constexpr std::array commands{
        0xc00c7600u, 0x48u, std::uint32_t(vertex_address >> 8), std::uint32_t(vertex_address >> 40),
        2u, 8u << 1, std::uint32_t(fetch_address), std::uint32_t(fetch_address >> 32), 0u, 0u,
        std::uint32_t(position_address), std::uint32_t(position_address >> 32) | (16u << 16),
        3u, 0x77facu,
        0xc0047600u, 0x08u, std::uint32_t(fragment_address >> 8), std::uint32_t(fragment_address >> 40),
        0u, 0u,
        0xc0016900u, 0x191u, 3u,
        0xc0026900u, 0x1b3u, 2u, 2u,
        0xc0016900u, 0x1b6u, 1u,
        0xc0016900u, 0x1c5u, 9u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0066900u, 0x318u, std::uint32_t(kScanoutAddress >> 8), 3u, 15u, 0u, 0x828u, 8u,
        0xc0017900u, 0x242u, 4u,
        0xc0012d00u, 3u, 2u,
    };
    const auto submission = MetalGraphicsPm4Decoder{}.Decode(commands);
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&submission);
    ARMGT_CHECK(draws && draws->size() == 1);
    std::vector<MetalVerifiedRasterPrograms> raster;
    std::vector<MetalVerifiedTessellationPrograms> tessellation;
    std::string error;
    const auto resolved = ResolveMetalGraphicsBatches(memory, *draws, raster, tessellation,
                                                       {CompileMetalRasterPrograms, {}}, error);
    if (!resolved) std::fprintf(stderr, "Guest raster compilation failed: %s\n", error.c_str());
    ARMGT_CHECK(resolved && raster.size() == 1 && resolved->front().shader_set == 0);
    const auto& program = raster.front();
    ARMGT_CHECK(program.vertex.srt && program.fragment && program.fragment->srt);
    auto msl = PrepareMetalGuestRasterPrograms(
        {program.vertex.program.spirv, program.fragment->program.spirv, true}, error);
    if (!msl) std::fprintf(stderr, "Guest raster MSL preparation failed: %s\n", error.c_str());
    ARMGT_CHECK(msl && msl->fragment && msl->fragment_color_outputs == 1);
    ARMGT_CHECK(msl->vertex.shader.source.find("[[attribute(") == std::string::npos);
    const auto& draw = draws->front();
    const auto vertex_data = [&](const MetalGuestDraw& current) {
        return PrepareMetalShaderStageInputs(memory, current.state.Program(Stage::Vs), program.vertex,
                                             current.state.viewport, msl->vertex.resources, error);
    };
    const auto inputs = vertex_data(draw);
    ARMGT_CHECK(inputs && inputs->guest_buffers.size() == 1 &&
                inputs->guest_buffers.front().address == position_address &&
                inputs->guest_buffers.front().byte_size == sizeof(positions));
    ARMGT_CHECK(PrepareMetalShaderStageInputs(memory, draw.state.Program(Stage::Ps), *program.fragment,
                                             draw.state.viewport, msl->fragment->resources, error));

    auto relocated = draw;
    auto& vs = relocated.state.programs[static_cast<std::size_t>(Stage::Vs)];
    vs.words[8] += 0x100;
    ARMGT_CHECK(memory.WriteDirect(position_address + 0x100, positions.data(), sizeof(positions)));
    ARMGT_CHECK(SelectMetalGraphicsBatches(memory, {&relocated, 1}, raster, {}, error));
    const auto relocated_inputs = vertex_data(relocated);
    ARMGT_CHECK(relocated_inputs && relocated_inputs->guest_buffers.front().address == position_address + 0x100);
    relocated.state.shaders.ps_inputs[0] ^= 1u;
    ARMGT_CHECK(!SelectMetalGraphicsBatches(memory, {&relocated, 1}, raster, {}, error));

    auto depth_draw = draw;
    depth_draw.state.color_export = depth_draw.state.color_target_mask = 0;
    depth_draw.state.shaders.color_control = 0;
    constexpr std::array depth_fragment{0xbeeb03ffu, 0u, 0xbf810000u};
    WriteGuestGcn(memory, fragment_address, depth_fragment);
    const auto depth_program = CompileMetalRasterPrograms(memory, depth_draw, error);
    ARMGT_CHECK(depth_program && depth_program->fragment);
    const auto depth_msl = PrepareMetalGuestRasterPrograms(
        {depth_program->vertex.program.spirv, depth_program->fragment->program.spirv, true}, error);
    ARMGT_CHECK(depth_msl && depth_msl->fragment);
    ARMGT_CHECK(depth_msl->fragment_color_outputs == 0 && !depth_msl->fragment_dual_source);
    CheckGuestFragmentOutputs(memory, draw);
    // X comes from the first corner, Y is blended. The other corners read as no difference.
    constexpr std::array corner_fragment{
        0xbeeb03ffu, 0u, 0xc80a0002u, 0xc80c0100u, 0xc80d0101u, 0xc8120000u, 0xf800180fu, 0x04040302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, fragment_address, corner_fragment);
    const auto corner = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(corner && corner->fragment);
    const auto corner_msl = PrepareMetalGuestRasterPrograms(
        {corner->vertex.program.spirv, corner->fragment->program.spirv, true}, error);
    ARMGT_CHECK(corner_msl && corner_msl->fragment);
    const auto& corner_source = corner_msl->fragment->shader.source;
    ARMGT_CHECK(corner_source.find("fs_first_attr0 [[user(locn43), flat]]") != std::string::npos);
    ARMGT_CHECK(corner_source.find("fs_in_attr0 [[user(locn3)") != std::string::npos);
    ARMGT_CHECK(corner_msl->vertex.shader.source.find("[[user(locn43), flat]]") != std::string::npos);
    WriteGuestGcn(memory, fragment_address, fragment);

    memory.MarkGpuWritten(fetch_address, sizeof(fetch));
    ARMGT_CHECK(!SelectMetalGraphicsBatches(memory, *draws, raster, {}, error));
    std::puts("Prepared a guest raster draw with buffered vertex fetch and PM4 interpolation");
    return std::move(*msl);
}

void CheckHullCompilation(armgt::GuestMemoryMap& memory) {
    constexpr std::array code{
        0xbeeb03ffu, 0u,           // s_mov_b32 vcc_hi, literal 0
        0xc2040100u,              // s_buffer_load_dword s8, s[0:3], 0
        0x7e100208u,              // v_mov_b32 v8, s8
        0xd8d80000u, 0x09000008u, // ds_read_b32 v9, v8
        0xbf810000u,              // s_endpgm
    };
    constexpr auto program_address = kGuestBase + 0x500;
    constexpr auto constants_address = kGuestBase + armgt::kPs4PageSize;
    constexpr std::uint32_t constants_slot = 1;
    constexpr std::array<std::uint32_t, 9> constants{32, 32, 1, 0, 0, 128, 128, 0, 0};
    WriteGuestGcn(memory, program_address, code);
    char path[] = "/tmp/armgt_gcn_hull_XXXXXX";
    const int fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, armgt::kPs4PageSize) == 0);
    const auto mapped = memory.MapRegion(constants_slot, constants_address, armgt::kPs4PageSize,
                                         0, 3, path, false);
    ::close(fd);
    ::unlink(path);
    ARMGT_CHECK(mapped == armgt::Status::Ok);
    ARMGT_CHECK(memory.WriteDirect(constants_address, constants.data(), sizeof(constants)));

    constexpr std::array commands{
        0xc0087600u, 0x108u, // HS program, resource registers and SGPRs 0–3.
        std::uint32_t(program_address >> 8), std::uint32_t(program_address >> 40), 2u, 4u << 1,
        std::uint32_t(constants_address), 0x00100072u, 3u, 0x20077facu,
        0xc0026900u, 0x2d5u, 0x45u, (1u << 14) | (4u << 8) | 1u,
        0xc0016900u, 0x2dbu, 0x49u,
        0xc0017900u, 0x242u, 9u,
        0xc0012d00u, 4u, 2u,
    };
    armgt::MetalGraphicsPm4Decoder decoder;
    const auto submission = decoder.Decode(commands);
    const auto* draws = std::get_if<std::vector<armgt::MetalGuestDraw>>(&submission);
    ARMGT_CHECK(draws && draws->size() == 1 && armgt::IsMetalPatchDraw(draws->front()));
    const auto& draw = draws->front().state;
    const auto& hs = draw.Program(armgt::MetalGuestGraphicsStage::Hs);
    const auto binary = armgt::ReadMetalGuestShader(memory, hs.Address());
    ARMGT_CHECK(binary && std::ranges::equal(binary->code, code));
    const armgt::GcnHullProgram shader{binary->code, hs.UserData(), hs.Address(), binary->hash,
                                      hs.Resources1(), hs.Resources2(), draw.ls_hs_config,
                                      draw.tess_config};
    const armgt::SrtReadContext reader{&memory,
        [](const void* state, std::uint64_t source, std::span<std::byte> dest) noexcept {
            const auto& heap = *static_cast<const armgt::GuestMemoryMap*>(state);
            bool gpu_written = false;
            if (!heap.ReadNonFaulting(source, dest.data(), dest.size(), &gpu_written)) {
                return armgt::SrtReadStatus::Unreadable;
            }
            return gpu_written ? armgt::SrtReadStatus::GpuOwned : armgt::SrtReadStatus::Ok;
        }};
    std::string error;
    const auto hull = armgt::CompileGcnHullToSpirv(shader, reader, error);
    if (!hull) {
        std::fprintf(stderr, "GCN hull compilation failed: %s\n", error.c_str());
    }
    ARMGT_CHECK(hull && hull->spirv.size() > 5 && hull->spirv.front() == 0x07230203u);
    ARMGT_CHECK(hull->local_stride == 32 && hull->output_control_points == 4);
    // Constants and an independently written GPU range can share a guest page.
    memory.MarkGpuWritten(constants_address + sizeof(constants), 4);
    const auto stage = armgt::CompileMetalHullStage(memory, draws->front(), error);
    ARMGT_CHECK(stage && stage->program.spirv == hull->spirv && stage->srt);
    ARMGT_CHECK(stage->program.matches_specialization(memory, hs));
    const auto bindings = armgt::PrepareMetalShaderStageInputs(
        memory, hs, *stage, draw.viewport, {}, error);
    ARMGT_CHECK(bindings && std::ranges::equal(bindings->flat_words, hs.UserData()));
    memory.ClearSubresourceGpuWritten(constants_address + sizeof(constants), 4);
    const std::array<std::uint32_t, 9> repacked{32, 32, 2, 0, 16, 256, 256, 0x3f800000, 1};
    ARMGT_CHECK(memory.WriteDirect(constants_address, repacked.data(), sizeof(repacked)));
    const auto recompiled = armgt::CompileGcnHullToSpirv(shader, reader, error);
    ARMGT_CHECK(recompiled && recompiled->spirv == hull->spirv);
    ARMGT_CHECK(stage->program.matches_specialization(memory, hs));
    ARMGT_CHECK(armgt::PrepareMetalShaderStageInputs(memory, hs, *stage, draw.viewport, {}, error));
    for (const auto index : {2, 3, 4, 5, 6}) {
        auto changed = constants;
        changed[index] = index == 2 ? 0u : (index == 3 ? 32u : 65537u);
        ARMGT_CHECK(memory.WriteDirect(constants_address, changed.data(), sizeof(changed)));
        ARMGT_CHECK(!stage->program.matches_specialization(memory, hs));
    }
    auto different_constants = constants;
    different_constants[0] = different_constants[1] = 48u;
    ARMGT_CHECK(memory.WriteDirect(constants_address, different_constants.data(),
                                   sizeof(different_constants)));
    ARMGT_CHECK(!stage->program.matches_specialization(memory, hs));
    ARMGT_CHECK(!armgt::PrepareMetalShaderStageInputs(
        memory, hs, *stage, draw.viewport, {}, error));
    ARMGT_CHECK(error.find("constants changed") != std::string::npos);
    ARMGT_CHECK(memory.WriteDirect(constants_address, constants.data(), sizeof(constants)));
    auto truncated = shader;
    truncated.code = truncated.code.first(1); // The initial move needs a literal word.
    ARMGT_CHECK(!armgt::CompileGcnHullToSpirv(truncated, reader, error));
    ARMGT_CHECK(error.find("truncated") != std::string::npos);
    auto invalid_constants = constants;
    for (const auto stride : {0u, 0x40000000u}) {
        invalid_constants[0] = invalid_constants[1] = stride;
        ARMGT_CHECK(memory.WriteDirect(constants_address, invalid_constants.data(),
                                       sizeof(invalid_constants)));
        ARMGT_CHECK(!armgt::CompileGcnHullToSpirv(shader, reader, error));
        ARMGT_CHECK(error == "invalid GCN tessellation constants");
    }
    ARMGT_CHECK(memory.WriteDirect(constants_address, constants.data(), sizeof(constants)));
    memory.MarkGpuWritten(constants_address, sizeof(constants));
    ARMGT_CHECK(!armgt::CompileMetalHullStage(memory, draws->front(), error));
    ARMGT_CHECK(!armgt::CompileGcnHullToSpirv(shader, reader, error));
    ARMGT_CHECK(error.find("0x7201004000") != std::string::npos);
    ARMGT_CHECK(memory.UnmapRegion(constants_slot) == armgt::Status::Ok);
    ARMGT_CHECK(!armgt::CompileGcnHullToSpirv(shader, reader, error));
    ARMGT_CHECK(error.find("0x7201004000") != std::string::npos);
}

struct PreparedPrograms {
    std::vector<std::uint32_t> vertex;
    std::vector<std::uint32_t> fragment;
    armgt::MetalIndexedTriangles geometry;
    std::array<std::uint16_t, 3> indices;
    std::vector<std::uint32_t> dcb;
};

void CheckPersistentMslLookup(const PreparedPrograms& programs) {
    using namespace armgt;
    static_assert(FitsStageFile(512, 504, 8));
    static_assert(!FitsStageFile(512, 504, 9));
    static_assert(!FitsStageFile(512, UINT64_MAX, 512));
    static_assert(!FitsStageFile(512, 1, UINT64_MAX));
    static_assert(GraphicsMslLimit(0) == 0);
    static_assert(GraphicsMslLimit(160u << 20) == (159u << 20));
    char tmp[] = "/tmp/armgt_stage_cache_XXXXXX";
    ARMGT_CHECK(::mkdtemp(tmp));
    const auto path = std::filesystem::path(tmp) / "armgt_spirv_msl_v1.bin";
    // A race can push the V1 cache past 64K unique stages. Start with that
    // many small valid records, then test both appending and re-opening.
    {
        std::ofstream out(path, std::ios::binary);
        const auto write = [&](const auto& value) {
            out.write(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        write(std::uint32_t{0x4D534C31});
        for (std::uint64_t id = 0; id < 65536; ++id) {
            write(id);
            write(std::uint64_t{0});
            write(std::array<std::uint32_t, 6>{1, 1u << 24, 1, 1, 0, 0});
            out.put(0).put('e').put('s');
        }
        ARMGT_CHECK(out.good());
    }
    std::string error;
    const auto prepare = [&] { return PrepareMetalGuestRasterPrograms({programs.vertex, programs.fragment}, error); };
    const auto full_size = std::filesystem::file_size(path);
    ARMGT_CHECK(full_size > (1u << 19));
    setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
    ARMGT_CHECK(StageFileLimit() == (1u << 19));
    OpenMetalSpirvMslCache(tmp);
    const auto uncached = prepare();
    ARMGT_CHECK(uncached && uncached->fragment);
    OpenMetalSpirvMslCache({});
    ARMGT_CHECK(std::filesystem::file_size(path) == full_size);
    ARMGT_CHECK(!std::filesystem::exists(path.string() + ".idx"));
    constexpr auto packed_name = "armgt_spirv_msl_v2.bin";
    ARMGT_CHECK(!std::filesystem::exists(std::filesystem::path(tmp) / packed_name));
    const auto compact = std::filesystem::path(tmp) / "compact";
    const auto stored = compact / packed_name;
    OpenMetalSpirvMslCache(compact);
    const auto fresh = prepare();
    ARMGT_CHECK(fresh && fresh->fragment);
    OpenMetalSpirvMslCache({});
    ARMGT_CHECK(std::filesystem::is_regular_file(stored));
    const auto size = std::filesystem::file_size(stored);
    ARMGT_CHECK(size > 4 && size <= (1u << 19));

    // A graphics record too large for the graphics share must not prevent a
    // later compute kernel from reaching the next process's warmup list.
    const auto late = std::filesystem::path(tmp) / "late-compute";
    std::filesystem::create_directory(late);
    const auto near_full = late / packed_name;
    constexpr auto capacity = 1u << 19;
    constexpr auto used = GraphicsMslLimit(capacity) - 1;
    constexpr auto payload = static_cast<std::uint32_t>(used - 4 - 41 - 1);
    {
        std::ofstream out(near_full, std::ios::binary);
        const auto write = [&](const auto& value) {
            out.write(reinterpret_cast<const char*>(&value), sizeof(value));
        };
        write(std::uint32_t{0x4D534C32});
        write(std::array<std::uint64_t, 2>{0, 0});
        write(std::array<std::uint32_t, 6>{1, 1u << 24, 1, payload, 0, 0});
        out.put(0).put('e');
        out.seekp(used - 1);
        out.put('s');
        ARMGT_CHECK(out.good());
    }
    OpenMetalSpirvMslCache(late);
    ARMGT_CHECK(prepare() && std::filesystem::file_size(near_full) == used);
    // Minimal SPIR-V compute entry point, void main(), local size 1 x 1 x 1.
    constexpr std::uint32_t kernel[]{
        0x07230203, 0x00010000, 0, 5, 0, 0x00020011, 1, 0x0003000e, 0, 1,
        0x0005000f, 5, 3, 0x6e69616d, 0, 0x00060010, 3, 17, 1, 1, 1,
        0x00020013, 1, 0x00030021, 2, 1, 0x00050036, 1, 3, 0, 2,
        0x000200f8, 4, 0x000100fd, 0x00010038,
    };
    const auto cs = PrepareMetalGuestComputeStage(kernel, error);
    ARMGT_CHECK(cs && std::filesystem::file_size(near_full) > used &&
                std::filesystem::file_size(near_full) <= capacity);
    OpenMetalSpirvMslCache(late);
    unsigned warmed = 0;
    VisitCachedMetalComputeShaders([&](const auto& shader) {
        ARMGT_CHECK(shader.source == cs->shader.source && shader.entry_point == cs->shader.entry_point);
        ++warmed;
        return true;
    });
    ARMGT_CHECK(warmed == 1);
    OpenMetalSpirvMslCache({});
    unsetenv("ARMGT_STAGE_CACHE_MIB");
    OpenMetalSpirvMslCache(compact);
    const auto unpacked = prepare();
    ARMGT_CHECK(unpacked && unpacked->fragment &&
                unpacked->vertex.shader.source == uncached->vertex.shader.source &&
                unpacked->fragment->shader.source == uncached->fragment->shader.source);
    OpenMetalSpirvMslCache({});
    ARMGT_CHECK(std::filesystem::file_size(stored) == size);
    ARMGT_CHECK(!std::filesystem::exists(compact / path.filename()));
    OpenMetalSpirvMslCache(tmp);
    const auto original = prepare();
    ARMGT_CHECK(original && original->fragment);
    ARMGT_CHECK(original->vertex.shader.source == uncached->vertex.shader.source);
    OpenMetalSpirvMslCache({});
    // Mark one persisted entry so a silent recompilation cannot pass the test.
    std::ifstream input(path, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>{input}, {}};
    input.close();
    const auto pos = bytes.find(original->vertex.shader.source);
    ARMGT_CHECK(pos != std::string::npos);
    bytes[pos] = '@';
    {
        // Put a distinct compressed vertex into a real record. The original
        // fragment and resources must survive a variable-length replacement.
        auto marked = original->vertex.shader.source;
        marked.front() = '@';
        marked.append(8193, ' ');
        auto block = stage_payload::PackSource(marked);
        ARMGT_CHECK(!block.empty() && block.size() < marked.size());
        std::string mixed = bytes;
        const auto first = pos - original->vertex.shader.entry_point.size() - 41;
        const auto length = static_cast<std::uint32_t>(block.size());
        const auto magic = 0x4D534C32u;
        std::memcpy(mixed.data(), &magic, sizeof(magic));
        std::memcpy(mixed.data() + first + 28, &length, sizeof(length));
        mixed[first + 40] |= 4;
        mixed.replace(pos, original->vertex.shader.source.size(),
                      reinterpret_cast<const char*>(block.data()), block.size());
        std::ofstream(stored, std::ios::binary).write(mixed.data(), mixed.size());
        OpenMetalSpirvMslCache(compact);
        const auto direct = prepare();
        ARMGT_CHECK(direct && direct->fragment && direct->vertex.shader.source == marked &&
                    direct->fragment->shader.source == original->fragment->shader.source);
        OpenMetalSpirvMslCache({});
        mixed[pos + sizeof(length)] ^= 1;
        std::ofstream(stored, std::ios::binary).write(mixed.data(), mixed.size());
        OpenMetalSpirvMslCache(compact);
        const auto fallback = prepare();
        ARMGT_CHECK(fallback && fallback->vertex.shader.source == original->vertex.shader.source);
        OpenMetalSpirvMslCache({});
        ARMGT_CHECK(!stage_payload::UnpackSource(std::span{block}.first(20), marked));
        std::memset(block.data(), 0xff, sizeof(length));
        ARMGT_CHECK(!stage_payload::UnpackSource(block, marked));
    }
    std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size()).put('x');
    OpenMetalSpirvMslCache(tmp);
    // The torn trailing byte is cut so the cache stays appendable.
    ARMGT_CHECK(std::filesystem::file_size(path) == bytes.size());
    OpenMetalSpirvMslCache({});
    OpenMetalSpirvMslCache(tmp);
    const auto index = path.string() + ".idx";
    ARMGT_CHECK(std::filesystem::is_regular_file(index));
    const auto check_marker = [&] {
        const auto loaded = prepare();
        ARMGT_CHECK(loaded && loaded->vertex.shader.source.front() == '@');
        ARMGT_CHECK(std::filesystem::file_size(path) == bytes.size());
    };
    check_marker();
    OpenMetalSpirvMslCache({});
    const auto index_bytes = std::filesystem::file_size(index);
    const auto modified = std::filesystem::last_write_time(index);
    OpenMetalSpirvMslCache(tmp);
    check_marker();
    ARMGT_CHECK(std::filesystem::last_write_time(index) == modified);
    OpenMetalSpirvMslCache({});
    // A damaged index must be rebuilt from the data, never used to repair it.
    std::filesystem::resize_file(index, index_bytes - 1);
    OpenMetalSpirvMslCache(tmp);
    check_marker();
    ARMGT_CHECK(std::filesystem::file_size(index) == index_bytes);
    std::filesystem::rename(path, path.string() + ".old");
    std::ofstream(path, std::ios::binary) << "replacement";
    const auto lookup = prepare();
    ARMGT_CHECK(lookup && lookup->fragment && lookup->vertex.shader.source.front() == '@');
    ARMGT_CHECK(lookup->fragment->shader.source == original->fragment->shader.source);
    ARMGT_CHECK(lookup->vertex.shader.entry_point == original->vertex.shader.entry_point &&
                lookup->fragment_color_outputs == original->fragment_color_outputs);
    OpenMetalSpirvMslCache({});
    std::filesystem::remove_all(tmp);
}

PreparedPrograms PrepareProgramsFromGuestDraw(armgt::GuestMemoryMap& memory) {
    constexpr std::array<std::uint16_t, 4> guest_indices{0xffffu, 0, 1, 2};
    char file[] = "/tmp/armgt_gcn_raster_XXXXXX";
    const auto fd = ::mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, armgt::kPs4PageSize) == 0);
    const auto map_status = memory.MapRegion(0, kGuestBase, armgt::kPs4PageSize, 0, 3, file, false);
    ::close(fd);
    ::unlink(file);
    ARMGT_CHECK(map_status == armgt::Status::Ok);

    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    WriteGuestGcn(memory, kFragmentAddress, kFragmentGcn);
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress, guest_indices.data(), sizeof(guest_indices)));
    const std::array dcb{
        0xc0047600u, 0x48u, static_cast<std::uint32_t>(kGuestBase >> 8),
        static_cast<std::uint32_t>(kGuestBase >> 40), 0u, 0u,
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(kFragmentAddress >> 8),
        static_cast<std::uint32_t>(kFragmentAddress >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,   // VGT_PRIMITIVE_TYPE: triangle list.
        0xc0016900u, 0x1c5u, 9u,   // SPI_SHADER_COL_FORMAT: ABGR_32.
        0xc0016900u, 0x08eu, 0xfu, // CB_TARGET_MASK: RGBA on color target 0.
        0xc0066900u, 0x318u, static_cast<std::uint32_t>(kScanoutAddress >> 8),
        3u, 15u, 0u, 0x828u, 8u, // CB_COLOR0: 32x32 linear BGRA8 UNORM.
        0xc0012600u, static_cast<std::uint32_t>(kIndexAddress),
        static_cast<std::uint32_t>(kIndexAddress >> 32), // INDEX_BASE.
        0xc0033500u, 4u, 1u, 3u, 0u,                   // DRAW_INDEX_OFFSET_2.
    };
    armgt::MetalGraphicsPm4Decoder decoder;
    const auto submission = decoder.Decode(dcb);
    const auto* draws = std::get_if<std::vector<armgt::MetalGuestDraw>>(&submission);
    ARMGT_CHECK(draws && draws->size() == 1);
    const auto& draw = draws->front();
    ARMGT_CHECK(draw.state.stage_enable == 0 && draw.state.primitive == 4 &&
                draw.state.color_export == 9 && draw.state.color_target_mask == 0xf);
    const auto color = armgt::ResolveMetalColorTarget(draw.state.color);
    const auto scanout = armgt::ResolveMetalVideoOutColor(kScanoutAddress, kExtent, kExtent,
                                                         kExtent, 0x80000000u, 1);
    ARMGT_CHECK(color && scanout && color->AliasesVideoOut(*scanout));
    std::string error;
    const auto geometry = armgt::PrepareMetalTriangleGeometry(draw, error);
    ARMGT_CHECK(geometry && error.empty());
    const auto& indexed = std::get<armgt::MetalGuestIndexedTriangles>(*geometry);
    std::array<std::uint16_t, 3> indices{};
    ARMGT_CHECK(indexed.byte_size == sizeof(indices));
    ARMGT_CHECK(memory.ReadNonFaulting(indexed.address, indices.data(), sizeof(indices)));
    ARMGT_CHECK((indices == std::array<std::uint16_t, 3>{0, 1, 2}));

    using Stage = armgt::MetalGuestGraphicsStage;
    const auto vs = armgt::ReadMetalGuestShader(memory, draw.state.Program(Stage::Vs).Address());
    const auto ps = armgt::ReadMetalGuestShader(memory, draw.state.Program(Stage::Ps).Address());
    ARMGT_CHECK(vs && std::ranges::equal(vs->code, kVertexGcn));
    ARMGT_CHECK(ps && std::ranges::equal(ps->code, kFragmentGcn));
    auto vertex_spirv = Compile(armgt::GcnGraphicsStage::Vertex, vs->code);
    auto fragment_spirv = Compile(armgt::GcnGraphicsStage::Fragment, ps->code);
    auto alternate_code = ps->code;
    alternate_code[3] = 0x3f800000; // Write 1.0 to red.
    WriteGuestGcn(memory, kAlternateFragmentAddress, alternate_code);
    auto alternate_spirv = Compile(armgt::GcnGraphicsStage::Fragment, alternate_code);
    ARMGT_CHECK(alternate_spirv != fragment_spirv);
    ARMGT_CHECK(armgt::PrepareMetalRasterPrograms({vertex_spirv, alternate_spirv}, error));
    const std::array profiles{
        armgt::MetalVerifiedRasterPrograms{{{vs->code, vertex_spirv}},
            armgt::MetalVerifiedShaderStage{{ps->code, fragment_spirv}}},
        armgt::MetalVerifiedRasterPrograms{{{vs->code, vertex_spirv}},
            armgt::MetalVerifiedShaderStage{{alternate_code, alternate_spirv}}},
    };
    std::vector<std::uint32_t> switching_dcb{dcb.begin(), dcb.end()};
    constexpr std::array next_shader{
        0xc0047600u, 0x08u, static_cast<std::uint32_t>(kAlternateFragmentAddress >> 8),
        static_cast<std::uint32_t>(kAlternateFragmentAddress >> 40), 0u, 0u,
        0xc0012d00u, 3u, 2u,
    };
    switching_dcb.insert(switching_dcb.end(), next_shader.begin(), next_shader.end());
    const auto switching = decoder.Decode(switching_dcb);
    const auto* switched = std::get_if<std::vector<armgt::MetalGuestDraw>>(&switching);
    ARMGT_CHECK(switched && switched->size() == 2);
    const auto batches = armgt::SelectMetalGraphicsBatches(memory, *switched, profiles, {}, error);
    ARMGT_CHECK(batches && batches->size() == 2 &&
                batches->front().shader_set == 0 && batches->back().shader_set == 1);
    return {std::move(vertex_spirv), std::move(fragment_spirv), indexed.draw, indices,
            {dcb.begin(), dcb.end()}};
}

void CheckProgramRelativeSpecialization() {
    using namespace armgt;
    GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    const auto decoded = MetalGraphicsPm4Decoder{}.Decode(programs.dcb);
    auto draw = std::get<std::vector<MetalGuestDraw>>(decoded).front();
    constexpr std::array fragment{
        0xbeeb03ffu, 0u,
        0xbe801f00u,                         // s_getpc_b64 s[0:1]
        0x800000bcu,                         // s_add_u32 s0, 60, s0
        0xbe810380u, 0xbe820384u, 0xbe830380u, // high dword, byte count and flags
        0xc2040100u, 0xbf8c007fu,            // s_buffer_load_dword s8, s[0:3], 0
        0x7e000208u, 0x7e020280u, 0x7e040280u, 0x7e0602f2u,
        0xf800180fu, 0x03020100u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kAlternateFragmentAddress, fragment);
    auto& local = draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)];
    local.words[0] = std::uint32_t(kAlternateFragmentAddress >> 8);
    std::string error;
    const auto compiled = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(compiled && compiled->fragment);
    const auto& match = compiled->fragment->program.matches_specialization;
    auto moved = local;
    moved.words[0] += 2 * kPs4PageSize >> 8;
    // The address is the only input that changes. The relative constant
    // buffer is valid at the original location and absent at the other.
    MetalShaderInputMemory inputs{memory};
    ARMGT_CHECK(match && match(inputs, local) && !match(inputs, moved));
    inputs.reuse_epoch = 1;
    ARMGT_CHECK(match(inputs, local) && !match(inputs, moved));
    inputs.reuse_epoch = 2;
    ARMGT_CHECK(!match(inputs, moved) && match(inputs, local));
}

void CheckDiskStageInstructions() {
    using namespace armgt;
    GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    const auto decoded = MetalGraphicsPm4Decoder{}.Decode(programs.dcb);
    const auto& draw = std::get<std::vector<MetalGuestDraw>>(decoded).front();
    char tmp[] = "/tmp/armgt_gcn_cache_XXXXXX";
    ARMGT_CHECK(::mkdtemp(tmp));
    const auto writer = std::filesystem::path(tmp) / "writer";
    const auto reader = std::filesystem::path(tmp) / "reader";
    OpenMetalGraphicsStageCache(writer);
    std::string error;
    const auto compiled = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(compiled && compiled->fragment);
    const auto cache = std::filesystem::directory_iterator(writer)->path();
    std::ifstream input(cache, std::ios::binary);
    std::string bytes{std::istreambuf_iterator<char>{input}, {}};
    auto expected = compiled->vertex.program.spirv.Get();
    ARMGT_CHECK(expected.size() > 5);
    const auto offset = bytes.find(std::string_view(reinterpret_cast<const char*>(expected.data()),
                                                    expected.size() * sizeof(expected.front())));
    ARMGT_CHECK(offset != std::string::npos);
    expected[2] ^= 1u; // A different SPIR-V generator version identifies the persisted variant.
    std::memcpy(bytes.data() + offset, expected.data(), expected.size() * sizeof(expected.front()));
    std::filesystem::create_directory(reader);
    const auto file = reader / cache.filename();
    std::ofstream(file, std::ios::binary).write(bytes.data(), bytes.size());
    OpenMetalGraphicsStageCache(reader);
    const auto index = file.string() + ".idx";
    ARMGT_CHECK(std::filesystem::is_regular_file(index));
    const auto index_time = std::filesystem::last_write_time(index);
    OpenMetalGraphicsStageCache(writer);
    OpenMetalGraphicsStageCache(reader);
    ARMGT_CHECK(std::filesystem::last_write_time(index) == index_time);
    OpenMetalGraphicsStageCache(writer);
    {
        std::fstream invalid(index, std::ios::binary | std::ios::in | std::ios::out);
        const auto middle = std::filesystem::file_size(index) / 2;
        const int value = invalid.seekg(middle).get();
        ARMGT_CHECK(value >= 0);
        invalid.seekp(middle).put(static_cast<char>(value ^ 1));
        ARMGT_CHECK(invalid.good());
    }
    OpenMetalGraphicsStageCache(reader);
    ARMGT_CHECK(std::filesystem::file_size(file) == bytes.size());
    std::filesystem::rename(file, file.string() + ".old");
    std::ofstream(file, std::ios::binary) << "replacement";
    const auto from_disk = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(from_disk && from_disk->fragment);
    ARMGT_CHECK(from_disk->vertex.program.spirv == expected);
    ARMGT_CHECK(from_disk->fragment->program.spirv == compiled->fragment->program.spirv);

    // Put the specialization metadata well beyond the loader's first read.
    // Preserve the second record and identify the first by its private generator word.
    constexpr std::uint32_t padding_words = 32768;
    constexpr std::uint32_t padding = padding_words * sizeof(std::uint32_t);
    std::size_t record_start = sizeof(std::uint32_t); // cache magic
    std::uint32_t size = 0;
    for (;;) {
        ARMGT_CHECK(record_start + sizeof(size) <= bytes.size());
        std::memcpy(&size, bytes.data() + record_start, sizeof(size));
        if (record_start + sizeof(size) + size > offset) break;
        record_start += sizeof(size) + size;
    }
    // Keep a small, still usable variant even if 64 newer records share
    // its hardware key. A hash hit alone cannot substitute different code.
    const auto crowded = std::filesystem::path(tmp) / "crowded";
    std::filesystem::create_directory(crowded);
    {
        std::ofstream out(crowded / cache.filename(), std::ios::binary);
        out.write(bytes.data(), bytes.size());
        std::string other = bytes.substr(record_start, sizeof(size) + size);
        const auto& gcn = compiled->vertex.program.gcn.Get();
        const auto code = other.find(std::string_view(reinterpret_cast<const char*>(gcn.data()),
                                                       gcn.size() * sizeof(gcn.front())));
        ARMGT_CHECK(!gcn.empty() && code != std::string::npos);
        for (std::uint32_t i = 1; i <= 64; ++i) {
            const auto word = gcn.front() ^ i;
            std::memcpy(other.data() + code, &word, sizeof(word));
            out.write(other.data(), other.size());
        }
        ARMGT_CHECK(out.good());
    }
    OpenMetalGraphicsStageCache(crowded);
    const auto retained = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(retained && retained->vertex.program.spirv == expected);

    size += padding;
    std::memcpy(bytes.data() + record_start, &size, sizeof(size));
    expected[2] ^= 2u;
    const auto old_size = expected.size() * sizeof(expected.front());
    expected.insert(expected.end(), padding_words, 0x00010000u); // OpNop
    const auto count = static_cast<std::uint32_t>(expected.size());
    std::memcpy(bytes.data() + offset - sizeof(count), &count, sizeof(count));
    bytes.replace(offset, old_size, reinterpret_cast<const char*>(expected.data()),
                  expected.size() * sizeof(expected.front()));
    const auto large = std::filesystem::path(tmp) / "large";
    std::filesystem::create_directory(large);
    std::ofstream(large / cache.filename(), std::ios::binary).write(bytes.data(), bytes.size());
    setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
    OpenMetalGraphicsStageCache(large);
    unsetenv("ARMGT_STAGE_CACHE_MIB");
    const auto reloaded = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(reloaded && reloaded->fragment);
    ARMGT_CHECK(reloaded->vertex.program.spirv == expected);
    ARMGT_CHECK(reloaded->fragment->program.spirv == compiled->fragment->program.spirv);
    ARMGT_CHECK(std::filesystem::file_size(large / cache.filename()) == bytes.size());
    ARMGT_CHECK(!std::filesystem::exists((large / cache.filename()).string() + ".idx"));

    // A new capped cache writes GCN6. An existing raw cache above stays
    // in place, even when re-opened with a tighter disk limit.
    setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
    constexpr auto packed_name = "armgt_gcn_stages_47434e36.bin";
    ARMGT_CHECK(!std::filesystem::exists(large / packed_name));
    const auto compact = std::filesystem::path(tmp) / "packed";
    OpenMetalGraphicsStageCache(compact);
    // Opening another directory preserves the process-wide compiled stages.
    // Use different SPI_SHADER_PGM_RSRC1 fields to exercise both writers.
    auto other_dcb = programs.dcb;
    other_dcb[4] = other_dcb[10] = 1u;
    const auto other_decoded = MetalGraphicsPm4Decoder{}.Decode(other_dcb);
    const auto& other_draw = std::get<std::vector<MetalGuestDraw>>(other_decoded).front();
    const auto fresh = CompileMetalRasterPrograms(memory, other_draw, error);
    ARMGT_CHECK(fresh && fresh->fragment);
    const auto stored = compact / packed_name;
    ARMGT_CHECK(std::filesystem::is_regular_file(stored));
    const auto stored_size = std::filesystem::file_size(stored);
    ARMGT_CHECK(stored_size > 4 && stored_size <= (1u << 19));
    OpenMetalGraphicsStageCache(large);
    OpenMetalGraphicsStageCache(compact);
    const auto again = CompileMetalRasterPrograms(memory, other_draw, error);
    ARMGT_CHECK(again && again->fragment && again->vertex.program.spirv == fresh->vertex.program.spirv);
    ARMGT_CHECK(again->fragment->program.spirv == fresh->fragment->program.spirv);
    ARMGT_CHECK(std::filesystem::file_size(stored) == stored_size);

    // Put the distinctive generator word in a packed record. Recompiling
    // instead of reading it would produce a different instruction stream.
    auto block = stage_payload::Pack(expected);
    const auto raw_size = count * sizeof(std::uint32_t);
    ARMGT_CHECK(!block.empty() && block.size() < raw_size);
    const std::uint32_t magic = 0x47434e36u;
    const auto encoded = stage_payload::kPacked | static_cast<std::uint32_t>(block.size());
    const auto packed_size = static_cast<std::uint32_t>(size - raw_size + block.size());
    std::memcpy(bytes.data(), &magic, sizeof(magic));
    std::memcpy(bytes.data() + record_start, &packed_size, sizeof(packed_size));
    std::memcpy(bytes.data() + offset - sizeof(encoded), &encoded, sizeof(encoded));
    bytes.replace(offset, raw_size, reinterpret_cast<const char*>(block.data()), block.size());
    const auto mixed = std::filesystem::path(tmp) / "mixed";
    std::filesystem::create_directory(mixed);
    std::ofstream(mixed / packed_name, std::ios::binary).write(bytes.data(), bytes.size());
    OpenMetalGraphicsStageCache(mixed);
    const auto unpacked = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(unpacked && unpacked->fragment && unpacked->vertex.program.spirv == expected);
    ARMGT_CHECK(unpacked->fragment->program.spirv == compiled->fragment->program.spirv);
    ARMGT_CHECK(std::filesystem::file_size(mixed / packed_name) == bytes.size());
    unsetenv("ARMGT_STAGE_CACHE_MIB");

    std::vector<std::uint32_t> unchanged{123};
    ARMGT_CHECK(!stage_payload::PayloadBytes(stage_payload::kPacked | 4u));
    ARMGT_CHECK(!stage_payload::PayloadBytes(stage_payload::kMaxWords + 1));
    ARMGT_CHECK(!stage_payload::Unpack(std::span{block}.first(block.size() / 2), unchanged));
    block[sizeof(count)] ^= 1u;
    ARMGT_CHECK(!stage_payload::Unpack(block, unchanged) && unchanged == std::vector<std::uint32_t>{123});
    std::memset(block.data(), 0xff, sizeof(count));
    ARMGT_CHECK(!stage_payload::Unpack(block, unchanged));
    std::filesystem::remove_all(tmp);
}

void CheckCapturedPixels(armgt::DirectMetalBackend& backend, Pixel inside, Pixel outside = {0, 0, 0, 255}) {
    char directory[] = "/tmp/armgt-native-scanout-XXXXXX";
    ARMGT_CHECK(::mkdtemp(directory));
    const auto path = std::string{directory} + "/frame.png";
    ARMGT_CHECK(backend.CaptureFramePng(path));
    const auto url = CFURLCreateFromFileSystemRepresentation(
        nullptr, reinterpret_cast<const UInt8*>(path.data()), path.size(), false);
    ARMGT_CHECK(url);
    const auto image_source = CGImageSourceCreateWithURL(url, nullptr);
    CFRelease(url);
    ARMGT_CHECK(image_source);
    const auto image = CGImageSourceCreateImageAtIndex(image_source, 0, nullptr);
    CFRelease(image_source);
    ARMGT_CHECK(image && CGImageGetWidth(image) == kExtent && CGImageGetHeight(image) == kExtent);
    const auto row_bytes = CGImageGetBytesPerRow(image);
    ARMGT_CHECK(CGImageGetBitsPerPixel(image) == 32);
    const auto pixels = CGDataProviderCopyData(CGImageGetDataProvider(image));
    CGImageRelease(image);
    ARMGT_CHECK(pixels && static_cast<std::size_t>(CFDataGetLength(pixels)) >= row_bytes * kExtent);
    const auto sample = [&](std::size_t x, std::size_t y) {
        const auto* pixel = CFDataGetBytePtr(pixels) + y * row_bytes + x * 4;
        return Pixel{pixel[0], pixel[1], pixel[2], pixel[3]};
    };
    const auto actual = sample(8, 8);
    if (actual != inside) {
        std::fprintf(stderr, "Captured pixel was [%u,%u,%u,%u], expected [%u,%u,%u,%u]\n",
                     actual[0], actual[1], actual[2], actual[3], inside[0], inside[1], inside[2], inside[3]);
    }
    ARMGT_CHECK(actual == inside);
    ARMGT_CHECK(sample(8, 23) == outside);
    CFRelease(pixels);
    ARMGT_CHECK(::unlink(path.c_str()) == 0 && ::rmdir(directory) == 0);
}

void CheckFragmentQuadCoverage(bool restore_mask) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    const std::array fragment{
        0xbeeb03ffu, 8u,
        0xbe88047eu,              // s_mov_b64 s[8:9], exec
        0x7c0800ffu, 0x41100000u, // v_cmp_gt_f32 vcc, 9.0, v0 (pixel x)
        0x8a886a08u,              // Remove pixels with x < 9 from s[8:9].
        0xbf840006u,              // Branch to the empty export if the mask is zero.
        0xbefe0a08u,              // s_wqm_b64 exec, s[8:9]
        0x7e0202f2u,              // v_mov_b32 v1, 1.0
        restore_mask ? 0xbefe0408u : 0xbf800000u,
        0xf800180fu, 0x01010101u, // exp mrt0, v1, v1, v1, v1 done vm
        0xbf810000u,
        0xbefe0480u, 0xf8001c10u, 0u, 0xbf810000u, 0xbf800000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, fragment);
    programs.dcb.insert(programs.dcb.begin(), {
        0xc0026900u, 0x1b3u, 1u << 8, 1u << 8,   // Enable pixel x in v0.
        0xc0016900u, 0x202u, 0x00cc0010u,         // Enable color writes.
    });
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(programs.dcb.data(), programs.dcb.size(), nullptr, 0);
    constexpr auto row = kScanoutAddress + 8 * kExtent * 4;
    constexpr auto dst = kGuestBase + 0x2000;
    constexpr std::array dma{0xc0055000u, 0u, std::uint32_t(row), std::uint32_t(row >> 32),
                             std::uint32_t(dst), std::uint32_t(dst >> 32), std::uint32_t(kExtent * 4)};
    backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    std::array<std::uint32_t, kExtent> pixels{};
    ARMGT_CHECK(memory.ReadNonFaulting(dst, pixels.data(), sizeof(pixels)));
    ARMGT_CHECK(pixels[6] == 0xff000000u && pixels[7] == 0xff000000u);
    ARMGT_CHECK(pixels[8] == (restore_mask ? 0xff000000u : ~0u));
    ARMGT_CHECK(pixels[9] == ~0u && pixels[10] == ~0u);
}

void CheckRasterPassSubmission(bool async_compute) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    programs.dcb.insert(programs.dcb.begin(), {
        0xc0016900u, 0x200u, 0u,          // Disable depth testing for coincident triangles.
        0xc0016900u, 0x202u, 0x00cc0010u, // Enable color writes.
    });
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.async_compute_execution = async_compute;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));

    // The seventeenth pass changes the first target's red channel. Only the second
    // target still contains the original color from before the submission.
    constexpr std::array targets{kScanoutAddress, kScanoutAddress + 0x1000};
    const auto cb = std::ranges::find(programs.dcb, std::uint32_t(kScanoutAddress >> 8));
    const auto ps = std::ranges::find(programs.dcb, std::uint32_t(kFragmentAddress >> 8));
    ARMGT_CHECK(cb != programs.dcb.end() && ps != programs.dcb.end());
    const auto before = backend.GetTelemetry().command_buffers_submitted;
    const bool defaults = !std::getenv("ARMGT_METAL_PASSES_PER_CB") && !std::getenv("ARMGT_METAL_DRAWS_PER_CB");
    for (unsigned pass = 0; pass < 17; ++pass) {
        *cb = std::uint32_t(targets[pass % 2] >> 8);
        if (pass == 16) *ps = std::uint32_t(kAlternateFragmentAddress >> 8);
        backend.SubmitGfx(programs.dcb.data(), programs.dcb.size(), nullptr, 0);
        if (defaults) {
            const auto submitted = backend.GetTelemetry().command_buffers_submitted - before;
            ARMGT_CHECK(submitted == (async_compute && pass == 16 ? 1u : 0u));
        }
    }
    constexpr auto dst = kGuestBase + 0x3000;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const auto src = targets[i] + (8 * kExtent + 8) * 4;
        const auto out = dst + i * 4;
        const std::array dma{0xc0055000u, 0u, std::uint32_t(src), std::uint32_t(src >> 32),
                             std::uint32_t(out), std::uint32_t(out >> 32), 4u};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    }
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    std::array<std::uint32_t, 2> pixels{};
    ARMGT_CHECK(memory.ReadNonFaulting(dst, pixels.data(), sizeof(pixels)));
    ARMGT_CHECK(pixels[0] == 0xffff00bfu && pixels[1] == 0xff4000bfu);
}

void CheckPanoramaLimits() {
    using namespace armgt;
    MetalColorSurface target{};
    target.address = 0x10000;
    target.width = 6024;
    target.height = 4016;
    target.pitch = 6048;
    target.guest_storage_pixels = target.pitch * target.height;
    target.encoding = MetalColorEncoding::Rgba16Float;
    ARMGT_CHECK(RasterExtentAllowed(target));
    target.sample_count = 2;
    ARMGT_CHECK(!RasterExtentAllowed(target));
    target.sample_count = 1;
    target.slices.count = 2;
    ARMGT_CHECK(!RasterExtentAllowed(target));
    target.slices.count = 1;
    target.guest_storage_pixels = (1u << 25) + 64;
    ARMGT_CHECK(!RasterExtentAllowed(target));
    target.guest_storage_pixels = target.pitch * target.height;
    target.encoding = MetalColorEncoding::Unorm;
    ARMGT_CHECK(!RasterExtentAllowed(target));
    target.width = target.height = 4096;
    ARMGT_CHECK(RasterExtentAllowed(target));
}

void CheckAsyncGeometryTargets() {
    using namespace armgt;
    MetalGuestDraw draw{};
    draw.count = 6;
    auto& st = draw.state;
    st.primitive = 4;
    st.shaders.color_control = 1u << 4;
    st.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[0] = 1;
    st.color_target_mask = st.color_export = 0xff;
    st.ColorTarget(0).base = 1;
    st.ColorTarget(1).base = 2;
    st.ColorTarget(0).info = st.ColorTarget(1).info = 4;
    bool second_ready = false, z_ready = false;
    const auto can_defer = [&] {
        return CanDeferGraphicsProgram(draw, [&](std::uint64_t addr) {
            return addr == 0x100 || (second_ready && addr == 0x200);
        }, [&](std::uint64_t addr) { return z_ready && addr == 0x300; });
    };
    ARMGT_CHECK(!can_defer());
    second_ready = true;
    ARMGT_CHECK(can_defer());
    st.ColorTarget(0).info = (12u << 2) | (7u << 8);
    ARMGT_CHECK(NeedsHdrProducer(draw) && !can_defer());
    draw.count = 12;
    ARMGT_CHECK(!NeedsHdrProducer(draw) && can_defer());
    draw.count = 6;
    st.ColorTarget(0).info = 4;
    ARMGT_CHECK(!NeedsHdrProducer(draw) && can_defer());
    // A large linear image is read by the CPU, so it may not miss a draw.
    st.ColorTarget(1).attrib = 8;
    st.ColorTarget(1).slice = 255;
    ARMGT_CHECK(!DrawnOnce(draw) && can_defer());
    st.ColorTarget(1).slice = 256;
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    st.ColorTarget(1).attrib = 13;
    ARMGT_CHECK(!DrawnOnce(draw) && can_defer());
    // So is the tiny position and normal image that places a decal.
    st.ColorTarget(1).slice = 15;
    st.ColorTarget(1).attrib = 14;
    st.ColorTarget(1).info = 0x41730;
    st.ColorTarget(1).extent = 0x200020;
    draw.count = 1080;
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    draw.count = 4;
    ARMGT_CHECK(!DrawnOnce(draw));
    st.ColorTarget(1).attrib = 8;
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    draw.count = 1080;
    st.ColorTarget(1).extent = 0x400040;
    ARMGT_CHECK(!DrawnOnce(draw));
    // A car's skin is painted once, into a large square texture.
    st.ColorTarget(1).extent = 0x10001000;
    st.ColorTarget(1).attrib = 14;
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    st.ColorTarget(1).extent = 0x08701000;
    ARMGT_CHECK(!DrawnOnce(draw));
    // The tiles of a car's photo are copied once, by a quad, into a large color image.
    st.ColorTarget(1).extent = 0x08700f00;
    st.ColorTarget(1).info = 10u << 2;
    draw.count = 4;
    st.primitive = 5;
    const auto depth_control = std::exchange(st.depth.control, 0u);
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    st.ColorTarget(1).extent = 0x021c03c0;
    ARMGT_CHECK(!DrawnOnce(draw));
    g_taking_photo = true;
    ARMGT_CHECK(DrawnOnce(draw) && !can_defer());
    g_taking_photo = false;
    st.primitive = 4;
    st.depth.control = depth_control;
    st.ColorTarget(1).attrib = 8;
    st.ColorTarget(1).extent = 0;
    ARMGT_CHECK(!DrawnOnce(draw));
    draw.count = 6;
    st.ColorTarget(1).info = 4;
    st.ColorTarget(1).slice = 0;
    st.ColorTarget(1).attrib = 0;
    st.ColorTarget(1).base = 1;
    ARMGT_CHECK(!can_defer());
    st.ColorTarget(1).base = 2;
    st.color_export = 0xf;
    ARMGT_CHECK(!can_defer());
    st.color_export = 0xff;
    st.depth.z_info = 1;
    st.depth.z_write_base = 3;
    st.depth.control = 4;
    ARMGT_CHECK(!can_defer());
    z_ready = true;
    ARMGT_CHECK(can_defer());
    st.depth.render_control = 1;
    ARMGT_CHECK(!can_defer());
    st.depth.render_control = 0;
    st.primitive = 17;
    ARMGT_CHECK(!can_defer());
    st.primitive = 4;
    draw.count = 3;
    ARMGT_CHECK(!can_defer());
    // Small indexed meshes can use a multi-output material even when only the
    // first output is enabled. Neither destination may need its first write.
    st.color_target_mask = 0xf;
    st.color_export = 0x44;
    st.depth.control = 2u | 4u | (6u << 4);
    ARMGT_CHECK(!can_defer()); // unindexed fullscreen triangle
    draw.indices = MetalIndexBuffer{0x9000, 6};
    ARMGT_CHECK(can_defer());
    draw.count = 6;
    ARMGT_CHECK(can_defer());
    st.depth.render_control = 2u;
    ARMGT_CHECK(!can_defer());
    st.depth.render_control = 0;
    z_ready = false;
    ARMGT_CHECK(!can_defer());
    z_ready = true;
    st.depth.z_read_base = 4u;
    ARMGT_CHECK(!can_defer());
    st.depth.z_read_base = 3u;
    st.depth.control = 2u | (6u << 4);
    ARMGT_CHECK(can_defer());
    st.depth.control = 2u | (7u << 4);
    ARMGT_CHECK(!can_defer());
    st.depth.control = 4u | (6u << 4);
    ARMGT_CHECK(!can_defer());
    st.depth.control = 2u | 4u | (3u << 4);
    st.color_export = 4;
    ARMGT_CHECK(!can_defer());
    st.color_export = 0x44;
    st.color_target_mask = 0xff;
    second_ready = false;
    ARMGT_CHECK(!can_defer());
    st.color_target_mask = 0xf;
    st.ColorTarget(0).base = 2;
    ARMGT_CHECK(!can_defer());
    {
        auto mesh = draw;
        auto& state = mesh.state;
        state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Vs)].words[0] = 1;
        mesh.count = 12;
        mesh.indices = MetalIndexBuffer{0x9000, 12};
        ARMGT_CHECK(IsDeferredMeshCandidate(mesh));
        state.color.info |= kMetalColorFastClear;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        state.color.info &= ~kMetalColorFastClear;
        state.depth.render_control = 1;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        state.depth.render_control = 0x60;
        state.depth.z_read_base = 4;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        state.depth.z_read_base = state.depth.z_write_base;
        state.geometry.streamout_config = 1;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        state.geometry.streamout_config = 0;
        ARMGT_CHECK(IsDeferredMeshCandidate(mesh));
        mesh.indirect_args_address = 0x4000;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        mesh.indirect_args_address = 0;
        mesh.count = 6;
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));
        mesh.count = 12;
        mesh.indices.reset();
        ARMGT_CHECK(!IsDeferredMeshCandidate(mesh));

        using Kind = MetalGraphicsProgramKind;
        std::vector<MetalGraphicsBatch> batches{{1, 3, Kind::Raster, 17}, {5, 1, Kind::ColorResolve, 0}};
        // The second pass matched requests 2 and 3. Keep the original batch intact.
        InsertDeferredTargetLoads(batches, std::array<std::size_t, 5>{0, 2, 3, 4, 6});
        ARMGT_CHECK(batches.size() == 5 && batches[1].shader_set == 17 && batches[1].draw_count == 3);
        ARMGT_CHECK(batches[3].kind == Kind::ColorResolve && batches[3].first_draw == 5);
        for (std::size_t i : {0, 2, 4}) {
            ARMGT_CHECK(batches[i].kind == Kind::InitializeTargets && batches[i].draw_count == 1);
            ARMGT_CHECK(batches[i].first_draw == (i == 0 ? 0 : i + 2));
        }
    }
    st.ColorTarget(0).base = 1;
    draw.indices.reset();
    ARMGT_CHECK(!can_defer()); // ordinary UI quad
    st.depth.control = 4u;
    draw.count = 6;
    st.color_export = st.color_target_mask = 0;
    ARMGT_CHECK(!can_defer());
    draw.count = 12;
    ARMGT_CHECK(can_defer());
}

void CheckDeferredMeshTarget() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto depth = kGuestBase + kPs4PageSize;
    constexpr auto depth_bytes = 256u * 128u * sizeof(float);
    constexpr auto copy = kGuestBase + 0x3000;
    char path[] = "/tmp/armgt-mesh.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, depth_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, depth, depth_bytes, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    std::vector<float> image(depth_bytes / 4, 1.f);
    ARMGT_CHECK(memory.WriteDirect(depth, image.data(), depth_bytes));
    image.assign(kExtent * kExtent, 0.375f);
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, image.data(), image.size() * sizeof(float)));
    constexpr std::array<std::uint16_t, 9> indices{0, 1, 2, 0, 1, 2, 0, 1, 2};
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress, indices.data(), sizeof(indices)));
    const auto cb = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(cb != draw.end());
    cb[5] = 0x710u; // R32 float
    draw.resize(draw.size()-5);
    draw.insert(draw.end(), {
        0xc0016900u, 0x1c5u, 0x19u,
        0xc0016900u, 0x202u, 0x00cc0010u, 0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(depth >> 8), 0u, std::uint32_t(depth >> 8), 0u,
        31u | (15u << 11), 511u, 0xc0016900u, 0x000u, 0x60u,
        0xc0016900u, 0x200u, 0x36u, 0xc0033500u, 9u, 0u, 9u, 0u,
    });
    // Hold the shader worker until a DMA read proves that preparing an
    // offscreen target preserves the existing color and depth planes.
    std::atomic_bool release = false, reading = false, sync = false, timeout = false;
    const auto caller = std::this_thread::get_id();
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.async_shader_compilation = true;
    config.compile_graphics_programs.raster = [&](const MetalShaderInputMemory& mem, const MetalGuestDraw& mesh, std::string& error) {
        if (caller == std::this_thread::get_id()) sync = true;
        reading = true;
        for (unsigned i = 0; !release && i < 1500; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (!release) timeout = true;
        return CompileMetalRasterPrograms(mem, mesh, error);
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto read = [&](std::uint64_t address) {
        const std::array dma{0xc0055000u, 0u, std::uint32_t(address), std::uint32_t(address >> 32),
                             std::uint32_t(copy), std::uint32_t(copy >> 32), 4u};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
        float result = -1;
        ARMGT_CHECK(memory.ReadNonFaulting(copy, &result, sizeof(result)));
        return result;
    };
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    for (unsigned i = 0; i < 1000 && !reading; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    const auto latched = read(kScanoutAddress + (kExtent * 8 + 8) * 4);
    const auto z = read(depth);
    release = true;
    ARMGT_CHECK(!sync && !timeout && reading && latched == 0.375f && z == 1.f);
    for (int i = 0; i < 500 && backend.GetTelemetry().spirv_to_msl_compiles < 2; ++i) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles >= 2);
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    const auto after = read(kScanoutAddress + (kExtent * 8 + 8) * 4);
    ARMGT_CHECK(after == 0.25f);
}

void CheckAsyncRasterRecovery() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    auto& dcb = programs.dcb;
    dcb.insert(dcb.begin(), {
        0xc0016900u, 0x200u, 0u,
        0xc0016900u, 0x202u, 0x00cc0010u,
    });
    // Both triangles require live descriptors. The second program changes
    // the red channel, so keeping only the first pipeline cannot pass.
    dcb.insert(dcb.end(), {
        0xc0047600u, 0x08u, std::uint32_t(kAlternateFragmentAddress >> 8),
        std::uint32_t(kAlternateFragmentAddress >> 40), 0u, 0u,
        0xc0012d00u, 3u, 2u,
    });
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.async_shader_compilation = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
        if (backend.GetTelemetry().spirv_to_msl_compiles >= 4) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < deadline);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles >= 4);
    backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
    constexpr auto src = kScanoutAddress + (8 * kExtent + 8) * 4;
    constexpr auto dst = kGuestBase + 0x3000;
    constexpr std::array dma{0xc0055000u, 0u, std::uint32_t(src), std::uint32_t(src >> 32),
                             std::uint32_t(dst), std::uint32_t(dst >> 32), 4u};
    backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    std::uint32_t pixel = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(dst, &pixel, sizeof(pixel)));
    ARMGT_CHECK(pixel == 0xffff00bfu);
}

void CheckLongGraphicsFenceBatch() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr auto labels = kGuestBase + 0x20000;
    constexpr std::size_t count = 8193;
    char path[] = "/tmp/armgt-fence-batch-XXXXXX";
    const auto fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, 3 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, labels, 3 * kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);

    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto& commands = programs.dcb;
    for (std::uint32_t i = 0; i < count; ++i) {
        const auto address = labels + i * sizeof(std::uint32_t);
        commands.insert(commands.end(), {0xc0044700u, 0x528u, std::uint32_t(address),
                        std::uint32_t(address >> 32) | 0x20000000u, i + 1, 0u});
    }
    backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::uint32_t last = 0;
    do {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(labels + (count - 1) * sizeof(last), &last, sizeof(last)));
    } while (last != count && std::chrono::steady_clock::now() < deadline);
    ARMGT_CHECK(last == count);
    std::array<std::uint32_t, count> result{};
    ARMGT_CHECK(memory.ReadNonFaulting(labels, result.data(), sizeof(result)));
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    for (std::size_t i = 0; i < count; ++i) ARMGT_CHECK(result[i] == i + 1);
}

void CheckAceQueueMapping() {
    using namespace armgt;
    GuestMemoryMap memory;
    PrepareProgramsFromGuestDraw(memory);
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(MetalBackendConfig{.create_window = false}, &memory));
    constexpr auto ring = kGuestBase + 0x800;
    constexpr auto other = kGuestBase + 0x1000;
    constexpr auto offset = kGuestBase + 0x300;
    constexpr auto source = offset + 8;
    constexpr auto dest = source + 4;
    constexpr std::array words{17u, 23u, 0xa59c483eu, 0u};
    ARMGT_CHECK(memory.WriteDirect(offset, words.data(), sizeof(words)));
    const auto read = [&](std::uint64_t address) {
        std::uint32_t value{};
        ARMGT_CHECK(memory.ReadNonFaulting(address, &value, sizeof(value)));
        return value;
    };
    // Last game-accessible pipe and queue slot. Invalid replacements must
    // leave the live ring and both read pointers undisturbed.
    backend.MapComputeQueue(6, 55, ring, offset, 128);
    ARMGT_CHECK(read(offset) == 0);
    backend.MapComputeQueue(7, 55, other, offset + 4, 128);
    backend.MapComputeQueue(6, 56, other, offset + 4, 128);
    backend.MapComputeQueue(6, 55, other + 1, offset + 4, 128);
    backend.MapComputeQueue(6, 55, other, 0x5bad0000, 128);
    ARMGT_CHECK(read(offset + 4) == 23);
    constexpr std::array copy{
        0xc0055002u, 0u, std::uint32_t(source), std::uint32_t(source >> 32),
        std::uint32_t(dest), std::uint32_t(dest >> 32), 4u,
    };
    ARMGT_CHECK(memory.WriteDirect(ring, copy.data(), sizeof(copy)));
    backend.DingDong(56, copy.size());
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(offset) == copy.size() && read(dest) == words[2]);
    backend.MapComputeQueue(0, 55, other, offset + 4, 128);
    ARMGT_CHECK(read(offset + 4) == 0);
    ARMGT_CHECK(memory.WriteDirect(other, copy.data(), sizeof(copy)));
    backend.DingDong(56, copy.size());
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(offset + 4) == copy.size());
}

void CheckSharedFenceWindow() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr auto arena = 0x7210000000ull;
    constexpr std::uint32_t size = 12u << 20;
    constexpr auto middle = arena + (4u << 20);
    constexpr auto last = arena + size - 16;
    constexpr auto output = kGuestBase + 0x1800;
    constexpr auto shader = kGuestBase + 0x900;
    char path[] = "/tmp/armgt-shared-labels.XXXXXX";
    const auto fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, size) == 0);
    ARMGT_CHECK(memory.MapRegion(1, arena, size, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array copy_tail{
        0xe0300000u, 0x08000000u, 0xbf8c0f70u, // buffer_load_dword v0, off, s[0:3], s8
        0xe0700000u, 0x80010000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, copy_tail);
    const auto read = [&](std::uint64_t address) {
        std::uint32_t word{};
        ARMGT_CHECK(memory.ReadNonFaulting(address, &word, sizeof(word)));
        return word;
    };
    bool accept = false;
    unsigned signals = 0;
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.uma_small_buffers = true;
    config.async_compute_execution = true;
    config.publish_graphics_irq = [&](std::uint32_t) {
        if (!accept) return false;
        ++signals;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 128);
    // Establish narrow windows in the middle and at the end of the arena,
    // then a window spanning the whole allocation via an indexed read.
    auto first = programs.dcb;
    // Prime the destination too. The first compute submission can use
    // CPU writeback before subsequent dispatches use the zero-copy path.
    first.insert(first.end(), {0xc0044700u, 0x528u, std::uint32_t(output),
                               std::uint32_t(output >> 32) | 0x20000000u, 0u, 0u});
    first.insert(first.end(), {0xc0044700u, 0x528u, std::uint32_t(middle),
                               std::uint32_t(middle >> 32) | 0x20000000u, 6u, 0u});
    first.insert(first.end(), {0xc0044700u, 0x528u, std::uint32_t(last),
                               std::uint32_t(last >> 32) | 0x20000000u, 7u, 0u});
    backend.SubmitGfx(first.data(), first.size(), nullptr, 0);
    const auto setup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (read(last) != 7 && std::chrono::steady_clock::now() < setup_deadline) backend.PollCompletions();
    ARMGT_CHECK(read(last) == 7);
    backend.SynchronizeGuestMemory();
    constexpr std::array copy{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 9u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0097602u, 0x240u, std::uint32_t(arena), std::uint32_t(arena >> 32), ~0u, 0u,
        std::uint32_t(output), std::uint32_t(output >> 32), 4u, 0u, std::uint32_t(last - arena),
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto retired = backend.GetTelemetry().uma_covered_views_retired;
    backend.SubmitAsc(1, copy.data(), copy.size());
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(output) == 7);
    ARMGT_CHECK(backend.GetTelemetry().uma_covered_views_retired >= retired + 2);
    // The larger view covers the whole suffix, including the offset of the
    // last word. Resolving it must not recreate either of the retired views.
    auto suffix = copy;
    constexpr auto start = middle + 16384;
    static_assert(copy[15] == std::uint32_t(arena) && copy[23] == last - arena);
    suffix[15] = std::uint32_t(start);
    suffix[23] = std::uint32_t(last - start);
    const std::uint32_t reset = 0;
    ARMGT_CHECK(memory.WriteDirect(output, &reset, sizeof(reset)));
    const auto windows = backend.GetTelemetry().uma_nocopy_buffers_created;
    backend.SubmitAsc(1, suffix.data(), suffix.size());
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(output) == 7);
    ARMGT_CHECK(backend.GetTelemetry().uma_nocopy_buffers_created == windows);
    constexpr std::uint32_t release_count = 128;
    // Block CPU publication of an unrelated interrupt. The GPU must still
    // release all three labels in order to a polling CPU. Change every value
    // so stale data from a previous submission cannot satisfy the check.
    constexpr std::array irq{0xc0044700u, 0x528u, 0u, 0x01000000u, 0u, 0u};
    for (std::uint32_t i = 0; i < release_count; ++i) {
        @autoreleasepool {
            accept = false;
            signals = 0;
            backend.SubmitGfx(irq.data(), irq.size(), nullptr, 0);
            auto commands = programs.dcb;
            const auto v = i * 4;
            commands.insert(commands.end(), {
                0xc0044700u, 0x528u, std::uint32_t(last), std::uint32_t(last >> 32) | 0x40000000u, v + 1, v + 2,
                0xc0044700u, 0x528u, std::uint32_t(last + 4), std::uint32_t(last >> 32) | 0x20000000u, v + 3, 0u,
                0xc0044700u, 0x528u, std::uint32_t(arena), std::uint32_t(arena >> 32) | 0x20000000u, v + 4, 0u,
            });
            backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
            while (read(arena) != v + 4 && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
            ARMGT_CHECK(!signals && read(arena) == v + 4 && read(last) == v + 1 && read(last + 4) == v + 3);
            accept = true;
            while (!signals && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(signals == 1 && backend.GetTelemetry().graphics_submissions_rejected == 0);
        }
    }

    // A compute-only stretch can change mappings many times before the
    // next graphics batch. Each generation must release its retired views.
    constexpr auto scratch = arena + 2 * size;
    constexpr std::size_t page = 16384;
    char tmp[] = "/tmp/armgt-uma-generation.XXXXXX";
    const int scratch_fd = mkstemp(tmp);
    ARMGT_CHECK(scratch_fd >= 0 && ftruncate(scratch_fd, page) == 0);
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    const auto initial = device.currentAllocatedSize;
    for (unsigned i = 0; i < 12; ++i) {
        @autoreleasepool {
            ARMGT_CHECK(memory.MapRegion(2, scratch, page, 0, 3, tmp, false) == Status::Ok);
            backend.NotifyMemoryMappingChanged(scratch, page);
            backend.SubmitAsc(1, copy.data(), copy.size());
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(read(output) == (release_count - 1) * 4 + 1);
            ARMGT_CHECK(memory.UnmapRegion(2) == Status::Ok);
            backend.NotifyMemoryMappingChanged(scratch, page);
        }
    }
    ARMGT_CHECK(close(scratch_fd) == 0 && unlink(tmp) == 0);
    ARMGT_CHECK(device.currentAllocatedSize <= initial + 3 * size);
}

void CheckGraphicsFenceAcrossSubmissions() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr auto label = kGuestBase + 0x3000;
    constexpr auto tail = label + 8;
    const auto read = [&](std::uint64_t address) {
        std::uint32_t word = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &word, sizeof(word)));
        return word;
    };
    bool accept = false;
    unsigned signals = 0;
    std::atomic<bool> done = false;
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.publish_graphics_irq = [&](std::uint32_t irq) {
        ARMGT_CHECK(irq == static_cast<std::uint32_t>(GraphicsInterrupt::EndOfPipe));
        if (!accept) return false;
        ++signals;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SetCompletionWakeCallback([&] { done = true; });
    // A full IRQ ring holds up a 64-bit release. A later render batch
    // updates its upper word and then publishes a separate completion.
    constexpr std::array first{
        0xc0044700u, 0x528u, 0u, 0x01000000u, 0u, 0u,
        0xc0044700u, 0x528u, std::uint32_t(label), std::uint32_t(label >> 32) | 0x40000000u, 1u, 2u,
    };
    backend.SubmitGfx(first.data(), first.size(), nullptr, 0);
    ARMGT_CHECK(read(label) == 0 && read(label + 4) == 0);
    auto& commands = programs.dcb;
    commands.insert(commands.end(), {
        0xc0044700u, 0x528u, std::uint32_t(label + 4), std::uint32_t(label >> 32) | 0x20000000u, 3u, 0u,
        0xc0044700u, 0x528u, std::uint32_t(tail), std::uint32_t(tail >> 32) | 0x20000000u, 4u, 0u,
    });
    backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!done && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        std::this_thread::yield();
    }
    ARMGT_CHECK(done && !signals);
    ARMGT_CHECK(read(label + 4) == 0 && read(tail) == 0);
    accept = true;
    while (read(tail) != 4 && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
    ARMGT_CHECK(signals == 1 && read(label) == 1 && read(label + 4) == 3 && read(tail) == 4);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

void CheckIndexedIndirectScanout() {
    armgt::GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    armgt::MetalBackendConfig config{};
    config.create_window = false;
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = armgt::CompileMetalRasterPrograms;
    armgt::DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    constexpr std::uint64_t buffers[]{kScanoutAddress, kScanoutAddress + 0x1000, kScanoutAddress + 0x2000};
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, buffers, 3, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    constexpr std::array<std::uint16_t, 5> indices{0xffff, 0xffff, 1, 2, 3};
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress, indices.data(), sizeof(indices)));
    auto direct = programs.dcb;
    direct.resize(direct.size() - 5);
    direct.insert(direct.end(), {0xc0016900u, 0x202u, 0x00cc0010u});
    auto indirect = direct;
    direct.insert(direct.end(), {
        0xc0016900u, 0x102u, 0xffffffffu,             // Base vertex -1.
        0xc0002f00u, 2u,                              // Two instances.
        0xc0033500u, 5u, 2u, 3u, 0u,                 // First index 2.
    });
    backend.SubmitGfx(direct.data(), direct.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {64, 0, 191, 255});

    constexpr auto base = kGuestBase + 0x800;
    constexpr std::uint32_t offset = 16;
    constexpr auto address = base + offset;
    const auto target = std::ranges::find(indirect, 0xc0066900u);
    ARMGT_CHECK(target != indirect.end());
    const auto target_register = static_cast<std::size_t>(target - indirect.begin()) + 2;
    indirect[target_register] = static_cast<std::uint32_t>(buffers[1] >> 8);
    indirect.insert(indirect.end(), {
        0xc0001300u, 5u,                               // INDEX_BUFFER_SIZE.
        0xc0021100u, 1u, std::uint32_t(base), std::uint32_t(base >> 32),
        // WRITE_DATA supplies the five argument words in this same command stream.
        0xc0073700u, 0x500u, std::uint32_t(address), std::uint32_t(address >> 32),
        3u, 2u, 2u, 0xffffffffu, 5u,
        0xc0032500u, offset, 0u, 0u, 0u,
    });
    const auto before = backend.GetTelemetry().graphics_draws_decoded;
    backend.SubmitGfx(indirect.data(), indirect.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == before + 1);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 1, 1, false));
    CheckCapturedPixels(backend, {64, 0, 191, 255});

    // The expected pixels depend on both SGPR values added to the relative vertex ID.
    constexpr auto vs_address = kGuestBase + 0x500;
    std::vector<std::uint32_t> vs(std::begin(kVertexGcn), std::end(kVertexGcn));
    vs[8] = 0x7d840086u;  // v_cmp_eq_u32 vcc, 6, v0
    vs[10] = 0x7d840087u; // v_cmp_eq_u32 vcc, 7, v0
    vs.insert(vs.begin() + 8, {0x4a000001u, 0x4a000002u}); // v0 += s1 + s2
    WriteGuestGcn(memory, vs_address, vs);
    auto sgpr = indirect;
    sgpr[2] = std::uint32_t(vs_address >> 8);
    sgpr[5] = 3u << 1;
    sgpr[target_register] = std::uint32_t(buffers[2] >> 8);
    sgpr[sgpr.size() - 3] = 0x4eu;
    sgpr[sgpr.size() - 2] = 0x4du;
    backend.SubmitGfx(sgpr.data(), sgpr.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 2, 2, false));
    CheckCapturedPixels(backend, {64, 0, 191, 255});

    const std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(address + 4, &zero, sizeof(zero)));
    backend.SubmitGfx(indirect.data() + indirect.size() - 5, 5, nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == before + 2);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

void CheckMrtScanout() {
    armgt::GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    std::vector<std::uint32_t> fragment(std::begin(kFragmentGcn), std::end(kFragmentGcn) - 3);
    // CB0 receives RGBA, CB3 receives BGRA. Both render to BGRA8 scanout buffers.
    fragment.insert(fragment.end(), {0xf800000fu, 0x03020100u, 0xf800183fu, 0x03000102u, 0xbf810000u});
    WriteGuestGcn(memory, kFragmentAddress, fragment);
    armgt::MetalBackendConfig config{};
    config.create_window = false;
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = armgt::CompileMetalRasterPrograms;
    armgt::DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    constexpr std::uint64_t buffers[]{kScanoutAddress, kScanoutAddress + 0x1000};
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, buffers, 2, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);

    const auto draw = std::ranges::find(programs.dcb, 0xc0033500u);
    ARMGT_CHECK(draw != programs.dcb.end());
    programs.dcb.insert(draw, {
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0016900u, 0x1c5u, 0x9009u,
        0xc0026900u, 0x08eu, 0x100fu, 0xf00fu,
        0xc0066900u, 0x345u, static_cast<std::uint32_t>(buffers[1] >> 8), 3u, 15u, 0u, 0x828u, 8u,
    });
    const auto present = [&](unsigned index, Pixel expected) {
        backend.SubmitGfx(programs.dcb.data(), programs.dcb.size(), nullptr, 0);
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, index, index, false));
        CheckCapturedPixels(backend, expected);
    };
    present(0, {64, 0, 191, 255});
    present(1, {191, 0, 0, 255});
    const auto masks = std::ranges::find(programs.dcb, 0xc0026900u);
    ARMGT_CHECK(masks != programs.dcb.end() && masks[1] == 0x08eu);
    // Disable CB3 by format alone. The export, mask and previous base stay
    // live, but CB0 must still reach scanout. Then re-enable the same slot.
    const auto cb3 = std::ranges::find(programs.dcb, 0x345u);
    ARMGT_CHECK(cb3 != programs.dcb.end() && cb3[5] == 0x828u);
    cb3[5] = 0;
    present(0, {64, 0, 191, 255});
    cb3[5] = 0x828u;
    masks[2] = 0x1000u;
    present(1, {191, 0, 0, 255});
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

void CheckRasterAttachmentShaderInput(bool use_alias) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto consumer = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto color = kGuestBase + 0x8000;
    constexpr auto texel = color + (8 * kExtent + 8) * 4;
    char path[] = "/tmp/armgt-raster-srt-attachment.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, color, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    constexpr auto alias = color + 2 * kPs4PageSize;
    if (use_alias) {
        ARMGT_CHECK(memory.MapRegion(2, alias, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    }
    const auto shader_input = use_alias ? alias + (texel - color) : texel;
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array writer{
        0xbeeb03ffu, 0u,
        0x7e0002ffu, 0x3e800000u, 0x7e020280u, 0x7e040280u, 0x7e0602ffu, 0x3e7cfcfdu,
        0xf800180fu, 0x03020100u, 0xbf810000u, // BGRA8 stores the bits 0x3f400000 (float 0.75).
    };
    constexpr std::array reader{
        0xbeeb03ffu, 0u, 0xc0040100u, 0xbf8c007fu, // s_load_dword s8, s[0:1], 0
        0x7e000208u, 0x7e020280u, 0x7e040280u, 0x7e0602f2u,
        0xf800180fu, 0x03020100u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, writer);
    WriteGuestGcn(memory, kAlternateFragmentAddress, reader);
    consumer.insert(consumer.end() - 5, {
        0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
    });
    auto producer = consumer;
    const auto target = std::ranges::find(producer, 0x318u);
    ARMGT_CHECK(target != producer.end());
    target[1] = std::uint32_t(color >> 8);
    consumer.insert(consumer.end() - 5, {
        0xc0047600u, 0x08u, std::uint32_t(kAlternateFragmentAddress >> 8),
        std::uint32_t(kAlternateFragmentAddress >> 40), 0u, 2u << 1,
        0xc0027600u, 0x0cu, std::uint32_t(shader_input), std::uint32_t(shader_input >> 32),
    });
    MetalBackendConfig config;
    config.create_window = false;
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                kExtent, 0x80000000u, 1) == 0);
    backend.SubmitGfx(producer.data(), producer.size(), nullptr, 0);
    std::uint32_t published = ~0u;
    ARMGT_CHECK(memory.ReadSubresource(texel, &published, sizeof(published), nullptr) && published == 0);
    backend.SubmitGfx(consumer.data(), consumer.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {191, 0, 0, 255});
    ARMGT_CHECK(memory.ReadSubresource(texel, &published, sizeof(published), nullptr) && published == 0x3f400000u);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

void CheckOutOfOrderQueueWait(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    auto producer_queue = [device newCommandQueue];
    auto event = [device newSharedEvent];
    auto src = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    auto dst = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    ARMGT_CHECK(producer_queue && event && src && dst);
    *static_cast<std::uint32_t*>(src.contents) = 0;
    auto first = [queue commandBuffer];
    auto second = [queue commandBuffer];
    armgt::MetalQueueWait wait;
    unsigned breaks = 0;
    const auto end_pass = [&] { ++breaks; };
    wait.Encode(first, event, 1, end_pass);
    wait.Encode(second, event, 1, end_pass);
    wait.Encode(first, event, 1, end_pass);
    wait.Encode(second, event, 1, end_pass);
    ARMGT_CHECK(breaks == 2);
    auto copy = [second blitCommandEncoder];
    [copy copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:4];
    [copy endEncoding];
    dispatch_semaphore_t finished = dispatch_semaphore_create(0);
    [second addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(finished); }];
    [second commit];
    [first commit];

    const bool premature = dispatch_semaphore_wait(
        finished, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC)) == 0;

    auto producer = [producer_queue commandBuffer];
    auto fill = [producer blitCommandEncoder];
    [fill fillBuffer:src range:NSMakeRange(0, 4) value:0x5a];
    [fill endEncoding];
    [producer encodeSignalEvent:event value:1];
    [producer commit];
    [producer waitUntilCompleted];
    [second waitUntilCompleted];
    [first waitUntilCompleted];
    ARMGT_CHECK(!premature && second.status == MTLCommandBufferStatusCompleted &&
                *static_cast<std::uint32_t*>(dst.contents) == 0x5a5a5a5a);
}

void CheckAceProducedRasterSrt() {
    using namespace armgt;
    constexpr auto root = kGuestBase + 0xa00;
    constexpr auto table = kGuestBase + 0x9000;
    constexpr auto data = kGuestBase + 0x800;
    constexpr auto writer = kGuestBase + 0x500;
    constexpr std::array fragment{
        0xbeeb03ffu, 0u,
        0xc0410100u, 0xbf8c007fu, // s[2:3] = pointer at root
        0xc0820300u, 0xbf8c007fu, // s[4:7] = descriptor at nested pointer
        0xc2040500u, 0xbf8c007fu, // s8 = first dword from that buffer
        0x7e000208u, 0x7e020280u, 0x7e040280u, 0x7e0602f2u,
        0xf800180fu, 0x03020100u, 0xbf810000u,
    };
    constexpr std::array write_descriptor{
        0x7e000280u, 0x7e020280u, 0x7e0402ffu, std::uint32_t(data),
        0xf0201100u, 0x00000200u, 0xbf810000u, // image_store the correct low address at (0,0)
    };
    constexpr std::array dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(table >> 8), (4u << 20) | (4u << 26),
        7u | (7u << 14), (9u << 28) | (13u << 20) | 0xfacu, 7u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    constexpr std::array descriptor{std::uint32_t(data + 4), std::uint32_t(data >> 32), 4u, 0u};
    MetalVerifiedShaderStage saved_stage;
    MetalGuestGraphicsProgram saved_program;
    {
        GuestMemoryMap memory;
        auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
        char path[] = "/tmp/armgt-raster-srt.XXXXXX";
        const int fd = mkstemp(path);
        ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
        ARMGT_CHECK(memory.MapRegion(1, table & ~kPs4PageMask, kPs4PageSize, 0, 3, path, false) == Status::Ok);
        constexpr auto alias = table + 2 * kPs4PageSize;
        ARMGT_CHECK(memory.MapRegion(2, alias & ~kPs4PageMask, kPs4PageSize, 0, 3, path, false) == Status::Ok);
        ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
        WriteGuestGcn(memory, kFragmentAddress, fragment);
        WriteGuestGcn(memory, writer, write_descriptor);
        constexpr float red[] = {0.75f, 0.25f};
        ARMGT_CHECK(memory.WriteDirect(data, red, sizeof(red)));

        draw.insert(draw.end() - 5, {
            0xc0017600u, 0x0bu, 2u << 1, // SPI_SHADER_PGM_RSRC2_PS: two user SGPRs.
            0xc0027600u, 0x0cu, std::uint32_t(root), std::uint32_t(root >> 32),
            0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0026900u, 0x08eu, 0xfu, 0xfu,
        });
        unsigned compilations = 0;
        MetalBackendConfig config;
        config.create_window = false;
        config.window_width = config.window_height = kExtent;
        config.async_compute_execution = true;
        constexpr auto publication_shader = writer + 0x100;
        constexpr auto gate = data + 0x40;
        config.compile_compute_program = [&](const GuestMemoryMap& map, const MetalGuestComputeDispatch& dispatch,
                                              std::string& err, const MetalShaderInputReader& reader) {
            if (dispatch.shader_address == publication_shader) {
                // Model the guest CPU publishing between two draws, before WAIT_REG_MEM's first poll.
                *reinterpret_cast<std::uint32_t*>(memory.Translate(table, 4)) = std::uint32_t(data + 4);
                std::atomic_ref{*reinterpret_cast<std::uint32_t*>(memory.Translate(gate, 4))}
                    .store(1, std::memory_order_release);
            }
            return CompileMetalComputeProgram(map, dispatch, err, reader);
        };
        config.compile_graphics_programs.raster = [&](const MetalShaderInputMemory& inputs,
                                                       const MetalGuestDraw& draw, std::string& error) {
            ++compilations;
            auto compiled = CompileMetalRasterPrograms(inputs, draw, error);
            if (compiled && compiled->fragment) {
                saved_stage = *compiled->fragment;
                saved_program = draw.state.Program(MetalGuestGraphicsStage::Ps);
            }
            return compiled;
        };
        DirectMetalBackend backend;
        ARMGT_CHECK(backend.Initialize(config, &memory));
        const auto handle = backend.VideoOutOpen();
        ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                    kExtent, 0x80000000u, 1) == 0);
        backend.MapComputeQueue(0, 0, kGuestBase + 0x1000, kGuestBase + 0xe00, 128);
        for (unsigned flip = 0; flip < 2; ++flip) {
            const auto fragment_table = flip == 0 ? table : alias;
            ARMGT_CHECK(memory.WriteDirect(root, &fragment_table, sizeof(fragment_table)));
            ARMGT_CHECK(memory.WriteDirect(table, descriptor.data(), sizeof(descriptor)));
            backend.SubmitAsc(1, dispatch.data(), dispatch.size());
            ARMGT_CHECK(memory.IsSubresourceGpuWritten(table, sizeof(std::uint32_t)));
            backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, flip, false));
            CheckCapturedPixels(backend, {191, 0, 0, 255});
            ARMGT_CHECK(compilations == 1 && backend.GetTelemetry().graphics_submissions_rejected == 0);
        }

        constexpr std::array store_word{0x7e000281u, 0xe0700000u, 0x80000000u, 0xbf810000u};
        WriteGuestGcn(memory, publication_shader, store_word);
        ARMGT_CHECK(memory.WriteDirect(root, &table, sizeof(table)));
        constexpr std::uint32_t initial_address = std::uint32_t(data);
        ARMGT_CHECK(memory.WriteDirect(table, &initial_address, sizeof(initial_address)));
        auto published_draw = draw;
        published_draw.insert(published_draw.end(), {
            0xc0027602u, 0x20cu, std::uint32_t(publication_shader >> 8), std::uint32_t(publication_shader >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(gate + 4), std::uint32_t(gate >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0053c00u, 0x13u, std::uint32_t(gate), std::uint32_t(gate >> 32), 1u, ~0u, 10u});
        published_draw.insert(published_draw.end(), draw.begin(), draw.end());
        backend.SubmitGfx(published_draw.data(), published_draw.size(), nullptr, 0);
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 2, false));
        CheckCapturedPixels(backend, {64, 0, 0, 255});

        constexpr auto unavailable = table + 0x1000;
        ARMGT_CHECK(memory.WriteDirect(unavailable, descriptor.data(), sizeof(descriptor)));
        ARMGT_CHECK(memory.WriteDirect(root, &unavailable, sizeof(unavailable)));
        memory.MarkGpuWritten(unavailable, sizeof(std::uint32_t));
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 3, false));
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
        ARMGT_CHECK(backend.LastError().find("0x720100a000") != std::string::npos);
    }

    // This compiled stage outlives its backend and reads the caller's two table entries.
    GuestMemoryMap offline;
    char path[] = "/tmp/armgt-raster-srt-offline.XXXXXX";
    const int fd = mkstemp(path);
    constexpr auto size = 3 * kPs4PageSize;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, size) == 0);
    ARMGT_CHECK(offline.MapRegion(0, kGuestBase, size, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    ARMGT_CHECK(offline.WriteDirect(root, &table, sizeof(table)));
    ARMGT_CHECK(offline.WriteDirect(table, descriptor.data(), sizeof(descriptor)));
    offline.MarkGpuWritten(table, sizeof(descriptor));
    unsigned table_reads = 0;
    const MetalShaderInputMemory inputs{offline, [&](std::uint64_t address, std::span<std::byte> bytes) {
        ++table_reads;
        return offline.ReadSubresource(address, bytes.data(), bytes.size(), nullptr);
    }};
    ARMGT_CHECK(saved_stage.srt && saved_stage.program.matches_specialization(inputs, saved_program));
    std::string error;
    std::vector<std::uint32_t> flat(saved_stage.srt->dword_count);
    ARMGT_CHECK(saved_stage.srt->refresh(inputs, saved_program.UserData(), flat, error));
    const auto buffer = ResolveMetalGuestShaderBuffer(saved_stage.buffers.at(0), saved_program, flat, &offline);
    ARMGT_CHECK(buffer && buffer->address == data + 4 && buffer->byte_size == sizeof(float));
    ARMGT_CHECK(!saved_stage.srt->refresh(offline, saved_program.UserData(), flat, error));

    // Both command processors can replace a descriptor word inside a cached SRT walk.
    offline.ClearSubresourceGpuWritten(table, sizeof(descriptor));
    MetalBackendConfig config{.create_window = false};
    config.verified_raster_programs.emplace_back();
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &offline));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x1000, kGuestBase + 0xe00, 128);
    auto cached = inputs;
    cached.reuse_epoch = 1;
    const auto resolved_address = [&] {
        ARMGT_CHECK(saved_stage.srt->refresh(cached, saved_program.UserData(), flat, error));
        auto binding = ResolveMetalGuestShaderBuffer(saved_stage.buffers.at(0), saved_program, flat, &offline);
        ARMGT_CHECK(binding);
        return binding->address;
    };
    ARMGT_CHECK(resolved_address() == data + 4);
    auto next_draw = saved_program;
    next_draw.words.back() ^= 0x1234u;
    const auto check_words = [&](const MetalGuestGraphicsProgram& draw) {
        const auto words = saved_stage.srt->PeekVerifiedWords(cached, draw.UserData());
        ARMGT_CHECK(words.size() == flat.size());
        ARMGT_CHECK(std::ranges::equal(words.first<16>(), draw.UserData()));
        ARMGT_CHECK(std::ranges::equal(words.subspan(16), std::span{flat}.subspan(16)));
    };
    check_words(next_draw);
    check_words(saved_program);

    // A compute acquire must see its own descriptors even for equal epoch numbers.
    // Switching back should keep the graphics walk until a write invalidates it.
    auto compute = cached;
    compute.queue = MetalShaderInputMemory::Queue::Compute;
    for (unsigned epoch = 1; epoch <= 12; ++epoch) {
        compute.reuse_epoch = epoch;
        const auto before = table_reads;
        const auto words = saved_stage.srt->PeekVerifiedWords(compute, saved_program.UserData());
        ARMGT_CHECK(std::ranges::equal(words, flat) && table_reads > before);
        const auto after = table_reads;
        check_words(next_draw);
        ARMGT_CHECK(table_reads == after);
    }
    constexpr std::array gfx_fence{0xc0044700u, 0x528u, std::uint32_t(table),
        std::uint32_t(table >> 32) | 0x20000000u, std::uint32_t(data), 0u};
    backend.SubmitGfx(gfx_fence.data(), gfx_fence.size(), nullptr, 0);
    ARMGT_CHECK(resolved_address() == data);
    constexpr std::array ace_fence{0xc0054902u, 0x62fu, 0x20000000u,
        std::uint32_t(table), std::uint32_t(table >> 32), std::uint32_t(data + 8), 0u};
    backend.SubmitAsc(1, ace_fence.data(), ace_fence.size());
    ARMGT_CHECK(resolved_address() == data + 8);
    const auto updated = saved_stage.srt->PeekVerifiedWords(compute, saved_program.UserData());
    ARMGT_CHECK(std::ranges::equal(updated, flat));
}

void CheckRasterSamplesComputeMips() {
    using namespace armgt;
    GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr auto image = kGuestBase + kPs4PageSize;
    char path[] = "/tmp/armgt-raster-compute-mips.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, image, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr auto writer = kGuestBase + 0xc00;
    constexpr std::array store{
        0x7e000208u, 0x7e020208u, 0x7e040209u, // (s8,s8), value s9
        0xf0201100u, 0x00000200u, 0xbf810000u,
    };
    constexpr std::array sample{
        0xbeeb03ffu, 0u,
        0x7e0002f0u, 0x7e0202f0u, 0x7e040208u, // UV (0.5,0.5), explicit float LOD s8
        0xf0900100u, 0x00600200u, 0xbf8c0f70u,
        0x7e060280u, 0x7e0802f2u, 0xf800180fu, 0x04030302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, writer, store);
    WriteGuestGcn(memory, kFragmentAddress, sample);
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                kExtent, 0x80000000u, 1) == 0);
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    constexpr auto fp32 = (4u << 20) | (7u << 26);
    constexpr auto thin = (9u << 28) | (13u << 20) | 0xfacu;
    const auto write_tile = [&](std::uint64_t address, unsigned extent, float value, bool gfx = false) {
        // Each single-mip T# points directly at its own padded 256-byte tile.
        const std::array dispatch{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
            0xc0027602u, 0x212u, 0u, 10u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc00a7602u, 0x240u, std::uint32_t(address >> 8), fp32,
            (extent - 1) | ((extent - 1) << 14), thin, (extent - 1) << 13, 0u, 0u, 0u,
            extent / 2, std::bit_cast<std::uint32_t>(value),
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        if (gfx) backend.SubmitGfx(dispatch.data(), dispatch.size(), nullptr, 0);
        else backend.SubmitAsc(1, dispatch.data(), dispatch.size());
    };
    write_tile(image, 8, 0.25f);
    write_tile(image + 256, 4, 0.75f);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image, 512));
    const auto sample_level = [&](unsigned level, unsigned last_level, std::uint8_t red, bool present = true) {
        auto draw = programs.dcb;
        const std::array bindings{
            0xc0017600u, 0x0bu, 16u << 1, 0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0107600u, 0xcu, std::uint32_t(image >> 8), fp32, 7u | (7u << 14),
            thin | (last_level << 16), 7u << 13, 0u, 0u, 0u,
            std::bit_cast<std::uint32_t>(float(level)), 0u, 0u, 0u,
            0u, 0xfff000u, 1u << 26, 0u,
        };
        draw.insert(draw.end() - 5, bindings.begin(), bindings.end());
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (!present) return;
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, level, false));
        CheckCapturedPixels(backend, {red, 0, 0, 255});
    };
    sample_level(0, 1, 64);
    sample_level(1, 1, 191);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image, 512));

    // Guest RAM supplies the third mip and can change between draws.
    std::array<float, 64> tail;
    tail.fill(0.5f);
    ARMGT_CHECK(memory.WriteDirect(image + 512, tail.data(), sizeof(tail)));
    sample_level(2, 2, 128);
    tail.fill(1.0f);
    ARMGT_CHECK(memory.WriteDirect(image + 512, tail.data(), sizeof(tail)));
    sample_level(2, 2, 255);
    sample_level(1, 2, 191);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image, 512));

    // A six-layer array can use a separate 2D storage descriptor for each face.
    constexpr auto faces = image + 0x1000;
    write_tile(faces + 5 * 256, 8, 0.25f);
    write_tile(faces + (6 + 5) * 256, 4, 0.75f);
    constexpr std::array sample_array{
        0xbeeb03ffu, 0u,
        0x7e0002f0u, 0x7e0202f0u, 0x7e040209u, 0x7e060208u, // UV, layer s9, LOD s8
        0xf0904100u, 0x00600200u, 0xbf8c0f70u,
        0x7e060280u, 0x7e0802f2u, 0xf800180fu, 0x04030302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kAlternateFragmentAddress, sample_array);
    constexpr auto array_view = (13u << 28) | (13u << 20) | (1u << 16) | 0xfacu;
    for (const auto [level, layer, red, view] : {
             std::array{0u, 5u, 64u, array_view},
             std::array{0u, 5u, 0u, 0xffff0000u}, // Inactive slot with impossible MSAA sample count.
             std::array{1u, 5u, 191u, array_view},
             std::array{1u, 4u, 0u, array_view}}) {
        auto draw = programs.dcb;
        auto ps = std::ranges::find(draw, std::uint32_t(kFragmentAddress >> 8));
        ARMGT_CHECK(ps != draw.end());
        *ps = std::uint32_t(kAlternateFragmentAddress >> 8);
        const std::array bindings{
            0xc0017600u, 0x0bu, 16u << 1, 0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0107600u, 0xcu, std::uint32_t(faces >> 8), fp32, 7u | (7u << 14),
            view, (7u << 13) | 5u, 5u << 13, 0u, 0u,
            std::bit_cast<std::uint32_t>(float(level)), std::bit_cast<std::uint32_t>(float(layer)), 0u, 0u,
            0u, 0xfff000u, 1u << 26, 0u,
        };
        draw.insert(draw.end() - 5, bindings.begin(), bindings.end());
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, level, false));
        CheckCapturedPixels(backend, {static_cast<std::uint8_t>(red), 0, 0, 255});
    }
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(faces + 5 * 256, 256));
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(faces + 11 * 256, 256));

    // A later bad target must drop the flip, not the earlier inline image store.
    sample_level(0, 1, 64, false);
    const auto prior = backend.GetTelemetry().compute_dispatches_encoded;
    write_tile(image + 256, 4, 0.5f, true);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == prior);
    auto bad = programs.dcb;
    const auto cb = std::ranges::find(bad, 0x318u);
    ARMGT_CHECK(cb != bad.end());
    cb[5] = 0x7cu; // Unsupported, nonzero color format.
    backend.SubmitGfx(bad.data(), bad.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 0, false));
    sample_level(1, 1, 128);
}

void CheckCpuVisibleColorFence() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr std::uint64_t color = 0xe400000000ull;
    constexpr auto fence = kGuestBase + 0x800;
    char path[] = "/tmp/armgt-color-fence.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, color, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    close(fd);
    unlink(path);
    const auto cb = std::ranges::find(draw, 0x318u);
    cb[1] = static_cast<std::uint32_t>(color >> 8);
    cb[5] = 0x28u; // Linear RGBA8
    draw.insert(draw.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    draw.insert(draw.end(), {0xc0044700u, 0x528u, std::uint32_t(fence),
                             std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u});
    DirectMetalBackend backend;
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    std::uint32_t signal = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!signal && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &signal, sizeof(signal)));
    }
    std::array<std::uint32_t, kExtent * kExtent> pixels;
    bool gpu_owned = true;
    ARMGT_CHECK(signal == 1 && memory.ReadSubresource(color, pixels.data(), sizeof(pixels), &gpu_owned));
    ARMGT_CHECK(!gpu_owned && pixels[8 * kExtent + 8] == 0xffbf0040u && pixels[8 * kExtent + 26] == 0);
}

// Large linear targets stay on the GPU. The guest's first read has to fault and fetch the image.
void CheckTrappedColorRead() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr std::uint64_t color = 0xf400000000ull;
    constexpr std::uint32_t pitch = 256, height = 128, bytes = pitch * height * 4;
    char path[] = "/tmp/armgt-color-read.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, color, bytes, 0, 3, path, false) == Status::Ok);
    close(fd);
    unlink(path);
    const std::vector<std::uint32_t> stale(bytes / 4, 0x5a5a5a5au);
    ARMGT_CHECK(memory.WriteDirect(color, stale.data(), bytes));
    const auto cb = std::ranges::find(draw, 0x318u);
    cb[1] = static_cast<std::uint32_t>(color >> 8);
    cb[2] = pitch / 8 - 1;
    cb[3] = pitch * height / 64 - 1;
    cb[5] = 0x28u; // Linear RGBA8
    draw.insert(draw.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    constexpr auto fence = kGuestBase + 0x800;
    draw.insert(draw.end(), {0xc0044700u, 0x528u, std::uint32_t(fence),
                             std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u});
    std::array<std::uint32_t, bytes / kPs4PageSize> access;
    access.fill(3);
    std::uint64_t seq = 0;
    DirectMetalBackend backend;
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.protect_guest_memory = [&](auto address, auto size, auto permissions) {
        for (std::size_t i = 0; i < access.size(); ++i) {
            const auto page = color + i * kPs4PageSize;
            if (address <= page && page < address + size) access[i] = permissions;
        }
        return ++seq;
    };
    config.protect_ack_seq = [&] { return seq; };
    ARMGT_CHECK(backend.Initialize(config, &memory));
    for (int pass = 0; pass < 2; ++pass) {
        draw[draw.size() - 2] = pass + 1;
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        std::uint32_t signal = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (signal != std::uint32_t(pass + 1) && std::chrono::steady_clock::now() < deadline) {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &signal, sizeof(signal)));
        }
        // The guest must not see the fence before the pages are closed.
        ARMGT_CHECK(signal == std::uint32_t(pass + 1));
        ARMGT_CHECK(std::ranges::all_of(access, [](auto a) { return a == 0; }));
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(color, bytes));
        // One fault, on any page, publishes the whole image and opens all of it.
        backend.SynchronizeGuestMemoryRange(color + 3 * kPs4PageSize, kPs4PageSize, false);
        backend.NotifyGuestRead(color + 3 * kPs4PageSize, kPs4PageSize);
        ARMGT_CHECK(!memory.IsRangeGpuWritten(color, bytes));
        ARMGT_CHECK(std::ranges::all_of(access, [](auto a) { return a == 3; }));
        std::vector<std::uint32_t> pixels(bytes / 4);
        ARMGT_CHECK(memory.ReadNonFaulting(color, pixels.data(), bytes));
        // The triangle scales with the target, and covers its left half here.
        ARMGT_CHECK(pixels[32 * pitch + 64] == 0xffbf0040u && pixels.back() == stale.back());
        backend.NotifyGuestRead(color, kPs4PageSize); // Nothing left to fetch.
    }
    // Freeing part of the image publishes it first. The rest of it stays readable.
    draw[draw.size() - 2] = 3;
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    for (std::uint32_t signal = 0; signal != 3;) {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &signal, sizeof(signal)));
    }
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(color, bytes));
    ARMGT_CHECK(backend.LastError().empty());
    // Still the current target here, so the renderer also rejects its next draws.
    backend.SynchronizeGuestMemoryRange(color, kPs4PageSize, false);
    backend.NotifyMemoryMappingChanged(color, kPs4PageSize);
    ARMGT_CHECK(!memory.IsRangeGpuWritten(color, bytes));
    std::uint32_t pixel = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(color + (32 * pitch + 64) * 4, &pixel, 4) && pixel == 0xffbf0040u);
}

// Bytes that no image owns any more must not block their readers forever.
void CheckOrphanedImageRelease() {
    using namespace armgt;
    GuestMemoryMap memory;
    constexpr std::uint64_t image = 0x8000000000ull;
    constexpr std::uint32_t bytes = 16 * kPs4PageSize, small = 4096;
    char path[] = "/tmp/armgt-orphan.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, image, bytes, 0, 3, path, false) == Status::Ok);
    close(fd);
    unlink(path);
    DirectMetalBackend backend;
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(600)); };
    // A small input may still get its writer, however long that takes.
    memory.MarkGpuWritten(image, small);
    backend.NotifyGuestRead(image, small);
    wait();
    backend.NotifyGuestRead(image, small);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image, small));
    memory.ClearSubresourceGpuWritten(image, small);
    // GT7 reused the start of this image, and its texture is gone.
    memory.MarkGpuWritten(image + 5 * kPs4PageSize, bytes - 5 * kPs4PageSize);
    backend.NotifyGuestRead(image, bytes);
    ARMGT_CHECK(memory.IsRangeGpuWritten(image, bytes));
    wait();
    backend.NotifyGuestRead(image, bytes);
    ARMGT_CHECK(!memory.IsRangeGpuWritten(image, bytes));
}

void CheckCpuVisibleColorFenceWithUma() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr std::uint64_t color = 0xe400000000ull; // Linear RGBA8 (<= 64 KB) in high memory.
    constexpr auto fence = kGuestBase + 0x800;
    char path[] = "/tmp/armgt-color-fence-uma.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, color, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    close(fd);
    unlink(path);
    const auto cb = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(cb != draw.end());
    cb[1] = static_cast<std::uint32_t>(color >> 8);
    cb[5] = 0x28u;
    draw.insert(draw.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    draw.insert(draw.end(), {0xc0044700u, 0x528u, std::uint32_t(fence),
                             std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u});
    DirectMetalBackend backend;
    MetalBackendConfig config{
        .create_window = false,
        .async_compute_execution = true,
        .uma_small_buffers = true,
    };
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    std::uint32_t signal = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!signal && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &signal, sizeof(signal)));
    }
    std::array<std::uint32_t, kExtent * kExtent> pixels;
    bool gpu_owned = true;
    ARMGT_CHECK(signal == 1 && memory.ReadSubresource(color, pixels.data(), sizeof(pixels), &gpu_owned));
    ARMGT_CHECK(!gpu_owned && pixels[8 * kExtent + 8] == 0xffbf0040u && pixels[8 * kExtent + 26] == 0);
    ARMGT_CHECK(backend.LastError().empty());
}

void CheckRasterFeedbackCopies() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto seed = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto target = kScanoutAddress; // Unregistered, linear RGBA8.
    const auto cb = std::ranges::find(seed, 0x318u);
    ARMGT_CHECK(cb != seed.end());
    cb[5] = 0x28u;
    seed.insert(seed.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    constexpr std::array swap_channels{
        0xbeeb03ffu, 0u, 0x7e000288u, 0x7e020288u,           // integer coordinates (8, 8)
        0xf0001f00u, 0x00000200u, 0xbf8c0f70u,              // image_load v[2:5], s[0:7]
        0xf800180fu, 0x05020304u, 0xbf810000u,                // export B, G, R, A
    };
    WriteGuestGcn(memory, kAlternateFragmentAddress, swap_channels);
    auto sample = seed;
    const auto ps = std::ranges::find(sample, std::uint32_t(kFragmentAddress >> 8));
    ARMGT_CHECK(ps != sample.end());
    *ps = std::uint32_t(kAlternateFragmentAddress >> 8);
    ps[3] = 8u << 1;
    sample.insert(sample.end() - 5, {0xc0087600u, 0xcu, std::uint32_t(target >> 8),
        10u << 20, 31u | (31u << 14), (9u << 28) | (8u << 20) | 0xfacu, 31u << 13, 0u, 0u, 0u});
    constexpr auto copy = kGuestBase + 0x3000;
    constexpr std::array dma{0xc0055000u, 0u, std::uint32_t(target), std::uint32_t(target >> 32),
                             std::uint32_t(copy), std::uint32_t(copy >> 32), 32u * 32u * 4u};
    DirectMetalBackend backend;
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(seed.data(), seed.size(), nullptr, 0);
    std::array<std::uint32_t, 32 * 32> reference{};
    backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    ARMGT_CHECK(memory.ReadNonFaulting(copy, reference.data(), sizeof(reference)));
    constexpr std::uint32_t original = 0xffbf0040u, swapped = 0xff4000bfu;
    ARMGT_CHECK(reference[8 * 32 + 8] == original);
    for (unsigned count : {15u, 1u}) {
        for (unsigned i = 0; i < count; ++i) backend.SubmitGfx(sample.data(), sample.size(), nullptr, 0);
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        std::array<std::uint32_t, 32 * 32> pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(copy, pixels.data(), sizeof(pixels)));
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const auto expected = count == 15 && reference[i] == original ? swapped : reference[i];
            if (pixels[i] != expected)
                std::fprintf(stderr, "feedback %u draws, pixel %zu seed=%08x got=%08x expected=%08x\n",
                             count, i, reference[i], pixels[i], expected);
            ARMGT_CHECK(pixels[i] == expected);
        }
    }

    // Both targets have the same texture format and size. Each fragment must see
    // both pre-draw colors even when a prior draw supplied reusable snapshots.
    constexpr auto second = target + 0x1000;
    std::array<std::uint32_t, 32 * 32> second_pixels;
    second_pixels.fill(swapped);
    ARMGT_CHECK(memory.WriteDirect(second, second_pixels.data(), sizeof(second_pixels)));
    constexpr auto exchange_ps = kAlternateFragmentAddress + 0x100;
    constexpr std::array exchange_channels{
        0xbeeb03ffu, 0u, 0x7e000288u, 0x7e020288u,
        0xf0001f00u, 0x00000200u, // Load CB0 into v[2:5].
        0xf0001f00u, 0x00020600u, // Load CB3 into v[6:9].
        0xbf8c0f70u,
        0xf800000fu, 0x09080706u, // CB0 receives CB3.
        0xf800183fu, 0x05040302u, // CB3 receives CB0.
        0xbf810000u,
    };
    WriteGuestGcn(memory, exchange_ps, exchange_channels);
    auto both = seed;
    auto program = std::ranges::find(both, std::uint32_t(kFragmentAddress >> 8));
    *program = std::uint32_t(exchange_ps >> 8);
    program[3] = 16u << 1;
    both.insert(both.end() - 5, {
        0xc0016900u, 0x1c5u, 0x9009u, 0xc0026900u, 0x08eu, 0xf00fu, 0xf00fu,
        0xc0066900u, 0x345u, std::uint32_t(second >> 8), 3u, 15u, 0u, 0x28u, 8u,
        0xc0107600u, 0x0cu,
        std::uint32_t(target >> 8), 10u << 20, 31u | (31u << 14), (9u << 28) | (8u << 20) | 0xfacu,
        31u << 13, 0u, 0u, 0u,
        std::uint32_t(second >> 8), 10u << 20, 31u | (31u << 14), (9u << 28) | (8u << 20) | 0xfacu,
        31u << 13, 0u, 0u, 0u,
    });
    auto first_pixels = reference;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < reference.size(); ++i) {
            if (reference[i] == original) std::swap(first_pixels[i], second_pixels[i]);
        }
        backend.SubmitGfx(both.data(), both.size(), nullptr, 0);
        for (auto address : {target, second}) {
            auto read = dma;
            read[2] = std::uint32_t(address);
            backend.SubmitGfx(read.data(), read.size(), nullptr, 0);
            std::array<std::uint32_t, 32 * 32> pixels;
            ARMGT_CHECK(memory.ReadNonFaulting(copy, pixels.data(), sizeof(pixels)));
            ARMGT_CHECK(pixels == (address == target ? first_pixels : second_pixels));
        }
    }
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

void CheckRasterImageBindings() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr std::array fragment{
        0xbeeb03ffu, 0u,
        0x7e0002f0u, 0x7e0202f0u, // v0 and v1: UV (0.5, 0.5).
        0xf09c0100u, 0x00600200u, // image_sample_lz v2, v[0:1], s[0:7], s[12:15] dmask:1.
        0xbf8c0f70u,
        0x7e060280u, 0x7e0802f2u,
        0xf800180fu, 0x04030302u,
        0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, fragment);

    const auto vs_registers = std::ranges::find(programs.dcb, 0xc0047600u);
    ARMGT_CHECK(vs_registers != programs.dcb.end());
    const auto ps_registers = std::find(vs_registers + 1, programs.dcb.end(), 0xc0047600u);
    ARMGT_CHECK(ps_registers != programs.dcb.end() && ps_registers[1] == 8u);
    ps_registers[5] = 16u << 1;

    constexpr auto image_address = kGuestBase + 0x2000;
    constexpr auto alternate_image = image_address + 0x100;
    constexpr std::array<std::uint32_t, 8> null_color{0, 0x00a00000, 0, 0x90d00fac, 0, 0, 0, 0};
    constexpr std::array<std::uint32_t, 8> null_float{0, 0x1c400000, 0, 0x90d00fac, 0, 0, 0, 0};
    constexpr std::array<std::uint32_t, 8> bc6{
        std::uint32_t(image_address >> 8), 40u << 20, 3u | (3u << 14), 0x90d00fac, 0, 0, 0, 0,
    };
    auto color = bc6;
    color[1] = null_color[1];

    MetalBackendConfig config;
    config.create_window = false;
    config.window_width = config.window_height = kExtent;
    constexpr auto variant_register = 8u;
    std::array<std::vector<std::uint32_t>, 2> original_spirv;
    DirectMetalBackend backend;
    config.compile_graphics_programs.raster = [&](const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
                                                  std::string& error) {
        auto compiled = CompileMetalRasterPrograms(memory, draw, error);
        if (!compiled || !compiled->fragment) return compiled;
        auto& fragment = *compiled->fragment;
        const auto variant = draw.state.Program(MetalGuestGraphicsStage::Ps).UserData()[variant_register];
        // Sampling the texture above cannot modify guest memory. Missing
        // color-only pipelines may show a temporary clear while compiling.
        ARMGT_CHECK(fragment.has_only_raster_effects);
        fragment.program.user_registers.push_back({variant_register, 0xffffffffu, variant});
        if (variant == 1) {
            original_spirv = {compiled->vertex.program.spirv.Get(), fragment.program.spirv.Get()};
        } else if (variant != 0) {
            ARMGT_CHECK(compiled->vertex.program.spirv == original_spirv[0] &&
                        fragment.program.spirv == original_spirv[1]);
        }
        if (variant == 3) fragment.color_write_masks[0] = 7;
        if (variant == 4) {
            ARMGT_CHECK(fragment.images.size() == 1);
            fragment.images.front().allow_null = true;
            auto& words = fragment.images.front().multi_load.emplace();
            words.load_mask = 0xff;
            words.offsets = {9, 1, 2, 3, 4, 5, 6, 7};
        }
        if (variant == 2) {
            // The preceding red frame remains available while submission holds the renderer lock.
            CheckCapturedPixels(backend, {255, 0, 0, 255});
            ARMGT_CHECK(fragment.srt && fragment.images.size() == 1);
            auto& image = fragment.images.front();
            const auto offset = image.descriptor_dword;
            const auto original_size = fragment.srt->dword_count;
            image.descriptor_dword = static_cast<std::uint32_t>(original_size);
            fragment.srt->dword_count += 8;
            fragment.srt->refresh = [offset, original_size, refresh = std::move(fragment.srt->refresh)](
                const MetalShaderInputMemory& memory, std::span<const std::uint32_t, 16> ud,
                std::span<std::uint32_t> flat, std::string& error) {
                if (!refresh(memory, ud, flat.first(original_size), error)) return false;
                auto image_words = flat.last<8>();
                std::ranges::copy(flat.subspan(offset, 8), image_words.begin());
                image_words[0] = static_cast<std::uint32_t>(alternate_image >> 8);
                image_words[1] = (image_words[1] & ~63u) | static_cast<std::uint32_t>(alternate_image >> 40);
                return true;
            };
        }
        return compiled;
    };
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                kExtent, 0x80000000u, 1) == 0);
    const auto make_draw = [&](const auto& image, std::uint32_t variant = 0) {
        auto draw = programs.dcb;
        auto commands = std::ranges::find(draw, 0xc0033500u);
        ARMGT_CHECK(commands != draw.end());
        std::array<std::uint32_t, 21> shader_data{0xc0016900u, 0x202u, 0x00cc0010u,
                                                 0xc0107600u, 0xcu};
        std::ranges::copy(image, shader_data.begin() + 5);
        shader_data[5 + variant_register] = variant;
        draw.insert(commands, shader_data.begin(), shader_data.end());
        return draw;
    };
    {
        // Older stage files marked even a read-only image sample as unsafe.
        // Only the exact shader reproduced by the current compiler can be upgraded.
        char tmp[] = "/tmp/armgt_gcn_effects_XXXXXX";
        ARMGT_CHECK(::mkdtemp(tmp));
        const auto writer = std::filesystem::path(tmp) / "writer";
        OpenMetalGraphicsStageCache(writer);
        const auto decoded = MetalGraphicsPm4Decoder{}.Decode(make_draw(color));
        const auto& draw = std::get<std::vector<MetalGuestDraw>>(decoded).front();
        std::string error;
        const auto compiled = CompileMetalRasterPrograms(memory, draw, error);
        ARMGT_CHECK(compiled && compiled->fragment && compiled->fragment->has_only_raster_effects);
        const auto& program = compiled->fragment->program;
        const auto& words = program.spirv.Get();
        ARMGT_CHECK(words.size() > 5);
        const auto file = std::filesystem::directory_iterator(writer)->path();
        std::ifstream input(file, std::ios::binary);
        std::string bytes{std::istreambuf_iterator<char>{input}, {}};
        const auto size = words.size() * sizeof(std::uint32_t);
        const auto offset = bytes.find(std::string_view(reinterpret_cast<const char*>(words.data()), size));
        ARMGT_CHECK(offset != std::string::npos);
        // Follow the persisted resource words, optional hash, and user register matches.
        const auto flags = offset + size + 2 * sizeof(std::uint32_t) + sizeof(std::uint8_t) +
                           (program.orb_hash ? sizeof(std::uint64_t) : 0) + sizeof(std::uint32_t) +
                           program.user_registers.size() * sizeof(MetalVerifiedShaderProgram::RegisterMatch);
        ARMGT_CHECK(flags < bytes.size() && (bytes[flags] & 2));
        bytes[flags] &= ~2;
        const auto reload = [&](const char* name, bool expect_safe) {
            const auto reader = std::filesystem::path(tmp) / name;
            std::filesystem::create_directory(reader);
            std::ofstream(reader / file.filename(), std::ios::binary).write(bytes.data(), bytes.size());
            OpenMetalGraphicsStageCache(reader);
            const auto hit = CompileMetalRasterPrograms(memory, draw, error);
            ARMGT_CHECK(hit && hit->fragment);
            ARMGT_CHECK(hit->fragment->has_only_raster_effects == expect_safe);
            ARMGT_CHECK(hit->fragment->program.spirv.size() == words.size());
            ARMGT_CHECK(std::memcmp(hit->fragment->program.spirv.Get().data(), bytes.data() + offset, size) == 0);
        };
        reload("legacy", true);
        bytes[offset + 2 * sizeof(std::uint32_t)] ^= 1; // Different SPIR-V generator.
        reload("mismatch", false);
        OpenMetalGraphicsStageCache(writer);
        std::filesystem::remove_all(tmp);
    }
    {
        // A pixel shader that also performs an image store must never
        // qualify for a deferred color-only replacement.
        constexpr std::array store_fragment{
            0xbeeb03ffu, 0u,
            0x7e000280u, 0x7e020280u, 0x7e0402f2u,
            0xf0201100u, 0x00000200u, // image_store v2, v[0:1], s[0:7] dmask:1 unorm
            0xbf8c0f70u,
            0x7e060280u, 0x7e0802f2u,
            0xf800180fu, 0x04030302u,
            0xbf810000u,
        };
        WriteGuestGcn(memory, kFragmentAddress, store_fragment);
        const auto decoded = MetalGraphicsPm4Decoder{}.Decode(make_draw(color));
        const auto& draw = std::get<std::vector<MetalGuestDraw>>(decoded).front();
        std::string error;
        const auto compiled = CompileMetalRasterPrograms(memory, draw, error);
        ARMGT_CHECK(compiled && compiled->fragment);
        // Raster storage images are currently unbound. The IR proof
        // must still see the attempted side effect.
        ARMGT_CHECK(!compiled->fragment->has_only_raster_effects);
        WriteGuestGcn(memory, kFragmentAddress, fragment);
    }
    const auto submit = [&](const auto& image, std::uint32_t variant = 0) {
        auto draw = make_draw(image, variant);
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    };
    const auto present = [&](const auto& image, Pixel expected, std::uint32_t variant = 0) {
        submit(image, variant);
        if (!backend.VideoOutSubmitFlip(handle, 0, 0, false)) {
            std::fprintf(stderr, "Sampled image draw failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        CheckCapturedPixels(backend, expected);
    };
    // Rebinding a folded FMask sample to an ordinary image must select new shader code.
    auto fmask = color;
    fmask[1] = 56u << 20;
    present(fmask, {255, 0, 0, 255});
    present(null_color, {0, 0, 0, 255});

    // A BC6H mode 11 block with identical (1, 0, 0) endpoints.
    constexpr std::array bc6_block{0x3de3u, 0xf78u, 0u, 0u};
    ARMGT_CHECK(memory.WriteDirect(image_address, bc6_block.data(), sizeof(bc6_block)));
    present(bc6, {255, 0, 0, 255});
    auto remapped_bc6 = bc6;
    remapped_bc6[1] |= 9u << 26;
    present(remapped_bc6, {255, 0, 0, 255});
    // The same mode 11 endpoints encode negative red only in the signed format.
    constexpr std::array signed_block{3u | (768u << 5), 768u << 3, 0u, 0u};
    ARMGT_CHECK(memory.WriteDirect(image_address, signed_block.data(), sizeof(signed_block)));
    present(bc6, {255, 0, 0, 255});
    auto signed_bc6 = bc6;
    signed_bc6[1] |= 1u << 26;
    present(signed_bc6, {0, 0, 0, 255});
    present(null_color, {0, 0, 0, 255});
    std::array<std::uint32_t, 8 * 8> rgba_texels;
    rgba_texels.fill(0xffffffffu);
    ARMGT_CHECK(memory.WriteDirect(image_address, rgba_texels.data(), sizeof(rgba_texels)));
    present(color, {255, 0, 0, 255});
    present(null_color, {0, 0, 0, 255});
    present(null_float, {0, 0, 0, 255});

    // The address and format of an unused slot change independently. A
    // fallback chosen only because the address was outside the aperture
    // must not be used to decode the new, addressable descriptor.
    constexpr std::array stale{0x32000000u, 0x32800000u, 0x3f800000u, 0x80000000u,
                               0xaa800000u, 0xab000000u, 0xb8000000u, 0x3f800000u};
    auto outside = stale;
    outside[1] |= 1u;
    present(outside, {0, 0, 0, 255});
    present(stale, {0, 0, 0, 255});
    present(color, {255, 0, 0, 255});

    // On Lago Maggiore an unused array slot holds GT7's own command words. Read as a T# they
    // name a multisampled array with believable levels, which the shader builder cannot express.
    {
        auto array_fragment = fragment;
        const auto sample = std::ranges::find_if(array_fragment, [](std::uint32_t word) {
            return (word >> 26) == 0x3cu;
        });
        ARMGT_CHECK(sample != array_fragment.end());
        *sample |= 1u << 14; // da
        WriteGuestGcn(memory, kAlternateFragmentAddress, array_fragment);
        auto leftover = color;
        leftover[3] = (leftover[3] & 0x0ff00fffu) | (15u << 28);
        std::uint64_t built = 0;
        for (const auto& [format, control] : {std::pair{leftover[1], leftover[3]},
                                              std::pair{0x32800000u, 0xf0030924u},
                                              std::pair{0xc0001000u, 0xf0021000u},
                                              std::pair{leftover[1], 0xf0010492u}}) {
            leftover[1] = format;
            leftover[3] = control;
            auto draw = make_draw(leftover);
            *std::ranges::find(draw, std::uint32_t(kFragmentAddress >> 8)) =
                std::uint32_t(kAlternateFragmentAddress >> 8);
            backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
            if (!backend.VideoOutSubmitFlip(handle, 0, 0, false)) {
                std::fprintf(stderr, "Leftover array draw failed: %s\n", backend.LastError().c_str());
                ARMGT_CHECK(false);
            }
            CheckCapturedPixels(backend, {0, 0, 0, 255});
            // Later leftovers must reuse the shader that ignores this slot.
            const auto compiles = backend.GetTelemetry().spirv_to_msl_compiles;
            ARMGT_CHECK(!built || compiles == built);
            built = compiles;
        }
        present(color, {255, 0, 0, 255});
    }

    // Sample (-0.5, -0.5) from a white image. Mirroring reaches its center,
    // while ordinary border addressing returns transparent black.
    auto mirrored_fragment = fragment;
    mirrored_fragment[2] = 0x7e0002f1u;
    mirrored_fragment[3] = 0x7e0202f1u;
    WriteGuestGcn(memory, kAlternateFragmentAddress, mirrored_fragment);
    for (const auto mode : {0x2fu, 0x2eu, 0x36u}) {
        auto draw = make_draw(color);
        *std::ranges::find(draw, std::uint32_t(kFragmentAddress >> 8)) =
            std::uint32_t(kAlternateFragmentAddress >> 8);
        const auto data = std::ranges::find(draw, 0xc0107600u);
        ARMGT_CHECK(data != draw.end());
        data[2 + 12] = mode;
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
        CheckCapturedPixels(backend, {mode == 0x2fu ? std::uint8_t{255} : std::uint8_t{0}, 0, 0, 255});
    }

    rgba_texels.fill(0xff000080u);
    ARMGT_CHECK(memory.WriteDirect(alternate_image, rgba_texels.data(), sizeof(rgba_texels)));
    present(color, {255, 0, 0, 255}, 1);
    const auto compiles = backend.GetTelemetry().spirv_to_msl_compiles;
    present(color, {128, 0, 0, 255}, 2);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == compiles);
    present(color, {255, 0, 0, 255}, 3);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == compiles + 2);

    // The Metal pipeline is identical to variant 1, but only s9 carries
    // the image address in this variant. Change it within the same pass.
    // Both triangles have the same Z, so disable depth testing for both.
    const auto without_z = [&](std::uint32_t variant) {
        auto draw = make_draw(color, variant);
        draw.insert(draw.begin(), {0xc0016900u, 0x200u, 0u});
        return draw;
    };
    auto warm = without_z(1);
    backend.SubmitGfx(warm.data(), warm.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {255, 0, 0, 255});
    const auto without_depth = backend.GetTelemetry().spirv_to_msl_compiles;
    auto indirect_pair = without_z(4);
    auto user = std::ranges::find(indirect_pair, 0xc0107600u);
    ARMGT_CHECK(user != indirect_pair.end());
    user[2 + 9] = 0; // Initially unbound.
    indirect_pair.insert(indirect_pair.end(), {0xc0017600u, 0xcu + 9, std::uint32_t(alternate_image >> 8),
                                              0xc0033500u, 4u, 1u, 3u, 0u});
    backend.SubmitGfx(indirect_pair.data(), indirect_pair.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {128, 0, 0, 255});
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == without_depth);

    // Alternate two warm textures in one pass. A changing unused register
    // prevents the whole-draw cache from hiding a stale resource binding.
    // Test both a contiguous T# and the split descriptor from variant 4.
    for (const auto variant : {1u, 4u}) {
        const auto address_reg = variant == 4 ? 9u : 0u;
        for (const auto last : {alternate_image, image_address, std::uint64_t{0}}) {
            if (!last && variant == 1) continue;
            auto stream = without_z(variant);
            auto regs = std::ranges::find(stream, 0xc0107600u);
            ARMGT_CHECK(regs != stream.end());
            regs[2 + address_reg] = std::uint32_t(image_address >> 8);
            for (std::uint32_t i = 1; i <= 16; ++i) {
                const auto address = i == 16 ? last : (i & 1) ? alternate_image : image_address;
                stream.insert(stream.end(), {0xc0017600u, 0xcu + address_reg, std::uint32_t(address >> 8),
                                             0xc0017600u, 0xcu + 10, i, 0xc0033500u, 4u, 1u, 3u, 0u});
            }
            backend.SubmitGfx(stream.data(), stream.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
            const auto red = std::uint8_t(last == image_address ? 255 : last == alternate_image ? 128 : 0);
            CheckCapturedPixels(backend, {red, 0, 0, 255});
            ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == without_depth);
        }
    }

    // A later raster draw reinterprets a retained packed-float target as RGBA8.
    constexpr auto packed = kGuestBase + 0x100000;
    constexpr auto cmask = packed + 128 * 64 * 4;
    char clear_file[] = "/tmp/armgt-raster-retained-color-XXXXXX";
    const auto clear_fd = ::mkstemp(clear_file);
    ARMGT_CHECK(clear_fd >= 0 && ::ftruncate(clear_fd, 3 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(2, packed, 3 * kPs4PageSize, 0, 3, clear_file, false) == Status::Ok);
    ::close(clear_fd);
    ::unlink(clear_file);
    const std::array clear{
        0xc00d6900u, 0x318u, std::uint32_t(packed >> 8), 15u, 127u, 0u, 0x42718u, 0x1ceu, 0u,
        std::uint32_t(cmask >> 8), 0u, 0u, 0u, 0x3c0u, 0u,
        0xc0001000u, 128u | (64u << 16), 0xc0016900u, 0x202u, 0x00cc0020u,
        0xc0017900u, 0x242u, 5u, 0xc0012d00u, 4u, 2u,
    };
    backend.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
    present(null_color, {0, 0, 0, 255});
    ARMGT_CHECK(memory.IsRangeGpuWritten(packed, 128 * 64 * 4));
    auto reinterpreted = color;
    reinterpreted[0] = static_cast<std::uint32_t>(packed >> 8);
    reinterpreted[2] = 127u | (63u << 14);
    reinterpreted[3] = (9u << 28) | (14u << 20) | 0xfacu;
    reinterpreted[4] = 127u << 13;
    present(reinterpreted, {0xc0, 0, 0, 255});
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(packed, 128 * 64 * 4));

    // Stage indices before sampling an attachment that forces a command buffer split.
    auto next_clear = clear;
    next_clear[13] = 0x380u;
    const std::array<std::byte, 128> zero_cmask{};
    ARMGT_CHECK(memory.WriteDirect(cmask, zero_cmask.data(), zero_cmask.size()));
    backend.SubmitGfx(next_clear.data(), next_clear.size(), nullptr, 0);

    // Leave a draw to the packed target pending. The sampled center is outside its triangle.
    WriteGuestGcn(memory, kAlternateFragmentAddress, kFragmentGcn);
    auto producer = programs.dcb;
    const auto producer_ps = std::ranges::find(producer, std::uint32_t(kFragmentAddress >> 8));
    ARMGT_CHECK(producer_ps != producer.end());
    *producer_ps = std::uint32_t(kAlternateFragmentAddress >> 8);
    producer_ps[3] = 0;
    const auto producer_cb = std::ranges::find(producer, 0x318u);
    ARMGT_CHECK(producer_cb != producer.end());
    std::copy_n(clear.begin() + 2, 6, producer_cb + 1);
    producer.resize(producer.size() - 5);
    producer.insert(producer.end(), {
        0xc0001000u, 128u | (64u << 16), 0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
        0xc0012d00u, 3u, 2u,
    });
    backend.SubmitGfx(producer.data(), producer.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);

    const auto before_split = backend.GetTelemetry().command_buffers_submitted;
    submit(reinterpreted);
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == before_split + 2);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(packed, 128 * 64 * 4));
    // Span the index offset after the producer's constants with degenerate triangles.
    constexpr std::array<std::uint16_t, 96> degenerate{};
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress + sizeof(std::uint16_t), degenerate.data(), sizeof(degenerate)));
    auto followup = make_draw(reinterpreted);
    const auto indices = std::ranges::find(followup, 0xc0033500u);
    ARMGT_CHECK(indices != followup.end());
    indices[1] = degenerate.size() + 1;
    indices[3] = degenerate.size();
    backend.SubmitGfx(followup.data(), followup.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {0x80, 0, 0, 255});
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress + sizeof(std::uint16_t),
                                  programs.indices.data(), sizeof(programs.indices)));

    constexpr std::array buffer_fragment{
        0xbeeb03ffu, 0u,
        0xe0300000u, 0x80000200u, // buffer_load_dword v2, off, s[0:3], 0
        0xbf8c0f70u,
        0x7e060280u, 0x7e0802f2u,
        0xf800180fu, 0x04030302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, buffer_fragment);
    constexpr auto one = std::bit_cast<std::uint32_t>(1.0f);
    ARMGT_CHECK(memory.WriteDirect(image_address, &one, sizeof(one)));
    const std::array bounded{std::uint32_t(image_address), 0x407000u | std::uint32_t(image_address >> 32),
                             1u, 0x18027204u};
    const std::array unbounded{std::uint32_t(image_address), std::uint32_t(image_address >> 32),
                               0xffffffffu, 0x2000c004u};
    auto empty = bounded;
    empty[2] = 0;
    present(bounded, {255, 0, 0, 255});
    present(empty, {0, 0, 0, 255});
    present(unbounded, {255, 0, 0, 255});
    present(empty, {0, 0, 0, 255});

    constexpr std::uint64_t arena = 0x7210000000ull;
    constexpr std::size_t arena_size = 8u << 20;
    char backing[] = "/tmp/armgt_open_ended_XXXXXX";
    const int fd = ::mkstemp(backing);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, arena_size) == 0);
    ARMGT_CHECK(memory.MapRegion(3, arena, arena_size, 0, 3, backing, false) == Status::Ok);
    ::close(fd);
    // A finite V# spans the arena, but the shader loads only dword zero.
    // The GPU-owned tail has no producer accessible to the CPU.
    auto broad = bounded;
    broad[0] = static_cast<std::uint32_t>(arena);
    broad[1] = static_cast<std::uint32_t>(arena >> 32) | (4u << 16);
    broad[2] = arena_size / 4;
    ARMGT_CHECK(memory.WriteDirect(arena, &one, sizeof(one)));
    memory.MarkGpuWritten(arena + kPs4PageSize, sizeof(one));
    present(broad, {255, 0, 0, 255});
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(arena + kPs4PageSize, sizeof(one)));
    const std::array publish_tail{GuestMemoryWrite{arena + kPs4PageSize, std::as_bytes(std::span{&one, 1})}};
    ARMGT_CHECK(memory.PublishGpuSubresources(publish_tail));

    // The last eight bytes of this finite V# fall outside the mapped arena.
    auto straddling = broad;
    constexpr auto near_end = arena + arena_size - 56;
    straddling[0] = static_cast<std::uint32_t>(near_end);
    straddling[2] = 16;
    ARMGT_CHECK(memory.WriteDirect(near_end, &one, sizeof(one)));
    present(straddling, {255, 0, 0, 255});
    auto read_tail = buffer_fragment;
    read_tail[2] |= 56u; // buffer_load_dword at byte offset 56
    WriteGuestGcn(memory, kFragmentAddress, read_tail);
    present(straddling, {0, 0, 0, 255});
    ARMGT_CHECK(memory.MapRegion(4, arena + arena_size, kPs4PageSize, 0, 3, backing, false) == Status::Ok);
    ::unlink(backing);
    present(straddling, {255, 0, 0, 255});
    ARMGT_CHECK(memory.UnmapRegion(4) == Status::Ok);
    WriteGuestGcn(memory, kFragmentAddress, buffer_fragment);

    auto whole = unbounded;
    whole[0] = static_cast<std::uint32_t>(arena);
    whole[1] = static_cast<std::uint32_t>(arena >> 32);
    auto suffix = whole;
    suffix[0] += 256;
    ARMGT_CHECK(memory.WriteDirect(arena + 256, &one, sizeof(one)));
    // Every fragment must run even when consecutive triangles have identical Z.
    programs.dcb.insert(programs.dcb.begin(), {0xc0016900u, 0x200u, 0u});
    submit(whole);
    // Distinct draws reference the same multi-megabyte suffix before a single flip.
    for (unsigned i = 0; i < 65; ++i) submit(suffix);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {255, 0, 0, 255});
    submit(whole);
    submit(suffix);
    constexpr std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(arena + 256, &zero, sizeof(zero)));
    present(suffix, {0, 0, 0, 255});
    submit(whole);
    ARMGT_CHECK(memory.WriteDirect(arena, &one, sizeof(one)));
    auto pair = make_draw(suffix);
    const auto last = make_draw(whole);
    pair.insert(pair.end(), last.begin(), last.end());
    backend.SubmitGfx(pair.data(), pair.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {255, 0, 0, 255});
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
}

// Reuse the same 128 KiB for a depth target and a compute-written 3D image.
void CheckRasterVolumeOrdering() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto backing = kGuestBase + 0x10000;
    constexpr auto bytes = 256 * 128 * sizeof(float);
    char path[] = "/tmp/armgt-raster-volume-XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, backing, bytes, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);

    constexpr std::array fetch{
        0xbeeb03ffu, 0u, 0x7e000280u, 0x7e020280u, 0x7e040280u, // (0, 0, 0)
        0xf0001100u, 0x00000300u, 0xbf8c0f70u,                 // image_load v3
        0x7e080280u, 0x7e0a02f2u, 0xf800180fu, 0x05040403u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, fetch);
    constexpr auto writer = kGuestBase + 0x400;
    constexpr std::array store{
        0x7e000280u, 0x7e020280u, 0x7e040280u, 0x7e0602ffu, std::bit_cast<std::uint32_t>(0.75f),
        0xf0201100u, 0x00000300u, 0xbf810000u,
    };
    WriteGuestGcn(memory, writer, store);
    constexpr std::array descriptor{
        std::uint32_t(backing >> 8), (4u << 20) | (7u << 26), 63u | (63u << 14),
        (10u << 28) | (13u << 20) | 0xfacu, (63u << 13) | 7u, 0u, 0u, 0u,
    };
    const auto ps = std::ranges::find(draw, std::uint32_t(kFragmentAddress >> 8));
    ARMGT_CHECK(ps != draw.end());
    ps[3] = 8u << 1;
    std::vector<std::uint32_t> inputs{0xc0016900u, 0x000u, 0u, 0xc0016900u, 0x200u, 0u,
                                     0xc0016900u, 0x202u, 0x00cc0010u, 0xc0087600u, 0xcu};
    inputs.insert(inputs.end(), descriptor.begin(), descriptor.end());
    draw.insert(std::ranges::find(draw, 0xc0033500u), inputs.begin(), inputs.end());

    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.async_compute_execution = true;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                kExtent, 0x80000000u, 1) == 0);
    const auto clear = [&](float value) {
        const std::array commands{
            0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
            0xc0027600u, 0x08u, 0u, 0u, 0xc0017900u, 0x242u, 4u,
            0xc0016900u, 0x08eu, 0u, 0xc0016900u, 0x1c5u, 0u,
            0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(backing >> 8), 0u, std::uint32_t(backing >> 8), 0u,
            31u | (15u << 11), 511u, 0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(value),
            0xc0016900u, 0x000u, 1u, 0xc0016900u, 0x200u, 0x76u, 0xc0012d00u, 3u, 2u,
        };
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    };
    clear(0.25f);
    const auto sample = [&] { backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0); };
    const auto present = [&](std::uint8_t red) {
        if (!backend.VideoOutSubmitFlip(handle, 0, 0, false)) {
            std::fprintf(stderr, "Volume flip failed: %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        CheckCapturedPixels(backend, {red, 0, 0, 255});
    };
    constexpr auto fence = kGuestBase + 0x600;
    constexpr std::array signal{
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    backend.SubmitGfx(signal.data(), signal.size(), nullptr, 0);

    std::vector<std::uint32_t> dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u, 0xc0087602u, 0x240u,
    };
    dispatch.insert(dispatch.end(), descriptor.begin(), descriptor.end());
    dispatch.insert(dispatch.end(), {0xc0031502u, 1u, 1u, 1u, 1u});
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    backend.SubmitAsc(1, dispatch.data(), dispatch.size());
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    sample();
    // Rewriting the same retained texture must retire the earlier raster reader in guest order.
    constexpr auto second_writer = writer + 0x100;
    auto second_store = store;
    second_store[4] = std::bit_cast<std::uint32_t>(0.25f);
    WriteGuestGcn(memory, second_writer, second_store);
    dispatch[2] = std::uint32_t(second_writer >> 8);
    backend.SubmitAsc(1, dispatch.data(), dispatch.size());
    backend.SynchronizeGuestMemory();
    present(191);
    sample();
    present(64);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(backing, bytes));

    // The pending depth clear now owns the sampled texel.
    clear(0.5f);
    sample();
    present(128);
}

void CheckNativeScanout(armgt::GuestMemoryMap& memory, const PreparedPrograms& programs) {
    constexpr auto label_address = kGuestBase + 0x10000;
    char labels_file[] = "/tmp/armgt_scanout_labels_XXXXXX";
    const int fd = ::mkstemp(labels_file);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, armgt::kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(armgt::kVideoOutScratchSlot, label_address, armgt::kPs4PageSize,
                                 0, 3, labels_file, false) == armgt::Status::Ok);
    ::close(fd);
    ::unlink(labels_file);
    auto* labels = reinterpret_cast<std::uint64_t*>(memory.Translate(label_address, 16));
    ARMGT_CHECK(labels);

    std::size_t irq_attempts = 0;
    std::size_t completion_attempts = 0;
    int displayed_eop = -1;
    std::vector<armgt::VideoOutFlipPayload> completed;
    armgt::MetalBackendConfig config{};
    config.create_window = false;
    config.window_width = kExtent;
    config.window_height = kExtent;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, programs.vertex}},
        armgt::MetalVerifiedShaderStage{
            {{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, programs.fragment}},
    });
    config.compile_graphics_programs.raster = armgt::CompileMetalRasterPrograms;
    config.publish_graphics_flip = [&](const armgt::MetalGraphicsPm4Flip& flip) {
        ARMGT_CHECK((flip.lock.address == label_address || flip.lock.address == label_address + 8) &&
                    flip.lock.value == 1);
        if (++irq_attempts == 1) {
            return false;
        }
        const auto index = (flip.lock.address - label_address) / sizeof(std::uint64_t);
        std::atomic_ref<std::uint64_t>{labels[index]}.store(1, std::memory_order_release);
        return true;
    };
    config.publish_flip_completed = [&](const armgt::VideoOutFlipPayload& flip) {
        ++completion_attempts;
        if (flip.is_eop && completion_attempts == 3) {
            return false;
        }
        if (flip.is_eop) {
            if (displayed_eop >= 0) {
                std::atomic_ref<std::uint64_t>{labels[displayed_eop]}.store(0, std::memory_order_release);
            }
            displayed_eop = flip.buffer_index;
        }
        completed.push_back(flip);
        return true;
    };
    armgt::DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    const std::uint64_t addresses[]{kScanoutAddress, kScanoutAddress + 0x1000};
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, addresses, 2, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    auto red_only_dcb = programs.dcb;
    const auto mask_register = std::ranges::find(red_only_dcb, 0x08eu);
    ARMGT_CHECK(mask_register != red_only_dcb.end() && mask_register[1] == 0xfu);
    mask_register[1] = 1u;
    const auto submit = [&] {
        backend.SubmitGfx(red_only_dcb.data(), red_only_dcb.size(), nullptr, 0);
    };
    submit();
    submit();
    // A vertex-only polygon with disabled DB tests has no color export, even if the CB
    // export register still holds a previous draw's format. The earlier scanout stays valid.
    constexpr std::array vertex_only{
        0xc0047600u, 0x08u, 0u, 0u, 0u, 0u,
        0xc0016900u, 0x202u, 0xcc0010u,
        0xc0016900u, 0x200u, 0x7007c0u,
        0xc0016900u, 0x000u, 0x60u,
        0xc0017900u, 0x242u, 21u,
        0xc0012d00u, 4u, 2u,
    };
    backend.SubmitGfx(vertex_only.data(), vertex_only.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 1);

    submit();
    constexpr std::array unsupported{
        0xc0016900u, 0x2d5u, 1u,      // Enable an unsupported shader stage.
        0xc0012d00u, 3u, 2u,          // DRAW_INDEX_AUTO.
    };
    backend.SubmitGfx(unsupported.data(), unsupported.size(), nullptr, 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 1, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 1);

    constexpr std::array reset_stages{0xc0016900u, 0x2d5u, 0u};
    backend.SubmitGfx(reset_stages.data(), reset_stages.size(), nullptr, 0);
    submit();
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 1, 2, false));
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 3, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 1);
    submit();
    constexpr std::array masked{
        0xc0016900u, 0x08eu, 0u,      // Disable color writes.
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(masked.data(), masked.size(), nullptr, 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 4, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 1);
    submit();
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 5, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 2);
    ARMGT_CHECK(backend.PollCompletions() && completed.size() == 2);

    std::array<std::uint32_t, 64> marker{
        0xc0033700u, 0x500u, static_cast<std::uint32_t>(label_address),
        static_cast<std::uint32_t>(label_address >> 32), 1u, 0xc0391000u, 0x68750776u,
    };
    submit();
    backend.SubmitGfx(marker.data(), marker.size(), nullptr, 0);
    auto second_dcb = red_only_dcb;
    const auto color_packet = std::ranges::find(second_dcb, 0xc0066900u);
    ARMGT_CHECK(color_packet != second_dcb.end() && color_packet[1] == 0x318u);
    color_packet[2] = static_cast<std::uint32_t>(addresses[1] >> 8);
    auto second_marker = marker;
    second_marker[2] += sizeof(std::uint64_t);
    backend.SubmitGfx(second_dcb.data(), second_dcb.size(), nullptr, 0);
    backend.SubmitGfx(second_marker.data(), second_marker.size(), nullptr, 0);

    std::vector<std::uint32_t> waiting{
        0xc0053c00u, 0x13u, marker[2], marker[3], 0u, 0xffffffffu, 10u,
    };
    waiting.insert(waiting.end(), red_only_dcb.begin(), red_only_dcb.end());
    const auto decoded_before_wait = backend.GetTelemetry().graphics_draws_decoded;
    backend.SubmitGfx(waiting.data(), waiting.size(), nullptr, 0);
    std::ranges::fill(waiting, 0xffffffffu);
    constexpr std::array next_draw{0xc0012d00u, 3u, 2u};
    backend.SubmitGfx(next_draw.data(), next_draw.size(), nullptr, 0);
    ARMGT_CHECK(labels[0] == 0 && backend.GetTelemetry().graphics_draws_decoded == decoded_before_wait);
    ARMGT_CHECK(irq_attempts == 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 6, true));
    const auto poll_until = [&](const auto& ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!ready() && std::chrono::steady_clock::now() < deadline) {
            backend.PollCompletions();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ARMGT_CHECK(ready());
    };
    const auto poll_irq = [&](std::size_t attempts) {
        poll_until([&] {
            ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == decoded_before_wait);
            return irq_attempts >= attempts;
        });
        ARMGT_CHECK(irq_attempts == attempts);
    };
    poll_irq(2);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 1, 6, true));
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 6, true));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 2);
    ARMGT_CHECK(completion_attempts == 2 && completed.size() == 2);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 6, true));
    poll_until([&] { return completion_attempts >= 3; });
    ARMGT_CHECK(completion_attempts == 3 && completed.size() == 2 && irq_attempts == 2);
    poll_until([&] { return completed.size() >= 3; });
    ARMGT_CHECK(completion_attempts == 4 && completed.size() == 3);
    ARMGT_CHECK(completed.back().buffer_index == 0 && completed.back().is_eop == 1 &&
                completed.back().flip_arg == 6);
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 3);
    ARMGT_CHECK(labels[0] == 1 && backend.GetTelemetry().graphics_draws_decoded == decoded_before_wait);
    poll_irq(3);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 1, 7, true));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 3);
    ARMGT_CHECK(completion_attempts == 4 && completed.size() == 3);
    poll_until([&] { return completed.size() >= 4; });
    ARMGT_CHECK(completion_attempts == 5 && completed.size() == 4);
    ARMGT_CHECK(completed.back().buffer_index == 1 && completed.back().is_eop == 1 &&
                completed.back().flip_arg == 7);
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 4);
    ARMGT_CHECK(labels[0] == 0 && backend.GetTelemetry().graphics_draws_decoded == decoded_before_wait + 2);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 8, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 5);
    ARMGT_CHECK(backend.PollCompletions() && completed.size() == 5);

    // Live REWIND publication barrier: deferred while bit 31 is 0, refreshes tail once published.
    constexpr auto rewind_dcb_addr = kGuestBase + 0x2000;
    std::vector<std::uint32_t> rewind_dcb{0xc0005900u, 0u};
    rewind_dcb.resize(2 + red_only_dcb.size(), 0xffffffffu);
    ARMGT_CHECK(memory.WriteDirect(rewind_dcb_addr, rewind_dcb.data(),
                                   rewind_dcb.size() * sizeof(std::uint32_t)));
    auto* live_rewind = reinterpret_cast<std::uint32_t*>(
        memory.Translate(rewind_dcb_addr, rewind_dcb.size() * sizeof(std::uint32_t)));
    ARMGT_CHECK(live_rewind);
    const auto decoded_before_rewind = backend.GetTelemetry().graphics_draws_decoded;
    backend.SubmitGfx(live_rewind, static_cast<std::uint32_t>(rewind_dcb.size()), nullptr, 0,
                      rewind_dcb_addr);
    ARMGT_CHECK(!backend.PollCompletions());
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == decoded_before_rewind);
    std::ranges::copy(red_only_dcb, live_rewind + 2);
    std::atomic_ref<std::uint32_t>{live_rewind[1]}.store(0x80000000u, std::memory_order_release);
    ARMGT_CHECK(backend.PollCompletions());
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == decoded_before_rewind + 1);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 9, false));
    ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 6);
    ARMGT_CHECK(backend.PollCompletions() && completed.size() == 6);

    // A rejected frame still answers its own one-shot guest callback, as a dropped frame with
    // no new pixels, so a later IRQ can never satisfy it and the guest's frame loop keeps going
    // (the old latch stopped every later flip and hung the game).
    backend.SubmitGfx(masked.data(), masked.size(), nullptr, 0);
    backend.SubmitGfx(marker.data(), marker.size(), nullptr, 0);
    submit();
    backend.SubmitGfx(marker.data(), marker.size(), nullptr, 0);
    poll_until([&] { return irq_attempts >= 4; });
    // The second flip on buffer 0 waits until the guest consumes the dropped one.
    backend.PollCompletions();
    ARMGT_CHECK(irq_attempts == 4);

    CheckCapturedPixels(backend, {64, 0, 0, 255});
}

std::optional<armgt::MetalVerifiedComputeProgram> CompileColdComputeProgram(
    const armgt::GuestMemoryMap& memory, const armgt::MetalGuestComputeDispatch& dispatch,
    std::string& error, const armgt::MetalShaderInputReader& read) {
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    return armgt::CompileMetalComputeProgram(memory, dispatch, error, read);
}

void CheckAceWorkSlice(armgt::GuestMemoryMap& memory) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x3000;
    constexpr auto gate = kGuestBase + 0x3100;
    constexpr auto tail = gate + 4;
    constexpr auto gfx_sample = gate + 8;
    constexpr auto ace_sample = gate + 12;
    constexpr auto stored = gate + 16;
    constexpr auto ring = kGuestBase + 0x3400;
    constexpr auto peer_ring = kGuestBase + 0x3800;
    constexpr std::array initial{0u, 17u, 0u, 0u, 0u};
    ARMGT_CHECK(memory.WriteDirect(gate, initial.data(), sizeof(initial)));
    constexpr std::array store{0x7e000281u, 0xe0700000u, 0x80000000u, 0xbf810000u};
    WriteGuestGcn(memory, shader, store);
    MetalBackendConfig config{.create_window = false};
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.compile_compute_program = CompileColdComputeProgram;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, ring, gate + 20, 128);
    backend.MapComputeQueue(1, 1, peer_ring, gate + 24, 128);
    constexpr std::array graphics{
        0xc0053c00u, 0x13u, std::uint32_t(gate), std::uint32_t(gate >> 32), 1u, ~0u, 10u,
        0xc0055000u, 0u, std::uint32_t(tail), std::uint32_t(tail >> 32),
        std::uint32_t(gfx_sample), std::uint32_t(gfx_sample >> 32), 4u,
    };
    backend.SubmitGfx(graphics.data(), graphics.size(), nullptr, 0);
    constexpr std::array compute{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0047602u, 0x240u, std::uint32_t(stored), std::uint32_t(stored >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0055002u, 2u << 29, 23u, 0u, std::uint32_t(tail), std::uint32_t(tail >> 32), 4u,
    };
    ARMGT_CHECK(memory.WriteDirect(ring, compute.data(), sizeof(compute)));
    backend.DingDong(1, compute.size());
    std::uint32_t read_offset = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(gate + 20, &read_offset, sizeof(read_offset)) && read_offset == compute.size());
    const std::array<std::uint32_t, compute.size()> reclaimed{};
    ARMGT_CHECK(memory.WriteDirect(ring, reclaimed.data(), sizeof(reclaimed)));
    const std::uint32_t open = 1;
    ARMGT_CHECK(memory.WriteDirect(gate, &open, sizeof(open)));
    constexpr std::array peer{
        0xc0055002u, 0u, std::uint32_t(tail), std::uint32_t(tail >> 32),
        std::uint32_t(ace_sample), std::uint32_t(ace_sample >> 32), 4u,
    };
    ARMGT_CHECK(memory.WriteDirect(peer_ring, peer.data(), sizeof(peer)));
    backend.DingDong(2, peer.size());
    backend.SynchronizeGuestMemory();
    std::array<std::uint32_t, 5> result{};
    ARMGT_CHECK(memory.ReadNonFaulting(gate, result.data(), sizeof(result)));
    ARMGT_CHECK(result[1] == 23 && result[4] == 1);
    ARMGT_CHECK(result[2] == 17 && result[3] == 17);
}

enum class GraphicsBudgetWake { Poll, Ace, Graphics, Doorbell };

void CheckDeferredGraphicsBudget(GraphicsBudgetWake wake) {
    using namespace armgt;
    GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    constexpr auto wait_address = kGuestBase + 0x600;
    constexpr auto fence_address = wait_address + 8;
    constexpr std::uint32_t zero = 0;
    constexpr std::uint32_t ready = 1;
    ARMGT_CHECK(memory.WriteDirect(wait_address, &zero, sizeof(zero)));
    ARMGT_CHECK(memory.WriteDirect(fence_address, &zero, sizeof(zero)));

    MetalBackendConfig config{.window_width = kExtent, .window_height = kExtent, .create_window = false};
    config.defer_private_ace_releases = wake != GraphicsBudgetWake::Poll;
    const bool doorbell = wake == GraphicsBudgetWake::Doorbell;
    if (doorbell) config.compute_doorbell_pending = [] { return true; };
    config.compile_graphics_programs.raster = [](const auto& memory, const auto& draw, auto& error) {
        std::this_thread::sleep_for(std::chrono::milliseconds(12));
        return CompileMetalRasterPrograms(memory, draw, error);
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                kExtent, 0x80000000u, 1) == 0);
    std::vector<std::uint32_t> commands{
        0xc0053c00u, 0x13u, std::uint32_t(wait_address), std::uint32_t(wait_address >> 32),
        ready, 0xffffffffu, 10u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu,
    };
    commands.insert(commands.end(), programs.dcb.begin(), programs.dcb.end());
    constexpr std::size_t draw_count = 24;
    const auto packet = std::ranges::find(programs.dcb, 0xc0033500u);
    ARMGT_CHECK(packet == programs.dcb.end() - 5);
    for (std::size_t i = 1; i < draw_count; ++i) {
        commands.insert(commands.end(), packet, programs.dcb.end());
    }
    commands.insert(commands.end(), {
        0xc0044700u, 0x528u, std::uint32_t(fence_address),
        std::uint32_t(fence_address >> 32) | 0x20000000u, ready, 0u,
    });
    backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == 0);
    if (wake == GraphicsBudgetWake::Ace) backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    ARMGT_CHECK(memory.WriteDirect(wait_address, &ready, sizeof(ready)));
    if (wake == GraphicsBudgetWake::Ace) {
        constexpr std::array nop{0xc0001002u, 0u};
        backend.SubmitAsc(1, nop.data(), nop.size());
        std::uint32_t read_offset = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(kGuestBase + 0x700, &read_offset, sizeof(read_offset)) &&
                    read_offset == nop.size());
    } else if (wake == GraphicsBudgetWake::Graphics) {
        constexpr std::array nop{0xc0001000u, 0u};
        const auto mode = backend.PrepareGraphicsIngress({}, true);
        ARMGT_CHECK(mode == GraphicsSubmissionMode::TimeSliced);
        backend.SubmitGfx(nop.data(), nop.size(), nullptr, 0, 0, mode);
    } else if (doorbell) {
        backend.PollCompletions();
    } else {
        ARMGT_CHECK(backend.PollCompletions());
    }
    if (doorbell) {
        ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == 0);
        // Even a continuously asserted hint must allow eventual GFX progress.
        for (int i = 0; i < 16 && !backend.GetTelemetry().graphics_draws_decoded; ++i) {
            backend.PollCompletions();
        }
    }
    const auto processed = backend.GetTelemetry().graphics_draws_decoded;
    ARMGT_CHECK(processed > 0 && processed < draw_count);
    std::uint32_t fence = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(fence_address, &fence, sizeof(fence)) && fence == 0);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence_address, &fence, sizeof(fence)));
        if (!fence) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (!fence && std::chrono::steady_clock::now() < deadline);
    ARMGT_CHECK(fence == ready && backend.GetTelemetry().graphics_draws_decoded == draw_count);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    CheckCapturedPixels(backend, {64, 0, 191, 255});
}

void CheckQueuedNonEopFlips(armgt::GuestMemoryMap& memory, const PreparedPrograms& programs) {
    using namespace armgt;
    constexpr auto wait_address = kGuestBase + 0x500;
    constexpr auto graphics_fence = wait_address + 8;
    constexpr std::uint64_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(wait_address, &zero, sizeof(zero)));
    ARMGT_CHECK(memory.WriteDirect(graphics_fence, &zero, sizeof(zero)));

    DirectMetalBackend backend;
    MetalBackendConfig config{};
    config.create_window = false;
    config.window_width = kExtent;
    config.window_height = kExtent;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, programs.vertex}},
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, programs.fragment}},
    });
    std::vector<std::pair<std::int64_t, Status>> completions;
    bool reverse_ready = false;
    std::size_t blocked_publications = 0;
    config.publish_queued_flip_result = [&](const VideoOutFlipPayload& flip, Status status) {
        ARMGT_CHECK(!flip.is_eop);
        if (!reverse_ready) {
            ARMGT_CHECK(flip.flip_arg == 1 && status == Status::Ok);
            ++blocked_publications;
            return false;
        }
        if (status == Status::Ok) {
            std::uint32_t prior_fence = 0;
            ARMGT_CHECK(memory.ReadNonFaulting(graphics_fence, &prior_fence, sizeof(prior_fence)) &&
                        prior_fence == 23);
            const bool red = flip.buffer_index == 0;
            CheckCapturedPixels(backend, red ? Pixel{64, 0, 0, 255} : Pixel{0, 0, 191, 255});
        }
        completions.emplace_back(flip.flip_arg, status);
        return true;
    };
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto handle = backend.VideoOutOpen();
    const std::uint64_t scanout[]{kScanoutAddress, kScanoutAddress + 0x1000};
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, scanout, 2, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x600, 128);
    auto red = programs.dcb;
    const auto masks = std::ranges::find(red, 0x08eu);
    ARMGT_CHECK(masks != red.end() && masks[1] == 0xfu);
    masks[1] = 1u;
    auto blue = red;
    blue[std::distance(red.begin(), masks) + 1] = 4u;
    const auto color = std::ranges::find(blue, 0xc0066900u);
    ARMGT_CHECK(color != blue.end() && color[1] == 0x318u);
    color[2] = static_cast<std::uint32_t>(scanout[1] >> 8);

    std::vector<std::uint32_t> blocked{
        0xc0053c00u, 0x13u, std::uint32_t(wait_address), std::uint32_t(wait_address >> 32),
        1u, 0xffffffffu, 10u,
    };
    blocked.insert(blocked.end(), red.begin(), red.end());
    const std::array release_graphics{
        0xc0044700u, 0x528u, std::uint32_t(graphics_fence),
        std::uint32_t(graphics_fence >> 32) | 0x20000000u, 23u, 0u,
    };
    blocked.insert(blocked.end(), release_graphics.begin(), release_graphics.end());
    backend.SubmitGfx(blocked.data(), blocked.size(), nullptr, 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 1, false));
    const auto submit_flip = [&](int index, std::int64_t arg) {
        return backend.QueueVideoOutFlip({std::uint32_t(handle), index, arg, 0});
    };
    ARMGT_CHECK(submit_flip(0, 1) == Status::Ok);
    constexpr auto blue_ib = kGuestBase + 0xa00;
    ARMGT_CHECK(memory.WriteDirect(blue_ib, blue.data(), blue.size() * sizeof(std::uint32_t)));
    const std::array indirect{0xc0023f00u, std::uint32_t(blue_ib), std::uint32_t(blue_ib >> 32),
                              std::uint32_t(blue.size())};
    backend.SubmitGfx(indirect.data(), indirect.size(), nullptr, 0);
    const auto broken_ib = 0xffffffffu;
    ARMGT_CHECK(memory.WriteDirect(blue_ib, &broken_ib, sizeof(broken_ib)));
    ARMGT_CHECK(submit_flip(1, 2) == Status::Ok);
    ARMGT_CHECK(submit_flip(15, 3) == Status::InvalidArg);
    backend.SubmitGfx(red.data(), red.size(), nullptr, 0);
    ARMGT_CHECK(submit_flip(1, 4) == Status::Ok);
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == 0 && completions.empty());

    constexpr std::array release_compute{
        0xc0054902u, 0x3862fu, 0x40000000u, std::uint32_t(wait_address),
        std::uint32_t(wait_address >> 32), 1u, 0u,
    };
    backend.SubmitAsc(1, release_compute.data(), release_compute.size());
    const auto poll_until = [&](auto ready) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ready() && std::chrono::steady_clock::now() < deadline) {
            backend.PollCompletions();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ARMGT_CHECK(ready());
    };
    poll_until([&] { return blocked_publications > 0; });
    ARMGT_CHECK(completions.empty() && backend.GetTelemetry().graphics_scanouts_completed == 1);
    CheckCapturedPixels(backend, {64, 0, 0, 255});

    reverse_ready = true;
    poll_until([&] { return completions.size() == 4; });
    const std::vector<std::pair<std::int64_t, Status>> expected{
        {1, Status::Ok}, {2, Status::Ok}, {3, Status::InvalidArg}, {4, Status::Ok},
    };
    ARMGT_CHECK(completions == expected && backend.GetTelemetry().graphics_scanouts_completed == 2);
    const auto frames = backend.GetTelemetry().frames_presented;
    const auto finish_flip = [&](int index, std::int64_t arg, Status result, std::uint64_t new_frames) {
        const auto previous = completions.size();
        ARMGT_CHECK(submit_flip(index, arg) == Status::Ok);
        poll_until([&] { return completions.size() == previous + 1; });
        ARMGT_CHECK(completions.back().first == arg && completions.back().second == result);
        ARMGT_CHECK(backend.GetTelemetry().graphics_scanouts_completed == 2 + new_frames);
        ARMGT_CHECK(backend.GetTelemetry().frames_presented == frames + new_frames);
    };
    finish_flip(0, 5, Status::Ok, 1);

    // Disable implicit depth testing so the second draw can cover the same pixels.
    const auto draw = std::ranges::find(blue, 0xc0033500u);
    ARMGT_CHECK(draw != blue.end());
    blue.insert(draw, {0xc0016900u, 0x200u, 0u});
    // Submit both producers before either flip. The first completion consumes the pending frame.
    backend.SubmitGfx(red.data(), red.size(), nullptr, 0);
    backend.SubmitGfx(blue.data(), blue.size(), nullptr, 0);
    finish_flip(0, 6, Status::Ok, 2);
    finish_flip(1, 7, Status::Ok, 3);
    finish_flip(0, 8, Status::Ok, 3);
    finish_flip(1, 9, Status::Ok, 3);

    ARMGT_CHECK(memory.WriteDirect(scanout[1], &zero, sizeof(zero)));
    backend.NotifyGuestWrite(scanout[1], sizeof(zero));
    finish_flip(1, 10, Status::Unsupported, 3);

    const auto replacement = scanout[1] + 0x1000;
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &replacement, 1, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, scanout, 1, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    finish_flip(0, 11, Status::Unsupported, 3);
    backend.SubmitGfx(red.data(), red.size(), nullptr, 0);
    finish_flip(0, 12, Status::Ok, 4);

    constexpr std::array unsupported{
        0xc0016900u, 0x2d5u, 1u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(unsupported.data(), unsupported.size(), nullptr, 0);
    finish_flip(0, 13, Status::Unsupported, 4);
    finish_flip(0, 14, Status::Unsupported, 4);
}

void CheckComputedScanout(const PreparedPrograms& programs) {
    using namespace armgt;
    constexpr auto writer = kGuestBase + 0x100;
    constexpr auto reader = kGuestBase + 0x200;
    constexpr auto scanout = kGuestBase + kPs4PageSize;
    constexpr auto scanout_bytes = 128u * 64u * 4u;
    constexpr auto offscreen = scanout + scanout_bytes;
    constexpr auto sampled_pixel = kGuestBase + 0x500;
    constexpr auto blue = 0xc00003ffu;
    constexpr std::array fill_gcn{
        0x8f048604u, 0x4a000004u,             // v0 = workgroup.x * 64 + lane
        0x7e0202ffu, blue,
        0xe0102000u, 0x80000100u,             // buffer_store_format_x v1, v0, s[0:3] idxen
        0xbf810000u,
    };
    constexpr std::array read_gcn{
        0xe03000c0u, 0x80000000u,             // buffer_load_dword at byte offset 192
        0xbf8c0f70u,
        0xe0700000u, 0x80010000u,
        0xbf810000u,
    };
    char path[] = "/tmp/armgt-compute-scanout.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    constexpr auto mapped = offscreen - kGuestBase + kPs4PageSize;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped + 2 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped, 0, 3, path, false) == Status::Ok);
    constexpr std::uint64_t sparse = 0xa900000000ull;
    ARMGT_CHECK(memory.MapRegion(1, sparse, kPs4PageSize, mapped, 3, path, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(2, sparse + 2 * kPs4PageSize, kPs4PageSize, mapped + kPs4PageSize, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr auto vertex = kGuestBase;
    constexpr auto fragment = kGuestBase + 0x300;
    WriteGuestGcn(memory, vertex, kVertexGcn);
    WriteGuestGcn(memory, fragment, kFragmentGcn);
    WriteGuestGcn(memory, writer, fill_gcn);
    WriteGuestGcn(memory, reader, read_gcn);
    MetalBackendConfig config{};
    config.create_window = false;
    config.window_width = kExtent;
    config.window_height = kExtent;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, programs.vertex}},
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, programs.fragment}},
    });
    std::vector<std::pair<std::int64_t, Status>> results;
    config.publish_queued_flip_result = [&](const auto& flip, auto status) {
        results.emplace_back(flip.flip_arg, status);
        return true;
    };
    const auto fill_commands = [&](std::uint32_t groups, std::uint64_t address, std::uint32_t extent) {
        return std::array{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
            0xc0027602u, 0x212u, 0u, (4u << 1) | (1u << 7),
            0xc0037602u, 0x207u, 64u, 1u, 1u, 0xc0047602u, 0x240u,
            std::uint32_t(address), std::uint32_t(address >> 32) | (4u << 16), extent / 4u, 0x18024004u,
            0xc0031502u, groups, 1u, 1u, 1u,
        };
    };
    {
        auto async_config = config;
        async_config.async_compute_execution = true;
        DirectMetalBackend writer_backend;
        ARMGT_CHECK(writer_backend.Initialize(async_config, &memory));
        // One workgroup writes the first 64 words. The CPU owns the adjacent
        // word, even though both lie inside the same writable buffer descriptor.
        constexpr auto destination = sparse;
        constexpr std::uint32_t cpu_value = 0xa54b127eu;
        const auto commands = fill_commands(1, destination, kPs4PageSize);
        writer_backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        ARMGT_CHECK(writer_backend.GetTelemetry().compute_dispatches_encoded <= 1);
        ARMGT_CHECK(memory.WriteDirect(destination + 256, &cpu_value, sizeof(cpu_value)));
        writer_backend.SynchronizeGuestMemory();
        ARMGT_CHECK(writer_backend.GetTelemetry().compute_dispatches_encoded == 1);
        std::array<std::uint32_t, 2> boundary{};
        ARMGT_CHECK(memory.ReadNonFaulting(destination + 252, boundary.data(), sizeof(boundary)));
        ARMGT_CHECK(boundary[0] == blue && boundary[1] == cpu_value);
    }
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &scanout, 1, kExtent, kExtent, kExtent,
                                                0x88000000u, 0) == 0);
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x600, 128);

    const auto fill = [&](std::uint32_t groups, std::uint64_t address = scanout, std::uint32_t extent = scanout_bytes) {
        const auto commands = fill_commands(groups, address, extent);
        backend.SubmitAsc(1, commands.data(), commands.size());
    };
    const auto flip = [&](std::int64_t arg, Status expected) {
        ARMGT_CHECK(backend.QueueVideoOutFlip({std::uint32_t(handle), 0, arg, 0u}) == Status::Ok);
        ARMGT_CHECK(backend.PollCompletions());
        ARMGT_CHECK((results.back() == std::pair{arg, expected}));
    };
    fill(1);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    flip(1, Status::Unsupported);

    fill(scanout_bytes / (64u * 4u));
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 2);
    constexpr std::array draw{
        0xc0047600u, 0x48u, std::uint32_t(vertex >> 8), std::uint32_t(vertex >> 40), 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(fragment >> 8), std::uint32_t(fragment >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x1c5u, 1u,
        0xc0026900u, 0x08eu, 1u, 1u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0016900u, 0x200u, 0u,
        0xc0066900u, 0x318u, std::uint32_t(offscreen >> 8), 3u, 15u, 0u, 0x710u, 13u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(offscreen, 4096));
    flip(2, Status::Ok);
    CheckCapturedPixels(backend, {0, 0, 255, 255}, {0, 0, 255, 255});
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(offscreen, 4096));

    constexpr std::array sample{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(offscreen), std::uint32_t(offscreen >> 32), 4096u, 0u,
        std::uint32_t(sampled_pixel), std::uint32_t(sampled_pixel >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    backend.SubmitAsc(1, sample.data(), sample.size());
    std::uint32_t sampled = 0;
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 3);
    ARMGT_CHECK(memory.ReadNonFaulting(sampled_pixel, &sampled, sizeof(sampled)) && sampled == 0x3e800000u);

    fill(1);
    flip(3, Status::Unsupported);
    fill(scanout_bytes / (64u * 4u));
    constexpr std::uint32_t invalid_pm4 = 0;
    backend.SubmitGfx(&invalid_pm4, 1, nullptr, 0);
    flip(4, Status::Unsupported);
    flip(5, Status::Unsupported);
    ARMGT_CHECK(results.size() == 5 && backend.GetTelemetry().frames_presented == 1);

    // The race-load fill spans resident and unmapped pages, and stops inside the last resident page.
    constexpr auto last_page = sparse + 2 * kPs4PageSize;
    constexpr std::uint32_t marker = 0x11223344;
    ARMGT_CHECK(memory.WriteDirect(last_page + 256, &marker, sizeof(marker)));
    const auto before = backend.GetTelemetry().compute_dispatches_encoded;
    fill(2 * kPs4PageSize / 256 + 1, sparse, 4 * kPs4PageSize);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before + 1);
    for (auto address : {sparse, sparse + kPs4PageSize - 4, last_page, last_page + 252}) {
        ARMGT_CHECK(memory.ReadNonFaulting(address, &sampled, sizeof(sampled)) && sampled == blue);
    }
    ARMGT_CHECK(memory.ReadNonFaulting(last_page + 256, &sampled, sizeof(sampled)) && sampled == marker);
    ARMGT_CHECK(!memory.IsValidMapping(sparse + kPs4PageSize, 4));
}

enum class D16Consumer { DepthAttachment, ComputeCompare, PixelCompare };

void CheckDirectD16Sample(armgt::DirectMetalBackend& metal, armgt::GuestMemoryMap& memory,
                          D16Consumer consumer, std::uint64_t depth, bool sparse) {
    using namespace armgt;
    constexpr auto compare = kGuestBase + 0xa00;
    constexpr auto result = kGuestBase + 0x400;
    // The writer set (1, 2) to 0.5. At that exact texel, 0.25 must pass and 0.75
    // must fail. A cleared sample fails both and stale CPU data passes both.
    int handle = -1;
    if (consumer == D16Consumer::PixelCompare) {
        handle = metal.VideoOutOpen();
        ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                                  kExtent, 0x80000000u, 1) == 0);
    }
    const auto sample = [&](std::uint64_t code, float ref, float u, bool expected) {
        std::vector<std::uint32_t> shader{
            0x7e0002ffu, std::bit_cast<std::uint32_t>(ref),
            0x7e0202ffu, std::bit_cast<std::uint32_t>(u),
            0x7e0402ffu, std::bit_cast<std::uint32_t>(2.5f / 256),
            0xf0bc0100u, 0x00400400u, // image_sample_c_lz v4, v[0:2], s[0:7], s[8:11]
            0xbf8c0f70u,
        };
        std::vector<std::uint32_t> commands;
        if (consumer == D16Consumer::ComputeCompare) {
            shader.insert(shader.end(), {0xe0700000u, 0x80030400u, 0xbf810000u});
            commands = {
                0xc0027602u, 0x20cu, std::uint32_t(code >> 8), std::uint32_t(code >> 40),
                0xc0027602u, 0x212u, 0u, 16u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
                0xc0107602u, 0x240u,
            };
        } else {
            shader.insert(shader.begin(), {0xbeeb03ffu, 0u});
            shader.insert(shader.end(), {0x7e060280u, 0x7e0a02f2u, 0xf800180fu, 0x05030304u, 0xbf810000u});
            commands = {
                0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
                0xc0107600u, 0x08u, std::uint32_t(code >> 8), std::uint32_t(code >> 40), 0u, 12u << 1,
            };
        }
        WriteGuestGcn(memory, code, shader);
        commands.insert(commands.end(), {
            std::uint32_t(depth >> 8), 0x00200000u, 511u | (255u << 14), 0x90600924u,
            511u << 13, 0u, 0u, 0u, 0x3036u, 0xfff000u, 0x02500000u, 0x80000000u,
        });
        if (consumer == D16Consumer::ComputeCompare) {
            commands.insert(commands.end(), {
                std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u, 0xc0031502u, 1u, 1u, 1u, 1u,
            });
            float actual = -1.0f;
            ARMGT_CHECK(memory.WriteDirect(result, &actual, sizeof(actual)));
            const auto prior = metal.GetTelemetry().compute_dispatches_encoded;
            metal.SubmitAsc(1, commands.data(), commands.size());
            metal.SynchronizeGuestMemory();
            ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == prior + 1);
            ARMGT_CHECK(memory.ReadNonFaulting(result, &actual, sizeof(actual)));
            ARMGT_CHECK(actual == float(expected));
        } else {
            commands.insert(commands.end(), {
                0xc0017900u, 0x242u, 4u,
                0xc0016900u, 0x1c5u, 9u,
                0xc0016900u, 0x08eu, 0xfu,
                0xc0066900u, 0x318u, std::uint32_t(kScanoutAddress >> 8), 3u, 15u, 0u, 0x828u, 8u,
                0xc0016900u, 0x200u, 0u,
                0xc0016900u, 0x202u, 0x00cc0010u,
                0xc0012d00u, 3u, 2u,
            });
            metal.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
            ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
            ARMGT_CHECK(metal.VideoOutSubmitFlip(handle, 0, 1, false));
            CheckCapturedPixels(metal, {std::uint8_t(expected ? 255 : 0), 0, 0, 255});
        }
    };
    sample(compare, 0.25f, 1.5f / 512, true);
    sample(compare + 0x100, 0.75f, 1.5f / 512, false);
    sample(compare + 0x200, 0.75f, 2.5f / 512, true);
    if (sparse) {
        metal.SynchronizeGuestMemory();
        std::vector<std::uint16_t> zeros(65536 / sizeof(std::uint16_t), 0);
        ARMGT_CHECK(memory.WriteDirect(depth, zeros.data(), 65536));
        metal.NotifyGuestWrite(depth, 65536);
        sample(compare, 0.25f, 1.5f / 512, false);
        // The second tile remains mapped. Updating the first cannot clear the second.
        sample(compare + 0x300, 0.75f, 257.5f / 512, true);
    }
}

void CheckComputeDepthTransfer(const PreparedPrograms& raster, bool async_compute,
                               D16Consumer consumer = D16Consumer::DepthAttachment, bool sparse = false) {
    using namespace armgt;
    constexpr auto writer = kGuestBase + 0x100;
    constexpr auto fence = kGuestBase + 0x200;
    constexpr auto reader = kGuestBase + 0x300;
    constexpr auto result = kGuestBase + 0x400;
    constexpr auto writer2 = kGuestBase + 0x500;
    constexpr auto depth = kGuestBase + 65536;
    constexpr auto pixels = 512u * 256u;
    constexpr auto bytes = pixels * sizeof(std::uint16_t);
    constexpr auto mapped = depth + bytes - kGuestBase;
    char file[] = "/tmp/armgt-compute-to-depth.XXXXXX";
    const int fd = mkstemp(file);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    const auto resident = sparse ? bytes / 2 : bytes;
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, depth - kGuestBase + resident, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(file) == 0);
    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    // Write 0.5 at (1, 2), outside the triangle. Leave the other texels
    // at 1.0 so the draw also has to preserve the original guest backing.
    constexpr std::array store{
        0x7e000281u, 0x7e020282u, 0x7e0402ffu, std::bit_cast<std::uint32_t>(0.5f),
        0xf0201100u, 0x00000200u, 0xbf810000u,
    };
    WriteGuestGcn(memory, writer, store);
    auto store2 = store;
    store2[0] = 0x7e000282u;
    store2[3] = std::bit_cast<std::uint32_t>(0.75f);
    WriteGuestGcn(memory, writer2, store2);
    constexpr std::array load{
        0x7e000281u, 0x7e020282u,
        0xf0001100u, 0x00000200u, 0xbf8c0f70u, // image_load v2, v[0:1], s[0:7]
        0xe0700000u, 0x80020200u, 0xbf810000u,
    };
    WriteGuestGcn(memory, reader, load);
    std::vector<std::uint16_t> values(pixels, 0xffffu);
    ARMGT_CHECK(memory.WriteDirect(depth, values.data(), resident));
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = async_compute;
    if (consumer == D16Consumer::PixelCompare) {
        config.window_width = config.window_height = kExtent;
        config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    }
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));
    metal.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    constexpr std::array dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(depth >> 8), 0x00200000u,
        511u | (255u << 14), 0x90600924u, 511u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    metal.SubmitAsc(1, dispatch.data(), dispatch.size());
    // Partially resident writes return their resident tiles to guest memory
    // at the end of the batch. Fully resident writers stay GPU-owned.
    if (sparse && async_compute) metal.SynchronizeGuestMemory();
    if (metal.GetTelemetry().compute_dispatches_encoded != 1) {
        std::fprintf(stderr, "D16 producer failed (async=%d sparse=%d) %s\n",
                     async_compute, sparse, metal.LastError().c_str());
    }
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 1);
    if (consumer != D16Consumer::DepthAttachment) {
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes) == (async_compute && !sparse));
        CheckDirectD16Sample(metal, memory, consumer, depth, sparse);
        return;
    }
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes) == async_compute);
    constexpr std::array draw{
        0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x08eu, 0u,
        0xc0086900u, 0x10u, 0x80604001u, 0x20604000u, std::uint32_t(depth >> 8), 0u,
        std::uint32_t(depth >> 8), 0u, 63u | (31u << 11), 2047u,
        0xc0016900u, 0x000u, 0u,
        0xc0016900u, 0x200u, 0x96u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    metal.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes));
    if (async_compute) {
        // Change just (2, 2) through R16, then reuse the same pages as Z.
        // The intermediate depth and compute passes must stay on the GPU.
        auto edit = dispatch;
        edit[2] = std::uint32_t(writer2 >> 8);
        metal.SubmitAsc(1, edit.data(), edit.size());
        ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 2);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes));
        metal.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes));
        bool gpu_owned = false;
        ARMGT_CHECK(memory.ReadNonFaulting(depth, values.data(), bytes, &gpu_owned));
        ARMGT_CHECK(gpu_owned && std::ranges::all_of(values, [](auto v) { return v == 65535u; }));
    }
    constexpr std::array sample{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 12u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc00c7602u, 0x240u, std::uint32_t(depth >> 8), 0x00200000u,
        511u | (255u << 14), 0x90600924u, 511u << 13, 0u, 0u, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    metal.SubmitAsc(1, sample.data(), sample.size());
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == (async_compute ? 3 : 2));
    float sampled = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(result, &sampled, sizeof(sampled)));
    ARMGT_CHECK(std::abs(sampled - 32768.0f / 65535.0f) < 0.000001f);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, bytes));
    constexpr std::array read{
        0xc0055000u, 0u, std::uint32_t(depth), std::uint32_t(depth >> 32),
        std::uint32_t(fence + 16), std::uint32_t(fence >> 32), 4u,
    };
    metal.SubmitGfx(read.data(), read.size(), nullptr, 0);
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(depth, bytes));
    ARMGT_CHECK(memory.ReadNonFaulting(depth, values.data(), bytes));
    ARMGT_CHECK(std::ranges::count(values, 32768u) == 1);
    ARMGT_CHECK(std::ranges::count(values, 49151u) == (async_compute ? 1 : 0));
    ARMGT_CHECK(std::ranges::count(values, 16384u) > 0);
    ARMGT_CHECK(std::ranges::count(values, 65535u) > 0);
    ARMGT_CHECK(std::ranges::all_of(values, [](auto v) {
        return v == 65535u || v == 32768u || v == 16384u || v == 49151u;
    }));
}

void CheckComputeArrayMips(const PreparedPrograms& raster) {
    using namespace armgt;
    constexpr auto array = kGuestBase + kPs4PageSize;
    constexpr std::uint32_t layers = 12;
    constexpr std::uint32_t words = (64 * 64 + 32 * 32 + 16 * 16) * layers;
    constexpr std::uint32_t bytes = words * sizeof(std::uint32_t);
    constexpr auto result = array + 16 * kPs4PageSize;
    constexpr auto mapped = 33 * kPs4PageSize;
    char file[] = "/tmp/armgt-storage-mips.XXXXXX";
    const int fd = mkstemp(file);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(file) == 0);
    std::vector<std::uint32_t> seed(words);
    for (std::uint32_t i = 0; i < words; ++i) seed[i] = 0x40000000u + i;
    ARMGT_CHECK(memory.WriteDirect(array, seed.data(), bytes));
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = true;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));
    metal.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    // Each submission below has one GPU-only producer. Guest memory can
    // be synchronized while it is still running. Wait for its completion
    // before testing that the next dispatch can reuse its allocation.
    dispatch_semaphore_t finished = dispatch_semaphore_create(0);
    metal.SetCompletionWakeCallback([finished] { dispatch_semaphore_signal(finished); });
    auto expected = seed;
    std::uint32_t start = 0;
    for (std::uint32_t level = 0; level < 3; ++level) {
        const auto writer = kGuestBase + (level + 1) * 0x100;
        const auto slice = level + 1;
        const auto marker = 0xaa120000u + level;
        // image_store_mip v4, v[0:3], s[0:7] da. Only (1, 2, slice, level)
        // changes, so each new level must preserve all its other guest texels.
        const std::array store{
            0x7e000281u, 0x7e020282u, 0x7e040280u + slice, 0x7e060280u + level,
            0x7e0802ffu, marker, 0xf0245100u, 0x00000400u, 0xbf810000u,
        };
        WriteGuestGcn(memory, writer, store);
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
            0xc0027602u, 0x212u, 0u, 8u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0087602u, 0x240u, std::uint32_t(array >> 8), 0x10400000u,
            63u | (63u << 14), 0xd0d20facu, (63u << 13) | (layers - 1), (layers - 1) << 13, 0u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
        metal.SynchronizeGuestMemory();
        ARMGT_CHECK(dispatch_semaphore_wait(finished, dispatch_time(DISPATCH_TIME_NOW, 3 * NSEC_PER_SEC)) == 0);
        const auto area = (64u >> level) * (64u >> level);
        expected[start + slice * area + 9] = marker;
        start += area * layers;
        ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == level + 1);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array, start * sizeof(std::uint32_t)));
        ARMGT_CHECK(metal.GetTelemetry().compute_mips_merged == level);
        if (start < words) {
            ARMGT_CHECK(!memory.IsSubresourceGpuWritten(array + start * sizeof(std::uint32_t), 4));
        }
    }
    metal.SetCompletionWakeCallback({});
    std::vector<std::uint32_t> actual(words);
    ARMGT_CHECK(memory.ReadNonFaulting(array, actual.data(), bytes) && actual == seed);
    const std::array read{
        0xc0055000u, 0u, std::uint32_t(array), std::uint32_t(array >> 32),
        std::uint32_t(result), std::uint32_t(result >> 32), bytes,
    };
    metal.SubmitGfx(read.data(), read.size(), nullptr, 0);
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(memory.ReadNonFaulting(result, actual.data(), bytes) && actual == expected);
}

void CheckPartialTextureReadback(bool aliased = false, bool packed_float = false) {
    using namespace armgt;
    constexpr auto writer = kGuestBase + 0x400;
    constexpr auto page = kGuestBase + kPs4PageSize;
    constexpr auto array = page + kPs4PageSize - 1024;
    constexpr auto stride = kPs4PageSize;
    constexpr auto words = stride / sizeof(std::uint32_t);
    constexpr auto layers = 6u;
    constexpr auto bytes = stride * layers;
    constexpr auto result = page + kPs4PageSize + bytes;
    constexpr auto mapped = result + bytes - kGuestBase;
    char file[] = "/tmp/armgt-partial-array.XXXXXX";
    const int fd = mkstemp(file);
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(1, page, mapped - kPs4PageSize, kPs4PageSize, 3, file, false) == Status::Ok);
    if (aliased) {
        ARMGT_CHECK(memory.MapRegion(2, kGuestBase + mapped, kPs4PageSize, kPs4PageSize, 3,
                                     file, false) == Status::Ok);
    }
    ARMGT_CHECK(close(fd) == 0 && unlink(file) == 0);
    // Store 0.75 into the first texel of layer zero. Read the same
    // coordinates through a pixel shader with a 2D array descriptor.
    const std::array store{
        0x7e000280u, 0x7e020280u, 0x7e040280u, 0x7e0602ffu, std::bit_cast<std::uint32_t>(0.75f),
        0x7e0802f2u, 0x7e0a02f2u, packed_float ? 0xf0205700u : 0xf0205100u, 0x00000300u, 0xbf810000u,
    };
    constexpr std::array fetch{
        0xbeeb03ffu, 0u, 0x7e000280u, 0x7e020280u, 0x7e040280u,
        0xf0005100u, 0x00000300u, 0xbf8c0f70u,
        0x7e080280u, 0x7e0a02f2u, 0xf800180fu, 0x05040403u, 0xbf810000u,
    };
    const std::array descriptor{
        std::uint32_t(array >> 8), packed_float ? 0x1c700000u : 0x1c400000u,
        63u | (63u << 14), 0xd0d00facu,
        (63u << 13) | (layers - 1), (layers - 1) << 13, 0u, 0u,
    };
    WriteGuestGcn(memory, kFragmentAddress, fetch);
    const auto ps = std::ranges::find(draw, std::uint32_t(kFragmentAddress >> 8));
    ARMGT_CHECK(ps != draw.end());
    ps[3] = 8u << 1;
    std::vector<std::uint32_t> inputs{0xc0016900u, 0x000u, 0u, 0xc0016900u, 0x200u, 0u,
                                     0xc0016900u, 0x202u, 0x00cc0010u, 0xc0087600u, 0xcu};
    inputs.insert(inputs.end(), descriptor.begin(), descriptor.end());
    draw.insert(std::ranges::find(draw, 0xc0033500u), inputs.begin(), inputs.end());
    WriteGuestGcn(memory, writer, store);
    std::vector<std::uint32_t> expected(words * layers);
    for (std::size_t i = 0; i < expected.size(); ++i) expected[i] = static_cast<std::uint32_t>(i);
    ARMGT_CHECK(memory.WriteDirect(array, expected.data(), bytes));
    std::uint64_t seq = 0;
    bool protected_page = false;
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = true;
    config.window_width = config.window_height = kExtent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.protect_guest_memory = [&](auto address, auto size, auto permissions) {
        if (address <= page && address + size > page) protected_page = permissions == 1;
        return ++seq;
    };
    config.protect_ack_seq = [&] { return seq; };
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));
    const int handle = metal.VideoOutOpen();
    ARMGT_CHECK(metal.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent,
                                              kExtent, 0x80000000u, 1) == 0);
    metal.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    const auto dispatch = [&] {
        std::vector<std::uint32_t> commands{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
            0xc0027602u, 0x212u, 0u, 8u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u, 0xc0087602u, 0x240u,
        };
        commands.insert(commands.end(), descriptor.begin(), descriptor.end());
        commands.insert(commands.end(), {0xc0031502u, 1u, 1u, 1u, 1u});
        metal.SubmitAsc(1, commands.data(), commands.size());
        metal.SynchronizeGuestMemory();
    };
    std::array<std::uint32_t, (array - page) / 4> prefix{};
    for (unsigned n = 1; n <= 3; ++n) {
        dispatch();
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array, bytes) && protected_page);
        metal.SynchronizeGuestMemoryRange(page, kPs4PageSize, false);
        metal.NotifyGuestWrite(page, kPs4PageSize);
        memory.ClearGpuWritten(page, kPs4PageSize);
        protected_page = false;
        prefix.fill(n);
        ARMGT_CHECK(memory.WriteDirect(page, prefix.data(), sizeof(prefix)));
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array + stride, bytes - stride));
    }
    // Replace the texel on the CPU. The GPU must publish its newer value.
    std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(array, &zero, 4));
    dispatch();
    const auto limit = std::chrono::steady_clock::now() + std::chrono::milliseconds(aliased ? 32 : 200);
    while (protected_page && std::chrono::steady_clock::now() < limit) {
        metal.PollCompletions();
        std::this_thread::sleep_for(std::chrono::microseconds(250));
    }
    ARMGT_CHECK(protected_page == aliased);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(array, stride) == aliased);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array + stride, bytes - stride));
    auto seen = prefix;
    seen.fill(0);
    ARMGT_CHECK(memory.ReadNonFaulting(page, seen.data(), sizeof(seen)) && seen == prefix);
    // 0.75, 1, 1 in the guest's 10:11:11 float layout.
    expected[0] = packed_float ? ((14u << 5) | 16u | (15u << 16) | (15u << 27)) : store[4];
    if (!aliased) {
        std::vector<std::uint32_t> first(words);
        ARMGT_CHECK(memory.ReadNonFaulting(array, first.data(), stride));
        ARMGT_CHECK(std::equal(first.begin(), first.end(), expected.begin()));
        const auto sample = [&](std::uint8_t red) {
            metal.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
            ARMGT_CHECK(metal.VideoOutSubmitFlip(handle, 0, 0, false));
            CheckCapturedPixels(metal, {red, 0, 0, 255});
        };
        // A write before the layer in the same CPU page must not evict its other five layers.
        prefix.back() ^= 0x40u;
        ARMGT_CHECK(memory.WriteDirect(page, prefix.data(), sizeof(prefix)));
        sample(191);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array + stride, bytes - stride));
        ARMGT_CHECK(!memory.IsSubresourceGpuWritten(array, stride));
        // A write to the actual sampled texel must appear in the next draw.
        expected[0] = packed_float ? (13u << 5) : std::bit_cast<std::uint32_t>(0.25f);
        ARMGT_CHECK(memory.WriteDirect(array, &expected[0], sizeof(expected[0])));
        sample(64);
        ARMGT_CHECK(memory.ReadNonFaulting(page, seen.data(), sizeof(seen)) && seen == prefix);
    }
    const std::array read{
        0xc0055000u, 0u, std::uint32_t(array), std::uint32_t(array >> 32),
        std::uint32_t(result), std::uint32_t(result >> 32), std::uint32_t(bytes),
    };
    metal.SubmitGfx(read.data(), read.size(), nullptr, 0);
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
    std::vector<std::uint32_t> actual(expected.size());
    ARMGT_CHECK(memory.ReadNonFaulting(result, actual.data(), bytes) && actual == expected);
}

void CheckComputeArrayRefresh(const PreparedPrograms& raster, bool packed_float = false, bool padded = false) {
    using namespace armgt;
    constexpr auto writer = kGuestBase + 0x100;
    constexpr auto writer2 = kGuestBase + 0x200;
    constexpr auto array = kGuestBase + kPs4PageSize;
    const auto pitch = padded ? 128u : 64u;
    const auto words = pitch * 64u;
    constexpr auto layers = 6u;
    const auto stride = words * sizeof(std::uint32_t);
    const auto bytes = stride * layers;
    const auto result = array + bytes;
    const auto mapped = result + bytes - kGuestBase;
    char file[] = "/tmp/armgt-compute-array.XXXXXX";
    const int fd = mkstemp(file);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(file) == 0);
    // image_store v3, v[0:2], s[0:7] da. The passes update different
    // slices. Between them the CPU replaces only layer 2.
    std::array store{
        0x7e000281u, 0x7e020282u, 0x7e040281u, 0x7e0602ffu, 0x1234aaaau,
        0x7e0802f2u, 0x7e0a02f2u, 0xf0205100u, 0x00000300u, 0xbf810000u,
    };
    if (packed_float) {
        store[4] = 0x3f800000u;
        store[7] = 0xf0205700u; // image_store v[3:5], v[0:2], s[0:7] da
    }
    auto other = store;
    other[2] = 0x7e040284u;
    other[4] = packed_float ? 0x3f800000u : 0x5678bbbbu;
    WriteGuestGcn(memory, writer, store);
    WriteGuestGcn(memory, writer2, other);
    std::vector<std::uint32_t> expected(words * layers);
    for (std::uint32_t i = 0; i < expected.size(); ++i) expected[i] = i;
    ARMGT_CHECK(memory.WriteDirect(array, expected.data(), bytes));
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = true;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));
    metal.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    const auto dispatch = [&](auto shader) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 8u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0087602u, 0x240u, std::uint32_t(array >> 8), packed_float ? 0x1c700000u : 0x10400000u,
            63u | (63u << 14), 0xd0d00facu, ((pitch - 1) << 13) | (layers - 1), (layers - 1) << 13, 0u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
        metal.SynchronizeGuestMemory();
    };
    dispatch(writer);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 1);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array, bytes));
    metal.NotifyGuestWrite(array + 2 * stride, stride);
    memory.ClearGpuWritten(array + 2 * stride, stride);
    std::fill_n(expected.begin() + 2 * words, words, 0xccccccccu);
    ARMGT_CHECK(memory.WriteDirect(array + 2 * stride, expected.data() + 2 * words, stride));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(array + 2 * stride, stride));
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array + stride, stride));
    dispatch(writer2);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 2);
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(array, bytes));
    std::vector<std::uint32_t> actual(expected.size());
    ARMGT_CHECK(memory.ReadNonFaulting(array, actual.data(), bytes));
    ARMGT_CHECK(actual == expected); // The first store has not been downloaded.
    const std::array read{
        0xc0055000u, 0u, std::uint32_t(array), std::uint32_t(array >> 32),
        std::uint32_t(result), std::uint32_t(result >> 32), std::uint32_t(bytes),
    };
    metal.SubmitGfx(read.data(), read.size(), nullptr, 0);
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(!metal.GetTelemetry().graphics_submissions_rejected);
    // Float 1.0 in each guest channel, packed low to high as 10, 11, 11 bits.
    constexpr auto packed_one = (15u << 5) | (15u << 16) | (15u << 27);
    expected[words + 9] = packed_float ? packed_one : store[4];
    expected[4 * words + 9] = packed_float ? packed_one : other[4];
    ARMGT_CHECK(memory.ReadNonFaulting(result, actual.data(), bytes));
    ARMGT_CHECK(actual == expected);
}

void CheckGuestStorageImageWriteback(const PreparedPrograms& raster) {
    using namespace armgt;
    constexpr auto base = kGuestBase;
    constexpr std::uint64_t writer = base + 0x100;
    constexpr std::uint64_t reader = base + 0x200;
    constexpr std::uint64_t result = base + 0x300;
    constexpr std::uint64_t read_ptr = base + 0x400;
    constexpr std::uint64_t ring = base + 0x500;
    constexpr std::uint64_t image = base + 0x1000;
    constexpr std::uint64_t wide_image = base + kPs4PageSize;
    constexpr std::uint64_t wide_extent = 256;
    constexpr auto wide_bytes = wide_extent * wide_extent * sizeof(std::uint32_t);
    constexpr auto depth_image = wide_image + 0x10000;
    constexpr auto depth_bytes = 256 * 128 * sizeof(float);
    constexpr auto mapped_bytes = wide_bytes + kPs4PageSize;
    constexpr std::uint64_t raster_image = wide_image + 4096;
    constexpr std::uint64_t vertex = base + 0x800;
    constexpr std::uint64_t fragment = base + 0x900;
    constexpr std::uint64_t fence = base + 0xa00;
    constexpr auto marker = 0x11223344u;
    constexpr std::array write_gcn{
        0x7e000281u, 0x7e020282u, 0x7e0402ffu, marker,
        0xf0201100u, 0x00000200u, // image_store v2, v[0:1], s[0:7] dmask:1 unorm
        0xbf810000u,
    };
    constexpr std::array read_gcn{
        0x7e000281u, 0x7e020282u,
        0xf0001100u, 0x00000200u, // image_load v2, v[0:1], s[0:7] dmask:1 unorm
        0xbf8c0f70u,
        0xe0700000u, 0x80020200u, // buffer_store_dword v2, off, s[8:11], 0
        0xbf810000u,
    };

    char backing[] = "/tmp/armgt-storage-image.XXXXXX";
    const int fd = mkstemp(backing);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped_bytes) == 0);
    GuestMemoryMap memory;
    ARMGT_CHECK(memory.MapRegion(0, base, mapped_bytes, 0, 3, backing, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(backing) == 0);
    WriteGuestGcn(memory, writer, write_gcn);
    WriteGuestGcn(memory, reader, read_gcn);

    // Thin1D stores the visible 11 x 9 image in a padded 16 x 16 footprint.
    std::array<std::uint32_t, 16 * 16> original;
    for (std::size_t i = 0; i < original.size(); ++i) original[i] = 0x9abc0000u + i;
    ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));

    MetalBackendConfig config;
    config.create_window = false;
    std::size_t compute_compiles = 0;
    config.compile_compute_program = [&](const GuestMemoryMap& map, const MetalGuestComputeDispatch& dispatch,
                                         std::string& err, const MetalShaderInputReader& reader) {
        ++compute_compiles;
        return CompileMetalComputeProgram(map, dispatch, err, reader);
    };
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}},
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, raster.fragment}},
    });
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));
    metal.MapComputeQueue(0, 0, ring, read_ptr, 128);
    const auto dispatch = [&](auto shader, std::uint64_t texture_address, std::uint64_t output_address,
                              std::uint32_t image_format = (4u << 20) | (4u << 26)) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 12u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc00c7602u, 0x240u,
            std::uint32_t(texture_address >> 8), image_format, 10u | (8u << 14),
            (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
            std::uint32_t(output_address), std::uint32_t(output_address >> 32), output_address ? 4u : 0u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
    };
    dispatch(writer, image, result);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 1);
    dispatch(reader, image, result);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 2);
    ARMGT_CHECK(metal.GetTelemetry().ace_batches_submitted == 2);
    std::uint32_t consumed = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)));
    ARMGT_CHECK(consumed == marker);
    std::array<std::uint32_t, original.size()> actual;
    ARMGT_CHECK(memory.ReadNonFaulting(image, actual.data(), sizeof(actual)));
    auto expected = original;
    expected[9] = marker; // Morton index for visible texel (1, 2) in its first 8 x 8 tile.
    ARMGT_CHECK(actual == expected);

    // Reuse the same program while the guest switches a texture or the writable SSBO to null.
    dispatch(reader, 0, result);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == 0);
    dispatch(reader, image, 0);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 3);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == 0);
    dispatch(reader, image, result);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker);

    // Reuse one GCN shader at UV (-1, 0.5) as the guest changes addressing.
    constexpr auto sample_shader = base + 0x600;
    constexpr std::array sample_gcn{
        0x7e0002f3u, 0x7e0202f0u,
        0xf09c0100u, 0x00600200u, // image_sample_lz v2, v[0:1], s[0:7], s[12:15] dmask:1
        0xbf8c0f70u, 0xe0700000u, 0x80020200u, 0xbf810000u,
    };
    WriteGuestGcn(memory, sample_shader, sample_gcn);
    original.fill(std::bit_cast<std::uint32_t>(1.0f));
    ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));
    for (const auto [mode, expected_sample] :
         {std::pair{6u, 0.0f}, std::pair{4u, 0.5f}, std::pair{2u, 1.0f}, std::pair{4u, 0.5f}}) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(sample_shader >> 8), std::uint32_t(sample_shader >> 40),
            0xc0027602u, 0x212u, 0u, 16u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0107602u, 0x240u,
            std::uint32_t(image >> 8), (4u << 20) | (7u << 26), 10u | (8u << 14),
            (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
            std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            mode | (2u << 3), 0xfff000u, 0x2500000u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) &&
                    std::bit_cast<float>(consumed) == expected_sample);
    }

    // A T# whose word 3 bit 31 is clear is invalid: the material leaves stale floats in the slot
    // and the image binds as null. One program must serve any such leftover data.
    const auto compiles_before_invalid = compute_compiles;
    for (const auto [word1, word3] : {std::pair{0x3f800000u, 0x3f800000u}, std::pair{0x3f300000u, 0x40000000u},
                                      std::pair{0u, 0x20000facu}}) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(sample_shader >> 8), std::uint32_t(sample_shader >> 40),
            0xc0027602u, 0x212u, 0u, 16u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0107602u, 0x240u,
            std::uint32_t(image >> 8), word1, 10u | (8u << 14), word3, 15u << 13, 0u, 0u, 0u,
            std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            2u | (2u << 3), 0xfff000u, 0x2500000u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        consumed = 0xffffffffu;
        metal.SubmitAsc(1, commands.data(), commands.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) &&
                    std::bit_cast<float>(consumed) == 0.0f);
    }
    ARMGT_CHECK(compute_compiles == compiles_before_invalid + 1);

    constexpr auto mip_writer = base + 0x700;
    constexpr std::array mip_write_gcn{
        0x7e000281u, 0x7e020282u,
        0xf0001100u, 0x00000200u, // Load from mip 0 through the full mip-chain descriptor.
        0xbf8c0f70u,
        0xf0201100u, 0x00020200u, // Store through the second descriptor, selecting mip 1.
        0xbf810000u,
    };
    WriteGuestGcn(memory, mip_writer, mip_write_gcn);
    std::array<std::uint32_t, 16 * 16 + 8 * 8> chain;
    for (std::size_t i = 0; i < chain.size(); ++i) chain[i] = 0x9abc0000u + i;
    ARMGT_CHECK(memory.WriteDirect(image, chain.data(), sizeof(chain)));
    constexpr auto texture = (9u << 28) | (13u << 20) | (1u << 16) | 0xfacu;
    constexpr auto mip1 = texture | (1u << 12);
    const auto mip_dispatch = [&](std::uint64_t shader, bool write) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, (write ? 16u : 12u) << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0107602u, 0x240u,
            std::uint32_t(image >> 8), (4u << 20) | (4u << 26), 10u | (8u << 14),
            write ? texture : mip1, 15u << 13, 0u, 0u, 0u,
            write ? std::uint32_t(image >> 8) : std::uint32_t(result),
            write ? (4u << 20) | (4u << 26) : std::uint32_t(result >> 32),
            write ? 10u | (8u << 14) : 4u, write ? mip1 : 0u, write ? 15u << 13 : 0u, 0u, 0u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
    };
    const auto before = metal.GetTelemetry().compute_dispatches_encoded;
    mip_dispatch(mip_writer, true);
    mip_dispatch(reader, false);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == before + 2);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == chain[9]);
    chain[16 * 16 + 9] = chain[9];
    std::array<std::uint32_t, chain.size()> actual_chain;
    ARMGT_CHECK(memory.ReadNonFaulting(image, actual_chain.data(), sizeof(actual_chain)) && actual_chain == chain);

    // Write mip 1 through a single-level view, then mip 0 through the full chain.
    // Both stores preserve the other texels and the Thin1D tile padding.
    const std::array disjoint_mips{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(image >> 8), (4u << 20) | (4u << 26),
        10u | (8u << 14), mip1, 15u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0017602u, 0x243u, texture,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto batches = metal.GetTelemetry().ace_batches_submitted;
    metal.SubmitAsc(1, disjoint_mips.data(), disjoint_mips.size());
    ARMGT_CHECK(metal.GetTelemetry().ace_batches_submitted == batches + 1);
    chain[9] = chain[16 * 16 + 9] = marker;
    ARMGT_CHECK(memory.ReadNonFaulting(image, actual_chain.data(), sizeof(actual_chain)) && actual_chain == chain);

    // GFX produces a 4 KiB R32Float mip whose neighbor shares its guest page.
    WriteGuestGcn(memory, vertex, kVertexGcn);
    WriteGuestGcn(memory, fragment, kFragmentGcn);
    constexpr std::size_t raster_bytes = 32 * 32 * sizeof(std::uint32_t);
    constexpr auto neighbor = raster_image + raster_bytes;
    std::array<std::uint32_t, 16 * 16> untouched;
    untouched.fill(0xabcdef01u);
    ARMGT_CHECK(memory.WriteDirect(neighbor, untouched.data(), sizeof(untouched)));
    constexpr std::array draw{
        0xc0047600u, 0x48u, std::uint32_t(vertex >> 8), std::uint32_t(vertex >> 40), 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(fragment >> 8), std::uint32_t(fragment >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x1c5u, 1u,
        0xc0026900u, 0x08eu, 1u, 1u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0016900u, 0x200u, 0u,
        0xc0066900u, 0x318u, std::uint32_t(raster_image >> 8), 3u, 15u, 0u, 0x710u, 13u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    const auto submit_raster = [&](std::span<const std::uint32_t> commands) {
        std::uint32_t completed = 0;
        ARMGT_CHECK(memory.WriteDirect(fence, &completed, sizeof(completed)));
        metal.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            metal.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &completed, sizeof(completed)));
            if (!completed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!completed && std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(completed == 1);
    };
    // Leave the render pass uncommitted, then submit an independent storage-image dispatch.
    // Both buffers must be on their respective Metal queues before the GFX release packet.
    metal.SubmitGfx(draw.data(), draw.size() - 6, nullptr, 0);
    const auto before_split = metal.GetTelemetry();
    dispatch(reader, image, result);
    ARMGT_CHECK(metal.GetTelemetry().ace_batches_submitted == before_split.ace_batches_submitted + 1);
    ARMGT_CHECK(metal.GetTelemetry().command_buffers_submitted == before_split.command_buffers_submitted + 2);
    submit_raster(std::span{draw}.last(6));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(raster_image, raster_bytes));
    memory.MarkGpuWritten(neighbor, sizeof(untouched));

    const auto retained_start = metal.GetTelemetry().ace_batches_submitted;
    for (const auto shader : {writer, reader}) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 12u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc00c7602u, 0x240u,
            std::uint32_t(raster_image >> 8), (4u << 20) | (7u << 26), 31u | (31u << 14),
            (9u << 28) | (13u << 20) | (shader == writer ? 1u << 16 : 0u) | 0xfacu, 31u << 13, 0u, 0u, 0u,
            std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
        if (shader == writer) ARMGT_CHECK(metal.GetTelemetry().ace_batches_submitted == retained_start);
    }
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker);
    std::array<std::uint32_t, 32 * 32> raster_words;
    ARMGT_CHECK(memory.ReadNonFaulting(raster_image, raster_words.data(), sizeof(raster_words)));
    ARMGT_CHECK(raster_words[9] == marker && raster_words[48] == 0x3e800000u);
    std::array<std::uint32_t, untouched.size()> neighbor_words;
    ARMGT_CHECK(memory.ReadNonFaulting(neighbor, neighbor_words.data(), sizeof(neighbor_words)));
    ARMGT_CHECK(neighbor_words == untouched && memory.IsSubresourceGpuWritten(neighbor, sizeof(untouched)));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(raster_image, raster_bytes));

    // A single-level storage write can seed its untouched texels from the raster color.
    // The completed dispatch must publish those texels and its store in guest byte order.
    submit_raster(draw);
    constexpr auto color_writer = base + 0xe00;
    auto color_store = write_gcn;
    color_store[3] = 0x3f123456u;
    WriteGuestGcn(memory, color_writer, color_store);
    const std::array write_color{
        0xc0027602u, 0x20cu, std::uint32_t(color_writer >> 8), std::uint32_t(color_writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(raster_image >> 8), (4u << 20) | (7u << 26),
        31u | (31u << 14), (9u << 28) | (13u << 20) | 0xfacu, 31u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto published = metal.GetTelemetry().compute_dispatches_encoded;
    metal.SubmitAsc(1, write_color.data(), write_color.size());
    metal.SynchronizeGuestMemory();
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == published + 1);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(raster_image, raster_bytes));
    decltype(raster_words) single_level;
    ARMGT_CHECK(memory.ReadNonFaulting(raster_image, single_level.data(), sizeof(single_level)));
    auto expected_color = raster_words;
    expected_color[9] = color_store[3];
    ARMGT_CHECK(single_level == expected_color);

    // One storage view aliases a small color producer, a depth plane, and CPU-owned bytes.
    const std::array release_neighbor{GuestMemoryWrite{neighbor, std::as_bytes(std::span{untouched})}};
    ARMGT_CHECK(memory.PublishGpuSubresources(release_neighbor));
    std::array<std::uint32_t, 32 * 32> stale_raster{};
    stale_raster[9] = marker;
    ARMGT_CHECK(memory.WriteDirect(raster_image, stale_raster.data(), sizeof(stale_raster)));
    submit_raster(draw);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(raster_image, raster_bytes));

    const std::array write_wide{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 12u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc00c7602u, 0x240u,
        std::uint32_t(wide_image >> 8), (4u << 20) | (7u << 26), 255u | (255u << 14),
        (9u << 28) | (13u << 20) | 0xfacu, 255u << 13, 0u, 0u, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto before_read = metal.GetTelemetry().compute_dispatches_encoded;
    // A single-mip compute read spans CPU bytes and a retained raster attachment.
    // Thin1D texel (132,4) is word 48 of the smaller color producer.
    constexpr auto alias_reader = base + 0xc00;
    constexpr std::array alias_read_gcn{
        0x7e0002ffu, 132u, 0x7e020284u,
        0xf0001100u, 0x00000200u, 0xbf8c0f70u, 0xe0700000u, 0x80020200u, 0xbf810000u,
    };
    WriteGuestGcn(memory, alias_reader, alias_read_gcn);
    auto read_wide = write_wide;
    read_wide[2] = std::uint32_t(alias_reader >> 8);
    metal.SubmitAsc(1, read_wide.data(), read_wide.size());
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == before_read + 1);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == raster_words[48]);

    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(raster_image, raster_bytes));
    ARMGT_CHECK(memory.WriteDirect(raster_image, stale_raster.data(), sizeof(stale_raster)));
    submit_raster(draw);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(raster_image, raster_bytes));

    // A second, disjoint color producer in the same compute footprint must survive
    // the shared readback, including CPU-owned holes in both color attachments.
    constexpr auto second_color = raster_image + 4 * raster_bytes;
    auto second_draw = draw;
    auto second_base = std::ranges::find(second_draw, std::uint32_t(raster_image >> 8));
    ARMGT_CHECK(second_base != second_draw.end());
    *second_base = std::uint32_t(second_color >> 8);
    ARMGT_CHECK(memory.WriteDirect(second_color, stale_raster.data(), sizeof(stale_raster)));
    submit_raster(second_draw);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(second_color, raster_bytes));

    constexpr auto depth_clear = 0.625f;
    constexpr std::array depth_draw{
        0xc0047600u, 0x08u, 0u, 0u, 0u, 0u,
        0xc0016900u, 0x1c5u, 0u,
        0xc0016900u, 0x202u, 0u,
        0xc0016900u, 0x08eu, 0u,
        0xc0086900u, 0x10u, 0xa0000003u, 0u, std::uint32_t(depth_image >> 8), 0u,
        std::uint32_t(depth_image >> 8), 0u, 31u | (15u << 11), 511u,
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(depth_clear),
        0xc0016900u, 0x000u, 0x61u,
        0xc0016900u, 0x200u, 0x76u,
        0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    auto first_clear = depth_draw;
    auto clear_value = std::ranges::find(first_clear, std::bit_cast<std::uint32_t>(depth_clear));
    ARMGT_CHECK(clear_value != first_clear.end());
    *clear_value = std::bit_cast<std::uint32_t>(0.25f);
    submit_raster(first_clear);
    // Reuse the physical depth plane. The compute reader must see the second clear
    // even when the CPU has only observed the first raster completion.
    metal.SubmitGfx(depth_draw.data(), depth_draw.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth_image, depth_bytes));

    constexpr auto cpu_word = 0x41400000u;
    constexpr auto hole = 63;
    const auto cpu_bytes = std::as_bytes(std::span{&cpu_word, 1});
    const std::array release_word{GuestMemoryWrite{raster_image + hole * sizeof(cpu_word), cpu_bytes},
                                  GuestMemoryWrite{depth_image + hole * sizeof(cpu_word), cpu_bytes},
                                  GuestMemoryWrite{second_color + hole * sizeof(cpu_word), cpu_bytes}};
    ARMGT_CHECK(memory.PublishGpuSubresources(release_word));
    std::vector<std::uint32_t> wide_words(wide_bytes / sizeof(std::uint32_t));
    ARMGT_CHECK(memory.ReadNonFaulting(wide_image, wide_words.data(), wide_bytes));
    const auto raster_first = (raster_image - wide_image) / sizeof(std::uint32_t);
    const auto depth_first = (depth_image - wide_image) / sizeof(std::uint32_t);
    ARMGT_CHECK(wide_words[raster_first + hole] == cpu_word && wide_words[raster_first + 48] == 0);
    ARMGT_CHECK(wide_words[depth_first + hole] == cpu_word && wide_words[depth_first] == 0);
    std::ranges::copy(raster_words, wide_words.begin() + raster_first);
    wide_words[raster_first + hole] = cpu_word;
    const auto second_first = (second_color - wide_image) / sizeof(std::uint32_t);
    std::ranges::copy(raster_words, wide_words.begin() + second_first);
    wide_words[second_first + hole] = cpu_word;
    std::fill_n(wide_words.begin() + depth_first, depth_bytes / sizeof(float), std::bit_cast<std::uint32_t>(depth_clear));
    wide_words[depth_first + hole] = cpu_word;
    wide_words[9] = marker;
    const auto before_alias = metal.GetTelemetry().compute_dispatches_encoded;
    metal.SubmitAsc(1, write_wide.data(), write_wide.size());
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == before_alias + 1);
    std::vector<std::uint32_t> actual_wide(wide_words.size());
    ARMGT_CHECK(memory.ReadNonFaulting(wide_image, actual_wide.data(), wide_bytes));
    ARMGT_CHECK(actual_wide == wide_words && !memory.IsSubresourceGpuWritten(wide_image, wide_bytes));

    constexpr auto r8_uint = (1u << 20) | (4u << 26);
    std::array<std::uint8_t, 16 * 16> byte_texels;
    byte_texels.fill(0x27);
    constexpr auto sampled_texel = 9u; // Morton index for (1, 2).
    byte_texels[sampled_texel] = 0xbe;
    ARMGT_CHECK(memory.WriteDirect(image, byte_texels.data(), byte_texels.size()));
    dispatch(reader, image, result, r8_uint);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == 0xbe);

    constexpr auto byte_writer = base + 0xb00;
    constexpr auto byte_marker = 0xc9u;
    auto byte_write_gcn = write_gcn;
    byte_write_gcn[3] = byte_marker;
    WriteGuestGcn(memory, byte_writer, byte_write_gcn);
    dispatch(byte_writer, image, result, r8_uint);
    dispatch(reader, image, result, r8_uint);
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == byte_marker);
    auto expected_bytes = byte_texels;
    expected_bytes[sampled_texel] = byte_marker;
    ARMGT_CHECK(memory.ReadNonFaulting(image, byte_texels.data(), byte_texels.size()));
    ARMGT_CHECK(byte_texels == expected_bytes);

    constexpr auto indexed_writer = base + 0xc00;
    constexpr auto descriptor_table = base + 0xd00;
    constexpr std::array indexed_gcn{
        0xc2c40004u,                           // s_buffer_load_dwordx8 s[8:15], s[0:3], s4 (TGID_X)
        0xbf8c007fu,
        0x7e000281u, 0x7e020282u, 0x7e0402ffu, marker,
        0xf0201100u, 0x00020200u,              // image_store v2, v[0:1], s[8:15] dmask:1
        0xbf810000u,
    };
    WriteGuestGcn(memory, indexed_writer, indexed_gcn);
    constexpr std::array descriptor{
        std::uint32_t(image >> 8), (4u << 20) | (4u << 26), 10u | (8u << 14),
        (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
    };
    ARMGT_CHECK(memory.WriteDirect(descriptor_table, descriptor.data(), sizeof(descriptor)));
    ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));
    const auto dispatch_indexed = [&](std::uint32_t groups_x) {
        const std::array commands{
            0xc0027602u, 0x20cu, std::uint32_t(indexed_writer >> 8), std::uint32_t(indexed_writer >> 40),
            0xc0027602u, 0x212u, 3u, (1u << 7) | (4u << 1),
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(descriptor_table), std::uint32_t(descriptor_table >> 32),
            std::uint32_t(sizeof(descriptor)), 0x20027204u,
            0xc0031502u, groups_x, 1u, 1u, 1u,
        };
        metal.SubmitAsc(1, commands.data(), commands.size());
    };
    const auto dispatches_before = metal.GetTelemetry().compute_dispatches_encoded;
    dispatch_indexed(1);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == dispatches_before + 1);
    ARMGT_CHECK(memory.ReadNonFaulting(image, actual.data(), sizeof(actual)));
    expected = original;
    expected[sampled_texel] = marker;
    ARMGT_CHECK(actual == expected);
    dispatch_indexed(2);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == dispatches_before + 1);
    ARMGT_CHECK(metal.LastError().find("needs one verified guest image descriptor") != std::string::npos);
}

void CheckRasterLoadsReinterpretedComputeTexture() {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    const auto color = std::ranges::find(draw, 0x318u);
    color[5] = 0x28u;
    draw.insert(draw.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    constexpr auto writer = kGuestBase + 0xc00, copy = kGuestBase + 0x3000;
    constexpr auto initial = 0x73625140u, marker = 0xe3b24f1au;
    constexpr std::array store{
        0x7e000281u, 0x7e020282u, 0x7e0402ffu, marker, // pixel (1, 2)
        0xf0201100u, 0x00000200u, 0xbf810000u};
    WriteGuestGcn(memory, writer, store);
    std::array<std::uint32_t, 32 * 32> pixels;
    pixels.fill(initial);
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, pixels.data(), sizeof(pixels)));
    MetalBackendConfig config{.create_window = false};
    config.async_compute_execution = true;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    // A 16x16 R32Uint compute output covers the start of a 32x32 linear RGBA8 target.
    constexpr std::array dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), 0u,
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(kScanoutAddress >> 8), (4u << 20) | (4u << 26),
        15u | (15u << 14), (9u << 28) | (8u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u};
    backend.SubmitGfx(dispatch.data(), dispatch.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(kScanoutAddress, 1024));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    constexpr std::array dma{0xc0055000u, 0u, std::uint32_t(kScanoutAddress), std::uint32_t(kScanoutAddress >> 32),
                             std::uint32_t(copy), std::uint32_t(copy >> 32), std::uint32_t(sizeof(pixels))};
    backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(memory.ReadNonFaulting(copy, pixels.data(), sizeof(pixels)));
    ARMGT_CHECK(pixels[33] == marker && pixels.back() == initial && pixels[8 * 32 + 8] == 0xffbf0040u);
}

enum class PaddingWrite { None, BeforeDraw, AfterDraw };

std::vector<std::uint16_t> CheckPackedColorLoad(bool gpu_seed, PaddingWrite cpu_write) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto source = kGuestBase + kPs4PageSize;
    constexpr auto color = source + kPs4PageSize;
    constexpr auto writer = kGuestBase + 0xc00;
    constexpr unsigned source_bytes = 128 * 256 * 2;
    constexpr unsigned color_bytes = 256 * 128 * 4;
    constexpr unsigned bytes = color - source + color_bytes;
    constexpr auto copy = source + bytes;
    char file[] = "/tmp/armgt-packed-color-load.XXXXXX";
    const auto fd = mkstemp(file);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, 2 * bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, source, 2 * bytes, 0, 3, file, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(file) == 0);
    std::vector<std::uint16_t> words(bytes / 2, 0x3800);
    ARMGT_CHECK(memory.WriteDirect(source, words.data(), bytes));
    constexpr std::array store{
        0x7e000208u, 0x7e020209u, 0x7e0402f2u, // (s8,s9), float 1.0
        0xf0201100u, 0x00000200u, 0xbf810000u};
    WriteGuestGcn(memory, writer, store);
    MetalBackendConfig config{.create_window = false};
    config.async_compute_execution = true;
    config.gpu_color_reinterpret = gpu_seed;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    const auto target = DecodeMetalGuestTexture(std::array{std::uint32_t(color >> 8), (6u << 20) | (7u << 26),
        127u | (127u << 14), (9u << 28) | (14u << 20) | 0xfacu, 255u << 13, 0u, 0u, 0u},
        MetalGuestTextureFormat::Rg11b10Float, MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(target && target->GuestReadBytes() == color_bytes);
    std::vector<std::byte> layout(color_bytes), mask(128 * 128 * 4, std::byte{0xff});
    ARMGT_CHECK(target->Retile(target->mips.front(), mask, layout));
    const auto padding = std::ranges::find(layout, std::byte{0}) - layout.begin();
    const unsigned padding_word = (color - source + padding) / 2;
    ARMGT_CHECK(2 * padding_word < source_bytes);
    for (auto index : {1u, unsigned((color - source) / 2), padding_word}) {
        const std::array dispatch{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), 0u,
            0xc0027602u, 0x212u, 0u, 10u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc00a7602u, 0x240u, std::uint32_t(source >> 8), (2u << 20) | (7u << 26),
            127u | (255u << 14), (9u << 28) | (8u << 20) | 0xfacu, 127u << 13,
            0u, 0u, 0u, index % 128, index / 128, 0xc0031502u, 1u, 1u, 1u, 1u};
        backend.SubmitAsc(1, dispatch.data(), dispatch.size());
    }
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(source, source_bytes));
    const auto write_padding = [&] {
        constexpr std::uint16_t replacement = 0x3555;
        memory.ClearSubresourceGpuWritten(source + 2 * padding_word, 2);
        ARMGT_CHECK(memory.WriteDirect(source + 2 * padding_word, &replacement, 2));
    };
    if (cpu_write == PaddingWrite::BeforeDraw) write_padding();
    const auto cb = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(cb != draw.end());
    const auto next = draw.erase(cb - 1, cb + 7);
    draw.insert(next, {0xc00b6900u, 0x318u, std::uint32_t(color >> 8), 31u, 511u,
                       0u, 0x718u, 14u, 0u, 0u, 0u, 0u, 0u, 0xc0001000u, 128u | (128u << 16)});
    draw.insert(draw.end() - 5, {0xc0016900u, 0x200u, 0u, 0xc0016900u, 0x202u, 0x00cc0010u,
                                 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    // A native seed leaves the prefix of the old mip on GPU until a real guest reader.
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(source, 2) == gpu_seed);
    if (cpu_write == PaddingWrite::AfterDraw) write_padding();
    const auto read = [&](std::uint64_t address, unsigned size) {
        const std::array dma{0xc0055000u, 0u, std::uint32_t(address), std::uint32_t(address >> 32),
                             std::uint32_t(copy), std::uint32_t(copy >> 32), size};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    };
    // This first request misses the compute mip, while the color's pitch padding overlaps it.
    read(color + color_bytes - 4, 4);
    std::uint32_t tail = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(copy, &tail, 4) && tail == 0x38003800u);
    read(source, bytes);
    ARMGT_CHECK(memory.ReadNonFaulting(copy, words.data(), bytes));
    ARMGT_CHECK(words[1] == 0x3c00 && words[padding_word] == (cpu_write == PaddingWrite::None ? 0x3c00 : 0x3555));
    ARMGT_CHECK(std::ranges::any_of(words, [](auto word) { return word != 0x3800 && word != 0x3c00 && word != 0x3555; }));
    return words;
}

// Reinterpret the first 4 KiB of a Z32 clear as linear RGBA8. A CPU-seeded
// reference draw supplies the expected value of every shaded and unshaded pixel.
void CheckRasterLoadsDepth(bool submit_depth_first) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto depth = kGuestBase + kPs4PageSize;
    constexpr auto depth_bytes = 256u * 128u * sizeof(float);
    constexpr auto copy = kGuestBase + 0x3000;
    constexpr auto seed = std::bit_cast<std::uint32_t>(0.25f);
    char path[] = "/tmp/armgt-depth-color.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, depth_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(1, depth, depth_bytes, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    const auto cb = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(cb != draw.end());
    cb[5] = 0x28u;
    draw.insert(draw.end() - 5, {0xc0016900u, 0x000u, 0u, 0xc0016900u, 0x200u, 0u,
                                 0xc0016900u, 0x202u, 0x00cc0010u, 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    MetalBackendConfig config{.create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto read_words = [&](std::uint64_t address, std::span<std::uint32_t> result) {
        const std::array dma{0xc0055000u, 0u, std::uint32_t(address), std::uint32_t(address >> 32),
                             std::uint32_t(copy), std::uint32_t(copy >> 32), std::uint32_t(result.size_bytes())};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
        ARMGT_CHECK(memory.ReadNonFaulting(copy, result.data(), result.size_bytes()));
    };
    std::array<std::uint32_t, kExtent * kExtent> reference;
    reference.fill(seed);
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, reference.data(), sizeof(reference)));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    read_words(kScanoutAddress, reference);
    ARMGT_CHECK(reference.back() == seed && reference[8 * kExtent + 8] == 0xffbf0040u);

    constexpr std::array depth_clear{
        0xc0027600u, 0x08u, 0u, 0u, 0xc0016900u, 0x08eu, 0u, 0xc0016900u, 0x1c5u, 0u,
        0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(depth >> 8), 0u, std::uint32_t(depth >> 8), 0u,
        31u | (15u << 11), 511u, 0xc0016900u, 0x00bu, seed, 0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x76u, 0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(depth_clear.data(), depth_clear.size(), nullptr, 0);
    if (submit_depth_first) {
        constexpr auto fence = kGuestBase + 0xa00;
        constexpr std::array signal{0xc0044700u, 0x528u, std::uint32_t(fence),
                                    std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u};
        backend.SubmitGfx(signal.data(), signal.size(), nullptr, 0);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth, depth_bytes));
    }
    std::ranges::find(draw, 0x318u)[1] = std::uint32_t(depth >> 8);
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    decltype(reference) pixels{};
    read_words(depth, pixels);
    ARMGT_CHECK(pixels == reference);
    std::uint32_t tail = 0;
    read_words(depth + depth_bytes - sizeof(tail), {&tail, 1});
    ARMGT_CHECK(tail == seed);
}

void CheckComputeDepthAsFloat(const PreparedPrograms& raster) {
    using namespace armgt;
    constexpr std::uint64_t base = kGuestBase;
    constexpr auto shader = base + 0x100;
    constexpr auto result = base + 0x200;
    constexpr auto fence = base + 0x300;
    constexpr auto depth = base + kPs4PageSize;
    constexpr auto bytes = 256u * 128u * sizeof(float);
    constexpr auto mapped = bytes + kPs4PageSize;
    char backing[] = "/tmp/armgt-compute-depth.XXXXXX";
    const int fd = mkstemp(backing);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, mapped, 0, 3, backing, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(backing) == 0);
    WriteGuestGcn(memory, base, kVertexGcn);
    constexpr std::array gcn{
        0x7e0002ffu, 191u, 0x7e0202ffu, 95u,  // Last texel of the cropped view.
        0xf0001100u, 0x00000200u,              // image_load v2, v[0:1], s[0:7] dmask:1
        0xbf8c0f70u,
        0xe0700000u, 0x80020200u,              // buffer_store_dword v2, off, s[8:11], 0
        0xbf810000u,
    };
    WriteGuestGcn(memory, shader, gcn);
    MetalBackendConfig config{.create_window = false};
    config.compile_compute_program = CompileMetalComputeProgram;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));

    for (const auto clear_value : {0.25f, 0.75f}) {
        const std::uint32_t zero = 0;
        ARMGT_CHECK(memory.WriteDirect(fence, &zero, sizeof(zero)));
        const std::array commands{
            0xc0047600u, 0x48u, std::uint32_t(base >> 8), std::uint32_t(base >> 40), 0u, 0u,
            0xc0017900u, 0x242u, 4u,
            0xc0016900u, 0x08eu, 0u,
            0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(depth >> 8), 0u, std::uint32_t(depth >> 8), 0u,
            31u | (15u << 11), 511u,
            0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(clear_value),
            0xc0016900u, 0x000u, 1u,
            0xc0016900u, 0x200u, 0x76u,
            0xc0012d00u, 3u, 2u,
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 12u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc00c7602u, 0x240u,
            std::uint32_t(depth >> 8), (4u << 20) | (7u << 26), 191u | (95u << 14),
            (9u << 28) | 0x924u, 255u << 13, 0u, 0u, 0u,
            std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
        };
        metal.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        std::uint32_t completed = 0;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            metal.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &completed, sizeof(completed)));
            if (!completed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!completed && std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(completed == 1 && metal.GetTelemetry().graphics_submissions_rejected == 0);
        float sampled = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(result, &sampled, sizeof(sampled)) && sampled == clear_value);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth, bytes));
    }
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 2);

    // A storage image can fit entirely within a CPU-owned hole of the retained Z slice.
    constexpr auto writer = base + 0x400;
    constexpr auto marker = 0x3e000000u;
    constexpr std::array store_gcn{
        0x7e000281u, 0x7e020282u, 0x7e0402ffu, marker,
        0xf0201100u, 0x00000200u, 0xbf810000u,
    };
    WriteGuestGcn(memory, writer, store_gcn);
    std::array<std::uint32_t, 8 * 8> cpu_words;
    cpu_words.fill(0x3f000000u);
    const std::array release{GuestMemoryWrite{depth, std::as_bytes(std::span{cpu_words})}};
    ARMGT_CHECK(memory.PublishGpuSubresources(release));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(depth, sizeof(cpu_words)));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth + sizeof(cpu_words), bytes - sizeof(cpu_words)));
    metal.MapComputeQueue(0, 0, base + 0x800, base + 0x700, 128);
    constexpr std::array store{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(depth >> 8), (4u << 20) | (7u << 26), 7u | (7u << 14),
        (9u << 28) | (13u << 20) | 0xfacu, 7u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    metal.SubmitAsc(1, store.data(), store.size());
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 3);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(depth, bytes));
    std::vector<std::uint32_t> materialized(bytes / sizeof(std::uint32_t));
    ARMGT_CHECK(memory.ReadNonFaulting(depth, materialized.data(), bytes));
    cpu_words[9] = marker;
    ARMGT_CHECK(std::equal(cpu_words.begin(), cpu_words.end(), materialized.begin()));
    ARMGT_CHECK(std::ranges::all_of(std::span{materialized}.subspan(cpu_words.size()), [](auto word) {
        return word == std::bit_cast<std::uint32_t>(0.75f);
    }));
}

void CheckLayeredComputeDepthAsFloat(const PreparedPrograms& raster) {
    using namespace armgt;
    constexpr auto base = kGuestBase;
    constexpr auto shader = base + 0x100;
    constexpr auto result = base + 0x200;
    constexpr auto fence = base + 0x300;
    constexpr auto depth = base + kPs4PageSize;
    constexpr std::uint32_t extent = 256;
    constexpr std::uint32_t layer_count = 6;
    constexpr auto stride = extent * extent * sizeof(float);
    constexpr auto mapped = kPs4PageSize + layer_count * stride;
    constexpr std::array clears{0.125f, 0.25f, 0.375f, 0.5f, 0.625f, 0.75f};

    char backing[] = "/tmp/armgt-compute-depth-array.XXXXXX";
    const int fd = mkstemp(backing);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, mapped, 0, 3, backing, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(backing) == 0);
    WriteGuestGcn(memory, base, kVertexGcn);
    constexpr std::array gcn{
        0x7e00020du, 0x7e020280u, 0x7e04020cu,     // v[0:2] = {s13, 0, s12}.
        0xf0005100u, 0x00000300u,                  // image_load v3, v[0:2], s[0:7] da dmask:1
        0xbf8c0f70u,
        0xe0700000u, 0x80020300u,                  // buffer_store_dword v3, off, s[8:11], 0
        0xbf810000u,
    };
    WriteGuestGcn(memory, shader, gcn);
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend metal;
    ARMGT_CHECK(metal.Initialize(config, &memory));

    const auto submit = [&](std::vector<std::uint32_t> commands) {
        constexpr std::array signal{
            0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
        };
        std::uint32_t completed = 0;
        ARMGT_CHECK(memory.WriteDirect(fence, &completed, sizeof(completed)));
        commands.insert(commands.end(), signal.begin(), signal.end());
        metal.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            metal.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &completed, sizeof(completed)));
            if (!completed) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!completed && std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(completed == 1 && metal.GetTelemetry().graphics_submissions_rejected == 0);
    };

    std::vector<std::uint32_t> draws{
        0xc0047600u, 0x48u, std::uint32_t(base >> 8), std::uint32_t(base >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x08eu, 0u,
        0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(depth >> 8), 0u, std::uint32_t(depth >> 8), 0u,
        31u | (31u << 11), 1023u,
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x76u,
    };
    for (std::uint32_t layer = 0; layer < layer_count; ++layer) {
        const auto z_info = layer == layer_count - 1 ? 3u | (1u << 13) : 3u;
        const std::array draw{
            0xc0016900u, 0x010u, z_info,
            0xc0016900u, 0x002u, layer | (layer << 13),
            0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(clears[layer]),
            0xc0012d00u, 3u, 2u,
        };
        draws.insert(draws.end(), draw.begin(), draw.end());
    }
    submit(std::move(draws));

    const auto sample_commands = [&](std::uint32_t first, std::uint32_t last, std::uint32_t x) {
        std::vector<std::uint32_t> commands{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 14u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
        };
        for (std::uint32_t layer = 0; layer <= last - first; ++layer) {
            const auto output = result + layer * sizeof(float);
            const std::array dispatch{
                0xc00e7602u, 0x240u,
                std::uint32_t(depth >> 8), (4u << 20) | (7u << 26), 255u | (255u << 14),
                (13u << 28) | 0x924u, (255u << 13) | 5u, first | (last << 13), 0u, 0u,
                std::uint32_t(output), std::uint32_t(output >> 32), 4u, 0u, layer, x,
                0xc0031502u, 1u, 1u, 1u, 1u,
            };
            commands.insert(commands.end(), dispatch.begin(), dispatch.end());
        }
        return commands;
    };
    const auto sample = [&](std::uint32_t first, std::uint32_t last, std::span<const float> expected,
                            std::uint32_t x = 0) {
        submit(sample_commands(first, last, x));
        std::vector<float> sampled(expected.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, sampled.data(), sampled.size() * sizeof(float)));
        ARMGT_CHECK(std::ranges::equal(sampled, expected));
    };
    sample(0, 5, clears);
    for (std::uint32_t layer = 0; layer < layer_count; ++layer) {
        const auto owned = memory.GpuWrittenRanges(depth + layer * stride, stride);
        ARMGT_CHECK(owned.size() == 1 && owned.front().size == stride);
    }

    constexpr auto cpu_layer = depth + 2 * stride;
    constexpr auto mixed_layer = depth + 4 * stride;
    constexpr float replacement = 0.875f;
    constexpr float replacement_texel = 0.0625f;
    const std::vector<float> cpu_slice(extent * extent, replacement);
    std::vector<float> marker(extent * extent);
    marker.front() = replacement_texel;
    const MetalGuestDepthSurface surface{depth, extent, extent, MetalGuestTextureFormat::Depth32, 0};
    const auto image = DescribeMetalDepthBacking(surface, stride, layer_count);
    ARMGT_CHECK(image);
    std::vector<float> packed(extent * extent);
    ARMGT_CHECK(image->Retile(image->mips.front(), std::as_bytes(std::span{marker}),
                             std::as_writable_bytes(std::span{packed}), 4));
    const auto location = std::ranges::find(packed, replacement_texel);
    ARMGT_CHECK(location != packed.end());
    const auto hole = mixed_layer + (location - packed.begin()) * sizeof(float);
    const std::array release{
        GuestMemoryWrite{cpu_layer, std::as_bytes(std::span{cpu_slice})},
        GuestMemoryWrite{hole, std::as_bytes(std::span{&replacement_texel, 1})},
    };
    ARMGT_CHECK(memory.PublishGpuSubresources(release));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(cpu_layer, stride));
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(hole, sizeof(float)));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(mixed_layer, stride));

    sample(1, 4, std::array{clears[1], replacement, clears[3], replacement_texel});
    sample(1, 4, std::array{clears[1], replacement, clears[3], clears[4]}, 1);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(mixed_layer, stride));
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(depth + stride, stride));
    float stored = 0.0f;
    ARMGT_CHECK(memory.ReadNonFaulting(hole, &stored, sizeof(stored)) && stored == replacement_texel);

    // A hole in the non-raw sixth slice cannot be reconstructed by a raw depth download.
    constexpr auto non_raw_layer = depth + 5 * stride;
    const std::array non_raw_release{
        GuestMemoryWrite{non_raw_layer, std::as_bytes(std::span{&replacement_texel, 1})},
    };
    ARMGT_CHECK(memory.PublishGpuSubresources(non_raw_release));
    const auto unsupported = sample_commands(4, 5, 0);
    metal.SubmitGfx(unsupported.data(), unsupported.size(), nullptr, 0);
    const auto remaining = memory.GpuWrittenRanges(non_raw_layer, stride);
    ARMGT_CHECK(remaining.size() == 1 && remaining.front().address == non_raw_layer + sizeof(float) &&
                remaining.front().size == stride - sizeof(float));
    ARMGT_CHECK(metal.GetTelemetry().graphics_submissions_rejected == 1);
    ARMGT_CHECK(metal.GetTelemetry().compute_dispatches_encoded == 14);
}

void CheckHtileDepthWithRawStencil(const PreparedPrograms& raster, bool sample_stencil) {
    using namespace armgt;
    constexpr std::uint32_t width = 2048, height = 1152;
    constexpr auto z_stride = width * height * sizeof(float);
    constexpr auto s8_stride = width * height;
    constexpr auto z = kGuestBase + kPs4PageSize;
    constexpr auto s8 = z + z_stride;
    constexpr auto htile = s8 + s8_stride;
    constexpr auto htile_bytes = 0x30000u;
    constexpr auto alias_width = 512u, alias_height = 128u;
    constexpr auto alias_bytes = alias_width * alias_height * sizeof(float);
    constexpr auto mapped = htile + alias_bytes - kGuestBase;
    static_assert(alias_bytes > htile_bytes);
    constexpr auto reader = kGuestBase + 0x400;
    constexpr auto result = kGuestBase + 0x600;
    constexpr auto inside = 8u * width + 8u;
    constexpr auto outside = 23u * width + 8u;
    char backing[] = "/tmp/armgt-htile-stencil.XXXXXX";
    const int fd = mkstemp(backing);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped, 0, 3, backing, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(backing) == 0);
    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    WriteGuestGcn(memory, kFragmentAddress, kFragmentGcn);
    constexpr std::array read_gcn{
        0xe0300000u, 0x80000000u, // Buffer read forces exact S8 materialization.
        0xbf8c0f70u,
        0xe0700000u, 0x80010000u,
        0xbf810000u,
    };
    WriteGuestGcn(memory, reader, read_gcn);
    // The captured HTILE words are zero. Setting raw Z to 1 makes any raw fallback fail GREATER_EQUAL.
    const std::vector<float> stale_z(width * height, 1.0f);
    ARMGT_CHECK(memory.WriteDirect(z, stale_z.data(), z_stride));
    ARMGT_CHECK(memory.WriteDirect(htile, stale_z.data(), alias_bytes));
    const MetalGuestDepthSurface surface{z, width, height, MetalGuestTextureFormat::Depth32, 0};
    const auto layout = DescribeMetalStencilBacking(surface, s8, 1);
    ARMGT_CHECK(layout);
    const auto& mip = layout->mips.front();
    std::vector<std::byte> linear(s8_stride), tiled(s8_stride);
    linear[inside] = std::byte{0x5a};
    linear[outside] = std::byte{0xa5};
    ARMGT_CHECK(layout->Retile(mip, linear, tiled));
    ARMGT_CHECK(memory.WriteDirect(s8, tiled.data(), tiled.size()));

    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.window_width = config.window_height = kExtent;
    if (sample_stencil) config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}},
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, raster.fragment}},
    });
    config.verified_raster_programs.push_back({
        {{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}}, std::nullopt,
    });
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    // The previous depth pass supplies zero HTILE words through the same guest bytes.
    constexpr std::array clear_alias{
        0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(htile >> 8), 0u, std::uint32_t(htile >> 8), 0u,
        (alias_width / 8 - 1) | ((alias_height / 8 - 1) << 11), alias_width * alias_height / 64 - 1,
        0xc0016900u, 0x00bu, 0u,
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x76u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(clear_alias.data(), clear_alias.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    constexpr std::array draw{
        0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(kFragmentAddress >> 8), std::uint32_t(kFragmentAddress >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x1c5u, 9u,
        0xc0016900u, 0x08eu, 0xfu,
        0xc0066900u, 0x318u, std::uint32_t(kScanoutAddress >> 8), 3u, 15u, 0u, 0x828u, 8u,
        0xc0086900u, 0x10u, 0xa0000003u, 0x20000001u, std::uint32_t(z >> 8), std::uint32_t(s8 >> 8),
        std::uint32_t(z >> 8), std::uint32_t(s8 >> 8), 0x478ffu, 0x8fffu,
        0xc0016900u, 0x005u, std::uint32_t(htile >> 8),
        0xc0016900u, 0x2afu, 8u,
        0xc0016900u, 0x00bu, 0u,
        0xc0016900u, 0x000u, 0u,
        0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
        0xc0016900u, 0x200u, 0x7007e7u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    ARMGT_CHECK(memory.GpuWrittenRanges(htile, alias_bytes).empty());
    std::vector<std::uint32_t> htile_words(htile_bytes / sizeof(std::uint32_t), UINT32_MAX);
    ARMGT_CHECK(memory.ReadSubresource(htile, htile_words.data(), htile_bytes, nullptr));
    ARMGT_CHECK(std::ranges::all_of(htile_words, [](auto word) { return word == 0; }));
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 1, false));
    CheckCapturedPixels(backend, {64, 0, 191, 255});
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(z, z_stride) && memory.IsSubresourceGpuWritten(s8, s8_stride));

    if (sample_stencil) {
        // The race post-process shader fetches this S8 plane as an unsigned, red-replicated T#.
        constexpr auto sample_shader = kGuestBase + 0x500;
        constexpr std::array fetch{
            0xbeeb03ffu, 0u,
            0x7e000288u, 0x7e020208u,             // v0 = 8, v1 = s8
            0xf0001100u, 0x00000200u,             // image_load v2, v[0:1], s[0:7]
            0xbf8c0f70u, 0x7e040d02u,             // wait, convert the uint result to float
            0x100404ffu, 0x3b808081u,             // v2 *= 1/255
            0x7e060280u, 0x7e0802f2u,
            0xf800180fu, 0x04030302u, 0xbf810000u,
        };
        WriteGuestGcn(memory, sample_shader, fetch);
        const auto sample = [&](std::uint32_t y, std::uint8_t expected) {
            const std::array commands{
                0xc00d7600u, 0x08u, std::uint32_t(sample_shader >> 8), std::uint32_t(sample_shader >> 40),
                0u, 9u << 1,
                std::uint32_t(s8 >> 8), 0x10100000u, 0x710dc77fu, 0x94000924u, 0x00ffe000u, 0u, 0u, 0u, y,
                0xc0016900u, 0x200u, 0u,
                0xc0016900u, 0x202u, 0x00cc0010u,
                0xc0012d00u, 3u, 2u,
            };
            backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
            ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 1, false));
            CheckCapturedPixels(backend, {expected, 0, 0, 255});
        };
        sample(8, 0);       // The prior GPU pass replaced the CPU seed of 0x5a here.
        sample(23, 0xa5);   // The unmodified stencil texel keeps its unsigned value.
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(z, z_stride));
        return;
    }

    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    constexpr std::array read{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u,
        std::uint32_t(s8), std::uint32_t(s8 >> 32), s8_stride, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    backend.SubmitAsc(1, read.data(), read.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(z, z_stride) && !memory.IsSubresourceGpuWritten(s8, s8_stride));
    bool gpu_owned = true;
    ARMGT_CHECK(memory.ReadSubresource(s8, tiled.data(), tiled.size(), &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(layout->Detile(mip, tiled, linear));
    ARMGT_CHECK(linear[inside] == std::byte{0} && linear[outside] == std::byte{0xa5});

    // Sample the triangle, then rewrite HTILE with a zero clear and sample the same texel again.
    constexpr auto comparison = kGuestBase + 0xa00;
    constexpr std::array compare_shader{
        0x7e0002ffu, std::bit_cast<std::uint32_t>(0.125f),
        0x7e0202ffu, std::bit_cast<std::uint32_t>(8.5f / width),
        0x7e0402ffu, std::bit_cast<std::uint32_t>(8.5f / height),
        0xf0bc0100u, 0x00400400u, // image_sample_c_lz v4, v[0:2], s[0:7], s[8:11]
        0xbf8c0f70u, 0xe0700000u, 0x80030400u, 0xbf810000u,
    };
    WriteGuestGcn(memory, comparison, compare_shader);
    constexpr std::array compare_dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(comparison >> 8), std::uint32_t(comparison >> 40),
        0xc0027602u, 0x212u, 0u, 16u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0107602u, 0x240u, std::uint32_t(z >> 8), (4u << 20) | (7u << 26),
        (width - 1) | ((height - 1) << 14), (9u << 28) | 0x924u, (width - 1) << 13, 0u, 0u, 0u,
        1u << 12, 0u, 0u, 0u, // Nearest, LESS comparison
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const auto sample_depth = [&] {
        float value = -1.0f;
        ARMGT_CHECK(memory.WriteDirect(result, &value, sizeof(value)));
        backend.SubmitAsc(1, compare_dispatch.data(), compare_dispatch.size());
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(memory.ReadNonFaulting(result, &value, sizeof(value)));
        return value;
    };
    ARMGT_CHECK(sample_depth() == 1.0f);
    backend.NotifyGuestWrite(htile, htile_bytes);
    ARMGT_CHECK(memory.WriteDirect(htile, htile_words.data(), htile_bytes));
    ARMGT_CHECK(sample_depth() == 0.0f);
}

void CheckAscUploadReuse() {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x100;
    constexpr auto values = kGuestBase + 0x1000;
    constexpr auto scalar = values + 0x100;
    constexpr auto fence = kGuestBase + 0x200;
    constexpr auto source_bytes = 4u * sizeof(std::uint32_t);
    constexpr std::array gcn{
        0xc0050900u,                           // s_load_dword s10, s[8:9], 0
        0xe0300000u, 0x80000000u,             // buffer_load_dword v0, off, s[0:3]
        0xbf8c0070u,
        0x4a00000au,                           // v_add_i32 v0, vcc, s10, v0
        0xe0700000u, 0x80010000u,             // buffer_store_dword v0, off, s[4:7]
        0xbf810000u,
    };
    char path[] = "/tmp/armgt-asc-upload.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    constexpr auto mapped_bytes = 3 * kPs4PageSize;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped_bytes, 0, 3, path, false) == Status::Ok);
    constexpr auto mirror = kGuestBase + mapped_bytes;
    ARMGT_CHECK(memory.MapRegion(1, mirror, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    WriteGuestGcn(memory, shader, gcn);

    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.defer_private_ace_releases = true;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    std::array<std::uint32_t, 6> expected{};
    std::uint32_t releases = 0;
    std::uint32_t expected_pipe = 0;
    bool retry_irq = true;
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        decltype(expected) actual{};
        std::uint64_t completed = 0;
        ARMGT_CHECK(pipe == expected_pipe && memory.ReadNonFaulting(fence, &completed, sizeof(completed)) && completed == 1);
        ARMGT_CHECK(memory.ReadNonFaulting(values, actual.data(), sizeof(actual)) && actual == expected);
        if (retry_irq) {
            retry_irq = false;
            // A full reverse ring retries only the IRQ. Replaying the writeback would erase this word.
            expected.back() = 0xfaceu;
            ARMGT_CHECK(memory.WriteDirect(values + sizeof(actual) - sizeof(actual.back()),
                                           &expected.back(), sizeof(actual.back())));
            return false;
        }
        ++releases;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 128);
    backend.MapComputeQueue(1, 1, kGuestBase + 0x800, kGuestBase + 0x304, 128);
    constexpr auto bind_and_dispatch = [](std::uint64_t input, std::uint64_t output, std::uint64_t constant,
                                          std::uint32_t input_bytes) {
        return std::array{
            0xc00a7602u, 0x240u,
            std::uint32_t(input), std::uint32_t(input >> 32), input_bytes, 0u,
            std::uint32_t(output), std::uint32_t(output >> 32), std::uint32_t(source_bytes), 0u,
            std::uint32_t(constant), std::uint32_t(constant >> 32),
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
    };
    // ACE reads only the first dword. An unrelated GPU write in the declared input
    // range must stay GPU-owned while the dependent dispatch and release complete.
    constexpr auto first = bind_and_dispatch(values, values + 4, scalar, 2 * kPs4PageSize);
    memory.MarkGpuWritten(values + kPs4PageSize, sizeof(std::uint32_t));
    constexpr auto mirrored_result = mirror + (values - kGuestBase) + 4;
    std::vector<std::uint32_t> commands{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 10u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
    };
    commands.insert(commands.end(), first.begin(), first.end());
    const auto second_offset = commands.size();
    constexpr std::array release{
        0xc0054902u, 0x3862fu, 0x42000000u, std::uint32_t(fence), std::uint32_t(fence >> 32), 1u, 0u,
    };

    for (const auto value : {7u, 42u, 65u}) {
        // Exercise the ordinary dependency and each aliased reader independently.
        const bool alias_buffer = expected_pipe == 1;
        const bool alias_scalar = expected_pipe == 3;
        const auto second = bind_and_dispatch(alias_buffer ? mirrored_result : values + 4, values + 8,
            alias_buffer ? scalar : alias_scalar ? mirrored_result : values + 4, source_bytes);
        commands.resize(second_offset);
        commands.insert(commands.end(), second.begin(), second.end());
        commands.insert(commands.end(), release.begin(), release.end());
        const auto before_release = releases;
        const std::array initial{value, 0x44u, 0x55u, 0x66u, 0x77u, 0x88u};
        expected = initial;
        const std::uint32_t add = value + 3;
        const std::uint32_t zero = 0;
        ARMGT_CHECK(memory.WriteDirect(values, initial.data(), sizeof(initial)));
        ARMGT_CHECK(memory.WriteDirect(scalar, &add, sizeof(add)));
        ARMGT_CHECK(memory.WriteDirect(fence, &zero, sizeof(zero)));
        // The second dispatch reads the first write through both its V# and scalar table.
        expected[1] = value + add;
        expected[2] = expected[1] + (alias_buffer ? add : expected[1]);
        backend.SubmitAsc(expected_pipe == 0 ? 1 : 2, commands.data(), commands.size());
        std::uint32_t pending_fence = 1;
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &pending_fence, sizeof(pending_fence)) && pending_fence == 0);
        ARMGT_CHECK(releases == before_release);
        if (expected_pipe == 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!releases && std::chrono::steady_clock::now() < deadline) {
                backend.PollCompletions();
                std::this_thread::yield();
            }
        } else if (expected_pipe == 1) {
            backend.UnmapComputeQueue(2);
            backend.MapComputeQueue(3, 1, kGuestBase + 0x800, kGuestBase + 0x304, 128);
        } else {
            constexpr auto src = values + 8, dst = scalar + 8;
            constexpr std::array dma{
                0xc0055000u, 0u, std::uint32_t(src), std::uint32_t(src >> 32),
                std::uint32_t(dst), std::uint32_t(dst >> 32), 4u,
            };
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            std::uint32_t copied = 0;
            ARMGT_CHECK(memory.ReadNonFaulting(dst, &copied, sizeof(copied)) && copied == expected[2]);
        }
        ARMGT_CHECK(releases == before_release + 1);
        expected_pipe = expected_pipe == 0 ? 1 : 3;
    }
    ARMGT_CHECK(releases == 3 && backend.GetTelemetry().compute_dispatches_encoded == 6);
    ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == 6);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(values + kPs4PageSize, sizeof(std::uint32_t)));
}

void CheckConcurrentAceDispatches(bool concurrent) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x100;
    constexpr auto label = kGuestBase + 0x200;
    constexpr auto a = kGuestBase + 0x1000;
    constexpr auto b = a + 256;
    char path[] = "/tmp/armgt-ace-dispatch.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    close(fd);
    ARMGT_CHECK(unlink(path) == 0);
    constexpr std::array increment{
        0xe0300000u, 0x80000000u, 0xbf8c0070u,
        0x4a000081u, 0xe0700000u, 0x80000000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, increment);
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = true;
    config.concurrent_ace_dispatches = concurrent;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.uma_small_buffers = true;
    bool next_doorbell = false;
    std::array<unsigned, 2> interrupts{};
    config.compute_doorbell_pending = [&] { return next_doorbell; };
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        ARMGT_CHECK(pipe < interrupts.size());
        ++interrupts[pipe];
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 2048);
    std::vector<std::uint32_t> words{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
    };
    // Alternate disjoint views in one UMA mapping. Each increment after
    // the first pair depends on the dispatch two steps before it.
    constexpr unsigned pairs = 24;
    for (unsigned i = 0; i < pairs; ++i) {
        for (auto address : {a, b}) {
            words.insert(words.end(), {
                0xc0047602u, 0x240u, std::uint32_t(address), std::uint32_t(address >> 32), 4u, 0u,
                0xc0031502u, 1u, 1u, 1u, 1u,
            });
        }
    }
    words.insert(words.end(), {
        // A CPU-published timestamp followed by a GPU-eligible low word.
        // Publishing the low word early would let the timestamp overwrite it.
        0xc0054902u, 0x3862fu, 0x60000000u, std::uint32_t(label), std::uint32_t(label >> 32), 0u, 0u,
        0xc0054902u, 0x3862fu, 0x20000000u, std::uint32_t(label), std::uint32_t(label >> 32), 45u, 0u,
    });
    backend.SubmitAsc(1, words.data(), words.size());
    backend.SynchronizeGuestMemory();
    backend.PollCompletions();
    const auto stats = backend.GetTelemetry();
    ARMGT_CHECK(stats.ace_queues_failed == 0 && stats.compute_dispatches_encoded == 2 * pairs);
    ARMGT_CHECK(stats.ace_batches_submitted > 0);
    ARMGT_CHECK((stats.ace_independent_dispatches != 0) == concurrent);
    ARMGT_CHECK((stats.ace_dispatch_barriers != 0) == concurrent);
    const auto read = [&](std::uint64_t address) {
        std::uint32_t word = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &word, sizeof(word)));
        return word;
    };
    ARMGT_CHECK(read(label) == 45 && read(a) == pairs && read(b) == pairs);
    ARMGT_CHECK(read(label + 4) != 0);

    // Consecutive doorbells on two virtual queues share an encoder. The
    // third launch aliases the first even though it comes from a peer.
    backend.MapComputeQueue(1, 1, kGuestBase + 0x3000, kGuestBase + 0x304, 128);
    constexpr std::uint32_t graphics_queue = 0;
    auto one = [&](std::uint32_t queue_id, std::uint64_t address, std::uint64_t args = 0) {
        std::vector<std::uint32_t> packet{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(address), std::uint32_t(address >> 32), 4u, 0u,
        };
        if (args) {
            packet.insert(packet.end(), {0xc0021602u, std::uint32_t(args), std::uint32_t(args >> 32), 1u});
        } else {
            packet.insert(packet.end(), {0xc0031502u, 1u, 1u, 1u, 1u});
        }
        if (queue_id == graphics_queue) {
            backend.SubmitGfx(packet.data(), packet.size(), nullptr, 0);
        } else {
            backend.SubmitAsc(queue_id, packet.data(), packet.size());
        }
    };
    backend.SetDeferComputeFlush(true);
    one(1, a);
    one(2, b);
    one(2, a);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto combined = backend.GetTelemetry();
    ARMGT_CHECK(combined.ace_queues_failed == 0);
    ARMGT_CHECK(combined.compute_dispatches_encoded == stats.compute_dispatches_encoded + 3);
    ARMGT_CHECK(combined.ace_independent_dispatches == stats.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(combined.ace_dispatch_barriers == stats.ace_dispatch_barriers + unsigned(concurrent));
    ARMGT_CHECK(read(a) == pairs + 2 && read(b) == pairs + 1);

    // A satisfied CPU label admits the next launch. Keep tracking the
    // earlier dispatches across the poll so the second write to a is ordered.
    const auto wait_for = [&](std::uint32_t expected) {
        std::array packet{
            0xc0053c02u, 0x13u, std::uint32_t(label), std::uint32_t(label >> 32), expected, ~0u, 10u,
        };
        backend.SubmitAsc(2, packet.data(), packet.size());
    };
    backend.SetDeferComputeFlush(true);
    one(1, a);
    wait_for(45);
    one(2, b);
    wait_for(45);
    one(2, a);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto ready = backend.GetTelemetry();
    ARMGT_CHECK(ready.ace_queues_failed == 0 && ready.compute_dispatches_encoded == combined.compute_dispatches_encoded + 3);
    ARMGT_CHECK(ready.ace_independent_dispatches == combined.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(ready.ace_dispatch_barriers == combined.ace_dispatch_barriers + unsigned(concurrent));
    ARMGT_CHECK(read(a) == pairs + 4 && read(b) == pairs + 2);

    // A release from a peer in the open batch must still order disjoint work.
    std::array release{
        0xc0054902u, 0x3862fu, 0x20000000u, std::uint32_t(label), std::uint32_t(label >> 32), 46u, 0u,
    };
    backend.SetDeferComputeFlush(true);
    one(1, a);
    backend.SubmitAsc(1, release.data(), release.size());
    wait_for(46);
    one(2, b);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto ordered = backend.GetTelemetry();
    ARMGT_CHECK(ordered.ace_queues_failed == 0 && ordered.compute_dispatches_encoded == ready.compute_dispatches_encoded + 2);
    ARMGT_CHECK(ordered.ace_independent_dispatches == ready.ace_independent_dispatches);
    ARMGT_CHECK(read(label) == 46 && read(a) == pairs + 5 && read(b) == pairs + 3);

    // Three consumers all wait for the same release. The first is ordered
    // after its producer. The second can run with it, the third aliases it.
    release[5] = 47;
    backend.SetDeferComputeFlush(true);
    one(1, a);
    backend.SubmitAsc(1, release.data(), release.size());
    for (const auto address : {b, a, b}) {
        wait_for(47);
        one(2, address);
    }
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto shared = backend.GetTelemetry();
    ARMGT_CHECK(shared.ace_queues_failed == 0 && shared.compute_dispatches_encoded == ordered.compute_dispatches_encoded + 4);
    ARMGT_CHECK(shared.ace_independent_dispatches == ordered.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(shared.ace_dispatch_barriers == ordered.ace_dispatch_barriers + 2 * unsigned(concurrent));
    ARMGT_CHECK(read(label) == 47 && read(a) == pairs + 7 && read(b) == pairs + 5);

    // Both IRQs are still delivered when the first doorbell sees the
    // second in the ring. Disjoint launches don't consume each other's label.
    backend.SetDeferComputeFlush(true);
    one(1, a);
    next_doorbell = true;
    release[2] = 0x42000000u;
    release[5] = 48;
    backend.SubmitAsc(1, release.data(), release.size());
    next_doorbell = false;
    one(2, b);
    release[3] = std::uint32_t(label + 8);
    release[5] = 49;
    backend.SubmitAsc(2, release.data(), release.size());
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    backend.PollCompletions();
    const auto ring = backend.GetTelemetry();
    ARMGT_CHECK(ring.ace_queues_failed == 0 && ring.compute_dispatches_encoded == shared.compute_dispatches_encoded + 2);
    ARMGT_CHECK(ring.ace_batches_submitted == shared.ace_batches_submitted + 1);
    ARMGT_CHECK(ring.ace_independent_dispatches == shared.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(interrupts[0] == 1 && interrupts[1] == 1);
    ARMGT_CHECK(read(label) == 48 && read(label + 8) == 49);
    ARMGT_CHECK(read(a) == pairs + 8 && read(b) == pairs + 6);

    // Both queues consume the same indirect dimensions. The first pair
    // uses a CPU snapshot. The second pair depends on a pending GPU write
    // and must finish reading the arguments before the next write.
    constexpr auto args = b + 256;
    constexpr std::array dims{1u, 1u, 1u};
    ARMGT_CHECK(memory.WriteDirect(args, dims.data(), sizeof(dims)));
    backend.SetDeferComputeFlush(true);
    one(1, a, args);
    one(2, b, args);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto snapshot = backend.GetTelemetry();
    ARMGT_CHECK(snapshot.ace_queues_failed == 0 && snapshot.compute_dispatches_encoded == ring.compute_dispatches_encoded + 2);
    ARMGT_CHECK(snapshot.ace_independent_dispatches == ring.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(snapshot.ace_dispatch_barriers == ring.ace_dispatch_barriers);
    ARMGT_CHECK(read(a) == pairs + 9 && read(b) == pairs + 7);

    constexpr std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(args, &zero, sizeof(zero)));
    backend.SetDeferComputeFlush(true);
    one(1, args);
    one(1, a, args);
    one(2, b, args);
    one(2, args);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto indirect = backend.GetTelemetry();
    ARMGT_CHECK(indirect.ace_queues_failed == 0 && indirect.compute_dispatches_encoded == snapshot.compute_dispatches_encoded + 4);
    ARMGT_CHECK(indirect.ace_independent_dispatches == snapshot.ace_independent_dispatches + unsigned(concurrent));
    ARMGT_CHECK(indirect.ace_dispatch_barriers == snapshot.ace_dispatch_barriers + 2 * unsigned(concurrent));
    ARMGT_CHECK(read(a) == pairs + 10 && read(b) == pairs + 8 && read(args) == 2);

    // Two queues read the last aligned block of a mapping through open-ended
    // descriptors. A writer to that block must separate both groups.
    constexpr auto copy = kGuestBase + 0x800;
    constexpr auto page = kGuestBase + 3 * kPs4PageSize;
    constexpr auto input = page + 256;
    constexpr auto tail = page + kPs4PageSize - 16;
    char source_path[] = "/tmp/armgt-ace-input.XXXXXX";
    const int source_fd = mkstemp(source_path);
    ARMGT_CHECK(source_fd >= 0 && ftruncate(source_fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, page, kPs4PageSize, 0, 3, source_path, false) == Status::Ok);
    ARMGT_CHECK(close(source_fd) == 0 && unlink(source_path) == 0);
    constexpr std::array copy_tail{
        0xe0300000u, 0x08000000u, 0xbf8c0f70u, // buffer_load_dword v0, off, s[0:3], s8
        0xe0700000u, 0x80010000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, copy, copy_tail);
    constexpr std::uint32_t marker = 127;
    ARMGT_CHECK(memory.WriteDirect(tail, &marker, sizeof(marker)));
    const auto copy_last = [&](std::uint32_t queue_id, std::uint64_t output) {
        std::array packet{
            0xc0027602u, 0x20cu, std::uint32_t(copy >> 8), std::uint32_t(copy >> 40),
            0xc0027602u, 0x212u, 0u, 9u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0097602u, 0x240u, std::uint32_t(input), std::uint32_t(input >> 32), ~0u, 0u,
            std::uint32_t(output), std::uint32_t(output >> 32), 4u, 0u, std::uint32_t(tail - input),
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        backend.SubmitAsc(queue_id, packet.data(), packet.size());
    };
    backend.SetDeferComputeFlush(true);
    copy_last(1, a);
    copy_last(2, b);
    one(2, tail);
    copy_last(1, a + 32);
    copy_last(2, b + 32);
    backend.SetDeferComputeFlush(false);
    backend.PollCompletions();
    backend.SynchronizeGuestMemory();
    const auto bounded = backend.GetTelemetry();
    ARMGT_CHECK(bounded.ace_queues_failed == 0 && bounded.compute_dispatches_encoded == indirect.compute_dispatches_encoded + 5);
    ARMGT_CHECK(read(a) == marker && read(b) == marker && read(tail) == marker + 1);
    ARMGT_CHECK(read(a + 32) == marker + 1 && read(b + 32) == marker + 1);
    ARMGT_CHECK(bounded.ace_independent_dispatches == indirect.ace_independent_dispatches + 2 * unsigned(concurrent));
    ARMGT_CHECK(bounded.ace_dispatch_barriers == indirect.ace_dispatch_barriers + 2 * unsigned(concurrent));

    // The descriptor covers four words but this shader only loads word zero.
    // A write to word one may overlap execution. A write to zero must finish first.
    constexpr auto constants = tail - 0x40;
    constexpr auto first_word = kGuestBase + 0xa00;
    constexpr std::array copy_first{
        0xe0300000u, 0x80000000u, 0xbf8c0f70u, // buffer_load_dword v0, off, s[0:3], 0
        0xe0700000u, 0x80010000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, first_word, copy_first);
    const std::array read_first{
        0xc0027602u, 0x20cu, std::uint32_t(first_word >> 8), std::uint32_t(first_word >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(constants), std::uint32_t(constants >> 32), 16u, 0u,
        std::uint32_t(a), std::uint32_t(a >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    for (auto address : {constants + 4, constants}) {
        const auto before = backend.GetTelemetry();
        const auto old = read(constants);
        backend.SetDeferComputeFlush(true);
        one(2, address);
        backend.SubmitAsc(1, read_first.data(), read_first.size());
        backend.SetDeferComputeFlush(false);
        backend.PollCompletions();
        backend.SynchronizeGuestMemory();
        const auto after = backend.GetTelemetry();
        ARMGT_CHECK(after.ace_queues_failed == 0);
        ARMGT_CHECK(after.compute_dispatches_encoded == before.compute_dispatches_encoded + 2);
        ARMGT_CHECK(read(a) == old + unsigned(address == constants));
        ARMGT_CHECK(after.ace_independent_dispatches ==
                    before.ace_independent_dispatches + unsigned(concurrent && address != constants));
        ARMGT_CHECK(after.ace_dispatch_barriers ==
                    before.ace_dispatch_barriers + unsigned(concurrent && address == constants));
    }

    // Two workgroups read two adjacent words through an open-ended V#.
    // A larger dispatch using the same pipeline must see the third write.
    constexpr auto by_group = kGuestBase + 0xb00;
    constexpr std::array copy_group{
        0x8f088208u, // s_lshl_b32 s8, s8, 2
        0xe0300000u, 0x08000000u, 0xbf8c0f70u,
        0xe0700000u, 0x08010000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, by_group, copy_group);
    std::array<std::uint32_t, 4> expected{5, 6, 7, 8};
    ARMGT_CHECK(memory.WriteDirect(constants, expected.data(), sizeof(expected)));
    for (unsigned count : {2, 4, 2}) {
        const std::array read_groups{
            0xc0027602u, 0x20cu, std::uint32_t(by_group >> 8), std::uint32_t(by_group >> 40),
            0xc0027602u, 0x212u, 0u, (8u << 1) | (1u << 7), 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0087602u, 0x240u, std::uint32_t(constants), std::uint32_t(constants >> 32), ~0u, 0u,
            std::uint32_t(a), std::uint32_t(a >> 32), 16u, 0u,
            0xc0031502u, count, 1u, 1u, 1u,
        };
        const auto before = backend.GetTelemetry();
        backend.SetDeferComputeFlush(true);
        one(2, constants + 8);
        backend.SubmitAsc(1, read_groups.data(), read_groups.size());
        backend.SetDeferComputeFlush(false);
        backend.PollCompletions();
        backend.SynchronizeGuestMemory();
        const auto after = backend.GetTelemetry();
        ++expected[2];
        ARMGT_CHECK(after.ace_queues_failed == 0);
        ARMGT_CHECK(after.compute_dispatches_encoded == before.compute_dispatches_encoded + 2);
        for (unsigned i = 0; i < count; ++i) ARMGT_CHECK(read(a + 4 * i) == expected[i]);
        ARMGT_CHECK(after.ace_independent_dispatches ==
                    before.ace_independent_dispatches + unsigned(concurrent && count == 2));
        ARMGT_CHECK(after.ace_dispatch_barriers ==
                    before.ace_dispatch_barriers + unsigned(concurrent && count == 4));
    }

    // The full-size copy can stay on ACE. The four-byte fill that follows
    // must use the CPU and cannot overwrite the blit's source prematurely.
    constexpr auto src = page + kPs4PageSize - 256;
    constexpr auto dst = kGuestBase + 0x1800;
    for (unsigned i = 0; i != 8; ++i) {
        const auto old = read(tail);
        const auto next = old + 0x10203u;
        const std::array packet{
            0xc0055002u, 0u, std::uint32_t(src), std::uint32_t(src >> 32),
            std::uint32_t(dst), std::uint32_t(dst >> 32), 256u,
            0xc0055002u, 2u << 29, next, 0u,
            std::uint32_t(tail), std::uint32_t(tail >> 32), 4u,
        };
        backend.SubmitAsc(1, packet.data(), packet.size());
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(read(dst + (tail - src)) == old);
        ARMGT_CHECK(read(tail) == next);
    }
    // Both sides of an ACE blit can be consumed on the graphics queue.
    // The source must not change early and the increment of the destination
    // must use the value copied by the blit. No CPU fence between submissions.
    constexpr auto blit_dst = page + 0x800;
    constexpr std::array blit{
        0xc0055002u, 0u, std::uint32_t(src), std::uint32_t(src >> 32),
        std::uint32_t(blit_dst), std::uint32_t(blit_dst >> 32), 256u,
    };
    const auto dispatches = backend.GetTelemetry().compute_dispatches_encoded;
    constexpr unsigned copies = 128;
    for (unsigned i = 0; i != copies; ++i) {
        const auto old = read(tail);
        // The previous increment made source and destination equal. Give the
        // latter a distinct value to catch missing copies and premature reads.
        const auto initial = ~old;
        ARMGT_CHECK(memory.WriteDirect(blit_dst + (tail - src), &initial, sizeof(initial)));
        backend.SubmitAsc(1, blit.data(), blit.size());
        one(graphics_queue, tail);
        one(graphics_queue, blit_dst + (tail - src));
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(read(tail) == old + 1);
        ARMGT_CHECK(read(blit_dst + (tail - src)) == old + 1);
    }
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == dispatches + 2 * copies);
    ARMGT_CHECK(backend.GetTelemetry().ace_queues_failed == 0);

    // Mapping a disjoint slot must leave this live Metal view usable.
    // Replacing its own slot at the same guest address must bind new bytes.
    constexpr auto neighbor = page + 2 * kPs4PageSize;
    char backing[] = "/tmp/armgt-ace-remap.XXXXXX";
    const int replacement = mkstemp(backing);
    ARMGT_CHECK(replacement >= 0 && ftruncate(replacement, 2 * kPs4PageSize) == 0);
    const auto windows = backend.GetTelemetry().uma_nocopy_buffers_created;
    const auto value = read(tail);
    ARMGT_CHECK(windows > 0);
    ARMGT_CHECK(memory.MapRegion(2, neighbor, kPs4PageSize, 0, 3, backing, false) == Status::Ok);
    backend.NotifyMemoryMappingChanged(neighbor, kPs4PageSize);
    one(graphics_queue, tail);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(tail) == value + 1);
    const auto after_neighbor = backend.GetTelemetry().uma_nocopy_buffers_created;

    backend.NotifyMemoryMappingChanged(page, kPs4PageSize);
    ARMGT_CHECK(memory.MapRegion(1, page, kPs4PageSize, kPs4PageSize, 3, backing, false) == Status::Ok);
    ARMGT_CHECK(close(replacement) == 0 && unlink(backing) == 0);
    ARMGT_CHECK(read(tail) == 0);
    one(graphics_queue, tail);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(read(tail) == 1);
    ARMGT_CHECK(after_neighbor == windows);
    ARMGT_CHECK(backend.GetTelemetry().uma_nocopy_buffers_created > after_neighbor);
}

void CheckAceReleaseBeforeWriteback(bool block_first_irq, bool separate_batches = false) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x100;
    constexpr auto first = kGuestBase + 0x200;
    constexpr auto last = first + 8;
    constexpr auto direct = kGuestBase + 0x1000;
    constexpr auto staged = direct + 256;
    char path[] = "/tmp/armgt-ace-writeback.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array increment{
        0xe0300000u, 0x80000000u, 0xbf8c0070u,
        0x4a000081u, 0xe0700000u, 0x80000000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, increment);
    const auto read = [&](std::uint64_t address) {
        std::uint32_t word = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &word, sizeof(word)));
        return word;
    };
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    config.uma_small_buffers = false;
    bool another = true;
    config.compute_doorbell_pending = [&] { return another; };
    unsigned interrupts = 0;
    bool accept = !block_first_irq;
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        ARMGT_CHECK(pipe == 0 && read(direct) == 1);
        if (block_first_irq && !interrupts) {
            ARMGT_CHECK(read(last) == 0 && read(first) == (accept ? 33 : 11));
            if (!accept) return false;
        } else {
            ARMGT_CHECK(read(first) == (block_first_irq ? 33 : 11));
            ARMGT_CHECK(read(staged) == 1 && read(last) == 22);
        }
        ++interrupts;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 128);
    backend.MapComputeQueue(0, 1, kGuestBase + 0x800, kGuestBase + 0x304, 128);
    // The first queue writes a UMA buffer. Its fence rides on the open batch.
    // The next queue adds a four-byte CPU writeback and a terminating interrupt.
    const auto submit = [&](unsigned q, std::uint64_t address, unsigned bytes, std::uint64_t label,
                            std::uint32_t value, bool irq) {
        const std::array packet{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(address), std::uint32_t(address >> 32), bytes, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0054902u, 0x3862fu, irq ? 0x22000000u : 0x20000000u,
            std::uint32_t(label), std::uint32_t(label >> 32), value, 0u,
        };
        backend.SubmitAsc(q, packet.data(), packet.size());
    };
    backend.SetDeferComputeFlush(true);
    // A separate GPU-only batch must not bypass an earlier batch stalled on IRQ delivery.
    another = !separate_batches;
    submit(1, direct, 16, first, 11, block_first_irq);
    another = false;
    submit(2, staged, separate_batches ? 16 : 4, last, 22, true);
    backend.SetDeferComputeFlush(false);
    backend.SynchronizeGuestMemory();
    backend.PollCompletions();
    if (block_first_irq) {
        ARMGT_CHECK(interrupts == 0 && read(first) == 11 && read(last) == 0);
        // A retry only publishes the interrupt. The guest may already have reused the label.
        constexpr std::uint32_t updated = 33;
        ARMGT_CHECK(memory.WriteDirect(first, &updated, sizeof(updated)));
        accept = true;
        backend.PollCompletions();
    }
    ARMGT_CHECK(backend.GetTelemetry().ace_queues_failed == 0);
    ARMGT_CHECK(read(last) == 22 && interrupts == 1 + unsigned(block_first_irq));
}

void CheckInteriorAceRelease(bool block_first_irq) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x100;
    constexpr auto label = kGuestBase + 0x200;
    constexpr auto previous = kGuestBase + 0x208;
    constexpr auto value = kGuestBase + 0x1000;
    constexpr auto copy = kGuestBase + 0x1100;
    constexpr auto admitted_copy = kGuestBase + 0x1104;
    char path[] = "/tmp/armgt-interior-release.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(unlink(path) == 0);
    constexpr std::array increment{
        0xe0300000u, 0x80000000u, 0xbf8c0070u,
        0x4a000081u, 0xe0700000u, 0x80000000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, increment);
    const auto word = [&](std::uint64_t address) {
        std::uint32_t result = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &result, sizeof(result)));
        return result;
    };
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.defer_private_ace_releases = true;
    if (block_first_irq) config.compile_compute_program = CompileColdComputeProgram;
    unsigned vblank_attempts = 0;
    config.publish_vblank = [&] {
        if (++vblank_attempts == 1) {
            ARMGT_CHECK(word(label) == 0 && word(value) == 0);
            return false;
        }
        return true;
    };
    bool accept_irq = !block_first_irq;
    unsigned interrupts = 0;
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        ARMGT_CHECK(pipe == 0 && word(label) == interrupts + 1 && word(value) == interrupts + 1);
        if (interrupts == 1) ARMGT_CHECK(word(copy) == 1 && word(previous) == 1 && word(admitted_copy) == 1);
        if (!accept_irq) return false;
        ++interrupts;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 128);
    // Queue a graphics read at the first release and an independent ACE read on a second pipe.
    constexpr std::array graphics{
        0xc0053c00u, 0x13u, std::uint32_t(label), std::uint32_t(label >> 32), 1u, ~0u, 10u,
        0xc0055000u, 0u, std::uint32_t(value), std::uint32_t(value >> 32),
        std::uint32_t(copy), std::uint32_t(copy >> 32), 4u,
    };
    backend.SubmitGfx(graphics.data(), graphics.size(), nullptr, 0);
    backend.MapComputeQueue(1, 1, kGuestBase + 0x800, kGuestBase + 0x304, 128);
    constexpr std::array peer{
        0xc0053c02u, 0x13u, std::uint32_t(label), std::uint32_t(label >> 32), 1u, ~0u, 10u,
        0xc0055002u, 0u, std::uint32_t(value), std::uint32_t(value >> 32),
        std::uint32_t(previous), std::uint32_t(previous >> 32), 4u,
    };
    backend.SubmitAsc(2, peer.data(), peer.size());
    constexpr std::array sequence{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 4u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0047602u, 0x240u, std::uint32_t(value), std::uint32_t(value >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x42000000u, std::uint32_t(label), std::uint32_t(label >> 32), 1u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x42000000u, std::uint32_t(label), std::uint32_t(label >> 32), 2u, 0u,
    };
    ARMGT_CHECK(backend.VideoOutOpen() == 1);
    backend.SubmitAsc(1, sequence.data(), sequence.size());
    ARMGT_CHECK(vblank_attempts == 1);
    ARMGT_CHECK(word(label) == 0 && word(copy) == 0 && word(previous) == 0);
    constexpr auto root = kGuestBase + 0xc00;
    auto staged = graphics;
    staged[11] = std::uint32_t(admitted_copy);
    staged[12] = std::uint32_t(admitted_copy >> 32);
    ARMGT_CHECK(memory.WriteDirect(root, staged.data(), sizeof(staged)));
    const CmdBufDesc desc{.dcb_gpu_addr = root, .dcb_size_bytes = sizeof(staged)};
    const auto mode = backend.PrepareGraphicsIngress({&desc, 1}, true);
    ARMGT_CHECK(mode == GraphicsSubmissionMode::DeferRoot);
    const auto* root_words = reinterpret_cast<const std::uint32_t*>(memory.TranslateConst(root, sizeof(staged)));
    ARMGT_CHECK(root_words);
    backend.SubmitGfx(root_words, staged.size(), nullptr, 0, root, mode);
    ARMGT_CHECK(word(label) == 0 && word(admitted_copy) == 0);
    staged.fill(0xffffffffu);
    ARMGT_CHECK(memory.WriteDirect(root, staged.data(), sizeof(staged)));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((word(copy) == 0 || word(previous) == 0 || word(admitted_copy) == 0) &&
           std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        std::this_thread::yield();
    }
    ARMGT_CHECK(word(copy) == 1 && word(previous) == 1 && word(admitted_copy) == 1);
    if (block_first_irq) ARMGT_CHECK(word(value) == 1 && interrupts == 0);
    accept_irq = true;
    if (block_first_irq) {
        // The VM barrier must finish the runnable tail before this backing can be unmapped.
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(memory.UnmapRegion(0) == Status::Ok);
        std::uint32_t stored = 0;
        ARMGT_CHECK(pread(fd, &stored, sizeof(stored), value - kGuestBase) == sizeof(stored) && stored == 2);
    } else {
        while (interrupts < 2 && std::chrono::steady_clock::now() < deadline) {
            backend.PollCompletions();
            std::this_thread::yield();
        }
        ARMGT_CHECK(word(label) == 2 && word(value) == 2);
    }
    ARMGT_CHECK(interrupts == 2 && vblank_attempts >= 2 && close(fd) == 0);
}

enum class ComputeSpecialization { Current, StaleOnce, StaleUntilYield, StaleCachePair, AlwaysStale, AwaitInput, MissingInput, CompileError };

void CheckNullComputeOutputs(ComputeSpecialization mode = ComputeSpecialization::Current,
                             std::array<std::uint32_t, 4> inactive = {}) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x100;
    constexpr auto fence = kGuestBase + 0x200;
    constexpr auto value = kGuestBase + 0x1000;
    constexpr std::array gcn{
        0x7e000281u,                            // v_mov_b32 v0, 1
        0xe0700000u, 0x80000000u,              // buffer_store_dword v0, off, s[0:3]
        0xe0700000u, 0x80010000u,              // buffer_store_dword v0, off, s[4:7]
        0xbf810000u,
    };
    char path[] = "/tmp/armgt-null-compute.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    WriteGuestGcn(memory, shader, gcn);
    const auto read = [&](std::uint64_t address) {
        std::uint32_t result = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &result, sizeof(result)));
        return result;
    };
    std::uint32_t interrupts = 0;
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    unsigned lookups = 0;
    constexpr auto table = kGuestBase + 0x2040;
    constexpr std::uint32_t ready = 0x1234abcd;
    const bool late_input = mode == ComputeSpecialization::AwaitInput || mode == ComputeSpecialization::MissingInput;
    if (late_input || mode == ComputeSpecialization::CompileError) {
        if (late_input) memory.MarkGpuWritten(table, sizeof(ready));
        config.compile_compute_program = [&](const GuestMemoryMap& map, const MetalGuestComputeDispatch& dispatch,
                                              std::string& err, const MetalShaderInputReader& reader)
                                              -> std::optional<MetalVerifiedComputeProgram> {
            ++lookups;
            if (mode == ComputeSpecialization::CompileError) {
                err = "Unrelated compiler error";
                return std::nullopt;
            }
            std::uint32_t descriptor = 0;
            if (!reader(table, std::as_writable_bytes(std::span{&descriptor, 1}))) {
                err = "Descriptor awaiting publication";
                return std::nullopt;
            }
            ARMGT_CHECK(descriptor == ready);
            return CompileMetalComputeProgram(map, dispatch, err, reader);
        };
    } else if (mode != ComputeSpecialization::Current) {
        config.compile_compute_program = [&](const GuestMemoryMap& map, MetalGuestComputeDispatch dispatch,
                                              std::string& err, const MetalShaderInputReader& reader) {
            // Return a real specialization for an earlier descriptor. It must
            // never run with the current descriptor or publish an extra release.
            if (++lookups == 1 || mode == ComputeSpecialization::AlwaysStale ||
                ((mode == ComputeSpecialization::StaleUntilYield || mode == ComputeSpecialization::StaleCachePair) && lookups == 2)) {
                dispatch.user_data[1] |= 4u << 16;
                dispatch.user_data[2] = 1u;
            }
            auto result = CompileMetalComputeProgram(map, dispatch, err, reader);
            if (mode == ComputeSpecialization::StaleCachePair && lookups <= 2 && result) {
                // Both quick matches accept, but actual writable descriptor validation fails.
                auto& program = result->stage.program;
                program.user_registers.clear();
                program.matches_specialization = [](const auto&, const auto&) { return true; };
            }
            return result;
        };
    }
    config.defer_private_ace_releases = true;
    const bool skipped = mode == ComputeSpecialization::MissingInput || mode == ComputeSpecialization::CompileError ||
                         mode == ComputeSpecialization::AlwaysStale;
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        ARMGT_CHECK(pipe == 0 && read(fence) == interrupts + 1 && read(value) == (skipped ? 0u : 1u));
        ++interrupts;
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x400, kGuestBase + 0x300, 128);
    // A dispatch that can't run is left out. The queue goes on and signals both fences.
    const auto check_skipped = [&](auto limit) {
        while (interrupts < 2 && std::chrono::steady_clock::now() < limit) {
            backend.PollCompletions();
            std::this_thread::yield();
        }
        const auto stats = backend.GetTelemetry();
        ARMGT_CHECK(interrupts == 2 && read(fence) == 2 && read(value) == 0);
        ARMGT_CHECK(!stats.ace_queues_failed && stats.compute_dispatches_skipped == 2);
        ARMGT_CHECK(!stats.compute_inputs_recovered && !stats.compute_dispatches_encoded);
    };
    const std::array commands{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        // The first dispatch has one valid output. The second has only null outputs.
        0xc0087602u, 0x240u, std::uint32_t(value), std::uint32_t(value >> 32), 4u, 0u,
        inactive[0], inactive[1], inactive[2], inactive[3],
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x23000000u, std::uint32_t(fence), std::uint32_t(fence >> 32), 1u, 0u,
        0xc0047602u, 0x240u, 0u, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x23000000u, std::uint32_t(fence), std::uint32_t(fence >> 32), 2u, 0u,
    };
    backend.SubmitAsc(1, commands.data(), commands.size());
    if (inactive[2]) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!interrupts && !backend.GetTelemetry().ace_queues_failed &&
               std::chrono::steady_clock::now() < limit) backend.PollCompletions();
        ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed && interrupts > 0);
    }
    if (late_input || mode == ComputeSpecialization::CompileError) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!lookups && std::chrono::steady_clock::now() < limit) backend.PollCompletions();
        // Only missing input is worth waiting for.
        ARMGT_CHECK(!late_input || (lookups == 1 && interrupts == 0 && read(fence) == 0 && read(value) == 0));
        if (mode != ComputeSpecialization::AwaitInput) {
            check_skipped(limit);
            ARMGT_CHECK(lookups == (late_input ? 10u : 2u));
            return;
        }
        ARMGT_CHECK(backend.GetTelemetry().ace_queues_failed == 0);
        ARMGT_CHECK(memory.PublishDmaWrite({table, std::as_bytes(std::span{&ready, 1})}));
        while (!interrupts && std::chrono::steady_clock::now() < limit) {
            backend.PollCompletions();
            std::this_thread::yield();
        }
        ARMGT_CHECK(lookups >= 2 && interrupts > 0);
    }
    if (mode == ComputeSpecialization::StaleCachePair || mode == ComputeSpecialization::StaleUntilYield || mode == ComputeSpecialization::AlwaysStale) {
        const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!lookups && std::chrono::steady_clock::now() < limit) backend.PollCompletions();
        ARMGT_CHECK(lookups == 2 && !interrupts && !read(fence) && !read(value));
        ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed);
        while (!interrupts && !backend.GetTelemetry().ace_queues_failed && std::chrono::steady_clock::now() < limit) {
            backend.PollCompletions();
            std::this_thread::yield();
        }
    }
    if (mode == ComputeSpecialization::AlwaysStale) {
        check_skipped(std::chrono::steady_clock::now() + std::chrono::seconds(2));
        ARMGT_CHECK(lookups == 20);
        return;
    }
    const CmdBufDesc conflicting{.ccb_size_bytes = sizeof(std::uint32_t), .ccb_gpu_addr = fence};
    ARMGT_CHECK(backend.PrepareGraphicsIngress({&conflicting, 1}, true) != GraphicsSubmissionMode::DeferRoot &&
                read(fence) >= 1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (interrupts < 2 && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        std::this_thread::yield();
    }
    ARMGT_CHECK(interrupts == 2 && read(fence) == 2 && read(value) == 1);
    ARMGT_CHECK(backend.GetTelemetry().ace_queues_failed == 0);
    // The pair falsely matches both the live output and the subsequent null output.
    const unsigned recoveries = mode == ComputeSpecialization::StaleCachePair ? 2u :
        (mode == ComputeSpecialization::StaleOnce || mode == ComputeSpecialization::StaleUntilYield || late_input ? 1u : 0u);
    ARMGT_CHECK(backend.GetTelemetry().compute_inputs_recovered == recoveries);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    if (inactive[2]) {
        // Reusing the slot for a real output must reject the cached null variant.
        constexpr auto next = value + 16;
        ARMGT_CHECK(read(next) == 0);
        constexpr std::array rebind{
            0xc0047602u, 0x244u, std::uint32_t(next), std::uint32_t(next >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0054902u, 0x3862fu, 0x23000000u, std::uint32_t(fence), std::uint32_t(fence >> 32), 3u, 0u,
        };
        backend.SubmitAsc(1, rebind.data(), rebind.size());
        while (interrupts < 3 && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
        ARMGT_CHECK(interrupts == 3 && read(fence) == 3 && read(next) == 1);
        ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 2);
    }
}

void CheckGraphicsComputeReadsPendingFence(armgt::GuestMemoryMap& memory) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0xc00;
    constexpr auto label = kGuestBase + 0xa10;
    constexpr auto result = label + 16;
    constexpr auto peer_result = result + 16;
    constexpr std::uint32_t sentinel = 0xa5a5a5a5;
    constexpr std::array copy_word{0xe0300000u, 0x80000000u, 0xbf8c0f70u,
                                   0xe0700000u, 0x80010000u, 0xbf810000u};
    WriteGuestGcn(memory, shader, copy_word);
    const std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(label, &zero, sizeof(zero)));
    ARMGT_CHECK(memory.WriteDirect(result, &sentinel, sizeof(sentinel)));
    ARMGT_CHECK(memory.WriteDirect(peer_result, &zero, sizeof(zero)));
    const auto read = [&](std::uint64_t address) {
        std::uint32_t value;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &value, sizeof(value)));
        return value;
    };

    bool accept_irq = false;
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.defer_private_ace_releases = true;
    config.publish_graphics_irq = [&](std::uint32_t) { return accept_irq; };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);

    // Hold the second EOP label behind an interrupt that the guest cannot accept yet.
    constexpr std::array graphics{
        0xc0044700u, 0x528u, 0u, 0x01000000u, 0u, 0u,
        0xc0044700u, 0x528u, std::uint32_t(label), std::uint32_t(label >> 32) | 0x20000000u, 7u, 0u,
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(label), std::uint32_t(label >> 32), 4u, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u, 0xc0031502u, 1u, 1u, 1u, 1u,
    };
    backend.SubmitGfx(graphics.data(), graphics.size(), nullptr, 0, 0, GraphicsSubmissionMode::TimeSliced);
    constexpr std::array peer{0xc0055002u, 0u, std::uint32_t(shader), std::uint32_t(shader >> 32),
                              std::uint32_t(peer_result), std::uint32_t(peer_result >> 32), 4u};
    backend.SubmitAsc(1, peer.data(), peer.size());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (read(peer_result) == 0 && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
    ARMGT_CHECK(read(peer_result) == copy_word[0]);
    ARMGT_CHECK(read(label) == 0 && read(result) == sentinel);
    accept_irq = true;
    while (read(result) != 7 && std::chrono::steady_clock::now() < deadline) backend.PollCompletions();
    ARMGT_CHECK(read(label) == 7 && read(result) == 7);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
}

void CheckGraphicsFenceDuringAceRelease(bool alias_label, bool async_compute = false) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x400;
    constexpr auto value = kGuestBase + 0x600;
    constexpr auto ace_label = kGuestBase + 0x10000;
    constexpr auto alias = kGuestBase + 0x20000;
    constexpr auto tail_label = alias + 16;
    const auto gfx_label = alias + (alias_label ? 0 : sizeof(std::uint64_t));
    char path[] = "/tmp/armgt-graphics-ace-release.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, 2 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(1, ace_label, kPs4PageSize, kPs4PageSize, 3, path, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(2, alias, kPs4PageSize, kPs4PageSize, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array store{
        0x7e000281u, 0xe0700000u, 0x80000000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, store);
    const auto word = [&](std::uint64_t addr) {
        std::uint32_t result = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(addr, &result, sizeof(result)));
        return result;
    };
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = async_compute;
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.defer_private_ace_releases = true;
    bool accept_graphics_irq = false;
    unsigned graphics_irqs = 0;
    unsigned ace_irqs = 0;
    config.publish_graphics_irq = [&](std::uint32_t irq) {
        if (irq == static_cast<std::uint32_t>(GraphicsInterrupt::EndOfPipe)) {
            if (!accept_graphics_irq) return false;
            ARMGT_CHECK(word(ace_label) == 0 && word(value) == 0);
            ++graphics_irqs;
        } else {
            ARMGT_CHECK(irq == 0 && word(value) == 1 && word(ace_label) == 1);
            ARMGT_CHECK(word(gfx_label) == (alias_label ? 1 : 2));
            ARMGT_CHECK(word(tail_label) == (alias_label ? 0 : 3));
            ++ace_irqs;
        }
        return true;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    const std::array graphics{
        0xc0044700u, 0x528u, 0u, 0x01000000u, 0u, 0u,
        0xc0044700u, 0x528u, std::uint32_t(gfx_label), std::uint32_t(gfx_label >> 32) | 0x20000000u, 2u, 0u,
        0xc0044700u, 0x528u, std::uint32_t(tail_label), std::uint32_t(tail_label >> 32) | 0x20000000u, 3u, 0u,
    };
    backend.SubmitGfx(graphics.data(), graphics.size(), nullptr, 0);
    ARMGT_CHECK(graphics_irqs == 0 && word(gfx_label) == 0 && word(tail_label) == 0);
    accept_graphics_irq = true;
    constexpr std::array compute{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 4u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0047602u, 0x240u, std::uint32_t(value), std::uint32_t(value >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x42000000u, std::uint32_t(ace_label), std::uint32_t(ace_label >> 32), 1u, 0u,
    };
    backend.SubmitAsc(1, compute.data(), compute.size());
    ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == 1);
    ARMGT_CHECK(graphics_irqs == 1 && ace_irqs == 0 && word(ace_label) == 0);
    ARMGT_CHECK(word(gfx_label) == (alias_label ? 0 : 2));
    ARMGT_CHECK(word(tail_label) == (alias_label ? 0 : 3));

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((!ace_irqs || word(tail_label) != 3) && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        std::this_thread::yield();
    }
    ARMGT_CHECK(word(tail_label) == 3 && word(gfx_label) == 2);
    ARMGT_CHECK(graphics_irqs == 1 && ace_irqs == 1);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
}

std::vector<std::uint64_t> CheckPaddedColorRebindOverDepth(const PreparedPrograms& raster, bool submit_depth_first,
                                                          bool overwrite_lower_band = false) {
    using namespace armgt;
    constexpr auto reader = kGuestBase + 0x400;
    constexpr auto result = kGuestBase + 0x600;
    constexpr auto fence = kGuestBase + 0xa00;
    constexpr auto color = kGuestBase + kPs4PageSize;
    constexpr auto pitch = 128u;
    constexpr auto height = 128u;
    constexpr auto narrow_bytes = pitch * 64u * 8u;
    constexpr auto color_bytes = pitch * height * 8u;
    constexpr auto z = color + narrow_bytes;
    constexpr auto z_bytes = 256u * 128u * sizeof(float);
    constexpr auto mapped_bytes = z + z_bytes - kGuestBase;
    constexpr auto marker = 0x3400'3800'3c00'0000ull;
    char path[] = "/tmp/armgt-padded-color-rebind.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped_bytes, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    WriteGuestGcn(memory, kFragmentAddress, kFragmentGcn);
    constexpr std::array read_gcn{
        0xe0300000u, 0x08000000u, // Read the last backing dword using s8 as the byte offset.
        0xbf8c0f70u,
        0xe0700000u, 0x80010000u,
        0xbf810000u,
    };
    WriteGuestGcn(memory, reader, read_gcn);
    std::vector<std::uint64_t> packed(color_bytes / 8, marker);
    ARMGT_CHECK(memory.WriteDirect(color, packed.data(), color_bytes));

    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.async_compute_execution = submit_depth_first;
    const MetalVerifiedShaderStage vertex{{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}};
    config.verified_raster_programs.push_back({vertex,
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, raster.fragment}}});
    config.verified_raster_programs.push_back({vertex, std::nullopt});
    constexpr auto band_vertex = kGuestBase + 0x900;
    if (overwrite_lower_band) {
        // Extend the triangle to (-1,-1), (3,-1), (-1,3) at z=w=1.
        std::vector<std::uint32_t> code(std::begin(kVertexGcn), std::end(kVertexGcn));
        code[3] = code[5] = std::bit_cast<std::uint32_t>(3.0f);
        code[7] = std::bit_cast<std::uint32_t>(-1.0f);
        code[14] = 0x05050201;
        WriteGuestGcn(memory, band_vertex, code);
        config.verified_raster_programs.push_back({
            MetalVerifiedShaderStage{{code, Compile(GcnGraphicsStage::Vertex, code)}},
            MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, raster.fragment}}});
    }
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto flush = [&] {
        constexpr std::array signal{
            0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
        };
        std::uint32_t complete = 0;
        ARMGT_CHECK(memory.WriteDirect(fence, &complete, sizeof(complete)));
        backend.SubmitGfx(signal.data(), signal.size(), nullptr, 0);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &complete, sizeof(complete)));
            if (!complete) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!complete && std::chrono::steady_clock::now() < deadline);
        ARMGT_CHECK(complete == 1 && backend.GetTelemetry().graphics_submissions_rejected == 0);
    };
    constexpr std::array setup{
        0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
    };
    backend.SubmitGfx(setup.data(), setup.size(), nullptr, 0);
    const auto color_draw = [&](std::uint32_t width, std::uint32_t visible_height, std::uint32_t bytes) {
        return std::array{
            0xc0047600u, 0x08u, std::uint32_t(kFragmentAddress >> 8), std::uint32_t(kFragmentAddress >> 40), 0u, 0u,
            0xc0026900u, 0x08eu, 0xfu, 0xfu,
            0xc0016900u, 0x1c5u, 9u,
            0xc0016900u, 0x202u, 0x00cc0010u,
            0xc0016900u, 0x200u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc00d6900u, 0x318u, std::uint32_t(color >> 8), pitch / 8 - 1, bytes / (64u * 8u) - 1,
            0u, 0x40730u, 14u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0001000u, width | (visible_height << 16),
            0xc0012d00u, 3u, 2u,
        };
    };
    const auto small = color_draw(overwrite_lower_band ? 96 : 64, 64, narrow_bytes);
    backend.SubmitGfx(small.data(), small.size(), nullptr, 0);
    constexpr std::array depth_clear{
        0xc0027600u, 0x08u, 0u, 0u,
        0xc0016900u, 0x08eu, 0u,
        0xc0016900u, 0x1c5u, 0u,
        0xc0086900u, 0x10u, 3u, 0u, std::uint32_t(z >> 8), 0u, std::uint32_t(z >> 8), 0u,
        31u | (15u << 11), 511u,
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(0.5f),
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x76u,
        0xc0012d00u, 3u, 2u,
    };
    backend.SubmitGfx(depth_clear.data(), depth_clear.size(), nullptr, 0);
    if (submit_depth_first) {
        flush();
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(z, z_bytes));
    }
    if (overwrite_lower_band) {
        const std::array lower_viewport{
            0xc0047600u, 0x48u, std::uint32_t(band_vertex >> 8), std::uint32_t(band_vertex >> 40), 0u, 0u,
            0xc0046900u, 0x10fu, std::bit_cast<std::uint32_t>(48.f), std::bit_cast<std::uint32_t>(48.f),
            std::bit_cast<std::uint32_t>(18.f), std::bit_cast<std::uint32_t>(82.f),
            0xc0016900u, 0x206u, 15u,
        };
        backend.SubmitGfx(lower_viewport.data(), lower_viewport.size(), nullptr, 0);
    }
    const auto large = color_draw(96, 100, color_bytes);
    backend.SubmitGfx(large.data(), large.size(), nullptr, 0);
    flush();
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(color, color_bytes));

    backend.MapComputeQueue(0, 0, kGuestBase + 0x800, kGuestBase + 0x700, 128);
    constexpr std::array read{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 9u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0097602u, 0x240u, std::uint32_t(color), std::uint32_t(color >> 32), color_bytes, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u, color_bytes - 4u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        0xc0054902u, 0x3862fu, 0x40000000u, std::uint32_t(fence), std::uint32_t(fence >> 32), 2u, 0u,
    };
    backend.SubmitAsc(1, read.data(), read.size());
    std::uint32_t completed = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &completed, sizeof(completed)));
    } while (completed != 2 && std::chrono::steady_clock::now() < deadline);
    ARMGT_CHECK(completed == 2);
    std::uint32_t sampled_word = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(result, &sampled_word, sizeof(sampled_word)));
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(z, z_bytes));
    std::uint32_t depth_tail = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(z + narrow_bytes, &depth_tail, sizeof(depth_tail)) &&
                depth_tail == std::bit_cast<std::uint32_t>(0.5f));
    ARMGT_CHECK(memory.ReadNonFaulting(color, packed.data(), color_bytes));
    ARMGT_CHECK(sampled_word == static_cast<std::uint32_t>(packed.back() >> 32));
    const auto layout = DecodeMetalGuestTexture(std::array{
        std::uint32_t(color >> 8), (12u << 20) | (7u << 26), (pitch - 1) | ((height - 1) << 14),
        (9u << 28) | (14u << 20) | 0xfacu, (pitch - 1) << 13, 0u, 0u, 0u,
    }, MetalGuestTextureFormat::Rgba16Float, MetalGuestTextureType::Texture2D);
    std::vector<std::uint64_t> linear(packed.size());
    ARMGT_CHECK(layout && layout->Detile(layout->mips.front(), std::as_bytes(std::span{packed}),
                                        std::as_writable_bytes(std::span{linear})));
    ARMGT_CHECK(linear.front() == marker);
    constexpr auto fragment_color = 0x3c00'3a00'0000'3400ull;
    if (overwrite_lower_band) {
        bool saw_previous_draw = false;
        for (std::size_t y = 0; y < 100; ++y) {
            for (std::size_t x = 0; x < 96; ++x) {
                const auto pixel = linear[y * pitch + x];
                if (y < 64) {
                    ARMGT_CHECK(pixel == marker || pixel == fragment_color);
                    saw_previous_draw |= pixel == fragment_color;
                } else {
                    ARMGT_CHECK(pixel == fragment_color);
                }
            }
        }
        ARMGT_CHECK(saw_previous_draw);
    } else {
        ARMGT_CHECK(linear[99 * pitch + 95] == 0x3f00'0000'3f00'0000ull);
        ARMGT_CHECK(linear[17 * pitch + 65] == fragment_color);
    }
    for (std::uint32_t y = 0; y < height; ++y) {
        for (std::uint32_t x = y < 100 ? 96u : 0u; x < pitch; ++x) {
            ARMGT_CHECK(linear[y * pitch + x] == (y < 64 ? marker : 0x3f00'0000'3f00'0000ull));
        }
    }
    return linear;
}

void CheckColorResolve(const PreparedPrograms& raster) {
    using namespace armgt;
    constexpr auto destination = kGuestBase + kPs4PageSize;
    constexpr auto source = destination + 0x80000;
    constexpr auto fmask = source + 0x100000;
    constexpr auto cmask = fmask + 0x20000;
    constexpr auto reader = kGuestBase + 0x400;
    constexpr auto result = kGuestBase + 0x700;
    constexpr auto fence = kGuestBase + 0x800;
    constexpr auto mapped_bytes = cmask + kPs4PageSize - kGuestBase;
    char path[] = "/tmp/armgt-color-resolve.XXXXXX";
    const auto fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, mapped_bytes, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    WriteGuestGcn(memory, kFragmentAddress, kFragmentGcn);
    constexpr std::array read_gcn{
        0xe0300000u, 0x80000000u, 0xbf8c0f70u,
        0xe0700000u, 0x80010000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, reader, read_gcn);

    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.verified_raster_programs.push_back({
        MetalVerifiedShaderStage{{{std::begin(kVertexGcn), std::end(kVertexGcn)}, raster.vertex}},
        MetalVerifiedShaderStage{{{std::begin(kFragmentGcn), std::end(kFragmentGcn)}, raster.fragment}}});
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr std::uint32_t extent = 400u | (220u << 16);
    // Blue Moon Bay binds CB0 as a two-fragment surface, then resolves it to CB1.
    constexpr std::array draw_and_resolve{
        0xc0047600u, 0x48u, std::uint32_t(kGuestBase >> 8), std::uint32_t(kGuestBase >> 40), 0u, 0u,
        0xc0047600u, 0x08u, std::uint32_t(kFragmentAddress >> 8), std::uint32_t(kFragmentAddress >> 40), 0u, 0u,
        0xc0026900u, 0x08eu, 0xfu, 0xfu, 0xc0016900u, 0x1c5u, 9u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc00e6900u, 0x318u, std::uint32_t(source >> 8), 0x03f0003fu, 0x7ffu, 0u, 0xf028u, 0xa1ceu,
        0u, std::uint32_t(cmask >> 8), 0xfu, std::uint32_t(fmask >> 8), 0x7ffu, 0xffu, 0u, 0u,
        0xc0001000u, extent, 0xc0017900u, 0x242u, 4u, 0xc0012d00u, 3u, 2u,
        0xc00e6900u, 0x327u, std::uint32_t(destination >> 8), 0x03f0003fu, 0x7ffu, 0u, 0x9028u, 0x1ceu,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xc0001000u, extent,
        0xc0016900u, 0x202u, 0x00cc0030u, 0xc0012d00u, 3u, 2u,
        0xc0044700u, 0x528u, std::uint32_t(fence), std::uint32_t(fence >> 32) | 0x20000000u, 1u, 0u,
    };
    backend.SubmitGfx(draw_and_resolve.data(), draw_and_resolve.size(), nullptr, 0);
    if (backend.GetTelemetry().graphics_submissions_rejected) {
        std::fprintf(stderr, "Native CB resolve rejected: %s\n", backend.LastError().c_str());
        ARMGT_CHECK(false);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::uint32_t complete = 0;
    while (!complete && std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &complete, sizeof(complete)));
        if (!complete) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ARMGT_CHECK(complete == 1 && memory.IsSubresourceGpuWritten(destination, 0x80000));
    backend.MapComputeQueue(0, 0, kGuestBase + 0xc00, kGuestBase + 0xa00, 128);
    constexpr std::array read{
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(destination), std::uint32_t(destination >> 32), 0x80000u, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    backend.SubmitAsc(1, read.data(), read.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(destination, 0x80000));
    const auto layout = DecodeMetalGuestTexture(std::array{
        std::uint32_t(destination >> 8), 10u << 20, 399u | (219u << 14),
        (9u << 28) | (14u << 20) | 0xfacu, 511u << 13, 0u, 0u, 0u,
    }, MetalGuestTextureFormat::Rgba8Unorm, MetalGuestTextureType::Texture2D);
    std::vector<std::uint32_t> tiled(0x80000 / 4), pixels(400 * 220);
    ARMGT_CHECK(memory.ReadNonFaulting(destination, tiled.data(), 0x80000) && layout);
    ARMGT_CHECK(layout->Detile(layout->mips.front(), std::as_bytes(std::span{tiled}),
                               std::as_writable_bytes(std::span{pixels})));
    ARMGT_CHECK(std::ranges::count(pixels, 0xffbf0040u) > 1000);
    ARMGT_CHECK(pixels.back() == 0x000000ffu);
    ARMGT_CHECK(std::ranges::any_of(pixels, [](auto word) {
        const auto alpha = word >> 24;
        return alpha == 127u || alpha == 128u;
    }));

    auto read_samples = read;
    // The same compute shader now reads the raw two-fragment allocation.
    const auto source_descriptor = std::ranges::find(read_samples, std::uint32_t(destination));
    ARMGT_CHECK(source_descriptor != read_samples.end());
    *source_descriptor = std::uint32_t(source);
    source_descriptor[1] = std::uint32_t(source >> 32);
    source_descriptor[2] = 0x100000u;
    backend.SubmitAsc(1, read_samples.data(), read_samples.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 2);
    std::vector<std::uint32_t> raw(0x100000 / 4);
    bool gpu_owned = true;
    ARMGT_CHECK(memory.ReadSubresource(source, raw.data(), 0x100000, &gpu_owned) && !gpu_owned);
    // Each 128x64 macro tile stores both fragments with the same pipe and bank selection.
    for (std::size_t i = 0; i < tiled.size(); ++i) {
        const auto first = (i / 8192) * 16384 + i % 8192;
        const auto sample0 = raw[first], sample1 = raw[first + 8192];
        // Only the visible rectangle was resolved into CB1.
        if (tiled[i] == 0) continue;
        for (unsigned shift = 0; shift < 32; shift += 8) {
            const auto sum = int((sample0 >> shift) & 255u) + int((sample1 >> shift) & 255u);
            const auto resolved = int((tiled[i] >> shift) & 255u);
            ARMGT_CHECK(std::abs(2 * resolved - sum) <= 1);
        }
    }
    // Rebind the reader to a two-byte V#. A dword load is out of bounds even though
    // Metal requires at least one physical array element and the backing has four bytes.
    constexpr auto small = fence + 4;
    constexpr std::uint32_t marker = 0xfe34ab12;
    ARMGT_CHECK(memory.WriteDirect(small, &marker, sizeof(marker)));
    ARMGT_CHECK(memory.WriteDirect(result, &marker, sizeof(marker)));
    *source_descriptor = std::uint32_t(small);
    source_descriptor[1] = std::uint32_t(small >> 32);
    source_descriptor[2] = 2;
    backend.SubmitAsc(1, read_samples.data(), read_samples.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 3);
    std::uint32_t short_read = marker;
    ARMGT_CHECK(memory.ReadNonFaulting(result, &short_read, sizeof(short_read)) && short_read == 0);

}

void CheckDrawAfterAliasedWriteback(bool invalidate_writer) {
    using namespace armgt;
    GuestMemoryMap memory;
    auto draw = PrepareProgramsFromGuestDraw(memory).dcb;
    constexpr auto target = kGuestBase + 2 * kPs4PageSize;
    constexpr auto alias = target + kPs4PageSize;
    char path[] = "/tmp/armgt-draw-writeback.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(1, target, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(2, alias, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    const auto cb = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(cb != draw.end());
    cb[1] = std::uint32_t(target >> 8);
    cb[5] = 0x28u; // Linear RGBA8 offscreen target.
    draw.insert(draw.end() - 5, {0xc0016900u, 0x202u, 0x00cc0010u, 0xc0026900u, 0x08eu, 0xfu, 0xfu});
    constexpr auto writer = kGuestBase + 0xc00;
    constexpr std::array store{0x7e0002ffu, 0xff17293bu, 0xe0700000u, 0x80000000u, 0xbf810000u};
    WriteGuestGcn(memory, writer, store);
    constexpr auto destination = alias + (23 * kExtent + 8) * 4;
    constexpr std::array dispatch{
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0047602u, 0x240u, std::uint32_t(destination), std::uint32_t(destination >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    MetalBackendConfig config{.window_width = kExtent, .window_height = kExtent, .create_window = false};
    config.compile_graphics_programs.raster = CompileMetalRasterPrograms;
    config.compile_compute_program = CompileMetalComputeProgram;
    config.async_compute_execution = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.SubmitGfx(dispatch.data(), dispatch.size(), nullptr, 0);
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0, 0, GraphicsSubmissionMode::TimeSliced);
    ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == 0);
    // Inject a publication failure while the target itself is still mapped.
    if (invalidate_writer) ARMGT_CHECK(memory.UnmapRegion(2) == Status::Ok);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
        backend.PollCompletions();
        const auto telemetry = backend.GetTelemetry();
        if (telemetry.graphics_draws_decoded || telemetry.graphics_submissions_rejected) break;
    }
    if (invalidate_writer) {
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
        // The frame is rejected, so its draw never reaches the GPU. Later queued ops are kept
        // (they may carry the fences/flip the guest waits on), so it can still be decoded.
        for (int i = 0; i < 8; ++i) backend.PollCompletions();
        ARMGT_CHECK(backend.GetTelemetry().tessellation_draws_encoded == 0);
    } else {
        ARMGT_CHECK(backend.GetTelemetry().graphics_draws_decoded == 1);
        ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
        constexpr std::array read_color{0xc0055000u, 0u, std::uint32_t(target), std::uint32_t(target >> 32),
            std::uint32_t(kScanoutAddress), std::uint32_t(kScanoutAddress >> 32), std::uint32_t(kExtent * kExtent * 4)};
        backend.SubmitGfx(read_color.data(), read_color.size(), nullptr, 0);
        std::array<std::uint32_t, kExtent * kExtent> pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(kScanoutAddress, pixels.data(), sizeof(pixels)));
        ARMGT_CHECK(pixels[8 * kExtent + 8] == 0xffbf0040u);
        ARMGT_CHECK(pixels[23 * kExtent + 8] == store[1]);
    }
}

enum class AceReleaseInput { Disjoint, SameAddress, Mirror, LostWriter };

void CheckAceReleaseAfterGraphicsWrite(AceReleaseInput input) {
    using namespace armgt;
    constexpr auto shader = kGuestBase + 0x400;
    constexpr auto label = kGuestBase + 0x800;
    constexpr auto output = label + 16;
    constexpr auto ring = kGuestBase + 0xc00;
    constexpr auto prior = kGuestBase + 0x10000;
    constexpr auto mirror = kGuestBase + 0x18000;
    const bool overlap = input == AceReleaseInput::SameAddress || input == AceReleaseInput::Mirror;
    const bool lost = input == AceReleaseInput::LostWriter;
    GuestMemoryMap memory;
    char path[] = "/tmp/armgt-ace-release.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, 2 * kPs4PageSize) == 0);
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, kPs4PageSize, 0, 3, path, false) == Status::Ok);
    ARMGT_CHECK(memory.MapRegion(1, prior, kPs4PageSize, kPs4PageSize, 3, path, false) == Status::Ok);
    if (input == AceReleaseInput::Mirror) {
        ARMGT_CHECK(memory.MapRegion(2, mirror, kPs4PageSize, kPs4PageSize, 3, path, false) == Status::Ok);
    }
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array increment{
        0xe0300000u, 0x80000000u, 0xbf8c0070u, 0x4a000081u,
        0xe0700000u, 0x80000000u, 0xbf810000u,
    };
    WriteGuestGcn(memory, shader, increment);
    constexpr std::uint32_t seventeen = 17;
    ARMGT_CHECK(memory.WriteDirect(output, &seventeen, sizeof(seventeen)));
    const auto word = [&](std::uint64_t address) {
        std::uint32_t value;
        ARMGT_CHECK(memory.ReadNonFaulting(address, &value, sizeof(value)));
        return value;
    };
    unsigned irq_attempts = 0;
    MetalBackendConfig config{.create_window = false, .compile_compute_program = CompileMetalComputeProgram};
    config.verified_raster_programs.emplace_back();
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    config.publish_graphics_irq = [&](std::uint32_t pipe) {
        ARMGT_CHECK(!lost && pipe == 0 && word(label) == 1);
        const auto first = word(prior), second = word(output);
        if (first != (overlap ? 2u : 1u) || second != (overlap ? 17u : 18u)) {
            std::fprintf(stderr, "ACE release input %u delivered prior=%u output=%u\n", unsigned(input), first, second);
        }
        ARMGT_CHECK(first == (overlap ? 2u : 1u) && second == (overlap ? 17u : 18u));
        return ++irq_attempts > 1;
    };
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, ring, label + 8, 128);
    const auto dispatch = [&](std::uint64_t address) {
        return std::vector<std::uint32_t>{
            0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(address), std::uint32_t(address >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
    };
    const auto gfx = dispatch(prior);
    auto ace = dispatch(input == AceReleaseInput::Mirror ? mirror : overlap ? prior : output);
    ace.insert(ace.end(), {0xc0054902u, 0x3862fu, 0x42000000u,
                           std::uint32_t(label), std::uint32_t(label >> 32), 1u, 0u});
    ARMGT_CHECK(memory.WriteDirect(ring, ace.data(), ace.size() * sizeof(ace.front())));
    backend.SubmitGfx(gfx.data(), gfx.size(), nullptr, 0);
    ARMGT_CHECK(word(prior) == 0);
    if (lost) ARMGT_CHECK(memory.UnmapRegion(1) == Status::Ok);
    backend.DingDong(1, ace.size());
    ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == (overlap ? 0u : 1u));
    backend.SynchronizeGuestMemory();
    if (lost) {
        ARMGT_CHECK(word(label) == 0 && word(output) == 17 && !irq_attempts && !backend.LastError().empty());
    } else {
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (irq_attempts < 2 && std::chrono::steady_clock::now() < until) backend.PollCompletions();
        ARMGT_CHECK(irq_attempts == 2 && backend.GetTelemetry().compute_dispatches_encoded == 2);
    }
}

void CheckColorBufferReadback() {
    using namespace armgt;
    constexpr std::uint64_t base = kGuestBase;
    constexpr auto color = base + kPs4PageSize;
    constexpr std::uint32_t color_bytes = 128 * 64 * 4;
    constexpr auto cmask = color + color_bytes;
    constexpr auto shader = base + 0x100;
    constexpr auto output = base + 0x200;
    constexpr auto mapped_bytes = color_bytes + 2 * kPs4PageSize;
    char path[] = "/tmp/armgt-color-buffer.XXXXXX";
    const int fd = mkstemp(path);
    GuestMemoryMap memory;
    ARMGT_CHECK(fd >= 0 && ftruncate(fd, mapped_bytes) == 0);
    ARMGT_CHECK(memory.MapRegion(0, base, mapped_bytes, 0, 3, path, false) == Status::Ok);
    constexpr auto color_alias = base + 0x40000;
    ARMGT_CHECK(memory.MapRegion(1, color_alias, color_bytes, color - base, 3, path, false) == Status::Ok);
    constexpr auto temporary_writer = base + 0x50000;
    ARMGT_CHECK(memory.MapRegion(2, temporary_writer, kPs4PageSize, color - base, 3, path, false) == Status::Ok);
    ARMGT_CHECK(close(fd) == 0 && unlink(path) == 0);
    constexpr std::array gcn{
        0xe0300000u, 0x80000000u, // buffer_load_dword v0, off, s[0:3], 0
        0xbf8c0f70u, 0xe0700000u, 0x80010000u, // store the sampled word to s[4:7]
        0x7e0002ffu, 0x12345678u,
        0xe0700004u, 0x80000000u, // overwrite only the second word of the color backing
        0xbf810000u,
    };
    WriteGuestGcn(memory, shader, gcn);
    MetalBackendConfig config{.create_window = false};
    config.compile_compute_program = CompileMetalComputeProgram;
    config.verified_raster_programs.emplace_back();
    constexpr std::array clear{
        0xc00d6900u, 0x318u, std::uint32_t(color >> 8), 15u, 127u, 0u, 0x42718u, 0x1ceu, 0u,
        std::uint32_t(cmask >> 8), 0u, 0u, 0u, 0x3c0u, 0u,
        0xc0001000u, 96u | (64u << 16), 0xc0016900u, 0x202u, 0x00cc0020u,
        0xc0017900u, 0x242u, 5u, 0xc0012d00u, 4u, 2u,
    };
    constexpr std::array compute{
        0xc0027602u, 0x20cu, std::uint32_t(shader >> 8), std::uint32_t(shader >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u, std::uint32_t(color), std::uint32_t(color >> 32), color_bytes, 0u,
        std::uint32_t(output), std::uint32_t(output >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    {
        constexpr auto writer = base + 0xc00;
        constexpr std::array store_zero{0x7e000280u, 0xe0700000u, 0x80000000u, 0xbf810000u};
        WriteGuestGcn(memory, writer, store_zero);
        constexpr std::uint32_t stale = 0x77777777u;
        ARMGT_CHECK(memory.WriteDirect(cmask, &stale, sizeof(stale)));
        auto async_config = config;
        async_config.async_compute_execution = true;
        async_config.defer_private_ace_releases = true;
        const std::array initialize_metadata{
            0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1, 0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(cmask), std::uint32_t(cmask >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        // GFX replaces the immediate of an ACE DMA packet after the CPU writes the ring.
        {
            DirectMetalBackend fetcher;
            ARMGT_CHECK(fetcher.Initialize(async_config, &memory));
            constexpr auto read_pointer = base + 0x980;
            fetcher.MapComputeQueue(0, 0, color, read_pointer, 16);
            const std::array packet{0xc0055002u, 2u << 29, stale, 0u,
                std::uint32_t(output), std::uint32_t(output >> 32), 4u};
            ARMGT_CHECK(memory.WriteDirect(color, packet.data(), sizeof(packet)));
            auto producer = initialize_metadata;
            constexpr auto immediate = temporary_writer + 2 * sizeof(std::uint32_t);
            producer[15] = std::uint32_t(immediate);
            producer[16] = std::uint32_t(immediate >> 32);
            fetcher.SubmitGfx(producer.data(), producer.size(), nullptr, 0);
            ARMGT_CHECK(memory.UnmapRegion(2) == Status::Ok);
            fetcher.DingDong(1, packet.size());
            std::uint32_t value;
            ARMGT_CHECK(memory.ReadNonFaulting(read_pointer, &value, sizeof(value)) && value == 0);
            ARMGT_CHECK(memory.ReadNonFaulting(output, &value, sizeof(value)) && value == 0);
            ARMGT_CHECK(!fetcher.LastError().empty());
        }
        for (auto doorbell_start : {0u, 12u, 14u}) {
            for (auto ring : {color, color_alias}) {
                DirectMetalBackend fetcher;
                ARMGT_CHECK(fetcher.Initialize(async_config, &memory));
                constexpr auto read_pointer = base + 0x980;
                constexpr unsigned capacity = 16;
                fetcher.MapComputeQueue(0, 0, ring, read_pointer, capacity);
                std::array<std::uint32_t, capacity> words;
                words.fill(0x80000000u);
                ARMGT_CHECK(memory.WriteDirect(ring, words.data(), sizeof(words)));
                if (doorbell_start) fetcher.DingDong(1, doorbell_start);
                const std::array packet{0xc0055002u, 2u << 29, stale, 0u,
                    std::uint32_t(output), std::uint32_t(output >> 32), 4u};
                for (std::size_t i = 0; i < packet.size(); ++i)
                    words[(doorbell_start + i) % capacity] = packet[i];
                ARMGT_CHECK(memory.WriteDirect(ring, words.data(), sizeof(words)));
                ARMGT_CHECK(memory.WriteDirect(output, &stale, sizeof(stale)));
                auto producer = initialize_metadata;
                const auto immediate = color + ((doorbell_start + 2) % capacity) * sizeof(std::uint32_t);
                producer[15] = std::uint32_t(immediate);
                producer[16] = std::uint32_t(immediate >> 32);
                fetcher.SubmitGfx(producer.data(), producer.size(), nullptr, 0);
                const auto end = (doorbell_start + packet.size()) % capacity;
                if (!doorbell_start) {
                    auto* ptr = reinterpret_cast<const std::uint32_t*>(memory.TranslateConst(ring, sizeof(packet)));
                    ARMGT_CHECK(ptr);
                    fetcher.SubmitAsc(1, ptr, packet.size(), ring);
                } else {
                    fetcher.DingDong(1, end);
                }
                fetcher.SynchronizeGuestMemory();
                std::uint32_t value;
                ARMGT_CHECK(memory.ReadNonFaulting(read_pointer, &value, sizeof(value)) && value == end);
                ARMGT_CHECK(memory.ReadNonFaulting(output, &value, sizeof(value)) && value == 0);
            }
        }
        std::array<std::uint8_t, 128> metadata{};
        constexpr std::array read_color{
            0xc0055000u, 0u, std::uint32_t(color), std::uint32_t(color >> 32),
            std::uint32_t(output), std::uint32_t(output >> 32), 4u,
        };
        {
            DirectMetalBackend sliced;
            ARMGT_CHECK(sliced.Initialize(async_config, &memory));
            sliced.MapComputeQueue(0, 0, base + 0x400, base + 0x300, 128);
            sliced.SubmitGfx(initialize_metadata.data(), initialize_metadata.size(), nullptr, 0);
            // A targetless eliminate is a valid disjoint draw before the real clear.
            auto prefix = clear;
            prefix[2] = 0;
            std::vector<std::uint32_t> draws(prefix.begin(), prefix.end());
            draws.insert(draws.end(), clear.begin(), clear.end());
            constexpr auto label = base + 0x700;
            draws.insert(draws.end(), {0xc0044700u, 0x528u, std::uint32_t(label),
                std::uint32_t(label >> 32) | 0x20000000u, 1u, 0u});
            sliced.SubmitGfx(draws.data(), draws.size(), nullptr, 0, 0, GraphicsSubmissionMode::TimeSliced);
            const auto read_word = [&](std::uint64_t address) {
                std::uint32_t word;
                ARMGT_CHECK(memory.ReadNonFaulting(address, &word, sizeof(word)));
                return word;
            };
            ARMGT_CHECK(sliced.GetTelemetry().graphics_draws_decoded == 1);
            ARMGT_CHECK(read_word(label) == 0 && read_word(cmask) == stale);
            constexpr std::array ace_copy{0xc0055002u, 0u, std::uint32_t(writer), std::uint32_t(writer >> 32),
                std::uint32_t(output), std::uint32_t(output >> 32), 4u};
            sliced.SubmitAsc(1, ace_copy.data(), ace_copy.size());
            ARMGT_CHECK(read_word(output) == store_zero[0] && read_word(label) == 0);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!read_word(label) && std::chrono::steady_clock::now() < deadline) sliced.PollCompletions();
            ARMGT_CHECK(read_word(label) == 1 && sliced.GetTelemetry().graphics_draws_decoded == 2);
            ARMGT_CHECK(memory.ReadNonFaulting(cmask, metadata.data(), metadata.size()));
            ARMGT_CHECK(std::ranges::all_of(metadata, [](auto value) { return value == 0xff; }));
            sliced.SubmitGfx(read_color.data(), read_color.size(), nullptr, 0);
            ARMGT_CHECK(read_word(output) == 0x3c0u && sliced.GetTelemetry().graphics_submissions_rejected == 0);
        }
        // A staged inline dispatch writes the argument or wait word. The following
        // graphics copy must stay behind that dependency while another ACE queue runs.
        for (bool indirect : {false, true}) {
            DirectMetalBackend scheduler;
            ARMGT_CHECK(scheduler.Initialize(async_config, &memory));
            scheduler.MapComputeQueue(0, 0, base + 0x400, base + 0x300, 128);
            constexpr auto peer_result = base + 0x708;
            constexpr std::array initial_grid{1u, 1u, 1u};
            std::uint32_t zero = 0;
            ARMGT_CHECK(memory.WriteDirect(cmask, initial_grid.data(), sizeof(initial_grid)));
            ARMGT_CHECK(memory.WriteDirect(output, &zero, sizeof(zero)));
            ARMGT_CHECK(memory.WriteDirect(peer_result, &zero, sizeof(zero)));
            scheduler.SubmitGfx(initialize_metadata.data(), initialize_metadata.size(), nullptr, 0);
            std::vector<std::uint32_t> dependent;
            if (indirect) {
                dependent = {0xc0021602u, std::uint32_t(cmask), std::uint32_t(cmask >> 32), 1u};
            } else {
                dependent = {0xc0053c00u, 0x13u, std::uint32_t(cmask), std::uint32_t(cmask >> 32),
                             0u, ~0u, 10u};
            }
            dependent.insert(dependent.end(), {0xc0055000u, 0u, std::uint32_t(writer), std::uint32_t(writer >> 32),
                                               std::uint32_t(output), std::uint32_t(output >> 32), 4u});
            scheduler.SubmitGfx(dependent.data(), dependent.size(), nullptr, 0, 0, GraphicsSubmissionMode::TimeSliced);
            std::uint32_t result;
            ARMGT_CHECK(memory.ReadNonFaulting(output, &result, sizeof(result)) && result == 0);
            constexpr std::array peer{0xc0055002u, 0u, std::uint32_t(writer), std::uint32_t(writer >> 32),
                                      std::uint32_t(peer_result), std::uint32_t(peer_result >> 32), 4u};
            scheduler.SubmitAsc(1, peer.data(), peer.size());
            ARMGT_CHECK(memory.ReadNonFaulting(peer_result, &result, sizeof(result)) && result == store_zero[0]);
            ARMGT_CHECK(memory.ReadNonFaulting(output, &result, sizeof(result)) && result == 0);
            scheduler.SynchronizeGuestMemory();
            ARMGT_CHECK(memory.ReadNonFaulting(output, &result, sizeof(result)) && result == store_zero[0]);
            ARMGT_CHECK(scheduler.GetTelemetry().compute_dispatches_encoded == 1);
        }
        // The command processors can poll a word still owned by an open raster pass.
        for (bool ace : {false, true}) {
            for (const auto address : {color, color_alias}) {
                DirectMetalBackend waiter;
                ARMGT_CHECK(waiter.Initialize(async_config, &memory));
                if (ace) waiter.MapComputeQueue(0, 0, base + 0x400, base + 0x300, 128);
                std::uint32_t zero = 0;
                ARMGT_CHECK(memory.WriteDirect(color, &zero, sizeof(zero)));
                ARMGT_CHECK(memory.WriteDirect(output, &zero, sizeof(zero)));
                metadata.fill(0);
                ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
                waiter.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
                const std::uint32_t engine = ace ? 2u : 0u;
                const std::array poll_and_copy{
                    0xc0053c00u | engine, 0x13u, std::uint32_t(address), std::uint32_t(address >> 32),
                    0x3c0u, ~0u, 10u,
                    0xc0055000u | engine, 0u, std::uint32_t(writer), std::uint32_t(writer >> 32),
                    std::uint32_t(output), std::uint32_t(output >> 32), 4u,
                };
                if (ace) waiter.SubmitAsc(1, poll_and_copy.data(), poll_and_copy.size());
                else waiter.SubmitGfx(poll_and_copy.data(), poll_and_copy.size(), nullptr, 0);
                std::uint32_t copied = 0;
                const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(1);
                do {
                    waiter.PollCompletions();
                    ARMGT_CHECK(memory.ReadNonFaulting(output, &copied, sizeof(copied)));
                } while (!copied && std::chrono::steady_clock::now() < until);
                ARMGT_CHECK(copied == store_zero[0]);

                // The same attachment supplies the three group counts to DISPATCH_INDIRECT.
                auto grid_clear = clear;
                auto dispatch = std::vector<std::uint32_t>(initialize_metadata.begin(), initialize_metadata.end() - 5);
                dispatch[15] = std::uint32_t(output);
                dispatch[16] = std::uint32_t(output >> 32);
                dispatch.insert(dispatch.end(), {0xc0021602u, std::uint32_t(address), std::uint32_t(address >> 32), 1u});
                for (std::uint32_t groups : {0u, 1u}) {
                    const std::uint32_t old = 1 - groups;
                    const std::array stale_grid{old, old, old};
                    ARMGT_CHECK(memory.WriteDirect(color, stale_grid.data(), sizeof(stale_grid)));
                    ARMGT_CHECK(memory.WriteDirect(output, &stale, sizeof(stale)));
                    ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
                    grid_clear[13] = groups;
                    waiter.SubmitGfx(grid_clear.data(), grid_clear.size(), nullptr, 0);
                    if (ace) waiter.SubmitAsc(1, dispatch.data(), dispatch.size());
                    else waiter.SubmitGfx(dispatch.data(), dispatch.size(), nullptr, 0);
                    waiter.SynchronizeGuestMemory();
                    ARMGT_CHECK(memory.ReadNonFaulting(output, &copied, sizeof(copied)));
                    ARMGT_CHECK(copied == (groups ? 0u : stale));
                    ARMGT_CHECK(waiter.GetTelemetry().graphics_submissions_rejected == 0);
                }
                // Raster writes a type-2 NOP over an invalid child command.
                // Reaching the following DMA proves the queue fetched the new word.
                auto ib_clear = clear;
                ib_clear[13] = 0x80000000u;
                ARMGT_CHECK(memory.WriteDirect(color, &zero, sizeof(zero)));
                ARMGT_CHECK(memory.WriteDirect(output, &zero, sizeof(zero)));
                ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
                waiter.SubmitGfx(ib_clear.data(), ib_clear.size(), nullptr, 0);
                const std::array fetch_and_copy{
                    0xc0023f00u | engine, std::uint32_t(address), std::uint32_t(address >> 32), 1u,
                    0xc0055000u | engine, 0u, std::uint32_t(writer), std::uint32_t(writer >> 32),
                    std::uint32_t(output), std::uint32_t(output >> 32), 4u,
                };
                if (ace) waiter.SubmitAsc(1, fetch_and_copy.data(), fetch_and_copy.size());
                else waiter.SubmitGfx(fetch_and_copy.data(), fetch_and_copy.size(), nullptr, 0);
                waiter.SynchronizeGuestMemory();
                ARMGT_CHECK(memory.ReadNonFaulting(output, &copied, sizeof(copied)) && copied == store_zero[0]);
                if (ace) {
                    constexpr auto read_pointer = base + 0x980;
                    waiter.MapComputeQueue(0, 0, address, read_pointer, 16);
                    ARMGT_CHECK(memory.WriteDirect(color, &zero, sizeof(zero)));
                    ARMGT_CHECK(memory.WriteDirect(output, &zero, sizeof(zero)));
                    ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
                    waiter.SubmitGfx(ib_clear.data(), ib_clear.size(), nullptr, 0);
                    waiter.DingDong(1, 1);
                    ARMGT_CHECK(memory.ReadNonFaulting(read_pointer, &copied, sizeof(copied)) && copied == 1);
                    waiter.SubmitAsc(1, fetch_and_copy.data() + 4, fetch_and_copy.size() - 4);
                    waiter.SynchronizeGuestMemory();
                    ARMGT_CHECK(memory.ReadNonFaulting(output, &copied, sizeof(copied)) && copied == store_zero[0]);
                }
            }
        }
        metadata.fill(0);
        ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
        ARMGT_CHECK(memory.WriteDirect(cmask, &stale, sizeof(stale)));
        DirectMetalBackend ordered;
        ARMGT_CHECK(ordered.Initialize(async_config, &memory));
        std::vector<std::uint32_t> commands(initialize_metadata.begin(), initialize_metadata.end());
        commands.insert(commands.end(), clear.begin(), clear.end());
        ordered.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        ARMGT_CHECK(ordered.GetTelemetry().graphics_submissions_rejected == 0);
        ARMGT_CHECK(memory.ReadNonFaulting(cmask, metadata.data(), metadata.size()));
        ARMGT_CHECK(std::ranges::all_of(metadata, [](auto value) { return value == 0xff; }));
        // DMA reads the raster-owned pixel through a second mapping of the same file.
        auto read_mirror = read_color;
        read_mirror[2] = std::uint32_t(color_alias);
        read_mirror[3] = std::uint32_t(color_alias >> 32);
        ordered.SubmitGfx(read_mirror.data(), read_mirror.size(), nullptr, 0);
        std::uint32_t pixel = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(output, &pixel, sizeof(pixel)) && pixel == 0x3c0u);
        // Re-render before overwriting one pixel through the mirror. Its neighbor
        // still belongs to the clear and must survive the partial DMA write.
        metadata.fill(0);
        ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
        ordered.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
        constexpr std::uint32_t replacement = 0xa1b2c3d4u;
        ARMGT_CHECK(memory.WriteDirect(output, &replacement, sizeof(replacement)));
        constexpr std::array write_mirror{
            0xc0055000u, 0u, std::uint32_t(output), std::uint32_t(output >> 32),
            std::uint32_t(color_alias), std::uint32_t(color_alias >> 32), 4u,
        };
        ordered.SubmitGfx(write_mirror.data(), write_mirror.size(), nullptr, 0);
        auto read_pair = read_color;
        read_pair.back() = 8;
        ordered.SubmitGfx(read_pair.data(), read_pair.size(), nullptr, 0);
        std::array<std::uint32_t, 2> pair{};
        ARMGT_CHECK(memory.ReadNonFaulting(output, pair.data(), sizeof(pair)));
        ARMGT_CHECK(pair[0] == replacement && pair[1] == 0x3c0u);
        ARMGT_CHECK(ordered.GetTelemetry().graphics_submissions_rejected == 0);
        // A one-lane formatted store through the mirror replaces only the first
        // raster pixel. Reading the original VA must see both producers.
        metadata.fill(0);
        ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
        ordered.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
        constexpr auto formatted_writer = base + 0xd00;
        constexpr auto compute_pixel = 0x403c03c0u;
        constexpr std::array store_one{
            0x7e0202ffu, compute_pixel, 0xe0102000u, 0x80000100u, 0xbf810000u,
        };
        WriteGuestGcn(memory, formatted_writer, store_one);
        auto store = initialize_metadata;
        store[2] = std::uint32_t(formatted_writer >> 8);
        store[3] = std::uint32_t(formatted_writer >> 40);
        store[15] = std::uint32_t(color_alias);
        store[16] = std::uint32_t(color_alias >> 32) | (4u << 16);
        store[17] = color_bytes / 4;
        store[18] = 0x18024004u;
        ordered.SubmitGfx(store.data(), store.size(), nullptr, 0);
        ordered.SynchronizeGuestMemory();
        ordered.SubmitGfx(read_pair.data(), read_pair.size(), nullptr, 0);
        ARMGT_CHECK(memory.ReadNonFaulting(output, pair.data(), sizeof(pair)));
        ARMGT_CHECK(pair[0] == compute_pixel && pair[1] == 0x3c0u);
        ARMGT_CHECK(ordered.GetTelemetry().graphics_submissions_rejected == 0);
        metadata.fill(0);
        ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
        ordered.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
        auto read_write_mirror = compute;
        read_write_mirror[15] = std::uint32_t(color_alias);
        read_write_mirror[16] = std::uint32_t(color_alias >> 32);
        ordered.SubmitGfx(read_write_mirror.data(), read_write_mirror.size(), nullptr, 0);
        ordered.SynchronizeGuestMemory();
        ARMGT_CHECK(memory.ReadNonFaulting(output, &pixel, sizeof(pixel)) && pixel == 0x3c0u);
        ordered.SubmitGfx(read_pair.data(), read_pair.size(), nullptr, 0);
        ARMGT_CHECK(memory.ReadNonFaulting(output, pair.data(), sizeof(pair)));
        ARMGT_CHECK(pair[0] == 0x3c0u && pair[1] == 0x12345678u);
        metadata.fill(0);
        ARMGT_CHECK(memory.WriteDirect(cmask, metadata.data(), metadata.size()));
    }
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr std::uint32_t padding = 0xabcd1234u;
    std::vector<std::uint32_t> words(color_bytes / 4, padding);
    ARMGT_CHECK(memory.WriteDirect(color, words.data(), color_bytes));
    backend.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
    ARMGT_CHECK(memory.IsRangeGpuWritten(color, color_bytes));
    // End the frame while the first clear is retained, then clear the same producer again.
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kScanoutAddress, 1, kExtent, kExtent, kExtent,
                                                0x80000000u, 1) == 0);
    ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, 1, false));
    std::array<std::byte, 128> cmask_clear{};
    ARMGT_CHECK(memory.WriteDirect(cmask, cmask_clear.data(), cmask_clear.size()));
    backend.SubmitGfx(clear.data(), clear.size(), nullptr, 0);
    // Rebind the same tiled storage as a smaller clear target. The larger clear's
    // surviving texels and the original guest padding must both be visible to compute.
    auto cropped_clear = clear;
    cropped_clear[13] = 0x380u;
    cropped_clear[16] = 48u | (32u << 16);
    ARMGT_CHECK(memory.WriteDirect(cmask, cmask_clear.data(), cmask_clear.size()));
    backend.SubmitGfx(cropped_clear.data(), cropped_clear.size(), nullptr, 0);
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 0);
    backend.MapComputeQueue(0, 0, base + 0x400, base + 0x300, 128);
    backend.SubmitAsc(1, compute.data(), compute.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 1);
    std::uint32_t sampled = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(output, &sampled, sizeof(sampled)) && sampled == 0x380u);
    bool gpu_owned = true;
    ARMGT_CHECK(memory.ReadNonFaulting(color, words.data(), color_bytes, &gpu_owned) && !gpu_owned);
    ARMGT_CHECK(words[1] == 0x12345678u);
    words[1] = 0x380u;
    const auto layout = DecodeMetalGuestTexture(std::array{std::uint32_t(color >> 8), (6u << 20) | (7u << 26),
        127u | (63u << 14), (9u << 28) | (14u << 20) | 0xfacu, 127u << 13, 0u, 0u, 0u},
        MetalGuestTextureFormat::Rg11b10Float, MetalGuestTextureType::Texture2D);
    std::vector<std::uint32_t> linear(words.size());
    ARMGT_CHECK(layout && layout->Detile(layout->mips.front(), std::as_bytes(std::span{words}),
                                         std::as_writable_bytes(std::span{linear})));
    for (std::size_t i = 0; i < linear.size(); ++i) {
        const auto expected = i % 128 < 48 && i / 128 < 32 ? 0x380u : i % 128 < 96 ? 0x3c0u : padding;
        ARMGT_CHECK(linear[i] == expected);
    }

    // The V# spans two protected pages. This dispatch overwrites just the first page.
    constexpr auto fill_shader = base + 0x600;
    constexpr std::array fill_gcn{
        0x8f048604u, 0x4a000004u, // s4 = threadgroup.x * 64; v0 += s4
        0x7e0202f2u, 0xe0102000u, 0x80000100u, // store 1.0 to element v0 of s[0:3]
        0xbf810000u,
    };
    WriteGuestGcn(memory, fill_shader, fill_gcn);
    memory.MarkGpuWritten(color, color_bytes);
    constexpr std::array fill{
        0xc0027602u, 0x20cu, std::uint32_t(fill_shader >> 8), std::uint32_t(fill_shader >> 40),
        0xc0027602u, 0x212u, 0u, (4u << 1) | (1u << 7),
        0xc0037602u, 0x207u, 64u, 1u, 1u, 0xc0047602u, 0x240u,
        std::uint32_t(color), std::uint32_t(color >> 32) | (4u << 16), color_bytes / 4, 0x27004u,
        0xc0031502u, 64u, 1u, 1u, 1u,
    };
    backend.SubmitAsc(1, fill.data(), fill.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 2);
    ARMGT_CHECK(!memory.IsRangeGpuWritten(color, kPs4PageSize) &&
                memory.IsRangeGpuWritten(color + kPs4PageSize, kPs4PageSize));
    std::vector<std::uint32_t> filled(words.size());
    ARMGT_CHECK(memory.ReadNonFaulting(color, filled.data(), color_bytes));
    const auto half = filled.size() / 2;
    ARMGT_CHECK(std::ranges::all_of(std::span{filled}.first(half), [](auto value) { return value == 0x3f800000u; }));
    ARMGT_CHECK(std::equal(filled.begin() + half, filled.end(), words.begin() + half));

    // Only the 64 covered words of the second page change ownership.
    auto partial = fill;
    partial[15] = std::uint32_t(color + kPs4PageSize);
    partial[17] = kPs4PageSize / 4;
    partial[partial.size() - 4] = 1;
    backend.SubmitAsc(1, partial.data(), partial.size());
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == 3);
    const auto remaining = memory.GpuWrittenRanges(color + kPs4PageSize, kPs4PageSize);
    ARMGT_CHECK(remaining.size() == 1 && remaining[0].address == color + kPs4PageSize + 256 &&
                remaining[0].size == kPs4PageSize - 256);
    ARMGT_CHECK(memory.ReadNonFaulting(color, filled.data(), color_bytes));
    ARMGT_CHECK(std::ranges::all_of(std::span{filled}.subspan(half, 64), [](auto w) { return w == 0x3f800000u; }));
    ARMGT_CHECK(std::equal(filled.begin() + half + 64, filled.end(), words.begin() + half + 64));
}

void CheckComputeImageDependency(bool retain_gpu) {
    using namespace armgt;
    constexpr std::uint64_t base = 0x7204000000ull;
    constexpr auto writer = base + 0x100;
    constexpr auto reader = base + 0x200;
    constexpr auto ring = base + 0x1000;
    constexpr auto read_ptr = base + 0x2000;
    constexpr auto fence = base + 0x2100;
    constexpr auto result = base + 0x2200;
    constexpr auto image = base + 0x4000;
    constexpr auto dma_dst = base + 0x8000;
    constexpr std::uint32_t marker = 0x51a7c0deu;
    constexpr std::uint64_t mapped_bytes = 0x10000; // 64 KiB (16 KiB aligned for UMA)

    char path[] = "/tmp/armgt-async-compute.XXXXXX";
    const int fd = mkstemp(path);
    ARMGT_CHECK(fd >= 0);
    ARMGT_CHECK(ftruncate(fd, mapped_bytes) == 0);
    close(fd);
    GuestMemoryMap memory;
    const auto status = memory.MapRegion(0, base, mapped_bytes, 0, 3, path, false);
    unlink(path);
    ARMGT_CHECK(status == Status::Ok);

    // Writer: writes marker into image(1, 2)
    constexpr std::array write_gcn{
        0x7e000281u, 0x7e020282u,             // v0 = 1, v1 = 2
        0x7e0402ffu, marker,                  // v2 = marker
        0xf0200100u, 0x00000200u,             // image_store v2, v[0:1], s[0:7] dmask:1 unorm
        0xbf810000u,                          // s_endpgm
    };
    // Reader: loads image(1, 2) and writes it to buffer s[8:11]
    constexpr std::array read_gcn{
        0x7e000281u, 0x7e020282u,             // v0 = 1, v1 = 2
        0xf0000800u, 0x00000200u,             // image_load dmask:8 reads R32 through its alpha selector
        0xbf8c0f70u,                          // s_waitcnt vmcnt(0)
        0xe0700000u, 0x80020200u,             // buffer_store_dword v2, off, s[8:11], 0
        0xbf810000u,                          // s_endpgm
    };
    WriteGuestGcn(memory, writer, write_gcn);
    WriteGuestGcn(memory, reader, read_gcn);
    std::array<std::uint32_t, 16 * 16> original;
    for (std::size_t i = 0; i < original.size(); ++i) original[i] = 0x20000000u + std::uint32_t(i);
    ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));
    std::uint32_t zero = 0;
    ARMGT_CHECK(memory.WriteDirect(result, &zero, sizeof(zero)));
    ARMGT_CHECK(memory.WriteDirect(fence, &zero, sizeof(zero)));

    MetalBackendConfig config{};
    config.create_window = false;
    config.async_compute_execution = retain_gpu;
    config.defer_private_ace_releases = retain_gpu;
    config.compile_compute_program = CompileMetalComputeProgram;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, ring, read_ptr, 256);

    constexpr std::uint32_t img_fmt = (4u << 20) | (4u << 26); // R32Uint
    // The reader consumes the writer in the same ASC stream before its release fence.
    const std::array writer_commands{
        // Dispatch 1 writes a texel through the storage view.
        0xc0027602u, 0x20cu, std::uint32_t(writer >> 8), std::uint32_t(writer >> 40),
        0xc0027602u, 0x212u, 0u, 8u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc0087602u, 0x240u,
        std::uint32_t(image >> 8), img_fmt, 10u | (8u << 14),
        (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
    };
    const std::array sample_and_release{
        // Dispatch 2 reads the storage texture and writes the guest result.
        0xc0027602u, 0x20cu, std::uint32_t(reader >> 8), std::uint32_t(reader >> 40),
        0xc0027602u, 0x212u, 0u, 12u << 1,
        0xc0037602u, 0x207u, 1u, 1u, 1u,
        0xc00c7602u, 0x240u,
        std::uint32_t(image >> 8), img_fmt, 10u | (8u << 14),
        (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
        std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u,
        // RELEASE_MEM publishes the label once the dispatches complete.
        0xc0054902u, 0x43000000u, (1u << 29), std::uint32_t(fence), std::uint32_t(fence >> 32),
        0xdeadbeefu, 0u,
    };
    std::vector<std::uint32_t> stream(writer_commands.begin(), writer_commands.end());
    constexpr std::uint32_t second_marker = 0x40c0ffeeu;
    if (!retain_gpu) {
        // Two partial writes to the same image must preserve both texels and its padded seed.
        constexpr auto second_writer = base + 0x400;
        auto second_gcn = write_gcn;
        second_gcn[0] = 0x7e000282u; // v0 = 2
        second_gcn[3] = second_marker;
        WriteGuestGcn(memory, second_writer, second_gcn);
        auto second = writer_commands;
        second[2] = std::uint32_t(second_writer >> 8);
        stream.insert(stream.end(), second.begin(), second.end());
    }
    stream.insert(stream.end(), sample_and_release.begin(), sample_and_release.end());
    backend.SubmitAsc(1, stream.data(), stream.size());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    std::uint32_t fence_val = 0;
    do {
        backend.PollCompletions();
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &fence_val, sizeof(fence_val)));
        if (fence_val != 0xdeadbeefu) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (fence_val != 0xdeadbeefu && std::chrono::steady_clock::now() < deadline);
    ARMGT_CHECK(fence_val == 0xdeadbeefu);
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == (retain_gpu ? 2 : 3));
    ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted >= 1);
    std::uint32_t consumed = 0;
    ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)));
    ARMGT_CHECK(consumed == marker);
    ARMGT_CHECK(memory.IsSubresourceGpuWritten(image, sizeof(original)) == retain_gpu);
    if (retain_gpu) {
        // ACE wrote a private texture and the graphics queue sampled it after the GPU event.
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == 1);
    }
    if (!retain_gpu) {
        ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == 1);
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == 1);
        std::array<std::uint32_t, 16 * 16> visible{};
        ARMGT_CHECK(memory.ReadNonFaulting(image, visible.data(), sizeof(visible)));
        ARMGT_CHECK(visible[9] == marker);
        // A separate doorbell samples the completed storage image through its
        // alpha selector. The next doorbell must observe an unannounced UMA store.
        ARMGT_CHECK(memory.WriteDirect(result, &zero, sizeof(zero)));
        backend.SubmitAsc(1, sample_and_release.data(), sample_and_release.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker);
        ARMGT_CHECK(memory.WriteDirect(image + 9 * sizeof(marker), &second_marker, sizeof(second_marker)));
        backend.SubmitAsc(1, sample_and_release.data(), sample_and_release.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == second_marker);
        ARMGT_CHECK(memory.WriteDirect(result, &marker, sizeof(marker)));
        ARMGT_CHECK(memory.WriteDirect(image + 9 * sizeof(marker), &marker, sizeof(marker)));
    }

    if (!retain_gpu) {
        // Adjacent read-modify-write dispatches on a private ACE buffer publish in order.
        constexpr auto increment = base + 0x500;
        constexpr std::array increment_gcn{
            0xe0300000u, 0x80000000u, 0xbf8c0070u, // load one dword from s[0:3]
            0x4a000081u,                           // v_add_i32 v0, vcc, 1, v0
            0xe0700000u, 0x80000000u, 0xbf810000u, // store through the same descriptor
        };
        WriteGuestGcn(memory, increment, increment_gcn);
        const std::array sequence{
            0xc0027602u, 0x20cu, std::uint32_t(increment >> 8), std::uint32_t(increment >> 40),
            0xc0027602u, 0x212u, 0u, 4u << 1,
            0xc0037602u, 0x207u, 1u, 1u, 1u,
            0xc0047602u, 0x240u, std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        const auto before = backend.GetTelemetry();
        backend.SubmitAsc(1, sequence.data(), sequence.size());
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker + 2);
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before.ace_batches_submitted + 1);
    }

    if (retain_gpu) {
        // An image producer places this ASC batch on the graphics queue. Its next two
        // dispatches communicate through one buffer while partially writing a second.
        constexpr auto increment = base + 0x500;
        constexpr auto copy = base + 0x600;
        constexpr auto output = result + 32;
        constexpr std::array increment_gcn{
            0xe0300000u, 0x80000000u, 0xbf8c0070u, 0x4a000081u,
            0xe0700000u, 0x80000000u,             // publish the increment through s[0:3]
            0xe0700004u, 0x80010000u, 0xbf810000u, // also write the second word through s[4:7]
        };
        constexpr std::array copy_gcn{
            0xe0300000u, 0x80010000u, 0xbf8c0070u, // load from s[4:7]
            0xe0700000u, 0x80000000u, 0xbf810000u, // store to s[0:3]
        };
        WriteGuestGcn(memory, increment, increment_gcn);
        WriteGuestGcn(memory, copy, copy_gcn);
        std::array<std::uint32_t, 4> guard{17, 18, 19, 20};
        ARMGT_CHECK(memory.WriteDirect(output, guard.data(), sizeof(guard)));
        ARMGT_CHECK(memory.WriteDirect(fence, &zero, sizeof(zero)));
        const std::array tail{
            0xc0027602u, 0x20cu, std::uint32_t(increment >> 8), std::uint32_t(increment >> 40),
            0xc0027602u, 0x212u, 0u, 8u << 1,
            0xc0087602u, 0x240u, std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            std::uint32_t(output), std::uint32_t(output >> 32), 16u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0027602u, 0x20cu, std::uint32_t(copy >> 8), std::uint32_t(copy >> 40),
            0xc0027602u, 0x212u, 0u, 8u << 1,
            0xc0087602u, 0x240u, std::uint32_t(output), std::uint32_t(output >> 32), 16u, 0u,
            std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
            // Read the first dispatch's unchanged source and the second dispatch's destination.
            0xc0031502u, 1u, 1u, 1u, 1u,
            0xc0054902u, 0x43000000u, (1u << 29), std::uint32_t(fence), std::uint32_t(fence >> 32), 7u, 0u,
        };
        std::vector<std::uint32_t> commands(writer_commands.begin(), writer_commands.end());
        commands.insert(commands.end(), tail.begin(), tail.end());
        const auto before = backend.GetTelemetry();
        // Each scheduler turn can flush the batch when its time slice expires.
        // Dispatches serviced together must still forward the buffers in one submission.
        auto submitted = before.command_buffers_submitted;
        const auto check_batch = [&] {
            const auto current = backend.GetTelemetry().command_buffers_submitted;
            ARMGT_CHECK(current - submitted <= 1);
            submitted = current;
        };
        backend.SubmitAsc(1, commands.data(), commands.size());
        check_batch();
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        do {
            backend.PollCompletions();
            check_batch();
            ARMGT_CHECK(memory.ReadNonFaulting(fence, &fence_val, sizeof(fence_val)));
        } while (!fence_val && std::chrono::steady_clock::now() < end);
        ARMGT_CHECK(fence_val == 7);
        ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker + 1);
        std::array<std::uint32_t, 4> actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(output, actual.data(), sizeof(actual)));
        guard[0] = marker + 1;
        guard[1] = marker + 1;
        ARMGT_CHECK(actual == guard);
        ARMGT_CHECK(submitted > before.command_buffers_submitted);
        ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before.compute_dispatches_encoded + 4);
    }

    // DMA_DATA must observe the same texels under both publication policies.
    const std::array dma_stream{
        0xc0055002u, 0u, std::uint32_t(image), std::uint32_t(image >> 32),
        std::uint32_t(dma_dst), std::uint32_t(dma_dst >> 32), std::uint32_t(sizeof(original)),
    };
    backend.SubmitAsc(1, dma_stream.data(), dma_stream.size());
    ARMGT_CHECK(!memory.IsSubresourceGpuWritten(image, sizeof(original)));
    std::array<std::uint32_t, 16 * 16> copied{};
    ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)));
    auto expected = original;
    expected[9] = marker;
    if (!retain_gpu) expected[12] = second_marker;
    ARMGT_CHECK(copied == expected);

    if (retain_gpu) {
        // Learn a complete 1 KiB formatted-store overwrite from a real dispatch.
        // Its next invocation replaces one of two private images on one guest page.
        constexpr auto fill = base + 0x300;
        constexpr auto target = image + 0x500;
        constexpr std::uint32_t pattern = 0x45454545u;
        constexpr std::array fill_gcn{
            0x8f048604u, 0x4a000004u, 0x7e0202ffu, pattern,
            0xe0102000u, 0x80000100u, 0xbf810000u,
        };
        WriteGuestGcn(memory, fill, fill_gcn);
        const std::array fill_commands{
            0xc0027602u, 0x20cu, std::uint32_t(fill >> 8), std::uint32_t(fill >> 40),
            0xc0027602u, 0x212u, 0u, (4u << 1) | (1u << 7),
            0xc0037602u, 0x207u, 64u, 1u, 1u, 0xc0047602u, 0x240u,
            std::uint32_t(target), std::uint32_t(target >> 32) | (4u << 16), 256u, 0x18024004u,
            0xc0031502u, 4u, 1u, 1u, 1u,
        };
        const auto submit = [&](std::span<const std::uint32_t> commands, std::uint32_t label) {
            std::vector<std::uint32_t> packet(commands.begin(), commands.end());
            packet.insert(packet.end(), sample_and_release.end() - 7, sample_and_release.end());
            packet[packet.size() - 2] = label;
            backend.SubmitAsc(1, packet.data(), packet.size());
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            do {
                backend.PollCompletions();
                ARMGT_CHECK(memory.ReadNonFaulting(fence, &fence_val, sizeof(fence_val)));
                if (fence_val != label) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (fence_val != label && std::chrono::steady_clock::now() < until);
            ARMGT_CHECK(fence_val == label);
        };
        decltype(original) filled;
        filled.fill(pattern);
        submit(fill_commands, 1);
        ARMGT_CHECK(memory.ReadNonFaulting(target, copied.data(), sizeof(copied)) && copied == filled);
        ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));
        ARMGT_CHECK(memory.WriteDirect(target, original.data(), sizeof(original)));
        constexpr auto gap = image + sizeof(original);
        ARMGT_CHECK(memory.WriteDirect(gap, &second_marker, sizeof(second_marker)));
        auto target_writer = writer_commands;
        target_writer[15] = std::uint32_t(target >> 8);
        std::vector<std::uint32_t> pair(writer_commands.begin(), writer_commands.end());
        pair.insert(pair.end(), target_writer.begin(), target_writer.end());
        pair.insert(pair.end(), sample_and_release.begin(), sample_and_release.end() - 7);
        submit(pair, 2);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(image, sizeof(original)));
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(target, sizeof(original)));
        submit(fill_commands, 3);
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(image, sizeof(original)));
        ARMGT_CHECK(!memory.IsSubresourceGpuWritten(target, sizeof(original)));
        bool owned = false;
        ARMGT_CHECK(memory.ReadSubresource(target, copied.data(), sizeof(copied), &owned) && !owned);
        ARMGT_CHECK(copied == filled);
        std::uint32_t guard = 0;
        ARMGT_CHECK(memory.ReadSubresource(gap, &guard, sizeof(guard), &owned) && !owned && guard == second_marker);
        backend.SubmitAsc(1, dma_stream.data(), dma_stream.size());
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) && copied == expected);
    }

    if (retain_gpu) {
        // A fresh storage image followed by a release can finish on the private
        // queue. The next DMA must see both the write and the untouched padding.
        constexpr auto fresh = base + 0xc000;
        ARMGT_CHECK(memory.WriteDirect(fresh, original.data(), sizeof(original)));
        ARMGT_CHECK(memory.WriteDirect(fence, &zero, sizeof(zero)));
        auto private_writer = writer_commands;
        private_writer[15] = std::uint32_t(fresh >> 8);
        std::vector<std::uint32_t> private_stream(private_writer.begin(), private_writer.end());
        private_stream.insert(private_stream.end(), sample_and_release.end() - 7, sample_and_release.end());
        const auto before = backend.GetTelemetry().ace_batches_submitted;
        backend.SubmitAsc(1, private_stream.data(), private_stream.size());
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before + 1);
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &fence_val, sizeof(fence_val)) && fence_val == 0);
        const CmdBufDesc disjoint{.dcb_gpu_addr = result, .dcb_size_bytes = 4};
        ARMGT_CHECK(backend.PrepareGraphicsIngress({&disjoint, 1}, true) == GraphicsSubmissionMode::DeferRoot);
        const CmdBufDesc overlapping{.dcb_gpu_addr = fresh + 36, .dcb_size_bytes = 4};
        ARMGT_CHECK(backend.PrepareGraphicsIngress({&overlapping, 1}, true) == GraphicsSubmissionMode::TimeSliced);
        ARMGT_CHECK(memory.ReadNonFaulting(fence, &fence_val, sizeof(fence_val)) && fence_val == 0xdeadbeefu);
        ARMGT_CHECK(memory.ReadNonFaulting(fresh, copied.data(), sizeof(copied)) && copied == expected);
        auto copy_private = dma_stream;
        copy_private[2] = std::uint32_t(fresh);
        backend.SubmitAsc(1, copy_private.data(), copy_private.size());
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) && copied == expected);

        // Feed an ACE-produced image into the next ACE shader before graphics joins the batch.
        constexpr auto image_copy = base + 0x700;
        constexpr auto destination = base + 0xa000;
        constexpr std::array image_copy_gcn{
            0x7e000281u, 0x7e020282u, 0xf0000800u, 0x00000200u, 0xbf8c0f70u,
            0xf0200100u, 0x00020200u, 0xbf810000u,
        };
        WriteGuestGcn(memory, image_copy, image_copy_gcn);
        ARMGT_CHECK(memory.WriteDirect(fresh, original.data(), sizeof(original)));
        ARMGT_CHECK(memory.WriteDirect(destination, original.data(), sizeof(original)));
        const std::array copy_images{
            0xc0027602u, 0x20cu, std::uint32_t(image_copy >> 8), std::uint32_t(image_copy >> 40),
            0xc0027602u, 0x212u, 0u, 16u << 1,
            0xc0107602u, 0x240u,
            std::uint32_t(fresh >> 8), img_fmt, 10u | (8u << 14),
            (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
            std::uint32_t(destination >> 8), img_fmt, 10u | (8u << 14),
            (9u << 28) | (13u << 20) | 0xfacu, 15u << 13, 0u, 0u, 0u,
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        // Hold the five dispatches at a guest wait until the synchronous drain.
        // This tests forwarding within one batch independently of the doorbell time slice.
        constexpr auto gate = fence + 4;
        ARMGT_CHECK(memory.WriteDirect(gate, &zero, sizeof(zero)));
        std::vector<std::uint32_t> chain{
            0xc0053c02u, 0x13u, std::uint32_t(gate), std::uint32_t(gate >> 32), 1u, ~0u, 10u,
        };
        chain.insert(chain.end(), private_writer.begin(), private_writer.end());
        auto second_write = private_writer;
        constexpr auto second_program = base + 0x400;
        auto second_gcn = write_gcn;
        second_gcn[0] = 0x7e000282u; // write (2, 2) in the same private image
        second_gcn[3] = second_marker;
        WriteGuestGcn(memory, second_program, second_gcn);
        second_write[2] = std::uint32_t(second_program >> 8);
        chain.insert(chain.end(), second_write.begin(), second_write.end());
        // Keep the prior destination and the independent source in this ACE batch.
        // The copy only overwrites (1,2) of the already-written destination.
        auto seed_destination = second_write;
        seed_destination[15] = std::uint32_t(destination >> 8);
        chain.insert(chain.end(), seed_destination.begin(), seed_destination.end());
        constexpr auto new_source = base + 0x9000;
        ARMGT_CHECK(memory.WriteDirect(new_source, original.data(), sizeof(original)));
        auto seed_source = seed_destination;
        seed_source[15] = std::uint32_t(new_source >> 8);
        chain.insert(chain.end(), seed_source.begin(), seed_source.end());
        chain.insert(chain.end(), copy_images.begin(), copy_images.end());
        const auto before_chain = backend.GetTelemetry();
        backend.SubmitAsc(1, chain.data(), chain.size());
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before_chain.ace_batches_submitted);
        constexpr std::uint32_t ready = 1;
        ARMGT_CHECK(memory.WriteDirect(gate, &ready, sizeof(ready)));
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before_chain.ace_batches_submitted + 1);
        ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == before_chain.command_buffers_submitted + 1);
        // Rewrite a completed ACE image in a new batch. Its second texel and all
        // untouched seed bytes must survive the private copy.
        // DMA reads a sibling result from that submission, waiting for its writer.
        copy_private[2] = std::uint32_t(new_source);
        backend.SubmitAsc(1, copy_private.data(), copy_private.size());
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) &&
                    copied[9] == original[9] && copied[12] == second_marker);
        auto update = copy_images;
        update[10] = std::uint32_t(new_source >> 8);
        const auto before_update = backend.GetTelemetry().ace_batches_submitted;
        backend.SubmitAsc(1, update.data(), update.size());
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before_update + 1);
        copy_private[2] = std::uint32_t(destination);
        backend.SubmitAsc(1, copy_private.data(), copy_private.size());
        auto expected_copy = expected;
        expected_copy[9] = original[9];
        expected_copy[12] = second_marker;
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) && copied == expected_copy);

        // The graphics-queue reader has a pending buffer write. Only a disjoint image
        // can start concurrently. An overlapping seed must include the preceding store.
        for (const bool overlap : {false, true}) {
            ARMGT_CHECK(memory.WriteDirect(destination, original.data(), sizeof(original)));
            ARMGT_CHECK(memory.WriteDirect(result, &zero, sizeof(zero)));
            auto sample = sample_and_release;
            sample[15] = std::uint32_t(fresh >> 8);
            sample[23] = std::uint32_t(overlap ? destination : result);
            auto write_destination = private_writer;
            write_destination[15] = std::uint32_t(destination >> 8);
            std::vector<std::uint32_t> stream(sample.begin(), sample.end() - 7);
            stream.insert(stream.end(), write_destination.begin(), write_destination.end());
            const auto before = backend.GetTelemetry().ace_batches_submitted;
            backend.SubmitAsc(1, stream.data(), stream.size());
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted == before + (overlap ? 0 : 1));
            backend.SubmitAsc(1, copy_private.data(), copy_private.size());
            auto combined = expected;
            if (overlap) combined[0] = marker;
            ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) && copied == combined);
            if (!overlap) ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker);
        }

        copy_private[2] = std::uint32_t(fresh);
        backend.SubmitAsc(1, copy_private.data(), copy_private.size());
        auto accumulated = expected;
        accumulated[12] = second_marker;
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, copied.data(), sizeof(copied)) && copied == accumulated);

        // Rebind two 8x8 GPU producers as a 16x16 image with a 32-texel pitch.
        // The third microtile is guest padding. Its earlier write must reach RAM,
        // while the first microtile can be replaced entirely by the new shader.
        constexpr auto rectangle = base + 0xe000;
        constexpr auto fill_shader = base + 0x900;
        constexpr auto fill_word = 0x40c0ffeeu;
        constexpr std::array fill_gcn{
            0x8f088308u, 0x8f098309u,             // Workgroup ID (x, y) times 8
            0x4a000008u, 0x4a020209u,             // Add local IDs from v0, v1
            0x7e0402ffu, fill_word,
            0xf0201100u, 0x00000200u, 0xbf810000u,
        };
        WriteGuestGcn(memory, fill_shader, fill_gcn);
        std::array<std::uint32_t, 32 * 16> rectangle_words;
        rectangle_words.fill(0x12345678u);
        ARMGT_CHECK(memory.WriteDirect(rectangle, rectangle_words.data(), sizeof(rectangle_words)));
        for (unsigned offset : {0u, 512u}) {
            auto seed_tile = writer_commands;
            seed_tile[15] = std::uint32_t((rectangle + offset) >> 8);
            seed_tile[17] = 7u | (7u << 14);
            seed_tile[19] = 7u << 13;
            backend.SubmitAsc(1, seed_tile.data(), seed_tile.size());
        }
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(memory.IsSubresourceGpuWritten(rectangle, 256) &&
                    memory.IsSubresourceGpuWritten(rectangle + 512, 256));
        auto fill = writer_commands;
        fill[2] = std::uint32_t(fill_shader >> 8);
        fill[7] = (8u << 1) | (3u << 7) | (1u << 11);
        fill[10] = fill[11] = 8;
        fill[15] = std::uint32_t(rectangle >> 8);
        fill[17] = 15u | (15u << 14);
        fill[19] = 31u << 13;
        fill[24] = fill[25] = 2;
        backend.SubmitAsc(1, fill.data(), fill.size());
        backend.SynchronizeGuestMemory();
        std::uint32_t previous = 0;
        ARMGT_CHECK(memory.ReadNonFaulting(rectangle + 9 * 4, &previous, 4) && previous == rectangle_words[9]);
        ARMGT_CHECK(memory.ReadNonFaulting(rectangle + 512 + 9 * 4, &previous, 4) && previous == marker);
        auto read_rectangle = dma_stream;
        read_rectangle[2] = std::uint32_t(rectangle);
        read_rectangle[6] = sizeof(rectangle_words);
        backend.SubmitAsc(1, read_rectangle.data(), read_rectangle.size());
        rectangle_words[128 + 9] = marker;
        std::fill_n(rectangle_words.begin(), 128, fill_word);
        std::fill_n(rectangle_words.begin() + 256, 128, fill_word);
        decltype(rectangle_words) actual_rectangle;
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, actual_rectangle.data(), sizeof(actual_rectangle)));
        ARMGT_CHECK(actual_rectangle == rectangle_words);

        // Eight Z slices have independent visible and padded microtiles at pitch 16.
        // Seed the last slice on the GPU before replacing the entire visible volume.
        constexpr auto volume = rectangle;
        constexpr auto volume_shader = base + 0xa00;
        constexpr std::array volume_gcn{
            0x8f088208u, 0x8f098209u, 0x8f0a820au, // Workgroup IDs times four
            0x4a000008u, 0x4a020209u, 0x4a04040au, // Add the three local coordinates
            0x7e0602ffu, fill_word,
            0xf0201100u, 0x00000300u, 0xbf810000u,
        };
        WriteGuestGcn(memory, volume_shader, volume_gcn);
        constexpr unsigned slice_words = 16 * 8;
        std::array<std::uint32_t, 8 * slice_words> volume_words;
        volume_words.fill(0x13572468u);
        ARMGT_CHECK(memory.WriteDirect(volume, volume_words.data(), sizeof(volume_words)));
        for (unsigned tile : {14u, 15u}) {
            auto seed = writer_commands;
            seed[15] = std::uint32_t((volume + tile * 256) >> 8);
            seed[17] = 7u | (7u << 14);
            seed[19] = 7u << 13;
            backend.SubmitAsc(1, seed.data(), seed.size());
        }
        backend.SynchronizeGuestMemory();
        auto fill_volume = fill;
        fill_volume[2] = std::uint32_t(volume_shader >> 8);
        fill_volume[7] = (8u << 1) | (7u << 7) | (2u << 11);
        fill_volume[10] = fill_volume[11] = fill_volume[12] = 4;
        fill_volume[17] = 7u | (7u << 14);
        fill_volume[18] = (10u << 28) | (13u << 20) | 0xfacu;
        fill_volume[19] = (15u << 13) | 7u;
        fill_volume[26] = 2;
        backend.SubmitAsc(1, fill_volume.data(), fill_volume.size());
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(memory.ReadNonFaulting(volume + 14 * 256 + 9 * 4, &previous, 4) && previous == volume_words[0]);
        auto read_volume = read_rectangle;
        read_volume[6] = sizeof(volume_words);
        backend.SubmitAsc(1, read_volume.data(), read_volume.size());
        volume_words[15 * 64 + 9] = marker;
        for (unsigned z = 0; z < 8; ++z) std::fill_n(volume_words.begin() + z * slice_words, 64, fill_word);
        decltype(volume_words) actual_volume;
        ARMGT_CHECK(memory.ReadNonFaulting(dma_dst, actual_volume.data(), sizeof(actual_volume)));
        ARMGT_CHECK(actual_volume == volume_words);

        constexpr auto scalar_reader = base + 0x300;
        constexpr std::array scalar_gcn{
            0xc0050900u, 0xbf8c007fu, // s_load_dword s10, s[8:9], 0 then wait for the scalar load
            0x7e00020au,             // v_mov_b32 v0, s10
            0xe0700000u, 0x80010000u, 0xbf810000u, // buffer_store_dword v0, off, s[4:7]
        };
        WriteGuestGcn(memory, scalar_reader, scalar_gcn);
        constexpr auto scalar_address = image + 9 * sizeof(std::uint32_t);
        const std::array consume{
            0xc0027602u, 0x20cu, std::uint32_t(scalar_reader >> 8), std::uint32_t(scalar_reader >> 40),
            0xc0027602u, 0x212u, 0u, 10u << 1,
            0xc0067602u, 0x244u, std::uint32_t(result), std::uint32_t(result >> 32), 4u, 0u,
            std::uint32_t(scalar_address), std::uint32_t(scalar_address >> 32),
            0xc0031502u, 1u, 1u, 1u, 1u,
        };
        for (unsigned pass = 0; pass < 2; ++pass) {
            ARMGT_CHECK(memory.WriteDirect(image, original.data(), sizeof(original)));
            ARMGT_CHECK(memory.WriteDirect(result, &zero, sizeof(zero)));
            backend.SubmitAsc(1, writer_commands.data(), writer_commands.size());
            ARMGT_CHECK(memory.IsSubresourceGpuWritten(scalar_address, sizeof(marker)));
            backend.SubmitAsc(1, consume.data(), consume.size());
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(memory.ReadNonFaulting(result, &consumed, sizeof(consumed)) && consumed == marker);
        }
    }
}

id<MTLBuffer> DrawTriangle(id<MTLDevice> device, id<MTLCommandQueue> queue,
                           const PreparedPrograms& programs, const armgt::MetalRasterPipeline& pipeline,
                           std::array<std::span<const armgt::MetalTessellationResource>, 2> resources = {}) {
    constexpr auto format = MTLPixelFormatBGRA8Unorm;
    std::string error;
       const armgt::MetalRasterTarget target{
           MakeAttachment(device, format), MakeAttachment(device, MTLPixelFormatDepth32Float),
           MTLClearColorMake(3.0 / 255, 5.0 / 255, 7.0 / 255, 1), 0.75,
       };
       id<MTLCommandBuffer> commands = [queue commandBuffer];
       ARMGT_CHECK(commands);
       id<MTLBuffer> index_buffer = [device newBufferWithBytes:programs.indices.data()
                                                        length:sizeof(programs.indices)
                                                       options:MTLResourceStorageModeShared];
       ARMGT_CHECK(index_buffer);
       const armgt::MetalRasterDraw draw{
           armgt::MetalRasterIndexBuffer{programs.geometry, index_buffer, 0},
           std::nullopt,
           resources,
       };
       const bool encoded = pipeline.EncodePass(commands, target, {&draw, 1}, error);
       if (!encoded) {
           std::fprintf(stderr, "Metal draw encoding failed: %s\n", error.c_str());
       }
       ARMGT_CHECK(encoded);

       id<MTLBuffer> readback = [device newBufferWithLength:kExtent * kRowPitch
                                                   options:MTLResourceStorageModeShared];
       id<MTLBlitCommandEncoder> blit = [commands blitCommandEncoder];
       ARMGT_CHECK(readback && blit);
       [blit copyFromTexture:target.color
                 sourceSlice:0
                 sourceLevel:0
                sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(kExtent, kExtent, 1)
                    toBuffer:readback
           destinationOffset:0
      destinationBytesPerRow:kRowPitch
    destinationBytesPerImage:kExtent * kRowPitch];
       [blit endEncoding];
       [commands commit];
       [commands waitUntilCompleted];
       if (commands.status != MTLCommandBufferStatusCompleted) {
           const char* detail = commands.error.localizedDescription.UTF8String;
           std::fprintf(stderr, "Metal draw failed: %s\n", detail ? detail : "(no detail)");
       }
       ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    return readback;
}

void CheckSampledImageGuards() {
    using namespace armgt;
    MetalVerifiedShaderImage image{0, 1, 24, MetalGuestTextureFormat::Rg11b10Float,
                                   MetalGuestTextureType::Texture2D, 1, true};
    image.dynamic_float_format = true;
    std::array<std::uint32_t, 32> flat{};
    const auto sample = std::span{flat}.subspan<24, 8>();
    sample[0] = 0x80000000u;
    sample[1] = 1u << 20;
    sample[2] = 1u;
    sample[3] = 0x94800003u;
    const MetalSampledImageGuard guard{image, false};
    const MetalSampledImageGuard null_only{image, true};
    ARMGT_CHECK(!guard.inline_mask && !guard.Matches(flat) && !null_only.Matches(flat));
    ARMGT_CHECK(!guard.Matches(std::span{flat}.first<31>()));
    for (unsigned selectors = 0; selectors < 4096; ++selectors) {
        sample[3] = 0x94800000u | selectors;
        bool valid = true;
        for (unsigned channel = 0; channel < 4; ++channel) {
            const auto select = (selectors >> (3 * channel)) & 7;
            valid &= select != 2 && select != 3;
        }
        ARMGT_CHECK(guard.Matches(flat) == valid);
        ARMGT_CHECK(!null_only.Matches(flat));
        ARMGT_CHECK(DecodeMetalGuestTexture(sample, MetalGuestTextureFormat::R8Unorm,
                                             image.type).has_value() == valid);
    }
    sample[3] = 0x94800003u;
    sample[0] = 0;
    ARMGT_CHECK(guard.Matches(flat) && null_only.Matches(flat));
    sample[0] = 128;
    sample[1] = 0;
    ARMGT_CHECK(guard.Matches(flat) && !null_only.Matches(flat));
    sample[1] = 1u << 20;
    sample[3] &= 0x7fffffffu;
    ARMGT_CHECK(guard.Matches(flat) && null_only.Matches(flat));
    auto& split = image.multi_load.emplace();
    split.load_mask = 0x09;
    split.offsets[0] = 2;
    split.offsets[3] = 9;
    split.immediates[1] = 1u << 20;
    flat[2] = 128;
    flat[9] = 0x94800010u;
    const MetalSampledImageGuard mixed{image, false};
    ARMGT_CHECK(mixed.inline_mask == 0x204 && !mixed.Matches(flat));
    flat[9] = 0x94800facu;
    ARMGT_CHECK(mixed.Matches(flat));
}

void CheckFragmentTransitionGuards() {
    using namespace armgt;
    MetalVerifiedShaderStage from{};
    for (const std::uint32_t slot : {1u, 2u}) {
        const auto offset = 8 * slot;
        from.images.push_back({0, slot, offset, MetalGuestTextureFormat::Rg11b10Float,
                               MetalGuestTextureType::Texture2DArray});
        from.program.quick_desc_words.push_back({offset + 1, 0x3ff00000u, 0x1c700000u});
        from.program.quick_desc_words.push_back({offset + 3, 0xf0000000u, 0xb0000000u});
    }
    from.program.quick_desc_words.push_back({27, 0xf0000000u, 0xd0000000u});
    auto to = from;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, to));
    to.program.quick_desc_words.back().value = 0x90000000u;
    ARMGT_CHECK(ArrayToSingleImageTransition(from, to) == 0);
    std::erase_if(to.program.quick_desc_words, [](const auto& w) { return w.mask == 0x3ff00000u; });
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, to));
    for (auto& image : to.images) image.dynamic_float_format = true;
    ARMGT_CHECK(ArrayToSingleImageTransition(from, to) == 2);
    auto other = to;
    other.images[0].descriptor_binding++;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, other));
    other = to;
    other.images[1].writable = true;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, other));
    other = to;
    other.program.quick_desc_words.front().value = 0x90000000u;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, other));
    other = to;
    other.program.quick_desc_words.back().value = 0xb0000000u;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, other));
    other = to;
    other.program.quick_desc_words.back().mask = 0x80000000u;
    ARMGT_CHECK(!ArrayToSingleImageTransition(from, other));
}

void CheckRaceProgramRestore(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    using namespace armgt;
    using namespace std::chrono_literals;
    char tmp[] = "/tmp/armgt-race-program-XXXXXX";
    ARMGT_CHECK(mkdtemp(tmp));
    const std::filesystem::path directory(tmp);
    const auto marker = directory / "phase";
    std::atomic_uint active{0};
    const std::string key(64, 'c');
    const auto profile = directory / ("armgt-race-" + key + ".bin");
    const auto wait = [](auto predicate) {
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (!predicate() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
        ARMGT_CHECK(predicate());
    };
    setenv("ARMGT_RACE_PHASE_FILE", marker.c_str(), 1);
    setenv("ARMGT_RACE_KEY", key.c_str(), 1);
    setenv("ARMGT_RACE_PREWARM", "record", 1);
    OpenMetalGraphicsStageCache(directory);
    OpenMetalSpirvMslCache(directory);
    GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    const auto decoded = MetalGraphicsPm4Decoder{}.Decode(programs.dcb);
    const auto& draws = std::get<std::vector<MetalGuestDraw>>(decoded);
    ARMGT_CHECK(draws.size() == 1);
    const auto& draw = draws.front();
    std::string error;
    auto live = CompileMetalRasterPrograms(memory, draw, error);
    ARMGT_CHECK(live && live->fragment && live->vertex.srt);
    live->deferred_draws = 120;
    const MetalRasterPrograms guest{live->vertex.program.spirv, live->fragment->program.spirv, true, true};
    MetalRasterColorLayout layout{};
    layout[0].format = MTLPixelFormatBGRA8Unorm;
    const auto depth = MTLPixelFormatDepth32Float;
    const auto topology = MTLPrimitiveTopologyClassTriangle;
    auto race = MetalRaceWarmup::Open(device, directory, active, RestoreMetalRasterPrograms);
    const auto mark = [&](const char* value) {
        std::ofstream(marker) << value << '\n';
        wait([&] { return race->PhaseName() == value; });
    };
    mark("loading");
    mark("countdown");
    mark("racing");
    auto pipeline = MetalRasterPipeline::Create(device, guest, layout, error, depth, topology, false,
                                                 nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(pipeline);
    const auto render = [&](const MetalRasterPipeline& pso, const MetalVerifiedRasterPrograms& verified) {
        std::array<std::vector<MetalTessellationResource>, 2> resources;
        const auto bind = [&](unsigned index, MetalGuestGraphicsStage stage, const MetalVerifiedShaderStage& shader,
                              std::span<const MetalTessellationBinding> layout) {
            const auto inputs = PrepareMetalShaderStageInputs(memory, draw.state.Program(stage), shader,
                                                               draw.state.viewport, layout, error);
            ARMGT_CHECK(inputs);
            for (const auto& value : inputs->bindings) {
                std::span<const std::byte> bytes;
                if (std::holds_alternative<MetalShaderStageInputs::AuxData>(value)) {
                    bytes = std::as_bytes(std::span{&inputs->aux, 1});
                } else {
                    ARMGT_CHECK(std::holds_alternative<MetalShaderStageInputs::FlatBuffer>(value));
                    bytes = std::as_bytes(inputs->FlatWords());
                }
                id<MTLBuffer> buffer = [device newBufferWithBytes:bytes.data() length:bytes.size()
                                                          options:MTLResourceStorageModeShared];
                ARMGT_CHECK(buffer);
                resources[index].push_back(MetalTessellationBuffer{buffer, 0, bytes.size()});
            }
        };
        bind(0, MetalGuestGraphicsStage::Vs, verified.vertex, pso.VertexBindings());
        bind(1, MetalGuestGraphicsStage::Ps, *verified.fragment, pso.FragmentBindings());
        return DrawTriangle(device, queue, programs, pso, {resources[0], resources[1]});
    };
    auto baseline = render(*pipeline, *live);
    race->Encoded(*pipeline, 1, &*live, &draw.state);
    mark("complete");
    wait([&] { return std::filesystem::exists(profile); });
    race.reset();
    // Close all on-disk indexes before the new load.
    OpenMetalGraphicsStageCache(directory / "empty");
    OpenMetalGraphicsStageCache(directory);
    OpenMetalSpirvMslCache({});
    OpenMetalSpirvMslCache(directory);
    std::filesystem::remove(marker);
    setenv("ARMGT_RACE_PREWARM", "replay", 1);
    race = MetalRaceWarmup::Open(device, directory, active, RestoreMetalRasterPrograms);
    mark("loading");
    std::vector<MetalVerifiedRasterPrograms> restored;
    wait([&] { return race->ReadyCount() == 1; });
    // The last ready batch can land between the last grid frame and
    // countdown. Its bindings must survive even if the worker has stopped.
    mark("countdown");
    wait([&] {
        race->MergePrograms(restored);
        return restored.size() == 1;
    });
    mark("racing");
    ARMGT_CHECK(restored.front().restored_from_load && restored.front().fragment);
    ARMGT_CHECK(restored.front().vertex.cached_image_sample_usage);
    ARMGT_CHECK(restored.front().fragment->cached_image_sample_usage);
    const auto pso = CompileProfile().pso_n.load(), lib = CompileProfile().lib_n.load();
    const auto selected = SelectMetalGraphicsBatches(memory, draws, restored, {}, error);
    ARMGT_CHECK(selected && selected->size() == 1 && selected->front().shader_set == 0);
    auto changed = draws;
    changed[0].state.shaders.vgt_instance_step_rate_0++;
    ARMGT_CHECK(!SelectMetalGraphicsBatches(memory, changed, restored, {}, error));
    changed = draws;
    auto& ps = changed[0].state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)];
    ps.words[0] = static_cast<std::uint32_t>(kAlternateFragmentAddress >> 8);
    ARMGT_CHECK(!SelectMetalGraphicsBatches(memory, changed, restored, {}, error));
    const MetalRasterPrograms loaded{restored[0].vertex.program.spirv, restored[0].fragment->program.spirv, true, true};
    ARMGT_CHECK(restored[0].prepared_stages);
    const auto checked_recipe = [&](MetalRasterPrograms input) {
        const auto recipe = MetalRaceRecipe::From(input, layout, depth, topology, false, 1, &restored[0]);
        ARMGT_CHECK(recipe == MetalRaceRecipe::From(input, layout, depth, topology, false, 1));
        return recipe.stages;
    };
    const auto exact = checked_recipe(loaded);
    auto alternative = loaded;
    alternative.flip_vertex_y = false;
    ARMGT_CHECK(checked_recipe(alternative) != exact);
    alternative = loaded;
    alternative.guest_bindings = false;
    ARMGT_CHECK(checked_recipe(alternative) == MetalRasterStagePair{});
    for (const bool vertex : {true, false}) {
        alternative = loaded;
        auto& span = vertex ? alternative.vertex : alternative.fragment;
        std::vector<std::uint32_t> words(span.begin(), span.end());
        ARMGT_CHECK(!words.empty());
        words.back() ^= 1u;
        span = words;
        ARMGT_CHECK(checked_recipe(alternative) != exact);
        alternative = loaded;
        auto& shorter = vertex ? alternative.vertex : alternative.fragment;
        shorter = shorter.first(shorter.size() - 1);
        ARMGT_CHECK(checked_recipe(alternative) != exact);
    }
    auto ready = MetalRasterPipeline::Create(device, loaded, layout, error, depth, topology, false,
                                              nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(ready && !race->CanReplay());
    auto readback = render(*ready, restored.front());
    for (unsigned row = 0; row < kExtent; ++row) {
        ARMGT_CHECK(!std::memcmp(static_cast<const std::uint8_t*>(baseline.contents) + row * kRowPitch,
                                 static_cast<const std::uint8_t*>(readback.contents) + row * kRowPitch, kExtent * 4));
    }
    ARMGT_CHECK(pso == CompileProfile().pso_n.load() && lib == CompileProfile().lib_n.load());
    // A changed shader must still compile through the ordinary live path.
    std::vector<MetalVerifiedTessellationPrograms> tess;
    const auto fresh = ResolveMetalGraphicsBatches(memory, changed, restored, tess,
                                                   {CompileMetalRasterPrograms, {}}, error);
    ARMGT_CHECK(fresh && fresh->size() == 1 && fresh->front().shader_set == 1);
    race.reset();
    // An array changing to a single image can invalidate many visible
    // materials together. Exercise this load without any previous race plan.
    constexpr std::array sampled{
        0xbeeb03ffu, 0u, 0x7e0002f0u, 0x7e0202f0u,
        0x7e040280u,              // v2 = 0 (array layer).
        0xf09c4100u, 0x00600200u, // image_sample_lz with array addressing.
        0xbf8c0f70u, 0x7e060280u, 0x7e0802f2u,
        0xf800180fu, 0x04030302u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kAlternateFragmentAddress, sampled);
    auto array_draw = changed.front();
    auto& array_ps = array_draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)];
    array_draw.state.shaders.color_control = 0x00cc0010u;
    array_ps.words[3] = 16u << 1;
    array_ps.words[4] = std::uint32_t((kGuestBase + 0x2000) >> 8);
    array_ps.words[5] = 0x00a00000;
    array_ps.words[6] = 3u | (3u << 14);
    array_ps.words[7] = 0xd0d00fac;
    auto single_draw = array_draw;
    single_draw.state.programs[static_cast<std::size_t>(MetalGuestGraphicsStage::Ps)].words[7] = 0x90d00fac;
    auto array_program = CompileMetalRasterPrograms(memory, array_draw, error);
    auto single_program = CompileMetalRasterPrograms(memory, single_draw, error);
    ARMGT_CHECK(array_program && array_program->fragment && single_program && single_program->fragment);
    const MetalRasterPrograms array_shader{array_program->vertex.program.spirv,
                                            array_program->fragment->program.spirv, true, true};
    const MetalRasterPrograms single_shader{single_program->vertex.program.spirv,
                                             single_program->fragment->program.spirv, true, true};
    ARMGT_CHECK(IdentifyRasterStages(array_shader) != IdentifyRasterStages(single_shader));
    const auto reused = CompileMetalRasterPrograms(memory, array_draw, error);
    ARMGT_CHECK(reused && reused->fragment);
    const auto id = [](const MetalVerifiedShaderProgram& p) {
        return MetalRecordedRasterProgram::Stage{*p.orb_hash, p.resources1, p.resources2, p.disk_specialization};
    };
    ARMGT_CHECK(id(reused->fragment->program) == id(array_program->fragment->program));
    ARMGT_CHECK(FindMetalFragmentTransition(id(reused->fragment->program)) == id(single_program->fragment->program));
    ARMGT_CHECK(PrepareMetalGuestRasterPrograms(single_shader, error));
    OpenMetalGraphicsStageCache(directory / "empty");
    OpenMetalGraphicsStageCache(directory);
    OpenMetalSpirvMslCache({});
    OpenMetalSpirvMslCache(directory);
    std::filesystem::remove(profile);
    std::filesystem::remove(marker);
    setenv("ARMGT_RACE_PREWARM", "current", 1);
    race = MetalRaceWarmup::Open(device, directory, active, RestoreMetalRasterPrograms, FindMetalFragmentTransition);
    mark("loading");
    mark("grid");
    auto first = MetalRasterPipeline::Create(device, array_shader, layout, error, depth, topology, false,
                                              nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(first);
    // The async worker can offer a variant before the first live encode.
    // Seeing it again from the render thread must not duplicate it.
    race->Consider(*first, *array_program, array_draw.state);
    wait([&] { return race->ReadyCount() == 1; });
    race->Encoded(*first, 1, &*array_program, &array_draw.state);
    auto other_layout = layout;
    other_layout[0].format = MTLPixelFormatRGBA8Unorm;
    auto other = MetalRasterPipeline::Create(device, array_shader, other_layout, error, depth, topology, false,
                                              nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(other);
    race->Encoded(*other, 1, &*array_program, &array_draw.state);
    restored.clear();
    wait([&] {
        race->MergePrograms(restored);
        return restored.size() == 1 && race->ReadyCount() == 2;
    });
    mark("countdown");
    mark("racing");
    ARMGT_CHECK(restored.front().vertex.cached_image_sample_usage);
    ARMGT_CHECK(restored.front().fragment && restored.front().fragment->cached_image_sample_usage);
    const auto at_go = CompileProfile().pso_n.load(), lib_at_go = CompileProfile().lib_n.load();
    ARMGT_CHECK(!SelectMetalGraphicsBatches(memory, {&array_draw, 1}, restored, {}, error));
    ARMGT_CHECK(SelectMetalGraphicsBatches(memory, {&single_draw, 1}, restored, {}, error));
    const auto at_transition = MetalRasterPipeline::Create(device, single_shader, layout, error, depth, topology,
                                                            false, nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(at_transition && race->ReadyCount() == 1);
    const auto second_layout = MetalRasterPipeline::Create(device, single_shader, other_layout, error, depth, topology,
                                                            false, nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(second_layout && !race->CanReplay());
    RasterSelectorProofs fallback;
    ARMGT_CHECK(&at_transition->SelectorProofs(fallback) != &fallback);
    ARMGT_CHECK(&second_layout->SelectorProofs(fallback) == &at_transition->SelectorProofs(fallback));
    ARMGT_CHECK(&first->SelectorProofs(fallback) == &fallback);
    ARMGT_CHECK(at_go == CompileProfile().pso_n.load() && lib_at_go == CompileProfile().lib_n.load());
    ARMGT_CHECK(!std::filesystem::exists(profile));
    race.reset();
    // A material first observed *after* GO must still produce its exact
    // transition. The manual launcher has no marker or synthetic track key.
    setenv("ARMGT_CONTINUOUS_PREWARM", "1", 1);
    for (int scenario : {0, 1, 2}) {
        const bool manual = scenario != 0;
        const bool already_prepared = scenario == 2;
        // Isolate live-transition prediction from any earlier learned order.
        std::filesystem::remove(directory / pipeline_catalog::kFilename);
        if (already_prepared) {
            std::array known{MetalRaceRecipe::From(single_shader, layout, depth, topology, false, 1)};
            ARMGT_CHECK(pipeline_catalog::Merge(directory, known));
        }
        std::filesystem::remove(marker);
        if (manual) {
            unsetenv("ARMGT_RACE_PHASE_FILE");
            unsetenv("ARMGT_RACE_KEY");
            unsetenv("ARMGT_RACE_PREWARM");
        }
        race = MetalRaceWarmup::Open(device, directory, active, RestoreMetalRasterPrograms, FindMetalFragmentTransition);
        ARMGT_CHECK(race);
        if (!manual) {
            mark("loading");
            mark("countdown");
            mark("racing");
        }
        ARMGT_CHECK(!race->Loading() && race->PhaseName() == "racing");
        // A ready PSO with no guest guards must still allow the exact
        // transition and its selectors to be restored on a live match.
        if (already_prepared) wait([&] { return race->ReadyCount() == 1; });
        auto late = MetalRasterPipeline::Create(device, array_shader, layout, error, depth, topology, false,
                                                 nullptr, 1, nullptr, race.get());
        ARMGT_CHECK(late);
        race->Encoded(*late, 1, &*array_program, &array_draw.state);
        restored.clear();
        wait([&] {
            race->MergePrograms(restored);
            return restored.size() == 1 && race->ReadyCount() == 1;
        });
        const auto pso = CompileProfile().pso_n.load(), lib = CompileProfile().lib_n.load();
        auto used = MetalRasterPipeline::Create(device, single_shader, layout, error, depth, topology, false,
                                                 nullptr, 1, nullptr, race.get());
        ARMGT_CHECK(used && !race->CanReplay());
        ARMGT_CHECK(pso == CompileProfile().pso_n.load() && lib == CompileProfile().lib_n.load());
        if (!manual) mark("complete");
        race.reset();
        ARMGT_CHECK(!std::filesystem::exists(profile));
    }
    unsetenv("ARMGT_CONTINUOUS_PREWARM");
    // Interactive recording is independent of prewarm and never needs a
    // fingerprint, a restore callback or a prediction worker. Simulate an
    // interruption by checking the durable prefix while the owner is live.
    const auto list = directory / pipeline_catalog::kFilename;
    std::filesystem::remove(list);
    setenv("ARMGT_LEARN_PIPELINES", "0", 1);
    ARMGT_CHECK(!MetalRaceWarmup::Open(device, directory, active));
    setenv("ARMGT_LEARN_PIPELINES", "1", 1);
    race = MetalRaceWarmup::Open(device, directory, active);
    ARMGT_CHECK(race && !race->Loading() && !race->CaptureDescriptors() && !race->CanReplay());
    const auto first_key = MetalRaceRecipe::From(array_shader, layout, depth, topology, false, 1);
    const auto late_key = MetalRaceRecipe::From(single_shader, layout, depth, topology, false, 1);
    ARMGT_CHECK(first_key != late_key);
    auto first_draw = MetalRasterPipeline::Create(device, array_shader, layout, error, depth, topology, false,
                                                   nullptr, 1, nullptr, race.get());
    auto late_draw = MetalRasterPipeline::Create(device, single_shader, layout, error, depth, topology, false,
                                                  nullptr, 1, nullptr, race.get());
    ARMGT_CHECK(first_draw && late_draw);
    race->Encoded(*late_draw, 0);
    race->Encoded(*first_draw, 1);
    race->Encoded(*first_draw, 7);
    wait([&] { return std::filesystem::exists(list); });
    const std::vector<MetalRaceRecipe> prefix{first_key};
    ARMGT_CHECK(pipeline_catalog::Read(directory) == prefix);
    ARMGT_CHECK(!race->CanReplay());
    race->Encoded(*late_draw, 1);
    race.reset();
    const std::vector<MetalRaceRecipe> all_used{first_key, late_key};
    ARMGT_CHECK(pipeline_catalog::Read(directory) == all_used);
    pipeline_catalog::Commit commit;
    ARMGT_CHECK(pipeline_catalog::Merge(directory, all_used, &commit));
    ARMGT_CHECK(!commit.added && commit.total == 2);
    // Ignore broken records. Do not follow a link when replacing a list.
    std::ofstream(list, std::ios::trunc | std::ios::binary) << "bad";
    ARMGT_CHECK(pipeline_catalog::Merge(directory, all_used, &commit));
    ARMGT_CHECK(commit.added == 2 && commit.total == 2 && pipeline_catalog::Read(directory) == all_used);
    const auto preserved = directory / "preserved";
    std::filesystem::rename(list, preserved);
    std::filesystem::create_symlink(preserved, list);
    ARMGT_CHECK(!pipeline_catalog::Merge(directory, all_used, &commit));
    ARMGT_CHECK(commit.added == 0 && commit.total == 0 && std::filesystem::is_symlink(list));
    ARMGT_CHECK(!std::filesystem::exists(profile));
    unsetenv("ARMGT_LEARN_PIPELINES");
    OpenMetalSpirvMslCache({});
    unsetenv("ARMGT_RACE_PHASE_FILE");
    unsetenv("ARMGT_RACE_KEY");
    unsetenv("ARMGT_RACE_PREWARM");
    std::filesystem::remove_all(directory);
    std::puts("Restored an exact late specialization before countdown and rejected changed state and code");
}

void CheckRacePipelineWarmup(id<MTLDevice> device, id<MTLCommandQueue> queue, const PreparedPrograms& programs) {
    using namespace armgt;
    using namespace std::chrono_literals;
    char tmp[] = "/tmp/armgt-race-XXXXXX";
    ARMGT_CHECK(mkdtemp(tmp));
    const std::filesystem::path directory(tmp);
    const auto marker = directory / "phase";
    const std::string key(64, 'e');
    const auto profile = directory / ("armgt-race-" + key + ".bin");
    const auto archive = directory / "armgt-race-v1.metalarc";
    std::atomic_uint active{0};
    std::string error;
    std::vector<std::uint32_t> alternate(std::begin(kFragmentGcn), std::end(kFragmentGcn));
    alternate[3] = 0x3f800000;
    auto red = Compile(GcnGraphicsStage::Fragment, alternate);
    const std::array<MetalRasterPrograms, 3> guest{{
        {programs.vertex, programs.fragment, true, true},
        {programs.vertex, programs.fragment, true, false},
        {programs.vertex, red, true, true},
    }};
    constexpr auto format = MTLPixelFormatBGRA8Unorm;
    constexpr auto depth = MTLPixelFormatDepth32Float;
    constexpr auto topology = MTLPrimitiveTopologyClassTriangle;
    MetalRasterColorLayout layout{};
    layout[0].format = format;
    auto wait_until = [](auto predicate) {
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (!predicate() && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(2ms);
        ARMGT_CHECK(predicate());
    };
    setenv("ARMGT_RACE_PHASE_FILE", marker.c_str(), 1);
    setenv("ARMGT_RACE_KEY", key.c_str(), 1);
    setenv("ARMGT_RACE_PREWARM", "off", 1);
    ARMGT_CHECK(!MetalRaceWarmup::Open(device, directory, active));
    setenv("ARMGT_RACE_ARCHIVE_MIB", "1", 1);
    setenv("ARMGT_RACE_PREWARM", "record", 1);
    OpenMetalSpirvMslCache(directory);
    auto race = MetalRaceWarmup::Open(device, directory, active);
    auto mark = [&](const char* value) {
        std::ofstream(marker) << value << '\n';
        wait_until([&] { return race->PhaseName() == value; });
    };
    const auto render = [&](const MetalRasterPrograms& shader) {
        auto pipeline = MetalRasterPipeline::Create(device, shader, layout, error, depth, topology, false,
                                                      nullptr, 1, nullptr, race.get());
        ARMGT_CHECK(pipeline);
        auto readback = DrawTriangle(device, queue, programs, *pipeline);
        race->Encoded(*pipeline, 1);
        std::vector<std::uint8_t> pixels;
        for (unsigned row = 0; row < kExtent; ++row) {
            const auto* bytes = static_cast<const std::uint8_t*>(readback.contents) + row * kRowPitch;
            pixels.insert(pixels.end(), bytes, bytes + kExtent * 4);
        }
        return pixels;
    };
    std::array<std::vector<std::uint8_t>, 3> baseline;
    mark("loading");
    ARMGT_CHECK(!race->Loading());
    baseline[0] = render(guest[0]);
    mark("grid");
    baseline[1] = render(guest[1]);
    mark("countdown");
    mark("racing");
    baseline[2] = render(guest[2]);
    ARMGT_CHECK(!std::filesystem::exists(profile) && !std::filesystem::exists(archive));
    ARMGT_CHECK(race->CaptureDescriptors());
    mark("complete");
    wait_until([&] { return std::filesystem::exists(archive); });
    ARMGT_CHECK(std::filesystem::exists(profile) && std::filesystem::file_size(archive) <= (1u << 20));
    race.reset();
    ARMGT_CHECK(baseline[0] != baseline[1] && baseline[0] != baseline[2]);
    const auto recipe = MetalRaceRecipe::From(guest[0], layout, depth, topology, false, 1);
    {
        MetalRasterReplayCache lookups;
        ARMGT_CHECK(!lookups.Peek(0, guest[0].flip_vertex_y));
        const auto probe = [&](std::size_t index, std::uint64_t publication, const MetalRasterPrograms& program,
                               const MetalRasterColorLayout& colors, bool expect_query, unsigned samples = 1) {
            const auto* key = lookups.Lookup(index, publication, program, colors, depth, topology, false, samples);
            ARMGT_CHECK(bool(key) == expect_query);
            if (key) ARMGT_CHECK(*key == MetalRaceRecipe::From(program, colors, depth, topology, false, samples));
            if (program.guest_bindings) {
                const auto* pair = lookups.Peek(index, program.flip_vertex_y);
                ARMGT_CHECK(pair && *pair == MetalRaceRecipe::From(program, colors, depth, topology, false, samples).stages);
            }
        };
        probe(0, 1, guest[0], layout, true);
        ARMGT_CHECK(!lookups.Peek(0, !guest[0].flip_vertex_y));
        for (int i = 0; i < 64; ++i) probe(0, 1, guest[0], layout, false);
        // A newly prepared pipeline must be discoverable even if every
        // previous draw of this batch missed the very same recipe.
        probe(0, 2, guest[0], layout, true);
        auto other_layout = layout;
        other_layout[0].state.write_mask ^= 1u;
        probe(0, 2, guest[0], other_layout, true);
        probe(0, 2, guest[0], other_layout, false);
        probe(0, 2, guest[0], layout, true);
        probe(0, 2, guest[0], layout, true, 4);
        probe(0, 2, guest[0], layout, true);
        auto upside_down = guest[0];
        upside_down.flip_vertex_y = !upside_down.flip_vertex_y;
        probe(0, 2, upside_down, layout, true);
        probe(0, 2, guest[0], layout, false);
        probe(MetalRasterReplayCache::kSlots, 2, guest[2], layout, true);
        ARMGT_CHECK(!lookups.Peek(0, guest[2].flip_vertex_y));
        probe(0, 2, guest[0], layout, true);
        auto native = guest[0];
        native.guest_bindings = false;
        probe(0, 2, native, layout, false);
    }
    OpenMetalSpirvMslCache({});
    MetalFunctionCache isolated;
    ARMGT_CHECK(!recipe.Replay(device, isolated, error));
    OpenMetalSpirvMslCache(directory);
    auto stale = recipe;
    ++stale.stages.fragment.h2;
    ARMGT_CHECK(!stale.Replay(device, isolated, error));
    auto invalid = recipe;
    invalid.samples = 17;
    ARMGT_CHECK(!invalid.Replay(device, isolated, error));
    {
        using namespace pipeline_catalog;
        const auto initial = Read(directory);
        ARMGT_CHECK(initial.size() == 3 && initial.front() == recipe);
        const auto existing = directory / "existing";
        std::filesystem::create_directory(existing);
        const auto local_file = existing / "armgt_spirv_msl_v1.bin";
        std::ofstream(local_file, std::ios::binary) << "1LSMtorn";
        const auto bundled = directory / (std::filesystem::exists(directory / "armgt_spirv_msl_v1.bin")
                                           ? "armgt_spirv_msl_v1.bin" : "armgt_spirv_msl_v2.bin");
        const auto seed_time = std::filesystem::last_write_time(bundled);
        const auto local_time = std::filesystem::last_write_time(local_file);
        OpenMetalSpirvMslCache(existing, true);
        ARMGT_CHECK(!RasterStagesOnDisk(recipe.stages));
        OpenMetalSpirvMslCache(existing, true, directory);
        ARMGT_CHECK(RasterStagesOnDisk(recipe.stages) && recipe.Replay(device, isolated, error));
        ARMGT_CHECK(!RasterStagesOnDisk(stale.stages) && !stale.Replay(device, isolated, error));
        OpenMetalSpirvMslCache(existing, true);
        ARMGT_CHECK(!RasterStagesOnDisk(recipe.stages) && !recipe.Replay(device, isolated, error));
        ARMGT_CHECK(std::filesystem::last_write_time(bundled) == seed_time &&
                    std::filesystem::last_write_time(local_file) == local_time &&
                    std::filesystem::file_size(local_file) == 8);
        for (std::size_t i = 0; i < initial.size(); ++i)
            ARMGT_CHECK(initial[i] == MetalRaceRecipe::From(guest[i], layout, depth, topology, false, 1));
        ARMGT_CHECK(Merge(directory, initial) && Read(directory) == initial);
        std::atomic_bool stopped{true};
        const auto block = directory / "armgt_pso_v1/block-0.metalarc";
        Progress last{};
        const auto progress = [&](const Progress& value) {
            ARMGT_CHECK(value.ready + value.skipped <= value.total);
            last = value;
            return true;
        };
        OpenMetalSpirvMslCache(directory, true);
        ARMGT_CHECK(Prepare(device, directory, stopped, progress) == Result::Interrupted);
        ARMGT_CHECK(!std::filesystem::exists(block));
        stopped = false;
        ARMGT_CHECK(Prepare(device, directory, stopped, progress) == Result::Complete);
        ARMGT_CHECK(last.total == 3 && last.ready == 3 && !last.skipped);
        const auto timestamp = std::filesystem::last_write_time(block);
        const auto count = CompileProfile().pso_n.load();
        ARMGT_CHECK(Prepare(device, directory, stopped, progress) == Result::Complete);
        ARMGT_CHECK(last.ready == 3 && std::filesystem::last_write_time(block) == timestamp &&
                    count == CompileProfile().pso_n.load());
        Archives archives(device, directory, initial);
        ARMGT_CHECK(!archives.Lookup(initial.size()));
        for (std::size_t i = 0; i < initial.size(); ++i) {
            MetalPipelineArchives cache(archives.Lookup(i));
            auto pipeline = initial[i].Replay(device, isolated, error, &cache);
            ARMGT_CHECK(pipeline && cache.Hits() == 1 && !cache.Misses());
        }
        std::array additions{invalid, recipe, stale};
        ARMGT_CHECK(Merge(directory, additions));
        ARMGT_CHECK(Prepare(device, directory, stopped, progress) == Result::Complete);
        ARMGT_CHECK(last.total == 5 && last.ready == 3 && last.skipped == 2);
        const auto partial = Read(directory);
        Archives resumed(device, directory, partial);
        ARMGT_CHECK(resumed.Lookup(2) && !resumed.Lookup(3) && !resumed.Lookup(4));

        // No named race, known event key, or prior in-process PSOs needed.
        unsetenv("ARMGT_RACE_PHASE_FILE");
        unsetenv("ARMGT_RACE_KEY");
        unsetenv("ARMGT_RACE_PREWARM");
        setenv("ARMGT_CONTINUOUS_PREWARM", "1", 1);
        race = MetalRaceWarmup::Open(device, directory, active, RestoreMetalRasterPrograms, FindMetalFragmentTransition);
        ARMGT_CHECK(race);
        wait_until([&] { return race->ReadyCount() == 3; });
        const auto built = CompileProfile().pso_n.load(), libs = CompileProfile().lib_n.load();
        ARMGT_CHECK(!race->Take(stale) && !race->Take(invalid));
        for (unsigned i = 0; i < guest.size(); ++i) ARMGT_CHECK(render(guest[i]) == baseline[i]);
        ARMGT_CHECK(!race->CanReplay() && built == CompileProfile().pso_n.load() && libs == CompileProfile().lib_n.load());
        race.reset();
        unsetenv("ARMGT_CONTINUOUS_PREWARM");
        setenv("ARMGT_RACE_PHASE_FILE", marker.c_str(), 1);
        setenv("ARMGT_RACE_KEY", key.c_str(), 1);

        // Detached bad blocks cannot turn stale lookups into hits. Only
        // damage this temporary copy, never a file mapped by Metal.
        const auto bad = directory / "corrupt";
        std::filesystem::create_directories(bad / "armgt_pso_v1");
        std::ofstream(bad / "armgt_pso_v1/block-0.metalarc", std::ios::binary) << "bad";
        Archives bad_archive(device, bad, initial);
        ARMGT_CHECK(!bad_archive.Lookup(0));
        std::ofstream(bad / kFilename, std::ios::binary) << "incomplete";
        ARMGT_CHECK(Read(bad).empty());
        ARMGT_CHECK(Merge(bad, initial) && Read(bad) == initial);
        OpenMetalSpirvMslCache(directory);
    }
    std::filesystem::remove(marker);
    setenv("ARMGT_RACE_PREWARM", "replay", 1);
    race = MetalRaceWarmup::Open(device, directory, active);
    ARMGT_CHECK(!race->Loading() && !race->CanReplay());
    // A long stream of live jobs must not starve the whole plan.
    active.store(1);
    mark("loading");
    ARMGT_CHECK(race->Loading());
    wait_until([&] { return race->ReadyCount() == 3; });
    wait_until([&] { return race->ArchiveHits() == 3; });
    ARMGT_CHECK(!race->CaptureDescriptors());
    active.store(0);
    ARMGT_CHECK(!race->Take(stale) && !race->Take(invalid));
    auto other = recipe;
    ++other.colors[7].info;
    ARMGT_CHECK(!race->Take(other));
    mark("countdown");
    ARMGT_CHECK(!race->Loading());
    mark("racing");
    const auto pso = CompileProfile().pso_n.load(), lib = CompileProfile().lib_n.load();
    for (unsigned i = 0; i < guest.size(); ++i) ARMGT_CHECK(render(guest[i]) == baseline[i]);
    ARMGT_CHECK(pso == CompileProfile().pso_n.load() && lib == CompileProfile().lib_n.load());
    ARMGT_CHECK(!race->CanReplay());
    ARMGT_CHECK(render(guest[0]) == baseline[0] && CompileProfile().pso_n.load() > pso);
    race.reset();

    // Alter only the native bytes. The independent recipe cache must
    // still prepare every shader and preserve its pixels via normal PSOs.
    std::fstream corrupt(archive, std::ios::in | std::ios::out | std::ios::binary);
    const auto byte = corrupt.get();
    ARMGT_CHECK(byte >= 0);
    corrupt.seekp(0);
    corrupt.put(static_cast<char>(byte ^ 1));
    corrupt.close();
    std::filesystem::remove(marker);
    race = MetalRaceWarmup::Open(device, directory, active);
    mark("loading");
    wait_until([&] { return race->ReadyCount() == 3; });
    mark("countdown");
    mark("racing");
    for (unsigned i = 0; i < guest.size(); ++i) ARMGT_CHECK(render(guest[i]) == baseline[i]);
    ARMGT_CHECK(!race->ArchiveHits());
    race.reset();
    unsetenv("ARMGT_RACE_ARCHIVE_MIB");

    // A corrupted profile never short-circuits the regular compiler, and an
    // incomplete run must never replace even a damaged prior profile.
    std::fstream file(profile, std::ios::in | std::ios::out | std::ios::binary);
    file.seekp(-1, std::ios::end);
    file.put('\x7f');
    file.close();
    const auto modified = std::filesystem::last_write_time(profile);
    std::filesystem::remove(marker);
    setenv("ARMGT_RACE_PREWARM", "auto", 1);
    race = MetalRaceWarmup::Open(device, directory, active);
    mark("loading");
    mark("countdown");
    ARMGT_CHECK(!race->CanReplay() && render(guest[2]) == baseline[2]);
    race.reset();
    ARMGT_CHECK(modified == std::filesystem::last_write_time(profile));

    // Simulate a driver-cache miss expensive enough that only the head
    // of the saved list can run before countdown. All 320 observations
    // reuse the same real stages but name distinct pipeline layouts.
    std::filesystem::remove(marker);
    std::filesystem::remove(profile);
    setenv("ARMGT_RACE_PREWARM", "record", 1);
    race = MetalRaceWarmup::Open(device, directory, active);
    mark("loading");
    auto sample = MetalRasterPipeline::Create(device, guest[0], layout, error, depth, topology, false);
    ARMGT_CHECK(sample);
    MetalGraphicsState state{};
    MetalVerifiedRasterPrograms verified{};
    const auto observe = [&](unsigned id, std::size_t draws, unsigned missed) {
        auto candidate = recipe;
        candidate.colors[7].info = id;
        verified.deferred_draws = missed;
        race->Track(candidate, *sample, 1000000);
        race->Encoded(*sample, draws, &verified, &state);
    };
    observe(0, 100000, 0);
    mark("countdown");
    mark("racing");
    observe(1, 1, 5000);
    observe(2, 50000, 0);
    observe(3, 10, 4500);
    observe(4, 45000, 4900);
    for (unsigned i = 5; i < 320; ++i) observe(i, i, 400 - i);
    mark("complete");
    wait_until([&] { return std::filesystem::exists(profile); });
    race.reset();
    constexpr auto count = MetalRaceWarmup::kMaxPlan;
    constexpr auto stride = sizeof(MetalRaceRecipe) + sizeof(MetalRecordedRasterProgram) + 8;
    ARMGT_CHECK(std::filesystem::file_size(profile) == 104 + count * stride);
    std::array<bool, 320> included{};
    std::array<unsigned, 4> first{};
    std::ifstream saved(profile, std::ios::binary);
    for (unsigned i = 0; i < count; ++i) {
        saved.seekg(104 + i * stride);
        MetalRaceRecipe entry{};
        ARMGT_CHECK(saved.read(reinterpret_cast<char*>(&entry), sizeof(entry)));
        const auto id = entry.colors[7].info;
        ARMGT_CHECK(id < included.size() && !included[id]);
        included[id] = true;
        if (i < first.size()) first[i] = id;
    }
    // #4 also ranks highly on misses. Its second slot must go to #3.
    ARMGT_CHECK((first == std::array<unsigned, 4>{2, 1, 4, 3}));
    ARMGT_CHECK(included[0]);
    OpenMetalSpirvMslCache({});
    unsetenv("ARMGT_RACE_PHASE_FILE");
    unsetenv("ARMGT_RACE_KEY");
    unsetenv("ARMGT_RACE_PREWARM");
    std::filesystem::remove_all(directory);
    std::puts("Three exact prewarmed race pipelines matched 3072 pixels without compiling at use");
}

} // namespace

int main(int argc, char** argv) {
    setenv("ARMGT_METAL_SAMPLED_PRT_DEPTH", "1", 1);
    TestShaderTableReadPage();
    CheckSampledImageGuards();
    if (argc > 1 && (argc > 3 || std::string_view(argv[1]) != "--prepare-only")) {
        std::fputs("Usage: test_arm64_gcn_metal_raster [--prepare-only [source-directory]]\n", stderr);
        return 2;
    }
    armgt::GuestMemoryMap memory;
    const auto programs = PrepareProgramsFromGuestDraw(memory);
    if (argc > 1) {
        CheckPersistentMslLookup(programs);
        CheckHullCompilation(memory);
        const auto guest_msl = CheckGuestRasterBindings(memory);
        ARMGT_CHECK(programs.vertex.size() > 5 && programs.vertex.front() == 0x07230203u);
        ARMGT_CHECK(programs.fragment.size() > 5 && programs.fragment.front() == 0x07230203u);
        std::string error;
        const auto msl = armgt::PrepareMetalRasterPrograms({programs.vertex, programs.fragment}, error);
        if (!msl) {
            std::fprintf(stderr, "MSL preparation failed: %s\n", error.c_str());
        }
        ARMGT_CHECK(msl && !msl->fragment_uniform);
        ARMGT_CHECK(msl->vertex.source.find("vertex ") != std::string::npos);
        ARMGT_CHECK(msl->vertex.source.find("[[vertex_id]]") != std::string::npos);
        ARMGT_CHECK(msl->fragment.source.find("fragment ") != std::string::npos);
        ARMGT_CHECK(msl->fragment.source.find("[[color(0)]]") != std::string::npos);
        ARMGT_CHECK(msl->vertex.source.find(msl->vertex.entry_point) != std::string::npos);
        ARMGT_CHECK(msl->fragment.source.find(msl->fragment.entry_point) != std::string::npos);
        ARMGT_CHECK(!armgt::PrepareMetalRasterPrograms({programs.fragment, programs.vertex}, error));
        ARMGT_CHECK(error.find("entry point") != std::string::npos);
        constexpr std::array invalid_gcn{0xffffffffu};
        auto failed_spirv = programs.vertex;
        ARMGT_CHECK(!armgt::CompileGcnGraphicsToSpirv(armgt::GcnGraphicsStage::Vertex, invalid_gcn,
                                                     failed_spirv, error));
        ARMGT_CHECK(failed_spirv.empty() && !error.empty());
        constexpr std::array unmapped_fetch{
            0xbeeb03ffu, 0u, 0xbe802100u, 0xbf810000u, // s_swappc_b64 s[0:1], s[0:1]
        };
        ARMGT_CHECK(!armgt::CompileGcnGraphicsToSpirv(armgt::GcnGraphicsStage::Vertex, unmapped_fetch,
                                                     failed_spirv, error));
        ARMGT_CHECK(failed_spirv.empty() && error.find("invalid GCN fetch shader guest address") !=
                                             std::string::npos);
        if (argc == 3) {
            const std::filesystem::path directory(argv[2]);
            std::ofstream vertex(directory / "vertex.metal");
            std::ofstream fragment(directory / "fragment.metal");
            ARMGT_CHECK(vertex << msl->vertex.source);
            ARMGT_CHECK(fragment << msl->fragment.source);
            std::ofstream guest_vertex(directory / "guest-vertex.metal");
            std::ofstream guest_fragment(directory / "guest-fragment.metal");
            ARMGT_CHECK(guest_vertex << guest_msl.vertex.shader.source);
            ARMGT_CHECK(guest_fragment << guest_msl.fragment->shader.source);
        }
        // The disk round trip requires a cold vertex cache. The address
        // specialization test below deliberately reuses this vertex.
        CheckDiskStageInstructions();
        CheckProgramRelativeSpecialization();
        std::puts("Prepared guest PM4 vertex and pixel MSL without a Metal device");
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        ARMGT_CHECK(device);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        ARMGT_CHECK(queue);
        CheckOutOfOrderQueueWait(device, queue);

        constexpr auto format = MTLPixelFormatBGRA8Unorm;
        std::string error;
        const auto pipeline = armgt::MetalRasterPipeline::Create(
            device, {programs.vertex, programs.fragment}, format, error);
        if (!pipeline) {
            std::fprintf(stderr, "Metal pipeline creation failed: %s\n", error.c_str());
        }
        ARMGT_CHECK(pipeline);

        id<MTLBuffer> readback = DrawTriangle(device, queue, programs, *pipeline);
        CheckRacePipelineWarmup(device, queue, programs);
        CheckFragmentTransitionGuards();
        CheckRaceProgramRestore(device, queue);
        ExpectPixel(readback, 8, 8, {191, 0, 64, 255});
        ExpectPixel(readback, 8, 23, {7, 5, 3, 255});
        ExpectPixel(readback, 26, 8, {7, 5, 3, 255});
        CheckNativeScanout(memory, programs);
        CheckQueuedNonEopFlips(memory, programs);
        CheckAceWorkSlice(memory);
        CheckDeferredGraphicsBudget(GraphicsBudgetWake::Poll);
        CheckDeferredGraphicsBudget(GraphicsBudgetWake::Ace);
        CheckDeferredGraphicsBudget(GraphicsBudgetWake::Graphics);
        CheckDeferredGraphicsBudget(GraphicsBudgetWake::Doorbell);
        CheckComputedScanout(programs);
        CheckComputeDepthTransfer(programs, false);
        CheckComputeDepthTransfer(programs, true);
        for (auto consumer : {D16Consumer::ComputeCompare, D16Consumer::PixelCompare}) {
            CheckComputeDepthTransfer(programs, false, consumer);
            CheckComputeDepthTransfer(programs, false, consumer, true);
            CheckComputeDepthTransfer(programs, true, consumer);
            CheckComputeDepthTransfer(programs, true, consumer, true);
        }
        CheckComputeArrayMips(programs);
        CheckPartialTextureReadback();
        CheckPartialTextureReadback(true);
        CheckPartialTextureReadback(false, true);
        CheckComputeArrayRefresh(programs);
        CheckComputeArrayRefresh(programs, true);
        CheckComputeArrayRefresh(programs, true, true);
        CheckGuestStorageImageWriteback(programs);
        CheckRasterLoadsReinterpretedComputeTexture();
        for (const auto timing : {PaddingWrite::None, PaddingWrite::BeforeDraw, PaddingWrite::AfterDraw}) {
            const auto reference = CheckPackedColorLoad(false, timing);
            ARMGT_CHECK(reference == CheckPackedColorLoad(true, timing));
        }
        CheckRasterLoadsDepth(false);
        CheckRasterLoadsDepth(true);
        CheckComputeDepthAsFloat(programs);
        CheckLayeredComputeDepthAsFloat(programs);
        CheckHtileDepthWithRawStencil(programs, false);
        CheckHtileDepthWithRawStencil(programs, true);
        CheckAscUploadReuse();
        CheckConcurrentAceDispatches(false);
        CheckConcurrentAceDispatches(true);
        CheckAceReleaseBeforeWriteback(false);
        CheckAceReleaseBeforeWriteback(true);
        CheckAceReleaseBeforeWriteback(true, true);
        CheckInteriorAceRelease(false);
        CheckInteriorAceRelease(true);
        CheckGraphicsComputeReadsPendingFence(memory);
        CheckGraphicsFenceDuringAceRelease(false);
        CheckGraphicsFenceDuringAceRelease(true);
        CheckGraphicsFenceDuringAceRelease(false, true);
        CheckGraphicsFenceDuringAceRelease(true, true);
        CheckNullComputeOutputs();
        // An inactive UAV can contain an image descriptor or a range larger
        // than guest VA. shadGT specializes both as null. Keep the adjacent
        // store and both ordered releases, with no writes to the inactive slot.
        CheckNullComputeOutputs(ComputeSpecialization::Current,
                                {std::uint32_t(kGuestBase + 0x1010), std::uint32_t(kGuestBase >> 32), 4, 0x80000000u});
        CheckNullComputeOutputs(ComputeSpecialization::Current, {0x4000, 0x10000000, 0x40000000, 0});
        CheckNullComputeOutputs(ComputeSpecialization::StaleOnce);
        CheckNullComputeOutputs(ComputeSpecialization::StaleUntilYield);
        CheckNullComputeOutputs(ComputeSpecialization::StaleCachePair);
        CheckNullComputeOutputs(ComputeSpecialization::AlwaysStale);
        CheckNullComputeOutputs(ComputeSpecialization::AwaitInput);
        CheckNullComputeOutputs(ComputeSpecialization::MissingInput);
        CheckNullComputeOutputs(ComputeSpecialization::CompileError);
        CheckColorResolve(programs);
        CheckDrawAfterAliasedWriteback(false);
        CheckDrawAfterAliasedWriteback(true);
        for (auto input : {AceReleaseInput::Disjoint, AceReleaseInput::SameAddress,
                           AceReleaseInput::Mirror, AceReleaseInput::LostWriter}) {
            CheckAceReleaseAfterGraphicsWrite(input);
        }
        CheckColorBufferReadback();
        const auto joined_color = CheckPaddedColorRebindOverDepth(programs, false);
        ARMGT_CHECK(joined_color == CheckPaddedColorRebindOverDepth(programs, true));
        const auto band = CheckPaddedColorRebindOverDepth(programs, false, true);
        ARMGT_CHECK(band == CheckPaddedColorRebindOverDepth(programs, true, true));
        CheckFragmentQuadCoverage(false);
        CheckFragmentQuadCoverage(true);
        CheckRasterPassSubmission(false);
        CheckRasterPassSubmission(true);
        CheckPanoramaLimits();
        CheckAsyncGeometryTargets();
        CheckDeferredMeshTarget();
        CheckAsyncRasterRecovery();
        CheckLongGraphicsFenceBatch();
        CheckGraphicsFenceAcrossSubmissions();
        CheckAceQueueMapping();
        CheckSharedFenceWindow();
        CheckIndexedIndirectScanout();
        CheckMrtScanout();
        CheckRasterAttachmentShaderInput(false);
        CheckRasterAttachmentShaderInput(true);
        CheckAceProducedRasterSrt();
        CheckRasterSamplesComputeMips();
        CheckCpuVisibleColorFence();
        CheckCpuVisibleColorFenceWithUma();
        CheckTrappedColorRead();
        CheckOrphanedImageRelease();
        CheckRasterFeedbackCopies();
        CheckRasterImageBindings();
        CheckRasterVolumeOrdering();
        CheckComputeImageDependency(true);
        CheckComputeImageDependency(false);
    }
}
