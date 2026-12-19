#include "metal_direct_geometry_probe.h"
#include "metal_direct_selector_probe.h"
#include "metal_direct_ui.h"
#include "metal_direct_color_seed.h"
#include "metal_direct_state.h"
#include "metal_direct_pass_stats.h"
#include "metal_direct_vertex_output.h"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/direct/air.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_guest_shader.hpp"

#include <array>
#include <chrono>
#include <fstream>
#include <initializer_list>
#include <string_view>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace armgt;
using namespace armgt::metal;

#define CHECK(test) do { if (!(test)) { std::fprintf(stderr, "failed line %d %s\n", __LINE__, #test); std::abort(); } } while (false)

void CheckLink(MetalGuestDraw draw) {
    using U = std::uint32_t;
    constexpr auto export_field = [](U slot, U flags) {
        return (62u << 26) | (flags << 10) | (slot << 4) | 15u;
    };
    constexpr auto interp = [](U op, U dst, U attr, U src) {
        return (50u << 26) | (dst << 18) | (op << 16) | (attr << 10) | src;
    };
    constexpr U end = 0xbf810000;
    const std::array vs{export_field(32, 0), 0x03020100u, export_field(33, 0), 0x03020100u,
                        export_field(12, 2), 0x03020100u, end};
    const std::array ps{interp(0, 4, 0, 0), interp(1, 4, 0, 1),
                        interp(0, 5, 1, 2), interp(1, 5, 1, 3), export_field(0, 7), 0x0504u, end};
    auto& s = draw.state;
    s.color.info = s.shaders.color_info[0] = 0x828;
    s.shaders.color_control = 0xcc0010;
    s.shaders.num_interp = 2;
    s.shaders.ps_inputs[1] = 1;
    s.programs[static_cast<U>(MetalGuestGraphicsStage::Vs)].words[0] = 1;
    s.programs[static_cast<U>(MetalGuestGraphicsStage::Ps)].words[0] = 2;
    GuestMemoryMap map;
    MetalShaderInputMemory memory{map};
    std::string error;
    const auto build = [&] {
        return BuildDirectLink(memory, draw, vs, ps, {.barycentrics = true}, error);
    };
    const auto primitive = s.primitive;
    const auto linked = build();
    CHECK(linked && linked->io.assembly == DirectAssembly(s) && MatchesDirectLink(*linked, memory, draw));
    const auto air = direct::air::Build(ps, {.io = linked->io});
    CHECK(air && air.ir.find("air.barycentric_coord") == std::string::npos);
    draw.count = 3;
    CHECK(!build() && !MatchesDirectLink(*linked, memory, draw));
    s.primitive = 4;
    CHECK(!MatchesDirectLink(*linked, memory, draw));
    const auto list = build();
    CHECK(list && list->io.assembly == direct::TriangleAssembly::List && MatchesDirectLink(*list, memory, draw));
    s.primitive = primitive;
    draw.count = 4;
    CHECK(!MatchesDirectLink(*list, memory, draw));
    s.primitive = primitive == 5 ? 6 : 5;
    CHECK(!MatchesDirectLink(*linked, memory, draw));
}

void CheckPolygon() {
    using U = std::uint32_t;
    using Stage = MetalGuestGraphicsStage;
    MetalGuestDraw draw{};
    draw.count = 4;
    draw.initiator = 2;
    auto& s = draw.state;
    auto& a = s.shaders;
    s.primitive = 21;
    s.index_offset = 13;
    s.color_target_mask = 0x77777777;
    s.color_export = 4;
    s.color.info = a.color_info[0] = 0x40730;
    s.color.attrib = 0x1ce;
    a.color_shader_mask = 15;
    a.color_control = 0xcc0010;
    a.depth_shader_control = 0x10;
    a.ps_input_addr = a.ps_input_ena = a.num_interp = 1;
    a.blend_control[0] = 0x21000504;
    s.programs[U(Stage::Vs)].words = {1, 0, 0x32c0083, 0x10};
    s.programs[U(Stage::Ps)].words = {2, 0, 0x2c0042, 0x18};
    // Native PARAM0.x interpolation. Packed FP16 output writes RGB only.
    constexpr std::array vs{0xf800020fu, 0x03020100u, 0xf80008cfu, 0x03020100u, 0xbf810000u};
    constexpr std::array ps{0xc8100000u, 0xc8110001u, 0x5e000904u, 0xf8001c0fu, 0u, 0xbf810000u};
    GuestMemoryMap map;
    MetalShaderInputMemory memory{map};
    std::string error;
    const auto build = [&](const MetalGuestDraw& candidate) {
        return BuildDirectLink(memory, candidate, vs, ps, {.barycentrics = true}, error);
    };
    const auto linked = build(draw);
    CHECK(linked && MatchesDirectLink(*linked, memory, draw) && DirectVertexOutput(s));
    CHECK(linked->io.assembly == direct::TriangleAssembly::Fan && !linked->io.triplet);
    CHECK(linked->io.target_mask == 7 && linked->io.shader_mask == 15 && linked->io.spi_color_format == 4);
    CHECK(direct::air::Build(ps, {.io = linked->io}));
    const auto geometry = PrepareMetalTriangleGeometry(draw, error);
    CHECK(geometry && std::holds_alternative<MetalTriangleList>(*geometry));
    const auto& fan = std::get<MetalTriangleList>(*geometry);
    CHECK(fan.topology == MetalPrimitiveTopology::TriangleFan && fan.vertex_count == 4 && fan.first_vertex == 13);
    for (U blend : {0x21000504u, 0x21000401u, 0x25010501u, 0x21000104u}) {
        a.blend_control[0] = blend;
        CHECK(build(draw));
    }
    for (U k = 0; k < 23; ++k) {
        auto bad = draw;
        auto& state = bad.state;
        auto& shader = state.shaders;
        switch (k) {
        case 0: state.primitive = 5; break;
        case 1: state.primitive = 4; break;
        case 2: state.primitive = 19; break;
        case 3: bad.count = 3; break;
        case 4: bad.count = 5; break;
        case 5: bad.indices.emplace(); break;
        case 6: bad.indirect_args_address = 256; break;
        case 7: state.index_offset = 0xfffffffdu; break;
        case 8: state.instances = 2; break;
        case 9: state.primitive_restart = 1; break;
        case 10: shader.ps_inputs[0] = 0x400; break; // flat, first provoking
        case 11: shader.ps_inputs[0] = 0x400; state.polygon_control = 1u << 19; break;
        case 12: shader.ps_inputs[0] = 0x420; break; // passthrough P0
        case 13: shader.blend_control[0] |= 1u << 30; break;
        case 14: shader.color_shader_mask = 7; break;
        case 15: state.color_target_mask = 0xffffffffu; break;
        case 16: state.color_export = 0x44; break;
        case 17: state.color.info = shader.color_info[0] = 0x40718; break;
        case 18: shader.aa_config = 1; break;
        case 19: state.color.view = 1; break;
        case 20: state.color.attrib |= 1u << 12; break;
        case 21: shader.ps_input_addr = shader.ps_input_ena = 0x2001; break;
        case 22: shader.z_export_format = 1; break;
        }
        CHECK(!build(bad) && !MatchesDirectLink(*linked, memory, bad));
    }
    // A previous EQAA draw left its AA setting active on the 1x overlay.
    // The mask affects RGB only. The profile must remain opt-in.
    auto single = draw;
    auto& t = single.state;
    t.color_target_mask = 7;
    t.shaders.aa_config = 0x20c002;
    t.shaders.num_interp = 2;
    t.shaders.ps_inputs[1] = 1;
    t.depth.control_written = true;
    t.depth.control = 0x7007e0;
    t.scissor.mode_control_written = true;
    const auto* flag = std::getenv("ARMGT_DIRECT_RGB_POLYGON");
    const bool enabled = flag && std::string_view(flag) == "1";
    for (U blend : {0x21000504u,0x21000401u}) for (U mode : {0u,2u}) {
        t.shaders.blend_control[0] = blend;
        t.scissor.mode_control = mode;
        const auto rgb = build(single);
        CHECK(bool(rgb) == enabled);
        if (!rgb) continue;
        CHECK(rgb->io.target_mask == 7 && rgb->io.shader_mask == 15 && rgb->raster_samples == 1);
        CHECK(rgb->io.fused_interpolation_only && !rgb->io.RawBarycentricMask(false));
        CHECK(MatchesDirectLink(*rgb,memory,single) && !MatchesDirectLink(*linked,memory,single));
        CHECK(direct::air::Build(ps, {.io = rgb->io}));
        for (U k = 0; k < 18; ++k) {
            auto bad = single;
            auto& x = bad.state;
            switch (k) {
            case 0: x.scissor.mode_control_written = false; break;
            case 1: x.scissor.mode_control |= 1; break;
            case 2: x.color_target_mask = 0x77777777; break;
            case 3: x.shaders.aa_config = 0; break;
            case 4: x.shaders.aa_config ^= 1; break;
            case 5: x.color.attrib |= 1u << 12; break;
            case 6: x.shaders.blend_control[0] |= 1u << 30; break;
            case 7: x.depth.control_written = false; break;
            case 8: x.depth.control |= 2; break;
            case 9: x.depth.z_info = 1; break;
            case 10: x.shaders.ps_inputs[1] = 0; break;
            case 11: x.shaders.ps_input_ena |= 1u << 13; break;
            case 12: x.programs[U(Stage::Ps)].words[2] ^= 1; break;
            case 13: x.primitive = 5; break;
            case 14: bad.count = 5; break;
            case 15: bad.indices.emplace(); break;
            case 16: x.shaders.color_info[0] = 0x9028; break;
            case 17: x.shaders.num_interp = 1; break;
            }
            CHECK(!build(bad) && !MatchesDirectLink(*rgb,memory,bad));
            if (k < 2) CHECK(DirectPassDemand(bad) != DirectPassDemand(single));
        }
    }
    s.color.info = a.color_info[0] = 0x8824;
    s.color_target_mask = 0xffffffffu;
    a.blend_control[0] = 0x60130001;
    const auto full = build(draw);
    CHECK(full && full->io.target_mask == 15 && MatchesDirectLink(*full, memory, draw));
    CHECK(!MatchesDirectLink(*linked, memory, draw));
    a.ps_inputs[0] = 0x400;
    CHECK(!build(draw) && !MatchesDirectLink(*full, memory, draw));
}

void CheckGeometryProbe() {
    namespace fs = std::filesystem;
    auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = fs::temp_directory_path() / ("armgt-test-geometry-" + std::to_string(stamp));
    CHECK(fs::create_directory(dir));
    MetalGuestDraw draw{};
    auto& s = draw.state;
    s.primitive = 2;
    s.stage_enable = 0xb0;
    for (auto& program : s.programs) {
        program.words[0] = 0x123456;
        program.words[4] = 0xfedcba98;
    }
    unsigned reads = 0, profile = 0;
    const auto read = [&](std::uint64_t) -> std::optional<MetalGuestShader> {
        ++reads;
        if (reads == 3) return std::nullopt; // one unavailable stage
        return MetalGuestShader{{0xbf810000u}, profile};
    };
    DirectGeometryProbe off(nullptr), probe(dir.c_str());
    off.Capture(draw, read);
    s.stage_enable = 0;
    probe.Capture(draw, read);
    CHECK(reads == 0);
    s.stage_enable = 0xb0;
    probe.Capture(draw, read);
    CHECK(reads == 3 && fs::is_empty(dir));
    probe.Capture(draw, read);
    probe.Capture(draw, read);
    CHECK(!fs::exists(dir / "g2.es"));
    for (auto ext : {".es", ".gs", ".vs", ".ps"})
        CHECK(fs::file_size(dir / (std::string("g1") + ext)) == 4);
    std::ifstream metadata(dir / "geometry.tsv");
    std::string line;
    CHECK(std::getline(metadata, line));
    CHECK(line.find("123456") == std::string::npos && line.find("fedcba98") == std::string::npos);
    CHECK(!std::getline(metadata, line));
    metadata.close();
    for (profile = 1; profile <= 4; ++profile) probe.Capture(draw, read);
    CHECK(fs::exists(dir / "g4.ps") && !fs::exists(dir / "g5.es"));
    DirectPatchProbe patches(dir.c_str());
    const auto previous = reads;
    patches.Capture(draw, read);
    s.stage_enable = 0x45;
    s.primitive = 9;
    s.color_target_mask = 0;
    patches.Capture(draw, read);
    CHECK(reads == previous);
    s.color_target_mask = 0xff;
    s.ls_hs_config = 0x1234;
    s.tess_config = 0x5678;
    patches.Capture(draw, read);
    patches.Capture(draw, read);
    for (auto ext : {".ls", ".hs", ".vs", ".ps"})
        CHECK(fs::file_size(dir / (std::string("p1") + ext)) == 4);
    std::ifstream patch(dir / "patch.tsv");
    CHECK(std::getline(patch, line) && line.ends_with("\t9\t45\t1234\t5678"));
    CHECK(line.find("123456") == std::string::npos && line.find("fedcba98") == std::string::npos);
    CHECK(!std::getline(patch, line));
    patch.close();
    CHECK(fs::file_size(dir / "p1.targets") > 0);
    CHECK(fs::remove_all(dir) == 24);
}

void CheckDirectColorAfterDepth() {
    CHECK(DirectColorArchiveConflict(7, 7, true, true, true, false).empty());
    CHECK(DirectColorArchiveConflict(7, 7, true, true, false, false) == "archive-dependencies");
    CHECK(DirectColorArchiveConflict(7, 7, false, true, true, false) == "archive-unavailable");
    CHECK(DirectColorArchiveConflict(7, 7, true, true, true, true) == "archive-alias");
    CHECK(DirectColorArchiveConflict(8, 7, true, true, true, false) == "archive-order");
    CHECK(DirectColorArchiveConflict(0, 7, true, true, true, false) == "archive-order");
    {
        // FP16 RGBA layers (UI composite sources). Swizzled order is refused.
        MetalColorSurface target{0x7000000000, 80, 80, 128, MetalColorOrder::Rgba,
                                  MetalColorEncoding::Rgba16Float, MetalColorTiling::RenderTiled, 14, 128 * 80};
        const auto bytes = target.GuestBackingBytes();
        const auto image = DescribeMetalColorBacking(target);
        CHECK(image && bytes && DirectColorAfterDepthLayout(target, *image, *bytes));
        auto swapped = target;
        swapped.order = MetalColorOrder::Bgra;
        CHECK(!DirectColorAfterDepthLayout(swapped, *image, *bytes));
        auto masked = target;
        masked.cmask = MetalColorMetadataRange{0x7100000000, 256};
        CHECK(!DirectColorAfterDepthLayout(masked, *image, *bytes));
        // Double-height FP16 UI target sampled as a top subregion (e.g. 80x160 -> 80x80).
        MetalColorSurface tall{0x7000000000, 80, 160, 128, MetalColorOrder::Rgba,
                               MetalColorEncoding::Rgba16Float, MetalColorTiling::RenderTiled, 14, 128 * 160};
        const auto tall_bytes = tall.GuestBackingBytes();
        CHECK(tall_bytes && !DirectColorAfterDepthLayout(tall, *image, *tall_bytes));
        CHECK(tall_bytes && DirectColorAfterDepthLayout(tall, *image, *tall_bytes, true));
        auto shifted = *image;
        shifted.mips[0].guest_offset = 64;
        CHECK(!DirectColorAfterDepthLayout(tall, shifted, *tall_bytes, true));
    }
    for (const auto encoding : {MetalColorEncoding::R16Float, MetalColorEncoding::Rg11b10Float}) {
        MetalColorSurface target{0x7000000000, 480, 270, 512, MetalColorOrder::Rgba,
                                  encoding, MetalColorTiling::RenderTiled, 14, 512 * 288};
        const auto bytes = target.GuestBackingBytes();
        const auto image = DescribeMetalColorBacking(target);
        CHECK(image && bytes && DirectColorAfterDepthLayout(target, *image, *bytes));
        CHECK(!DirectColorAfterDepthLayout(target, *image, *bytes - 1));
        for (unsigned i = 0; i < 8; ++i) {
            auto sample = *image;
            auto surface = target;
            switch (i) {
            case 0: ++sample.address; break;
            case 1: --sample.mips[0].width; break;
            case 2: sample.format = MetalGuestTextureFormat::Rgba8Unorm; break;
            case 3: sample.guest_first_layer = 1; break;
            case 4: ++surface.slices.count; break;
            case 5: ++surface.sample_count; break;
            case 6: sample.mips.clear(); break;
            case 7: sample.type = MetalGuestTextureType::Texture2DArray; break;
            }
            CHECK(!DirectColorAfterDepthLayout(surface, sample, *bytes));
        }
    }
}

void CheckDirectColorSeed() {
    constexpr std::uint64_t address = 0x7000000000;
    for (const MetalColorSurface& target : {
             MetalColorSurface{address, 256, 8, 256, MetalColorOrder::Rgba, MetalColorEncoding::Unorm,
                               MetalColorTiling::Linear, 8, 256 * 8},
             MetalColorSurface{address, 960, 540, 1024, MetalColorOrder::Rgba, MetalColorEncoding::Rgba16Float,
                               MetalColorTiling::RenderTiled, 14, 1024 * 576}}) {
        const auto image = DescribeMetalColorBacking(target);
        const auto bytes = target.GuestBackingBytes();
        CHECK(image && bytes && DirectSeedLayout(target, *image, *bytes));
        CHECK(!DirectSeedLayout(target, *image, *bytes + 1));
        for (unsigned i = 0; i < 13; ++i) {
            auto sample = *image;
            auto surface = target;
            switch (i) {
            case 0: ++sample.address; break;
            case 1: sample.format = MetalGuestTextureFormat::Rgba8Srgb; break;
            case 2: ++sample.mips[0].pitch_blocks; break;
            case 3: --sample.mips[0].height; break;
            case 4: ++sample.mips[0].guest_offset; break;
            case 5: sample.mips.clear(); break;
            case 6: ++sample.layers; break;
            case 7: ++sample.sample_count; break;
            case 8: surface.order = MetalColorOrder::Bgra; break;
            case 9: surface.cmask.emplace(); break;
            case 10: ++surface.fragment_count; break;
            case 11: ++surface.slices.count; break;
            case 12: ++sample.guest_first_layer; break;
            }
            CHECK(!DirectSeedLayout(surface, sample, *bytes));
        }
    }

    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("armgt-test-color-seed-" + std::to_string(stamp));
    std::ofstream(path).put('\0');
    fs::resize_file(path, 2 * kPs4PageSize);
    GuestMemoryMap map;
    CHECK(map.MapRegion(0, address, 2 * kPs4PageSize, 0, 3, path.c_str(), false) == Status::Ok);
    CHECK(fs::remove(path));
    constexpr GuestMemoryRange range{address, 256 * 8 * 4};
    const auto seed = DirectColorSeed::Capture(map, 13, 17, true);
    CHECK(!DirectColorSeed{}.Current(map, 13, 17, range));
    CHECK(!DirectColorSeed::Capture(map, 13, 17, false).Current(map, 13, 17, range));
    CHECK(seed.Current(map, 13, 17, range));
    CHECK(!seed.Current(map, 14, 17, range));
    CHECK(!seed.Current(map, 13, 18, range));
    const std::uint32_t val = 42;
    CHECK(map.WriteDirect(address + kPs4PageSize, &val, sizeof(val)));
    CHECK(seed.Current(map, 13, 17, range));
    CHECK(map.WriteDirect(address + range.size - 1, &val, sizeof(val)));
    CHECK(!seed.Current(map, 13, 17, range));
    const auto next = DirectColorSeed::Capture(map, 13, 17, true);
    map.MarkGpuWritten(address, 4);
    CHECK(!next.Current(map, 13, 17, range));
    map.ClearGpuWritten(address, 4);
    const auto final = DirectColorSeed::Capture(map, 13, 17, true);
    CHECK(map.UnmapRegion(0) == Status::Ok);
    CHECK(!final.Current(map, 13, 17, range));
}

void CheckSingleColorSlice() {
    MetalGraphicsState state{};
    state.primitive = 4;
    state.instances = 1;
    state.color_target_mask = state.shaders.color_shader_mask = 15;
    state.color_export = 4;
    state.shaders.color_control = 0xcc0010u;
    state.shaders.depth_shader_control = 0x50;
    state.color.base = 0x40000;
    state.color.pitch = 7;
    state.color.slice = 63;
    state.color.attrib = 13;
    std::array<std::optional<MetalColorSurface>, kMetalColorTargetCount> colors{};
    for (auto format : {0x40718u,0x4171cu}) {
        state.color.info = format;
        for (unsigned first = 0; first < 6; ++first) {
            state.color.view = (5u << 13) | first;
            colors[0] = ResolveMetalColorTarget(state.color);
            CHECK(colors[0] && colors[0]->slices.End() == 6);
            const auto before = colors;
            const auto pass = DirectSingleColorSlice(state, colors, {});
            CHECK(colors == before && colors[0]->GuestBackingBytes() == 6u*64*64*4);
            if (first == 5) {
                CHECK(!pass);
                continue;
            }
            CHECK(pass && pass->first == first && pass->count == 1);
            auto backing = *colors[0];
            backing.slices = {0,6};
            MetalDepthContents contents, partial;
            const auto ready = [&](bool lost=false) {
                return DirectColorSliceReady(*colors[0],backing,contents,partial,lost);
            };
            contents.Initialize({(first+1)%6,1});
            CHECK(!ready());
            contents.Initialize({first,1});
            CHECK(ready() && !ready(true));
            partial.Initialize({first,1});
            CHECK(!ready());
            partial.Invalidate({first,1});
            partial.Initialize({(first+1)%6,1});
            CHECK(ready());
            backing.address+=256;
            CHECK(!ready());
            backing.address-=256;
            backing.slices.count=5;
            CHECK(!ready());
        }
    }
    // Post-processing renders a strip and a triangle to relative layer zero
    // of a two-slice packed HDR attachment. The other slice is not a fallback.
    auto hdr = state;
    hdr.color = {0x80118000u, 0x3fu, 0x11ffu, 0x2000u, 0x4171cu, 0x1ceu, 0x21c01e0u};
    hdr.shaders.depth_shader_control = 0x10;
    hdr.shaders.blend_control[0] = 0x25010501;
    colors[0] = ResolveMetalColorTarget(hdr.color);
    CHECK(colors[0] && colors[0]->slices.count == 2 && colors[0]->repack_11_11_10);
    auto backing = *colors[0];
    const MetalDepthSlices pair{0, 2}, six{0, 6}, high{1, 1};
    const auto required = DirectArrayRequiredWrites(backing, pair);
    CHECK((required == MetalDepthSlices{0, 1}));
    CHECK(DirectArrayRequiredWrites(backing, six) == six);
    CHECK(DirectArrayRequiredWrites(backing, high) == high);
    auto unpacked = backing;
    unpacked.repack_11_11_10 = false;
    CHECK(DirectArrayRequiredWrites(unpacked, pair) == pair);
    MetalDepthContents seen;
    seen.Initialize({1, 1});
    CHECK(!seen.Has(required));
    seen.Invalidate({1, 1});
    seen.Initialize({0, 1});
    CHECK(seen.Has(required) && !seen.Has(pair));
    for (unsigned prim : {4u, 5u}) {
        hdr.primitive = prim;
        const auto slice = DirectSingleColorSlice(hdr, colors, {});
        CHECK(slice && slice->first == 0 && slice->count == 1 && *colors[0] == backing);
        MetalDepthContents writes, pending;
        writes.Initialize({1, 1});
        CHECK(!DirectColorSliceReady(*colors[0], backing, writes, pending, false));
        writes.Initialize({0, 1});
        CHECK(DirectColorSliceReady(*colors[0], backing, writes, pending, false));
        CHECK(!DirectColorSliceReady(*colors[0], backing, writes, pending, true));
        pending.Initialize({0, 1});
        CHECK(!DirectColorSliceReady(*colors[0], backing, writes, pending, false));
        pending.Invalidate({0, 1});
        auto wrong = backing;
        wrong.slices.count = 1;
        CHECK(!DirectColorSliceReady(*colors[0], wrong, writes, pending, false));
        auto layered = hdr;
        layered.shaders.vs_output_control = 0x1240000;
        CHECK(!DirectSingleColorSlice(layered, colors, {}));
    }
    hdr.primitive = 3;
    CHECK(!DirectSingleColorSlice(hdr, colors, {}));
    state.color.view = (5u << 13) | 2u;
    colors[0] = ResolveMetalColorTarget(state.color);
    CHECK(DirectSingleColorSlice(state, colors, {}));
    for (unsigned i=0; i<19; ++i) {
        auto s = state;
        auto c = colors;
        MetalGuestDepthPass depth{};
        switch (i) {
        case 0: s.shaders.vs_output_control=0x1240000; break;
        case 1: depth.surface.emplace(); break;
        case 2: depth.stencil.emplace(); break;
        case 3: depth.clear=0; break;
        case 4: c[1]=c[0]; break;
        case 5: s.shaders.z_export_format=1; break;
        case 6: s.color_target_mask=0xff; break;
        case 7: s.color_export=0x44; break;
        case 8: s.color.info|=1u<<13; break;
        case 9: s.stage_enable=0xb0; break;
        case 10: s.color.view+=1; break;
        case 11: c[0]->slices.count=3; break;
        case 12: c[0]->tiling=MetalColorTiling::Linear; break;
        case 13: c[0]->sample_count=2; break;
        case 14: c[0]->cmask.emplace(); break;
        case 15: c[0]->encoding=MetalColorEncoding::Unorm; break;
        case 16: c[0].reset(); break;
        case 17: s.shaders.color_shader_mask=0; break;
        case 18: s.depth.render_control=1; break;
        }
        CHECK(!DirectSingleColorSlice(s,c,depth));
    }
}

void CheckPassStats() {
    DirectPassStats stats;
    MetalGraphicsState state{};
    state.color.extent = 1920u | (1080u << 16);
    for (unsigned i = 0; i < 1024; ++i) {
        state.color.base = i;
        state.programs[static_cast<unsigned>(MetalGuestGraphicsStage::Ps)].words[0] = i;
        stats.Record(DirectPassStats::Missing, state, 1);
    }
    const auto& missing = stats.targets[DirectPassStats::Missing];
    CHECK(missing.size() == 1 && missing.begin()->second == 1024);
    for (unsigned i = 1; i < 300; ++i) {
        state.color.info = i;
        stats.Record(DirectPassStats::Missing, state, 1);
    }
    CHECK(missing.size() == 256 && stats.overflow == 44);
    stats.Record(DirectPassStats::Encoded, state, 0);
    CHECK(stats.targets[DirectPassStats::Encoded].empty());
    state.color.info = 0;
    stats.Record(DirectPassStats::Missing, state, 2);
    stats.Record(DirectPassStats::Blocked, state, 3);
    CHECK(missing.begin()->second == 1026 && stats.overflow == 44);
    CHECK(stats.targets[DirectPassStats::Blocked].begin()->second == 3);
    const auto& blocked = stats.targets[DirectPassStats::Blocked];
    stats.Record(DirectPassStats::Blocked, state, 2, 101);
    state.color.base++;
    stats.Record(DirectPassStats::Blocked, state, 3, 101);
    CHECK(blocked.size() == 2 && blocked.rbegin()->first.back() == 101 && blocked.rbegin()->second == 5);
    CHECK(blocked.begin()->first.back() == 0 && blocked.begin()->second == 3);

    // Many tiny passes should not hide a single large scene draw.
    DirectPassStats scene;
    MetalGuestDraw draw{};
    draw.count = 30;
    draw.state.instances = 12;
    draw.state.color.extent = 256u | (256u << 16);
    scene.RecordMissing(draw);
    CHECK(scene.scene_inputs.empty());
    draw.state.color.extent = 1920u | (1080u << 16);
    draw.indirect_args_address = 128;
    scene.RecordMissing(draw);
    CHECK(scene.scene_inputs.empty());
    draw.indirect_args_address = 0;
    scene.RecordMissing(draw);
    draw.count = 60;
    scene.RecordMissing(draw);
    CHECK(scene.scene_inputs.size() == 1 && scene.scene_inputs.begin()->second == 1080);

    draw.state.color_target_mask = 15;
    draw.state.color.base = 0x10;
    auto& shader = draw.state.programs[static_cast<unsigned>(MetalGuestGraphicsStage::Ps)];
    shader.words[2] = 0x2c00c1;
    scene.RecordMissing(draw);
    DirectPassStats::Source src{128, 5, 720, 540, 1, 1, 0, 2, 0, 0, "no-local"};
    scene.RecordOwnerMiss(src, 2, 0x1000, true, true);
    scene.RecordOwnerMiss(src, 2, 0x2000, true, false);
    CHECK(scene.missing_owners.size() == 2);
    CHECK(scene.missing_owners.rbegin()->first.prior_ps[DirectPassStats::Missing] == shader.Resources1());
    CHECK(scene.missing_owners.begin()->first.prior_ps[DirectPassStats::Missing] == 0);

    // High-volume offscreen failures cannot consume the display slots.
    DirectPassStats::ScreenSource miss{{491, 5, 960, 540, 1, 1, 1, 2, 0, 0, "not-written"},
                                      "hazard", 2, 960, 540, true, true, false, false, false};
    for (unsigned i = 0; i < 256; ++i) {
        auto source = miss.request;
        source.shader_words = i + 1;
        stats.Add(stats.sources, source, 500);
    }
    const auto first = miss;
    stats.RecordScreenSource(miss);
    auto& rows = stats.screen_sources.at(491);
    miss.stage = "gpu";
    stats.RecordScreenSource(miss);
    miss.written = true;
    stats.RecordScreenSource(miss);
    for (unsigned i = 3; i < 10; ++i) {
        miss.slot = i;
        stats.RecordScreenSource(miss);
    }
    stats.RecordScreenSource(first);
    CHECK(rows.size() == 8 && rows.at(first) == 2 && stats.screen_overflow == 2);
    for (unsigned i = 0; i < 34; ++i) {
        miss.request.shader_words = i;
        stats.RecordScreenSource(miss);
    }
    CHECK(stats.screen_sources.size() == 32 && !stats.screen_sources.contains(0));
    CHECK(stats.screen_overflow == 4 && stats.overflow == 44 && stats.sources.size() == 256);
}

void CheckFloatFans() {
    // Opting in to float attachments must preserve the fan restrictions.
    CHECK(!setenv("ARMGT_DIRECT_FLOAT_TARGETS", "1", 0));
    const bool enabled = std::string_view(std::getenv("ARMGT_DIRECT_FLOAT_TARGETS")) == "1";
    const auto test = [&](unsigned target, unsigned mask, unsigned exports,
                          std::initializer_list<unsigned> formats) {
        MetalGuestDraw draw{};
        draw.count = 4;
        draw.initiator = 2;
        auto& s = draw.state;
        s.primitive = 5;
        s.instances = 1;
        s.color_target_mask = target;
        s.color_export = exports;
        auto& c = s.shaders;
        c.color_shader_mask = mask;
        c.color_control = 0xcc0010;
        c.depth_shader_control = 0x10;
        c.num_interp = 1;
        c.ps_input_addr = c.ps_input_ena = 2;
        unsigned n = 0;
        for (auto info : formats) {
            s.ColorTarget(n).info = c.color_info[n] = info;
            s.ColorTarget(n).attrib = 0x1ce;
            c.blend_control[n++] = 0x25010501;
        }
        CHECK(DirectRasterTopology(draw) == enabled);
        CHECK(bool(DirectVertexOutput(s)) == enabled);
        const auto colors = DirectColors(s);
        CHECK(bool(colors) == enabled);
        if (!enabled) return;
        CHECK(colors->Count() == n && colors->target == mask && DirectAssembly(s) == direct::TriangleAssembly::Fan);
        for (unsigned i = 0; i < 10; ++i) {
            auto bad = draw;
            auto& b = bad.state;
            switch (i) {
            case 0: b.primitive = 6; break;
            case 1: b.primitive = 21; break;
            case 2: b.shaders.blend_control[n - 1] |= 1u << 30; break;
            case 3: b.shaders.color_info[n - 1] ^= 1u; break;
            case 4: b.shaders.ps_inputs[0] = 0x400; break;
            case 5: b.ColorTarget(n - 1).view = 1; break;
            case 6: b.ColorTarget(n - 1).attrib |= 1u << 12; break;
            case 7: b.instances = 2; break;
            case 8: bad.indices.emplace(); break;
            case 9: bad.count = 6; break;
            }
            CHECK(!DirectRasterTopology(bad));
        }
    };
    test(0xff, 0xff, 0x44, {0x41730, 0x40718});
    test(0xffff, 0x1337, 0x4444, {0x40718, 0x40714, 0x40714, 0x40708});
    test(0xffff, 0x71, 0x44, {0x40708, 0x40718});
    test(0xffff, 7, 4, {0x4171c});
    test(0xffff, 3, 4, {0x40714});
    test(0xf, 1, 1, {0x40710});
}

void CheckR32Fan() {
    MetalGuestDraw draw{};
    draw.count = 4;
    draw.initiator = 2;
    auto& s = draw.state;
    s.primitive = 5;
    s.instances = 1;
    s.color_target_mask = s.shaders.color_shader_mask = 15;
    s.color_export = 9;
    s.color.info = s.shaders.color_info[0] = 0x40710;
    s.color.attrib = 0x108;
    s.shaders.color_control = 0xcc0010;
    s.shaders.depth_shader_control = 0x10;
    s.shaders.ps_input_addr = s.shaders.ps_input_ena = 1;
    s.shaders.num_interp = 2;
    s.shaders.ps_inputs[1] = 1;
    for (auto blend : {0x25010501u, 0x25010504u}) {
        s.shaders.blend_control[0] = blend;
        CHECK(DirectRasterTopology(draw) && DirectVertexOutput(s));
        CHECK(DirectAssembly(s) == direct::TriangleAssembly::Fan);
        const auto mask = DirectColors(s);
        CHECK(mask && mask->Count() == 1 && mask->target == 15 && !mask->float_info[0]);
    }
    for (unsigned i = 0; i < 13; ++i) {
        auto bad = draw;
        auto& b = bad.state;
        switch (i) {
        case 0: b.primitive = 6; break;
        case 1: b.color_target_mask = 0xff; break;
        case 2: b.shaders.blend_control[0] |= 1u << 30; break;
        case 3: b.shaders.color_info[0] ^= 1; break;
        case 4: b.shaders.ps_inputs[1] |= 0x400; break;
        case 5: b.color.view = 1; break;
        case 6: b.color.attrib |= 1u << 12; break;
        case 7: b.instances = 2; break;
        case 8: b.shaders.aa_config = 0x20c002; break;
        case 9: bad.count = 6; break;
        case 10: b.shaders.color_shader_mask = 1; break;
        case 11: b.color.info = b.shaders.color_info[0] = 0x40714; break;
        case 12: b.shaders.depth_shader_control = 0x50; break;
        }
        CHECK(!DirectRasterTopology(bad));
    }
}

void CheckInactiveHtile() {
    // The guest may reset the Z and stencil registers after a pass and
    // leave DB_HTILE_* untouched. This creates no guest depth attachment.
    MetalGuestDraw draw{};
    auto& db = draw.state.depth;
    const auto check = [&](bool same) {
        auto stale = draw;
        stale.state.depth.htile_base = 0x8a00;
        stale.state.depth.htile_surface = 8;
        CHECK((DirectDepthState(db) == DirectDepthState(stale.state.depth)) == same);
        CHECK((DirectPassDemand(draw) == DirectPassDemand(stale)) == same);
    };
    check(false); // implicit scanout depth
    db.control_written = true;
    check(true);
    for (auto* field : {&db.control, &db.render_control, &db.z_info, &db.stencil_info,
                        &db.z_read_base, &db.z_write_base, &db.stencil_read_base, &db.stencil_write_base}) {
        *field = 1;
        check(false);
        *field = 0;
    }
}

void SceneResolvePriority() {
    MetalGuestDraw d{};
    auto& s = d.state;
    s.instances = 1;
    s.color.extent = 1920u | (1080u << 16);
    s.color.info = 0x42718;
    s.color_target_mask = 0xff;
    s.primitive = 4;
    d.count = 3;
    s.shaders.ps_input_addr = 2;
    s.depth.control = 0x2002e0;
    CHECK(DirectResolveDemand(d));
    for (unsigned i = 0; i < 12; ++i) {
        auto bad = d;
        switch (i) {
        case 0: bad.indices.emplace(); break;
        case 1: bad.state.depth.control |= 1; break;
        case 2: bad.count = 4; break;
        case 3: bad.state.stage_enable = 1; break;
        case 4: bad.state.instances = 2; break;
        case 5: bad.indirect_args_address = 128; break;
        case 6: bad.state.color.info = 0x40718; break;
        case 7: bad.state.color_target_mask = 15; break;
        case 8: bad.state.shaders.ps_input_addr = 0; break;
        case 9: bad.state.color.extent = 960u | (540u << 16); break;
        case 10: bad.state.primitive = 5; break;
        case 11: bad.resolved_indirect = true; break;
        }
        CHECK(!DirectResolveDemand(bad));
    }
    s.primitive = 5;
    d.count = 4;
    s.color.info = 0x40718;
    s.color_target_mask = 7;
    CHECK(DirectResolveDemand(d));
}

void MaskPriority() {
    MetalGuestDraw d{};
    auto& s = d.state;
    s.instances = 1;
    s.primitive = 5;
    d.count = 4;
    s.color.extent = 1212u | (64u << 16);
    s.color.info = 0x9028;
    s.color_target_mask = 0xf;
    s.depth.control = 0x7007e0;
    s.shaders.blend_control[0] = 0x21000504;
    CHECK(DirectUiMaskDemand(d) && !DirectResolveDemand(d));
    s.primitive = 4;
    d.count = 30;
    CHECK(!DirectUiMaskDemand(d));
    s.shaders.blend_control[0] = 0x65010504;
    CHECK(DirectUiMaskDemand(d));
    for (unsigned i = 0; i < 8; ++i) {
        auto bad = d;
        switch (i) {
        case 0: bad.state.color.extent = 1024u | (1024u << 16); break;
        case 1: bad.state.depth.control |= 2; break;
        case 2: bad.count = 99; break;
        case 3: bad.state.color.extent = 128u | (64u << 16); break;
        case 4: bad.state.instances = 2; break;
        case 5: bad.indirect_args_address = 128; break;
        case 6: bad.state.color.info = 0x40718; break;
        case 7: bad.state.color_target_mask = 0xff; break;
        }
        CHECK(!DirectUiMaskDemand(bad));
    }
}

void SurfacePriority() {
    MetalGuestDraw d{};
    auto& s = d.state;
    d.indices = MetalIndexBuffer{0x80000, 65536};
    d.count = 32768;
    s.stage_enable = 0x45;
    s.primitive = 9;
    s.instances = 1;
    s.color.info = 0x42718;
    s.color_target_mask = 0xff;
    s.color.extent = 1280u | (720u << 16);
    s.depth.control = 0x7007e7;
    CHECK(DirectSurfaceDemand(d) && !DirectResolveDemand(d));
    for (unsigned i = 0; i < 12; ++i) {
        auto bad = d;
        switch (i) {
        case 0: bad.indices.reset(); break;
        case 1: bad.state.depth.control &= ~2u; break;
        case 2: bad.count -= 4; break;
        case 3: bad.state.stage_enable = 0; break;
        case 4: bad.state.instances = 2; break;
        case 5: bad.indirect_args_address = 128; break;
        case 6: bad.state.color.info = 0x40718; break;
        case 7: bad.state.color_target_mask = 15; break;
        case 8: bad.first_instance = 1; break;
        case 9: bad.state.color.extent = 960u | (540u << 16); break;
        case 10: bad.state.primitive = 4; break;
        case 11: bad.resolved_indirect = true; break;
        }
        CHECK(!DirectSurfaceDemand(bad));
    }
    d.count = 56540;
    s.color.extent = 1920u | (1080u << 16);
    CHECK(DirectSurfaceDemand(d));
}

void AuxiliaryResolvePriority() {
    MetalGuestDraw d{};
    auto& s=d.state;
    d.count=4;
    s.instances=1;
    s.primitive=5;
    s.color.extent=480u|(540u<<16);
    s.color.info=0x4171c;
    s.color_target_mask=15;
    s.shaders.ps_input_addr=2;
    CHECK(DirectAuxiliaryResolveDemand(d) && !DirectResolveDemand(d));
    for (unsigned i=0;i<10;++i) {
        auto bad=d;
        switch (i) {
        case 0: bad.indices.emplace(); break;
        case 1: bad.state.depth.control|=1; break;
        case 2: bad.count=3; break;
        case 3: bad.state.stage_enable=1; break;
        case 4: bad.state.instances=2; break;
        case 5: bad.indirect_args_address=128; break;
        case 6: bad.state.color.info=0xf028; break;
        case 7: bad.state.color_target_mask=0; break;
        case 8: bad.state.shaders.ps_input_addr=0; break;
        case 9: bad.state.color.extent=0; break;
        }
        CHECK(!DirectAuxiliaryResolveDemand(bad));
    }
    s.primitive=4;
    d.count=3;
    s.shaders.ps_input_addr=0x302;
    CHECK(DirectAuxiliaryResolveDemand(d));
}

int main() {
    SceneResolvePriority();
    MaskPriority();
    SurfacePriority();
    AuxiliaryResolvePriority();
    CheckInactiveHtile();
    CheckFloatFans();
    CheckR32Fan();
    CheckPolygon();
    CheckPassStats();
    CheckSingleColorSlice();
    CheckDirectColorSeed();
    CheckDirectColorAfterDepth();
    CheckGeometryProbe();
    {
        const float rows[][4] = {{0,-1}, {0,0}, {0,1}, {0,2}, {0,3}, {0,std::numeric_limits<float>::quiet_NaN()}};
        const auto data = std::as_bytes(std::span(rows));
        CHECK((SelectorClasses(data,16,6,0x20077fac) == std::array<unsigned,4>{1,1,1,3}));
        CHECK((SelectorClasses(data,16,7,0x20077fac) == std::array<unsigned,4>{}));
        CHECK((SelectorClasses(data,16,6,0x20077fad) == std::array<unsigned,4>{}));
        const _Float16 halves[][4] = {{0,-0.5}, {0,1.5}, {0,2.5}};
        CHECK((SelectorClasses(std::as_bytes(std::span(halves)),8,3,0x20067fac) == std::array<unsigned,4>{1,1,1,0}));
    }
    for (const auto count : {1u, 4u, 6u}) {
        DirectTargetLayers layers;
        CHECK(!layers.Ready(true, true));
        CHECK(layers.Include(0, count) && layers.Include(0, count));
        CHECK(layers.Ready(true, true));
        CHECK(layers.Ready(false, true) == (count == 1));
        CHECK(layers.Ready(true, false) == (count == 1));
        CHECK(!layers.Include(0, count + 1));
        CHECK(!layers.Include(2048, count));
        CHECK(layers.Include(1, count));
        CHECK(layers.Ready(true, true) == (count == 1));
    }
    DirectTargetLayers unusual;
    CHECK(!unusual.Include(0, 0) && !unusual.Include(2047, 2));
    CHECK(unusual.Include(0, 3) && !unusual.Ready(true, true));
    for (const auto len : {3u, 5u}) {
        DirectTargetLayers depth_prefix, color_prefix;
        CHECK(depth_prefix.Include(0, len, true) && depth_prefix.Ready(true, true));
        CHECK(!depth_prefix.Ready(false, true) && !depth_prefix.Ready(true, false));
        CHECK(color_prefix.Include(0, len) && !color_prefix.Ready(true, true));
    }
    for (const auto first : {1u, 2u}) {
        DirectTargetLayers depth, color, wrong_end;
        CHECK(depth.Include(first, 4 - first, true) && depth.Ready(true, true));
        CHECK(!depth.Ready(false, true) && !depth.Ready(true, false));
        CHECK(color.Include(first, 4 - first) && !color.Ready(true, true));
        CHECK(wrong_end.Include(first, 5 - first, true) && !wrong_end.Ready(true, true));
        CHECK(depth.Include(first, 4 - first) && !depth.Ready(true, true));
        CHECK(color.Include(first, 4 - first, true) && !color.Ready(true, true));
    }
    MetalGuestDraw tail{};
    tail.state.shaders.z_export_format = 1;
    tail.state.depth.view = 3u << 13;
    auto partial = tail;
    partial.state.depth.view |= 1;
    CHECK(DirectDepthState(tail.state.depth) != DirectDepthState(partial.state.depth));
    CHECK(DirectPassDemand(tail) != DirectPassDemand(partial));
    tail.state.shaders.z_export_format = partial.state.shaders.z_export_format = 0;
    tail.state.shaders.depth_shader_control = partial.state.shaders.depth_shader_control = 0x10;
    CHECK(DirectPassDemand(tail) != DirectPassDemand(partial));
    MetalGraphicsState a{};
    a.color.base = a.shaders.color_base[0] = 123;
    a.depth.z_read_base = a.depth.z_write_base = 321;
    a.shaders.num_interp = 1;
    auto b = a;
    b.color.base = b.shaders.color_base[0] = 124;
    b.color.clear_words[1] = 0xffffffff;
    b.depth.z_read_base = b.depth.z_write_base = 322;
    b.shaders.color_info[1] = 0x714;
    CHECK(DirectColorState(a.color) == DirectColorState(b.color));
    CHECK(DirectDepthState(a.depth) == DirectDepthState(b.depth));
    CHECK(DirectShaderState(a.shaders, false) == DirectShaderState(b.shaders, false));
    CHECK(DirectShaderState(a.shaders, true) != DirectShaderState(b.shaders, true));
    b.color.info = 0x9028;
    b.depth.z_info = 3;
    b.shaders.ps_inputs[0] = 0x10100;
    CHECK(DirectColorState(a.color) != DirectColorState(b.color));
    CHECK(DirectDepthState(a.depth) != DirectDepthState(b.depth));
    CHECK(DirectShaderState(a.shaders, false) != DirectShaderState(b.shaders, false));
    MetalGuestDraw draw{};
    draw.count = 4;
    draw.initiator = 2;
    auto& state = draw.state;
    state.primitive = 6;
    state.color_target_mask = 0xffffffffu;
    state.color_export = 4;
    state.shaders.color_shader_mask = 15;
    state.shaders.num_interp = 1;
    state.shaders.ps_input_addr = state.shaders.ps_input_ena = 0x22;
    CHECK(DirectRasterTopology(draw));
    CHECK(DirectVertexOutput(state));
    CheckLink(draw);

    std::string error;
    const auto geometry = PrepareMetalTriangleGeometry(draw, error);
    CHECK(geometry && std::holds_alternative<MetalTriangleList>(*geometry));
    const auto& strip = std::get<MetalTriangleList>(*geometry);
    CHECK(strip.topology == MetalPrimitiveTopology::TriangleStrip && strip.vertex_count == 4);

    state.primitive = 5;
    state.index_offset = 17;
    CHECK(DirectRasterTopology(draw) && DirectVertexOutput(state));
    CheckLink(draw);
    const auto fan_geometry = PrepareMetalTriangleGeometry(draw, error);
    CHECK(fan_geometry && std::holds_alternative<MetalTriangleList>(*fan_geometry));
    const auto& fan = std::get<MetalTriangleList>(*fan_geometry);
    CHECK(fan.topology == MetalPrimitiveTopology::TriangleFan && fan.vertex_count == 4 && fan.first_vertex == 17);

    for (unsigned n = 0; n < 14; ++n) {
        auto bad = draw;
        auto& s = bad.state;
        switch (n) {
        case 0: s.primitive = 21; break;
        case 1: s.primitive_restart = 1; break;
        case 2: s.instances = 2; break;
        case 3: s.shaders.ps_inputs[0] = 0x400; break;
        case 4: s.shaders.num_interp = 33; break;
        case 5: s.stage_enable = 1; break;
        case 6: s.geometry.streamout_config = 1; break;
        case 7: s.shaders.z_export_format = 1; break;
        case 8: s.color_export = 0x44; break;
        case 9: s.shaders.color_shader_mask = 0x3f; break;
        case 10: s.color_target_mask = 7; break;
        case 11: s.shaders.ps_inputs[0] = 0x420; break;
        case 12: s.primitive = 19; break;
        case 13: s.primitive = 0; break;
        }
        CHECK(!DirectRasterTopology(bad) && !DirectVertexOutput(s));
        if (s.primitive == 5) {
            s.primitive = 6;
            CHECK(!DirectRasterTopology(bad) && !DirectVertexOutput(s));
        }
    }
    for (unsigned n = 0; n < 6; ++n) {
        auto bad = draw;
        switch (n) {
        case 0: bad.count = 6; break;
        case 1: bad.indices.emplace(); break;
        case 2: bad.indirect_args_address = 0x100; break;
        case 3: bad.first_instance = 1; break;
        case 4: bad.initiator = 0; break;
        case 5: bad.state.index_offset = 0xfffffffdu; break;
        }
        CHECK(!DirectRasterTopology(bad));
        bad.state.primitive = 6;
        CHECK(!DirectRasterTopology(bad));
    }
    draw.initiator |= 0xe0000000u;
    CHECK(DirectRasterTopology(draw));
    state.primitive = 4;
    draw.count = 3;
    state.color_export = 0x44;
    state.shaders.color_shader_mask = 0x3f;
    CHECK(DirectRasterTopology(draw));
    std::puts("armGT Direct UI strip, fan and polygon checks passed");
}
