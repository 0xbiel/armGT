// A headless command stream with synthetic AIR inputs and two stored
// fragments per target pixel. No game data or legacy compiler is involved.
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_selection.hpp"
#include "metal_direct_cache.h"
#include "metal_direct_eqaa.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <thread>
#include <unistd.h>

namespace {
using namespace armgt;
using namespace armgt::metal;
using U = std::uint32_t;
constexpr auto base = 0x7201000000ull;
constexpr auto vs = base;
constexpr auto ps = base + 256;
constexpr auto dest = base + kPs4PageSize;
constexpr U width = 128, height = 64, bytes = width * height * sizeof(U);
constexpr auto color = dest + bytes;
constexpr auto fmask = color + bytes * 2;
constexpr auto cmask = fmask + kPs4PageSize;
constexpr auto copy = cmask + kPs4PageSize;
constexpr auto mapped = copy + bytes * 2 - base;
constexpr auto shade = 0xff0000ffu;
constexpr auto clear = 0xff00ff00u;
constexpr auto sentinel = 0x24681357u;
using Pixels = std::array<U, width * height>;

// Same geometry as the authored Direct raster fixture. Vertices 3 through
// 5 repeat vertex 0, producing a degenerate second triangle on a list.
constexpr std::array vertex{
    0xbeeb03ffu, 0u, 0x7e0602ffu, 0x3f400000u, 0x7e0802ffu, 0x3e800000u,
    0x7e0a02ffu, 0xbf400000u, 0x7d840081u, 0x00020705u, 0x7d840082u, 0x00040905u,
    0x7e0a02f2u, 0x7e0c0280u, 0xf80000cfu, 0x05040201u, 0xf80008d4u, 0x00060000u, 0xbf810000u,
};
// Packed FP16 RGBA for solid red plus a masked-off MRT1.
constexpr std::array pixel{
    0xbeeb03ffu, 0u, 0x7e0002ffu, 0x00003c00u, 0x7e0202ffu, 0x3c000000u,
    0x7e040280u, 0xf8001413u, 2u, 0xf8000c0fu, 0x100u, 0xbf810000u,
};

void Init(GuestMemoryMap& map, unsigned fill, std::span<const U> shader_words = pixel,
          std::span<const U> vs_words = vertex, std::size_t map_size = mapped) {
    char name[] = "/tmp/armgt-eqaa-XXXXXX";
    const int fd = ::mkstemp(name);
    ARMGT_CHECK(fd >= 0 && ::ftruncate(fd, map_size) == 0);
    ARMGT_CHECK(map.MapRegion(0, base, map_size, 0, 3, name, false) == Status::Ok);
    ARMGT_CHECK(::close(fd) == 0 && ::unlink(name) == 0);
    const auto shader = [&](auto address, std::span<const U> words) {
        std::array<std::uint8_t, 28> header{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
        const auto size = U(words.size_bytes()) << 8;
        std::memcpy(header.data()+8, &size, sizeof(size));
        ARMGT_CHECK(map.WriteDirect(address, words.data(), words.size_bytes()));
        ARMGT_CHECK(map.WriteDirect(address+words.size_bytes(), header.data(), header.size()));
    };
    shader(vs, vs_words);
    shader(ps, shader_words);
    std::array<std::uint8_t, 128> status{};
    status.fill(fill);
    ARMGT_CHECK(map.WriteDirect(cmask, status.data(), status.size()));
    Pixels untouched{};
    untouched.fill(sentinel);
    ARMGT_CHECK(map.WriteDirect(dest, untouched.data(), bytes));
}

auto Commands(U topology, bool bad = false) {
    constexpr auto extent = width | (height << 16);
    return std::array{
        0xc0047600u, 0x48u, U(vs >> 8), U(vs >> 40), 0x32c008au, 0x10u,
        0xc0047600u, 0x08u, U(ps >> 8), U(ps >> 40), 0x2c0043u, 0x18u,
        0xc0026900u, 0x08eu, 0xfu, 0x3fu, 0xc0016900u, 0x1c5u, 0x44u,
        0xc0026900u, 0x1b3u, 2u, 2u, 0xc0016900u, 0x200u, 0u,
        0xc0016900u, 0x1e0u, 0x65010504u, 0xc0016900u, 0x2f8u, 0x100002u,
        0xc0026900u, 0x202u, 0x00cc0010u, 0x50u, 0xc0016900u, 0x207u, 0x1240000u,
        0xc00e6900u, 0x318u, U(color >> 8), 0x00f0000fu, 127u, 0u, 0xe028u, 0xa1ceu,
        0u, U(cmask >> 8), 0u, U(fmask >> 8), 127u, clear, 0u, 0u, 0xc0001000u, extent,
        0xc0017900u, 0x242u, topology, 0xc0012d00u, topology == 4 ? 6u : 4u, 2u,
        0xc00e6900u, 0x327u, U((bad ? color : dest) >> 8), 15u, 127u, 0u, 0x8028u, 0x1ceu,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xc0001000u, extent,
        0xc0016900u, 0x202u, 0x00cc0030u, 0xc0012d00u, 3u, 2u,
    };
}

// An unsupported reversed-channel pass still consumes the guest's pending
// CMASK clear before the next color resolve. No draw or fake PSO is needed.
auto ReversedCommands(U topology) {
    auto commands = Commands(topology);
    const auto set = [&](U reg, U value) {
        const auto cursor = std::ranges::find(commands, reg);
        ARMGT_CHECK(cursor != commands.end());
        cursor[1] = value;
    };
    set(0x08e, ~0u);
    std::ranges::find(commands, 0x08eu)[2] = 15u;
    set(0x1c5, 4u);
    set(0x1e0, 0x65000504u);
    set(0x2f8, 0x20c002u);
    set(0x207, 0u);
    std::ranges::find(commands, 0x318u)[5] = 0xf028u;
    std::ranges::find(commands, 0x327u)[5] = 0x9028u;
    set(0xc0012d00u, topology == 6 ? 1876u : topology == 4 ? 864u : 4u);
    return commands;
}

// Single-MRT variant. No color export beyond MRT0 can be observed. The
// extra line list only consumes the clear and never executes as triangles.
auto SingleMaskCommands(U topology) {
    auto packet = ReversedCommands(topology);
    std::ranges::find(packet, 0x08eu)[1] = 15u;
    if (topology == 2) {
        std::ranges::find(packet, 0xc0012d00u)[1] = 6;
        std::ranges::find(packet, 0x202u)[2] = 0x10;
        std::ranges::find(packet, 0x1b3u)[1] = 1;
        std::ranges::find(packet, 0x1b3u)[2] = 1;
    }
    return packet;
}

void CheckDeferredClear(bool single = false) {
    GuestMemoryMap map;
    Init(map, 0);
    const MetalShaderInputMemory memory{map};
    MetalGraphicsProgramCompilers strict{};
    strict.direct_only = true;
    strict.direct_fragment = &CompileMetalDirectFragment;
    std::vector<MetalVerifiedRasterPrograms> raster;
    std::vector<MetalVerifiedTessellationPrograms> patches;
    std::string error;
    using Kind = MetalGraphicsProgramKind;
    for (U primitive : {2u, 4u, 5u, 6u}) {
        if (!single && primitive == 2) continue;
        auto pm4 = MetalGraphicsPm4Decoder{}.Decode(single ? SingleMaskCommands(primitive)
                                                          : ReversedCommands(primitive));
        auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&pm4);
        ARMGT_CHECK(draws && draws->size() == 2);
        auto& draw = draws->front();
        if (primitive == 4) draw.indices.emplace();
        const auto resolve = ResolveMetalColorResolve(draws->back().state, error);
        const auto fast = ResolveMetalColorFastClear(draw.state, error);
        ARMGT_CHECK(resolve && fast && resolve->source == fast->surface);
        ARMGT_CHECK(!DirectEqaaBacking(map, draw));
        auto check = [&](MetalGuestDraw candidate, bool accepted) {
            const std::array packet{candidate, draws->back()};
            const auto batches = ResolveMetalGraphicsBatches(memory, packet, raster, patches, strict, error);
            ARMGT_CHECK(batches && batches->size() == 1u + unsigned(accepted));
            if (accepted) ARMGT_CHECK(batches->front().kind == Kind::EliminateFastClear &&
                                      batches->front().first_draw == 0 && batches->front().draw_count == 1);
            ARMGT_CHECK(batches->back().kind == Kind::ColorResolve && batches->back().first_draw == 1);
            ARMGT_CHECK(raster.empty() && patches.empty());
        };
        check(draw, true);
        if (primitive == 2) {
            for (unsigned k = 0; k < 8; ++k) {
                auto bad = draw;
                switch (k) {
                case 0: --bad.count; break;
                case 1: bad.indices.emplace(); break;
                case 2: bad.indirect_args_address = base; break;
                case 3: bad.first_instance = 1; break;
                case 4: bad.state.instances = 2; break;
                case 5: bad.initiator = 0; break;
                case 6: bad.state.primitive_restart = true; break;
                case 7: bad.state.color_target_mask = ~0u; break;
                }
                ARMGT_CHECK(!DirectEqaaClear(map, bad));
            }
        }
        for (unsigned k = 0; k < 10; ++k) {
            auto bad = draw;
            auto& s = bad.state;
            switch (k) {
            case 0: s.color_target_mask = 0; break;
            case 1: s.color_export = 0x44; break;
            case 2: s.color.cmask_base = s.color.base; break;
            case 3: s.color.fmask_base -= 1; break;
            case 4: s.color.clear_words[1] = 1; break;
            case 5: s.color.cmask_base = U((base + mapped) >> 8); break;
            case 6: s.color.view = 1; break;
            case 7: s.color.cmask_base = s.color.fmask_base; break;
            case 8: s.color_target_mask = 7; break;
            case 9: s.color_target_mask = 0xff; break;
            }
            check(bad, false);
        }
    }
}

void Start(DirectMetalBackend& backend, GuestMemoryMap& map) {
    MetalBackendConfig config{.create_window = false};
    config.async_shader_compilation = true;
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    ARMGT_CHECK(backend.Initialize(config, &map));
}

void ReversedClear(unsigned fill, U single = 0) {
    GuestMemoryMap map;
    Init(map, fill);
    DirectMetalBackend backend;
    Start(backend, map);
    auto draw = single ? SingleMaskCommands(single) : ReversedCommands(6);
    // The asymmetric clear value makes any unwanted component swap visible.
    constexpr U value = 0x116c375au;
    const auto reg = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(reg != draw.end());
    reg[12] = value;
    const auto submit = [&] {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
    };
    submit();
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    if (fill) {
        // Expanded CMASK requires a prior producer. Mixed metadata cannot
        // prove a register clear. Neither may replace the existing bytes.
        Pixels untouched{};
        ARMGT_CHECK(std::ranges::count(status, fill) == status.size());
        ARMGT_CHECK(map.ReadNonFaulting(dest, untouched.data(), bytes));
        ARMGT_CHECK(std::ranges::count(untouched, sentinel) == untouched.size());
    } else {
        ARMGT_CHECK(std::ranges::count(status, 255) == status.size());
        const auto inspect = [&] {
            constexpr std::array dma{0xc0055000u, 0u, U(dest), U(dest >> 32), U(copy), U(copy >> 32), bytes};
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels output{};
            ARMGT_CHECK(map.ReadNonFaulting(copy, output.data(), bytes));
            ARMGT_CHECK(std::ranges::count(output, value) == output.size());
        };
        inspect();
        // A later draw may change its clear word. Expanded metadata must
        // preserve both stored fragments from the previous command buffer.
        reg[12] ^= 0xffffffffu;
        submit();
        inspect();
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

void Reject(unsigned fill, bool overlap = false) {
    GuestMemoryMap map;
    Init(map, fill);
    DirectMetalBackend backend;
    Start(backend, map);
    const auto draw = Commands(4, overlap);
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(backend.GetTelemetry().graphics_submissions_rejected == 1);
    Pixels unchanged{};
    ARMGT_CHECK(map.ReadNonFaulting(dest, unchanged.data(), bytes));
    ARMGT_CHECK(std::ranges::count(unchanged, sentinel) == unchanged.size());
    backend.Shutdown();
}

void CheckKeys() {
    GuestMemoryMap map;
    Init(map, 0);
    const MetalShaderInputMemory memory{map};
    const auto pm4 = MetalGraphicsPm4Decoder{}.Decode(Commands(4));
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&pm4);
    ARMGT_CHECK(draws && draws->size() == 2);
    const auto& draw = draws->front();
    std::string error;
    const auto link = [&](const MetalGuestDraw& d, bool enabled = true) {
        return BuildDirectLink(memory, d, vertex, pixel, {.barycentrics=true, .allow_eqaa=enabled}, error);
    };
    ARMGT_CHECK(!link(draw, false) && DirectEqaaBacking(map, draw));
    const auto pair = link(draw);
    if (!pair) std::fprintf(stderr, "link rejected: %s\n",error.c_str());
    ARMGT_CHECK(pair && pair->raster_samples == 2 && MatchesDirectLink(*pair, memory, draw));
    for (unsigned k=0; k<13; ++k) {
        auto bad = draw;
        auto& s = bad.state;
        switch (k) {
        case 0: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 1; break; // sample frequency
        case 1: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 0x2002; break; // ancillary
        case 2: s.shaders.aa_config = 1; break;
        case 3: s.shaders.aa_config |= 1u<<22; break;
        case 4: s.shaders.depth_shader_control |= 1; break;
        case 5: s.color_target_mask = 0xff; break;
        case 6: s.shaders.blend_control[0] ^= 1u; break;
        case 7: s.color.view = 1; break;
        case 8: s.color.attrib ^= 1u<<15; break;
        case 9: bad.count = 3; break;
        case 10: bad.indices.emplace(); break;
        case 11: s.instances = 2; break;
        case 12: s.primitive = 5; break;
        }
        ARMGT_CHECK(!link(bad) && !MatchesDirectLink(*pair, memory, bad));
    }
    for (unsigned k=0; k<8; ++k) {
        auto bad = draw;
        auto& c = bad.state.color;
        switch (k) {
        case 0: c.cmask_base = c.base; break;
        case 1: c.fmask_base = c.cmask_base; break;
        case 2: c.fmask_base = 0; break;
        case 3: c.clear_words[1] = 1; break;
        case 4: c.cmask_base = U((base + mapped) >> 8); break;
        case 5: c.fmask_base = c.base; break;
        case 6: c.fmask_base -= 1; break; // Last 256 bytes of stored fragments.
        case 7: c.cmask_base = c.fmask_base + 1; break;
        }
        ARMGT_CHECK(!DirectEqaaBacking(map, bad));
    }
    const auto& resolve = draws->back().state;
    ARMGT_CHECK(ResolveMetalColorResolve(resolve, error));
    for (auto alias : {color, fmask, cmask, cmask - 256}) {
        auto bad = resolve;
        bad.ColorTarget(1).base = U(alias >> 8);
        ARMGT_CHECK(!ResolveMetalColorResolve(bad, error));
        ARMGT_CHECK(error == "Overlapping guest Metal color resolve backing");
    }
    const auto& state = draw.state;
    const auto v = CompileMetalDirectVertex(vertex, state, memory, *pair, error, pixel);
    auto f = CompileMetalDirectFragment(pixel, state, error, {&memory, std::make_shared<const DirectLink>(*pair)});
    ARMGT_CHECK(v && f);
    MetalRasterColorLayout colors{};
    colors[0] = {MTLPixelFormatRGBA8Unorm, {0x65010504, 0x8028, 15}};
    const auto key = [&] {
        return DirectPipelineKey::Make({}, *f, colors, MTLPixelFormatInvalid, false, true, &*v);
    };
    const auto multi = key();
    ARMGT_CHECK(multi && multi->raster_samples == 2);
    colors[0].state.write_mask = 7;
    ARMGT_CHECK(!key());
    colors[0].state.write_mask = 15;
    auto changed = *pair;
    changed.raster_samples = 4;
    f->link = std::make_shared<const DirectLink>(changed);
    ARMGT_CHECK(!key());
    changed.raster_samples = 1;
    ARMGT_CHECK(!MatchesDirectLink(changed, memory, draw));
    // The single-sample shader pair produces identical AIR and fixed state.
    // Only the two stored fragments must distinguish the native pipeline.
    auto normal = draw;
    normal.state.shaders.aa_config = 0;
    normal.state.shaders.color_info[0] = normal.state.color.info = 0x8028;
    normal.state.color.attrib = 0x1ce;
    normal.state.color.cmask_base = normal.state.color.fmask_base = 0;
    const auto normal_pair = link(normal);
    ARMGT_CHECK(normal_pair && normal_pair->raster_samples == 1);
    ARMGT_CHECK(!MatchesDirectLink(*normal_pair, memory, draw) && !MatchesDirectLink(*pair, memory, normal));
    auto normal_v = CompileMetalDirectVertex(vertex, normal.state, memory, *normal_pair, error, pixel);
    auto normal_f = CompileMetalDirectFragment(pixel, normal.state, error,
                          {&memory, std::make_shared<const DirectLink>(*normal_pair)});
    ARMGT_CHECK(normal_v && normal_f);
    ARMGT_CHECK(v->ir == normal_v->ir);
    ARMGT_CHECK(std::get<MetalDirectAir>(f->code).ir == std::get<MetalDirectAir>(normal_f->code).ir);
    f = std::move(normal_f);
    const auto single = key();
    ARMGT_CHECK(single && single->raster_samples == 1 && single != multi);
    auto normalized = *multi;
    normalized.raster_samples = 1;
    ARMGT_CHECK(normalized == single);
}

void Render(U topology) {
    GuestMemoryMap map;
    Init(map, 0);
    DirectMetalBackend backend;
    Start(backend, map);
    const auto draw = Commands(topology);
    const auto read = [&](auto address, auto& output) {
        const std::array dma{0xc0055000u, 0u, U(address), U(address >> 32), U(copy), U(copy >> 32), U(sizeof(output))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(map.ReadNonFaulting(copy, output.data(), sizeof(output)));
    };
    Pixels resolved{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);
    for (unsigned n = 0;; ++n) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (backend.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Rejected EQAA draw %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        read(dest, resolved);
        if (!n) ARMGT_CHECK(std::ranges::count(resolved, clear) == resolved.size());
        if (std::ranges::count(resolved, shade) > 1000) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    ARMGT_CHECK(std::ranges::count(status, 255) == status.size());
    std::array<U, 2 * width * height> raw{};
    read(color, raw);
    unsigned partial = 0;
    for (std::size_t n=0; n<resolved.size(); ++n) {
        const U a = raw[n], b = raw[n+resolved.size()];
        ARMGT_CHECK((a == clear || a == shade) && (b == clear || b == shade));
        partial += a != b;
        for (unsigned k=0; k<32; k+=8) {
            const int sum = int((a>>k)&255u) + int((b>>k)&255u);
            ARMGT_CHECK(std::abs(2*int((resolved[n]>>k)&255u) - sum) <= 1);
        }
    }
    ARMGT_CHECK(partial && std::ranges::count(resolved, clear) > 1000);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
    std::printf("Direct EQAA %u checked %zu pixels, %u partial\n", topology, resolved.size(), partial);
}
void CheckEmptyResolveGuard() {
    GuestMemoryMap map;
    Init(map, 0xff);
    const auto result = MetalGraphicsPm4Decoder{}.Decode(ReversedCommands(6));
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&result);
    ARMGT_CHECK(draws && draws->size() == 2);
    std::string error;
    const auto resolve = ResolveMetalColorResolve(draws->back().state, error);
    ARMGT_CHECK(resolve);
    const auto can_defer = [&](auto hazard) {
        return DirectEqaaMissingSource(map, *resolve, [=](auto address, auto) { return address == hazard; });
    };
    ARMGT_CHECK(can_defer(0));
    // Pending writes and fences must block all four ranges. Marked GPU
    // ownership also prevents taking the diagnostic path.
    for (auto address : {color, cmask, fmask, dest}) {
        ARMGT_CHECK(!can_defer(address));
        map.MarkGpuWritten(address, 1);
        ARMGT_CHECK(!can_defer(0));
        map.ClearSubresourceGpuWritten(address, 1);
        ARMGT_CHECK(can_defer(0));
    }
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.WriteDirect(cmask, status.data(), status.size()) && !can_defer(0));
    status.fill(0xff);
    status.back() = 0xfe;
    ARMGT_CHECK(map.WriteDirect(cmask, status.data(), status.size()) && !can_defer(0));
    status.back() = 0xff;
    ARMGT_CHECK(map.WriteDirect(cmask, status.data(), status.size()) && can_defer(0));
}

void CheckEmptyResolve(bool reversed) {
    GuestMemoryMap map;
    Init(map, 0xff);
    std::array<U, 2 * width * height> source{}, original{};
    original.fill(0x418572abu);
    ARMGT_CHECK(map.WriteDirect(color, original.data(), sizeof(original)));
    DirectMetalBackend backend;
    Start(backend, map);
    constexpr auto fence = base + 0x800;
    constexpr U value = 0x36790271u;
    const auto cmds = reversed ? ReversedCommands(6) : Commands(4);
    std::vector<U> packet(cmds.begin(), cmds.end());
    packet.insert(packet.end(), {0xc0044700u, 0x528u, U(fence), U(fence >> 32) | 0x20000000u, value, 0u});
    backend.SubmitGfx(packet.data(), packet.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    U observed{};
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
        backend.PollCompletions();
        ARMGT_CHECK(map.ReadNonFaulting(fence, &observed, sizeof(observed)));
        if (observed == value) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } while (std::chrono::steady_clock::now() < until);
    ARMGT_CHECK(observed == value);
    Pixels unchanged{};
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(dest, unchanged.data(), bytes));
    ARMGT_CHECK(std::ranges::count(unchanged, sentinel) == unchanged.size());
    ARMGT_CHECK(map.ReadNonFaulting(color, source.data(), sizeof(source)) && source == original);
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    ARMGT_CHECK(std::ranges::count(status, 255) == status.size());
    ARMGT_CHECK(!map.IsSubresourceGpuWritten(dest, bytes));
    ARMGT_CHECK(!map.IsSubresourceGpuWritten(color, sizeof(source)));
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

namespace blend {
// Depth and stencil use a 128x128 macro tile. Place this fixture after the
// existing 128x64 controls so their backing and mapping limits stay intact.
constexpr U height = 128, bytes = width * height * sizeof(U);
constexpr auto dest = base + ::mapped;
constexpr auto color = dest + bytes;
constexpr auto fmask = color + bytes * 2;
constexpr auto cmask = fmask + kPs4PageSize;
constexpr auto copy = cmask + kPs4PageSize;
constexpr auto zbase = copy + bytes * 2;
constexpr auto stbase = zbase + bytes * 2;
constexpr auto htile = stbase + bytes;
constexpr auto map_size = htile + kPs4PageSize - base;
using Pixels = std::array<U, width * height>;

// Single logical MRT, packed RGBA = (1/8, 1/4, 3/4, 1/2). Physical ABGR
// writes use logical alpha for BGR, zero for A, and 1-A for every destination.
constexpr auto reversed_vertex = [] {
    std::array<U, vertex.size()-2> result{};
    std::copy_n(vertex.begin(), result.size(), result.begin());
    result[result.size()-3] = 0xf80008cfu; // POS0 done, no layer export.
    result.back() = 0xbf810000u;
    return result;
}();
constexpr std::array reversed_pixel{
    0xbeeb03ffu, 0u, 0x7e0002ffu, 0x34003000u, 0x7e0202ffu, 0x38003a00u,
    0xf8001c0fu, 0x100u, 0xbf810000u,
};
constexpr auto reverse_clear = 0x106c375cu;
constexpr auto index_address = base + 1024;

std::vector<U> BlendCommands(U topology, U variant = 0) {
    const auto packet = ReversedCommands(topology);
    std::vector<U> words(packet.begin(), packet.end());
    const auto source = std::ranges::find(words, 0x318u);
    const auto resolved = std::ranges::find(words, 0x327u);
    source[1] = U(color >> 8);
    source[8] = U(cmask >> 8);
    source[10] = U(fmask >> 8);
    source[12] = reverse_clear;
    resolved[1] = U(dest >> 8);
    source[3] = source[11] = resolved[3] = width * height / 64 - 1;
    source[16] = resolved[16] = width | (height << 16);
    const auto ctl = topology == 4 ? 0x5005e6u :
                     topology == 5 ? 0x5005e2u : variant ? 0x5005e7u : 0x5005e3u;
    std::ranges::find(words, 0x200u)[1] = ctl;
    if (variant) std::ranges::find(words, 0x08eu)[1] = 15u;
    words.insert(words.begin(), {
        0xc0086900u, 0x010u, 0xa0102007u, 0x20102001u, U(zbase>>8), U(stbase>>8),
        U(zbase>>8), U(stbase>>8), 0x780fu, 0xffu,
        0xc0016900u, 0x005u, U(htile>>8),
        0xc0016900u, 0x2afu, 8u,
        0xc0036900u, 0x10bu, 0x30030u, 0x10101u, 0x10101u});
    if (topology == 4) {
        const auto draw = std::ranges::find(words, 0xc0012d00u);
        ARMGT_CHECK(draw != words.end());
        const auto at = words.erase(draw, draw+3);
        words.insert(at, {0xc0002a00u, 0u, 0xc0042700u, 864u,
                         U(index_address), U(index_address >> 32), 864u, 0u});
    }
    return words;
}

void CheckReversedBlend(U topology, U variant = 0) {
    GuestMemoryMap map;
    Init(map, 0, reversed_pixel, reversed_vertex, map_size);
    const MetalShaderInputMemory memory(map);
    const auto decoded = MetalGraphicsPm4Decoder{}.Decode(BlendCommands(topology, variant));
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&decoded);
    ARMGT_CHECK(draws && draws->size() == 2);
    const auto& draw = draws->front();
    std::string error;
    const auto link = [&](const MetalGuestDraw& d, bool enabled = true) {
        return BuildDirectLink(memory, d, reversed_vertex, reversed_pixel, {.barycentrics=true, .allow_eqaa=enabled}, error);
    };
    ARMGT_CHECK(!link(draw, false) && DirectEqaaBacking(map, draw));
    const auto pair = link(draw);
    if (!pair) std::fprintf(stderr, "link rejected %s\n",error.c_str());
    ARMGT_CHECK(pair && pair->raster_samples == 2 && MatchesDirectLink(*pair, memory, draw));
    for (unsigned k = 0; k < 21; ++k) {
        auto bad = draw;
        auto& s = bad.state;
        switch (k) {
        case 0: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 1; break;
        case 1: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 0x2002; break;
        case 2: s.shaders.aa_config = 1; break;
        case 3: s.shaders.aa_config |= 1u<<22; break;
        case 4: s.shaders.depth_shader_control |= 1; break;
        case 5: s.color_target_mask = 0; break;
        case 6: s.shaders.blend_control[0] ^= 1u; break;
        case 7: s.color.view = 1; break;
        case 8: s.color.attrib ^= 1u<<15; break;
        case 9: bad.count = 2; break;
        case 10: bad.indices.emplace(); break;
        case 11: s.instances = 2; break;
        case 12: s.primitive = 21; break;
        case 13: s.shaders.color_shader_mask = 0x3f; break;
        case 14: s.color_export = 0x44; break;
        case 15: bad.indirect_args_address = index_address; break;
        case 16: s.shaders.blend_control[0] = 0x25000504; break;
        case 17: bad.first_instance = 1; break;
        case 18: s.color_target_mask = 7; break;
        case 19: s.primitive_restart = true; break;
        case 20:
            if (bad.indices) bad.indices->first_index = 1;
            else s.index_offset = ~0u;
            break;
        }
        ARMGT_CHECK(!link(bad) && !MatchesDirectLink(*pair, memory, bad));
    }
    const auto& state = draw.state;
    const auto v = CompileMetalDirectVertex(reversed_vertex, state, memory, *pair, error, reversed_pixel);
    ARMGT_CHECK(v);
    ARMGT_CHECK(!CompileMetalDirectFragment(reversed_pixel, state, error));
    auto f = CompileMetalDirectFragment(reversed_pixel, state, error, {&memory, std::make_shared<const DirectLink>(*pair)});
    ARMGT_CHECK(f && f->info && f->info->abgr_source_alpha && f->Outputs() == 1);
    MetalRasterColorLayout colors{};
    colors[0] = {MTLPixelFormatRGBA8Unorm, {0x65000504, 0x9028, 15}};
    const auto key = [&] {
        return DirectPipelineKey::Make({}, *f, colors, MTLPixelFormatInvalid, false, true, &*v);
    };
    const auto multi = key();
    ARMGT_CHECK(multi && multi->raster_samples == 2);
    const auto valid = colors;
    for (unsigned k=0; k<5; ++k) {
        colors=valid;
        switch (k) {
        case 0: colors[0].state.write_mask = 7; break;
        case 1: colors[0].state.blend ^= 1; break;
        case 2: colors[0].state.info = 0x8028; break;
        case 3: colors[0].format = MTLPixelFormatBGRA8Unorm; break;
        case 4: colors[1] = colors[0]; break;
        }
        ARMGT_CHECK(!key());
    }
    colors=valid;
    auto stale = *pair;
    stale.raster_samples = 1;
    f->link = std::make_shared<const DirectLink>(stale);
    ARMGT_CHECK(!key() && !MatchesDirectLink(stale, memory, draw));
    f->link = std::make_shared<const DirectLink>(*pair);
    f->info.reset();
    ARMGT_CHECK(!key());
}

void RenderReversedBlend(U topology, U variant = 0) {
    GuestMemoryMap map;
    Init(map, 0, reversed_pixel, reversed_vertex, map_size);
    std::array<std::uint16_t, 864> indices{0, 1, 2};
    ARMGT_CHECK(map.WriteDirect(index_address, indices.data(), sizeof(indices)));
    DirectMetalBackend backend;
    Start(backend, map);
    const auto draw = BlendCommands(topology, variant);
    const auto read = [&](auto address, auto& output) {
        const std::array dma{0xc0055000u, 0u, U(address), U(address >> 32), U(copy), U(copy >> 32), U(sizeof(output))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(map.ReadNonFaulting(copy, output.data(), sizeof(output)));
    };
    Pixels resolved{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    for (unsigned n = 0;; ++n) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        if (backend.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Rejected EQAA blend %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        read(dest, resolved);
        const auto untouched = std::ranges::count(resolved, reverse_clear);
        if (!n) ARMGT_CHECK(untouched == resolved.size());
        if (untouched != resolved.size()) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    ARMGT_CHECK(std::ranges::count(status, 255) == status.size());
    std::array<U, 2 * width * height> raw{};
    read(color, raw);
    const auto mix = [](U dst) {
        constexpr std::array<unsigned, 4> eighths{0, 6, 2, 1};
        U out = 0;
        for (unsigned i=0; i<4; ++i) {
            const U lane = (dst >> (8*i)) & 255;
            out |= ((8 * lane + 255 * eighths[i] + 8) / 16) << (8*i);
        }
        return out;
    };
    // Stencil set to replace on pass and test != 1 suppresses the
    // overlapping strip triangle after each first fragment.
    const auto expected = mix(reverse_clear);
    unsigned partial = 0, shaded = 0;
    for (std::size_t n=0; n<resolved.size(); ++n) {
        constexpr U macro_pixels = 128 * 64;
        const auto first = n + (n / macro_pixels) * macro_pixels;
        const U a = raw[first], b = raw[first + macro_pixels];
        for (auto v : {a, b}) {
            if (v == reverse_clear) continue;
            ++shaded;
            ARMGT_CHECK(v == expected);
        }
        partial += a != b;
        for (unsigned k=0; k<32; k+=8) {
            const int sum = int((a>>k)&255u) + int((b>>k)&255u);
            ARMGT_CHECK(std::abs(2*int((resolved[n]>>k)&255u) - sum) <= 1);
        }
    }
    std::printf("topology=%u shaded samples=%u partial=%u resolved=%zu\n",topology, shaded, partial, resolved.size());
    ARMGT_CHECK(partial && shaded > 2000 && std::ranges::count(resolved, reverse_clear) > 1000);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

std::vector<U> DepthCommands(bool raw = false) {
    auto packet = BlendCommands(6);
    const auto second = std::ranges::find(packet, 0x327u);
    ARMGT_CHECK(second != packet.end() && second[-1] == 0xc00e6900u);
    packet.erase(second - 1, packet.end());
    std::ranges::find(packet, 0x08eu)[1] = 0;
    std::ranges::find(packet, 0x200u)[1] = 0x7007e6u;
    if (raw) packet.insert(packet.begin(), {0xc0016900u, 0u, 0x40u});
    return packet;
}

void CheckDisabledColor() {
    GuestMemoryMap map;
    Init(map, 0, reversed_pixel, reversed_vertex, map_size);
    const MetalShaderInputMemory memory(map);
    const auto decoded = MetalGraphicsPm4Decoder{}.Decode(DepthCommands());
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&decoded);
    ARMGT_CHECK(draws && draws->size() == 1);
    const auto& draw = draws->front();
    std::string error;
    const auto link = [&](const MetalGuestDraw& d, bool enabled = true, bool z = true) {
        return BuildDirectLink(memory, d, reversed_vertex, reversed_pixel,
             {.barycentrics=true, .allow_depth_only=z, .allow_eqaa=enabled}, error);
    };
    ARMGT_CHECK(!link(draw, false) && !link(draw, true, false));
    ARMGT_CHECK(DirectEqaaBacking(map, draw) && !DirectEqaaClear(map, draw));
    const auto pair = link(draw);
    if (!pair) std::fprintf(stderr, "link rejected %s\n",error.c_str());
    ARMGT_CHECK(pair && pair->raster_samples == 2 && MatchesDirectLink(*pair, memory, draw));
    for (unsigned k = 0; k < 18; ++k) {
        auto bad = draw;
        auto& s = bad.state;
        auto& d = s.depth;
        switch (k) {
        case 0: d.control = 0x7007e2; break;
        case 1: d.z_info ^= 4; break;
        case 2: d.stencil_info = 0; break;
        case 3: d.view = 1; break;
        case 4: d.htile_base = 0; break;
        case 5: s.color_target_mask = 0xf0; break;
        case 6: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 1; break;
        case 7: d.render_control |= 1; break;
        case 8: d.z_write_base -= 1; break;
        case 9: d.htile_surface = 0; break;
        case 10: d.z_write_base = d.z_read_base = s.color.base; break;
        case 11: d.z_write_base = d.z_read_base = s.color.cmask_base; break;
        case 12: d.htile_base = s.color.fmask_base; break;
        case 13: d.htile_base = d.z_read_base; break;
        case 14: d.htile_base = U((base + map_size) >> 8); break;
        case 15: d.z_write_base = d.z_read_base = U((base + map_size) >> 8); break;
        case 16: d.size ^= 1; break;
        case 17: d.slice ^= 1; break;
        }
        ARMGT_CHECK(!DirectEqaaBacking(map, bad) && !DirectEqaaClear(map, bad));
        if (k < 10) ARMGT_CHECK(!link(bad) && !MatchesDirectLink(*pair, memory, bad));
    }
    const auto& state = draw.state;
    const auto v = CompileMetalDirectVertex(reversed_vertex, state, memory, *pair, error, reversed_pixel);
    ARMGT_CHECK(v);
    auto f = CompileMetalDirectFragment(reversed_pixel, state, error, {&memory, std::make_shared<const DirectLink>(*pair)});
    if (!f) std::fprintf(stderr, "stage rejected %s\n",error.c_str());
    ARMGT_CHECK(f && f->info && f->info->raster_depth_only && !f->info->abgr_source_alpha && f->Outputs() == 0);
    MetalRasterColorLayout colors{};
    const auto key = [&](MTLPixelFormat format, bool stencil = false) {
        return DirectPipelineKey::Make({}, *f, colors, format, stencil, true, &*v);
    };
    const auto multi = key(MTLPixelFormatDepth32Float);
    ARMGT_CHECK(multi && multi->raster_samples == 2);
    ARMGT_CHECK(!key(MTLPixelFormatInvalid));
    ARMGT_CHECK(!key(MTLPixelFormatDepth16Unorm));
    ARMGT_CHECK(!key(MTLPixelFormatDepth32Float,true));
    colors[0] = {MTLPixelFormatRGBA8Unorm, {0x65000504, 0x9028, 15}};
    ARMGT_CHECK(!key(MTLPixelFormatDepth32Float));
}

void RenderDisabledColor() {
    GuestMemoryMap map;
    Init(map, 0, reversed_pixel, reversed_vertex, map_size);
    DirectMetalBackend backend;
    Start(backend, map);
    const auto draw = DepthCommands(true);
    std::array<U, width * height * 2> raw{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    for (;;) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        const std::array dma{0xc0055000u, 0u, U(zbase), U(zbase >> 32), U(copy), U(copy >> 32), U(sizeof(raw))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        if (backend.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Rejected EQAA Z %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        ARMGT_CHECK(map.ReadNonFaulting(copy, raw.data(), sizeof(raw)));
        const auto written = raw.size() - std::ranges::count(raw, 0);
        if (written) {
            std::printf("Z written samples=%zu first=%08x\n",written,*std::ranges::find_if(raw, [](U v){return v != 0;}));
            ARMGT_CHECK(written == 6144);
            ARMGT_CHECK(std::ranges::count(raw, 0x3e800000u) == written);
            break;
        }
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    ARMGT_CHECK(std::ranges::count(status, 0) == status.size());
    ARMGT_CHECK(!map.IsSubresourceGpuWritten(color, 2 * bytes));
    ARMGT_CHECK(!map.IsSubresourceGpuWritten(cmask, status.size()));
    ARMGT_CHECK(!map.IsSubresourceGpuWritten(fmask, kPs4PageSize));
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}
// A narrower, nearer producer partially occludes the subsequent color pass.
void CheckCompressedDependency() {
    GuestMemoryMap map;
    auto occluder = reversed_vertex;
    occluder[3] = 0x3e800000u; // +1/4 instead of +3/4 at the right edge
    occluder[13] = 0x7e0c02f2u; // v6 = 1
    occluder[15] = 0x05060201u; // use v6 as depth
    Init(map, 0, reversed_pixel, occluder, map_size);
    constexpr auto second_vertex = vs + 512;
    std::array<std::uint8_t, 28> header{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const U size = sizeof(reversed_vertex) << 8;
    std::memcpy(header.data()+8, &size, sizeof(size));
    ARMGT_CHECK(map.WriteDirect(second_vertex, reversed_vertex.data(), sizeof(reversed_vertex)));
    ARMGT_CHECK(map.WriteDirect(second_vertex+sizeof(reversed_vertex), header.data(), header.size()));

    DirectMetalBackend backend;
    Start(backend, map);
    const auto producer = DepthCommands();
    auto consumer = BlendCommands(5);
    std::ranges::find(consumer, 0x48u)[1] = U(second_vertex >> 8);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    const auto cursor = map.RendererWriteSequence();
    for (;;) {
        backend.SubmitGfx(producer.data(), producer.size(), nullptr, 0);
        backend.SynchronizeGuestMemoryRange(zbase, bytes * 2);
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        if (map.WrittenSince(cursor, {zbase, bytes * 2})) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    ARMGT_CHECK(!map.WrittenSince(cursor, {color, bytes * 2}));
    ARMGT_CHECK(!map.WrittenSince(cursor, {cmask, 128}));
    ARMGT_CHECK(!map.WrittenSince(cursor, {fmask, kPs4PageSize}));
    std::array<std::uint8_t, 128> status{};
    ARMGT_CHECK(map.ReadNonFaulting(cmask, status.data(), status.size()));
    ARMGT_CHECK(std::ranges::count(status, 0) == status.size());
    std::array<U, width * height * 2> raw{};
    for (;;) {
        backend.SubmitGfx(consumer.data(), consumer.size(), nullptr, 0);
        const std::array dma{0xc0055000u, 0u, U(color), U(color >> 32), U(copy), U(copy >> 32), U(sizeof(raw))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(map.ReadNonFaulting(copy, raw.data(), sizeof(raw)));
        const auto written = raw.size() - std::ranges::count(raw, reverse_clear);
        if (written) {
            std::printf("Occlusion after compressed depth, shaded samples=%zu\n",written);
            ARMGT_CHECK(written == 2048);
            ARMGT_CHECK(std::ranges::count(raw, 0x18567b2eu) == written);
            break;
        }
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

} // namespace blend

namespace padded {
constexpr U pitch = 512, max_height = 512, max_pixels = pitch * max_height, max_bytes = max_pixels * 4;
constexpr auto dest = base + blend::map_size;
constexpr auto color = dest + max_bytes;
constexpr auto fmask = color + max_bytes * 2;
constexpr auto cmask = fmask + max_pixels;
constexpr auto copy = cmask + kPs4PageSize;
constexpr auto zbase = copy + max_bytes * 2;
constexpr auto stbase = zbase + max_bytes * 2;
constexpr auto htile = stbase + max_bytes;
constexpr auto map_size = htile + kPs4PageSize - base;

// color_rows: stored CB rows (default: the 128-aligned depth rows). GT7's
// 500x280 course map stores 320 color rows over a 384-row Depth2DThin128.
std::vector<U> Commands(U w, U h, bool z, U color_rows = 0) {
    auto packet = z ? blend::DepthCommands(true) : blend::BlendCommands(6, 1);
    const auto source = std::ranges::find(packet, 0x318u);
    const auto depth = std::ranges::find(packet, 0xa0102007u);
    ARMGT_CHECK(source != packet.end() && depth != packet.end());
    const U rows = (h + 127) & ~127u;
    const U crows = color_rows ? color_rows : rows;
    source[1] = U(color >> 8);
    source[2] = ((pitch / 8 - 1) << 20) | (pitch / 8 - 1);
    source[3] = source[11] = pitch * crows / 64 - 1;
    source[8] = U(cmask >> 8);
    source[9] = pitch * crows / 16384 - 1;
    source[10] = U(fmask >> 8);
    source[16] = w | (h << 16);
    depth[2] = depth[4] = U(zbase >> 8);
    depth[3] = depth[5] = U(stbase >> 8);
    depth[6] = ((rows / 8 - 1) << 11) | (pitch / 8 - 1);
    depth[7] = pitch * rows / 64 - 1;
    std::ranges::find(packet, 0x005u)[1] = U(htile >> 8);
    if (!z) {
        const auto dst = std::ranges::find(packet, 0x327u);
        ARMGT_CHECK(dst != packet.end());
        dst[1] = U(dest >> 8);
        dst[2] = pitch / 8 - 1;
        dst[3] = source[3];
        dst[16] = source[16];
    }
    return packet;
}

void CheckExtent(U w, U h, U color_rows = 0) {
    GuestMemoryMap map;
    Init(map, 0, blend::reversed_pixel, blend::reversed_vertex, map_size);
    for (bool z : {false, true}) {
        const auto decoded = MetalGraphicsPm4Decoder{}.Decode(Commands(w, h, z, color_rows));
        const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&decoded);
        ARMGT_CHECK(draws && draws->size() == (z ? 1 : 2));
        const auto& d = draws->front();
        std::string err;
        const auto pass = ResolveMetalGuestDepth(d.state.depth, err);
        const auto surface = ResolveMetalColorTarget(d.state.color);
        ARMGT_CHECK(pass && pass->surface && surface && surface->width == w && surface->height == h);
        ARMGT_CHECK(DirectEqaaBacking(map, d));
        const auto valid = [&](auto c, U width, U height) {
            return DirectEqaaExtent(c, d.state.color.info, width, height);
        };
        const auto x = pass->surface->width, y = pass->surface->height;
        ARMGT_CHECK(valid(*surface, x, y));
        ARMGT_CHECK(!valid(*surface, x + 128, y) && !valid(*surface, x - 128, y));
        ARMGT_CHECK(!valid(*surface, x, y + 128) && !valid(*surface, x, y - 128));
        ARMGT_CHECK(!valid(*surface, x - 1, y) && !valid(*surface, x, y - 1));
        ARMGT_CHECK(!DirectEqaaExtent(*surface, 0xe028, x, y));
        for (unsigned i = 0; i < 12; ++i) {
            auto bad = *surface;
            switch (i) {
            case 0: --bad.pitch; break;
            case 1: bad.guest_storage_pixels += pitch * 128; break;
            case 2: bad.guest_storage_pixels -= pitch * 64; break;
            case 3: bad.width = x + 1; break;
            case 4: bad.height = y + 1; break;
            case 5: bad.fragment_count = 1; break;
            case 6: bad.sample_count = 2; break;
            case 7: bad.tile_mode_index = 13; break;
            case 8: bad.width = x - 128; break;
            case 9: bad.height = y - 128; break;
            case 10: bad.width = 0xffffffffu; break;
            case 11: bad.height = 0xffffffffu; break;
            }
            ARMGT_CHECK(!valid(bad, x, y));
        }
        if (z) {
            auto bad = d;
            bad.state.depth.size += 16;
            bad.state.depth.slice = (x + 128) * y / 64 - 1;
            ARMGT_CHECK(!DirectEqaaBacking(map, bad));
            bad = d;
            bad.state.depth.z_read_base = bad.state.depth.z_write_base = U((cmask + 256) >> 8);
            ARMGT_CHECK(!DirectEqaaBacking(map, bad));
        }
    }
}

void Draw(U w, U h, U color_rows = 0) {
    GuestMemoryMap map;
    Init(map, 0, blend::reversed_pixel, blend::reversed_vertex, map_size);
    DirectMetalBackend backend;
    Start(backend, map);
    const U depth_count = pitch * ((h + 127) & ~127u);
    const U color_count = color_rows ? pitch * color_rows : depth_count;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    for (bool z : {true, false}) {
        const auto draw = Commands(w, h, z, color_rows);
        const auto address = z ? zbase : color;
        const U count = z ? depth_count : color_count;
        std::vector<U> data(2 * count);
        // A 512 by 512 two-sample plane exceeds the 21-bit DMA count by one byte.
        const U span = count * sizeof(U);
        const auto cursor = map.RendererWriteSequence();
        for (;;) {
            backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
            for (U part = 0; part < 2; ++part) {
                const auto src = address + part * span;
                const auto dst = copy + part * span;
                const std::array dma{0xc0055000u, 0u, U(src), U(src >> 32), U(dst), U(dst >> 32), span};
                backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            }
            backend.SynchronizeGuestMemory();
            if (backend.GetTelemetry().graphics_submissions_rejected) {
                std::fprintf(stderr, "Padded submission rejected %.62s\n", backend.LastError().c_str());
                ARMGT_CHECK(false);
            }
            ARMGT_CHECK(map.ReadNonFaulting(copy, data.data(), data.size() * sizeof(U)));
            const U empty = z ? 0u : blend::reverse_clear;
            const auto writes = data.size() - std::ranges::count(data, empty);
            if (writes) {
                const auto expected = z ? 0x3e800000u : 0x18567b2eu;
                std::printf("Padded %ux%u depth=%u writes=%zu expected=%u valid=%td\n", w, h, z, writes,
                            w * h * 3 / 8, std::ranges::count(data, expected));
                ARMGT_CHECK(writes == w * h * 3 / 8 &&
                            std::ranges::count(data, expected) == std::ptrdiff_t(writes));
                break;
            }
            ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
        if (z) {
            ARMGT_CHECK(!map.WrittenSince(cursor, {color, color_count * 8}));
            ARMGT_CHECK(!map.WrittenSince(cursor, {cmask, color_count / 128}));
            ARMGT_CHECK(!map.WrittenSince(cursor, {fmask, color_count}));
        }
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}
} // namespace padded

namespace sampled {
// Two triangles cover the attachment, all remaining vertices are
// degenerate. PARAM0 = (x, y, min(x,y), 1) in normalized coordinates.
constexpr U mov(U d, U s) { return 0x7e000200u | (d << 17) | s; }
constexpr U set(U d) { return (d << 17) | (5u << 9) | (d + 256); }
constexpr U eq(U i) { return 0x7d840080u | i; }
constexpr std::array gradient{
    0xbeeb03ffu, 0u, mov(4,255), 0xbf800000u, mov(5,242), mov(6,128),
    mov(1,260), mov(2,260), mov(7,128), mov(8,128), mov(9,128),
    eq(1), set(1), set(8), eq(2), set(1), set(8), set(2), set(9), set(7),
    eq(4), set(1), set(8), set(2), set(9), set(7), eq(5), set(2), set(9),
    0xf80008cfu, 0x05060201u, 0xf800020fu, 0x05070908u, 0xbf810000u,
};
constexpr auto Interpolate() {
    std::array<U,16> words{0xbeeb03ffu, 0u, 0xbefc030cu};
    for (U c=0; c<4; ++c)
        for (U op=0; op<2; ++op)
            words[3+2*c+op] = 0xc8000000u | ((4+c)<<18) | (op<<16) | (c<<8) | op;
    words[11] = (47u<<25) | (5u<<9) | 260u;
    words[12] = (47u<<25) | (1u<<17) | (7u<<9) | 262u;
    words[13] = 0xf8001c0fu;
    words[14] = 0x100u;
    words[15] = 0xbf810000u;
    return words;
}
constexpr auto interpolate = Interpolate();

std::vector<U> Packet(bool single) {
    auto packet = ReversedCommands(4);
    const auto reg = [&](U offset) {
        const auto cursor = std::ranges::find(packet, offset);
        ARMGT_CHECK(cursor != packet.end());
        return cursor;
    };
    reg(0x48)[3] = 0x32c0082;
    reg(0x08)[3] = 0x2c0001;
    reg(0x08)[4] = 0;
    reg(0x08e)[1] = single ? 15u : ~0u;
    reg(0x1b3)[1] = reg(0x1b3)[2] = 1;
    reg(0x200)[1] = 0x5005e0;
    reg(0x1e0)[1] = 0x25000504;
    reg(0x202)[2] = 0x10;
    reg(0xc0012d00)[1] = 216;
    std::vector<U> words{
        0xc0016900u, 0x292u, 3u, 0xc0016900u, 0x1b6u, 1u, 0xc0016900u, 0x191u, 0u};
    words.insert(words.end(), packet.begin(), packet.end());
    return words;
}

void Check(bool enabled) {
    GuestMemoryMap map;
    Init(map, 0, interpolate, gradient);
    const MetalShaderInputMemory memory(map);
    std::string error;
    const auto link = [&](const MetalGuestDraw& d, bool allow = true) {
        return BuildDirectLink(memory, d, gradient, interpolate, {.barycentrics=true, .allow_eqaa=allow}, error);
    };
    const auto result = MetalGraphicsPm4Decoder{}.Decode(Packet(false));
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&result);
    ARMGT_CHECK(draws && draws->size() == 2);
    const auto& d = draws->front();
    ARMGT_CHECK(!link(d, false));
    if (!enabled) {
        ARMGT_CHECK(!DirectEqaaBacking(map, d) && !link(d));
        return;
    }
    const auto pair = link(d);
    if (!pair) std::fprintf(stderr,"Sample link rejected %s\n", error.c_str());
    ARMGT_CHECK(pair && DirectEqaaBacking(map, d) && MatchesDirectLink(*pair, memory, d));
    ARMGT_CHECK(pair->raster_samples == 2 && pair->io.samples == 2 && pair->io.fused_interpolation_only);
    for (unsigned k=0; k<21; ++k) {
        auto bad = d;
        auto& s = bad.state;
        switch (k) {
        case 0: s.shaders.ps_input_ena = s.shaders.ps_input_addr = 2; break;
        case 1: s.shaders.ps_input_addr |= 0x2000; break;
        case 2: s.shaders.ps_inputs[0] = 0x400; break;
        case 3: s.shaders.aa_config ^= 1; break;
        case 4: s.shaders.depth_shader_control |= 0x40; break;
        case 5: s.color_target_mask = 0; break;
        case 6: s.shaders.blend_control[0] |= 1u<<30; break;
        case 7: s.color.view = 1; break;
        case 8: s.color.attrib ^= 1u<<15; break;
        case 9: bad.count -= 1; break;
        case 10: bad.indices.emplace(); break;
        case 11: s.instances = 2; break;
        case 12: s.primitive = 6; break;
        case 13: s.depth.control |= 2; break;
        case 14: s.depth.z_info = 0xa0102007; break;
        case 15: bad.indirect_args_address = vs; break;
        case 16: s.scissor.mode_control_written = false; break;
        case 17: bad.first_instance = 1; break;
        case 18: s.scissor.mode_control = 2; break;
        case 19: s.primitive_restart = true; break;
        case 20: s.index_offset = ~0u; break;
        }
        ARMGT_CHECK(!DirectEqaaBacking(map, bad) && !link(bad) && !MatchesDirectLink(*pair, memory, bad));
        if (k==9 || k==16 || k==18 || k==20) ARMGT_CHECK(DirectPassDemand(d) != DirectPassDemand(bad));
    }
    auto raw = interpolate;
    raw[11] &= ~4u; // Read raw barycentric v0 in the FP16 pack.
    ARMGT_CHECK(!CompileMetalDirectFragment(raw, d.state, error,
               {&memory, std::make_shared<const DirectLink>(*pair)}));
    auto native = CompileMetalDirectVertex(gradient, d.state, memory, *pair, error, interpolate);
    if (!native) std::fprintf(stderr,"Sample VS rejected %s\n", error.c_str());
    auto f = CompileMetalDirectFragment(interpolate, d.state, error, {&memory, std::make_shared<const DirectLink>(*pair)});
    if (!f) std::fprintf(stderr,"Sample PS rejected %s\n", error.c_str());
    ARMGT_CHECK(native && f && std::get<MetalDirectAir>(f->code).ir.find("air.sample\"") != std::string::npos);
    MetalRasterColorLayout colors{};
    colors[0] = {MTLPixelFormatRGBA8Unorm, {0x25000504, 0x9028, 15}};
    const auto key = [&](MTLPixelFormat z = MTLPixelFormatInvalid, bool stencil = false) {
        return DirectPipelineKey::Make({}, *f, colors, z, stencil, true, &*native);
    };
    ARMGT_CHECK(key() && !key(MTLPixelFormatDepth32Float) && !key(MTLPixelFormatInvalid,true));
    colors[0].state.blend |= 1u<<30;
    ARMGT_CHECK(!key());
    colors[0].state.blend &= ~(1u<<30);
    auto stale = *pair;
    stale.io.fused_interpolation_only = false;
    f->link = std::make_shared<const DirectLink>(stale);
    ARMGT_CHECK(!key() && !MatchesDirectLink(stale, memory, d));
    stale = *pair;
    stale.io.samples = 1;
    f->link = std::make_shared<const DirectLink>(stale);
    ARMGT_CHECK(!key() && !MatchesDirectLink(stale, memory, d));
    stale = *pair;
    stale.raster_samples = 1;
    f->link = std::make_shared<const DirectLink>(stale);
    ARMGT_CHECK(!key() && !MatchesDirectLink(stale, memory, d));
}

void Draw(bool single) {
    GuestMemoryMap map;
    Init(map, 0, interpolate, gradient);
    DirectMetalBackend backend;
    Start(backend, map);
    const auto commands = Packet(single);
    const auto read = [&](auto address, auto& output) {
        const std::array dma{0xc0055000u,0u,U(address),U(address>>32),U(copy),U(copy>>32),U(sizeof(output))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        if (backend.GetTelemetry().graphics_submissions_rejected)
            std::fprintf(stderr, "Rejected sample draw %s\n", backend.LastError().c_str());
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(map.ReadNonFaulting(copy, output.data(), sizeof(output)));
    };
    Pixels resolved{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    for (;;) {
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        read(dest, resolved);
        if (std::ranges::count(resolved, clear) != resolved.size()) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    std::array<U,2*width*height> raw{};
    read(color, raw);
    unsigned different = 0;
    for (std::size_t n=0; n<resolved.size(); ++n) {
        const U a = raw[n], b = raw[n+resolved.size()];
        different += a != b;
        for (auto v : {a,b}) {
            ARMGT_CHECK((v & 255) == 255);
            ARMGT_CHECK(((v>>8)&255) == std::min((v>>16)&255, v>>24));
        }
        for (unsigned k=0; k<32; k+=8) {
            const int sum = int((a>>k)&255u) + int((b>>k)&255u);
            ARMGT_CHECK(std::abs(2*int((resolved[n]>>k)&255u) - sum) <= 1);
        }
    }
    std::printf("sample=%u different=%u resolved=%zu\n", single, different, resolved.size());
    ARMGT_CHECK(different == resolved.size());
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}

// Stencil-only alpha-blended sample-rate overlays on 128x128 EQAA:
// prim=4 count=9 (course-map car arrows) and prim=2 count=6 (map lines).
std::vector<U> OverlayPacket(bool lines) {
    auto words = Packet(true);
    const auto reg = [&](U offset) {
        const auto cursor = std::ranges::find(words, offset);
        ARMGT_CHECK(cursor != words.end());
        return cursor;
    };
    // Rebind color/dest/cmask/fmask to blend::'s 128x128 EQAA layout so it
    // matches the 128x128 2-sample stencil macrotile.
    const auto source = std::ranges::find(words, 0x318u);
    const auto resolved = std::ranges::find(words, 0x327u);
    ARMGT_CHECK(source != words.end() && resolved != words.end());
    source[1] = U(blend::color >> 8);
    source[8] = U(blend::cmask >> 8);
    source[10] = U(blend::fmask >> 8);
    source[12] = blend::reverse_clear;
    resolved[1] = U(blend::dest >> 8);
    source[3] = source[11] = resolved[3] = width * blend::height / 64 - 1;
    source[16] = resolved[16] = width | (blend::height << 16);
    reg(0x1e0)[1] = 0x65000504u;
    reg(0x200)[1] = lines ? 0x2002e5u : 0x7007e5u;
    if (lines) {
        const auto prim = std::ranges::find(words, 0xc0017900u);
        ARMGT_CHECK(prim != words.end() && prim[1] == 0x242u);
        prim[2] = 2u;
    }
    reg(0xc0012d00u)[1] = lines ? 6u : 9u;
    // Z disabled (Z_ENABLE=0, stale z_read_base/z_write_base left from prior pass),
    // 2-sample stencil active at blend::stbase.
    // Front/back stencil: pass=Replace (0x3) with ref=0 for lines (Equal 0) and ref=1 for arrows (Always).
    const U stencil_ops = lines ? 0x0u : 0x00030003u;
    const U ref = lines ? 0x00ff0000u : 0x00ffff01u;
    words.insert(words.begin(), {
        0xc0086900u, 0x010u, 0xa0102007u, 0x20102001u, U(blend::zbase >> 8), U(blend::stbase >> 8),
        U(blend::zbase >> 8), U(blend::stbase >> 8), 0x780fu, 0xffu,
        0xc0016900u, 0x005u, U(blend::htile >> 8),
        0xc0016900u, 0x2afu, 8u,
        0xc0036900u, 0x10bu, stencil_ops, ref, ref});
    return words;
}

void CheckOverlay() {
    GuestMemoryMap map;
    Init(map, 0, interpolate, gradient, blend::map_size);
    const MetalShaderInputMemory memory(map);
    std::string error;
    for (bool lines : {false, true}) {
        const auto result = MetalGraphicsPm4Decoder{}.Decode(OverlayPacket(lines));
        const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&result);
        ARMGT_CHECK(draws && draws->size() == 2);
        const auto& d = draws->front();
        const auto pair = BuildDirectLink(memory, d, gradient, interpolate,
                                          {.barycentrics=true, .allow_eqaa=true}, error);
        if (!pair) std::fprintf(stderr, "Overlay link(%u) rejected: %s\n", unsigned(lines), error.c_str());
        ARMGT_CHECK(pair && DirectEqaaBacking(map, d) && MatchesDirectLink(*pair, memory, d));
        ARMGT_CHECK(pair->raster_samples == 2 && pair->io.samples == 2);
        auto native = CompileMetalDirectVertex(gradient, d.state, memory, *pair, error, interpolate);
        auto f = CompileMetalDirectFragment(interpolate, d.state, error,
                                            {&memory, std::make_shared<const DirectLink>(*pair)});
        ARMGT_CHECK(native && f && f->info && f->info->abgr_source_alpha);
        MetalRasterColorLayout colors{};
        colors[0] = {MTLPixelFormatRGBA8Unorm, {0x65000504u, 0x9028, 15}};
        const auto topo = lines ? MTLPrimitiveTopologyClassLine : MTLPrimitiveTopologyClassTriangle;
        ARMGT_CHECK(DirectPipelineKey::Make({}, *f, colors, MTLPixelFormatInvalid, true, true, &*native, topo));
        ARMGT_CHECK(!DirectPipelineKey::Make({}, *f, colors, MTLPixelFormatDepth32Float, true, true, &*native, topo));
        // Negative: bad count, Z enabled, or missing stencil read base must reject.
        auto bad = d;
        bad.count = lines ? 5u : 8u;
        ARMGT_CHECK(!DirectEqaaBacking(map, bad));
        bad = d;
        bad.state.depth.control |= 2u;
        ARMGT_CHECK(!DirectEqaaBacking(map, bad));
        bad = d;
        bad.state.depth.stencil_read_base = 0;
        ARMGT_CHECK(!DirectEqaaBacking(map, bad));
    }
    std::puts("Overlay sample-rate EQAA arrow and line checks passed");
}

void DrawOverlay(bool lines) {
    GuestMemoryMap map;
    Init(map, 0, interpolate, gradient, blend::map_size);
    DirectMetalBackend backend;
    Start(backend, map);
    const auto commands = OverlayPacket(lines);
    const auto read = [&](auto address, auto& output) {
        const std::array dma{0xc0055000u,0u,U(address),U(address>>32),U(blend::copy),U(blend::copy>>32),U(sizeof(output))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        if (backend.GetTelemetry().graphics_submissions_rejected)
            std::fprintf(stderr, "Rejected overlay(%u) draw %s\n", unsigned(lines), backend.LastError().c_str());
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(map.ReadNonFaulting(blend::copy, output.data(), sizeof(output)));
    };
    blend::Pixels resolved{};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
    for (;;) {
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        read(blend::dest, resolved);
        if (std::ranges::count(resolved, blend::reverse_clear) != resolved.size()) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
    const auto changed = resolved.size() - std::ranges::count(resolved, blend::reverse_clear);
    std::printf("overlay lines=%u changed=%zu resolved=%zu\n", unsigned(lines), changed, resolved.size());
    ARMGT_CHECK(changed > 0);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    backend.Shutdown();
}
} // namespace sampled


} // namespace

int main(int argc, char** argv) {
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX", "1", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_EQAA", "1", 1));
    const bool defer = argc == 2 && std::strcmp(argv[1], "--deferred-resolve") == 0;
    const bool padded_test = argc == 2 && std::strcmp(argv[1], "--eqaa-pad") == 0;
    const bool sample = argc == 2 && std::strcmp(argv[1], "--eqaa-sample") == 0;
    const bool test_z = argc == 2 && std::strcmp(argv[1], "--eqaa-z") == 0;
    const bool test_blend = argc == 2 && std::strcmp(argv[1], "--eqaa-blend") == 0;
    const bool cpu = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
    ARMGT_CHECK(argc == 1 || sample || defer || padded_test || test_z || test_blend || cpu);
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_EQAA_BLEND", (padded_test || test_z || test_blend || sample || cpu) ? "1" : "0", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_DEFER_EMPTY_RESOLVE", defer ? "1" : "0", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_EQAA_DEPTH", (padded_test || test_z || cpu) ? "1" : "0", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_RASTER_DEPTH", (padded_test || test_z || cpu) ? "1" : "0", 1));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_EQAA_SAMPLE", (sample || cpu) ? "1" : "0", 1));
    @autoreleasepool {
        if (sample || cpu) sampled::Check(true);
        if (cpu) sampled::CheckOverlay();
        if (sample) {
            if (!MetalDirectAvailable()) return 77;
            sampled::Draw(false);
            sampled::Draw(true);
            sampled::CheckOverlay();
            sampled::DrawOverlay(false);
            sampled::DrawOverlay(true);
            return 0;
        }
        if (argc == 1) sampled::Check(false);
        if (padded_test || cpu) {
            padded::CheckExtent(400, 220);
            padded::CheckExtent(400, 240);
            padded::CheckExtent(500, 480);
            padded::CheckExtent(500, 280, 320);
        }
        if (padded_test || test_z || cpu) blend::CheckDisabledColor();
        if (padded_test || test_z || test_blend || cpu) {
            CheckKeys();
            for (auto topology : {4u, 5u, 6u}) blend::CheckReversedBlend(topology);
            blend::CheckReversedBlend(6, 1);
            std::puts("Guard and key checks passed for all three reversed draw shapes");
            if (cpu) return 0;
        }
        if (!MetalDirectAvailable()) return 77;
        if (padded_test) {
            padded::Draw(400, 220);
            padded::Draw(400, 240);
            padded::Draw(500, 480);
            padded::Draw(500, 280, 320);
            return 0;
        }
        if (test_z) {
            blend::RenderDisabledColor();
            blend::CheckCompressedDependency();
            return 0;
        }
        if (test_blend) {
            for (auto topology : {4u, 5u, 6u}) blend::RenderReversedBlend(topology);
            blend::RenderReversedBlend(6, 1);
            Render(4);
            Render(6);
            return 0;
        }
        if (defer) {
            CheckEmptyResolveGuard();
            ReversedClear(0, 5);
            CheckEmptyResolve(true);
            CheckEmptyResolve(false);
            ReversedClear(0);
            Render(4);
            Render(6);
            Reject(0x01);
            Reject(0, true);
            return 0;
        }
        CheckKeys();
        CheckDeferredClear();
        CheckDeferredClear(true);
        for (auto primitive : {2u, 4u, 5u, 6u}) ReversedClear(0, primitive);
        ReversedClear(0x01, 5);
        ReversedClear(0xff, 5);
        ReversedClear(0);
        ReversedClear(0xff);
        ReversedClear(0x01);
        Render(4);
        Render(6);
        Reject(0xff);
        Reject(0x01);
        Reject(0, true);
    }
}
