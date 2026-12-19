#import <Metal/Metal.h>

#include "armgt/direct/compiler.hpp"
#include "../direct/tests/triangle_fixture.hpp"
#include "../metal-backend/src/metal_direct_link.h"
#include "../metal-backend/src/metal_direct_image_snapshot.h"
#include "../metal-backend/src/metal_direct_mip.h"
#include "../metal-backend/src/metal_direct_readonly_depth.h"
#include "../metal-backend/src/metal_direct_volume.h"
#include "../metal-backend/src/metal_direct_color.h"
#include "../metal-backend/src/metal_direct.h"
#include "../metal-backend/src/metal_direct_triangle.h"
#include "../metal-backend/src/metal_raster_shader.h"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/shadgt_metal_graphics.hpp"
#include "metal_direct_cube_fixture.h"
#include "metal_direct_cube_filter_fixture.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {
using namespace armgt;
using Stage = MetalGuestGraphicsStage;
using Word = std::uint32_t;
constexpr Word kExtent = 32;
constexpr std::uint64_t kGuestBase = 0x7201000000ull;
constexpr auto kFragmentAddress = kGuestBase + 0x100;
constexpr auto kIndexAddress = kGuestBase + 0x200;
constexpr auto kSeedAddress = kGuestBase + 0x300;
constexpr auto kDataAddress = kGuestBase + 0x500;
constexpr auto kOtherAddress = kGuestBase + 0x600;
constexpr auto kScanoutAddress = kGuestBase + 0x1000;
constexpr auto kSecondAddress = kGuestBase + 0x2000;
constexpr auto kReadback = kGuestBase + 0x3000;
constexpr auto kImage = kGuestBase + kPs4PageSize;
constexpr auto kOtherImage = kImage + kPs4PageSize;
constexpr Word kViewBytes = 192u << 10;
constexpr auto kViewStart = kGuestBase + 3 * kPs4PageSize;
using Pixels = std::array<Word, kExtent * kExtent>;

// Keep the same authored geometry and pixel values as test_arm64_gcn_metal_raster.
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
void WriteGuestGcn(armgt::GuestMemoryMap& memory, std::uint64_t address,
                   std::span<const std::uint32_t> code) {
    std::array<std::uint8_t, 28> orb{'O', 'r', 'b', 'S', 'h', 'd', 'r', 1};
    const auto packed_length = static_cast<std::uint32_t>(code.size_bytes()) << 8;
    std::memcpy(orb.data() + 8, &packed_length, sizeof(packed_length));
    ARMGT_CHECK(memory.WriteDirect(address, code.data(), code.size_bytes()));
    ARMGT_CHECK(memory.WriteDirect(address + code.size_bytes(), orb.data(), orb.size()));
}


void InitializeGuest(GuestMemoryMap& memory, bool views = false, std::size_t extra = 0) {
    char path[] = "/tmp/armgt_direct_XXXXXX";
    const int fd = ::mkstemp(path);
    const auto bytes = 3 * kPs4PageSize + (views ? 2 * kViewBytes : 0) + extra;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, bytes));
    ARMGT_CHECK(memory.MapRegion(0, kGuestBase, bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    auto seed = std::to_array(kFragmentGcn);
    seed[3] = 0x3f800000u; // Seed with red = 1.0 instead of 0.25.
    WriteGuestGcn(memory, kGuestBase, kVertexGcn);
    WriteGuestGcn(memory, kSeedAddress, seed);
    WriteGuestGcn(memory, kFragmentAddress, kFragmentGcn);
    constexpr std::array<std::uint16_t, 9> indices{0, 1, 2, 0, 1, 2, 0, 1, 2};
    ARMGT_CHECK(memory.WriteDirect(kIndexAddress, indices.data(), sizeof(indices)));
}

enum class Input { Literal, User, Pointer, Buffer, TwoTargets, Load, Sample, LargeBuffer };
constexpr Input kInputs[]{Input::User, Input::Pointer, Input::Buffer, Input::TwoTargets, Input::Load, Input::Sample};

bool IsImage(Input input) { return input == Input::Load || input == Input::Sample; }

std::uint64_t DataAddress(Input input, bool other = false) {
    if (input == Input::LargeBuffer) return kViewStart + (other ? kViewBytes : 0);
    return other ? kOtherAddress : kDataAddress;
}

void WriteImage(GuestMemoryMap& memory, std::uint64_t address, Word red) {
    std::array<Word, 64 * 64> pixels{};
    static_assert(sizeof(pixels) == kPs4PageSize);
    pixels.fill(0xffbf0000u | red);
    ARMGT_CHECK(memory.WriteDirect(address, pixels.data(), sizeof(pixels)));
}

void UseLiveInput(GuestMemoryMap& memory, Input input) {
    if (input == Input::Literal) return;
    std::vector<Word> words{0xbeeb03ff, 0x00000000};
    if (IsImage(input)) {
        // Fetch texel (0,0) or sample normalized coordinates (0,0), using
        // the T# in s[0:7] and (for sampling only) the S# in s[8:11].
        const bool sample = input == Input::Sample;
        words.insert(words.end(), {
            0x7e000280, 0x7e020280,
            0xf0000f00u | (sample ? 32u << 18 : 0u),
            0x00000400u | (sample ? 2u << 21 : 0u),
            0xbf8c0000, 0xf800180f, 0x07060504, 0xbf810000,
        });
        WriteGuestGcn(memory, kFragmentAddress, words);
        WriteImage(memory, kImage, 64);
        WriteImage(memory, kOtherImage, 128);
        return;
    }
    if (input == Input::User || input == Input::TwoTargets) {
        words.push_back(0x7e000200); // v_mov_b32 v0, s0
    } else if (input == Input::Pointer) {
        words.insert(words.end(), {0xc0010100, 0xbf8c0000, 0x7e000202}); // load s2 from s[0:1], wait, v0=s2
    } else {
        words.insert(words.end(), {0xe0300000, 0x80000000, 0xbf8c0000}); // buffer_load_dword v0, s[0:3]
    }
    words.insert(words.end(), kFragmentGcn + 4, std::end(kFragmentGcn));
    if (input == Input::TwoTargets) {
        // Keep R and G on target 1. Write the same red value to G there.
        words[words.size() - 3] = 0xf800000fu;
        words.insert(words.end() - 1, {0xf8001813u, 0x00000002u});
    }
    WriteGuestGcn(memory, kFragmentAddress, words);
    const Word quarter = 0x3e800000, half = 0x3f000000;
    ARMGT_CHECK(memory.WriteDirect(DataAddress(input), &quarter, sizeof(quarter)));
    ARMGT_CHECK(memory.WriteDirect(DataAddress(input, true), &half, sizeof(half)));
}

// Initialize RT0 with an ordinary three-index draw. A separate, deferrable
// draw uses the same target and a second pixel shader with distinct output.
auto Commands(Word blend = 0, Input input = Input::Literal, bool other = false) {
    const bool dual = input == Input::TwoTargets;
    const bool user = input == Input::User || dual;
    const Word users = input == Input::Literal ? 0 : user ? 1 : input == Input::Pointer ? 2 : 4;
    const auto base = DataAddress(input, other);
    const Word s0 = user ? (other ? 0x3f000000u : 0x3e800000u) : Word(base);
    std::vector<Word> commands{
        0xc0047600u, 0x48u, Word(kGuestBase >> 8), Word(kGuestBase >> 40), 0u, 0u,
        0xc0047600u, 0x08u, Word(kSeedAddress >> 8), Word(kSeedAddress >> 40), 0u, 0u,
        0xc0017900u, 0x242u, 4u,
        0xc0016900u, 0x1c5u, 9u,
        0xc0026900u, 0x08eu, 15u, 15u,
        0xc0016900u, 0x200u, 0u,
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc0016900u, 0x1e0u, 0u,
        0xc0066900u, 0x318u, Word(kScanoutAddress >> 8), 3u, 15u, 0u, 0x828u, 8u,
        0xc0012600u, Word(kIndexAddress), Word(kIndexAddress >> 32),
        0xc0033500u, 3u, 0u, 3u, 0u,
        0xc0087600u, 0x08u, Word(kFragmentAddress >> 8), Word(kFragmentAddress >> 40), 0u, 2u * users,
        s0, Word(base >> 32), input == Input::LargeBuffer ? kViewBytes : 4u, 0u,
        0xc0016900u, 0x1c5u, dual ? 0x99u : 9u,
        0xc0026900u, 0x08eu, dual ? 0x3fu : 15u, dual ? 0x3fu : 15u,
        0xc0066900u, 0x327u, dual ? Word(kSecondAddress >> 8) : 0u, 3u, 15u, 0u, 0x828u, 8u,
        0xc0016900u, 0x1e0u, blend,
        0xc0033500u, 9u, 0u, 9u, 0u,
    };
    // The legacy fixture intentionally left RSRC1 at its reset value. A
    // vertex shader writing v5 must explicitly allocate at least six VGPRs.
    if (std::getenv("ARMGT_DIRECT_VERTEX")) commands[4] = 1u;
    if (IsImage(input)) {
        auto start = std::ranges::find(commands, 0xc0087600u);
        ARMGT_CHECK(start != commands.end());
        *start = 0xc0107600u;
        start[4] = 0x41; // eight VGPRs, sixteen SGPRs
        start[5] = 2 * (input == Input::Sample ? 12 : 8);
        start[6] = Word((other ? kOtherImage : kImage) >> 8);
        start[7] = 10u << 20;
        start[8] = 63u | (63u << 14);
        start[9] = 0x90800facu;
        commands.insert(start + 10, {0u, 0u, 0u, 0u, 0x3092u, 0xfff000u, 0u, 0u});
    }
    if (dual) {
        // Both target addresses must contain valid pixels before a draw
        // is eligible for the background compiler.
        const auto where = std::ranges::find(commands, 0xc0087600u);
        ARMGT_CHECK(where != commands.end());
        commands.insert(where, {
            0xc0016900u, 0x318u, Word(kSecondAddress >> 8),
            0xc0033500u, 3u, 0u, 3u, 0u,
            0xc0016900u, 0x318u, Word(kScanoutAddress >> 8),
        });
    }
    return commands;
}

constexpr auto kTriangleVs = kGuestBase + 0x400;
constexpr auto kFetch = kGuestBase + 0x500;
constexpr auto kVertexTable = kGuestBase + 0x600;
constexpr auto kSelectors = kGuestBase + 0x704;
constexpr auto kOtherSelectors = kGuestBase + 0x804;
constexpr auto kTriangleIndex = kGuestBase + 0x900;
constexpr auto kOtherIndex = kGuestBase + 0xa00;

void WriteSelectorTable(GuestMemoryMap& memory, std::uint64_t base, Word records = 3, bool single = false) {
    const std::array words{Word(base), Word(base >> 32) | (32u << 16), records,
                           single ? direct::triangle::SingleUS8 : direct::triangle::IdentityUS8x4};
    ARMGT_CHECK(memory.WriteDirect(kVertexTable, words.data(), sizeof(words)));
}

void InitializeTriangle(GuestMemoryMap& memory, bool single = false) {
    InitializeGuest(memory);
    using namespace direct::tests;
    // First V# at s[2:3] + 0. Fetch either R8 into v4 or RGB into v4:v6.
    auto fetch = single ? ByteFetchWords() : FetchWords();
    fetch.front() &= ~255u;
    ARMGT_CHECK(memory.WriteDirect(kFetch, fetch.data(), fetch.size() * sizeof(Word)));
    auto vertex = single ? ByteVertexWords() : VertexWords();
    // v10, v11 and v13 already hold the selector bytes. The position
    // instructions touch only v0:v5 and use the same geometry as the seed.
    vertex.insert(vertex.end() - 5, kVertexGcn + 2, std::end(kVertexGcn) - 1);
    WriteGuestGcn(memory, kTriangleVs, vertex);

    // PS returns (X of corner 0, Y of corner 1, Z of corner 2, 255).
    // X and Y are integral endpoint IDs, Z is already normalized by the VS.
    Words pixel{0xbeeb03ffu, 0u};
    for (Word i = 0; i < 2; ++i) {
        Id(pixel, 0, 2 + i);
        const Word dst = 24 + i;
        pixel.insert(pixel.end(), {Cv(5, dst, 17 + i),
            (8u << 25) | (dst << 17) | (dst << 9) | 255u, 0x3b808081u});
    }
    pixel.insert(pixel.end(), {Move(20, 1, 0, 2), Move(21, 1, 0, 0), Move(22, 1, 0, 1),
        Add(26, 20, 22), 0x7e3602f2u, 0xf800180fu, 0x1b1a1918u, 0xbf810000u});
    // The R8 case returns the three X values with interpolated alpha.
    if (single) pixel = BytePixelWords();
    WriteGuestGcn(memory, kFragmentAddress, pixel);
    WriteSelectorTable(memory, kSelectors, 3, single);
    std::array<Word, 24> rows{};
    rows[0] = 0x00332211u;
    rows[8] = 0x00665544u;
    rows[16] = 0x00998877u;
    ARMGT_CHECK(memory.WriteDirect(kSelectors, rows.data(), sizeof(rows)));
    for (auto& v : rows) v ^= 0x00ffffffu;
    ARMGT_CHECK(memory.WriteDirect(kOtherSelectors, rows.data(), sizeof(rows)));
    const std::array<std::uint16_t, 10> indices{65535, 0, 1, 2, 0, 1, 2, 0, 1, 2};
    const std::array<std::uint16_t, 10> rotated{65535, 2, 0, 1, 2, 0, 1, 2, 0, 1};
    ARMGT_CHECK(memory.WriteDirect(kTriangleIndex, indices.data(), sizeof(indices)));
    ARMGT_CHECK(memory.WriteDirect(kOtherIndex, rotated.data(), sizeof(rotated)));
}

std::vector<Word> TriangleCommands(std::uint64_t index = kTriangleIndex) {
    auto cmd = Commands();
    ARMGT_CHECK(cmd.size() >= 5 && cmd[cmd.size() - 5] == 0xc0033500u);
    cmd.resize(cmd.size() - 5);
    // The PM4 decoder carries register state between submissions. Restore
    // the seed's interpolation state before its ordinary draw each time.
    cmd.insert(cmd.begin(), {
        0xc0026900u, 0x191u, 0u, 0u,
        0xc0026900u, 0x1b3u, 0u, 0u,
        0xc0016900u, 0x1b6u, 0u,
    });
    cmd.insert(cmd.end(), {
        0xc0087600u, 0x48u, Word(kTriangleVs >> 8), Word(kTriangleVs >> 40), 0x43u, 8u,
        Word(kFetch), Word(kFetch >> 32), Word(kVertexTable), Word(kVertexTable >> 32),
        0xc0027600u, 0x0au, 0x46u, 0u,
        0xc0026900u, 0x191u, 3u, 5u,
        0xc0026900u, 0x1b3u, 2u, 2u,
        0xc0016900u, 0x1b6u, 2u,
        0xc0012600u, Word(index), Word(index >> 32),
        0xc0033500u, 10u, 1u, 9u, 0u, // Skip the invalid sentinel at index 0.
    });
    return cmd;
}

void CheckTrianglePreparation() {
    GuestMemoryMap memory;
    InitializeTriangle(memory);
    const MetalShaderInputMemory reader{memory, [&](std::uint64_t address, std::span<std::byte> dst) {
        bool gpu = false;
        return memory.ReadSubresource(address, dst.data(), dst.size(), &gpu) && !gpu;
    }};
    const auto message = MetalGraphicsPm4Decoder{}.Decode(TriangleCommands());
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&message);
    ARMGT_CHECK(draws && draws->size() == 2 && draws->back().indices &&
                draws->back().indices->first_index == 1);
    const auto& draw = draws->back();
    auto vertex_only = draw;
    vertex_only.state.programs[static_cast<std::size_t>(Stage::Ps)] = {};
    std::string error;
    const auto profile = CompileMetalRasterPrograms(reader, vertex_only, error);
    if (!profile) std::fprintf(stderr, "Triangle VS rejected, %s\n", error.c_str());
    ARMGT_CHECK(profile && profile->vertex.srt && !profile->fragment);
    const auto& vs = profile->vertex;
    const auto ps = ReadMetalGuestShader(reader, kFragmentAddress);
    ARMGT_CHECK(ps);
    ARMGT_CHECK(!metal::BuildDirectLink(reader, draw, vs.program.gcn.Get(), ps->code,
                                         {true, false, true, false}, error));
    const auto link = metal::BuildDirectLink(reader, draw, vs.program.gcn.Get(), ps->code,
                                            {true, true, true, false}, error);
    if (!link) std::fprintf(stderr, "Triangle link rejected, %s\n", error.c_str());
    ARMGT_CHECK(link && link->io.triplet && link->io.triplet->table_dword == 0);
    auto unsupported = draw;
    unsupported.first_instance = 1;
    ARMGT_CHECK(!metal::MatchesDirectLink(*link, reader, unsupported));
    unsupported = draw;
    unsupported.state.shaders.ps_inputs[0] = 4;
    ARMGT_CHECK(!metal::MatchesDirectLink(*link, reader, unsupported));
    const auto emitted = CompileMetalDirectFragment(ps->code, draw.state, error,
        {&reader, std::make_shared<const metal::DirectLink>(*link)});
    ARMGT_CHECK(emitted && emitted->Valid() && emitted->info && emitted->info->triplet == link->io.triplet);
    const auto stages = PrepareMetalGuestRasterPrograms({vs.program.spirv, {}, true, true}, error);
    const bool valid = stages && metal::VerifyDirectVertex(*link, stages->vertex.shader, error);
    if (!valid) std::fprintf(stderr, "Triangle vertex interface rejected, %s\n", error.c_str());
    ARMGT_CHECK(valid);
    const auto inputs = PrepareMetalShaderStageInputs(reader, draw.state.Program(Stage::Vs), vs,
        draw.state.viewport, stages->vertex.resources, error);
    ARMGT_CHECK(inputs);
    std::array<std::byte, 128> slab{};
    const auto capture = [&] {
        metal::DirectBufferBudget budget{};
        return metal::CaptureDirectTriangle(reader, draw, *link->io.triplet, vs,
            stages->vertex.resources, sizeof(direct::triangle::Params), budget,
            [](auto) { return true; },
            [&](std::size_t n) { return std::span{slab}.first(16 + n); });
    };
    const auto prepared = capture();
    ARMGT_CHECK(prepared && prepared->Matches(*inputs) && prepared->Prepare(4, 96, 100));
    ARMGT_CHECK(metal::MatchesDirectLink(*link, reader, draw));
    WriteSelectorTable(memory, kOtherSelectors);
    const auto moved = capture();
    ARMGT_CHECK(moved && !moved->Matches(*inputs));
    WriteSelectorTable(memory, kSelectors, 2);
    const auto short_view = capture();
    ARMGT_CHECK(short_view && !short_view->Prepare(0, 64, 64));
    const Word wrong_fetch = 0;
    ARMGT_CHECK(memory.WriteDirect(kFetch, &wrong_fetch, sizeof(wrong_fetch)));
    ARMGT_CHECK(!metal::MatchesDirectLink(*link, reader, draw));
    std::printf("[PASS] Direct triangle fetch, VS and index guards\n");
}

MetalMslSource Translate(std::span<const Word> words, const MetalGraphicsState& state) {
    const auto& ps = state.Program(Stage::Ps);
    ARMGT_CHECK(ps.Address() == kFragmentAddress && state.primitive == 4 && !state.stage_enable);
    ARMGT_CHECK(state.color.info == 0x828 && state.color_export == 9 && state.color_target_mask == 15);
    direct::FragmentState input{};
    input.vgprs = 4 * (1 + (ps.Resources1() & 63));
    input.sgprs = std::min(104u, 8 * (1 + ((ps.Resources1() >> 6) & 15)));
    input.user_sgprs = (ps.Resources2() >> 1) & 31;
    auto& io = input.io;
    io.input_ena = state.shaders.ps_input_ena;
    io.input_addr = state.shaders.ps_input_addr;
    io.num_interp = state.shaders.num_interp;
    io.baryc = state.shaders.barycentric_control;
    io.input_cntl = state.shaders.ps_inputs;
    io.spi_color_format = state.color_export;
    io.target_mask = state.color_target_mask;
    io.shader_mask = state.shaders.color_shader_mask;
    io.z_export_format = state.shaders.z_export_format;
    io.targets[0] = direct::IoTarget::Float;
    auto result = direct::CompileFragment(words, input);
    if (!result) std::fprintf(stderr, "Direct rejection %u at %u, %s\n",
        unsigned(result.failure), result.error_pc, result.reason.c_str());
    ARMGT_CHECK(result && result.outputs == 1 && result.bindings.empty() && !result.uses_parameters);
    ARMGT_CHECK(!result.may_discard && result.msl.find(direct::kFragmentEntry) != std::string::npos);
    return {std::move(result.msl), std::string(direct::kFragmentEntry)};
}

void CheckPreparation() {
    GuestMemoryMap memory;
    InitializeGuest(memory);
    MetalGraphicsPm4Decoder decoder;
    const auto message = decoder.Decode(Commands());
    const auto* draws = std::get_if<std::vector<MetalGuestDraw>>(&message);
    ARMGT_CHECK(draws && draws->size() == 2 && draws->front().count == 3 && draws->back().count == 9);
    const auto shader = ReadMetalGuestShader(memory, kFragmentAddress);
    ARMGT_CHECK(shader && std::ranges::equal(shader->code, kFragmentGcn));
    const auto msl = Translate(shader->code, draws->back().state);
    auto state = draws->back().state;
    std::string error;
    const auto air = CompileMetalDirectFragment(shader->code, state, error);
    ARMGT_CHECK(air && air->Valid() && std::holds_alternative<MetalDirectAir>(air->code));
    auto enabled = state;
    enabled.color_target_mask = 0xffffffffu;
    const auto single = CompileMetalDirectFragment(shader->code, enabled, error);
    ARMGT_CHECK(single && single->Outputs() == 1);
    enabled.shaders.color_shader_mask |= 0x10;
    ARMGT_CHECK(!CompileMetalDirectFragment(shader->code, enabled, error));
    state.shaders.z_export_format = 1;
    ARMGT_CHECK(!CompileMetalDirectFragment(shader->code, state, error));
    state.shaders.z_export_format = 0;
    state.programs[static_cast<std::size_t>(Stage::Ps)].words[2] |= 0x20000;
    ARMGT_CHECK(!CompileMetalDirectFragment(shader->code, state, error));
    for (const auto input : kInputs) {
        UseLiveInput(memory, input);
        auto record = decoder.Decode(Commands(0, input));
        auto* chain = std::get_if<std::vector<MetalGuestDraw>>(&record);
        ARMGT_CHECK(chain && chain->size() == (input == Input::TwoTargets ? 3 : 2));
        auto program = ReadMetalGuestShader(memory, kFragmentAddress);
        ARMGT_CHECK(program);
        const MetalShaderInputMemory reader{memory};
        auto bound = CompileMetalDirectFragment(program->code, chain->back().state, error, {&reader});
        if (!bound) std::fprintf(stderr, "Live input %u declined, %s\n", unsigned(input), error.c_str());
        ARMGT_CHECK(bound && bound->Valid() && bound->info);
        const unsigned resources = IsImage(input) ? 1 + unsigned(input == Input::Sample) :
                                   unsigned(input == Input::Pointer || input == Input::Buffer);
        ARMGT_CHECK(bound->info->bindings.size() == resources);
        if (IsImage(input)) {
            auto descriptor = chain->back().state.Program(Stage::Ps);
            ARMGT_CHECK(MatchMetalDirectImages(*bound->info, reader, descriptor));
            const auto original_type = descriptor.words[7];
            descriptor.words[7] = 0;
            ARMGT_CHECK(!MatchMetalDirectImages(*bound->info, reader, descriptor));
            descriptor.words[7] = original_type;
            ARMGT_CHECK(MatchMetalDirectImages(*bound->info, reader, descriptor));
        }
        if (input == Input::User || input == Input::TwoTargets) ARMGT_CHECK(bound->info->uses_parameters);
        ARMGT_CHECK(bound->Outputs() == (input == Input::TwoTargets ? 3 : 1));
        if (input == Input::TwoTargets) {
            auto raw = chain->back().state;
            raw.shaders.color_info[1] = raw.ColorTarget(1).info = 0x714;
            raw.color_target_mask = 0xff;
            auto wide = CompileMetalDirectFragment(program->code, raw, error, {&reader});
            ARMGT_CHECK(wide && wide->Outputs() == 3);
            raw.color_target_mask = 15;
            auto single = CompileMetalDirectFragment(program->code, raw, error, {&reader});
            ARMGT_CHECK(single && single->Outputs() == 1);
            raw.shaders.depth_shader_control |= 1u;
            ARMGT_CHECK(!CompileMetalDirectFragment(program->code, raw, error, {&reader}));
        }
    }
    std::printf("[PASS] Direct PM4 preparation, %zu source bytes\n", msl.source.size());
}

enum class Scenario { Off, On, MissingEntry, Air, InvalidAir };

struct Probe {
    const Scenario scenario;
    const std::thread::id owner = std::this_thread::get_id();
    std::atomic_uint translations{}, vertex_only{}, ordinary{}, sync{}, gathers{};
};

Probe* active = nullptr; // One backend at a time, cleared only after worker shutdown.

std::optional<MetalDirectFragment> Direct(std::span<const Word> words, const MetalGraphicsState& state,
                                           std::string& error, const MetalDirectInputs& inputs) {
    auto& probe = *active;
    ARMGT_CHECK(probe.scenario != Scenario::Off && std::this_thread::get_id() != probe.owner);
    ++probe.translations;
    if (probe.scenario == Scenario::Air || probe.scenario == Scenario::InvalidAir) {
        auto emitted = CompileMetalDirectFragment(words, state, error, inputs);
        ARMGT_CHECK(emitted && emitted->Valid());
        if (emitted->info && emitted->info->triplet) ++probe.gathers;
        if (probe.scenario == Scenario::InvalidAir) {
            std::get<MetalDirectAir>(emitted->code).ir = "invalid test assembly";
        }
        return emitted;
    }
    auto source = Translate(words, state);
    if (probe.scenario == Scenario::MissingEntry) {
        // The real compiler output must fail function lookup. No shader may
        // be published until the ordinary compiler recovers on fresh demand.
        source.source.insert(source.source.find(direct::kFragmentEntry), "missing_");
    }
    return MetalDirectFragment{std::move(source)};
}

Pixels DrawCommandsUntilReady(DirectMetalBackend& backend, GuestMemoryMap& memory, Word expected,
                              std::span<const Word> dcb, Input input = Input::Literal) {
    constexpr std::array dma{
        0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
        Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    Pixels pixels{};
    do {
        backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        if (backend.GetTelemetry().graphics_submissions_rejected) {
            std::fprintf(stderr, "Rejected draw or DMA, %s\n", backend.LastError().c_str());
            ARMGT_CHECK(false);
        }
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
        if (pixels[8 * kExtent + 8] == expected) {
            if (input == Input::TwoTargets) {
                auto copy = dma;
                copy[2] = Word(kSecondAddress);
                backend.SubmitGfx(copy.data(), copy.size(), nullptr, 0);
                backend.SynchronizeGuestMemory();
                Pixels second{};
                ARMGT_CHECK(memory.ReadNonFaulting(kReadback, second.data(), sizeof(second)));
                const auto rg = 0x00bf0000u | ((expected >> 8) & 0xff00u);
                for (std::size_t i = 0; i < pixels.size(); ++i) {
                    if (pixels[i] == expected) ARMGT_CHECK((second[i] & 0x00ffff00u) == rg);
                }
            }
            return pixels;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < deadline);
    std::fprintf(stderr, "No matching surface, expected %08x got %08x, translated %u, VS-only %u, ordinary %u\n",
                 expected, pixels[8 * kExtent + 8], active->translations.load(), active->vertex_only.load(),
                 active->ordinary.load());
    ARMGT_CHECK(false);
}

Pixels DrawUntilReady(DirectMetalBackend& backend, GuestMemoryMap& memory, Word expected, Word blend = 0,
                      Input input = Input::Literal, bool other = false) {
    return DrawCommandsUntilReady(backend, memory, expected, Commands(blend, input, other), input);
}

MetalBackendConfig Configuration(Probe& probe) {
    MetalBackendConfig config{.create_window = false};
    config.window_width = config.window_height = kExtent;
    config.async_shader_compilation = true;
    if (probe.scenario != Scenario::Off) config.compile_graphics_programs.direct_fragment = Direct;
    config.compile_graphics_programs.raster = [&probe](const MetalShaderInputMemory& input, const MetalGuestDraw& draw,
                                                   std::string& error) {
        const auto ps = draw.state.Program(Stage::Ps).Address();
        if (ps != kSeedAddress) {
            if (std::this_thread::get_id() == probe.owner) ++probe.sync;
            if (!ps) ++probe.vertex_only;
            else {
                ARMGT_CHECK(ps == kFragmentAddress);
                ++probe.ordinary;
            }
        }
        return CompileMetalRasterPrograms(input, draw, error);
    };
    return config;
}

void RunTriangle(const Pixels& reference, bool native = false, bool single = false) {
    GuestMemoryMap memory;
    InitializeTriangle(memory, single);
    Probe probe{Scenario::Air};
    active = &probe;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(Configuration(probe), &memory));
    const auto check = [&](std::uint64_t indices, Word expected) {
        const auto pixels = DrawCommandsUntilReady(backend, memory, expected, TriangleCommands(indices));
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const Word wanted = reference[i] == 0xff4000bfu ? expected : reference[i];
            ARMGT_CHECK(pixels[i] == wanted);
        }
        ARMGT_CHECK(probe.translations == 1 && probe.gathers == 1 && probe.vertex_only == unsigned(!native) &&
                    !probe.ordinary && !probe.sync);
    };
    check(kTriangleIndex, single ? 0xff114477u : 0xff115599u); // corners 0,1,2
    const auto compiles = backend.GetTelemetry().spirv_to_msl_compiles;
    check(kOtherIndex, single ? 0xff771144u : 0xff772266u);    // corners 2,0,1

    // The VS user registers stay identical. Replace only its first V#.
    backend.NotifyGuestWrite(kVertexTable, 16);
    WriteSelectorTable(memory, kOtherSelectors, 3, single);
    check(kOtherIndex, single ? 0xff88eebbu : 0xff88dd99u);
    check(kTriangleIndex, single ? 0xffeebb88u : 0xffeeaa66u);
    // Rewrite corner 2 in place, then rotate the same index buffer in place.
    constexpr Word replacement = 0x00ccaa37u;
    backend.NotifyGuestWrite(kOtherSelectors + 64, sizeof(replacement));
    ARMGT_CHECK(memory.WriteDirect(kOtherSelectors + 64, &replacement, sizeof(replacement)));
    check(kOtherIndex, single ? 0xff37eebbu : 0xff37dd99u);
    constexpr std::array<std::uint16_t, 9> next{1, 2, 0, 1, 2, 0, 1, 2, 0};
    backend.NotifyGuestWrite(kOtherIndex + 2, sizeof(next));
    ARMGT_CHECK(memory.WriteDirect(kOtherIndex + 2, next.data(), sizeof(next)));
    check(kOtherIndex, single ? 0xffbb37eeu : 0xffbbaaccu);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == compiles);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct triangle gather, six full surfaces, one translation and no fallback");
}

Pixels Run(Scenario scenario, Input input = Input::Literal, bool native = false) {
    GuestMemoryMap memory;
    InitializeGuest(memory, input == Input::LargeBuffer);
    UseLiveInput(memory, input);
    Probe probe{scenario};
    active = &probe;
    auto config = Configuration(probe);
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto original = DrawUntilReady(backend, memory, 0xff4000bfu, 0, input);
    ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff4000bfu, 0, input) == original);
    if (probe.translations != unsigned(scenario != Scenario::Off)) {
        std::fprintf(stderr, "Input %u translations %u VS-only %u normal %u foreground %u\n",
                     unsigned(input), probe.translations.load(), probe.vertex_only.load(),
                     probe.ordinary.load(), probe.sync.load());
    }
    ARMGT_CHECK(probe.translations == unsigned(scenario != Scenario::Off));
    const bool accepted = scenario == Scenario::On || scenario == Scenario::Air;
    ARMGT_CHECK(probe.vertex_only == (native ? 0u : probe.translations.load()) &&
                probe.ordinary == unsigned(!accepted));
    if (input != Input::Literal) {
        const auto changed = DrawUntilReady(backend, memory, 0xff8000bfu, 0, input, true);
        for (std::size_t i = 0; i < original.size(); ++i) {
            ARMGT_CHECK(changed[i] == (original[i] == 0xff4000bfu ? 0xff8000bfu : original[i]));
        }
        ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff4000bfu, 0, input) == original);
        if (input == Input::Pointer || input == Input::Buffer || input == Input::LargeBuffer) {
            constexpr Word half = 0x3f000000u;
            backend.SynchronizeGuestMemory();
            backend.NotifyGuestWrite(DataAddress(input), sizeof(half));
            ARMGT_CHECK(memory.WriteDirect(DataAddress(input), &half, sizeof(half)));
            ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff8000bfu, 0, input) == changed);
        }
        if (IsImage(input)) {
            backend.SynchronizeGuestMemory();
            backend.NotifyGuestWrite(kImage, kPs4PageSize);
            WriteImage(memory, kImage, 128);
            ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff8000bfu, 0, input) == changed);
        }
        ARMGT_CHECK(probe.translations == 1 && !probe.ordinary);
        std::printf("[PASS] Direct live input %u changed without recompilation\n", unsigned(input));
    } else if (accepted) {
        // Changing an inactive blend factor keeps the image but must
        // revalidate the exact PM4 specialization.
        ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff4000bfu, 1) == original);
        ARMGT_CHECK(probe.translations == 2 && !probe.ordinary);

        // Rewrite one GCN literal without changing address, resources, length
        // or OrbShdr hash. The old fragment must no longer be selected.
        constexpr Word half = 0x3f000000u;
        constexpr auto literal = kFragmentAddress + 3 * sizeof(Word);
        backend.SynchronizeGuestMemory();
        backend.NotifyGuestWrite(literal, sizeof(half));
        ARMGT_CHECK(memory.WriteDirect(literal, &half, sizeof(half)));
        const auto changed = DrawUntilReady(backend, memory, 0xff8000bfu, 1);
        for (std::size_t i = 0; i < original.size(); ++i) {
            ARMGT_CHECK(changed[i] == (original[i] == 0xff4000bfu ? 0xff8000bfu : original[i]));
        }
        ARMGT_CHECK(probe.translations == 3 && probe.vertex_only == (native ? 0u : 3u) && !probe.ordinary);
    }
    backend.Shutdown();
    active = nullptr;
    ARMGT_CHECK(!probe.sync);
    std::printf("[PASS] Direct mode %u, translation %u, VS-only %u, ordinary %u, foreground %u\n",
                unsigned(scenario), probe.translations.load(), probe.vertex_only.load(),
                probe.ordinary.load(), probe.sync.load());
    return original;
}

void WriteFillProgram(GuestMemoryMap& memory, std::uint64_t address) {
    constexpr std::array<Word, 7> program{
        0x80000000u | (30u << 23) | (7u << 16) | (133u << 8) | 6u,
        (37u << 25) | 7u, 0x7c000000u | (212u << 17) | 5u, 0x7e060204u,
        0xe0102000u, 0x80000300u, 0xbf810000u};
    WriteGuestGcn(memory, address, program);
}

void CheckDirectCompute(DirectMetalBackend& backend, GuestMemoryMap& memory) {
    // Compute the linear lane ID, predicate on a live uniform, then write a
    // dword. Exercise the same kernel from both queues with different bounds.
    constexpr auto address = kGuestBase + 0x800;
    WriteFillProgram(memory, address);
    constexpr auto output = kOtherImage;
    std::array<Word, 128> reference{};
    reference.fill(0x33333333u);
    ARMGT_CHECK(memory.WriteDirect(output, reference.data(), sizeof(reference)));
    const auto dispatch = [&](bool ace, Word fill, Word count) {
        const std::array commands{
            0xc0027602u, 0x20cu, Word(address >> 8), Word(address >> 40),
            0xc0027602u, 0x212u, 0xc1u, 0x8cu, 0xc0037602u, 0x207u, 32u, 1u, 1u,
            0xc0067602u, 0x240u, Word(output), Word(output >> 32) | (4u << 16),
            99u, 0x24004u, fill, count, 0xc0031502u, 4u, 1u, 1u, 1u};
        const auto before = backend.GetTelemetry().compute_dispatches_encoded;
        if (ace) backend.SubmitAsc(1, commands.data(), commands.size());
        else backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        const auto after = backend.GetTelemetry();
        if (after.compute_dispatches_encoded != before + 1)
            std::fprintf(stderr, "Direct compute %s before=%llu after=%llu rejected=%llu failed=%llu error=%s\n",
                         ace ? "ACE" : "GFX", before, after.compute_dispatches_encoded,
                         after.graphics_submissions_rejected, after.ace_queues_failed, backend.LastError().c_str());
        ARMGT_CHECK(!after.ace_queues_failed && !after.graphics_submissions_rejected);
        ARMGT_CHECK(after.compute_dispatches_encoded == before + 1);
        std::array<Word, 128> actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(output, actual.data(), sizeof(actual)));
        std::fill_n(reference.begin(), std::min(99u, count), fill);
        ARMGT_CHECK(actual == reference);
    };
    dispatch(false, 0x01234567u, 108u);
    backend.MapComputeQueue(0, 0, kGuestBase + 0xc00, kGuestBase + 0xa00, 128);
    dispatch(true, 0x76543210u, 47u);
    backend.UnmapComputeQueue(1);
    std::puts("[PASS] Direct compute GFX and ACE, live predicate and descriptor bounds");
}

void CheckOffscreenRetention(DirectMetalBackend& backend, GuestMemoryMap& memory) {
    // The guest can keep drawing offscreen while every draw to the display
    // is unsupported. End each raster frame without a new scanout.
    const int handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kSecondAddress, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);
    const auto commands = Commands(); // Two triangles to kScanoutAddress, outside the registered slot.
    const Pixels zero{};
    const auto device = MTLCreateSystemDefaultDevice();
    ARMGT_CHECK(device);
    const auto start = backend.GetTelemetry();
    const auto draw = [&](int frame) {
        @autoreleasepool {
            // A uniform backing exercises the pooled color attachment path.
            backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
            ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
            backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
            ARMGT_CHECK(!backend.VideoOutSubmitFlip(handle, 0, frame, false));
        }
    };
    constexpr int warmup = 32, measured = 256;
    for (int i = 0; i < warmup; ++i) draw(i);
    const auto before = device.currentAllocatedSize;
    for (int i = 0; i < measured; ++i) draw(warmup + i);
    const auto after = device.currentAllocatedSize;
    const auto result = backend.GetTelemetry();
    ARMGT_CHECK(result.frames_presented == start.frames_presented);
    ARMGT_CHECK(result.graphics_submissions_rejected == start.graphics_submissions_rejected);
    ARMGT_CHECK(result.graphics_draws_decoded == start.graphics_draws_decoded + 2 * (warmup + measured));
    // Allow allocator page rounding. Leaking one RT per frame costs at least
    // 1 MiB over this interval even for these 32x32 attachments.
    const auto growth = after > before ? after - before : 0;
    std::fprintf(stderr, "[Direct] %d offscreen frames, Metal allocation growth %zu bytes\n",
                 measured, static_cast<std::size_t>(growth));
    ARMGT_CHECK(growth < measured * sizeof(Pixels) / 2);
}

auto DirectComputeClear(GuestMemoryMap& memory, std::uint64_t address) {
    constexpr auto writer = kGuestBase + 0x800;
    // One 8x8 compute workgroup clears the first tile of a 64x64 image.
    constexpr std::array<Word, 7> code{
        0x7e040280u, 0x7e060280u, 0x7e080280u, 0x7e0a0280u,
        0xf0200f00u, 0x00000200u, 0xbf810000u};
    WriteGuestGcn(memory, writer, code);
    return std::array{
        0xc0027602u, 0x20cu, Word(writer >> 8), Word(writer >> 40),
        0xc0027602u, 0x212u, 0xc1u, 0x990u, 0xc0037602u, 0x207u, 8u, 8u, 1u,
        0xc0087602u, 0x240u, Word(address >> 8), 10u << 20,
        63u | (63u << 14), 0x90800facu, 0u, 0u, 0u, 0u,
        0xc0031502u, 1u, 1u, 1u, 1u};
}

void RunDirectComputeCube(bool ace = false, bool publish = false) {
    GuestMemoryMap memory;
    InitializeGuest(memory, false, 16u << 20);
    constexpr auto kernel = kGuestBase + 0x400, table = kGuestBase + 0x900;
    constexpr auto destination = kGuestBase + (1ull << 20), source = kGuestBase + (13ull << 20);
    cube_test::Fixture cube;
    cube.table[0] = Word(destination >> 8);
    cube.table[8] = Word(source >> 8);
    cube.table[16] = 0;
    WriteGuestGcn(memory, kernel, cube.guest.code);
    const auto decode = [&](unsigned index) {
        return DecodeMetalGuestTexture(std::span(cube.table).subspan(index).first<8>(),
            MetalGuestTextureFormat::Rg11b10Float, MetalGuestTextureType::Texture2DArray);
    };
    const auto from = decode(8), to = decode(0);
    ARMGT_CHECK(from && to && from->mips.size() == 9 && to->mips.size() == 9);
    ARMGT_CHECK(from->layers == 6 && to->layers == 18 && to->GuestReadBytes() <= source - destination);
    // DA=0 samples the first cube of the array at face 2, explicit mip 4.
    constexpr Word sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3fc00000, 0x7e0202ff, 0x3fc00000,
        0x7e0402ff, 0x40000000, 0x7e0602ff, 0x40800000,
        0xf0900f00, 0x00400400, 0xbf8c0000, 0xf800180f, 0x07060504, 0xbf810000,
    };
    WriteGuestGcn(memory, kFragmentAddress, sample);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    config.defer_private_ace_releases = ace;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    if (ace) backend.MapComputeQueue(0, 0, kGuestBase + 0xc00, kGuestBase + 0xa00, 128);
    auto draw = Commands(0, Input::Sample);
    const auto fragment = std::ranges::find(draw, 0xc0107600u);
    ARMGT_CHECK(fragment != draw.end());
    std::copy_n(cube.table.begin(), 8, fragment + 6);
    fragment[16] = 1u << 26; // Nearest mip.
    DrawCommandsUntilReady(backend, memory, 0xff000000u, draw);
    const std::vector<Word> seed(draw.begin(), fragment);
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto* flag = std::getenv("ARMGT_DIRECT_COMPUTE_CUBE");
    const auto* compute = std::getenv("ARMGT_DIRECT_COMPUTE_SOURCE");
    const bool enabled = flag && !std::strcmp(flag, "1") && compute && !std::strcmp(compute, "1");
    // More draws than the per-frame allocation cap. A command split must
    // preserve a proven snapshot without admitting a partially stale level.
    std::vector<Word> repeated;
    for (unsigned j = 0; j < 12; ++j) repeated.insert(repeated.end(), draw.begin(), draw.end());
    const auto check = [&](bool valid) {
        // An ACE producer must be visible to the first consumer, even
        // when there is no later draw to cover a missed dependency.
        const auto& commands = ace ? draw : repeated;
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const Word expected = enabled && valid && seeded[i] == 0xffff00bfu ? 0xffff0000u : seeded[i];
            if (actual[i] != expected)
                std::fprintf(stderr, "Cube texel=%zu actual=%08x expected=%08x valid=%d\n", i, actual[i], expected, valid);
            ARMGT_CHECK(actual[i] == expected);
        }
    };
    const std::array dispatch{
        0xc0027602u, 0x20cu, Word(kernel >> 8), Word(kernel >> 40),
        0xc0027602u, 0x212u, cube.dispatch.pgm_rsrc1, cube.dispatch.pgm_rsrc2,
        0xc0037602u, 0x207u, 8u, 8u, 1u,
        0xc0027602u, 0x240u, Word(table), Word(table >> 32),
        0xc0031502u, 16u, 16u, 6u, 1u};
    constexpr auto fill_shader = kGuestBase + 0x800;
    constexpr auto output = kGuestBase + 0x40000;
    constexpr Word marker = 0x0789abcdu;
    if (publish) WriteFillProgram(memory, fill_shader);
    const auto initial = backend.GetTelemetry().compute_dispatches_encoded;
    for (Word i = 0; i < 9; ++i) {
        const auto level = (i + 4) % 9;
        cube.table[17] = cube.table[19] = level;
        const auto& mip = from->mips[level];
        const auto stride = from->GuestLayerBytes(mip);
        // Only this one subresource contains red. Others contain blue.
        std::vector<Word> pixels(6 * stride / sizeof(Word), 0x78000000u);
        if (level == 4) std::fill_n(pixels.begin() + 2 * stride / sizeof(Word), stride / sizeof(Word), 0x3c0u);
        backend.NotifyGuestWrite(table, sizeof(cube.table));
        ARMGT_CHECK(memory.WriteDirect(table, cube.table.data(), sizeof(cube.table)));
        const auto src = source + mip.guest_offset;
        backend.NotifyGuestWrite(src, 6 * stride);
        ARMGT_CHECK(memory.WriteDirect(src, pixels.data(), 6 * stride));
        if (publish) {
            // Use distinct destinations so no write-after-write dependency hides the batch boundary.
            const auto slot = output + 256 * i;
            const std::array fill{
                0xc0027602u, 0x20cu, Word(fill_shader >> 8), Word(fill_shader >> 40),
                0xc0027602u, 0x212u, 0xc1u, 0x8cu, 0xc0037602u, 0x207u, 32u, 1u, 1u,
                0xc0067602u, 0x240u, Word(slot), Word(slot >> 32) | (4u << 16),
                1u, 0x24004u, marker + i, 1u, 0xc0031502u, 4u, 1u, 1u, 1u};
            std::vector<Word> submit(dispatch.begin(), dispatch.end());
            submit.insert(submit.end(), fill.begin(), fill.end());
            backend.SubmitAsc(1, submit.data(), submit.size());
        } else if (ace) backend.SubmitAsc(1, dispatch.data(), dispatch.size());
        else backend.SubmitGfx(dispatch.data(), dispatch.size(), nullptr, 0);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(destination + to->mips[level].guest_offset, 6 * stride));
        if (i == 0) check(true); // Remaining complete levels are still CPU-owned.
    }
    check(true); // Nine different retained writers.
    ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == initial + (publish ? 18 : 9));
    if (publish) for (Word i = 0; i < 9; ++i) {
        Word observed{};
        ARMGT_CHECK(memory.ReadNonFaulting(output + 256 * i, &observed, sizeof(observed)));
        ARMGT_CHECK(observed == marker + i);
    }
    // CPU replacement of one face in the distant tail invalidates this draw
    // even though the chosen sample would still see a red texel.
    const auto offset = destination + to->mips[8].guest_offset;
    backend.NotifyGuestWrite(offset, 256);
    std::array<Word, 64> replacement{};
    ARMGT_CHECK(memory.WriteDirect(offset, replacement.data(), sizeof(replacement)));
    check(false);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    if (ace) {
        ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted);
        ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed);
        backend.UnmapComputeQueue(1);
    }
    backend.Shutdown();
    active = nullptr;
    std::puts(publish ? "[PASS] Direct cube and unrelated CPU buffer from the same ACE submission"
              : ace ? "[PASS] Direct cube on first draw after ACE"
                  : "[PASS] Direct compute cube, mixed and complete levels, partial tail rejection");
}

void RunDirectComputeSkyCube(bool atlas = false, Word side = 64, bool prefix = false,
                             Word base = 0, bool single = false) {
    const Word levels = std::bit_width(side);
    const Word count = atlas ? (side == 128 ? 137u : 205u) : 1u;
    const Word guest_mib = atlas ? (side == 128 ? 128u : 64u) : 16u;
    GuestMemoryMap memory;
    InitializeGuest(memory, false, guest_mib << 20);
    constexpr auto kernel = kGuestBase + 0x400, table = kGuestBase + 0x900;
    const auto destination = kGuestBase + (1ull << 20), source = kGuestBase + ((guest_mib - 8ull) << 20);
    cube_test::Fixture cube;
    cube.SkyCopy(side);
    cube.table[0] = Word(destination >> 8);
    cube.table[8] = Word(source >> 8);
    if (atlas) {
        cube.table[4] |= count - 1;
        cube.table[5] = (6 * count - 1) << 13;
    }
    cube.table[16] = prefix ? base : count - 1;
    const Word first = cube.table[16] * 6;
    WriteGuestGcn(memory, kernel, cube.guest.code);
    const auto decode = [&](unsigned index) {
        return DecodeMetalGuestTexture(std::span(cube.table).subspan(index).first<8>(),
            MetalGuestTextureFormat::Rg11b10Float, MetalGuestTextureType::Texture2DArray);
    };
    const auto from = decode(8), to = decode(0);
    ARMGT_CHECK(from && to && from->mips.size() == levels && to->mips.size() == levels);
    ARMGT_CHECK(from->repack_11_11_10 && to->repack_11_11_10 && from->layers == 6 && to->layers == 6 * count);
    // DA=1 samples the last logical cube; DA=0 samples the first. Both read face 2, mip 4.
    Word sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3fc00000, 0x7e0202ff, 0x3fc00000,
        0x7e0402ff, 0x40000000, 0x7e0602ff, 0x40800000,
        0xf0904f00, 0x00400400, 0xbf8c0000, 0xf800180f, 0x07060504, 0xbf810000,
    };
    if (prefix) sample[10] &= ~(1u << 14);
    sample[7] = std::bit_cast<Word>(float(8 * (cube.table[16] - base) + 2));
    WriteGuestGcn(memory, kFragmentAddress, sample);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0xc00, kGuestBase + 0xa00, 128);
    auto draw = Commands(0, Input::Sample);
    const auto fragment = std::ranges::find(draw, 0xc0107600u);
    ARMGT_CHECK(fragment != draw.end());
    std::copy_n(cube.table.begin(), 8, fragment + 6);
    // Only the sample view starts inside the physical atlas. Keep the
    // producer unchanged to catch incorrect rebasing of either mip or layer.
    fragment[11] |= base * 6;
    if (single) fragment[11] = (base * 6) | ((base * 6 + 5) << 13);
    fragment[16] = 1u << 26;
    DrawCommandsUntilReady(backend, memory, 0xff000000u, draw);
    const std::vector<Word> seed(draw.begin(), fragment);
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto check = [&](bool valid) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const Word expected = valid && seeded[i] == 0xffff00bfu ? 0xffff0000u : seeded[i];
            if (actual[i] != expected)
                std::fprintf(stderr, "SkyCube texel=%zu actual=%08x expected=%08x valid=%d\n", i, actual[i], expected, valid);
            ARMGT_CHECK(actual[i] == expected);
        }
    };
    const std::array dispatch{
        0xc0027602u, 0x20cu, Word(kernel >> 8), Word(kernel >> 40),
        0xc0027602u, 0x212u, cube.dispatch.pgm_rsrc1, cube.dispatch.pgm_rsrc2,
        0xc0037602u, 0x207u, 8u, 8u, 1u,
        0xc0027602u, 0x240u, Word(table), Word(table >> 32),
        0xc0031502u, side / 16, side / 16, 6u, 1u};
    for (Word i = 0; i < levels; ++i) {
        const auto level = (i + 4) % levels;
        cube.table[17] = cube.table[19] = level;
        const auto& mip = from->mips[level];
        const auto stride = from->GuestLayerBytes(mip);
        // DATA_FORMAT=7 (11_11_10) with BGR1 swizzle (6/5/4/1):
        // Z (bits 22..31, 0x78000000) maps to R=1.0; X (bits 0..10, 0x3c0) maps to B=1.0.
        std::vector<Word> pixels(6 * stride / sizeof(Word), 0x3c0u);
        if (level == 4) std::fill_n(pixels.begin() + 2 * stride / sizeof(Word), stride / sizeof(Word), 0x78000000u);
        backend.NotifyGuestWrite(table, sizeof(cube.table));
        ARMGT_CHECK(memory.WriteDirect(table, cube.table.data(), sizeof(cube.table)));
        const auto src = source + mip.guest_offset;
        backend.NotifyGuestWrite(src, 6 * stride);
        ARMGT_CHECK(memory.WriteDirect(src, pixels.data(), 6 * stride));
        backend.SubmitAsc(1, dispatch.data(), dispatch.size());
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(destination + to->mips[level].guest_offset + first * stride, 6 * stride));
        if (i == 0) check(true); // Mixed GPU mip 4 and CPU mips.
    }
    check(true); // All mips of the sampled cube now have GPU owners.
    const auto tail = destination + to->mips.back().guest_offset + first * to->GuestLayerBytes(to->mips.back());
    backend.NotifyGuestWrite(tail, 256);
    std::array<Word, 64> replacement{};
    ARMGT_CHECK(memory.WriteDirect(tail, replacement.data(), sizeof(replacement)));
    check(false); // Partial CPU replacement invalidates snapshot.
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted);
    ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed);
    backend.UnmapComputeQueue(1);
    backend.Shutdown();
    active = nullptr;
    std::printf("[PASS] Direct %ux%u BGR1 cube array on ACE, %u cube(s), %s cube and partial invalidation\n",
                side, side, count, single ? "single" : base ? "offset" : prefix ? "first" : "last");
}

void RunDirectTwoCubes() {
    GuestMemoryMap memory;
    InitializeGuest(memory, false, 24u << 20);
    constexpr auto copy_kernel = kGuestBase + 0x400, filter_kernel = kGuestBase + 0x800;
    constexpr auto copy_table = kGuestBase + 0x40000, filter_primary = kGuestBase + 0x40400;
    constexpr auto filter_output = kGuestBase + 0x40800, ps_table = kGuestBase + 0x40c00;
    constexpr auto cube0_dst = kGuestBase + (1ull << 20), cube0_src = kGuestBase + (13ull << 20);
    constexpr auto cube1_dst = kGuestBase + (16ull << 20), cube1_src = kGuestBase + (18ull << 20);

    cube_test::Fixture cube;
    cube.table[0] = Word(cube0_dst >> 8);
    cube.table[8] = Word(cube0_src >> 8);
    cube.table[16] = 0;
    WriteGuestGcn(memory, copy_kernel, cube.guest.code);

    cube_filter_test::Fixture filter;
    filter.SmallTarget();
    filter.primary[182] = Word(cube1_src >> 8);
    filter.output[0] = Word(cube1_dst >> 8);
    filter.output[8] = 0; // Write cube 0 (sampled by DA=0).
    for (Word j = 0; j < 32; ++j) {
        filter.primary[54 + 4 * j] = std::bit_cast<Word>(1.0f);
        filter.primary[55 + 4 * j] = std::bit_cast<Word>(1.0f);
        filter.primary[56 + 4 * j] = std::bit_cast<Word>(1.0f);
        filter.primary[57 + 4 * j] = std::bit_cast<Word>(0.0f);
    }
    WriteGuestGcn(memory, filter_kernel, filter.guest.code);

    const auto decode = [&](std::span<const Word, 8> words) {
        return DecodeMetalGuestTexture(words, MetalGuestTextureFormat::Rg11b10Float,
                                       MetalGuestTextureType::Texture2DArray);
    };
    const auto c0_from = decode(std::span(cube.table).subspan<8, 8>());
    const auto c0_to = decode(std::span(cube.table).subspan<0, 8>());
    const auto c1_from = decode(std::span(filter.primary).subspan<182, 8>());
    const auto c1_to = decode(std::span(filter.output).subspan<0, 8>());
    ARMGT_CHECK(c0_from && c0_to && c1_from && c1_to);
    ARMGT_CHECK(c0_to->mips.size() == 9 && c1_to->mips.size() == 1);

    // Populate source for cube1 (256x256 9-mip RGB1): face 2 = green (G=1.0 -> 0x3c0 << 11 = 0x1e0000).
    for (Word level = 0; level < 9; ++level) {
        const auto& mip = c1_from->mips[level];
        const auto stride = c1_from->GuestLayerBytes(mip);
        std::vector<Word> pixels(6 * stride / sizeof(Word), 0u);
        std::fill_n(pixels.begin() + 2 * stride / sizeof(Word), stride / sizeof(Word), 0x3c0u << 11);
        ARMGT_CHECK(memory.WriteDirect(cube1_src + mip.guest_offset, pixels.data(), 6 * stride));
    }
    ARMGT_CHECK(memory.WriteDirect(filter_primary, filter.primary.data(), sizeof(filter.primary)));
    ARMGT_CHECK(memory.WriteDirect(filter_output, filter.output.data(), sizeof(filter.output)));

    // Fragment shader loads cube0 T# (s[8:15]), cube1 T# (s[16:23]), and S# (s[24:27])
    // from s[0:1], samples cube0 face 2 mip 4 (R=1) and cube1 face 2 mip 0 (G=1),
    // and exports (cube0.r, cube1.g, 0, 1) -> yellow 0xffffff00.
    constexpr Word ps_code[]{
        0xbeeb03ffu, 0u,
        0xc0c40100u,             // s_load_dwordx8 s[8:15], s[0:1], 0
        0xc0c80108u,             // s_load_dwordx8 s[16:23], s[0:1], 8
        0xc08c0110u,             // s_load_dwordx4 s[24:27], s[0:1], 16
        0xbf8c007fu,             // s_waitcnt lgkmcnt(0)
        0x7e0002ffu, 0x3fc00000u, // v0 = 1.5
        0x7e0202ffu, 0x3fc00000u, // v1 = 1.5
        0x7e0402ffu, 0x40000000u, // v2 = 2.0 (face 2)
        0x7e0602ffu, 0x40800000u, // v3 = 4.0 (mip 4)
        0xf0900f00u, 0x00c20400u, // image_sample_l v[4:7], v[0:3], s[8:15], s[24:27]
        0x7e060280u,             // v3 = 0.0 (mip 0)
        0xf0900f00u, 0x00c40800u, // image_sample_l v[8:11], v[0:3], s[16:23], s[24:27]
        0xbf8c0f70u,             // s_waitcnt vmcnt(0)
        0x7e0a0309u,             // v_mov_b32 v5, v9 (cube1.g)
        0xf800180fu, 0x07060504u, // exp mrt0, v4, v5, v6, v7 done
        0xbf810000u,             // s_endpgm
    };
    WriteGuestGcn(memory, kFragmentAddress, ps_code);

    std::array<Word, 20> ps_descriptors{};
    std::copy_n(cube.table.begin(), 8, ps_descriptors.begin());
    std::copy_n(filter.output.begin(), 8, ps_descriptors.begin() + 8);
    ps_descriptors[16] = 0x3092u;
    ps_descriptors[17] = 0xfff000u;
    ps_descriptors[18] = 1u << 26;
    ps_descriptors[19] = 0u;
    ARMGT_CHECK(memory.WriteDirect(ps_table, ps_descriptors.data(), sizeof(ps_descriptors)));

    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    config.defer_private_ace_releases = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    backend.MapComputeQueue(0, 0, kGuestBase + 0xc00, kGuestBase + 0xd00, 128);

    auto draw = Commands(0, Input::Literal);
    const auto fragment = std::ranges::find(draw, 0xc0087600u);
    ARMGT_CHECK(fragment != draw.end());
    fragment[4] = 0x102; // 12 VGPRs, 32 SGPRs
    fragment[5] = 4;     // 2 user SGPRs (s[0:1] = ps_table)
    fragment[6] = Word(ps_table);
    fragment[7] = Word(ps_table >> 32);
    DrawCommandsUntilReady(backend, memory, 0xff000000u, draw);
    const std::vector<Word> seed(draw.begin(), fragment);
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);

    // Dispatch cube0 mip 4 (red) + cube1 mip 0 (green) on ACE.
    cube.table[17] = cube.table[19] = 4;
    const auto& c0_mip = c0_from->mips[4];
    const auto c0_stride = c0_from->GuestLayerBytes(c0_mip);
    std::vector<Word> c0_pixels(6 * c0_stride / sizeof(Word), 0u);
    std::fill_n(c0_pixels.begin() + 2 * c0_stride / sizeof(Word), c0_stride / sizeof(Word), 0x3c0u);
    backend.NotifyGuestWrite(copy_table, sizeof(cube.table));
    ARMGT_CHECK(memory.WriteDirect(copy_table, cube.table.data(), sizeof(cube.table)));
    backend.NotifyGuestWrite(cube0_src + c0_mip.guest_offset, 6 * c0_stride);
    ARMGT_CHECK(memory.WriteDirect(cube0_src + c0_mip.guest_offset, c0_pixels.data(), 6 * c0_stride));

    const std::array asc_submit{
        0xc0027602u, 0x20cu, Word(copy_kernel >> 8), Word(copy_kernel >> 40),
        0xc0027602u, 0x212u, cube.dispatch.pgm_rsrc1, cube.dispatch.pgm_rsrc2,
        0xc0037602u, 0x207u, 8u, 8u, 1u,
        0xc0027602u, 0x240u, Word(copy_table), Word(copy_table >> 32),
        0xc0031502u, 16u, 16u, 6u, 1u,
        0xc0027602u, 0x20cu, Word(filter_kernel >> 8), Word(filter_kernel >> 40),
        0xc0027602u, 0x212u, filter.dispatch.pgm_rsrc1, filter.dispatch.pgm_rsrc2,
        0xc0037602u, 0x207u, 8u, 8u, 1u,
        0xc0047602u, 0x240u, Word(filter_primary), Word(filter_primary >> 32),
        Word(filter_output), Word(filter_output >> 32),
        0xc0031502u, 4u, 4u, 6u, 1u,
    };
    // A missing producer in a small source mip must decline the filter
    // before output binding, not poison ACE or block the next dispatch.
    auto sky = filter;
    sky.SkyTarget();
    sky.primary[182] = Word(cube1_src >> 8);
    sky.output[0] = Word(cube1_dst >> 8);
    const auto sky_from = decode(std::span(sky.primary).subspan<182, 8>());
    ARMGT_CHECK(sky_from && sky_from->mips.size() == 7);
    const auto before = backend.GetTelemetry().compute_dispatches_encoded;
    for (const auto* fixture : {&sky, &filter}) {
        const auto& src = fixture == &sky ? *sky_from : *c1_from;
        const auto hole = cube1_src + src.mips[3].guest_offset;
        const auto hole_bytes = src.GuestLayerBytes(src.mips[3]);
        backend.NotifyGuestWrite(filter_primary, sizeof(fixture->primary));
        backend.NotifyGuestWrite(filter_output, sizeof(fixture->output));
        ARMGT_CHECK(memory.WriteDirect(filter_primary, fixture->primary.data(), sizeof(fixture->primary)));
        ARMGT_CHECK(memory.WriteDirect(filter_output, fixture->output.data(), sizeof(fixture->output)));
        memory.MarkGpuWritten(hole, hole_bytes);
        constexpr std::size_t filter_words = 4 + 4 + 5 + 6 + 5;
        backend.SubmitAsc(1, asc_submit.data() + asc_submit.size() - filter_words, filter_words);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed);
        ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before);
        ARMGT_CHECK(!memory.IsSubresourceGpuWritten(cube1_dst, 256));
        memory.ClearGpuWritten(hole, hole_bytes);
    }
    backend.SubmitAsc(1, asc_submit.data(), asc_submit.size());
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(cube0_dst + c0_to->mips[4].guest_offset, 6 * c0_stride));
    ARMGT_CHECK(memory.IsRangeFullyGpuWritten(cube1_dst, 6 * c1_to->GuestLayerBytes(c1_to->mips[0])));

    const auto check = [&](bool valid) {
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const Word expected = valid && seeded[i] == 0xffff00bfu ? 0xffffff00u : seeded[i];
            if (actual[i] != expected)
                std::fprintf(stderr, "TwoCubes texel=%zu actual=%08x expected=%08x valid=%d\n", i, actual[i], expected, valid);
            ARMGT_CHECK(actual[i] == expected);
        }
    };
    check(true);
    // Partial CPU overwrite of cube1 invalidates the two-cube draw.
    backend.NotifyGuestWrite(cube1_dst, 256);
    std::array<Word, 64> wipe{};
    ARMGT_CHECK(memory.WriteDirect(cube1_dst, wipe.data(), sizeof(wipe)));
    check(false);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    ARMGT_CHECK(backend.GetTelemetry().ace_batches_submitted);
    ARMGT_CHECK(!backend.GetTelemetry().ace_queues_failed);
    backend.UnmapComputeQueue(1);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct two-cube draw (256x256 9-mip + 32x32 1-mip) on ACE");
}

void RunDirectComputeSource() {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    UseLiveInput(memory, Input::Load);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto draw = Commands(0, Input::Load);
    const auto ref = DrawCommandsUntilReady(backend, memory, 0xff4000bfu, draw);
    auto seed = draw;
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    // Warm two valid CPU views that must subsequently fail the GPU-owner proof.
    auto cropped = draw, shifted = draw;
    std::ranges::find(cropped, 0xc0107600u)[8] = 31u | (63u << 14);
    std::ranges::find(shifted, 0xc0107600u)[6] += 1;
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, cropped) == ref);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, shifted) == ref);
    // A standalone 64x64 compute image aliases exactly level two of
    // the 256x256 descriptor. The first two levels remain CPU-owned.
    constexpr auto mip_address = kViewStart + (256u * 256u + 128u * 128u) * sizeof(Word);
    WriteImage(memory, mip_address, 64);
    auto mip = draw;
    auto descriptor = std::ranges::find(mip, 0xc0107600u);
    ARMGT_CHECK(descriptor != mip.end());
    descriptor[6] = Word(kViewStart >> 8);
    descriptor[8] = 255u | (255u << 14);
    descriptor[9] |= (2u << 12) | (2u << 16);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, mip) == ref);
    auto moved = mip;
    std::ranges::find(moved, 0xc0107600u)[6] += 1;
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, moved) == ref);
    auto opaque = mip;
    std::ranges::find(opaque, 0xc0107600u)[9] ^= 6u << 9; // RGB1 instead of RGBA.
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, opaque) == ref);
    constexpr std::array dma{
        0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
        Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const auto* flag = std::getenv("ARMGT_DIRECT_COMPUTE_SOURCE");
    const bool enabled = flag && !std::strcmp(flag, "1");
    const auto check = [&](const auto& commands, bool valid, bool replace, bool force_order,
                           std::uint64_t image = kImage, Word gpu_color = 0u) {
        const auto write = DirectComputeClear(memory, image);
        backend.NotifyGuestWrite(image, kPs4PageSize);
        WriteImage(memory, image, 64);
        const auto before = backend.GetTelemetry().compute_dispatches_encoded;
        backend.SubmitGfx(write.data(), write.size(), nullptr, 0);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(image, kPs4PageSize));
        if (force_order) backend.SynchronizeGuestMemory();
        if (replace) {
            backend.NotifyGuestWrite(image, kPs4PageSize);
            WriteImage(memory, image, 128);
        }
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        Word stale = ~0u;
        ARMGT_CHECK(memory.ReadSubresource(image, &stale, sizeof(stale), nullptr));
        ARMGT_CHECK(stale == (replace ? 0xffbf0080u : 0xffbf0040u));
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        Pixels actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before + 1);
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const Word expected = ref[i] != 0xff4000bfu ? seeded[i] : replace ? 0xff8000bfu :
                (valid && enabled) ? gpu_color : seeded[i];
            ARMGT_CHECK(actual[i] == expected);
        }
    };
    check(draw, true, false, false); // Preceding writer on this command buffer.
    check(cropped, false, false, false);
    check(shifted, false, false, false);
    check(draw, true, true, false); // CPU replacement invalidates the retained writer.
    check(draw, true, false, true); // Earlier submitted writer on the graphics queue.
    const auto* mip_flag = std::getenv("ARMGT_DIRECT_MIP_VIEW");
    const bool allow_mip = mip_flag && !std::strcmp(mip_flag, "1");
    check(mip, allow_mip, false, false, mip_address);
    check(moved, false, false, false, mip_address);
    check(opaque, allow_mip, false, true, mip_address, 0xff000000u);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct compute source, mip selection and swizzled views");
}

void CheckDirectComputeVolumeLayout() {
    // A type-10 texture is one volume. A 125-deep Thick1D view still
    // consumes 128 slices of guest storage, with 72 rows per slice.
    constexpr auto fmt = MetalGuestTextureFormat::Rg11b10Float;
    constexpr auto type = MetalGuestTextureType::Texture3D;
    std::array<Word, 8> descriptor{
        Word(kViewStart >> 8), (6u << 20) | (7u << 26), 119u | (66u << 14),
        (10u << 28) | (19u << 20) | 0x3acu, 124u | (127u << 13),
    };
    const auto volume = DecodeMetalGuestTexture(descriptor, fmt, type);
    ARMGT_CHECK(volume && volume->mips.front().depth == 125 &&
                volume->GuestReadBytes() == 128u * 72u * 128u * sizeof(Word));
    const auto sample = metal::DirectComputeSampleMip(*volume);
    ARMGT_CHECK(metal::DirectComputeVolumeEnabled() ? sample == volume : !sample);
    ARMGT_CHECK(!metal::DirectComputeSampleMip(*volume, 1));
    for (unsigned i = 0; i < 8; ++i) {
        auto stale = *volume;
        switch (i) {
        case 0: stale.address = kLiverpoolGpuAddressLimit - stale.GuestReadBytes() + 1; break;
        case 1: stale.mips.front().guest_offset = 256; break;
        case 2: stale.layers = 2; break;
        case 3: stale.mips.front().depth = 0; break;
        case 4: stale.mips.front().pitch_blocks = 119; break;
        case 5: stale.mips.front().guest_slice_bytes = 4; break;
        case 6: stale.mips.front().storage_layout = MetalGuestTextureLayout::ThinPrt; break;
        case 7: stale.format = MetalGuestTextureFormat::Depth32; break;
        }
        ARMGT_CHECK(!metal::DirectComputeSampleMip(stale));
    }
    // The color LUT stores four binary16 components per voxel. A/B/G/R
    // describes the sampled channel order, not a second storage conversion.
    constexpr auto lut_format = MetalGuestTextureFormat::Rgba16Float;
    using S = MetalGuestSwizzle;
    constexpr std::array abgr{S::Alpha, S::Blue, S::Green, S::Red};
    const std::array<Word, 8> lut_words{
        Word(kViewStart >> 8), (12u << 20) | (7u << 26), 0x700fc03fu,
        0xa1300977u, 63u | (63u << 13)};
    const auto lut = DecodeMetalGuestTexture(lut_words, lut_format, type);
    ARMGT_CHECK(lut && lut->swizzle == abgr && lut->GuestReadBytes() == (2u << 20));
    const auto lut_mip = metal::DirectComputeSampleMip(*lut);
    ARMGT_CHECK(metal::DirectColorLutEnabled() ? lut_mip == lut : !lut_mip);
    ARMGT_CHECK(!metal::DirectComputeSampleMip(*lut, 1));
    for (unsigned i = 0; i < 13; ++i) {
        auto stale = *lut;
        auto& m = stale.mips.front();
        switch (i) {
        case 0: --m.width; break;
        case 1: --m.height; break;
        case 2: --m.depth; break;
        case 3: ++m.pitch_blocks; break;
        case 4: --m.guest_slice_bytes; break;
        case 5: ++m.guest_slice_bytes; break;
        case 6: stale.layout = MetalGuestTextureLayout::Thin1D; break;
        case 7: stale.repack_11_11_10 = true; break;
        case 8: stale.address = kLiverpoolGpuAddressLimit - (2u << 20) + 256; break;
        case 9: m.guest_offset = 256; break;
        case 10: stale.layers = 2; break;
        case 11: stale.sample_count = 2; break;
        case 12: stale.min_lod_fixed = 1; break;
        }
        ARMGT_CHECK(!metal::DirectComputeSampleMip(stale));
    }
}

void CheckDirectMipLayout() {
    using Layout = MetalGuestTextureLayout;
    // Same visible level with and without a base-level selection. The
    // offsets are measured from the parent, including tiled padding.
    std::array<Word, 8> descriptor{
        Word(kViewStart >> 8), (6u << 20) | (7u << 26), 479u | (269u << 14),
        (9u << 28) | (14u << 20) | (4u << 16) | 0xfacu, 511u << 13,
    };
    const auto decode = [&] {
        return DecodeMetalGuestTexture(descriptor, MetalGuestTextureFormat::Rg11b10Float,
                                       MetalGuestTextureType::Texture2D);
    };
    const auto parent = decode();
    ARMGT_CHECK(parent && parent->layout == Layout::Thin2D && parent->mips.size() == 5);
    const auto sub = metal::DirectSampleMip(*parent, 2);
    const auto tail = metal::DirectSampleMip(*parent, 4);
    ARMGT_CHECK(sub && tail && sub->mips.front().width == 120 && sub->mips.front().height == 67);
    ARMGT_CHECK(tail->layout == Layout::Thin1D && !tail->mips.front().storage_layout);
    ARMGT_CHECK(sub->address == parent->address + parent->mips[0].guest_slice_bytes +
                               parent->mips[1].guest_slice_bytes);
    ARMGT_CHECK(!sub->mips.front().guest_offset && sub->GuestReadBytes() == parent->mips[2].guest_slice_bytes);
    descriptor[3] = (descriptor[3] & ~0xff000u) | (2u << 12) | (2u << 16);
    const auto selected = decode();
    ARMGT_CHECK(selected && selected->mips.size() == 1 && metal::DirectSampleMip(*selected) == sub);
    ARMGT_CHECK(!metal::DirectSampleMip(*selected, 1));
    for (auto mutation : {0, 1, 2, 3, 4, 5, 6, 7}) {
        auto invalid = *selected;
        switch (mutation) {
        case 0: invalid.address = kLiverpoolGpuAddressLimit - invalid.mips.front().guest_offset; break;
        case 1: invalid.mips.front().guest_slice_bytes = ~std::uint64_t{}; break;
        case 2: invalid.guest_first_layer = 1; break;
        case 3: invalid.min_lod_fixed = 1; break;
        case 4: invalid.layers = 2; break;
        case 5: invalid.sample_count = 2; break;
        case 6: invalid.mips.front().storage_layout = Layout::ThinPrt; break;
        case 7: invalid.layout = Layout::Thin2DPrt; break;
        }
        ARMGT_CHECK(!metal::DirectSampleMip(invalid));
    }
}

void RunDirectSparseDepthTarget() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    ARMGT_CHECK(device);
    if (![device supportsFamily:MTLGPUFamilyApple9]) {
        std::puts("[SKIP] Direct sparse D16 feedback requires the Apple9 family");
        return;
    }
    GuestMemoryMap memory;
    InitializeGuest(memory);
    constexpr auto depth = kGuestBase + (2u << 20);
    constexpr Word page = 65536;
    char path[] = "/tmp/armgt_direct_sparse_depth_XXXXXX";
    const auto fd = ::mkstemp(path);
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, page));
    ARMGT_CHECK(memory.MapRegion(1, depth, page, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);
    // Only the top-left 256x128 tile of this 512x256 target is mapped.
    std::vector<std::uint16_t> ones(page / 2, 0xffffu);
    ARMGT_CHECK(memory.WriteDirect(depth, ones.data(), page));
    WriteImage(memory, kOtherImage, 128);
    constexpr auto writer = kGuestBase + 0x400;
    constexpr std::array opaque{
        0xbeeb03ffu, 0u, 0x7e000280u, 0xf8001c0fu, 0u, 0xbf810000u,
    };
    WriteGuestGcn(memory, writer, opaque);
    // GFX7 comparison and feedback as in direct/tests/test_sparse_status.cpp.
    // Output (comparison, fault, comparison, fault), using 0.5 on a miss.
    constexpr auto choose = [](Word a, Word b) { return a | (b << 9) | (106u << 18); };
    constexpr std::array comparison{
        0xbeeb03ffu, 0u, 0x7e00020cu, 0x7e02020du, 0x7e04020eu, 0x7e0c0280u,
        0xf0030101u | (40u << 18), (2u << 21) | (5u << 8), 0xbf8c0000u,
        (27u << 25) | (7u << 17) | (6u << 9) | 129u,
        0x7c000000u | (197u << 17) | (7u << 9) | 128u,
        0xd0000000u | (256u << 17) | 8u, choose(261, 240),
        0xd0000000u | (256u << 17) | 9u, choose(128, 242),
        0xf800180fu, 0x09080908u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, comparison);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto sample = Commands(0, Input::Sample);
    auto frag = std::ranges::find(sample, 0xc0107600u);
    ARMGT_CHECK(frag != sample.end());
    const auto at = static_cast<std::size_t>(frag - sample.begin());
    *frag = 0xc0137600u;
    frag[4] = 0x42;
    frag[5] = 30;
    frag[6] = Word(depth >> 8);
    frag[7] = 2u << 20;
    frag[8] = 511u | (255u << 14);
    frag[9] = 0x90600facu;
    frag[10] = 511u << 13;
    frag[14] = 6u | (6u << 3) | (3u << 12);
    frag[15] = 4095u << 12;
    frag[16] = (1u << 20) | (1u << 22) | (2u << 24);
    frag[17] = 2u << 30;
    sample.insert(frag + 18, {0x3f000000u, 0x3e800000u, 0x3e800000u});
    auto producer = std::vector<Word>(sample.begin(), sample.begin() + at);
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, producer);
    ARMGT_CHECK(std::ranges::count(seeded, 0xffff00bfu) == 192);
    const auto pixel = std::ranges::find(producer, 0x08u);
    const auto mask = std::ranges::find(producer, 0x08eu);
    const auto cb = std::ranges::find(producer, 0x318u);
    ARMGT_CHECK(pixel != producer.end() && mask != producer.end() && cb != producer.end());
    pixel[1] = Word(writer >> 8);
    mask[1] = 0;
    cb[1] = Word(kOtherImage >> 8);
    cb[5] = 0x8824;
    cb[6] = 0x14a;
    producer.insert(std::ranges::find(producer, 0xc0033500u), {
        0xc0016900u, 0x1c5u, 4u,
        0xc0016900u, 0x1e0u, 0x25010501u,
        0xc0016900u, 0x203u, 0x10u,
        0xc0086900u, 0x10u, 0x80604001u, 0x20604000u, Word(depth >> 8), 0u,
        Word(depth >> 8), 0u, 63u | (31u << 11), 2047u,
        0xc0016900u, 0x200u, 0x96u,
    });
    producer.insert(producer.end(), {
        0xc0016900u, 0x203u, 0u,
        0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
    });
    auto warm = producer;
    warm.insert(warm.end(), sample.begin(), sample.end());
    const auto* flag = std::getenv("ARMGT_DIRECT_SPARSE_DEPTH_TARGET");
    const auto* raster = std::getenv("ARMGT_DIRECT_RASTER_DEPTH");
    const bool enabled = flag && !std::strcmp(flag, "1") && raster && !std::strcmp(raster, "1");
    const auto low = DrawCommandsUntilReady(backend, memory, enabled ? 0u : 0xffff00bfu, warm);
    if (enabled) {
        sample[at + 18] = 0x3e000000u;
        const auto high = DrawCommandsUntilReady(backend, memory, 0x00ff00ffu, sample);
        sample[at + 19] = sample[at + 20] = 0x3f400000u;
        const auto fault = DrawCommandsUntilReady(backend, memory, 0xff80ff80u, sample);
        for (std::size_t i = 0; i < seeded.size(); ++i) {
            const bool inside = seeded[i] == 0xffff00bfu;
            ARMGT_CHECK(low[i] == (inside ? 0u : seeded[i]));
            ARMGT_CHECK(high[i] == (inside ? 0x00ff00ffu : seeded[i]));
            ARMGT_CHECK(fault[i] == (inside ? 0xff80ff80u : seeded[i]));
        }
    } else ARMGT_CHECK(low == seeded);
    std::array<Word, 64 * 64> untouched{};
    bool gpu = false;
    ARMGT_CHECK(memory.ReadSubresource(kOtherImage, untouched.data(), sizeof(untouched), &gpu) && !gpu);
    ARMGT_CHECK(std::ranges::all_of(untouched, [](Word v) { return v == 0xffbf0080u; }));
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == 0);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct sparse D16 target, comparison, missing tile and inactive color");
}

void RunDirectHtile() {
    GuestMemoryMap memory;
    InitializeGuest(memory);
    constexpr auto depth = kGuestBase + (2u << 20);
    constexpr Word stride = 1024u * 1024u * sizeof(float);
    constexpr auto htile = depth + 4u * stride;
    constexpr Word slice = 1024u * 1024u / 16;
    constexpr auto color = htile + 4u * slice;
    char path[] = "/tmp/armgt_direct_htile_XXXXXX";
    const auto fd = ::mkstemp(path);
    const auto bytes = color + stride - depth;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, bytes));
    ARMGT_CHECK(memory.MapRegion(1, depth, bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);

    // GFX7 comparison from s0-s7 array and s8-s11 sampler. Test the
    // interior of the generated triangle against a live s12 reference
    // and s13 layer, exporting the comparison into all four channels.
    constexpr std::array image{
        0xbeeb03ffu, 0u,
        0x7e00020cu,
        0x7e0202ffu, 0x3e800000u,
        0x7e0402ffu, 0x3e800000u,
        0x7e06020du,
        0xf0000101u | (1u << 14) | (40u << 18), (2u << 21) | (4u << 8),
        // Add an independent live parameter. This keeps the PS argument
        // table present even when the comparison itself is inactive.
        0xbf8c0000u, 0x0608080eu, 0xf800180fu, 0x04040404u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, image);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto sample = Commands(0, Input::Sample);
    auto frag = std::ranges::find(sample, 0xc0107600u);
    ARMGT_CHECK(frag != sample.end());
    frag[6] = Word(depth >> 8);
    frag[7] = 0x1c400000u;
    frag[8] = 1023u | (1023u << 14);
    frag[9] = 0xd0000facu;
    frag[10] = (1023u << 13) | 3u;
    frag[11] = 3u << 13;
    auto seed = sample;
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    // s12 and s13 follow the eight-word image and four-word sampler.
    const auto at = static_cast<std::size_t>(frag - sample.begin());
    *frag = 0xc0137600u;
    frag[5] = 30;
    sample.insert(frag + 18, {0x3e000000u, 0x3f800000u, 0u});
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kOtherImage, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);
    const auto depth_draws = [&](bool one) {
        std::vector<Word> commands;
        for (Word l = 4; l-- > 0;) {
            auto d = seed;
            auto target = std::ranges::find(d, 0x318u);
            ARMGT_CHECK(target != d.end());
            target[1] = Word(color >> 8);
            target[2] = 127u;
            target[3] = 0x3fffu;
            auto draw = std::ranges::find(d, 0xc0033500u);
            ARMGT_CHECK(draw != d.end());
            d.insert(draw, {
                0xc0086900u, 0x10u, 0xa0000003u, 0u, Word(depth >> 8), 0u,
                Word(depth >> 8), 0u, 127u | (127u << 11), 0x3fffu,
                0xc0016900u, 0x002u, l | (l << 13),
                0xc0016900u, 0x005u, Word(htile >> 8),
                0xc0016900u, 0x2afu, 8u,
                0xc0016900u, 0x00bu, one ? 0x3f800000u : 0u,
                0xc0016900u, 0x000u, 0x61u,
                0xc0016900u, 0x200u, 0x76u,
            });
            commands.insert(commands.end(), d.begin(), d.end());
            commands.insert(commands.end(), {0xc0016900u, 0x000u, 0x60u, 0xc0033500u, 3u, 0u, 3u, 0u});
        }
        commands.insert(commands.end(), {
            0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0016900u, 0x002u, 0u,
            0xc0016900u, 0x005u, 0u,
            0xc0016900u, 0x2afu, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
            0xc0044700u, 0x528u, Word(kDataAddress), Word(kDataAddress >> 32) | 0x20000000u, 1u, 0u,
        });
        return commands;
    };
    const auto* flag = std::getenv("ARMGT_DIRECT_HTILE_ARRAY");
    const bool enabled = flag && !std::strcmp(flag, "1");
    const auto seed_depth = [&](const auto& commands, bool retain) {
        Word marker = 0;
        ARMGT_CHECK(memory.WriteDirect(kDataAddress, &marker, sizeof(marker)));
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        do {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(kDataAddress, &marker, sizeof(marker)));
            if (!marker) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!marker && std::chrono::steady_clock::now() < until);
        ARMGT_CHECK(marker && memory.IsRangeFullyGpuWritten(depth, 4 * stride));
        if (retain) {
            auto slot = seed;
            std::ranges::find(slot, 0x318u)[1] = Word(kOtherImage >> 8);
            backend.SubmitGfx(slot.data(), slot.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
            ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, 4 * stride));
        }
    };
    const auto check = [&](Word expected) {
        backend.SubmitGfx(sample.data(), sample.size(), nullptr, 0);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
        if (expected != pixels[8 * kExtent + 8])
            std::fprintf(stderr, "Direct HTILE expected=%08x actual=%08x\n", expected, pixels[8 * kExtent + 8]);
        for (std::size_t i = 0; i < pixels.size(); ++i)
            ARMGT_CHECK(pixels[i] == (seeded[i] == 0xffff00bfu ? expected : seeded[i]));
    };
    // Compile once with real rasterized depth. Every rewrite below is
    // consumed exactly once, with no retries and independent CPU metadata.
    enum class Mode { OneSlice, All, LastWord, Opposite, Gpu };
    for (bool one : {false, true}) {
        const auto commands = depth_draws(one);
        const Word clear = one ? 0xfffffff0u : 0u;
        const Word drawn = one ? 0u : 0xffffffffu;
        sample[at + 18] = one ? 0x3f000000u : 0x3e000000u;
        auto warm = commands;
        warm.insert(warm.end(), sample.begin(), sample.end());
        DrawCommandsUntilReady(backend, memory, drawn, warm);
        // Keep the program and color target fixed. A disabled shadow map
        // changes only the T# and has no depth producer. Rejecting that
        // backing must still allow the inactive variant to become current.
        const auto* null_depth = std::getenv("ARMGT_DIRECT_NULL_DEPTH");
        if (!one && null_depth && !std::strcmp(null_depth, "1")) {
            auto inactive = sample;
            constexpr std::array<Word,8> empty_image{
                Word(kImage >> 8), 1u << 20, 0u, 0x90800facu, 255u << 13, 0u, 0u, 0u};
            std::ranges::copy(empty_image, inactive.begin() + at + 6);
            const auto black = DrawCommandsUntilReady(backend, memory, 0u, inactive);
            for (std::size_t i = 0; i < black.size(); ++i)
                ARMGT_CHECK(black[i] == (seeded[i] == 0xffff00bfu ? 0u : seeded[i]));
            DrawCommandsUntilReady(backend, memory, drawn, warm);
        }
        for (bool retain : {false, true}) {
            for (auto mode : {Mode::OneSlice, Mode::All, Mode::LastWord, Mode::Opposite, Mode::Gpu}) {
                seed_depth(commands, retain);
                const auto base = htile + (mode == Mode::OneSlice ? slice : 0);
                const Word n = mode == Mode::OneSlice ? slice : 4 * slice;
                std::vector<Word> pattern(n / 4, mode == Mode::Opposite ? 0xfffffff0u - clear : clear);
                if (mode == Mode::LastWord) pattern.back() ^= 1;
                backend.NotifyGuestWrite(base, n);
                ARMGT_CHECK(memory.WriteDirect(base, pattern.data(), n));
                if (mode == Mode::Gpu) memory.MarkGpuWritten(base + n - 4, 4);
                const bool valid = enabled && (mode == Mode::All || mode == Mode::OneSlice);
                check(valid ? ~drawn : 0xffff00bfu);
                if (mode == Mode::Gpu) memory.ClearGpuWritten(base + n - 4, 4);
                if (valid) {
                    sample[at + 19] = 0x40000000u;
                    check(mode == Mode::All ? ~drawn : drawn);
                    sample[at + 19] = 0x3f800000u;
                }
            }
        }
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct uniform D32 array metadata and stale-clear controls");
}

void RunDirectCroppedDepthComparison() {
    GuestMemoryMap memory;
    InitializeGuest(memory);
    constexpr auto depth = kGuestBase + (2u << 20);
    constexpr Word stride = 256u * 128u * sizeof(float);
    constexpr auto color = depth + stride;
    char path[] = "/tmp/armgt_direct_crop_depth_XXXXXX";
    const auto fd = ::mkstemp(path);
    const auto bytes = color + stride - depth;
    ARMGT_CHECK(fd >= 0 && !::ftruncate(fd, bytes));
    ARMGT_CHECK(memory.MapRegion(1, depth, bytes, 0, 3, path, false) == Status::Ok);
    ::close(fd);
    ::unlink(path);

    // 2D non-array GFX7 depth comparison from a cropped 192x96 view of a 256x128 D32 target.
    constexpr std::array image{
        0xbeeb03ffu, 0u,
        0x7e00020cu,
        0x7e0202ffu, 0x3e800000u,
        0x7e0402ffu, 0x3e800000u,
        0xf0000101u | (40u << 18), (2u << 21) | (4u << 8),
        0xbf8c0000u, 0xf800180fu, 0x04040404u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, image);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));

    auto sample = Commands(0, Input::Sample);
    auto frag = std::ranges::find(sample, 0xc0107600u);
    ARMGT_CHECK(frag != sample.end());
    frag[6] = Word(depth >> 8);
    frag[7] = 0x1c400000u;
    frag[8] = 191u | (95u << 14);
    frag[9] = 0x90000facu;
    frag[10] = 255u << 13;
    frag[11] = 0u;
    auto seed = sample;
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto at = static_cast<std::size_t>(frag - sample.begin());
    *frag = 0xc0117600u;
    frag[5] = 26;
    sample.insert(frag + 18, 0x3f000000u);
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kOtherImage, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);

    const auto clear_depth = [&](Word z_bits) {
        auto d = seed;
        auto target = std::ranges::find(d, 0x318u);
        ARMGT_CHECK(target != d.end());
        target[1] = Word(color >> 8);
        target[2] = 31u;
        target[3] = 511u;
        auto draw = std::ranges::find(d, 0xc0033500u);
        ARMGT_CHECK(draw != d.end());
        d.insert(draw, {
            0xc0086900u, 0x10u, 3u, 0u, Word(depth >> 8), 0u, Word(depth >> 8), 0u,
            31u | (15u << 11), 511u,
            0xc0016900u, 0x00bu, z_bits,
            0xc0016900u, 0x000u, 1u,
            0xc0016900u, 0x200u, 0x72u,
        });
        d.insert(d.end(), {
            0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
        });
        return d;
    };
    const auto sample_with_ref = [&](Word ref_bits) {
        auto s = sample;
        s[at + 18] = ref_bits;
        return s;
    };
    const auto verify = [&](const std::vector<Word>& commands, Word expected) {
        backend.SubmitGfx(commands.data(), commands.size(), nullptr, 0);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
        for (std::size_t i = 0; i < pixels.size(); ++i)
            ARMGT_CHECK(pixels[i] == (seeded[i] == 0xffff00bfu ? expected : seeded[i]));
    };

    // Warm up compilation and prove local cropped depth creation + reuse + invalidation.
    // Sampler word 0x3092 uses LESS_EQUAL (ref <= depth).
    auto warm = clear_depth(0x3e800000u); // 0.25
    auto s_lo = sample_with_ref(0x3e000000u); // 0.125 <= 0.25 -> 1.0
    auto s_hi = sample_with_ref(0x3f000000u); // 0.5 <= 0.25 -> 0.0
    auto s_top = sample_with_ref(0x3f600000u); // 0.875 <= 0.75 -> 0.0
    warm.insert(warm.end(), s_lo.begin(), s_lo.end());
    DrawCommandsUntilReady(backend, memory, 0xffffffffu, warm);

    // Same frame: create crop (ref=0.125 -> 1.0), reuse crop (ref=0.5 -> 0.0),
    // re-clear depth to 0.75 (invalidates crop), recreate crop (ref=0.5 -> 1.0, ref=0.875 -> 0.0).
    auto local_seq = clear_depth(0x3e800000u);
    local_seq.insert(local_seq.end(), s_lo.begin(), s_lo.end());
    verify(local_seq, 0xffffffffu);
    verify(s_hi, 0u);

    auto reclear = clear_depth(0x3f400000u); // 0.75
    reclear.insert(reclear.end(), s_hi.begin(), s_hi.end());
    verify(reclear, 0xffffffffu);
    verify(s_top, 0u);

    // Retained across a flip (local=false -> ImportDepth -> staged crop).
    auto flip_src = clear_depth(0x3f400000u); // 0.75
    auto slot = seed;
    std::ranges::find(slot, 0x318u)[1] = Word(kOtherImage >> 8);
    flip_src.insert(flip_src.end(), slot.begin(), slot.end());
    backend.SubmitGfx(flip_src.data(), flip_src.size(), nullptr, 0);
    ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
    verify(s_hi, 0xffffffffu);
    verify(s_top, 0u);

    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct cropped D32 comparison creation, reuse, invalidation and retained import");
}

void CheckReadOnlyDepthTarget() {
    constexpr std::uint64_t address = 0x480000;
    MetalGuestDepthPass db{};
    db.surface = MetalGuestDepthSurface{address, 256, 128, MetalGuestTextureFormat::Depth32, 0};
    db.write = false;
    db.guest_slice_bytes = 256 * 128 * sizeof(float);
    const auto end = address + db.guest_slice_bytes;
    std::array<std::optional<MetalColorSurface>, 4> colors{};
    colors[3] = MetalColorSurface{end, 256, 8, 256, MetalColorOrder::Rgba, MetalColorEncoding::Unorm,
                                  MetalColorTiling::Linear, 8, 256 * 8};
    const auto* flag = std::getenv("ARMGT_DIRECT_READONLY_DEPTH");
    const bool enabled = flag && !std::strcmp(flag, "1");
    ARMGT_CHECK(metal::DirectReadOnlyDepthTarget(db, colors) == (enabled ? &db : nullptr));
    for (unsigned i = 0; i < 10; ++i) {
        auto changed = db;
        auto others = colors;
        switch (i) {
        case 0: changed.write = true; break;
        case 1: changed.raw_write = true; break;
        case 2: changed.clear = 0.f; break;
        case 3: changed.surface->sample_count = 2; break;
        case 4: changed.surface->format = MetalGuestTextureFormat::Depth16; break;
        case 5: changed.slices.first = 1; break;
        case 6: others[3]->address = end - 1; break;
        case 7: others[3]->cmask = MetalColorMetadataRange{address, 64}; break;
        case 8: others[3]->fmask = MetalColorMetadataRange{address - 32, 64}; break;
        case 9: changed.stencil = MetalGuestStencilPass{end - 64, 256, 128}; break;
        }
        ARMGT_CHECK(!metal::DirectReadOnlyDepthTarget(changed, others));
    }
}

// Produce a real D32 surface for both vertex and fragment sampling.
void DrawDepth256(DirectMetalBackend& backend, GuestMemoryMap& memory, const std::vector<Word>& seed,
                  std::uint64_t depth, std::uint64_t color, Word clear, bool htile = false) {
    constexpr auto stride = 256u * 128u * sizeof(float);
    auto depth_draw = seed;
    auto target = std::ranges::find(depth_draw, 0x318u);
    ARMGT_CHECK(target != depth_draw.end());
    target[1] = Word(color >> 8);
    target[2] = 31u;
    target[3] = 511u;
    const auto draw = std::ranges::find(depth_draw, 0xc0033500u);
    ARMGT_CHECK(draw != depth_draw.end());
    const auto metadata = depth + stride;
    depth_draw.insert(draw, {
        0xc0086900u, 0x10u, 0xa0000003u, 0u, Word(depth >> 8), 0u,
        Word(depth >> 8), 0u, 31u | (15u << 11), 511u,
        0xc0016900u, 0x005u, htile ? Word(metadata >> 8) : 0u,
        0xc0016900u, 0x2afu, htile ? 8u : 0u,
        0xc0016900u, 0x00bu, clear,
        0xc0016900u, 0x000u, 0x61u,
        0xc0016900u, 0x200u, 0x76u,
    });
    depth_draw.insert(depth_draw.end(), {
        0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0xc0016900u, 0x005u, 0u,
        0xc0016900u, 0x2afu, 0u,
        0xc0016900u, 0x00bu, 0u,
        0xc0016900u, 0x000u, 0u,
        0xc0016900u, 0x200u, 0u,
        0xc0044700u, 0x528u, Word(kDataAddress), Word(kDataAddress >> 32) | 0x20000000u, 1u, 0u,
    });
    Word marker{};
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    do {
        marker = 0;
        ARMGT_CHECK(memory.WriteDirect(kDataAddress, &marker, sizeof(marker)));
        backend.SubmitGfx(depth_draw.data(), depth_draw.size(), nullptr, 0);
        do {
            backend.PollCompletions();
            ARMGT_CHECK(memory.ReadNonFaulting(kDataAddress, &marker, sizeof(marker)));
            if (!marker) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } while (!marker && std::chrono::steady_clock::now() < until);
        if (memory.IsRangeFullyGpuWritten(depth, stride)) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (std::chrono::steady_clock::now() < until);
    ARMGT_CHECK(marker && memory.IsRangeFullyGpuWritten(depth, stride));
}

void RunDirectFloatDepthSource() {
    CheckReadOnlyDepthTarget();
    // The guest requests a color R32Float view of an opaque depth tile.
    // Seed CPU memory at 0.25, clear on the GPU and never upload the old
    // texel during sampling. A failed proof leaves the seed draw intact.
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    UseLiveInput(memory, Input::Load);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr auto depth = kViewStart;
    constexpr auto stride = 256u * 128u * sizeof(float);
    static_assert(3 * stride <= 2 * kViewBytes);
    const auto commands = [](Word width, Word height, Word pitch, bool shifted, Word swizzle) {
        auto dcb = Commands(0, Input::Load);
        auto frag = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(frag != dcb.end());
        frag[6] = Word((depth + (shifted ? 256 : 0)) >> 8);
        frag[7] = 0x1c400000u;
        frag[8] = (width - 1) | ((height - 1) << 14);
        frag[9] = 0x90000000u | swizzle;
        frag[10] = (pitch - 1) << 13;
        return dcb;
    };
    constexpr auto da_shader = kGuestBase + 0x900;
    constexpr Word depth_read[]{
        0xbeeb03ff, 0, 0x7e000280, 0x7e020280, 0x7e040281, // XY zero, deliberately nonzero third coordinate
        0xf0004f00, 0x00000400, 0xbf8c0000, 0xf800180f, 0x07060504, 0xbf810000,
    };
    WriteGuestGcn(memory, da_shader, depth_read);
    const auto feedback = [](std::vector<Word> cmd, std::uint64_t db, Word control = 0x72u,
                             Word render = 0x60u, bool duplicate = false) {
        auto frag = std::ranges::find(cmd, 0xc0107600u);
        ARMGT_CHECK(frag != cmd.end());
        frag[2] = Word(da_shader >> 8);
        const auto start = frag - cmd.begin();
        if (duplicate) {
            const std::vector<Word> copy(frag, cmd.end());
            cmd.insert(cmd.end(), copy.begin(), copy.end());
        }
        cmd.insert(cmd.begin() + start, {
            0xc0086900u, 0x10u, 0xa0000003u, 0u, Word(db >> 8), 0u,
            Word(db >> 8), 0u, 31u | (15u << 11), 511u,
            0xc0016900u, 0x000u, render,
            0xc0016900u, 0x200u, control,
        });
        cmd.insert(cmd.end(), {
            0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
        });
        return cmd;
    };
    const auto full = commands(256, 128, 256, false, 0x924);
    const auto crop = commands(192, 109, 256, false, 0x924);
    const auto opaque = commands(192, 109, 256, false, 0x324);
    const auto shifted = commands(256, 128, 256, true, 0x924);
    const auto wrong_pitch = commands(256, 128, 512, false, 0x924);
    std::vector<float> guest(2 * stride / sizeof(float), 0.25f);
    ARMGT_CHECK(memory.WriteDirect(depth, guest.data(), guest.size() * sizeof(float)));
    const auto ref = DrawCommandsUntilReady(backend, memory, 0x40404040u, full);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0x40404040u, crop) == ref);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0x40404040u, shifted) == ref);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0x40404040u, wrong_pitch) == ref);
    DrawCommandsUntilReady(backend, memory, 0xff404040u, opaque);
    auto da_cpu = full;
    std::ranges::find(da_cpu, 0xc0107600u)[2] = Word(da_shader >> 8);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0x40404040u, da_cpu) == ref);
    auto seed = full;
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kOtherImage, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);
    const auto* flag = std::getenv("ARMGT_DIRECT_FLOAT_DEPTH");
    const bool enabled = flag && std::strcmp(flag, "1") == 0;
    enum class Setup { Standard, Replace, Warm, Htile, RewriteHtile };
    const auto check = [&](const auto& dcb, Word clear, Word color, bool valid, Setup setup = Setup::Standard) {
        const bool htile = setup == Setup::Htile || setup == Setup::RewriteHtile;
        DrawDepth256(backend, memory, seed, depth, depth + 2 * stride, clear, htile);
        constexpr auto metadata = depth + stride;
        if (&dcb == &crop) {
            // Force retirement into the retained depth list on a different scanout.
            auto slot = seed;
            const auto buffer = std::ranges::find(slot, 0x318u);
            ARMGT_CHECK(buffer != slot.end());
            buffer[1] = Word(kOtherImage >> 8);
            backend.SubmitGfx(slot.data(), slot.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
            ARMGT_CHECK(memory.IsRangeFullyGpuWritten(depth, stride));
        }
        if (setup == Setup::Warm) {
            auto cpu = dcb;
            std::ranges::find(cpu, 0xc0107600u)[6] = Word((depth + stride) >> 8);
            ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0x40404040u, cpu) == ref);
            return;
        }
        if (setup == Setup::RewriteHtile) {
            // A full metadata rewrite invalidates an otherwise owned D32
            // plane. A nonuniform final word rules out a register clear.
            std::array<Word, 512 * 512 / 64> words{};
            words.back() = 1;
            backend.NotifyGuestWrite(metadata, sizeof(words));
            ARMGT_CHECK(memory.WriteDirect(metadata, words.data(), sizeof(words)));
        }
        if (setup == Setup::Replace) {
            backend.NotifyGuestWrite(depth, stride);
            ARMGT_CHECK(memory.WriteDirect(depth, guest.data(), stride));
        }
        backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        float stale = 0;
        ARMGT_CHECK(memory.ReadSubresource(depth, &stale, sizeof(stale), nullptr) && stale == 0.25f);
        constexpr std::array dma{
            0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            // Invalidation removes depth contents but conservatively keeps
            // the overlapping allocation reserved. No stale GPU or CPU read.
            const Word expected = ref[i] == 0x40404040u && valid && enabled ? color : seeded[i];
            ARMGT_CHECK(pixels[i] == expected);
        }
    };
    check(full, 0x3f000000u, 0x80808080u, true);
    check(crop, 0x3f400000u, 0xbfbfbfbfu, true);
    check(opaque, 0x3f000000u, 0xff808080u, true);
    check(shifted, 0x3f400000u, 0, false);
    check(wrong_pitch, 0x3f400000u, 0, false);
    check(full, 0x3f000000u, 0, false, Setup::Replace);
    const auto* feedback_flag = std::getenv("ARMGT_DIRECT_READONLY_DEPTH");
    const bool readonly = feedback_flag && !std::strcmp(feedback_flag, "1") && metal::DirectMipViewEnabled();
    check(feedback(full, depth), 0x3f000000u, 0, false, Setup::Warm);
    check(feedback(full, depth), 0x3f000000u, 0x80808080u, readonly);
    check(feedback(crop, depth), 0x3f400000u, 0xbfbfbfbfu, readonly);
    check(feedback(opaque, depth, 0x72u, 0x60u, true), 0x3f000000u, 0xff808080u, readonly);
    check(feedback(shifted, depth), 0x3f400000u, 0, false);
    check(feedback(wrong_pitch, depth), 0x3f400000u, 0, false);
    check(feedback(full, depth, 0x76u), 0x3f000000u, 0, false, Setup::Warm);
    check(feedback(full, depth, 0x76u), 0x3f000000u, 0, false);
    check(feedback(full, depth, 0x72u, 0x61u), 0x3f000000u, 0, false);
    check(feedback(full, depth), 0x3f000000u, 0, false, Setup::Replace);
    check(full, 0, 0, true, Setup::Htile);
    check(crop, 0, 0, true, Setup::Htile);
    check(full, 0, 0, false, Setup::RewriteHtile);
    check(crop, 0, 0, false, Setup::RewriteHtile);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct D32 to R32Float, crop, swizzle, pitch, offset and CPU replacement");
}

void RunDirectArraySource(bool sampled) {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    constexpr auto load_shader = kGuestBase + 0x900;
    constexpr Word load[]{
        0xbeeb03ff, 0,          0x7e000288, 0x7e020288, 0x7e0e02f2, // integer XY (8,8), alpha 1
        0xf0000700, 0x00000400, 0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    constexpr Word filtered[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e000000, 0x7e0202ff, 0x3e000000,
        0xf09c0f00, 0x00400400, 0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    if (sampled) WriteGuestGcn(memory, load_shader, filtered);
    else WriteGuestGcn(memory, load_shader, load);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr auto cpu_image = kViewStart + kViewBytes;
    constexpr Word packed = (15u << 6) | (((14u << 5) | 16u) << 22); // (1,0,0.75)
    std::array<Word, 6 * kExtent * kExtent> sample;
    sample.fill(packed);
    ARMGT_CHECK(memory.WriteDirect(cpu_image, sample.data(), sizeof(sample)));
    enum class Mode { Cpu, Warm, Direct, Missing, Shifted, MissingInterior };
    const auto commands = [&](Word base, Word last, Mode mode, bool self = false) {
        auto dcb = Commands(0, sampled ? Input::Sample : Input::Load);
        auto target = std::ranges::find(dcb, 0x318u);
        auto fragment = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(target != dcb.end() && fragment != dcb.end());
        const bool gpu = mode != Mode::Cpu && mode != Mode::Warm;
        const auto texture = (gpu ? kViewStart : cpu_image) + (mode == Mode::Shifted ? 256u : 0u);
        fragment[2] = Word(load_shader >> 8);
        fragment[6] = Word(texture >> 8);
        fragment[7] = (6u << 20) | (7u << 26);
        fragment[8] = (kExtent - 1u) | ((kExtent - 1u) << 14);
        fragment[9] = (13u << 28) | (13u << 20) | 0xfacu;
        fragment[10] = 5u | ((kExtent - 1u) << 13);
        fragment[11] = base | (last << 13);
        if (mode == Mode::Cpu) return dcb;
        const auto pos = target - dcb.begin();
        const auto split = fragment - dcb.begin();
        std::vector<Word> cmd;
        // Start with the highest layer. Only the first visible slice has
        // red=1, all siblings have red=0.25.
        for (Word l = last + 1; l-- > base;) {
            if (mode == Mode::Missing && l == last) continue;
            if (mode == Mode::MissingInterior && l == base + 1) continue;
            const auto start = cmd.size();
            cmd.insert(cmd.end(), dcb.begin(), dcb.begin() + split);
            auto first = cmd.begin() + start;
            first[8] = Word((l == base ? kSeedAddress : kFragmentAddress) >> 8);
            first[pos + 1] = Word(kViewStart >> 8);
            first[pos + 4] = l | (l << 13);
            first[pos + 5] = 0x718u;
            first[pos + 6] = 13u;
        }
        if (!self) cmd.insert(cmd.end(), target - 1, target + 7);
        cmd.insert(cmd.end(), fragment, dcb.end());
        return cmd;
    };

    const auto ref = DrawCommandsUntilReady(backend, memory, 0xff00bfffu, commands(0, 5, Mode::Cpu));
    const auto area = std::count(ref.begin(), ref.end(), 0xff00bfffu);
    ARMGT_CHECK(area > 0 && area < std::ssize(ref));
    const auto* flag = std::getenv("ARMGT_DIRECT_ARRAY_COLOR");
    const bool enabled = flag && !std::strcmp(flag, "1");
    constexpr Word rotated = (((14u << 6) | 32u) << 11) | ((15u << 5) << 22);
    // Only the independent CPU warmup may retry. Prove the producer of
    // every layer via DMA, then issue each GPU case once with stale CPU
    // memory. Feedback must sample the old texels before rotating channels.
    const auto check = [&](Word first, Mode mode, bool self) {
        const auto addr = self ? kViewStart + sizeof(Pixels) * first : kScanoutAddress;
        const auto wanted = mode == Mode::Warm || (enabled && mode == Mode::Direct);
        const auto expected = self ? (wanted ? rotated : packed) : (wanted ? 0xff00bfffu : 0u);
        const auto dcb = commands(first, 5, mode, self);
        const std::array dma{
            0xc0055000u,         0u, Word(addr), Word(addr >> 32), Word(kReadback), Word(kReadback >> 32),
            Word(sizeof(Pixels))};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        do {
            std::array<Word, 6 * kExtent * kExtent> zero{};
            for (auto [address, n] :
                 {std::pair{kViewStart, sizeof(zero)}, std::pair{kScanoutAddress, sizeof(Pixels)}}) {
                backend.NotifyGuestWrite(address, n);
                ARMGT_CHECK(memory.WriteDirect(address, zero.data(), n));
            }
            backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
            Pixels stale{};
            ARMGT_CHECK(memory.ReadSubresource(kViewStart + first * sizeof(Pixels), stale.data(),
                                               sizeof(stale), nullptr));
            ARMGT_CHECK(std::ranges::all_of(stale, [](auto x) { return !x; }));
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels pixels{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
            const auto colored = std::count(pixels.begin(), pixels.end(), expected);
            const auto empty = std::count(pixels.begin(), pixels.end(), 0u);
            const bool okay = self     ? (colored == area && colored + empty == std::ssize(pixels))
                              : wanted ? pixels == ref
                                       : empty == std::ssize(pixels);
            bool produced = true;
            if (mode == Mode::Warm && !self) {
                for (Word l = first; l < 6; ++l) {
                    const auto source = kViewStart + l * sizeof(Pixels);
                    auto read = dma;
                    read[2] = Word(source);
                    read[3] = Word(source >> 32);
                    backend.SubmitGfx(read.data(), read.size(), nullptr, 0);
                    backend.SynchronizeGuestMemory();
                    Pixels proof{};
                    ARMGT_CHECK(memory.ReadNonFaulting(kReadback, proof.data(), sizeof(proof)));
                    constexpr auto sibling = (13u << 6) | (((14u << 5) | 16u) << 22);
                    if (std::count(proof.begin(), proof.end(), l == first ? packed : sibling) != area) {
                        produced = false;
                        break;
                    }
                }
            }
            if (okay && produced) return;
            if (mode == Mode::Warm && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                continue;
            }
            std::fprintf(stderr,
                         "Array verification first=%u mode=%d self=%d enabled=%d wanted=%x area=%ld "
                         "matched=%ld empty=%ld\n",
                         first, int(mode), self, enabled, expected, long(area), long(colored), long(empty));
            ARMGT_CHECK(false);
        } while (true);
    };
    for (Word first = 0; first < 6; ++first)
        for (bool self : {false, true}) {
            check(first, Mode::Warm, self);
            check(first, Mode::Direct, self);
            check(first, Mode::Shifted, self);
            if (first < 5) check(first, Mode::Missing, self);
            if (first < 4) check(first, Mode::MissingInterior, self);
        }
    // Cross-frame retained Texture2DArray: produce slices in frame 1, close
    // frame via a distinct flip slot, then sample in frame 2 (both separate
    // target and self-feedback).
    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kOtherImage, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);
    for (Word first : {0u, 2u})
        for (bool self : {false, true}) {
            auto dcb = commands(first, 5, Mode::Direct, self);
            const auto frag = std::ranges::find(dcb, 0xc0107600u) - dcb.begin();
            const auto split = self ? frag : frag - 8;
            std::array<Word, 6 * kExtent * kExtent> zero{};
            for (auto [address, n] :
                 {std::pair{kViewStart, sizeof(zero)}, std::pair{kScanoutAddress, sizeof(Pixels)}}) {
                backend.NotifyGuestWrite(address, n);
                ARMGT_CHECK(memory.WriteDirect(address, zero.data(), n));
            }
            backend.SubmitGfx(dcb.data(), split, nullptr, 0);
            auto flip_slot = commands(0, 5, Mode::Cpu);
            std::ranges::find(flip_slot, 0x318u)[1] = Word(kOtherImage >> 8);
            backend.SubmitGfx(flip_slot.data(), flip_slot.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
            const auto visible_addr = kViewStart + first * sizeof(Pixels);
            const auto visible_bytes = (6 - first) * sizeof(Pixels);
            ARMGT_CHECK(memory.IsRangeFullyGpuWritten(visible_addr, visible_bytes));
            std::vector<Word> consumer;
            if (self) {
                auto tmpl = commands(0, 5, Mode::Cpu);
                auto t = std::ranges::find(tmpl, 0x318u);
                ARMGT_CHECK(t != tmpl.end());
                t[1] = Word(kViewStart >> 8);
                t[4] = first | (first << 13);
                t[5] = 0x718u;
                t[6] = 13u;
                consumer.insert(consumer.end(), t - 1, t + 7);
            }
            consumer.insert(consumer.end(), dcb.begin() + split, dcb.end());
            backend.SubmitGfx(consumer.data(), consumer.size(), nullptr, 0);
            const auto addr = self ? visible_addr : kScanoutAddress;
            const std::array dma{
                0xc0055000u, 0u, Word(addr), Word(addr >> 32), Word(kReadback), Word(kReadback >> 32),
                Word(sizeof(Pixels))};
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels pixels{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
            const auto expected = self ? (enabled ? rotated : packed) : (enabled ? 0xff00bfffu : 0u);
            const auto colored = std::count(pixels.begin(), pixels.end(), expected);
            const auto empty = std::count(pixels.begin(), pixels.end(), 0u);
            const bool ok = self ? (colored == area && colored + empty == std::ssize(pixels))
                                 : (enabled ? pixels == ref : empty == std::ssize(pixels));
            if (!ok) {
                const auto nz = std::ranges::find_if(pixels, [](Word w) { return w != 0; });
                std::fprintf(stderr,
                             "Retained array FAIL sampled=%d first=%u self=%d enabled=%d expected=%08x "
                             "area=%ld colored=%ld empty=%ld sample_nz=%08x\n",
                             sampled, first, self, enabled, expected, long(area), long(colored), long(empty),
                             nz == pixels.end() ? 0u : *nz);
            }
            ARMGT_CHECK(ok);
        }
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct array color loads, feedback, missing siblings and shifted controls");
}

void CheckDirectBgr10Source(DirectMetalBackend& backend, GuestMemoryMap& memory, const auto& commands) {
    // R=1, G=0, B=0.75, A=1 written as BGR10A2. An RGB10A2 read sees
    // the same bytes with R/B exchanged. The fragment rotates GBRA.
    constexpr Word source = (3u << 30) | (1023u << 20) | 767u;
    constexpr Word rotated = (3u << 30) | (1023u << 10) | 767u;
    const auto* flag = std::getenv("ARMGT_DIRECT_BGR10_COLOR");
    const bool enabled = flag && !std::strcmp(flag, "1");
    const auto draw = [&](bool self, Word pitch, bool cpu, bool shifted = false) {
        const auto address = self ? kScanoutAddress : kSecondAddress;
        auto dcb = commands(self, address, pitch);
        auto target = std::ranges::find(dcb, 0x318u);
        auto frag = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(target != dcb.end() && frag != dcb.end());
        target[5] = 0x8824u;
        frag[6] = Word(((cpu ? kImage : address) + (shifted ? 256u : 0u)) >> 8);
        frag[7] = 9u << 20;
        return dcb;
    };
    Pixels pixels{};
    pixels.fill(source);
    backend.NotifyGuestWrite(kImage, sizeof(pixels));
    ARMGT_CHECK(memory.WriteDirect(kImage, pixels.data(), sizeof(pixels)));
    auto seed = draw(true, 0, true);
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto before = DrawCommandsUntilReady(backend, memory, source, seed);
    constexpr std::array dma{0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
                             Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const Pixels zero{};
    for (bool self : {false, true}) {
        const auto reference = DrawCommandsUntilReady(backend, memory, self ? rotated : 0xff00ffbfu,
                                                       draw(self, 0, true));
        ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, self ? rotated : 0xff00ffbfu,
                                          draw(self, kExtent, true)) == reference);
        for (auto [pitch, shifted] : std::array{std::pair{0u, false}, std::pair{Word(kExtent), false},
                                               std::pair{0u, true}, std::pair{48u, false}}) {
            for (auto address : {kScanoutAddress, kSecondAddress}) {
                backend.NotifyGuestWrite(address, sizeof(zero));
                ARMGT_CHECK(memory.WriteDirect(address, zero.data(), sizeof(zero)));
            }
            const auto dcb = draw(self, pitch, false, shifted);
            backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
            Word stale = ~0u;
            const auto texel = pitch ? 12 * kExtent + 6 : 8 * kExtent + 8;
            ARMGT_CHECK(memory.ReadSubresource((self ? kScanoutAddress : kSecondAddress) + texel * 4,
                                               &stale, sizeof(stale), nullptr) && stale == 0);
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
            const bool wanted = enabled && !shifted && pitch != 48;
            ARMGT_CHECK(pixels == (wanted ? reference : self ? before : zero));
        }
    }
    std::puts("[PASS] Direct BGR10A2 source, crop, feedback, shifted and pitch controls");
}

void RunDirectArchivedColor() {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    // Rotate GBRA so the result distinguishes each sampled HDR format from the seed.
    constexpr Word sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3ec00000,
        0xf0800f00, 0x00400400, 0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    WriteGuestGcn(memory, kFragmentAddress, sample);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto seed = Commands(0, Input::Sample);
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto* flag = std::getenv("ARMGT_DIRECT_ARCHIVED_COLOR");
    const bool enabled = flag && !std::strcmp(flag, "1");
    std::size_t iteration = 0;
    const auto page = [&] {
        ARMGT_CHECK((iteration + 1) * kPs4PageSize <= 2 * kViewBytes);
        return kViewStart + kPs4PageSize * iteration++;
    };
    enum class Mode { Valid, BadPitch, Newer, Active };
    for (const Word format : {6u, 2u, 7u, 12u}) {
        const Word read = format == 2 ? 0xff0000ffu : 0xff00bfffu;
        const Word bytes = kExtent * kExtent * (format == 2 ? 2 : format == 12 ? 8 : 4);
        const auto producer = [&](std::uint64_t address) {
            auto dcb = seed;
            const auto p = std::ranges::find(dcb, 0x318u);
            ARMGT_CHECK(p != dcb.end());
            p[1] = Word(address >> 8);
            p[3] = 31u; // 32x64 backing, only the upper 32 rows are sampled.
            p[5] = 0x700u | (format << 2) | (format == 7 ? 0x1000u : 0u);
            p[6] = 13u; // Thin1D
            return dcb;
        };
        const auto consume = [&](std::uint64_t address, Mode mode) {
            auto dcb = Commands(0, Input::Sample);
            const auto p = std::ranges::find(dcb, 0xc0107600u);
            ARMGT_CHECK(p != dcb.end());
            const auto width = mode == Mode::BadPitch ? kExtent - 8 : kExtent;
            p[6] = Word(address >> 8);
            p[7] = (format << 20) | (7u << 26);
            p[8] = (width - 1) | ((kExtent - 1) << 14);
            const Word swizzle = format == 12 ? 0xfacu : format == 7 ? 0x32eu : format == 6 ? 0x3acu : 0x204u;
            p[9] = 0x90d00000u | swizzle;
            p[10] = (width - 1) << 13;
            return dcb;
        };
        const auto source = page();
        auto warm = producer(source);
        const auto same = consume(source, Mode::Valid);
        warm.insert(warm.end(), same.begin(), same.end());
        const auto reference = DrawCommandsUntilReady(backend, memory, read, warm);
        if (format == 2) {
            // The R16 reader may use a fresh render after a DMA fill. A later
            // overlapping fill supersedes that source, even in one submission.
            enum class Fill { Before, Adjacent, After };
            for (const auto when : {Fill::Before, Fill::Adjacent, Fill::After}) {
                const auto address = page();
                const auto dst = address + (when == Fill::Adjacent ? 2 * bytes : 0);
                const std::array fill{0xc0055000u, 2u << 29, 0u, 0u, Word(dst), Word(dst >> 32), 2 * bytes};
                auto dcb = seed;
                if (when == Fill::Before) dcb.insert(dcb.end(), fill.begin(), fill.end());
                const auto render = producer(address);
                dcb.insert(dcb.end(), render.begin(), render.end());
                if (when != Fill::Before) dcb.insert(dcb.end(), fill.begin(), fill.end());
                const auto reader = consume(address, Mode::Valid);
                dcb.insert(dcb.end(), reader.begin(), reader.end());
                backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
                constexpr std::array dma{
                    0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
                    Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
                backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
                backend.SynchronizeGuestMemory();
                ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
                Pixels actual{};
                ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
                if (when == Fill::After) {
                    ARMGT_CHECK(actual != reference);
                    Pixels cleared{};
                    ARMGT_CHECK(memory.ReadNonFaulting(address, cleared.data(), sizeof(cleared)));
                    ARMGT_CHECK(std::ranges::count(cleared, 0u) == cleared.size());
                } else {
                    ARMGT_CHECK(actual == reference);
                }
            }
        }
        for (auto mode : {Mode::Valid, Mode::BadPitch, Mode::Newer, Mode::Active}) {
            const auto address = page();
            auto dcb = producer(address);
            const auto rebind = [&](Word offset) {
                auto replace = seed;
                std::ranges::find(replace, 0x318u)[1] = Word((address + offset) >> 8);
                dcb.insert(dcb.end(), replace.begin(), replace.end());
            };
            // Normally only the unsampled suffix changes owners. A competing
            // write to the sampled prefix must block the old archive even
            // after the competing writer itself has been rebound.
            // Straddle the sampled boundary with the 4 KiB competing draw.
            if (mode == Mode::Newer || mode == Mode::Active)
                rebind(bytes - std::min<Word>(bytes / 2, sizeof(Pixels) / 2));
            if (mode != Mode::Active) rebind(bytes);
            const auto next = consume(address, mode);
            dcb.insert(dcb.end(), next.begin(), next.end());
            backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
            constexpr std::array dma{
                0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
                Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            Pixels actual{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
            const auto& expected = enabled && mode == Mode::Valid ? reference : seeded;
            if (actual != expected)
                std::fprintf(stderr, "Archived color mode=%u format=%u expected=%08x actual=%08x error=%s\n",
                             unsigned(mode), format, expected[264], actual[264], backend.LastError().c_str());
            ARMGT_CHECK(actual == expected);
        }
    }
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct archived R16F, RGBA16F and packed HDR, pitch, newer archive and active overlaps");
}

void RunDirectCmask() {
    const auto* enabled = std::getenv("ARMGT_DIRECT_FLOAT_TARGETS");
    if (!enabled || std::strcmp(enabled, "1")) return;
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    std::array<Word, 64 * 64> image;
    image.fill(0xff0000ffu);
    ARMGT_CHECK(memory.WriteDirect(kImage, image.data(), sizeof(image)));
    // Rotate sampled red to blue to distinguish the draw from the red clear.
    constexpr Word sample[]{
        0xbeeb03ffu, 0, 0x7e000280u, 0x7e020280u, 0xf0800f00u, 0x00400400u,
        0xbf8c0000u, 0x5e000d05u, 0x5e020f04u, 0xf8001c0fu, 0x100u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kFragmentAddress, sample);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = false;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr Word bytes = 128u * 64u * 4u;
    constexpr auto color = kViewStart, mask = color + bytes, readback = mask + kPs4PageSize;
    auto packet = Commands(0, Input::Sample);
    const auto seed = std::ranges::find(packet, 0xc0033500u);
    ARMGT_CHECK(seed != packet.end());
    packet.erase(seed, seed + 5);
    packet.insert(packet.end() - 5, {
        0xc00d6900u, 0x318u, Word(color >> 8), 15u, 127u, 0u, 0x42718u, 0x1ceu, 0u,
        Word(mask >> 8), 0u, 0u, 0u, 0x3c0u, 0u, 0xc0001000u, 128u | (64u << 16),
        0xc0016900u, 0x1c5u, 4u, 0xc0026900u, 0x8eu, 0xfu, 7u, 0xc0016900u, 0x203u, 0x10u});
    constexpr std::array dma{0xc0055000u, 0u, Word(color), Word(color >> 32),
                             Word(readback), Word(readback >> 32), bytes};
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(8);
    for (;;) {
        // Force a real CPU metadata publication on the first ready draw.
        std::array<Word, 32> metadata{};
        backend.NotifyGuestWrite(mask, sizeof(metadata));
        ARMGT_CHECK(memory.WriteDirect(mask, metadata.data(), sizeof(metadata)));
        const auto before = backend.GetTelemetry().command_buffers_submitted;
        const auto cursor = memory.RendererWriteSequence();
        backend.SubmitGfx(packet.data(), packet.size(), nullptr, 0);
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        ARMGT_CHECK(memory.ReadNonFaulting(mask, metadata.data(), sizeof(metadata)));
        if (metadata.front()) {
            ARMGT_CHECK(std::ranges::count(metadata, ~0u) == metadata.size());
            ARMGT_CHECK(backend.GetTelemetry().command_buffers_submitted == before + 1);
            ARMGT_CHECK(memory.WrittenSince(cursor, {mask, sizeof(metadata)}));
            break;
        }
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    std::array<Word, bytes / 4> out{};
    ARMGT_CHECK(memory.ReadNonFaulting(readback, out.data(), sizeof(out)));
    const auto red = std::ranges::count(out, 0x3c0u), blue = std::ranges::count(out, 0x78000000u);
    ARMGT_CHECK(red && blue && red + blue == out.size());
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct indexed image draw after a single HDR CMASK expansion");
}

void RunDirectVertexMip(bool pair = false) {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    auto fetch = direct::tests::FetchWords();
    fetch.front() &= ~255u;
    fetch[3] = 0x80020800u; // position XY, sample level Z -> v8:v10
    ARMGT_CHECK(memory.WriteDirect(kFetch, fetch.data(), fetch.size() * sizeof(Word)));
    constexpr Word vs[]{
        0xbeeb03ffu, 0, 0xbe802100u, 0x7e080280u, 0x7e0a02f2u,
        0xf80008cfu, 0x05040908u, 0xf800020fu, 0x040a0908u, 0xbf810000u,
    };
    constexpr Word ps[]{
        0xbeeb03ffu, 0, 0xc8080200u, 0xc8090201u, // PARAM0.Z -> v2
        0x7e0002ffu, 0x3e800000u, 0x7e0202ffu, 0x3e800000u,
        0x7e0e02f2u, 0xf0900700u, 0x00400400u,
        0xbf8c0000u, 0x5e000d05u, 0x5e020f04u, 0xf8001c0fu, 0x100u, 0xbf810000u,
    };
    // A two-triangle downsample exports PARAM1.Z. Its D2 source has an
    // ignored encoded slice, deliberately different from levels 0 and 2.
    constexpr Word pair_vs[]{
        0xbeeb03ffu, 0, 0xbe802100u, 0x7e080280u, 0x7e0a02f2u,
        0xf80008cfu, 0x05040908u, 0xf800020fu, 0x04040908u, 0xf800021fu, 0x040a0908u, 0xbf810000u,
    };
    constexpr Word pair_ps[]{
        0xbeeb03ffu, 0, 0xc80c0600u, 0xc80d0601u, // PARAM1.Z -> v3
        0x7e0002ffu, 0x3e800000u, 0x7e0202ffu, 0x3e800000u,
        0x7e0402f2u, 0x7e044702u, 0xf0904f00u, 0x00400400u,
        0xbf8c0000u, 0x5e000d05u, 0x5e020f04u, 0xf8001c0fu, 0x100u, 0xbf810000u,
    };
    WriteGuestGcn(memory, kTriangleVs, pair ? std::span<const Word>(pair_vs) : std::span<const Word>(vs));
    WriteGuestGcn(memory, kFragmentAddress, pair ? std::span<const Word>(pair_ps) : std::span<const Word>(ps));
    constexpr auto table = kGuestBase + 0x800;
    const Word count = pair ? 6 : 4;
    const Word descriptor[]{Word(table), Word(table >> 32) | (16u << 16), count, 0x20077facu};
    ARMGT_CHECK(memory.WriteDirect(kVertexTable, descriptor, sizeof(descriptor)));
    std::array<float, 24> vertices{-1,-1,0,1, 1,-1,0,1, 1,1,0,1, -1,1,0,1, -1,-1,0,1, 1,1,0,1};
    constexpr std::array<Word, 8> image{
        Word(kViewStart >> 8), (6u << 20) | (7u << 26), 31u | (31u << 14),
        (9u << 28) | (13u << 20) | (2u << 16) | 0xfacu, 31u << 13,
    };
    const auto decoded = DecodeMetalGuestTexture(image, MetalGuestTextureFormat::Rg11b10Float,
                                                  MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(decoded && decoded->mips.size() == 3);
    for (Word l = 0; l != 3; ++l) {
        const auto& m = decoded->mips[l];
        std::vector<Word> color(m.guest_slice_bytes / 4, ((15u - l) << 6) | (((14u << 5) | 16u) << 22));
        ARMGT_CHECK(memory.WriteDirect(kViewStart + m.guest_offset, color.data(), m.guest_slice_bytes));
    }
    auto dcb = Commands(0, Input::Sample);
    const auto draw = std::ranges::find(dcb, 0xc0033500u);
    ARMGT_CHECK(draw != dcb.end());
    dcb.erase(draw, draw + 5);
    dcb.resize(dcb.size() - 5);
    const auto fragment = std::ranges::find(dcb, 0xc0107600u);
    ARMGT_CHECK(fragment != dcb.end());
    std::ranges::copy(image, fragment + 6);
    fragment[16] = 1u << 26; // nearest mip
    dcb.insert(dcb.end(), {
        0xc0087600u, 0x48u, Word(kTriangleVs >> 8), Word(kTriangleVs >> 40), 0x43u, 8u,
        Word(kFetch), Word(kFetch >> 32), Word(kVertexTable), Word(kVertexTable >> 32),
        0xc0017900u, 0x242u, pair ? 4u : 5u, 0xc0016900u, 0x1c5u, 4u,
        0xc0026900u, 0x191u, 0u, 1u,
        0xc0026900u, 0x1b3u, pair ? 1u : 2u, pair ? 1u : 2u,
        0xc0016900u, 0x1b6u, pair ? 2u : 1u, 0xc0012d00u, count, 2u,
    });
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto on = [](const char* name) {
        const auto* flag = std::getenv(name);
        return flag && !std::strcmp(flag, "1");
    };
    const bool enabled = on("ARMGT_DIRECT_MIP_VIEW") && on("ARMGT_DIRECT_MIP_CHAIN") &&
                         on("ARMGT_DIRECT_VERTEX_MIP") && on("ARMGT_DIRECT_DENSE_RANGES");
    const auto set_level = [&](float lod, float last) {
        for (unsigned v = 0; v < count; ++v) vertices[4 * v + 2] = v + 1 == count ? last : lod;
        backend.NotifyGuestWrite(table, sizeof(vertices));
        ARMGT_CHECK(memory.WriteDirect(table, vertices.data(), sizeof(vertices)));
    };
    constexpr std::array<Word, 3> wanted{0xff00bfffu, 0xff00bf80u, 0xff00bf40u};
    for (unsigned l = 0; l < 3; ++l) {
        set_level(l, l);
        const auto out = DrawCommandsUntilReady(backend, memory, wanted[l], dcb);
        ARMGT_CHECK(std::ranges::count(out, wanted[l]) == out.size());
    }
    constexpr std::array dma{0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
                             Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const Pixels zero{};
    enum Mode { Exact, Varying, Fraction, Active, Sampler, Changed };
    for (auto mode : {Exact, Varying, Fraction, Active, Sampler, Changed}) {
        for (unsigned l = 0; l < 3; ++l) {
            const float value = mode == Fraction ? l + 0.25f : float(l);
            set_level(value, mode == Varying ? (l + 1) % 3 : value);
            auto packet = dcb;
            if (mode == Sampler) std::ranges::find(packet, 0xc0107600u)[16] = (1u << 26) | 0x100u;
            const auto bad = kViewStart + decoded->mips[mode == Active ? l : (l + 1) % 3].guest_offset;
            backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
            ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
            memory.MarkGpuWritten(bad, 1);
            backend.SubmitGfx(packet.data(), packet.size(), nullptr, 0);
            memory.ClearSubresourceGpuWritten(bad, 1);
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels out{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
            const auto expected = enabled && (mode == Exact || mode == Changed) ? wanted[l] : 0;
            if (std::ranges::count(out, expected) != out.size())
                std::fprintf(stderr, "Mip mismatch vertex mode=%u level=%u enabled=%u got=%08x wanted=%08x\n",
                             unsigned(mode), l, enabled, out[264], expected);
            ARMGT_CHECK(std::ranges::count(out, expected) == out.size());
        }
    }
    // Build an aliased HDR chain. L0 starts on the CPU. The first draw
    // writes L1, then the second draw must sample that GPU write to write
    // L2. A stale selection or any skipped pass changes the final image.
    if (on("ARMGT_DIRECT_FLOAT_TARGETS")) {
        constexpr auto address = kViewStart + 2 * kPs4PageSize;
        const auto start = [&](unsigned l) { return address + decoded->mips[l].guest_offset; };
        auto hdr = dcb;
        const auto f = std::ranges::find(hdr, 0xc0107600u);
        ARMGT_CHECK(f != hdr.end());
        f[6] = Word(address >> 8);
        f[7] = (7u << 20) | (7u << 26);
        f[9] = (f[9] & ~0xfffu) | 0x32eu;
        const auto writer = [&](unsigned l) {
            auto cmd = hdr;
            const auto& m = decoded->mips[l];
            const auto p = std::ranges::find(cmd, 0x318u);
            ARMGT_CHECK(p != cmd.end());
            p[1] = Word(start(l) >> 8);
            p[2] = m.pitch_blocks / 8 - 1;
            p[3] = Word(m.guest_slice_bytes / 256 - 1);
            p[5] = 0x4171cu;
            p[6] = 13;
            cmd.insert(cmd.end() - 3, {0xc0026900u, 0x8eu, 0xffu, 7u, 0xc0016900u, 0x203u, 0x10u});
            return cmd;
        };
        const auto parent0 = writer(0), child1 = writer(1), child2 = writer(2);
        hdr.insert(hdr.end() - 3, {0xc0016900u, 0x203u, 0u});
        Pixels source;
        source.fill((15u << 27) | ((14u << 5) | 16u)); // R=1 G=0 B=.75
        const auto reset = [&] {
            backend.NotifyGuestWrite(address, decoded->GuestReadBytes());
            ARMGT_CHECK(memory.WriteDirect(address, source.data(), sizeof(source)));
            ARMGT_CHECK(memory.WriteDirect(start(1), zero.data(), decoded->mips[1].guest_slice_bytes));
            ARMGT_CHECK(memory.WriteDirect(start(2), zero.data(), decoded->mips[2].guest_slice_bytes));
            backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
            ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
        };
        reset();
        set_level(0, 0);
        const auto first = DrawCommandsUntilReady(backend, memory, wanted[0], hdr);
        ARMGT_CHECK(std::ranges::count(first, wanted[0]) == first.size());
        for (unsigned attempt = 0; attempt < 64; ++attempt) {
            reset();
            set_level(0, 0);
            backend.SubmitGfx(child1.data(), child1.size(), nullptr, 0);
            set_level(1, 1);
            backend.SubmitGfx(child2.data(), child2.size(), nullptr, 0);
            set_level(2, 2);
            backend.SubmitGfx(hdr.data(), hdr.size(), nullptr, 0);
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels out{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
            if (!enabled) {
                ARMGT_CHECK(std::ranges::count(out, 0xff000000u) == out.size());
                break;
            }
            if (std::ranges::count(out, 0xffff00bfu) == out.size()) break;
            if (attempt == 63)
                std::fprintf(stderr, "Mip mismatch GPU child got=%08x\n", out[264]);
            ARMGT_CHECK(attempt != 63);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (enabled && on("ARMGT_DIRECT_REBOUND_COLOR")) {
            // Make L0 a live GPU color. Replacing a shifted, dirty black L1
            // publishes a write disjoint from L0 during target preparation.
            // Both the original CPU storage and the replaced color are black.
            constexpr auto white_base = kViewStart + 4 * kPs4PageSize;
            constexpr auto black_base = white_base + kPs4PageSize;
            Pixels white;
            white.fill((15u << 27) | (15u << 17) | (15u << 6));
            ARMGT_CHECK(memory.WriteDirect(white_base, white.data(), sizeof(white)));
            ARMGT_CHECK(memory.WriteDirect(black_base, zero.data(), sizeof(zero)));
            source.fill(0);
            reset();
            set_level(0, 0);
            auto parent = parent0;
            std::ranges::find(parent, 0xc0107600u)[6] = Word(white_base >> 8);
            // The parent can need a separate asynchronous pipeline. Warm it
            // through a read of L0, then restore black CPU backing for the test.
            auto warm = parent;
            warm.insert(warm.end(), hdr.begin(), hdr.end());
            const auto warm_out = DrawCommandsUntilReady(backend, memory, 0xffffffffu, warm);
            ARMGT_CHECK(std::ranges::count(warm_out, 0xffffffffu) == warm_out.size());
            // One shifted L1, then three distinct 8x8 writes inside L1.
            // A fourth publication exceeds the bound: scanout stays untouched.
            for (Word count : {1u, 3u, 4u}) {
                reset();
                set_level(0, 0);
                backend.SubmitGfx(parent.data(), parent.size(), nullptr, 0);
                auto prior = count == 1 ? child1 : child2;
                std::ranges::find(prior, 0xc0107600u)[6] = Word(black_base >> 8);
                for (Word i = 0; i < count; ++i) {
                    std::ranges::find(prior, 0x318u)[1] = Word(start(1) >> 8) + (i + 1) % 4;
                    backend.SubmitGfx(prior.data(), prior.size(), nullptr, 0);
                }
                const auto writes = memory.RendererWriteSequence();
                backend.SubmitGfx(child1.data(), child1.size(), nullptr, 0);
                ARMGT_CHECK(memory.RendererWriteSequence() == writes + count);
                ARMGT_CHECK(!memory.WrittenSince(writes, {address, decoded->mips.front().guest_slice_bytes}));
                ARMGT_CHECK(memory.WrittenSince(writes, {start(1) + 256, 1}));
                ARMGT_CHECK(memory.IsSubresourceGpuWritten(start(1) + 256, 1));
                set_level(1, 1);
                backend.SubmitGfx(hdr.data(), hdr.size(), nullptr, 0);
                backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
                backend.SynchronizeGuestMemory();
                Pixels out{};
                ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
                ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
                ARMGT_CHECK(std::ranges::count(out, count <= 3 ? 0xffffffffu : 0u) == out.size());
            }
        }
    }
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts(pair ? "[PASS] Direct two-triangle vertex-selected mip, DA and sixth vertex controls" :
                     "[PASS] Direct vertex-selected mip, immutable fan and stale sibling controls");
}

void RunDirectCpuMipTarget() {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    // Explicit LOD zero on plain D2. The destination is L3 of the same
    // CPU-owned 256x256 allocation, with no preceding GPU producer.
    constexpr Word code[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3e800000,
        0x7e0402f2, 0x7e060280, 0xf0904f00, 0x00400400,
        0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    WriteGuestGcn(memory, kFragmentAddress, code);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    std::vector<Word> top(256 * 256, 0xffbf0040u);
    ARMGT_CHECK(memory.WriteDirect(kViewStart, top.data(), top.size() * sizeof(Word)));
    constexpr auto target = kViewStart + (256u * 256 + 128u * 128 + 64u * 64) * sizeof(Word);
    auto draw = Commands(0, Input::Sample);
    const auto t = std::ranges::find(draw, 0x318u);
    const auto f = std::ranges::find(draw, 0xc0107600u);
    ARMGT_CHECK(t != draw.end() && f != draw.end());
    t[5] = 0x28u;
    f[6] = Word(kViewStart >> 8);
    f[8] = 255u | (255u << 14);
    f[9] |= 3u << 16;
    f[16] = 1u << 26;
    const auto reference = DrawCommandsUntilReady(backend, memory, 0xff40bf00u, draw);
    ARMGT_CHECK(std::ranges::count(reference, 0xff40bf00u) == 192);
    const auto on = [](const char* name) {
        const auto* flag = std::getenv(name);
        return flag && !std::strcmp(flag, "1");
    };
    const bool enabled = on("ARMGT_DIRECT_MIP_VIEW") && on("ARMGT_DIRECT_MIP_CHAIN") &&
                         on("ARMGT_DIRECT_CPU_MIP_TARGET");
    enum Mode { Shifted, WrongPitch, Untracked, Exact };
    for (auto mode : {Shifted, WrongPitch, Untracked, Exact}) {
        const auto dest = target + (mode == Shifted ? 256u : 0u);
        const auto pitch = mode == WrongPitch ? 48u : 32u;
        auto dcb = draw;
        dcb.insert(dcb.begin() + (f - draw.begin()), {
            0xc0066900u, 0x318u, Word(dest >> 8), pitch / 8 - 1, pitch / 2 - 1, 0u, 0x28u, 8u,
        });
        const Pixels zero{};
        backend.NotifyGuestWrite(dest, sizeof(zero));
        ARMGT_CHECK(memory.WriteDirect(dest, zero.data(), sizeof(zero)));
        if (mode == Untracked) memory.MarkGpuWritten(target - 1, 1);
        backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        if (mode == Untracked) memory.ClearSubresourceGpuWritten(target - 1, 1);
        const std::array dma{0xc0055000u, 0u, Word(dest), Word(dest >> 32),
                             Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
        Pixels out{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
        const auto& wanted = enabled && mode == Exact ? reference : zero;
        if (out != wanted)
            std::fprintf(stderr, "Mip mismatch CPU target mode=%d enabled=%d got=%08x wanted=%08x\n",
                         int(mode), enabled, out[264], wanted[264]);
        ARMGT_CHECK(out == wanted);
    }
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct CPU child mip feedback, shifted, wrong pitch and stale sibling controls");
}

void RunDirectMipChain() {
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    constexpr auto cpu_image = kViewStart + kViewBytes;
    constexpr auto shader = kGuestBase + 0x900;
    constexpr Word levels = 3;
    constexpr Word packed = (15u << 6) | (((14u << 5) | 16u) << 22); // (1, 0, 0.75)
    for (Word i = 0; i < levels; ++i) {
        const Word lod = std::bit_cast<Word>(float(i));
        // Use explicit LOD, DA=1 and a nonzero ignored layer on a plain D2.
        const Word code[]{
            0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3e800000,
            0x7e0402f2, 0x7e0602ff, lod, 0xf0904f00, 0x00400400,
            0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
        };
        WriteGuestGcn(memory, shader + (i << 8), code);
    }
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    constexpr std::array<Word, 8> descriptor{
        Word(kViewStart >> 8), (6u << 20) | (7u << 26), 31u | (31u << 14),
        (9u << 28) | (13u << 20) | ((levels - 1) << 16) | 0xfacu, 31u << 13,
    };
    const auto decoded = DecodeMetalGuestTexture(descriptor, MetalGuestTextureFormat::Rg11b10Float,
                                                  MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(decoded && decoded->mips.size() == levels && decoded->GuestReadBytes() <= kViewBytes);
    std::vector<Word> original(decoded->GuestReadBytes() / 4);
    for (Word i = 0; i < levels; ++i) {
        const auto& m = decoded->mips[i];
        const Word value = packed - ((i == 1 ? 2 : i == 2 ? 1 : 0) << 6);
        std::fill_n(original.begin() + m.guest_offset / 4, m.guest_slice_bytes / 4, value);
    }
    ARMGT_CHECK(memory.WriteDirect(cpu_image, original.data(), decoded->GuestReadBytes()));
    enum class Mode { Cpu, Warm, Mixed, Gpu, Shifted };
    const auto base = [](Mode mode) { return kViewStart + static_cast<unsigned>(mode) * kPs4PageSize; };
    const auto commands = [&](Word lod, Mode mode) {
        auto dcb = Commands(0, Input::Sample);
        auto target = std::ranges::find(dcb, 0x318u);
        auto fragment = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(target != dcb.end() && fragment != dcb.end());
        fragment[2] = Word((shader >> 8) + lod);
        std::ranges::copy(descriptor, fragment + 6);
        fragment[6] = Word(((mode == Mode::Cpu || mode == Mode::Warm) ? cpu_image : base(mode)) >> 8);
        fragment[16] = 1u << 26; // nearest mip
        if (mode == Mode::Cpu) return dcb;
        const auto pos = target - dcb.begin();
        std::vector<Word> cmd;
        for (Word i = 0; i < (mode == Mode::Mixed ? 2 : levels); ++i) {
            const auto& m = decoded->mips[i];
            const auto start = cmd.size();
            cmd.insert(cmd.end(), dcb.begin(), fragment);
            auto first = cmd.begin() + start;
            first[8] = Word((i == 1 ? kFragmentAddress : kSeedAddress) >> 8);
            first[pos + 1] = Word((base(mode) + m.guest_offset) >> 8) - Word(i == 1 && mode == Mode::Shifted);
            first[pos + 2] = m.pitch_blocks / 8 - 1;
            first[pos + 3] = Word(m.guest_slice_bytes / 256 - 1);
            first[pos + 5] = 0x718u;
            first[pos + 6] = 13u;
        }
        cmd.insert(cmd.end(), target - 1, target + 7);
        cmd.insert(cmd.end(), fragment, dcb.end());
        return cmd;
    };
    const auto on = [](const char* name) {
        const auto* flag = std::getenv(name);
        return flag && !std::strcmp(flag, "1");
    };
    const bool enabled = on("ARMGT_DIRECT_MIP_CHAIN") && on("ARMGT_DIRECT_MIP_VIEW");
    std::array<Pixels, levels> ref;
    constexpr std::array<Word, levels> expected{0xff00bfffu, 0xff00bf40u, 0xff00bf80u};
    for (Word i = 0; i < levels; ++i) {
        ref[i] = DrawCommandsUntilReady(backend, memory, expected[i], commands(i, Mode::Cpu));
        ARMGT_CHECK(std::ranges::count(ref[i], expected[i]) == 192);
    }
    constexpr std::array dma{0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
                             Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const Pixels zero{};
    for (auto mode : {Mode::Warm, Mode::Mixed, Mode::Gpu, Mode::Shifted}) {
        for (Word i = 0; i < levels; ++i) {
            const auto dcb = commands(i, mode);
            const auto reset = [&] {
                auto src = original;
                std::fill_n(src.begin(), mode == Mode::Mixed ? decoded->mips.back().guest_offset / 4 : src.size(), 0u);
                backend.NotifyGuestWrite(base(mode), decoded->GuestReadBytes());
                ARMGT_CHECK(memory.WriteDirect(base(mode), src.data(), decoded->GuestReadBytes()));
                backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
                ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
            };
            if (mode == Mode::Warm) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
                do {
                    reset();
                    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, expected[i], dcb) == ref[i]);
                    const auto& m = decoded->mips[i];
                    auto source = dma;
                    source[2] = Word(base(mode) + m.guest_offset);
                    source[3] = Word((base(mode) + m.guest_offset) >> 32);
                    source[6] = Word(m.guest_slice_bytes);
                    backend.SubmitGfx(source.data(), source.size(), nullptr, 0);
                    backend.SynchronizeGuestMemory();
                    Pixels proof{};
                    ARMGT_CHECK(memory.ReadNonFaulting(kReadback, proof.data(), m.guest_slice_bytes));
                    const Word color = i == 1 ? packed - (2u << 6) : packed;
                    if (std::ranges::count(proof, color) == (192 >> (2*i))) break;
                    if (std::chrono::steady_clock::now() > deadline) {
                        std::fprintf(stderr, "Mip mismatch warm lod=%u nonzero=%ld color=%ld\n", i,
                          long(std::ranges::count_if(proof, [](Word p){return p!=0;})), long(std::ranges::count(proof, color)));
                        ARMGT_CHECK(false);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                } while (true);
                continue;
            }
            reset();
            backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
            Pixels stale{};
            ARMGT_CHECK(memory.ReadSubresource(base(mode), stale.data(), sizeof(stale), nullptr) && stale == zero);
            backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
            Pixels out{};
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
            const bool wanted = enabled && mode != Mode::Shifted;
            const auto& selected = ref[i == 2 && mode == Mode::Gpu ? 0 : i];
            if (out != (wanted ? selected : zero))
                std::fprintf(stderr, "Mip mismatch lod=%u mode=%d enabled=%d got=%08x wanted=%08x\n",
                             i, int(mode), enabled, out[8*kExtent+8], wanted ? selected[8*kExtent+8] : 0);
            ARMGT_CHECK(out == (wanted ? selected : zero));
        }
    }
    // A compute writer owns only the middle level. Verify the copy both
    // inline and after submitting the writer, plus a partial untracked tail.
    constexpr auto parent = kViewStart + 6 * kPs4PageSize;
    constexpr auto middle = parent + 4 * kPs4PageSize;
    constexpr auto tail = middle + kPs4PageSize;
    constexpr auto compute_ps = kGuestBase + 0xc00;
    constexpr auto color_ps = kGuestBase + 0xd00;
    constexpr Word compute_sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3d800000, 0x7e0202ff, 0x3d800000,
        0x7e0402f2, 0xf0900f00, 0x00400400,
        0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    constexpr Word color_sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3e800000,
        0x7e0402f2, 0x7e0e02f2, 0xf0900700, 0x00400400,
        0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    WriteGuestGcn(memory, compute_ps, compute_sample);
    WriteGuestGcn(memory, color_ps, color_sample);
    auto draw = Commands(0, Input::Sample);
    auto frag = std::ranges::find(draw, 0xc0107600u);
    ARMGT_CHECK(frag != draw.end());
    frag[2] = Word(compute_ps >> 8);
    frag[6] = Word(parent >> 8);
    frag[8] = 127u | (127u << 14);
    frag[9] |= 2u << 16;
    frag[16] = 1u << 26;
    backend.NotifyGuestWrite(middle, kPs4PageSize);
    WriteImage(memory, middle, 64);
    backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
    const auto cpu = DrawCommandsUntilReady(backend, memory, 0xff00bf40u, draw);
    auto seed = draw;
    seed.erase(std::ranges::find(seed, 0xc0107600u), seed.end());
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    const auto write = DirectComputeClear(memory, middle);
    for (bool submitted : {false, true}) for (bool hole : {false, true}) {
        backend.NotifyGuestWrite(middle, kPs4PageSize);
        WriteImage(memory, middle, 64);
        backend.SubmitGfx(write.data(), write.size(), nullptr, 0);
        ARMGT_CHECK(memory.IsRangeFullyGpuWritten(middle, kPs4PageSize));
        if (submitted) backend.SynchronizeGuestMemory();
        if (hole) memory.MarkGpuWritten(tail+sizeof(Pixels)-1, 1);
        backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
        Word stale{};
        ARMGT_CHECK(memory.ReadSubresource(middle+4*(4*64+4), &stale, 4, nullptr) && stale == 0xffbf0040u);
        if (hole) memory.ClearSubresourceGpuWritten(tail+sizeof(Pixels)-1, 1);
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        Pixels out{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, out.data(), sizeof(out)));
        const bool ok = enabled && on("ARMGT_DIRECT_COMPUTE_SOURCE") && !hole;
        for (std::size_t k = 0; k < out.size(); ++k) {
            const Word wanted = ok && cpu[k] == 0xff00bf40u ? 0u : seeded[k];
            ARMGT_CHECK(out[k] == wanted);
        }
    }
    // A linear UNORM8 producer is viewed as sRGB. Sample RGB only, keep
    // output alpha opaque and write into the formerly CPU-owned third mip.
    frag[2] = Word(color_ps >> 8);
    frag[7] |= 9u << 26;
    constexpr auto second = kViewStart + kViewBytes;
    frag[6] = Word(second >> 8);
    backend.NotifyGuestWrite(second, 6*kPs4PageSize);
    WriteImage(memory, second+4*kPs4PageSize, 255);
    DrawCommandsUntilReady(backend, memory, 0xff0085ffu, draw);
    auto t = std::ranges::find(draw, 0x318u);
    ARMGT_CHECK(t != draw.end());
    t[5] = 0x28u;
    backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
    const auto rgba = DrawCommandsUntilReady(backend, memory, 0xffff8500u, draw);
    ARMGT_CHECK(std::ranges::count(rgba, 0xffff8500u) == 192);
    auto prod = draw;
    prod.erase(std::ranges::find(prod, 0xc0107600u), prod.end());
    DrawCommandsUntilReady(backend, memory, 0xffbf00ffu, prod);
    t[1] = Word((second+4*kPs4PageSize)>>8);
    t[2] = 7u;
    t[3] = 63u;
    // Complete the 64x64 producer independently before testing the alias.
    const std::vector<Word> full_seed(draw.begin(), frag);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    auto capture = dma;
    capture[2] = Word(second+4*kPs4PageSize+(16*64+16)*4);
    capture[3] = Word((second+4*kPs4PageSize)>>32);

    do {
        backend.NotifyGuestWrite(second+4*kPs4PageSize, kPs4PageSize);
        WriteImage(memory, second+4*kPs4PageSize, 64);
        backend.SubmitGfx(full_seed.data(), full_seed.size(), nullptr, 0);
        backend.SubmitGfx(capture.data(), capture.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        Word proof{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, &proof, sizeof(proof)));
        if (proof == 0xffbf00ffu) break;
        ARMGT_CHECK(std::chrono::steady_clock::now() < deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    } while (true);
    std::array<Word, 8> dst{0xc0066900u, 0x318u, Word((second+5*kPs4PageSize)>>8), 3u, 15u, 0u, 0x28u, 8u};
    draw.insert(frag, dst.begin(), dst.end());
    backend.NotifyGuestWrite(second+4*kPs4PageSize, 2*kPs4PageSize);
    WriteImage(memory, second+4*kPs4PageSize, 64);
    ARMGT_CHECK(memory.WriteDirect(second+5*kPs4PageSize, zero.data(), sizeof(zero)));
    backend.SubmitGfx(draw.data(), draw.size(), nullptr, 0);
    auto copy = dma;
    copy[2] = Word(second+5*kPs4PageSize);
    copy[3] = Word((second+5*kPs4PageSize)>>32);
    backend.SubmitGfx(copy.data(), copy.size(), nullptr, 0);
    backend.SynchronizeGuestMemory();
    Pixels result{};
    ARMGT_CHECK(memory.ReadNonFaulting(kReadback, result.data(), sizeof(result)));
    if (result != (enabled ? rgba : zero)) std::fprintf(stderr, "Mip mismatch srgb got=%08x expected=%08x\n",
                    result[8*kExtent+8], enabled ? rgba[8*kExtent+8] : 0u);
    ARMGT_CHECK(result == (enabled ? rgba : zero));
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct explicit LOD chain, mixed ownership, shifted sibling rejection");
}

void RunDirectColorSource() {
    CheckDirectMipLayout();
    CheckDirectComputeVolumeLayout();
    GuestMemoryMap memory;
    InitializeGuest(memory, true);
    WriteImage(memory, kImage, 64);
    // Sample inside the triangle at (0.25, 0.25) and rotate RGBA to GBRA.
    // Keeping the seed draw or reading guest memory must give different colors.
    constexpr Word sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3e800000,
        0xf0800f00, 0x00400400, 0xbf8c0000, 0xf800180f, 0x07040605, 0xbf810000,
    };
    WriteGuestGcn(memory, kFragmentAddress, sample);
    // V=0.75 hits y=12 inside the triangle on the 16-row crop. Sampling
    // the original texture at the same coordinates would hit empty y=24.
    constexpr auto crop_shader = kGuestBase + 0x700;
    auto crop_sample = std::to_array(sample);
    crop_sample[5] = 0x3f400000;
    WriteGuestGcn(memory, crop_shader, crop_sample);
    // A DA instruction still supplies a third coordinate on a plain 2D
    // descriptor. Nonzero Z must not redirect this read to another layer.
    constexpr auto da_shader = kGuestBase + 0x900;
    constexpr Word da_sample[]{
        0xbeeb03ff, 0, 0x7e0002ff, 0x3e800000, 0x7e0202ff, 0x3e800000,
        0x7e0402ff, 0x3f800000, 0xf0804f00, 0x00400400, 0xbf8c0000,
        0xf800180f, 0x07040605, 0xbf810000,
    };
    WriteGuestGcn(memory, da_shader, da_sample);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    config.async_compute_execution = true;
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));

    const auto commands = [](bool self, std::uint64_t image, Word pitch = 0) {
        auto dcb = Commands(0, Input::Sample);
        const auto target = std::ranges::find(dcb, 0x318u);
        const auto fragment = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(target != dcb.end() && fragment != dcb.end());
        fragment[6] = Word(image >> 8);
        fragment[8] = (kExtent - 1) | ((kExtent - 1) << 14);
        if (pitch) {
            fragment[2] = Word(crop_shader >> 8);
            fragment[8] = 23u | (15u << 14); // 24x16 crop at the original base
            fragment[10] = (pitch - 1) << 13;
        }
        if (self || image != kImage) target[5] = 0x28u; // RGBA8 source
        if (!self && image != kImage) {
            target[1] = Word(kSecondAddress >> 8);
            // Switch to a distinct BGRA8 destination for the consumer.
            dcb.insert(fragment, {
                0xc0066900u, 0x318u, Word(kScanoutAddress >> 8), 3u, 15u, 0u, 0x828u, 8u,
            });
        }
        return dcb;
    };

    // Warm both consumer formats and the producer separately with CPU input.
    // The actual feedback tests each issue one draw pair without retries.
    const auto reference = DrawCommandsUntilReady(backend, memory, 0xff00bf40u, commands(false, kImage));
    auto producer = commands(true, kImage);
    DrawCommandsUntilReady(backend, memory, 0xff40bf00u, producer);
    producer.erase(std::ranges::find(producer, 0xc0107600u), producer.end());
    DrawCommandsUntilReady(backend, memory, 0xffbf00ffu, producer);

    DrawCommandsUntilReady(backend, memory, 0xff00bf40u, commands(false, kImage, kExtent));
    DrawCommandsUntilReady(backend, memory, 0xff40bf00u, commands(true, kImage, kExtent));
    auto da_cpu = commands(false, kImage);
    std::ranges::find(da_cpu, 0xc0107600u)[2] = Word(da_shader >> 8);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff00bf40u, da_cpu) == reference);

    const auto handle = backend.VideoOutOpen();
    ARMGT_CHECK(handle == 1);
    ARMGT_CHECK(backend.VideoOutRegisterBuffers(handle, 0, &kOtherImage, 1,
                                                kExtent, kExtent, kExtent, 0x80000000u, 1) == 0);
    // A previous 32x32 pass with 32x64 storage keeps an older compute
    // image archived for the allocation's padding. Warm that PSO first.
    const auto padded = [&](std::uint64_t address) {
        auto dcb = commands(false, kImage);
        const auto p = std::ranges::find(dcb, 0x318u);
        ARMGT_CHECK(p != dcb.end());
        p[-1] = 0xc00d6900u;
        p[1] = Word(address >> 8);
        p[3] = 31u;
        dcb.insert(p + 7, {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0xc0001000u,
                           kExtent | (kExtent << 16)});
        return dcb;
    };
    DrawCommandsUntilReady(backend, memory, 0xff00bf40u, padded(kScanoutAddress));
    auto bgra_producer = commands(false,kImage);
    bgra_producer.erase(std::ranges::find(bgra_producer, 0xc0107600u), bgra_producer.end());
    const auto bgra_seed = DrawCommandsUntilReady(backend,memory,0xffff00bfu,bgra_producer);
    const auto* allow = std::getenv("ARMGT_DIRECT_REBOUND_COMPUTE");
    const bool allow_archive = allow && !std::strcmp(allow, "1");
    enum class Archive { None, Color, Compute };
    std::size_t iteration = 0;
    const auto check = [&](bool self, bool shifted, Word pitch = 0, bool retain = false,
                           Archive prior = Archive::None, Word level = 0, bool da = false,
                           bool bgra = false) {
        const bool rebind = prior != Archive::None;
        const bool archive = prior == Archive::Compute;
        ARMGT_CHECK(level <= 2 && (!level || (!self && !pitch && !rebind)));
        auto source = self ? kScanoutAddress : kSecondAddress;
        if (level) {
            // Linear 64x64 and 128x128 parents have a 32x32 view in
            // their second and third levels. Keep earlier levels at zero.
            source = kViewStart;
            for (Word l = level; l; --l) source += sizeof(Pixels) << (2 * l);
        }
        if (archive) {
            ARMGT_CHECK((iteration + 1) * kPs4PageSize <= kViewBytes);
            source = kViewStart + kViewBytes + iteration++ * kPs4PageSize;
        }
        const Pixels zero{};
        for (const auto address : {kScanoutAddress, (level || archive) ? source : kSecondAddress}) {
            backend.NotifyGuestWrite(address, sizeof(zero));
            ARMGT_CHECK(memory.WriteDirect(address, zero.data(), sizeof(zero)));
        }
        auto dcb = commands(self, source + (shifted ? 0x100 : 0), pitch);
        if (bgra) std::ranges::find(dcb, 0x318u)[5] = 0x828u;
        if (da) std::ranges::find(dcb, 0xc0107600u)[2] = Word(da_shader >> 8);
        if (level) {
            auto frag = std::ranges::find(dcb, 0xc0107600u);
            ARMGT_CHECK(frag != dcb.end());
            std::ranges::find(dcb, 0x318u)[1] = Word(source >> 8);
            frag[6] = Word((kViewStart + (shifted ? 0x100 : 0)) >> 8);
            const auto dim = (kExtent << level) - 1;
            frag[8] = dim | (dim << 14);
            frag[9] |= (level << 12) | (level << 16);
        }
        if (archive) {
            const auto write = DirectComputeClear(memory, source);
            const auto before = backend.GetTelemetry().compute_dispatches_encoded;
            backend.SubmitGfx(write.data(), write.size(), nullptr, 0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(backend.GetTelemetry().compute_dispatches_encoded == before + 1);
            ARMGT_CHECK(memory.IsRangeFullyGpuWritten(source, kPs4PageSize));
            std::ranges::find(dcb, 0x318u)[1] = Word(source >> 8);
        }
        if (rebind) {
            // An earlier BGRA pass occupies the same bytes. Its archived
            // backing must neither mask nor supply the new RGBA crop.
            auto earlier = archive ? padded(source) : commands(false, kImage);
            std::ranges::find(earlier, 0x318u)[1] = Word(source >> 8);
            backend.SubmitGfx(earlier.data(), earlier.size(), nullptr, 0);
        }
        if (retain) {
            // Close the producer frame using a different display slot. The
            // source stays GPU-owned, with no local record in the new frame.
            const auto split = std::ranges::find(dcb, 0xc0107600u) - dcb.begin() - 8;
            ARMGT_CHECK(split > 0 && dcb[split] == 0xc0066900u && !self);
            backend.SubmitGfx(dcb.data(), split, nullptr, 0);
            auto slot = commands(false, kImage);
            std::ranges::find(slot, 0x318u)[1] = Word(kOtherImage >> 8);
            backend.SubmitGfx(slot.data(), slot.size(), nullptr, 0);
            ARMGT_CHECK(backend.VideoOutSubmitFlip(handle, 0, 0, false));
            ARMGT_CHECK(memory.IsRangeFullyGpuWritten(source, sizeof(zero)));
            backend.SubmitGfx(dcb.data() + split, dcb.size() - split, nullptr, 0);
        } else {
            backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        }
        Word stale = ~0u;
        const auto texel = pitch ? 12 * kExtent + 6 : 8 * kExtent + 8;
        ARMGT_CHECK(memory.ReadSubresource(source + texel * sizeof(Word), &stale,
                                           sizeof(stale), nullptr) && stale == 0);
        const auto dest = self ? source : kScanoutAddress;
        const std::array dma{
            0xc0055000u, 0u, Word(dest), Word(dest >> 32),
            Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        Pixels pixels{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, pixels.data(), sizeof(pixels)));
        const auto* flag = std::getenv("ARMGT_DIRECT_BGRA_COLOR");
        const bool rejected = (archive && !allow_archive) || shifted || (pitch && pitch != kExtent) ||
                              ((level || da) && !metal::DirectMipViewEnabled()) ||
                              (bgra && (!flag || std::strcmp(flag,"1")));
        const Word color = bgra ? (rejected ? (self ? 0xffff00bfu : 0u) : 0xff00ffbfu) :
                           rejected ? (self ? 0xffbf00ffu : 0u) : self ? 0xffffbf00u : 0xff00bfffu;
        const Word clear = (self || rejected) ? 0u : 0xff000000u;
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            // In the feedback case the older BGRA pass rendered the full
            // reference into this allocation. Its untouched bytes survive.
            const auto background = self && bgra ? bgra_seed[i] : self && rebind ? reference[i] : clear;
            const auto expected = reference[i] == 0xff00bf40u ? color : background;
            if (pixels[i] != expected)
                std::fprintf(stderr, "Direct color test self=%d shift=%d pitch=%u retain=%d rebind=%d "
                             "texel=%zu value=%08x expected=%08x\n", self, shifted, pitch, retain,
                             rebind, i, pixels[i], expected);
            ARMGT_CHECK(pixels[i] == expected);
        }
    };
    check(false, false); // exact previous color sampled into a different target
    // A BGRA8 producer changes the memory order seen by an RGBA8 sample.
    for (bool self : {false,true}) {
        check(self, false, 0, false, Archive::None, 0, false, true);
        check(self, false, kExtent, false, Archive::None, 0, false, true);
        check(self, true, 0, false, Archive::None, 0, false, true);
    }
    check(true, false);  // read an independent copy of the destination before drawing
    check(true, true);   // partial overlap must leave the producer intact
    check(true, false, 48);       // incompatible pitch must leave the producer intact
    check(false, false, kExtent); // same-origin crop sampled into a distinct target
    check(true, false, kExtent);  // same-origin crop of the destination
    check(false, false, 0, true);       // previous frame's exact source
    check(false, false, kExtent, true); // retained same-origin crop
    check(false, true, 0, true);        // offset crosses the retained range
    check(false, false, 48, true);      // crop with mismatched retained pitch
    check(false, false, kExtent, false, Archive::Color); // earlier BGRA backing under RGBA crop
    check(false, false, 0, false, Archive::Color); // same address, full new surface
    check(false, false, 0, true, Archive::Color); // retained full new surface over earlier archive
    check(false, false, kExtent, true, Archive::Color); // retained crop over earlier archive
    check(true, false, kExtent, false, Archive::Color); // feedback still needs a snapshot
    check(false, false, 48, false, Archive::Color); // a newer write cannot excuse the wrong pitch
    check(false, false, kExtent, false, Archive::Compute);
    check(true, false, kExtent, false, Archive::Compute);
    check(false, false, 48, false, Archive::Compute);
    check(true, true, 0, false, Archive::Compute);
    check(false, false, 0, false, Archive::None, 0, true);
    for (Word level : {1u, 2u}) {
        check(false, false, 0, false, Archive::None, level);
        check(false, false, 0, true, Archive::None, level);
        check(false, true, 0, false, Archive::None, level);
        check(false, false, 0, false, Archive::None, level, true);
        check(false, true, 0, true, Archive::None, level, true);
    }
    CheckDirectBgr10Source(backend, memory, commands);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct local, retained and rebound color sources, feedback, pitch and overlap guards");
}

void RunDirectDepthArrayLoad() {
    GuestMemoryMap memory;
    constexpr auto depth = kViewStart;
    constexpr Word stride = 256 * 256 * 4;
    constexpr auto color = depth + 6u * stride;
    constexpr auto cpu = color + stride;
    InitializeGuest(memory, false, 14u * stride);
    constexpr Word load[]{
        0xbeeb03ff, 0, 0x7e000280, 0x7e020280,
        0xf0000100, 0x00000400, 0xf0000100, 0x00000500, 0xbf8c0000,
        0xf800180f, 0x05040504, 0xbf810000,
    };
    WriteGuestGcn(memory, kFragmentAddress, load);
    constexpr auto indexed = kGuestBase + 0x900;
    constexpr auto mixed = kGuestBase + 0xa00;
    auto da = std::to_array(load);
    da[4] |= 1u << 14;
    da[6] |= 1u << 14;
    std::vector<Word> initialized(da.begin(),da.end());
    initialized.insert(initialized.begin()+4, 0x7e040280u);
    WriteGuestGcn(memory,indexed,std::span(initialized));
    constexpr Word more[]{
        0xbeeb03ff, 0, 0x7e000280, 0x7e020280,
        0xf0000100, 0x00000400, 0xf0000100, 0x00000500, 0xf0000100, 0x00020600,
        0xbf8c0000, 0xf800180f, 0x06040504, 0xbf810000,
    };
    WriteGuestGcn(memory,mixed,more);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto seed = Commands(0, Input::Load);
    seed.erase(std::ranges::find(seed, 0xc0107600u),seed.end());
    const auto seeded = DrawCommandsUntilReady(backend, memory, 0xffff00bfu, seed);
    constexpr Word clears[]{0x3e000000,0x3e800000,0x3ec00000,0x3f000000,0x3f200000,0x3f400000};
    constexpr Word colors[]{32,64,96,128,159,191};
    const auto sample = [&](std::uint64_t address, Word first) {
        auto dcb = Commands(0, Input::Load);
        const auto f = std::ranges::find(dcb, 0xc0107600u);
        ARMGT_CHECK(f != dcb.end());
        f[6] = Word(address >> 8);
        f[7] = 0x1c400000u;
        f[8] = 255u | (255u << 14);
        f[9] = 0xd0000facu;
        f[10] = (255u << 13) | 5u;
        f[11] = first | (5u << 13);
        return dcb;
    };
    std::array<Pixels, 6> expected;
    for (Word l=0; l<6; ++l) {
        std::vector<Word> words(stride/4,clears[l]);
        ARMGT_CHECK(memory.WriteDirect(cpu+l*stride,words.data(),stride));
    }
    for (Word l=0; l<6; ++l) {
        const auto draw=sample(cpu,l);
        expected[l]=DrawCommandsUntilReady(backend,memory,colors[l]*0x01010101u,draw);
    }
    const auto multi = [&](std::uint64_t address, Word first, std::uint64_t other) {
        auto dcb=sample(address,first);
        const auto f=std::ranges::find(dcb,0xc0107600u);
        ARMGT_CHECK(f != dcb.end());
        *f=0xc0147600u;
        f[2]=Word(mixed>>8);
        f[4]=0x81u;
        f[5]=32u;
        f[14]=Word(other>>8);
        f[15]=0x1c400000u;
        f[16]=255u|(255u<<14);
        f[17]=0x90000facu;
        dcb.insert(f+18,{255u<<13,0u,0u,0u});
        return dcb;
    };
    const auto mix_ref=DrawCommandsUntilReady(backend,memory,0x20808080u,multi(cpu,3,cpu));
    auto da_warm=sample(cpu,2);
    std::ranges::find(da_warm,0xc0107600u)[2]=Word(indexed>>8);
    const auto da_ref=DrawCommandsUntilReady(backend,memory,0x60606060u,da_warm);
    ARMGT_CHECK(da_ref==expected[2]);
    const auto write = [&] {
        std::vector<Word> all;
        for (Word l=6; l-->0;) {
            auto d = seed;
            auto p = std::ranges::find(d,0x318u);
            ARMGT_CHECK(p!=d.end());
            p[1]=Word(color>>8);p[2]=31u;p[3]=1023u;
            d.insert(std::ranges::find(d,0xc0033500u),{
                0xc0086900u, 0x10u, 0xa0000003u, 0u, Word(depth >> 8), 0u,
                Word(depth >> 8), 0u, 31u | (31u << 11), 1023u,
                0xc0016900u, 0x002u, l | (l << 13),
                0xc0016900u, 0x00bu, clears[l],
                0xc0016900u, 0x000u, 0x61u,
                0xc0016900u, 0x200u, 0x76u,
            });
            all.insert(all.end(),d.begin(),d.end());
        }
        all.insert(all.end(),{
            0xc0086900u, 0x10u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
            0xc0016900u, 0x002u, 0u,
            0xc0016900u, 0x00bu, 0u,
            0xc0016900u, 0x000u, 0u,
            0xc0016900u, 0x200u, 0u,
            0xc0044700u, 0x528u, Word(kDataAddress), Word(kDataAddress >> 32) | 0x20000000u, 1u, 0u,
        });
        Word marker{};
        const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        do {
            marker=0;
            ARMGT_CHECK(memory.WriteDirect(kDataAddress,&marker,4));
            backend.SubmitGfx(all.data(), all.size(), nullptr, 0);
            do {
                backend.PollCompletions();
                ARMGT_CHECK(memory.ReadNonFaulting(kDataAddress,&marker,4));
                if (!marker) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            } while (!marker && std::chrono::steady_clock::now()<until);
            if (memory.IsRangeFullyGpuWritten(depth,6u*stride)) break;
        } while (std::chrono::steady_clock::now()<until);
        ARMGT_CHECK(marker && memory.IsRangeFullyGpuWritten(depth,6u*stride));
    };
    constexpr std::array dma{
        0xc0055000u, 0u, Word(kScanoutAddress), Word(kScanoutAddress >> 32),
        Word(kReadback), Word(kReadback >> 32), Word(sizeof(Pixels))};
    const auto* flag=std::getenv("ARMGT_DIRECT_FLOAT_ARRAY");
    const auto* parent=std::getenv("ARMGT_DIRECT_FLOAT_DEPTH");
    const bool enabled=flag && !std::strcmp(flag,"1") && parent && !std::strcmp(parent,"1");
    enum class Mode { Plain, Mixed, MixedAlias, Indexed, Shifted, WrongPitch, WrongTile, Feedback,
                      NonSuffix, Invalidate, Sibling, Dma, Overwrite };
    const auto check=[&](Word l, Mode mode=Mode::Plain) {
        write();
        auto dcb=sample(depth,l);
        const auto f=std::ranges::find(dcb,0xc0107600u);
        ARMGT_CHECK(f!=dcb.end());
        switch (mode) {
        case Mode::Plain: break;
        case Mode::Mixed: dcb=multi(depth,l,cpu); break;
        case Mode::MixedAlias: dcb=multi(depth,l,depth+stride); break;
        case Mode::Indexed: f[2]=Word(indexed>>8); break;
        case Mode::Shifted: f[6]++; break;
        case Mode::WrongPitch: f[10]=(511u<<13)|5u; break;
        case Mode::WrongTile: f[9]|=13u<<20; break;
        case Mode::Feedback:
            dcb.insert(f+18, {
                0xc0086900u, 0x10u, 0xa0000003u, 0u, Word(depth >> 8), 0u,
                Word(depth >> 8), 0u, 31u | (31u << 11), 1023u,
                0xc0016900u, 0x002u, l | (l << 13),
                0xc0016900u, 0x00bu, 0u,
                0xc0016900u, 0x000u, 0x61u,
                0xc0016900u, 0x200u, 0x76u});
            break;
        case Mode::NonSuffix: f[11]=l|(4u<<13); break;
        case Mode::Invalidate:
        case Mode::Sibling: {
            const auto replace=depth+(l+Word(mode==Mode::Sibling))*stride;
            std::vector<Word> words(stride/4,0x3f800000u);
            backend.NotifyGuestWrite(replace,stride);
            ARMGT_CHECK(memory.WriteDirect(replace,words.data(),stride));
            break;
        }
        case Mode::Dma: {
            const auto dst=depth+l*stride;
            dcb.insert(dcb.begin(), {0xc0055000u,2u<<29,0u,0u,Word(dst),Word(dst>>32),stride});
            break;
        }
        case Mode::Overwrite: {
            auto d=seed;
            auto p=std::ranges::find(d,0x318u);
            ARMGT_CHECK(p!=d.end());
            p[1]=Word((depth+l*stride)>>8);p[2]=31u;p[3]=1023u;
            dcb.insert(dcb.begin(),d.begin(),d.end());
            break;
        }
        }
        backend.SubmitGfx(dcb.data(), dcb.size(), nullptr, 0);
        backend.SubmitGfx(dma.data(), dma.size(), nullptr, 0);
        backend.SynchronizeGuestMemory();
        Pixels actual{};
        ARMGT_CHECK(memory.ReadNonFaulting(kReadback, actual.data(), sizeof(actual)));
        if (mode==Mode::Overwrite) {
            for (const Word offset : {(64u * 256u + 64u)*4}) {
                auto extract=dma;
                const auto check_address=depth+l*stride+offset;
                extract[2]=Word(check_address);
                extract[3]=Word(check_address>>32);
                backend.SubmitGfx(extract.data(),extract.size(),nullptr,0);
                backend.SynchronizeGuestMemory();
                Pixels proof{};
                ARMGT_CHECK(memory.ReadNonFaulting(kReadback,proof.data(),sizeof(proof)));
                ARMGT_CHECK(proof[0]==0xffff00bfu);
            }
        }
        const auto& wanted=mode==Mode::Mixed ? mix_ref : expected[l];
        const bool valid=mode==Mode::Plain || mode==Mode::Mixed;
        if (actual!=(enabled && valid ? wanted : seeded))
            std::fprintf(stderr,"pending mismatch layer=%u mode=%u reference=%u seed=%u\n", l, unsigned(mode), unsigned(actual==wanted), unsigned(actual==seeded));
        ARMGT_CHECK(actual==(enabled && valid ? wanted : seeded));
        ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    };
    {
        auto d=seed;
        const auto address=cpu+6u*stride;
        auto p=std::ranges::find(d,0x318u);
        ARMGT_CHECK(p!=d.end());
        p[1]=Word(address>>8);p[2]=31u;p[3]=1023u;
        auto extract=dma;
        const auto inside=address+(64u*256u+64u)*sizeof(Word);
        extract[2]=Word(inside);
        extract[3]=Word(inside>>32);
        Pixels proof{};
        const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(3);
        do {
            backend.SubmitGfx(d.data(),d.size(),nullptr,0);
            backend.SubmitGfx(extract.data(),extract.size(),nullptr,0);
            backend.SynchronizeGuestMemory();
            ARMGT_CHECK(memory.ReadNonFaulting(kReadback,proof.data(),sizeof(proof)));
            if (proof[0]==0xffff00bfu) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (std::chrono::steady_clock::now()<until);
        ARMGT_CHECK(proof[0]==0xffff00bfu);
    }
    for (Word l=0; l<6; ++l) check(l);

    for (const auto mode:{Mode::Mixed,Mode::MixedAlias,Mode::Indexed,Mode::Shifted,Mode::WrongPitch,
                          Mode::WrongTile,Mode::NonSuffix,Mode::Invalidate,Mode::Sibling,
                          Mode::Dma,Mode::Overwrite,Mode::Feedback}) check(3,mode);
    ARMGT_CHECK(!backend.GetTelemetry().spirv_to_msl_compiles);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct D32 array float reads");
}

void RunDirectVertexSpill() {
    // Select the triangle height from either a V# buffer or root memory.
    // The branch arms spill the selected value to v8[2] before the join.
    GuestMemoryMap memory;
    InitializeGuest(memory, false, 16u * kPs4PageSize);
    const Word low = 0x3e800000u, high = 0x3f400000u;
    ARMGT_CHECK(memory.WriteDirect(kImage, &low, sizeof(low)));
    ARMGT_CHECK(memory.WriteDirect(kOtherImage, &high, sizeof(high)));
    std::vector<Word> code(std::begin(kVertexGcn), std::end(kVertexGcn));
    code.insert(code.begin() + 6, {0xbf068006u, 0xbf840004u,
        0xc2040100u, 0xbf8c0000u, 0x04110408u, 0xbf820003u,
        0xc0040500u, 0xbf8c0000u, 0x04110408u,
        0xbe880380u, 0x02130508u, 0x7e080209u});
    WriteGuestGcn(memory, kTriangleVs, code);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto commands = Commands();
    constexpr Word color = 0xff4000bfu;
    const auto reference = DrawCommandsUntilReady(backend, memory, color, commands);
    commands[0] = 0xc00b7600u;
    commands[2] = Word(kTriangleVs >> 8);
    commands[4] = 0x42;
    commands[5] = 7u << 1;
    commands.insert(commands.begin() + 6, {Word(kImage), Word(kImage >> 32), 4u, 0x20077facu,
        Word(kOtherImage), Word(kOtherImage >> 32), 0u});
    const auto sample = [&](Word selector) {
        commands[12] = selector;
        Pixels zero{};
        backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
        ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
        ARMGT_CHECK(memory.WriteDirect(kReadback, zero.data(), sizeof(zero)));
        return DrawCommandsUntilReady(backend, memory, color, commands);
    };
    const auto a = sample(0);
    const auto b = sample(1);
    ARMGT_CHECK(a == reference);
    ARMGT_CHECK(std::ranges::count(b, color) > std::ranges::count(a, color));
    ARMGT_CHECK(sample(0) == a);
    active = nullptr;
    std::puts("[PASS] Direct vertex branch selects a fixed-lane spill across root and buffer reads");
}

void CheckCurrentDirectImage() {
    // A queued retry remembers only the layout. Never let a compile-time
    // snapshot make stale or missing live image bindings acceptable.
    GuestMemoryMap memory;
    InitializeGuest(memory,false);
    MetalShaderInputMemory reader{memory};
    MetalGuestGraphicsProgram ps{};
    ps.words[3] = 2u << 1;
    ps.words[4] = Word(kDataAddress);
    ps.words[5] = Word(kDataAddress >> 32);
    std::array<Word,8> words{Word(kImage >> 8), 10u << 20, 63u | (63u << 14), 0x90800facu};
    ARMGT_CHECK(memory.WriteDirect(kDataAddress, words.data(), sizeof(words)));
    direct::FragmentInfo info;
    info.bindings.emplace_back();
    auto& binding = info.bindings.front();
    auto& resource = binding.resource;
    resource.kind = direct::ResourceKind::Image;
    resource.word_count = 8;
    for (unsigned i=0; i<8; ++i) resource.words[i] = {direct::WordSource::RootWord, i, 0};
    info.images.emplace_back().resource=0;
    metal::DirectImageFailure recipe{};
    recipe.table.push_back({0,0,false,false});
    const auto snapshot = recipe.Capture(memory,ps.UserData());
    ARMGT_CHECK(snapshot.images.size()==1);
    binding.image = snapshot.images.front().view;
    ARMGT_CHECK(MatchMetalDirectImages(info,reader,ps));
    metal::DirectImageFailureScope scope(&recipe,&snapshot);
    words[3] = 0u;
    ARMGT_CHECK(memory.WriteDirect(kDataAddress, words.data(), sizeof(words)));
    ARMGT_CHECK(metal::DirectImageFailureScope::Captured(resource,false,false));
    ARMGT_CHECK(!MatchMetalDirectImages(info,reader,ps));
    std::puts("[PASS] Direct compile-time image types never override current draw resources");
}

void RunDirectVertexSample() {
    // Replace the upper vertex's Y with the red component of an LOD-zero
    // sample. Texture swaps must affect coverage, even with cached AIR.
    GuestMemoryMap memory;
    InitializeGuest(memory, false, 36u * kPs4PageSize);
    WriteImage(memory, kImage, 64);
    WriteImage(memory, kOtherImage, 192);
    for (unsigned face = 0; face < 6; ++face)
        WriteImage(memory, kViewStart + face * kPs4PageSize, face == 2 ? 192 : 64);
    std::vector<Word> code(std::begin(kVertexGcn), std::end(kVertexGcn));
    // Cube coordinates (1.5, 1.5) at face 2 read the center of the +Y face.
    code.insert(code.begin() + 6, {0x7e0c02ffu, 0x3fc00000u, 0x7e0e02ffu, 0x3fc00000u, 0x7e1002f4u,
        0xf09c0100u, 0x00400406u, 0xbf8c0000u});
    WriteGuestGcn(memory, kTriangleVs, code);
    constexpr auto array_vs = kGuestBase + 0x800;
    code[7] = code[9] = 0x3f000000u; // normalized 0.5, 0.5
    code[11] |= 1u << 14;           // layer 2, not a cube face
    WriteGuestGcn(memory, array_vs, code);
    constexpr auto compare_vs = kGuestBase + 0x900;
    code[10] = 0x7e1002f0u; // reference, U, V = .5, .5, .5
    code[11] = 0xf0bc0100u; // IMAGE_SAMPLE_C_LZ, R
    WriteGuestGcn(memory, compare_vs, code);
    constexpr auto below = kGuestBase + 10 * kPs4PageSize, above = below + 8 * kPs4PageSize;
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto commands = Commands();
    constexpr Word color = 0xff4000bfu;
    const auto reference = DrawCommandsUntilReady(backend, memory, color, commands);
    commands[0] = 0xc0107600u;
    commands[2] = Word(kTriangleVs >> 8);
    commands[4] = 0x42;
    commands[5] = 12u << 1;
    commands.insert(commands.begin() + 6, {0u, 10u << 20, 63u | (63u << 14), 0x90800facu,
        0u, 0u, 0u, 0u, 0x3092u, 0xfff000u, 0u, 0u});
    const auto sample = [&](std::uint64_t image) {
        commands[6] = Word(image >> 8);
        Pixels zero{};
        backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
        ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
        ARMGT_CHECK(memory.WriteDirect(kReadback, zero.data(), sizeof(zero)));
        return DrawCommandsUntilReady(backend, memory, color, commands);
    };
    const auto a = sample(kImage);
    const auto b = sample(kOtherImage);
    ARMGT_CHECK(a == reference);
    ARMGT_CHECK(std::ranges::count(b, color) > std::ranges::count(a, color));
    ARMGT_CHECK(sample(kImage) == a);
    commands[9] = 0xb0800facu;
    commands[11] = 5u << 13;
    ARMGT_CHECK(sample(kViewStart) == b);
    commands[2] = Word(array_vs >> 8);
    commands[9] = 0xd0800facu;
    commands[10] = 5u;
    ARMGT_CHECK(sample(kViewStart) == b);
    ARMGT_CHECK(sample(kViewStart + kPs4PageSize) == a);
    ARMGT_CHECK(sample(kViewStart) == b);
    commands[2] = Word(kTriangleVs >> 8);
    commands[9] = 0x90800facu;
    commands[10] = 0;
    commands[11] = 0;
    ARMGT_CHECK(sample(kImage) == a);
    constexpr auto depth_color = above + 8 * kPs4PageSize;
    DrawDepth256(backend, memory, Commands(), below, depth_color, 0x3e800000u);
    DrawDepth256(backend, memory, Commands(), above, depth_color, 0x3f400000u);
    commands[2] = Word(compare_vs >> 8);
    commands[7] = 4u << 20 | 7u << 26;
    commands[8] = 255u | (127u << 14);
    commands[9] = 0x90000facu;
    commands[10] = 255u << 13;
    const auto rejected = sample(below);
    const auto accepted = sample(above);
    ARMGT_CHECK(std::ranges::count(rejected, color) < std::ranges::count(a, color));
    ARMGT_CHECK(std::ranges::count(accepted, color) > std::ranges::count(b, color));
    ARMGT_CHECK(sample(below) == rejected);
    active = nullptr;
    std::puts("[PASS] Direct vertex sampling across 2D, cube, 2D-array and depth-comparison changes");
}

void RunDirectDualFan() {
    // All four corners matter: if the fan is treated as a list, one
    // triangle and half of each attachment will stay at the clear value.
    GuestMemoryMap memory;
    InitializeGuest(memory);
    constexpr Word corners[]{
        0xbeeb03ffu,0u,
        0x7e0602f2u,0x7e080280u,0x7e0a02f3u,  // 1, 0, -1
        0x7d840081u,0x00020705u,              // x: vertex 1
        0x7d840082u,0x00020701u,0x00040705u, // x and y: vertex 2
        0x7d840083u,0x00040702u,              // y: vertex 3
        0xf80008cfu,0x03040201u,0xbf810000u};
    constexpr Word outputs[]{
        0xbeeb03ffu,0u,
        0x7e0002ffu,0x00003c00u,0x7e020280u,0x7e0402ffu,0x3c000000u,
        0xf800040fu,0x00000100u,0xf8001c13u,2u,0xbf810000u};
    WriteGuestGcn(memory,kTriangleVs,corners);
    WriteGuestGcn(memory,kFragmentAddress,outputs);
    constexpr Word commands[]{
        0xc0047600u,0x48u,Word(kTriangleVs>>8),Word(kTriangleVs>>40),1u,0u,
        0xc0047600u,0x08u,Word(kFragmentAddress>>8),Word(kFragmentAddress>>40),0u,0u,
        0xc0017900u,0x242u,5u,
        0xc0016900u,0x1c5u,0x44u,
        0xc0026900u,0x08eu,0xffu,0x3fu,
        0xc0016900u,0x200u,0u,
        0xc0016900u,0x202u,0xcc0010u,
        0xc0026900u,0x1e0u,0x25040504u,0u,
        0xc0066900u,0x318u,Word(kScanoutAddress>>8),3u,15u,0u,0x718u,13u,
        0xc0066900u,0x327u,Word(kSecondAddress>>8),3u,15u,0u,0x714u,13u,
        0xc0012d00u,4u,2u};
    Probe probe{Scenario::Air};
    active=&probe;
    auto config=Configuration(probe);
    config.compile_graphics_programs.direct_only=true;
    config.compile_graphics_programs.direct_fragment=&CompileMetalDirectFragment;
    config.compile_graphics_programs.raster={};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config,&memory));
    const auto rgb = DrawCommandsUntilReady(backend,memory,0x3c0u,commands);
    ARMGT_CHECK(std::ranges::count(rgb,0x3c0u)==rgb.size());
    constexpr std::array copy{0xc0055000u,0u,Word(kSecondAddress),Word(kSecondAddress>>32),
                              Word(kReadback),Word(kReadback>>32),Word(sizeof(Pixels))};
    backend.SubmitGfx(copy.data(),copy.size(),nullptr,0);
    backend.SynchronizeGuestMemory();
    Pixels rg{};
    ARMGT_CHECK(memory.ReadNonFaulting(kReadback,rg.data(),sizeof(rg)));
    ARMGT_CHECK(std::ranges::count(rg,0x3c000000u)==rg.size());

    // A full ABGR export to R32F keeps only the first component. Use a
    // value not representable in half precision to catch a packed path.
    constexpr auto ps=kGuestBase+0xd00;
    constexpr Word value=0x3f612345u;
    constexpr Word r32[]{
        0xbeeb03ffu,0u,0x7e0002ffu,value,0x7e020280u,0x7e0402f2u,
        0xf800180fu,0x02010100u,0xbf810000u};
    WriteGuestGcn(memory,ps,r32);
    constexpr Word single[]{
        0xc0047600u,0x48u,Word(kTriangleVs>>8),Word(kTriangleVs>>40),1u,0u,
        0xc0047600u,0x08u,Word(ps>>8),Word(ps>>40),0u,0u,
        0xc0017900u,0x242u,5u,
        0xc0016900u,0x1c5u,9u,
        0xc0026900u,0x08eu,15u,15u,
        0xc0016900u,0x200u,0u,
        0xc0016900u,0x203u,0x10u,
        0xc0016900u,0x202u,0xcc0010u,
        0xc0016900u,0x1e0u,0x25010501u,
        0xc0066900u,0x318u,Word(kScanoutAddress>>8),3u,15u,0u,0x40710u,0x108u,
        0xc0012d00u,4u,2u};
    Pixels zero{};
    backend.NotifyGuestWrite(kScanoutAddress,sizeof(zero));
    ARMGT_CHECK(memory.WriteDirect(kScanoutAddress,zero.data(),sizeof(zero)));
    const auto precise=DrawCommandsUntilReady(backend,memory,value,single);
    ARMGT_CHECK(std::ranges::count(precise,value)==precise.size());
    ARMGT_CHECK(!backend.GetTelemetry().graphics_submissions_rejected);
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    backend.Shutdown();
    active=nullptr;
    std::puts("[PASS] Direct four-corner fan, packed RGB11/RG16F and exact R32F");
}

void RunDirectProgramTable() {
    // The same triangle as kVertexGcn, fetched from the shader's own
    // data segment. Reusing compiled AIR at another PC must read new data.
    GuestMemoryMap memory;
    InitializeGuest(memory);
    constexpr Word code[]{
        0xbeeb03ffu, 0u, 0x34000084u, // v0 = vertex_id * 16
        0xbe801f00u, 0x800000ffu, 112u, 0x82010180u, // getpc + 112
        0xbe8203b0u, 0xbe8303ffu, 0x2000c004u, // linear 48-byte table
        0xebf31000u, 0x80000000u, 0xbf8c0000u, // MTBUF float4, wait
        0xf80008cfu, 0x03020100u, 0xbf810000u};
    constexpr float positions[]{-.75f,-.75f,.25f,1, .75f,-.75f,.25f,1, -.75f,.25f,.25f,1};
    WriteGuestGcn(memory, kTriangleVs, code);
    ARMGT_CHECK(memory.WriteDirect(kTriangleVs + 128, positions, sizeof(positions)));
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    auto commands = Commands();
    for (unsigned j = 0; j < 2; ++j) {
        const auto first = std::ranges::find(commands, 0xc0033500u);
        ARMGT_CHECK(first != commands.end());
        const auto at = commands.erase(first, first + 5);
        commands.insert(at, {0xc0012d00u, 3u, 2u});
    }
    const auto expected = DrawCommandsUntilReady(backend, memory, 0xff4000bfu, commands);
    const auto reset = [&](std::uint64_t pc) {
        commands[2] = Word(pc >> 8);
        commands[3] = Word(pc >> 40);
        Pixels zero{};
        backend.NotifyGuestWrite(kScanoutAddress, sizeof(zero));
        backend.NotifyGuestWrite(kReadback, sizeof(zero));
        ARMGT_CHECK(memory.WriteDirect(kScanoutAddress, zero.data(), sizeof(zero)));
        ARMGT_CHECK(memory.WriteDirect(kReadback, zero.data(), sizeof(zero)));
    };
    reset(kTriangleVs);
    ARMGT_CHECK(DrawCommandsUntilReady(backend, memory, 0xff4000bfu, commands) == expected);
    auto wider = std::to_array(positions);
    wider[4] = 1.f;
    WriteGuestGcn(memory, kOtherAddress, code);
    ARMGT_CHECK(memory.WriteDirect(kOtherAddress + 128, wider.data(), sizeof(wider)));
    reset(kOtherAddress);
    const auto actual = DrawCommandsUntilReady(backend, memory, 0xff4000bfu, commands);
    ARMGT_CHECK(std::ranges::count(actual, 0xff4000bfu) > std::ranges::count(expected, 0xff4000bfu));
    // The V# can live in s[4:7] while s[0:1] still points to constants.
    // Changing the root must affect the branch, not the program-relative base.
    constexpr Word rooted[]{
        0xbeeb03ffu, 0u, 0x34000084u, 0xbe841f00u, 0x800404ffu, 144u, 0x82050580u,
        0xbe8603b0u, 0xbe8703ffu, 0x2000c004u, 0xebf31000u, 0x80010000u,
        0xc0010102u, 0xbf8c007fu, 0xbf070280u, 0xbf850007u, // skip if root[2] != 0
        0xc0400100u, 0xbf8c007fu, 0x7e080c00u, 0x7e0a0c01u, 0xbf8c0f70u,
        0x10040504u, 0x10060705u, // v2 *= root[0], v3 *= root[1]
        0x7e0802f2u, 0xbf8c0f70u, 0xf80008cfu, 0x04040302u, 0xbf810000u};
    constexpr auto rootedAddress = kGuestBase + 0x800;
    constexpr auto root = kGuestBase + 0xc00;
    std::array<float, 12> table{0,0,-.75f,-.75f, 0,0,.75f,-.75f, 0,0,-.75f,.25f};
    commands[0] = 0xc0067600u;
    commands[4] = 0x41u;
    commands[5] = 4u;
    commands.insert(commands.begin()+6, {Word(root), Word(root>>32)});
    WriteGuestGcn(memory, rootedAddress, rooted);
    ARMGT_CHECK(memory.WriteDirect(rootedAddress+160, table.data(), sizeof(table)));
    const auto draw = [&](std::uint64_t pc, std::array<Word, 3> scales) {
        backend.NotifyGuestWrite(root, sizeof(scales));
        ARMGT_CHECK(memory.WriteDirect(root, scales.data(), sizeof(scales)));
        reset(pc);
        return DrawCommandsUntilReady(backend, memory, 0xff4000bfu, commands);
    };
    ARMGT_CHECK(draw(rootedAddress, {1, 1, 0}) == expected);
    ARMGT_CHECK(draw(rootedAddress, {2, 2, 1}) == expected);
    const auto larger = draw(rootedAddress, {2, 2, 0});
    ARMGT_CHECK(std::ranges::count(larger, 0xff4000bfu) > std::ranges::count(expected, 0xff4000bfu));
    constexpr auto relocated = rootedAddress + 0x100;
    table[6] = 1.f;
    WriteGuestGcn(memory, relocated, rooted);
    ARMGT_CHECK(memory.WriteDirect(relocated+160, table.data(), sizeof(table)));
    ARMGT_CHECK(draw(relocated, {1, 1, 0}) == actual);
    active = nullptr;
    std::puts("[PASS] Direct inline float4 triangle, exact reference, moved table, independent root");
}

void RunDirectReplayedEndpoints() {
    using namespace direct::tests;
    GuestMemoryMap memory;
    InitializeTriangle(memory,true);
    Words vs(std::begin(kVertexGcn),std::end(kVertexGcn)-1);
    // PARAM3.X = [0.25, 1, 0.5]; the other components must not be used.
    vs.insert(vs.end(),{0x7e0c02ffu,0x3f000000u,0x7d840081u,0x000e0b04u,
        0x7d840082u,0x000e0d07u,0xf800023fu,0x03020107u,0xbf810000u});
    WriteGuestGcn(memory,kTriangleVs,vs);
    Words ps{0xbeeb03ffu,0u,Move(20,0,0,2),Move(21,0,0,0),Move(22,0,0,1),
             0x7e2e02f2u,0xf800180fu,0x17161514u,0xbf810000u};
    WriteGuestGcn(memory,kFragmentAddress,ps);
    Probe probe{Scenario::Air};
    active=&probe;
    auto config=Configuration(probe);
    config.compile_graphics_programs.direct_only=true;
    config.compile_graphics_programs.direct_fragment=&CompileMetalDirectFragment;
    config.compile_graphics_programs.raster={};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config,&memory));
    auto commands=TriangleCommands();
    commands.resize(commands.size()-8);
    commands.insert(commands.end(),{0xc0012d00u,3u,2u});
    // P0, P10, P20 are [0.25, 0.75, 0.25] across the entire triangle.
    const auto pixels=DrawCommandsUntilReady(backend,memory,0xff40bf40u,commands);
    ARMGT_CHECK(std::ranges::count(pixels,0xff40bf40u)>4);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles==0);
    backend.Shutdown();
    active=nullptr;
    std::puts("[PASS] Direct native replay of nonindexed triangle coefficients");
}

void RunDirectFirstVertex() {
    // The F32 ID is PARAM3.Z. Read its first vertex while PARAM3.Y still
    // uses perspective interpolation. Neither path should gather indices.
    using namespace direct::tests;
    GuestMemoryMap memory;
    InitializeTriangle(memory, true);
    Words pixel{0xbeeb03ffu, 0u, Move(12, 0, 2, 2),
        (8u<<25)|(24u<<17)|(12u<<9)|255u, 0x3b808081u,
        (50u<<26)|(27u<<18)|(1u<<8), (50u<<26)|(27u<<18)|(1u<<16)|(1u<<8)|1u,
        0xf800180fu, 0x1b181818u, 0xbf810000u};
    WriteGuestGcn(memory, kFragmentAddress, pixel);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    config.compile_graphics_programs.raster = {};
    DirectMetalBackend backend;
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto check = [&](std::uint64_t indices, Word expected) {
        auto commands = TriangleCommands(indices);
        commands.insert(commands.end()-5, {0xc0002f00u, 9u}); // NUM_INSTANCES
        return DrawCommandsUntilReady(backend, memory, expected, commands);
    };
    const auto first = check(kTriangleIndex, 0xff111111u);
    const auto rotated = check(kOtherIndex, 0xff777777u);
    for (std::size_t i = 0; i < first.size(); ++i)
        ARMGT_CHECK(rotated[i] == (first[i] == 0xff111111u ? 0xff777777u : first[i]));
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == 0);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct instanced P0 and perspective on the same PARAM, rotated index buffers");
}

void RunDirectOnly() {
    GuestMemoryMap memory;
    InitializeGuest(memory, false);
    UseLiveInput(memory, Input::Literal);
    Probe probe{Scenario::Air};
    active = &probe;
    auto config = Configuration(probe);
    config.compile_graphics_programs.direct_only = true;
    config.compile_graphics_programs.direct_fragment = &CompileMetalDirectFragment;
    DirectMetalBackend backend;
    ARMGT_CHECK(!backend.Initialize(config, &memory));
    config.compile_graphics_programs.raster = {};
    config.user_dir = "forbidden-in-direct-only";
    ARMGT_CHECK(!backend.Initialize(config, &memory));
    config.user_dir.clear();
    ARMGT_CHECK(backend.Initialize(config, &memory));
    const auto pixels = DrawUntilReady(backend, memory, 0xff4000bfu);
    ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff4000bfu) == pixels);
    using Order = armgt::direct::air::ColorOrder;
    static_assert(metal::DirectColorOrder(0x9028, 0x21000504, false) == Order::Abgr);
    static_assert(metal::DirectColorOrder(0x9828, 0, false) == Order::Argb);
    static_assert(metal::DirectColorOrder(0x4171c, 0x25010501, false) == Order::Rgba);
    static_assert(!metal::DirectColorOrder(0x9028, 0x61000504, false));
    static_assert(!metal::DirectColorOrder(0x9028, 0, true));
    static_assert(!metal::DirectColorOrder(0x9628, 0, false));
    auto reordered = Commands();
    const auto target = std::ranges::find(reordered, 0x318u);
    ARMGT_CHECK(target != reordered.end() && target[5] == 0x828u);
    for (const auto& [info, color] : std::array{std::pair{0x9028u, 0x4000bfffu},
                                              std::pair{0x9828u, 0xbf0040ffu},
                                              std::pair{0x828u, 0xff4000bfu}}) {
        target[5] = info;
        const auto physical = DrawCommandsUntilReady(backend, memory, color, reordered);
        for (std::size_t i = 0; i < physical.size(); ++i) {
            if (pixels[i] == 0xff4000bfu) ARMGT_CHECK(physical[i] == color);
        }
    }
    ARMGT_CHECK(!probe.ordinary && !probe.vertex_only && !probe.sync);
    CheckOffscreenRetention(backend, memory);
    ARMGT_CHECK(DrawUntilReady(backend, memory, 0xff4000bfu) == pixels);
    CheckDirectCompute(backend, memory);
    ARMGT_CHECK(backend.GetTelemetry().spirv_to_msl_compiles == 0);
    backend.Shutdown();
    active = nullptr;
    std::puts("[PASS] Direct-only Metal raster, no ordinary compiler or shader cache");
}
} // namespace

int main(int argc, char** argv) {
    ARMGT_CHECK(!unsetenv("ARMGT_DIRECT_VERTEX"));
    ARMGT_CHECK(!setenv("ARMGT_DIRECT_PS_UMA", "1", 1));
    if (argc == 2 && std::string_view(argv[1]) == "--direct-color-source") {
        if (!MetalDirectAvailable()) return 77;
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX", "1", 1));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COLOR_SOURCE", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COLOR_REGION", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_RETAINED_COLOR", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_REBOUND_COLOR", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_ARCHIVED_COLOR", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_REBOUND_COMPUTE", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_MIP_VIEW", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_DENSE_RANGES", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_SOURCE", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_VOLUME", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COLOR_LUT", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_FLOAT_DEPTH", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_HTILE_ARRAY", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_NULL_DEPTH", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_SPARSE_DEPTH_TARGET", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_RASTER_DEPTH", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_CUBE_ARRAYS", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_CUBE_PREFIX", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_CUBE_COPY", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_CUBE_FILTER", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_CUBE", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_COMPUTE_ACE", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_CUBE_PUBLICATION", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_MIP_CHAIN", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX_MIP", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_FLOAT_TARGETS", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_CPU_MIP_TARGET", "1", 0));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_FLOAT_ARRAY", "1", 0));
        @autoreleasepool { RunDirectDepthArrayLoad(); }
        @autoreleasepool { RunDirectSparseDepthTarget(); }
        @autoreleasepool { RunDirectComputeCube(); }
        if (!std::strcmp(std::getenv("ARMGT_DIRECT_COMPUTE_ACE"), "1")) {
            @autoreleasepool { RunDirectComputeCube(true); }
            if (!std::strcmp(std::getenv("ARMGT_DIRECT_CUBE_PUBLICATION"), "1")) {
                @autoreleasepool { RunDirectComputeCube(true, true); }
                @autoreleasepool { RunDirectComputeSkyCube(); }
                @autoreleasepool { RunDirectComputeSkyCube(true); }
                @autoreleasepool { RunDirectComputeSkyCube(true, 128); }
                @autoreleasepool { RunDirectComputeSkyCube(true, 128, true); }
                @autoreleasepool { RunDirectComputeSkyCube(true, 64, true); }
                @autoreleasepool { RunDirectComputeSkyCube(true, 128, true, 112); }
                @autoreleasepool { RunDirectComputeSkyCube(true, 128, true, 136, true); }
                @autoreleasepool { RunDirectTwoCubes(); }
            }
        }
        @autoreleasepool { RunDirectHtile(); }
        @autoreleasepool { RunDirectCroppedDepthComparison(); }
        @autoreleasepool { RunDirectFloatDepthSource(); }
        @autoreleasepool { RunDirectArraySource(false); }
        @autoreleasepool { RunDirectArraySource(true); }
        @autoreleasepool { RunDirectArchivedColor(); }
        @autoreleasepool { RunDirectMipChain(); }
        @autoreleasepool { RunDirectCpuMipTarget(); }
        @autoreleasepool { RunDirectCmask(); }
        @autoreleasepool { RunDirectVertexMip(); }
        @autoreleasepool { RunDirectVertexMip(true); }
        @autoreleasepool { RunDirectColorSource(); }
        @autoreleasepool { RunDirectComputeSource(); }
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--direct-only") {
        if (!MetalDirectAvailable()) return 77;
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX", "1", 1));
        ARMGT_CHECK(!setenv("ARMGT_DIRECT_CUBE_ARRAYS", "1", 1));
        @autoreleasepool { RunDirectVertexSpill(); }
        @autoreleasepool { CheckCurrentDirectImage(); RunDirectVertexSample(); }
        @autoreleasepool { RunDirectProgramTable(); }
        @autoreleasepool { RunDirectDualFan(); }
        @autoreleasepool { RunDirectFirstVertex(); }
        @autoreleasepool { RunDirectReplayedEndpoints(); }
        @autoreleasepool { RunDirectOnly(); }
        return 0;
    }
    CheckPreparation();
    CheckTrianglePreparation();
    if (argc == 2 && std::string_view(argv[1]) == "--prepare-only") return 0;
    ARMGT_CHECK(argc == 1);
    @autoreleasepool {
        const auto reference = Run(Scenario::Off);
        ARMGT_CHECK(Run(Scenario::On) == reference);
        ARMGT_CHECK(Run(Scenario::MissingEntry) == reference);
        if (MetalDirectAvailable()) {
            ARMGT_CHECK(Run(Scenario::Air) == reference);
            ARMGT_CHECK(Run(Scenario::InvalidAir) == reference);
            RunTriangle(reference);
            for (const auto input : kInputs) {
                ARMGT_CHECK(Run(Scenario::Air, input) == reference);
            }
            // Exercise the same PM4 programs and exact reference surfaces
            // without calling the ordinary vertex compiler, including after
            // descriptor rewrites that keep the VS user registers unchanged.
            ARMGT_CHECK(!setenv("ARMGT_DIRECT_VERTEX", "1", 1));
            ARMGT_CHECK(Run(Scenario::Air, Input::Literal, true) == reference);
            ARMGT_CHECK(Run(Scenario::InvalidAir, Input::Literal, true) == reference);
            RunTriangle(reference, true);
            RunTriangle(reference, true, true);
            std::puts("[PASS] Direct R8 triangle IDs and ordinary interpolation with six exact surfaces");
            for (const auto input : kInputs) ARMGT_CHECK(Run(Scenario::Air, input, true) == reference);
            ARMGT_CHECK(Run(Scenario::Air, Input::LargeBuffer, true) == reference);
            std::puts("[PASS] Direct 192 KiB fragment views, replacement and in-place update");
            std::puts("[PASS] Direct vertex and fragment AIR with zero legacy VS translations");
        } else {
            std::puts("[SKIP] Direct AIR requires a compatible OS and Metal toolchain");
        }
        std::puts("[PASS] All 1024 pixels match for direct and recovered draws");
    }
}
