#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <thread>
#include <vector>

#if __has_include("core/libraries/gnmdriver/gnmdriver_init.h")
#include "core/libraries/gnmdriver/gnmdriver_init.h"
#endif

namespace {

using armgt::MetalGraphicsPm4Decoder;
using armgt::MetalGraphicsPm4Error;
using armgt::MetalGraphicsPm4ErrorCode;
using armgt::MetalGraphicsPm4Flip;
using armgt::MetalGraphicsPm4Result;
using Stage = armgt::MetalGuestGraphicsStage;

constexpr std::array kDrawAuto{0xc0012d00u, 3u, 2u};
constexpr std::array kClearContext{
    0xc0012800u, 0x80000000u, 0x80000000u,
    0xc0001200u, 0u,
    0xc0055800u, 0x2ec47fc0u, 0xffffffffu, 0u, 0u, 0u, 10u,
};
constexpr std::array kSetup{
    0xc0047600u, 0x48u, 0x01234567u, 0x42u, 0x01100000u, 0x06u, // VS
    0xc0017600u, 0x4cu, 0x12345678u,                             // VS user data
    0xc0027600u, 0x8u, 0x0f0f0f0fu, 0x21u,                      // PS
    0xc0027600u, 0x108u, 0x00420000u, 0x31u,                    // HS
    0xc0027600u, 0x148u, 0xabcdef00u, 0x12u,                    // LS
    0xc0026900u, 0x2d5u, 0x45u, 0x0001c413u,                   // LS + HS
    0xc0016900u, 0x2dbu, 0x49u,                                // Tessellator parameters
    0xc0016900u, 0x318u, 0x80354000u,                           // CB0
    0xc0016900u, 0x31cu, 0x00401234u,                           // CB0 info
    0xc0016900u, 0x1c5u, 9u,                                   // Color export
    0xc0017900u, 0x242u, 4u,                                   // Triangle list
    0xc0002a00u, 1u,                                            // 32-bit indices
    0xc0002f00u, 2u,                                            // Instances
    0xffff1000u, 0x80000000u,                                  // NOPs
};

// The pinned GNM PatchFlipRequest rewrites the headers and leaves the NOP padding intact.
constexpr std::array<std::uint32_t, 64> kPatchedFlip{
    0xc0033700u, 0x500u, 0x12345678u, 0x7abcu, 1u,
    0xc0391000u, 0x68750776u, 0xc0044700u,
};
constexpr auto kPatchedFlipLabel = [] {
    auto words = kPatchedFlip;
    words[5] = 0xc0341000u;
    constexpr std::array tail{0xc0033700u, 0x500u, 0x9abcde04u, 0x7bcdu, 0x123u};
    std::ranges::copy(tail, words.begin() + 0x3b);
    return words;
}();
constexpr auto kPatchedFlipInterrupt = [] {
    auto words = kPatchedFlip;
    words[5] = 0xc0331000u;
    constexpr std::array tail{0xc0044700u, 0x3f52fu, 0u, 0x01000000u, 0u, 0u};
    std::ranges::copy(tail, words.begin() + 0x3a);
    return words;
}();
constexpr auto kPatchedFlipInterruptLabel = [] {
    auto words = kPatchedFlip;
    words[5] = 0xc0331000u;
    constexpr std::array tail{0xc0044700u, 0x53fu, 0x9abcde04u, 0x22007bcdu, 0x123u, 0u};
    std::ranges::copy(tail, words.begin() + 0x3a);
    return words;
}();

const std::vector<armgt::MetalGuestDraw>& Draws(const MetalGraphicsPm4Result& result) {
    const auto* draws = std::get_if<std::vector<armgt::MetalGuestDraw>>(&result);
    ARMGT_CHECK(draws);
    return *draws;
}

void CheckError(const MetalGraphicsPm4Result& result, MetalGraphicsPm4ErrorCode code,
                std::size_t offset, std::uint64_t address = 0) {
    const auto* error = std::get_if<MetalGraphicsPm4Error>(&result);
    ARMGT_CHECK(error && error->code == code && error->buffer_address == address &&
                error->dword_offset == offset);
}

void CheckRegisterBankBoundaries() {
    MetalGraphicsPm4Decoder decoder;
    std::vector<armgt::MetalGraphicsBatchOp> batches;
    constexpr std::array words{
        0xc0047600u, 0x10000058u, 11u, 12u, 13u, 14u, // VS, last four user registers
        0xc0037600u, 0x1au, 21u, 22u, 23u,           // PS, trailing hole
        0xc0037600u, 0x47u, 31u, 32u, 33u,           // leading hole then VS
        0xc0026900u, 0x1afu, 41u, 42u,               // PS inputs 30 and 31
        0xc0036900u, 0x1e6u, 51u, 52u, 53u,          // blend 6 and 7, trailing hole
        0xc0012600u, 0xabcdef01u, 0x12345678u,
        0xc0002a00u, 1u, 0xc0002f00u, 4u,
        0xc0012d00u, 3u, 2u,
        0xc0037602u, 0x207u, 4u, 4u, 4u,
        0xc0027602u, 0x20cu, 0x12345678u, 0x80u,
        0xc0027602u, 0x24eu, 61u, 62u,
        0xc0031500u, 1u, 1u, 1u, 1u,
    };
    const auto rc = decoder.DecodeBatches(words, {}, {}, nullptr, {}, &batches);
    ARMGT_CHECK(std::get<std::size_t>(rc) == 1 && batches.size() == 2);
    const auto& state = std::get<armgt::MetalGraphicsDrawBatch>(batches.front()).draws.front().state;
    const auto& vs = state.Program(Stage::Vs);
    ARMGT_CHECK(vs.words[0] == 32 && vs.words[1] == 33 && vs.UserData()[12] == 11 && vs.UserData()[15] == 14);
    ARMGT_CHECK(state.Program(Stage::Ps).UserData()[14] == 21 && state.Program(Stage::Ps).UserData()[15] == 22);
    ARMGT_CHECK(state.shaders.ps_inputs[30] == 41 && state.shaders.ps_inputs[31] == 42);
    ARMGT_CHECK(state.shaders.blend_control[6] == 51 && state.shaders.blend_control[7] == 52);
    ARMGT_CHECK(state.index_base == 0x78abcdef00ull && state.index_type == 1 && state.instances == 4);
    const auto& cs = std::get<armgt::MetalGraphicsPm4Dispatch>(batches.back());
    ARMGT_CHECK(cs.user_data[14] == 61 && cs.user_data[15] == 62);

    constexpr std::array overflow{0xc0027600u, 0x58u, 1u, 2u, 0xc0027600u, 0x3ffu, 3u, 4u};
    CheckError(decoder.Decode(overflow), MetalGraphicsPm4ErrorCode::RegisterRange, 4);
    CheckError(decoder.Decode(words), MetalGraphicsPm4ErrorCode::RegisterRange, 0);
    ARMGT_CHECK(Draws(decoder.Decode(kDrawAuto)).front().state.Program(Stage::Vs).UserData()[12] == 11);
}

void CheckCommandExecutionDecode() {
    using armgt::MetalGraphicsOp;
    using armgt::MetalGuestDraw;
    MetalGraphicsPm4Decoder decoder;
    std::vector<MetalGraphicsOp> ops;
    const auto decode = [&](auto words) {
        return decoder.DecodeCommands(words, {}, {}, nullptr, {}, &ops);
    };
    constexpr std::array commands{
        0xc0016900u, 0x102u, 7u, 0xc0012d00u, 0u, 2u,
        0xc0044700u, 0x528u, 0x1200u, 0x20000000u, 1u, 0u,
        0xc0016900u, 0x102u, 9u, 0xc0012d00u, 3u, 2u,
    };
    ARMGT_CHECK(std::get<std::size_t>(decode(commands)) == 2);
    ARMGT_CHECK(ops.size() == 3);
    ARMGT_CHECK(std::get<MetalGuestDraw>(ops[0]).count == 0);
    ARMGT_CHECK(std::get<MetalGuestDraw>(ops[0]).state.index_offset == 7);
    ARMGT_CHECK(std::get<armgt::MetalGraphicsPm4Fence>(ops[1]).address == 0x1200u);
    ARMGT_CHECK(std::get<MetalGuestDraw>(ops[2]).state.index_offset == 9);

    constexpr std::array incomplete{0xc0016900u, 0x102u, 11u, 0xc0012d00u, 8u, 2u, 0xc0012d00u};
    ARMGT_CHECK(std::get<MetalGraphicsPm4Error>(decode(incomplete)).code == MetalGraphicsPm4ErrorCode::Truncated);
    ARMGT_CHECK(ops.size() == 3 && std::get<MetalGuestDraw>(ops[2]).count == 3);
    ARMGT_CHECK(std::get<std::size_t>(decode(kDrawAuto)) == 1);
    ARMGT_CHECK(ops.size() == 1 && std::get<MetalGuestDraw>(ops[0]).state.index_offset == 9);
    ARMGT_CHECK(std::get<std::size_t>(decoder.DecodeCommands(kDrawAuto, {}, {}, nullptr, {}, nullptr)) == 1);

    std::vector<armgt::MetalGraphicsBatchOp> batches;
    std::vector<std::uint32_t> grouped(commands.begin(), commands.end());
    grouped.insert(grouped.end(), kDrawAuto.begin(), kDrawAuto.end());
    const auto decode_batches = [&](auto words) {
        return decoder.DecodeBatches(words, {}, {}, nullptr, {}, &batches);
    };
    ARMGT_CHECK(std::get<std::size_t>(decode_batches(grouped)) == 3);
    ARMGT_CHECK(batches.size() == 3);
    const auto& prefix = std::get<armgt::MetalGraphicsDrawBatch>(batches[0]).draws;
    ARMGT_CHECK(prefix.size() == 1 && prefix[0].count == 0 && prefix[0].state.index_offset == 7);
    ARMGT_CHECK(std::get<armgt::MetalGraphicsPm4Fence>(batches[1]).address == 0x1200u);
    const auto& suffix = std::get<armgt::MetalGraphicsDrawBatch>(batches[2]).draws;
    ARMGT_CHECK(suffix.size() == 2 && suffix[0].state.index_offset == 9 && suffix[1].state.index_offset == 9);
    ARMGT_CHECK(std::get<MetalGraphicsPm4Error>(decode_batches(incomplete)).code == MetalGraphicsPm4ErrorCode::Truncated);
    ARMGT_CHECK(batches.size() == 3 && std::get<armgt::MetalGraphicsDrawBatch>(batches[2]).draws.size() == 2);
    ARMGT_CHECK(std::get<std::size_t>(decode_batches(kDrawAuto)) == 1);
    ARMGT_CHECK(std::get<armgt::MetalGraphicsDrawBatch>(batches[0]).draws[0].state.index_offset == 9);
}

void CheckDrawState() {
    MetalGraphicsPm4Decoder decoder;
    ARMGT_CHECK(Draws(decoder.Decode(kSetup)).empty());
    constexpr std::array commands{
        0xc0042700u, 6u, 0x11223340u, 0x55u, 3u, 0u,
        0xc0016900u, 0x2d5u, 0u,
        0xc0016900u, 0x102u, 7u,
        0xc0046900u, 0x10fu, std::bit_cast<std::uint32_t>(-2.0f), std::bit_cast<std::uint32_t>(3.0f),
        std::bit_cast<std::uint32_t>(-4.0f), std::bit_cast<std::uint32_t>(5.0f),
        0xc0016900u, 0x206u, 0x9u,
        0xc0012d00u, 3u, 2u,
    };
    const auto result = decoder.Decode(commands);
    const auto& draws = Draws(result);
    ARMGT_CHECK(draws.size() == 2);
    const auto& indexed = draws[0];
    ARMGT_CHECK(indexed.indices && indexed.count == 3 && indexed.initiator == 0);
    ARMGT_CHECK(indexed.indices->address == 0x5511223340ull && indexed.indices->capacity == 6);
    const auto& state = indexed.state;
    ARMGT_CHECK(state.index_type == 1 && state.index_offset == 0 && state.instances == 2);
    ARMGT_CHECK(state.stage_enable == 0x45 && state.primitive == 4 &&
                state.ls_hs_config == 0x0001c413 && state.tess_config == 0x49);
    ARMGT_CHECK(state.color.base == 0x80354000 && state.color.info == 0x00401234 &&
                state.color_export == 9);
    ARMGT_CHECK(state.Program(Stage::Vs).Address() == 0x420123456700ull);
    ARMGT_CHECK(state.Program(Stage::Vs).Resources1() == 0x01100000);
    ARMGT_CHECK(state.Program(Stage::Vs).Resources2() == 0x06);
    ARMGT_CHECK(state.Program(Stage::Vs).UserData()[0] == 0x12345678);
    ARMGT_CHECK(state.Program(Stage::Ps).Address() == 0x210f0f0f0f00ull);
    ARMGT_CHECK(state.Program(Stage::Hs).Address() == 0x310042000000ull);
    ARMGT_CHECK(state.Program(Stage::Ls).Address() == 0x12abcdef0000ull);

    ARMGT_CHECK(!draws[1].indices && draws[1].count == 3 && draws[1].initiator == 2);
    ARMGT_CHECK(draws[1].state.stage_enable == 0 && draws[1].state.index_offset == 7);
    ARMGT_CHECK(state.viewport.control == 0 && state.viewport.xscale == 1.0f);
    const auto& viewport = draws[1].state.viewport;
    ARMGT_CHECK(viewport.control == 0x9 && viewport.xscale == -2.0f && viewport.xoffset == 3.0f &&
                viewport.yscale == -4.0f && viewport.yoffset == 5.0f);
}

void CheckShaderContextSnapshots() {
    constexpr std::array ps_inputs{
        0x400u, 0x401u, 0x402u, 0x403u, 0x404u, 0x405u, 0x406u, 0x407u,
        0x408u, 0x409u, 0x40au, 0x40bu, 0x40cu, 0x40du, 0x40eu, 0x40fu,
        0x410u, 0x411u, 0x412u, 0x413u, 0x414u, 0x415u, 0x416u, 0x417u,
        0x418u, 0x419u, 0x41au, 0x41bu, 0x41cu, 0x41du, 0x41eu, 0x41fu,
    };
    constexpr std::array setup{
        0xc0066900u, 0x1b3u, 0x4102u, 0x4302u, 0u, 0x120u, 0u, 0x01000000u,
        0xc0016900u, 0x1c4u, 0x4u,
        0xc0016900u, 0x1e0u, 0x40010001u,
        0xc0026900u, 0x203u, 0x101u, 0x00080000u,
        0xc0016900u, 0x207u, 0x80u,
        0xc0016900u, 0x205u, 5u,
        0xc0016900u, 0x290u, 0x180003u,
        0xc0016900u, 0x29bu, 2u,
        0xc0016900u, 0x2abu, 16u,
        0xc0016900u, 0x2d7u, 20u,
        0xc0016900u, 0x2ceu, 0x8028u,
        0xc0026900u, 0x2e4u, 3u, 1u,
        0xc0026900u, 0x2a8u, 3u, 5u,
        0xc0016900u, 0x2f8u, 2u,
        0xc0016900u, 0x318u, 0x12000u,
        0xc0016900u, 0x31cu, 0x828u,
        0xc0016900u, 0x381u, 0x17000u,
        0xc0016900u, 0x385u, 0x941u,
        0xc0016900u, 0x1e7u, 0x444u,
        0xc0046900u, 0x105u, 0u, 0u, 0u, 0x3e800000u,
        0xc0016900u, 0x202u, 0x10u,
        0xc0016900u, 0x08fu, 0xf000000fu,
    };
    constexpr std::array rewrites{
        0x0000a191u, 0x325u,
        0xc0026900u, 0x1b0u, 0x615u, 0xdeadu,
        0xc0066900u, 0x1b3u, 0x502u, 0x702u, 0u, 0x43u, 0u, 0u,
        0xc0016900u, 0x1c4u, 0x2u,
        0xc0026900u, 0x1e0u, 0x20030002u, 0xdeadu,
        0xc0026900u, 0x203u, 0x200u, 0x00010000u,
        0xc0016900u, 0x207u, 0x100u,
        0xc0026900u, 0x2a8u, 7u, 11u,
        0xc0016900u, 0x2f8u, 3u,
        0x0000a381u, 0x18000u,
        0x0000a385u, 0x942u,
        0x0000a1e7u, 0x445u,
        0x0000a108u, 0x3f400000u,
    };
    std::vector commands{0xc0206900u, 0x191u};
    commands.insert(commands.end(), ps_inputs.begin(), ps_inputs.end());
    commands.insert(commands.end(), setup.begin(), setup.end());
    commands.insert(commands.end(), kDrawAuto.begin(), kDrawAuto.end());
    commands.insert(commands.end(), rewrites.begin(), rewrites.end());
    commands.insert(commands.end(), kDrawAuto.begin(), kDrawAuto.end());

    MetalGraphicsPm4Decoder decoder;
    const auto result = decoder.Decode(commands);
    const auto& draws = Draws(result);
    ARMGT_CHECK(draws.size() == 2);
    const auto& first = draws[0].state.shaders;
    ARMGT_CHECK(draws[0].state.blend_alpha_bits == 0x3e800000u &&
                draws[1].state.blend_alpha_bits == 0x3f400000u);
    const armgt::MetalGeometryRegisters glyph_geometry{0x180003u, 2, 16, 20, 40, 3, 1};
    ARMGT_CHECK(draws[0].state.geometry == glyph_geometry && draws[0].state.polygon_control == 5);
    ARMGT_CHECK(first.ps_inputs == ps_inputs);
    ARMGT_CHECK(first.ps_input_ena == 0x4102 && first.ps_input_addr == 0x4302 &&
                first.num_interp == 32 && first.barycentric_control == 0x01000000);
    ARMGT_CHECK(first.z_export_format == 4 && first.depth_shader_control == 0x101 &&
                first.clipper_control == 0x00080000 && first.vs_output_control == 0x80);
    ARMGT_CHECK(first.vgt_instance_step_rate_0 == 3 && first.vgt_instance_step_rate_1 == 5 &&
                first.aa_config == 2 && first.blend_control[0] == 0x40010001);
    ARMGT_CHECK(first.color_base[0] == draws[0].state.color.base && first.color_base[0] == 0x12000 &&
                first.color_info[0] == draws[0].state.color.info && first.color_info[0] == 0x828);
    ARMGT_CHECK(first.color_base[7] == 0x17000 && first.color_info[7] == 0x941 &&
                first.blend_control[7] == 0x444 && first.color_control == 0x10 &&
                first.color_shader_mask == 0xf000000f);

    auto rewritten_inputs = ps_inputs;
    rewritten_inputs.front() = 0x325;
    rewritten_inputs.back() = 0x615;
    const auto check_rewrites = [&](const armgt::MetalGuestShaderContext& shaders) {
        ARMGT_CHECK(shaders.ps_inputs == rewritten_inputs);
        ARMGT_CHECK(shaders.ps_input_ena == 0x502 && shaders.ps_input_addr == 0x702 &&
                    shaders.num_interp == 3 && shaders.barycentric_control == 0);
        ARMGT_CHECK(shaders.z_export_format == 2 && shaders.depth_shader_control == 0x200 &&
                    shaders.clipper_control == 0x00010000 && shaders.vs_output_control == 0x100);
        ARMGT_CHECK(shaders.vgt_instance_step_rate_0 == 7 && shaders.vgt_instance_step_rate_1 == 11 &&
                    shaders.aa_config == 3 && shaders.blend_control[0] == 0x20030002);
        ARMGT_CHECK(shaders.color_base[7] == 0x18000 && shaders.color_info[7] == 0x942 &&
                    shaders.blend_control[7] == 0x445);
    };
    check_rewrites(draws[1].state.shaders);

    std::vector invalid{0x0000a191u, 0u, 0x0000a1b0u, 0u};
    invalid.insert(invalid.end(), setup.begin(), setup.end());
    invalid.insert(invalid.end(), kDrawAuto.begin(), kDrawAuto.end());
    invalid.push_back(kDrawAuto.front());
    CheckError(decoder.Decode(invalid), MetalGraphicsPm4ErrorCode::Truncated, invalid.size() - 1);
    const auto after_failure = decoder.Decode(kDrawAuto);
    check_rewrites(Draws(after_failure).at(0).state.shaders);
    ARMGT_CHECK(Draws(after_failure).at(0).state.blend_alpha_bits == 0x3f400000u);

    ARMGT_CHECK(Draws(decoder.Decode(kClearContext)).empty());
    const auto after_clear = decoder.Decode(kDrawAuto);
    ARMGT_CHECK(Draws(after_clear).at(0).state.geometry == armgt::MetalGeometryRegisters{});
    ARMGT_CHECK(Draws(after_clear).at(0).state.polygon_control == 4);
    ARMGT_CHECK(Draws(after_clear).at(0).state.blend_alpha_bits == 0);
    const auto& reset = Draws(after_clear).at(0).state.shaders;
    ARMGT_CHECK(std::ranges::all_of(reset.ps_inputs, [](auto value) { return value == 0; }));
    ARMGT_CHECK(reset.ps_input_ena == 0 && reset.ps_input_addr == 0 && reset.num_interp == 2 &&
                reset.barycentric_control == 0 && reset.z_export_format == 0 &&
                reset.depth_shader_control == 0 && reset.clipper_control == 0x00090000 &&
                reset.vs_output_control == 0 && reset.vgt_instance_step_rate_0 == 0 &&
                reset.vgt_instance_step_rate_1 == 0 && reset.aa_config == 0 &&
                reset.blend_control[0] == 0);
    ARMGT_CHECK(reset.color_base[0] == 0 && reset.color_info[0] == 0 && reset.color_base[7] == 0 &&
                reset.color_info[7] == 0 && reset.blend_control[7] == 0 && reset.color_control == 0 &&
                reset.color_shader_mask == 0);
}

void CheckInitialization() {
    using Code = MetalGraphicsPm4ErrorCode;
    MetalGraphicsPm4Decoder decoder;
    ARMGT_CHECK(Draws(decoder.Decode(kSetup)).empty());
    const auto inspect = [&] { return Draws(decoder.Decode(kDrawAuto)).front().state; };
    ARMGT_CHECK(!inspect().scissor.mode_control_written);
    ARMGT_CHECK(Draws(decoder.Decode(std::array{0xc0016900u, 0x292u, 0u})).empty());
    ARMGT_CHECK(inspect().scissor.mode_control_written && !inspect().scissor.mode_control);
    ARMGT_CHECK(Draws(decoder.Decode(std::array{0x0000a292u, 3u})).empty());
    ARMGT_CHECK(inspect().scissor.mode_control_written && inspect().scissor.mode_control == 3);
    auto invalid = kClearContext;
    invalid[1] |= 1u; // Context register loading is outside the init sequence.
    CheckError(decoder.Decode(invalid), Code::PacketFlags, 0);
    invalid = kClearContext;
    invalid[4] = 1;
    CheckError(decoder.Decode(invalid), Code::PacketFlags, 3);
    invalid = kClearContext;
    invalid[9] = 1; // Acquire has a memory base.
    CheckError(decoder.Decode(invalid), Code::Opcode, 5);
    CheckError(decoder.Decode(std::span{kClearContext}.subspan(5)), Code::Opcode, 0);
    ARMGT_CHECK(inspect().Program(Stage::Vs).Address() == 0x420123456700ull);

    ARMGT_CHECK(Draws(decoder.Decode(kClearContext)).empty());
    const auto reset = inspect();
    ARMGT_CHECK(!reset.scissor.mode_control_written && !reset.scissor.mode_control);
    ARMGT_CHECK(reset.Program(Stage::Vs).Address() == 0 &&
                reset.Program(Stage::Vs).UserData()[0] == 0 && reset.color.base == 0 &&
                reset.color_target_mask == 0xdeadbeefu && reset.stage_enable == 0 &&
                reset.ls_hs_config == 0 && reset.tess_config == 0 &&
                reset.index_type == 0 && reset.instances == 0 && reset.primitive == 0);

    constexpr std::array type0_and_config{
        0x00012c48u, 0xabcdu, 0x72u, // Two SH registers, absolute DWORD addresses.
        0x0000c242u, 4u,             // Primitive type.
        0x0000a08eu, 0xfu,           // Color target mask.
        0xc0016800u, 0xbffu, 1u,    // Last config register.
    };
    ARMGT_CHECK(Draws(decoder.Decode(type0_and_config)).empty());
    const auto configured = inspect();
    ARMGT_CHECK(configured.Program(Stage::Vs).Address() == 0x720000abcd00ull &&
                configured.primitive == 4 && configured.color_target_mask == 0xfu);
    CheckError(decoder.Decode(std::array{0x0001cfffu, 1u, 2u}), Code::RegisterRange, 0);
    CheckError(decoder.Decode(std::array{0x0001cfffu, 1u}), Code::Truncated, 0);
    CheckError(decoder.Decode(std::array{0xc0016800u, 0xc00u, 1u}), Code::RegisterRange, 0);
    CheckError(decoder.Decode(std::array{0xc0016900u, 0x1000008eu, 0u}), Code::RegisterRange, 0);
    ARMGT_CHECK(inspect().color_target_mask == 0xfu);
}

void CheckGuestDepthPasses() {
    using namespace armgt;
    MetalGraphicsPm4Decoder decoder;
    constexpr auto base = 0x72008000u;
    constexpr std::array commands{
        0xc0086900u, 0x10u, (5u << 20) | 3u, 0u, base, 0u, base, 0u, 7u | (7u << 11), 63u,
        0xc0016900u, 0x00bu, std::bit_cast<std::uint32_t>(0.25f),
        0xc0016900u, 0x005u, base + 0x1000u,
        0xc0016900u, 0x2afu, 0x14u,
        0xc0016900u, 0x000u, 1u,
        0xc0016900u, 0x200u, 0x46u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x000u, 0u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x66u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0u,
        0xc0012d00u, 3u, 2u,
    };
    const auto result = decoder.Decode(commands);
    const auto& draws = Draws(result);
    ARMGT_CHECK(draws.size() == 4);
    ARMGT_CHECK(draws[0].state.depth.htile_base == base + 0x1000u && draws[0].state.depth.htile_surface == 0x14u);
    std::string error;
    const auto clear = ResolveMetalGuestDepth(draws[0].state.depth, error);
    const auto producer = ResolveMetalGuestDepth(draws[1].state.depth, error);
    const auto body = ResolveMetalGuestDepth(draws[2].state.depth, error);
    const auto disabled = ResolveMetalGuestDepth(draws[3].state.depth, error);
    ARMGT_CHECK(clear && clear->surface && clear->compare == MetalDepthCompare::Greater &&
                !clear->write && clear->clear == 0.25f);
    ARMGT_CHECK(producer && producer->surface == clear->surface &&
                producer->write && !producer->clear && producer->guest_slice_bytes == 16384u);
    ARMGT_CHECK(body && body->surface == producer->surface && body->write &&
                body->compare == MetalDepthCompare::GreaterEqual);
    ARMGT_CHECK(disabled && !disabled->surface && !disabled->write &&
                disabled->compare == MetalDepthCompare::Always);
    constexpr std::array sampled{
        base, (4u << 20) | (7u << 26), 63u | (63u << 14), (5u << 20) | (9u << 28),
        63u << 13, 0u, 0u, 0u,
    };
    const auto single = DecodeMetalGuestSampledDepth(sampled, MetalGuestTextureFormat::Depth32,
                                                     MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(single && single->surface == *producer->surface && single->slices == MetalDepthSlices{});
    ARMGT_CHECK(!DecodeMetalGuestSampledDepth(sampled, MetalGuestTextureFormat::Depth16,
                                             MetalGuestTextureType::Texture2D));
    auto unsupported = draws[1].state.depth;
    ++unsupported.z_write_base;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
    ARMGT_CHECK(error.find("different read and write bases") != std::string::npos);
    ARMGT_CHECK(error.find("read=0x72008000 write=0x72008001") != std::string::npos);
    unsupported = draws[1].state.depth;
    unsupported.view = 1u;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
    ARMGT_CHECK(error.find("reversed slice range") != std::string::npos);
    unsupported = draws[1].state.depth;
    unsupported.z_info |= 2u << 2;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
    ARMGT_CHECK(error.find("requires multisample storage") != std::string::npos);
    ARMGT_CHECK(error.find("samples=4") != std::string::npos);
    unsupported = draws[0].state.depth;
    unsupported.clear_value_bits = 0x7fc00000u;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));

    auto layer_clear = draws[0].state.depth;
    layer_clear.view = 1u | (3u << 13);
    const auto layer_pass = ResolveMetalGuestDepth(layer_clear, error);
    constexpr MetalDepthSlices tail_slices{1, 3};
    ARMGT_CHECK(layer_pass && layer_pass->surface == producer->surface &&
                layer_pass->slices == tail_slices && layer_pass->clear && !layer_pass->write);
    auto layer_draw = draws[1].state.depth;
    layer_draw.view = 3u | (3u << 13);
    const auto last_layer = ResolveMetalGuestDepth(layer_draw, error);
    constexpr MetalDepthSlices last_slice{3, 1};
    ARMGT_CHECK(last_layer && last_layer->slices == last_slice && last_layer->write);

    constexpr MetalGuestDepthRegisters layered_read{
        .view = 0xa000,
        .z_info = 0x80000003,
        .z_read_base = 0x800b4600,
        .z_write_base = 0x800b4600,
        .size = 0xf81f,
        .slice = 0x3ff,
        .control = 0x7007a2,
        .control_written = true,
    };
    const auto load = ResolveMetalGuestDepth(layered_read, error);
    constexpr MetalGuestDepthSurface layered_surface{0x800b460000, 256, 256, MetalGuestTextureFormat::Depth32, 0};
    constexpr MetalDepthSlices layered_slices{0, 6};
    ARMGT_CHECK(load && load->surface == layered_surface && load->slices == layered_slices &&
                load->guest_slice_bytes == 256u * 256u * sizeof(float) &&
                load->compare == MetalDepthCompare::Equal && !load->write && !load->clear);

    constexpr std::array stencil_commands{
        0xc0086900u, 0x10u, 0xa0000003u, 1u, base, base + 0x1000u, base, base + 0x1000u, 0xf83fu, 0x7ffu,
        0xc0036900u, 0x10bu, 0x330033u, 0xaa00u, 0x23u,
        0xc0016900u, 0x002u, 0u,
        0xc0016900u, 0x000u, 0x60u,
        0xc0016900u, 0x200u, 0x7007e7u,
        0xc0012d00u, 3u, 2u,
    };
    const auto stencil_result = decoder.Decode(stencil_commands);
    auto stencil = Draws(stencil_result).front().state.depth;
    ARMGT_CHECK(stencil.stencil_control == 0x330033u && stencil.stencil_ref_front == 0xaa00u &&
                stencil.stencil_ref_back == 0x23u && stencil.stencil_read_base == base + 0x1000u);
    const auto no_stencil_effect = ResolveMetalGuestDepth(stencil, error);
    ARMGT_CHECK(no_stencil_effect && no_stencil_effect->compare == MetalDepthCompare::GreaterEqual &&
                no_stencil_effect->write);
    stencil.stencil_ref_front |= 0xffu << 16;
    ARMGT_CHECK(!ResolveMetalGuestDepth(stencil, error) && error.find("requires a stencil attachment") != std::string::npos);
    stencil.stencil_control = 3u; // Replace on the unreachable stencil-fail path.
    ARMGT_CHECK(ResolveMetalGuestDepth(stencil, error));
    stencil.control &= ~(1u << 20); // Back-face comparison is no longer Always.
    stencil.stencil_ref_back |= 0xff00u;
    ARMGT_CHECK(!ResolveMetalGuestDepth(stencil, error));
    stencil.stencil_info = 0;
    ARMGT_CHECK(ResolveMetalGuestDepth(stencil, error));
    stencil = Draws(stencil_result).front().state.depth;
    stencil.stencil_info = 0x20000001u;
    stencil.stencil_control = 0x10010u;
    stencil.stencil_ref_front = stencil.stencil_ref_back = 0xff0000u;
    const auto writes_stencil = ResolveMetalGuestDepth(stencil, error);
    ARMGT_CHECK(writes_stencil && writes_stencil->raw_write && writes_stencil->stencil &&
                writes_stencil->stencil->address == (std::uint64_t{base + 0x1000u} << 8) &&
                writes_stencil->stencil->state.front.pass == MetalStencilOp::Zero && writes_stencil->stencil->Writes());
    auto compressed_stencil = stencil;
    compressed_stencil.render_control &= ~(1u << 6);
    const auto compressed_depth = ResolveMetalGuestDepth(compressed_stencil, error);
    ARMGT_CHECK(compressed_depth && compressed_depth->write && !compressed_depth->raw_write);
    ++stencil.stencil_write_base;
    ARMGT_CHECK(!ResolveMetalGuestDepth(stencil, error));

    constexpr std::array read_only_stencil_commands{
        0xc0086900u, 0x10u, 0xa0000003u, 0x20000001u, 0x80058000u, 0x80061000u,
        0x80058000u, 0x80061000u, 0x478ffu, 0x8fffu,
        0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
        0xc0016900u, 0x002u, 0u,
        0xc0016900u, 0x000u, 0x60u,
        0xc0016900u, 0x200u, 0x7007a3u,
        0xc0012d00u, 3u, 2u,
    };
    const auto read_only_stencil_result = decoder.Decode(read_only_stencil_commands);
    const auto read_only_stencil = ResolveMetalGuestDepth(Draws(read_only_stencil_result).front().state.depth, error);
    constexpr MetalGuestDepthSurface read_only_surface{0x8005800000ull, 2048, 1152, MetalGuestTextureFormat::Depth32, 0};
    ARMGT_CHECK(read_only_stencil && read_only_stencil->surface == read_only_surface &&
                read_only_stencil->compare == MetalDepthCompare::Equal && !read_only_stencil->write &&
                !read_only_stencil->clear && !read_only_stencil->raw_write && read_only_stencil->stencil &&
                read_only_stencil->stencil->address == 0x8006100000ull);

    auto color_only = Draws(read_only_stencil_result).front().state.depth;
    color_only.z_info = color_only.stencil_info = 0;
    color_only.control = 0x2002e2u;
    const auto no_attachment = ResolveMetalGuestDepth(color_only, error);
    ARMGT_CHECK(no_attachment && !no_attachment->surface && !no_attachment->stencil &&
                no_attachment->compare == MetalDepthCompare::Always && !no_attachment->write);
    color_only.z_info = 3u;
    color_only.z_read_base = 0;
    color_only.render_control |= 1u;
    color_only.control |= 4u;
    const auto unbound = ResolveMetalGuestDepth(color_only, error);
    ARMGT_CHECK(unbound && !unbound->surface && !unbound->write && !unbound->clear);

    auto htile_depth_raw_stencil = Draws(read_only_stencil_result).front().state.depth;
    htile_depth_raw_stencil.control = 0x7007e7u;
    htile_depth_raw_stencil.render_control = 0;
    const auto run83 = ResolveMetalGuestDepth(htile_depth_raw_stencil, error);
    ARMGT_CHECK(run83 && run83->surface == read_only_surface && run83->write && !run83->raw_write &&
                run83->compare == MetalDepthCompare::GreaterEqual && run83->stencil && run83->stencil->Writes() &&
                run83->stencil->state.front.pass == MetalStencilOp::Zero);
    htile_depth_raw_stencil.stencil_info = 1u; // Stencil participates in HTILE.
    ARMGT_CHECK(!ResolveMetalGuestDepth(htile_depth_raw_stencil, error));

    auto stencil_only = Draws(read_only_stencil_result).front().state.depth;
    stencil_only.control = 0x2002c1u;
    stencil_only.stencil_control = 0;
    stencil_only.stencil_ref_front = stencil_only.stencil_ref_back = 0xff8080u;
    const auto test_stencil = ResolveMetalGuestDepth(stencil_only, error);
    ARMGT_CHECK(test_stencil && !test_stencil->surface && !test_stencil->write && test_stencil->stencil &&
                test_stencil->stencil->address == 0x8006100000ull && !test_stencil->stencil->Writes());
    const auto& captured = *test_stencil->stencil;
    ARMGT_CHECK(captured.state.front.compare == MetalDepthCompare::Equal && captured.state.back == captured.state.front &&
                captured.state.front.read_mask == 0x80 && captured.references.front == 0x80 &&
                captured.references.back == 0x80);
    auto invalid_depth_with_stencil = stencil_only;
    invalid_depth_with_stencil.z_info = 0;
    invalid_depth_with_stencil.control |= 6u;
    const auto independent_stencil = ResolveMetalGuestDepth(invalid_depth_with_stencil, error);
    ARMGT_CHECK(independent_stencil && !independent_stencil->surface && !independent_stencil->write &&
                independent_stencil->compare == MetalDepthCompare::Always && independent_stencil->stencil &&
                independent_stencil->stencil->state.front == captured.state.front);
    stencil_only.control = 0x501u; // Front NotEqual controls both faces.
    stencil_only.stencil_ref_front = 0x550fff80u;
    stencil_only.stencil_control = 0x40u; // The compare and replacement require conflicting low bits.
    ARMGT_CHECK(!ResolveMetalGuestDepth(stencil_only, error) && error.find("cannot represent exactly") != std::string::npos);
    stencil_only.stencil_ref_front = 0x550f8080u;
    const auto replaces = ResolveMetalGuestDepth(stencil_only, error);
    ARMGT_CHECK(replaces && replaces->stencil && replaces->stencil->Writes() &&
                replaces->stencil->state.front.pass == MetalStencilOp::Replace &&
                replaces->stencil->state.back == replaces->stencil->state.front &&
                replaces->stencil->references.front == 0x85 && replaces->stencil->references.back == 0x85);

    constexpr std::array cube_commands{
        0xc0086900u, 0x10u, 0x80000003u, 0x20000001u, 0x800b4600u, 0x800b5e00u,
        0x800b4600u, 0x800b5e00u, 0xf81fu, 0x3ffu,
        0xc0036900u, 0x10bu, 0x10010u, 0xff0000u, 0xff0000u,
        0xc0016900u, 0x002u, 0xa000u,
        0xc0016900u, 0x000u, 0u,
        0xc0016900u, 0x200u, 0x7007e7u,
        0xc0012d00u, 3u, 2u,
    };
    const auto cube_decoded = decoder.Decode(cube_commands);
    const auto cube = ResolveMetalGuestDepth(Draws(cube_decoded).front().state.depth, error);
    ARMGT_CHECK(cube && cube->surface == layered_surface && cube->slices == layered_slices &&
                cube->guest_slice_bytes == 0x40000u && cube->raw_write && cube->stencil &&
                cube->compare == MetalDepthCompare::GreaterEqual && cube->stencil->slices == layered_slices &&
                cube->stencil->address == 0x800b5e0000ull && cube->stencil->Writes());
    const auto cube_s8 = DescribeMetalStencilBacking(*cube->surface, cube->stencil->address, cube->slices.count);
    ARMGT_CHECK(cube_s8 && cube_s8->layers == 6 && cube_s8->mips.front().guest_slice_bytes == 0x10000u &&
                cube_s8->GuestReadBytes() == 0x60000u);

    auto array = sampled;
    array[3] = (5u << 20) | (13u << 28);
    array[4] |= 3u;
    array[5] = 1u | (3u << 13);
    const auto view = DecodeMetalGuestSampledDepth(array, MetalGuestTextureFormat::Depth32,
                                                   MetalGuestTextureType::Texture2DArray);
    ARMGT_CHECK(view && view->surface == *producer->surface && view->slices == tail_slices);
    const auto layer_view = DecodeMetalGuestSampledDepth(array, MetalGuestTextureFormat::Depth32,
                                                         MetalGuestTextureType::Texture2D);
    ARMGT_CHECK(layer_view && layer_view->slices.first == 1 && layer_view->slices.count == 1);
    array[5] = 1u | (4u << 13);
    ARMGT_CHECK(!DecodeMetalGuestSampledDepth(array, MetalGuestTextureFormat::Depth32,
                                             MetalGuestTextureType::Texture2DArray));

    MetalDepthContents contents;
    ARMGT_CHECK(!contents.Has(tail_slices));
    contents.Initialize(last_slice);
    ARMGT_CHECK(contents.Has(last_slice) && !contents.Has(tail_slices));
    contents.Initialize(tail_slices);
    ARMGT_CHECK(contents.Has(tail_slices) && !contents.Has({0, 4}));
    contents.Initialize({kMetalDepthSliceLimit - 1, 2});
    ARMGT_CHECK(!contents.HasSlice(kMetalDepthSliceLimit - 1));
    contents.Initialize({0, 1});
    ARMGT_CHECK(contents.Has({0, 4}) && !contents.Has({0, 5}));
}

void CheckMultisampledGuestDepth() {
    using namespace armgt;
    // Run87's layout-overlay depth and stencil register transitions.
    constexpr std::array packets{
        0xc0086900u, 0x010u, 0xa0102007u, 0x20102001u, 0x800a2580u, 0x800a3580u,
        0x800a2580u, 0x800a3580u, 0xf83fu, 0x7ffu,
        0xc0016900u, 0x005u, 0x800a2508u,
        0xc0016900u, 0x2afu, 8u,
        0xc0016900u, 0x200u, 0x7007e6u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x5005e3u,
        0xc0036900u, 0x10bu, 0x30030u, 0x10101u, 0x10101u,
        0xc0012d00u, 3u, 2u,
        0xc0016900u, 0x200u, 0x5005e2u,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto decoded = decoder.Decode(packets);
    const auto& draws = Draws(decoded);
    ARMGT_CHECK(draws.size() == 3);
    std::string error;
    const auto write = ResolveMetalGuestDepth(draws[0].state.depth, error);
    const auto stencil = ResolveMetalGuestDepth(draws[1].state.depth, error);
    const auto compare = ResolveMetalGuestDepth(draws[2].state.depth, error);
    constexpr MetalGuestDepthSurface surface{
        0x800a258000ull, 512, 256, MetalGuestTextureFormat::Depth32, 1, 2,
    };
    ARMGT_CHECK(write && write->surface == surface && write->guest_slice_bytes == 0x100000 &&
                write->compare == MetalDepthCompare::GreaterEqual && write->write && !write->clear &&
                !write->raw_write && !write->stencil);
    ARMGT_CHECK(stencil && stencil->surface == surface && !stencil->write && stencil->stencil &&
                stencil->stencil->address == 0x800a358000ull && stencil->stencil->sample_count == 2 &&
                stencil->stencil->Writes());
    const auto& front = stencil->stencil->state.front;
    ARMGT_CHECK(front.compare == MetalDepthCompare::NotEqual && front.read_mask == 1 && front.write_mask == 1 &&
                front.pass == MetalStencilOp::Replace && front.depth_fail == MetalStencilOp::Keep &&
                stencil->stencil->state.back == front && stencil->stencil->references.front == 1 &&
                stencil->stencil->references.back == 1);
    ARMGT_CHECK(compare && compare->surface == surface && compare->compare == MetalDepthCompare::GreaterEqual &&
                !compare->write && !compare->stencil);
    ARMGT_CHECK(!DescribeMetalDepthBacking(surface, 0x100000, 1));
    ARMGT_CHECK(!DescribeMetalStencilBacking(surface, 0x800a358000ull, 1));

    auto unsupported = draws[1].state.depth;
    unsupported.stencil_info ^= 1u << 29;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
    unsupported = draws[0].state.depth;
    unsupported.view = 1u << 13;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
    unsupported = draws[0].state.depth;
    unsupported.z_info ^= 1u << 13;
    ARMGT_CHECK(!ResolveMetalGuestDepth(unsupported, error));
}

void CheckVideoOutWait() {
    using Code = MetalGraphicsPm4ErrorCode;
    constexpr std::uint64_t label = 0x7201400008ull;
    constexpr std::array wait{
        0xc0053c00u, 0x13u, static_cast<std::uint32_t>(label),
        static_cast<std::uint32_t>(label >> 32), 0u, 0xffffffffu, 10u,
    };
    constexpr std::array configure{0xc0016900u, 0x102u, 19u};
    constexpr std::uint64_t child = 0x100098000ull;
    constexpr std::array draw_ib{0xc0023f00u, 0x98000u, 1u,
                                  static_cast<std::uint32_t>(kDrawAuto.size())};
    std::vector<std::uint32_t> dcb(configure.begin(), configure.end());
    dcb.insert(dcb.end(), wait.begin(), wait.end());
    dcb.insert(dcb.end(), draw_ib.begin(), draw_ib.end());

    MetalGraphicsPm4Decoder decoder;
    bool ready = false;
    unsigned reads = 0;
    const auto read_draw = [&](std::uint64_t address, std::span<std::uint32_t> out) {
        ARMGT_CHECK(address == child && out.size() == kDrawAuto.size());
        std::ranges::copy(kDrawAuto, out.begin());
        ++reads;
        return true;
    };
    const auto check = [&](std::uint64_t address) -> std::optional<bool> {
        return address == label ? std::optional{ready} : std::nullopt;
    };
    const auto blocked = decoder.Decode(dcb, {}, read_draw, nullptr, check);
    CheckError(blocked, Code::WaitPending, configure.size());
    ARMGT_CHECK(std::get<MetalGraphicsPm4Error>(blocked).wait_address == label && reads == 0);
    ARMGT_CHECK(Draws(decoder.Decode(kDrawAuto)).front().state.index_offset == 0);
    ready = true;
    const auto resumed = decoder.Decode(dcb, {}, read_draw, nullptr, check);
    ARMGT_CHECK(reads == 1 && Draws(resumed).size() == 1 &&
                Draws(resumed).front().state.index_offset == 19);
    ARMGT_CHECK(Draws(decoder.Decode(kDrawAuto)).front().state.index_offset == 19);

    auto invalid = wait;
    invalid[2] += 4;
    CheckError(decoder.Decode(invalid, {}, {}, nullptr, check), Code::Opcode, 0);
    invalid[2] += 4;
    CheckError(decoder.Decode(invalid, {}, {}, nullptr, check), Code::Opcode, 0);
    invalid = wait;
    invalid[5] = 0xff;
    CheckError(decoder.Decode(invalid, {}, {}, nullptr, check), Code::Opcode, 0);
    CheckError(decoder.Decode(wait), Code::Opcode, 0);
    std::vector<std::uint32_t> mid_draw(kDrawAuto.begin(), kDrawAuto.end());
    mid_draw.insert(mid_draw.end(), wait.begin(), wait.end());
    CheckError(decoder.Decode(mid_draw, {}, {}, nullptr, check), Code::Opcode, kDrawAuto.size());

    constexpr std::array indirect{0xc0023f00u, 0x98000u, 1u, static_cast<std::uint32_t>(wait.size())};
    CheckError(decoder.Decode(indirect, {}, [&](std::uint64_t, std::span<std::uint32_t> out) {
        std::ranges::copy(wait, out.begin());
        return true;
    }, nullptr, check), Code::Opcode, 0, 0x100098000ull);
}

#if __has_include("core/libraries/gnmdriver/gnmdriver_init.h")
void CheckPinnedInitialization() {
    using namespace Libraries::GnmDriver;
    const std::span<const std::uint32_t> init_sequences[]{
        InitSequence, InitSequence175, InitSequence200, InitSequence200Neo, InitSequence200NeoCompat,
        InitSequence350, InitSequence350Neo, InitSequence350NeoCompat,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto run = [&](std::span<const std::uint32_t> sequence) {
        ARMGT_CHECK(Draws(decoder.Decode(kSetup)).empty());
        ARMGT_CHECK(Draws(decoder.Decode(sequence)).empty());
        const auto result = decoder.Decode(kDrawAuto);
        const auto& state = Draws(result).front().state;
        ARMGT_CHECK(state.Program(Stage::Vs).Address() == 0 && state.stage_enable == 0 &&
                    state.index_offset == 0 && state.instances == 1 && state.color.base == 0 &&
                    state.color_target_mask == 0xdeadbeefu);
    };
    for (const auto sequence : init_sequences) {
        run(sequence);
        std::array<std::uint32_t, HwInitPacketSize> hardware{};
        auto out = std::ranges::copy(kClearContext, hardware.begin()).out;
        out = std::ranges::copy(sequence.subspan(2), out).out;
        *out = 0xc0001000u | (static_cast<std::uint32_t>(hardware.end() - out - 2) << 16);
        run(hardware);
    }
    const std::span<const std::uint32_t> contexts[]{
        CtxInitSequence, CtxInitSequenceNeo, CtxInitSequence400,
        CtxInitSequence400Neo, CtxInitSequence400NeoCompat,
    };
    for (std::size_t i = 0; i < std::size(contexts); ++i) {
        std::array<std::uint32_t, HwInitPacketSize> hardware{};
        std::ranges::copy(contexts[i], hardware.begin());
        run(std::span{hardware}.first(i < 2 ? 0x20 : HwInitPacketSize));
    }
    std::puts("Verified pinned shadGT GNM startup and context initialization packet arrays");
}
#endif

void CheckIndexedIndirectDraw() {
    MetalGraphicsPm4Decoder decoder;
    std::vector<armgt::MetalGraphicsOp> ops;
    constexpr std::array dcb{
        0xc0021100u, 1u, 0x78000u, 0x72u,
        0xc0012600u, 0x2000u, 0x72u,
        0xc0001300u, 256u,
        0xc0032500u, 0x80u, 0x4eu, 0x50u, 0u,
        0xc0012d00u, 3u, 2u,
    };
    const auto draws = Draws(decoder.Decode(dcb, {}, {}, {}, {}, &ops));
    ARMGT_CHECK(draws.size() == 2 && ops.size() == 2);
    const auto& indexed = draws[0];
    ARMGT_CHECK(indexed.indirect_args_address == 0x7200078080ull);
    ARMGT_CHECK(indexed.indices && indexed.indices->address == 0x7200002000ull &&
                indexed.indices->capacity == 256);
    ARMGT_CHECK(indexed.state.shaders.vertex_sgpr_offset == 0x4e &&
                indexed.state.shaders.instance_sgpr_offset == 0x50);
    ARMGT_CHECK(!draws[1].indirect_args_address && !draws[1].state.shaders.vertex_sgpr_offset &&
                !draws[1].state.shaders.instance_sgpr_offset);
    std::vector<armgt::MetalGraphicsBatchOp> batches;
    ARMGT_CHECK(std::get<std::size_t>(decoder.DecodeBatches(dcb, {}, {}, {}, {}, &batches)) == 2);
    auto& batch = std::get<armgt::MetalGraphicsDrawBatch>(batches.at(0));
    ARMGT_CHECK(batch.draws.size() == 2 && batch.draws[0].indirect_args_address == indexed.indirect_args_address);
    ARMGT_CHECK(batch.draws[0].state.shaders.vertex_sgpr_offset == 0x4e);
    ARMGT_CHECK(batch.draws[0].state.shaders.instance_sgpr_offset == 0x50);
    ARMGT_CHECK(!batch.draws[1].state.shaders.vertex_sgpr_offset);
    batch.first = batch.draws.size();
    decoder.RecycleDrawBatch(std::move(batch));
    ARMGT_CHECK(std::get<std::size_t>(decoder.DecodeBatches(kDrawAuto, {}, {}, {}, {}, &batches)) == 1);
    const auto& next = std::get<armgt::MetalGraphicsDrawBatch>(batches.at(0));
    ARMGT_CHECK(next.first == 0 && next.draws.size() == 1);
    ARMGT_CHECK(!next.draws[0].indices && !next.draws[0].indirect_args_address);
    ARMGT_CHECK(!next.draws[0].state.shaders.vertex_sgpr_offset && !next.draws[0].first_instance);
    auto corrupt = dcb;
    corrupt[10] = 3;
    CheckError(decoder.Decode(corrupt, {}, {}, {}, {}, &ops), MetalGraphicsPm4ErrorCode::PacketFlags, 9);
    corrupt = dcb;
    corrupt[11] = 0x14c;
    CheckError(decoder.Decode(corrupt, {}, {}, {}, {}, &ops), MetalGraphicsPm4ErrorCode::PacketFlags, 9);
}

void CheckIndirectAndRollback() {
    MetalGraphicsPm4Decoder decoder;
    constexpr std::uint64_t child_address = 0x100098000ull;
    const std::array indirect{0xc0023f00u, 0x00098000u, 1u,
                              0x01900000u | static_cast<std::uint32_t>(kSetup.size())};
    const auto read_setup = [](std::uint64_t address, std::span<std::uint32_t> out) {
        if (address != child_address || out.size() != kSetup.size()) return false;
        std::ranges::copy(kSetup, out.begin());
        return true;
    };
    CheckError(decoder.Decode(indirect), MetalGraphicsPm4ErrorCode::IndirectRead, 0);
    ARMGT_CHECK(Draws(decoder.Decode(indirect, {}, read_setup)).empty());
    auto reserved_ib = indirect;
    reserved_ib[3] |= 1u << 21;
    CheckError(decoder.Decode(reserved_ib, {}, read_setup),
               MetalGraphicsPm4ErrorCode::IndirectBuffer, 0);

    // REWIND publication barrier: pending when bit 31 is 0, ready when bit 31 is 1.
    std::vector<std::uint32_t> rewind_dcb{0xc0016900u, 0x102u, 23u, 0xc0005900u, 0u};
    rewind_dcb.insert(rewind_dcb.end(), kDrawAuto.begin(), kDrawAuto.end());
    CheckError(decoder.Decode(rewind_dcb), MetalGraphicsPm4ErrorCode::RewindPending, 3);
    ARMGT_CHECK(Draws(decoder.Decode(kDrawAuto)).front().state.index_offset == 0);
    rewind_dcb[4] = 0x80000000u;
    const auto rewind_draws = Draws(decoder.Decode(rewind_dcb));
    ARMGT_CHECK(rewind_draws.size() == 1 && rewind_draws.front().state.index_offset == 23);
    constexpr std::array rewind_in_ib{0xc0023f00u, 0x00098000u, 1u, 2u};
    CheckError(decoder.Decode(rewind_in_ib, {}, [&](std::uint64_t, std::span<std::uint32_t> out) {
        out[0] = 0xc0005900u;
        out[1] = 0x80000000u;
        return true;
    }), MetalGraphicsPm4ErrorCode::Opcode, 0, child_address);
    ARMGT_CHECK(Draws(decoder.Decode(std::array{0xc0016900u, 0x102u, 0u})).empty());

    // EVENT_WRITE_EOP fence + WAIT_REG_MEM + PFP_SYNC_ME + EVENT_WRITE decoded when ops output is provided.
    std::vector<armgt::MetalGraphicsOp> ops;
    constexpr std::array eop_fence_dcb{
        0xc0004200u, 0u,                                                // PFP_SYNC_ME
        0xc0004600u, 0x4u,                                              // EVENT_WRITE
        0xc0044700u, 0x528u, 0x12345678u, 0x22000072u, 0xabcdef01u, 0u, // EVENT_WRITE_EOP (Data32 + IRQ)
        0xc0053c00u, 0x13u, 0x12345678u, 0x72u, 0xabcdef01u, 0xffffffffu, 10u, // WAIT_REG_MEM
    };
    ARMGT_CHECK(Draws(decoder.Decode(eop_fence_dcb, {}, {}, nullptr, {}, &ops)).empty());
    ARMGT_CHECK(ops.size() == 2);
    const auto* fence = std::get_if<armgt::MetalGraphicsPm4Fence>(&ops[0]);
    ARMGT_CHECK(fence && fence->address == 0x7212345678ull &&
                fence->value == 0xabcdef01u &&
                fence->data_kind == armgt::MetalGraphicsPm4Fence::DataKind::Data32 &&
                fence->signal_eop_interrupt);
    const auto* wait_op = std::get_if<armgt::MetalGraphicsPm4Wait>(&ops[1]);
    ARMGT_CHECK(wait_op && wait_op->address == 0x7212345678ull &&
                wait_op->reference == 0xabcdef01u && wait_op->function == 3);

    // Inline GFX compute (shader_type=1), SET_BASE, DISPATCH_DIRECT, DISPATCH_INDIRECT, DMA_DATA, MEM_SEMAPHORE.
    constexpr std::array inline_cs_and_dma{
        0xc0027602u, 0x20cu, 0x00123400u, 0x00000072u,              // SET_SH_REG (CS) PGM_LO/HI
        0xc0037602u, 0x204u, 0u, 0u, 3u,                            // SET_SH_REG (CS) START_X/Y/Z
        0xc0037602u, 0x207u, 64u, 1u, 1u,                           // SET_SH_REG (CS) NUM_THREAD_X/Y/Z
        0xc0027602u, 0x212u, 0x002c0040u, 0x00000088u,              // SET_SH_REG (CS) PGM_RSRC1/2
        0xc0017602u, 0x240u, 0xdeadbeefu,                           // SET_SH_REG (CS) USER_DATA_0
        0xc0031502u, 4u, 2u, 1u, 1u,                                // DISPATCH_DIRECT 4x2x1
        0xc0021100u, 1u, 0x10000000u, 0x72u,                        // SET_BASE DrawIndexIndirPatchTable
        0xc0011602u, 0x40u, 1u,                                     // DISPATCH_INDIRECT offset 0x40
        0xc0055000u, (2u << 29), 0x11223344u, 0u, 0x20000000u, 0x72u, 256u, // DMA_DATA fill
        0xc0013900u, 0x30000000u, (6u << 29) | (1u << 20) | 0x72u,  // MEM_SEMAPHORE signal write 1
    };
    std::vector<armgt::MetalGraphicsOp> cs_ops;
    ARMGT_CHECK(Draws(decoder.Decode(inline_cs_and_dma, {}, {}, {}, {}, &cs_ops)).empty());
    ARMGT_CHECK(cs_ops.size() == 4);
    const auto* direct_cs = std::get_if<armgt::MetalGraphicsPm4Dispatch>(&cs_ops[0]);
    ARMGT_CHECK((direct_cs && direct_cs->shader_address == 0x720012340000ull &&
                 direct_cs->group_count == std::array{4u, 2u, 1u} &&
                 direct_cs->group_start == std::array{0u, 0u, 3u} &&
                 direct_cs->workgroup_size == std::array{64u, 1u, 1u} &&
                 direct_cs->user_data[0] == 0xdeadbeefu &&
                 direct_cs->indirect_args_address == 0));
    const auto* indirect_cs = std::get_if<armgt::MetalGraphicsPm4Dispatch>(&cs_ops[1]);
    ARMGT_CHECK(indirect_cs && indirect_cs->indirect_args_address == 0x7210000040ull);
    constexpr std::array force_zero_cs{0xc0031502u, 1u, 1u, 1u, 5u};
    std::vector<armgt::MetalGraphicsOp> force_zero_ops;
    ARMGT_CHECK(Draws(decoder.Decode(force_zero_cs, {}, {}, {}, {}, &force_zero_ops)).empty());
    ARMGT_CHECK(force_zero_ops.size() == 1);
    const auto* zero = std::get_if<armgt::MetalGraphicsPm4Dispatch>(&force_zero_ops.front());
    ARMGT_CHECK((zero && zero->group_start == std::array{0u, 0u, 0u}));
    const auto* dma_op = std::get_if<armgt::MetalGraphicsPm4Dma>(&cs_ops[2]);
    ARMGT_CHECK(dma_op && dma_op->src_kind == armgt::MetalGraphicsPm4Dma::SrcKind::Data &&
                dma_op->dst_kind == armgt::MetalGraphicsPm4Dma::DstKind::Memory &&
                dma_op->dst_addr == 0x7220000000ull && dma_op->fill_data == 0x11223344u &&
                dma_op->num_bytes == 256u);
    const auto* sem_op = std::get_if<armgt::MetalGraphicsPm4Semaphore>(&cs_ops[3]);
    ARMGT_CHECK(sem_op && sem_op->address == 0x7230000000ull && sem_op->is_signal &&
                sem_op->write_one);
    const std::array cycle{0xc0023f00u, 0x00098000u, 1u, 4u};
    CheckError(decoder.Decode(cycle, {}, [&](std::uint64_t address, std::span<std::uint32_t> out) {
        if (address != child_address || out.size() != cycle.size()) return false;
        std::ranges::copy(cycle, out.begin());
        return true;
    }), MetalGraphicsPm4ErrorCode::Limit, 0, child_address);

    constexpr std::array invalid{
        0xc0016900u, 0x318u, 0u,
        0xc0012d00u, 3u, 2u,
        0xc0012d00u, 3u,
    };
    CheckError(decoder.Decode(invalid), MetalGraphicsPm4ErrorCode::Truncated, 6);
    auto chain = indirect;
    chain[3] = static_cast<std::uint32_t>(invalid.size());
    CheckError(decoder.Decode(chain, {}, [&](std::uint64_t address, std::span<std::uint32_t> out) {
        if (address != child_address || out.size() != invalid.size()) return false;
        std::ranges::copy(invalid, out.begin());
        return true;
    }), MetalGraphicsPm4ErrorCode::Truncated, 6, child_address);

    auto predicated = kDrawAuto;
    predicated[0] |= 1u;
    CheckError(decoder.Decode(predicated), MetalGraphicsPm4ErrorCode::PacketFlags, 0);
    CheckError(decoder.Decode(kDrawAuto, std::array{0xffff1000u}),
               MetalGraphicsPm4ErrorCode::ConstantEngine, 0);
    constexpr std::array overrun{0xc0026900u, 0x3ffu, 1u, 2u};
    CheckError(decoder.Decode(overrun), MetalGraphicsPm4ErrorCode::RegisterRange, 0);

    const auto next = decoder.Decode(kDrawAuto);
    ARMGT_CHECK(Draws(next).at(0).state.color.base == 0x80354000);
}

// GT7's Music Rally chains hundreds of command lists. Each one used to take stack until the renderer died.
void CheckLongChains() {
    constexpr std::uint32_t kLists = 3000, kBase = 0x00100000u;
    // A draw, a chain to the next list, and with `tail` one more draw after the chain.
    const auto list = [](std::uint32_t next, bool tail) {
        std::vector<std::uint32_t> words{kDrawAuto.begin(), kDrawAuto.end()};
        if (next < kLists) {
            const auto size = static_cast<std::uint32_t>(kDrawAuto.size() + (next + 1 < kLists ? 4 + (tail ? kDrawAuto.size() : 0) : 0));
            words.insert(words.end(), {0xc0023f00u, kBase + next * 256, 1u, 0x01900000u | size});
            if (tail) words.insert(words.end(), kDrawAuto.begin(), kDrawAuto.end());
        }
        return words;
    };
    // New threads get 512 KB of stack, like the renderer's.
    std::thread([&] {
        for (const bool nested : {false, true}) for (const bool tail : {false, true}) {
            const auto read = [&](std::uint64_t address, std::span<std::uint32_t> out) {
                const auto words = list((static_cast<std::uint32_t>(address) - kBase) / 256 + 1, tail);
                if (words.size() != out.size()) return false;
                std::ranges::copy(words, out.begin());
                return true;
            };
            auto root = list(0, tail);
            if (nested) root = {0xc0023f00u, kBase, 1u, 0x01800000u | static_cast<std::uint32_t>(list(1, tail).size())};
            MetalGraphicsPm4Decoder decoder;
            std::vector<armgt::MetalGraphicsOp> ops;
            const auto result = decoder.Decode(root, {}, read, {}, {}, &ops);
            if (tail) {
                const auto* error = std::get_if<armgt::MetalGraphicsPm4Error>(&result);
                ARMGT_CHECK(error && error->code == MetalGraphicsPm4ErrorCode::Limit);
            } else {
                ARMGT_CHECK(Draws(result).size() + ops.size() >= kLists);
            }
        }
    }).join();
}

void CheckPatchedFlips() {
    struct Expected {
        const std::array<std::uint32_t, 64>& packet;
        bool label;
        bool interrupt;
    };
    constexpr std::array fixtures{
        Expected{kPatchedFlip, false, false},
        Expected{kPatchedFlipLabel, true, false},
        Expected{kPatchedFlipInterrupt, false, true},
        Expected{kPatchedFlipInterruptLabel, true, true},
    };
    MetalGraphicsPm4Decoder decoder;
    std::optional<MetalGraphicsPm4Flip> flip;
    for (const auto& fixture : fixtures) {
        std::vector<std::uint32_t> words{kDrawAuto.begin(), kDrawAuto.end()};
        words.insert(words.end(), fixture.packet.begin(), fixture.packet.end());
        const auto submission = decoder.Decode(words, {}, {}, &flip);
        ARMGT_CHECK(Draws(submission).size() == 1 && Draws(submission).front().count == 3);
        ARMGT_CHECK(flip && flip->lock.address == 0x7abc12345678ull && flip->lock.value == 1);
        ARMGT_CHECK(flip->completion_label.has_value() == fixture.label);
        if (fixture.label) {
            ARMGT_CHECK(flip->completion_label->address == 0x7bcd9abcde04ull &&
                        flip->completion_label->value == 0x123u);
        }
        ARMGT_CHECK(flip->graphics_eop_interrupt == fixture.interrupt);
    }

    auto boundary = kPatchedFlipLabel;
    boundary[0x3d] = 0xfffffffcu;
    boundary[0x3e] = 0xffffu;
    ARMGT_CHECK(Draws(decoder.Decode(boundary, {}, {}, &flip)).empty());
    ARMGT_CHECK(flip && flip->completion_label &&
                flip->completion_label->address == 0xfffffffffffcull);
    ARMGT_CHECK(Draws(decoder.Decode(kDrawAuto, {}, {}, &flip)).size() == 1);
    ARMGT_CHECK(!flip);
}

void CheckPatchedFlipRejectionAndRollback() {
    using Code = MetalGraphicsPm4ErrorCode;
    MetalGraphicsPm4Decoder decoder;
    std::optional<MetalGraphicsPm4Flip> flip;
    ARMGT_CHECK(Draws(decoder.Decode(kSetup)).empty());
    ARMGT_CHECK(Draws(decoder.Decode(kPatchedFlip, {}, {}, &flip)).empty());
    CheckError(decoder.Decode(kPatchedFlip), Code::FlipSequence, 0);
    CheckError(decoder.Decode(std::span{kPatchedFlip}.subspan(5), {}, {}, &flip),
               Code::FlipSequence, 0);
    CheckError(decoder.Decode(std::span{kPatchedFlip}.first(63), {}, {}, &flip),
               Code::FlipSequence, 0);

    std::vector<std::uint32_t> trailing{kPatchedFlip.begin(), kPatchedFlip.end()};
    trailing.push_back(0x80000000u);
    CheckError(decoder.Decode(trailing, {}, {}, &flip), Code::FlipSequence, 0);

    constexpr std::uint64_t child_address = 0x100098000ull;
    constexpr std::array indirect{0xc0023f00u, 0x00098000u, 1u, 64u};
    const auto read_flip = [](std::uint64_t address, std::span<std::uint32_t> out) {
        if (address != child_address || out.size() != kPatchedFlip.size()) return false;
        std::ranges::copy(kPatchedFlip, out.begin());
        return true;
    };
    CheckError(decoder.Decode(indirect, {}, read_flip, &flip), Code::FlipSequence, 0, child_address);

    constexpr std::array wait_flip_done{
        0xc0053c00u, 0x13u, 0x12345678u, 0x7abcu, 0u, 0xffffffffu, 10u,
    };
    CheckError(decoder.Decode(wait_flip_done, {}, {}, &flip), Code::Opcode, 0);
    CheckError(decoder.Decode(std::span{kPatchedFlipInterrupt}.subspan(0x3a), {}, {}, &flip),
               Code::Opcode, 0);

    const auto reject_word = [&](auto packet, std::size_t word, std::uint32_t value,
                                 std::size_t packet_offset, Code code = Code::FlipSequence) {
        packet[word] = value;
        CheckError(decoder.Decode(packet, {}, {}, &flip), code, packet_offset);
    };
    reject_word(kPatchedFlip, 0, 0xc0033701u, 0, Code::PacketFlags);
    reject_word(kPatchedFlip, 1, 0x104500u, 0);
    reject_word(kPatchedFlip, 2, 0x12345679u, 0);
    reject_word(kPatchedFlip, 3, 0xffff0000u, 0);
    reject_word(kPatchedFlip, 4, 0u, 0);
    reject_word(kPatchedFlip, 5, 0xc0391002u, 5);
    reject_word(kPatchedFlip, 6, 0x68750777u, 5);
    reject_word(kPatchedFlipLabel, 5, 0xc0331000u, 0x3a);
    reject_word(kPatchedFlipLabel, 0x3b, 0xc0033701u, 0x3b);
    reject_word(kPatchedFlipLabel, 0x3e, 0x10000u, 0x3b);
    reject_word(kPatchedFlipInterrupt, 0x3a, 0xc0044702u, 0x3a);
    reject_word(kPatchedFlipInterrupt, 0x3b, 0x3f42fu, 0x3a);
    reject_word(kPatchedFlipInterrupt, 0x3b, 0x7f52fu, 0x3a);
    reject_word(kPatchedFlipInterrupt, 0x3c, 4u, 0x3a);
    reject_word(kPatchedFlipInterrupt, 0x3e, 1u, 0x3a);
    reject_word(kPatchedFlipInterruptLabel, 0x3c, 0x9abcde05u, 0x3a);
    reject_word(kPatchedFlipInterruptLabel, 0x3d, 0x42007bcdu, 0x3a);
    reject_word(kPatchedFlipInterruptLabel, 0x3f, 1u, 0x3a);

    std::vector invalid{0xc0016900u, 0x318u, 0u, 0xc0012d00u, 1u, 2u};
    const auto prefix_dwords = invalid.size();
    invalid.insert(invalid.end(), kPatchedFlipInterruptLabel.begin(), kPatchedFlipInterruptLabel.end());
    invalid.back() = 1u;
    CheckError(decoder.Decode(invalid, {}, {}, &flip), Code::FlipSequence, prefix_dwords + 0x3a);
    ARMGT_CHECK(flip && flip->lock.address == 0x7abc12345678ull && flip->lock.value == 1 &&
                !flip->completion_label && !flip->graphics_eop_interrupt);

    const auto next = decoder.Decode(kDrawAuto);
    ARMGT_CHECK(Draws(next).at(0).state.color.base == 0x80354000);
}

void CheckTriangleGeometry() {
    MetalGraphicsPm4Decoder decoder;
    constexpr std::array commands{
        0xc0017900u, 0x242u, 4u,              // Triangle list.
        0xc0012600u, 0x11000000u, 0x65u,      // DMA base.
        0xc0016900u, 0x102u, 0xfffffffdu,     // Base vertex -3.
        0xc0002f00u, 0u,                      // Zero encodes one instance.
        0xc0033500u, 8u, 2u, 6u, 0u,         // Six indices starting at index two.
        0xc0002a00u, 1u,                      // 32-bit index type.
        0xc0042700u, 3u, 0x22000001u, 0x2u, 3u, 0u,
        0xc0016900u, 0x102u, 7u,
        0xc0002f00u, 2u,
        0xc0012d00u, 3u, 2u,
    };
    const auto result = decoder.Decode(commands);
    const auto& draws = Draws(result);
    ARMGT_CHECK(draws.size() == 3);

    std::string error;
    const auto from_offset = armgt::PrepareMetalTriangleGeometry(draws[0], error);
    ARMGT_CHECK(from_offset && error.empty());
    const auto& indices = std::get<armgt::MetalGuestIndexedTriangles>(*from_offset);
    ARMGT_CHECK(indices.address == 0x6511000004ull && indices.byte_size == 12);
    ARMGT_CHECK(indices.draw.format == armgt::MetalIndexFormat::Uint16 &&
                indices.draw.base_vertex == -3 && indices.draw.count == 6 &&
                indices.draw.instance_count == 1);
    ARMGT_CHECK(armgt::MetalIndexRangeFits(indices.draw, 4, 16));
    ARMGT_CHECK(!armgt::MetalIndexRangeFits(indices.draw, 4, 15));
    ARMGT_CHECK(!armgt::MetalIndexRangeFits(indices.draw, 3, 16));
    ARMGT_CHECK(!armgt::MetalIndexRangeFits(
        indices.draw, std::numeric_limits<std::uint64_t>::max() - 1, 16));

    const auto from_address = armgt::PrepareMetalTriangleGeometry(draws[1], error);
    ARMGT_CHECK(from_address);
    const auto& dma = std::get<armgt::MetalGuestIndexedTriangles>(*from_address);
    ARMGT_CHECK(dma.address == 0x222000000ull && dma.byte_size == 12 &&
                dma.draw.format == armgt::MetalIndexFormat::Uint32);

    const auto sequential = armgt::PrepareMetalTriangleGeometry(draws[2], error);
    ARMGT_CHECK(sequential);
    const auto& vertices = std::get<armgt::MetalTriangleList>(*sequential);
    ARMGT_CHECK(vertices.first_vertex == 7 && vertices.vertex_count == 3 &&
                vertices.instance_count == 2);

    auto polygon = draws[2];
    polygon.count = 4;
    polygon.state.primitive = 21;
    const auto fan = armgt::PrepareMetalTriangleGeometry(polygon, error);
    ARMGT_CHECK(fan && std::get<armgt::MetalTriangleList>(*fan).topology ==
                       armgt::MetalPrimitiveTopology::TriangleFan);

    auto invalid = draws[0];
    --invalid.indices->capacity;
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
    ARMGT_CHECK(error.find("index range") != std::string::npos);
    invalid = draws[0];
    invalid.indices->address = (std::uint64_t{1} << 40) - 10;
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
    invalid = draws[0];
    invalid.state.index_type = 4;
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
    invalid = draws[0];
    invalid.state.primitive_restart = 1;
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
    invalid = draws[2];
    invalid.state.index_offset = std::numeric_limits<std::uint32_t>::max();
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
    invalid = draws[2];
    invalid.state.primitive = 9; // Patch primitive.
    ARMGT_CHECK(!armgt::PrepareMetalTriangleGeometry(invalid, error));
}

void CheckPatchGeometry() {
    constexpr std::uint32_t ls_hs_config = (7u << 14) | (4u << 8) | 19u;
    constexpr std::uint32_t updated_ls_hs_config = (3u << 14) | (2u << 8) | 23u;
    constexpr std::array commands{
        0xc0026900u, 0x2d5u, 0x45u, ls_hs_config,
        0xc0016900u, 0x2dbu, 0x49u,
        0xc0017900u, 0x242u, 9u,
        0xc0012600u, 0x11000000u, 0x65u,
        0xc0016900u, 0x102u, 0xfffffffdu,
        0xc0002f00u, 0u,
        0xc0033500u, 10u, 2u, 8u, 0u,
        0xc0002a00u, 1u,
        0xc0042700u, 4u, 0x22000001u, 0x02u, 4u, 0x80000000u,
        0x0000a2d6u, updated_ls_hs_config,
        0x0000a2dbu, 0x6eu,
        0xc0016900u, 0x102u, 17u,
        0xc0002f00u, 2u,
        0xc0012d00u, 6u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto result = decoder.Decode(commands);
    const auto& draws = Draws(result);
    ARMGT_CHECK(draws.size() == 3);
    ARMGT_CHECK(draws[0].state.tess_config == 0x49 && draws[1].state.tess_config == 0x49 &&
                draws[2].state.tess_config == 0x6e);
    ARMGT_CHECK(draws[0].state.ls_hs_config == ls_hs_config &&
                draws[1].state.ls_hs_config == ls_hs_config &&
                draws[2].state.ls_hs_config == updated_ls_hs_config);

    std::string error;
    ARMGT_CHECK(armgt::IsMetalPatchDraw(draws[0]));
    const auto indexed = armgt::PrepareMetalPatchGeometry(draws[0], error);
    ARMGT_CHECK(indexed && error.empty());
    ARMGT_CHECK(indexed->input_control_points == 4 && indexed->hull_threads_per_patch == 7 &&
                indexed->elements_per_instance == 8 && indexed->instance_count == 1);
    const auto& index_slice = std::get<armgt::MetalGuestPatchIndexBuffer>(indexed->vertex_source);
    ARMGT_CHECK(index_slice.format == armgt::MetalIndexFormat::Uint16 && index_slice.base_vertex == -3 &&
                index_slice.address == 0x6511000004ull && index_slice.byte_size == 16);

    const auto direct_indexed = armgt::PrepareMetalPatchGeometry(draws[1], error);
    ARMGT_CHECK(direct_indexed && error.empty());
    const auto& dma_slice = std::get<armgt::MetalGuestPatchIndexBuffer>(direct_indexed->vertex_source);
    ARMGT_CHECK(dma_slice.format == armgt::MetalIndexFormat::Uint32 && dma_slice.base_vertex == -3 &&
                dma_slice.address == 0x222000000ull && dma_slice.byte_size == 16);

    const auto sequential = armgt::PrepareMetalPatchGeometry(draws[2], error);
    ARMGT_CHECK(sequential && error.empty());
    ARMGT_CHECK(std::get<std::uint32_t>(sequential->vertex_source) == 17 &&
                sequential->elements_per_instance == 6 && sequential->instance_count == 2 &&
                sequential->input_control_points == 2 && sequential->hull_threads_per_patch == 3);

    constexpr std::array truncated{
        0xc0016900u, 0x2d6u, 0u,
        0xc0016900u, 0x2dbu, 0u,
        0xc0012d00u, 4u,
    };
    CheckError(decoder.Decode(truncated), MetalGraphicsPm4ErrorCode::Truncated, 6);
    const auto next = Draws(decoder.Decode(kDrawAuto)).front();
    ARMGT_CHECK(next.state.ls_hs_config == updated_ls_hs_config && next.state.tess_config == 0x6e);

    const auto reject = [&](const armgt::MetalGuestDraw& draw) {
        ARMGT_CHECK(!armgt::PrepareMetalPatchGeometry(draw, error) && !error.empty());
    };
    auto invalid = draws[0];
    for (const auto stages : {0x00u, 0xadu, 0x145u, 0x80000045u}) {
        invalid.state.stage_enable = stages;
        ARMGT_CHECK(!armgt::IsMetalPatchDraw(invalid));
        reject(invalid);
    }
    invalid = draws[0];
    invalid.state.primitive = 4;
    ARMGT_CHECK(!armgt::IsMetalPatchDraw(invalid));
    reject(invalid);
    invalid = draws[0];
    for (const auto config : {0u, 4u << 8, 7u << 14, (7u << 14) | (33u << 8),
                              (33u << 14) | (4u << 8)}) {
        invalid.state.ls_hs_config = config;
        reject(invalid);
    }
    invalid = draws[0];
    invalid.count = 0;
    reject(invalid);
    invalid.count = 7;
    reject(invalid);
    invalid = draws[0];
    invalid.initiator = 2;
    reject(invalid);
    invalid = draws[0];
    invalid.state.index_type = 4;
    reject(invalid);
    invalid = draws[0];
    invalid.state.primitive_restart = 1;
    reject(invalid);
    invalid = draws[0];
    --invalid.indices->capacity;
    reject(invalid);
    invalid = draws[0];
    invalid.indices->address = (std::uint64_t{1} << 40) - 18;
    reject(invalid);
    invalid = draws[1];
    invalid.indices->address += 2;
    reject(invalid);
    invalid = draws[2];
    invalid.state.index_offset = std::numeric_limits<std::uint32_t>::max() - 4u;
    reject(invalid);
    invalid = draws[2];
    invalid.state.instances = std::numeric_limits<std::uint32_t>::max() / 6u + 1u;
    reject(invalid);
    --invalid.state.instances;
    reject(invalid);
}

void CheckColorSurface() {
    constexpr std::uint32_t base = 0x72014000u;
    constexpr std::uint64_t address = std::uint64_t{base} << 8;
    constexpr std::uint32_t bgra_unorm = (10u << 2) | (1u << 11);
    constexpr std::uint32_t extent = 1920u | (1080u << 16);
    constexpr std::array commands{
        0xc00b6900u, 0x318u, base, 239u, 32639u, 0u, bgra_unorm, 10u,
        0u, 0u, 0u, 0u, 0u,
        0xc0001000u, extent,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto submission = decoder.Decode(commands);
    const auto& draw = Draws(submission).at(0);
    ARMGT_CHECK(draw.state.color.extent == extent);
    const auto target = armgt::ResolveMetalColorTarget(draw.state.color);
    ARMGT_CHECK(target && target->address == address && target->width == 1920 &&
                target->height == 1080 && target->pitch == 1920);
    ARMGT_CHECK(target->encoding == armgt::MetalColorEncoding::Unorm &&
                target->tiling == armgt::MetalColorTiling::DisplayTiled &&
                !target->LinearReadBytes());
    ARMGT_CHECK(target->tile_mode_index == 10 && target->GuestBackingBytes() == 1920u * 1088u * 4u);

    const auto bgra_video = armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1920,
                                                           0x80000000u, 0);
    const auto rgba_video = armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1920,
                                                           0x80002200u, 0);
    ARMGT_CHECK(bgra_video && target->AliasesVideoOut(*bgra_video));
    ARMGT_CHECK(!bgra_video->GuestBackingBytes());
    ARMGT_CHECK(rgba_video && !target->AliasesVideoOut(*rgba_video));
    auto adjacent = *bgra_video;
    adjacent.address += 256;
    ARMGT_CHECK(!target->AliasesVideoOut(adjacent));
    // A 51x102 target with a 4096-pixel pitch uses one 64 KiB macro tile in each of two 2 MiB rows.
    armgt::MetalColorSurface small{address, 51, 102, 4096, armgt::MetalColorOrder::Rgba, armgt::MetalColorEncoding::Rgba16Float,
                                   armgt::MetalColorTiling::RenderTiled, 14, 4096 * 128};
    using UsedTiles = armgt::MetalColorSurface::UsedTiles;
    ARMGT_CHECK(small.GuestBackingBytes() == 4u << 20 && (small.UsedMacroTiles() == UsedTiles{2u << 20, 64u << 10, 2}));
    small.width = 129;
    ARMGT_CHECK((small.UsedMacroTiles() == UsedTiles{2u << 20, 128u << 10, 2}));
    small.encoding = armgt::MetalColorEncoding::R8Unorm;
    ARMGT_CHECK((small.UsedMacroTiles() == UsedTiles{512u << 10, 32u << 10, 1}));
    small.slices = {0, 2};
    ARMGT_CHECK(!small.UsedMacroTiles());
    small.slices = {};
    small.tile_mode_index = 13;
    ARMGT_CHECK(!small.UsedMacroTiles());
    // PS4 Pro graphics: 3200x1800 is the top left part of a 3840x2160 image.
    const auto pro_video = armgt::ResolveMetalVideoOutColor(address, 3200, 1800, 3840, 0x88000000u, 0);
    ARMGT_CHECK(pro_video && pro_video->pitch == 3840 && pro_video->width == 3200 && pro_video->ShowsPartOfStorage());
    ARMGT_CHECK(bgra_video && !bgra_video->ShowsPartOfStorage());
    auto pro_target = *pro_video;
    pro_target.width = 3840;
    pro_target.height = 2160;
    ARMGT_CHECK(pro_target.AliasesVideoOut(*pro_video));
    pro_target.height = 1080;
    ARMGT_CHECK(!pro_target.AliasesVideoOut(*pro_video));
    auto tall_target = *bgra_video;
    tall_target.height = 1088;
    ARMGT_CHECK(!tall_target.AliasesVideoOut(*bgra_video));
    const auto padded_video = armgt::ResolveMetalVideoOutColor(address, 1366, 768, 1366,
                                                             0x80000000u, 0);
    ARMGT_CHECK(padded_video && padded_video->pitch == 1408);
    ARMGT_CHECK(!armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1919,
                                                0x80000000u, 0));
    const auto bgr10_srgb = armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1920,
                                                             0x88000000u, 0);
    ARMGT_CHECK(bgr10_srgb && bgr10_srgb->order == armgt::MetalColorOrder::Bgra &&
                bgr10_srgb->encoding == armgt::MetalColorEncoding::Srgb10);
    ARMGT_CHECK(!armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1920,
                                                0xC1060000u, 0));

    constexpr std::array change_base{
        0xc0016900u, 0x318u, base + 1,
        0xc0012d00u, 3u, 2u,
    };
    const auto next = decoder.Decode(change_base);
    const auto new_target = armgt::ResolveMetalColorTarget(Draws(next).at(0).state.color);
    ARMGT_CHECK(new_target && new_target->address == address + 256 && new_target->height == 1088);

    auto unsupported = draw.state.color;
    unsupported.attrib |= 1u << 15; // More than one fragment.
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(unsupported));
    unsupported = draw.state.color;
    unsupported.info |= 1u << 28; // Color compression.
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(unsupported));
    unsupported = draw.state.color;
    unsupported.extent = 1920u | (1089u << 16);
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(unsupported));

    const armgt::MetalGuestColorTarget linear{
        .base = base,
        .pitch = 7,
        .slice = 15,
        .view = 12,
        .info = (10u << 2) | (1u << 7) | (6u << 8),
        .extent = 60u | (11u << 16),
    };
    const auto rgba_target = armgt::ResolveMetalColorTarget(linear);
    const auto linear_video = armgt::ResolveMetalVideoOutColor(address + 12, 60, 11, 64,
                                                             0x80002200u, 1);
    ARMGT_CHECK(rgba_target && linear_video && rgba_target->AliasesVideoOut(*linear_video));
    ARMGT_CHECK(rgba_target->encoding == armgt::MetalColorEncoding::Srgb &&
                rgba_target->LinearReadBytes() == 2800);
    ARMGT_CHECK(rgba_target->GuestBackingBytes() == 4096);
    ARMGT_CHECK(linear_video->LinearReadBytes() == 2800);
}

void CheckHdrColorSurface() {
    constexpr std::uint32_t base = 0x72014000u;
    constexpr std::uint64_t address = std::uint64_t{base} << 8;
    constexpr std::uint32_t extent = 1920u | (1080u << 16);
    constexpr std::uint32_t pitch_tiles = 1920u / 8u - 1u;
    constexpr std::uint32_t slice_tiles = 1920u * 1088u / 64u - 1u;
    constexpr std::array commands{
        0xc00b6900u, 0x318u, base, pitch_tiles, slice_tiles, 0u, 0x718u, 14u,
        0u, 0u, 0u, 0u, 0u,
        0xc0001000u, extent,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto submission = decoder.Decode(commands);
    const auto& registers = Draws(submission).at(0).state.color;
    ARMGT_CHECK(registers.extent == extent);
    const auto target = armgt::ResolveMetalColorTarget(registers);
    ARMGT_CHECK(target && target->address == address && target->width == 1920 &&
                target->height == 1080 && target->pitch == 1920);
    ARMGT_CHECK(target->encoding == armgt::MetalColorEncoding::Rg11b10Float &&
                target->tiling == armgt::MetalColorTiling::RenderTiled &&
                target->tile_mode_index == 14);
    ARMGT_CHECK(target->GuestBackingBytes() == 1920u * 1088u * 4u);
    ARMGT_CHECK(!target->LinearReadBytes() && !target->DisplayTiledReadBytes());
    const auto video = armgt::ResolveMetalVideoOutColor(address, 1920, 1080, 1920, 0x80002200u, 0);
    ARMGT_CHECK(video && !target->AliasesVideoOut(*video));

    auto changed = registers;
    changed.slice += 1920;
    const auto larger = armgt::ResolveMetalColorTarget(changed);
    ARMGT_CHECK(larger && larger->GuestBackingBytes() == 1920u * 1152u * 4u && larger != target);
    --changed.slice;
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));
    changed = registers;
    changed.attrib = 13;
    const auto micro = armgt::ResolveMetalColorTarget(changed);
    ARMGT_CHECK(micro && micro->GuestBackingBytes() == target->GuestBackingBytes() && micro != target);
    changed.attrib = 10;
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));
    changed = registers;
    --changed.pitch;
    changed.extent = 1912u | (1080u << 16);
    changed.slice = 1912u * 1088u / 64u - 1u;
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));

    for (const auto info : {0x71cu, 0xf18u, 0x618u, 0x798u, 0x80000718u}) {
        changed = registers;
        changed.info = info;
        ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));
    }
    changed = registers;
    changed.attrib |= 1u << 12;
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));
    changed = registers;
    changed.view = 1u << 13;
    const auto array = armgt::ResolveMetalColorTarget(changed);
    ARMGT_CHECK(array && array->slices.count == 2 && array->GuestBackingBytes() == 2 * *target->GuestSliceBytes());

    changed = registers;
    changed.base = 0xffffff80u;
    changed.pitch = 15;
    changed.slice = 127;
    changed.extent = 128u | (64u << 16);
    const auto last_tile = armgt::ResolveMetalColorTarget(changed);
    ARMGT_CHECK(last_tile && last_tile->GuestBackingBytes() == 32768);
    ++changed.base;
    ARMGT_CHECK(!armgt::ResolveMetalColorTarget(changed));
}

void CheckMultipleColorTargets() {
    using namespace armgt;
    constexpr MetalGuestColorTarget cb0{0x72014000u, 7u, 63u, 0u, 0x828u, 8u, 64u | (48u << 16)};
    constexpr MetalGuestColorTarget cb1{0x80011000u, 15u, 159u, 0u, 0x730u, 13u, 96u | (72u << 16)};
    constexpr MetalGuestColorTarget cb3{0x80012000u, 15u, 127u, 0u, 0x710u, 8u, 120u | (57u << 16)};
    constexpr std::array packets{
        0xc0016900u, 0x1c5u, 0x1049u,             // Export slots 0, 1 and 3.
        0xc0026900u, 0x08eu, 0x10ffu, 0x10ffu,   // Target and shader channel masks.
        0xc0016900u, 0x202u, 0x00cc0010u,
        0xc00b6900u, 0x318u, cb0.base, cb0.pitch, cb0.slice, cb0.view, cb0.info, cb0.attrib,
        0u, 0u, 0u, 0u, 0u,
        0xc0001000u, cb0.extent,
        0xc00e6900u, 0x327u, cb1.base, cb1.pitch, cb1.slice, cb1.view, cb1.info, cb1.attrib,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0xc0001000u, cb1.extent,
        0xc0066900u, 0x345u, cb3.base, cb3.pitch, cb3.slice, cb3.view, cb3.info, cb3.attrib,
        0xc0046900u, 0x34cu, 0u, 0u, 0u, 0u,     // The CB3 CMASK packet carries its visible extent.
        0xc0001000u, cb3.extent,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto decoded = decoder.Decode(packets);
    const auto& state = Draws(decoded).at(0).state;
    ARMGT_CHECK(state.ColorTarget(0) == cb0 && state.color == cb0);
    ARMGT_CHECK(state.ColorTarget(1) == cb1 && state.ColorTarget(3) == cb3);
    ARMGT_CHECK(state.ColorTarget(2) == MetalGuestColorTarget{});
    ARMGT_CHECK(state.shaders.color_base[1] == cb1.base && state.shaders.color_info[3] == cb3.info);

    std::string error;
    const auto first = ResolveMetalDrawColor(state, 0, error);
    const auto second = ResolveMetalDrawColor(state, 1, error);
    const auto fourth = ResolveMetalDrawColor(state, 3, error);
    ARMGT_CHECK(first && first->height == 48 && first->encoding == MetalColorEncoding::Unorm);
    ARMGT_CHECK(second && second->width == 96 && second->height == 72 && second->pitch == 128 &&
                second->encoding == MetalColorEncoding::Rgba16Float);
    ARMGT_CHECK(fourth && fourth->width == 120 && fourth->height == 57 && fourth->pitch == 128 &&
                fourth->address == (std::uint64_t{cb3.base} << 8) && fourth->encoding == MetalColorEncoding::R32Float);
    ARMGT_CHECK(!ResolveMetalDrawColor(state, 2, error));
    ARMGT_CHECK(!ResolveMetalDrawColor(state, kMetalColorTargetCount, error));

    constexpr std::array update{
        0xc0016900u, 0x345u, cb3.base + 1u,
        0xc0016900u, 0x32cu, cb1.attrib | (1u << 12), // Reject multisampled CB1 independently.
        0xc0012d00u, 3u, 2u,
    };
    const auto changed = decoder.Decode(update);
    const auto& after = Draws(changed).at(0).state;
    ARMGT_CHECK(after.ColorTarget(0) == cb0 && after.ColorTarget(1).extent == cb1.extent);
    ARMGT_CHECK(after.ColorTarget(3).base == cb3.base + 1 && after.ColorTarget(3).extent == 0);
    ARMGT_CHECK(ResolveMetalDrawColor(after, 0, error) == first);
    ARMGT_CHECK(!ResolveMetalDrawColor(after, 1, error));
    auto wrong_mask = state;
    wrong_mask.shaders.color_shader_mask &= ~(0xfu << 12);
    ARMGT_CHECK(!ResolveMetalDrawColor(wrong_mask, 3, error));
    auto unsupported_clear = state;
    unsupported_clear.ColorTarget(1).info |= kMetalColorFastClear;
    ARMGT_CHECK(!ResolveMetalDrawColor(unsupported_clear, 1, error));
}

void CheckEqaaColorResolve() {
    using namespace armgt;
    // Run 87's CB0 and CB1 setup packets around the mode 3 draw.
    constexpr std::array packets{
        0xc00e6900u, 0x318u, 0x800a1300u, 0x03f0003fu, 0x7ffu, 0u, 0xf028u, 0xa1ceu,
        0u, 0x800a2500u, 0xfu, 0x800a2300u, 0x7ffu, 0xffu, 0u, 0u,
        0xc0001000u, 0x00dc0190u,
        0xc00e6900u, 0x327u, 0x800a0b00u, 0x03f0003fu, 0x7ffu, 0u, 0x9028u, 0x1ceu,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0xc0001000u, 0x00dc0190u,
        0xc0016900u, 0x08eu, 0xfu,
        0xc0016900u, 0x202u, 0x00cc0030u,
        0xc0012d00u, 3u, 2u,
    };
    MetalGraphicsPm4Decoder decoder;
    const auto decoded = decoder.Decode(packets);
    const auto& state = Draws(decoded).at(0).state;
    ARMGT_CHECK(state.ColorTarget(0).fmask_base == 0x800a2300u);
    ARMGT_CHECK(state.ColorTarget(0).clear_words[0] == 0xffu);
    ARMGT_CHECK(state.ColorTarget(1).fmask_base == 0);
    std::string error;
    const auto resolve = ResolveMetalColorResolve(state, error);
    ARMGT_CHECK(resolve);
    const auto& source = resolve->source;
    const auto& destination = resolve->destination;
    ARMGT_CHECK(source.width == 400 && source.height == 220 && source.pitch == 512);
    ARMGT_CHECK(source.sample_count == 4 && source.fragment_count == 2 && source.IsMultisampled());
    ARMGT_CHECK(source.RasterSampleCount() == 2 && destination.RasterSampleCount() == 1);
    ARMGT_CHECK(source.address == 0x800a130000ull && source.GuestBackingBytes() == 0x100000);
    ARMGT_CHECK(source.cmask && source.cmask->address == 0x800a250000ull &&
                source.cmask->bytes == 0x800);
    ARMGT_CHECK(source.fmask && source.fmask->address == 0x800a230000ull &&
                source.fmask->bytes == 0x20000);
    ARMGT_CHECK(destination.address == 0x800a0b0000ull && destination.GuestBackingBytes() == 0x80000);
    ARMGT_CHECK(destination.width == source.width && destination.height == source.height &&
                destination.sample_count == 1 && destination.fragment_count == 1);
    ARMGT_CHECK(!DescribeMetalColorBacking(source) && DescribeMetalColorBacking(destination));
    const auto clear = ResolveMetalColorFastClear(state, error);
    constexpr std::array expected_rgb{1.0, 0.0, 0.0};
    ARMGT_CHECK(clear && clear->surface == source && clear->rgb == expected_rgb && clear->alpha == 0.0);

    auto draw = state;
    draw.shaders.color_control = 0x00cc0010u;
    draw.shaders.color_shader_mask = 0xfu;
    draw.color_export = 9;
    ARMGT_CHECK(ResolveMetalDrawColor(draw, 0, error) == source);
    ARMGT_CHECK(!ResolveMetalColorResolve(draw, error));

    // Run 140's race uses a 384-pixel color pitch and a 512-pixel FMASK pitch.
    auto race = state;
    auto& race_source = race.ColorTarget(0);
    race_source.base = 0x800a1100u;
    race_source.pitch = 0x03f0002fu;
    race_source.slice = 0x5ffu;
    race_source.extent = 0x00c40134u;
    race_source.cmask_base = 0x800a1f00u;
    race_source.fmask_base = 0x800a1d00u;
    auto& race_destination = race.ColorTarget(1);
    race_destination.pitch = 0x02f0002fu;
    race_destination.slice = race_source.slice;
    race_destination.extent = race_source.extent;
    const auto race_resolve = ResolveMetalColorResolve(race, error);
    ARMGT_CHECK(race_resolve && race_resolve->source.pitch == 384 &&
                race_resolve->source.GuestBackingBytes() == 0xc0000 &&
                race_resolve->source.fmask->bytes == 0x20000 &&
                race_resolve->destination.GuestBackingBytes() == 0x60000);
    const auto race_clear = ResolveMetalColorFastClear(race, error);
    ARMGT_CHECK(race_clear && race_clear->surface == race_resolve->source && race_clear->rgb == expected_rgb);
    race_source.fmask_slice = 0x5ffu;
    ARMGT_CHECK(!ResolveMetalColorFastClear(race, error) && !ResolveMetalColorResolve(race, error));

    auto invalid = state;
    invalid.ColorTarget(0).fmask_slice = 0x3ffu;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(0).cmask_base = 0xfffffffcu;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(0).fmask_base = invalid.color.base;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).base = invalid.color.fmask_base;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).info ^= 2u << 11;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).extent -= 1;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).view = 1u << 13;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).pitch += 1;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
    invalid = state;
    invalid.ColorTarget(1).base = 0xfffffffcu;
    ARMGT_CHECK(!ResolveMetalColorResolve(invalid, error));
}

} // namespace

int main() {
    CheckRegisterBankBoundaries();
    CheckCommandExecutionDecode();
    CheckDrawState();
    CheckShaderContextSnapshots();
    CheckInitialization();
    CheckGuestDepthPasses();
    CheckMultisampledGuestDepth();
    CheckVideoOutWait();
#if __has_include("core/libraries/gnmdriver/gnmdriver_init.h")
    CheckPinnedInitialization();
#endif
    CheckIndexedIndirectDraw();
    CheckIndirectAndRollback();
    CheckLongChains();
    CheckPatchedFlips();
    CheckPatchedFlipRejectionAndRollback();
    CheckTriangleGeometry();
    CheckPatchGeometry();
    CheckColorSurface();
    CheckHdrColorSurface();
    CheckMultipleColorTargets();
    CheckEqaaColorResolve();
    std::puts("Graphics PM4 draw and shader context snapshots, patch geometry, and GNM flip tails verified");
}
