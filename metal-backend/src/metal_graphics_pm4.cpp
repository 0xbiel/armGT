#include "armgt/metal_graphics_pm4.hpp"

#include "armgt/pm4_parser.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <utility>

namespace armgt {
namespace {

// Liverpool's Regs layout and the merged Sea Islands CI register table.
constexpr std::uint32_t kRegisterCount = 0xd000;
constexpr std::uint32_t kConfigBase = 0x2000;
constexpr std::uint32_t kShaderBase = 0x2c00;
constexpr std::uint32_t kContextBase = 0xa000;
constexpr std::uint32_t kUconfigBase = 0xc000;
constexpr std::uint32_t kPsProgram = 0x2c08;
constexpr std::uint32_t kProgramStride = 0x40;
constexpr std::uint32_t kPsInputs = 0xa191;
constexpr std::uint32_t kPsInputEna = 0xa1b3;
constexpr std::uint32_t kPsInputAddr = 0xa1b4;
constexpr std::uint32_t kPsInControl = 0xa1b6;
constexpr std::uint32_t kBarycentricControl = 0xa1b8;
constexpr std::uint32_t kZExportFormat = 0xa1c4;
constexpr std::uint32_t kBlendControl0 = 0xa1e0;
constexpr std::uint32_t kBlendAlpha = 0xa108;
constexpr std::uint32_t kDepthShaderControl = 0xa203;
constexpr std::uint32_t kClipperControl = 0xa204;
constexpr std::uint32_t kVsOutputControl = 0xa207;
constexpr std::uint32_t kInstanceStepRate0 = 0xa2a8;
constexpr std::uint32_t kInstanceStepRate1 = 0xa2a9;
constexpr std::uint32_t kAaConfig = 0xa2f8;
constexpr std::uint32_t kPolygonControl = 0xa205;
constexpr std::uint32_t kGsMode = 0xa290;
constexpr std::uint32_t kGsOutPrimitive = 0xa29b;
constexpr std::uint32_t kEsGsRingItemSize = 0xa2ab;
constexpr std::uint32_t kGsMaxVertOut = 0xa2ce;
constexpr std::uint32_t kGsVertItemSize = 0xa2d7;
constexpr std::uint32_t kGsInstanceCount = 0xa2e4;
constexpr std::uint32_t kStreamoutConfig = 0xa2e5;
constexpr std::uint32_t kStages = 0xa2d5;
constexpr std::uint32_t kLsHsConfig = 0xa2d6;
constexpr std::uint32_t kTessConfig = 0xa2db;
constexpr std::uint32_t kPrimitive = 0xc242;
constexpr std::uint32_t kIndexOffset = 0xa102;
constexpr std::uint32_t kViewportXScale = 0xa10f;
constexpr std::uint32_t kViewportControl = 0xa206;
constexpr std::uint32_t kDepthRenderControl = 0xa000;
constexpr std::uint32_t kDepthView = 0xa002;
constexpr std::uint32_t kDepthHtileBase = 0xa005;
constexpr std::uint32_t kStencilClear = 0xa00a;
constexpr std::uint32_t kDepthClear = 0xa00b;
constexpr std::uint32_t kScreenScissor = 0xa00c;
constexpr std::uint32_t kDepthInfo = 0xa010;
constexpr std::uint32_t kWindowOffset = 0xa080;
constexpr std::uint32_t kWindowScissor = 0xa081;
constexpr std::uint32_t kGenericScissor = 0xa090;
constexpr std::uint32_t kViewportScissor0 = 0xa094;
constexpr std::uint32_t kModeControl = 0xa292;
constexpr std::uint32_t kPolyOffset = 0xa2df;
constexpr std::uint32_t kStencilControl = 0xa10b;
constexpr std::uint32_t kDepthControl = 0xa200;
constexpr std::uint32_t kDepthHtileSurface = 0xa2af;
constexpr std::uint32_t kIndexType = 0xa29f;
constexpr std::uint32_t kIndexBaseHi = 0xa1f9;
constexpr std::uint32_t kIndexBaseLo = 0xa1fa;
constexpr std::uint32_t kPrimitiveRestart = 0xa2a5;
constexpr std::uint32_t kNumIndices = 0xc24c;
constexpr std::uint32_t kNumInstances = 0xc24d;
constexpr std::uint32_t kColorBase = 0xa318;
constexpr std::uint32_t kColorInfo = 0xa31c;
constexpr std::uint32_t kColorCmask = 0xa31f;
constexpr std::uint32_t kColorExport = 0xa1c5;
constexpr std::uint32_t kColorTargetMask = 0xa08e;
constexpr std::uint32_t kColorShaderMask = 0xa08f;
constexpr std::uint32_t kColorControl = 0xa202;
constexpr std::uint32_t kColorTargetStride = 15;
constexpr std::uint32_t kItSetBase = 0x11;
constexpr std::uint32_t kItClearState = 0x12;
constexpr std::uint32_t kItIndexBufferSize = 0x13;
constexpr std::uint32_t kItDispatchDirect = 0x15;
constexpr std::uint32_t kItDispatchIndirect = 0x16;
constexpr std::uint32_t kItSetPredication = 0x20;
constexpr std::uint32_t kItIndexBase = 0x26;
constexpr std::uint32_t kItContextControl = 0x28;
constexpr std::uint32_t kItIndexType = 0x2a;
constexpr std::uint32_t kItNumInstances = 0x2f;
constexpr std::uint32_t kItStrmoutBufferUpdate = 0x34;
constexpr std::uint32_t kItDrawIndexOffset2 = 0x35;
constexpr std::uint32_t kItWriteData = 0x37;
constexpr std::uint32_t kItMemSemaphore = 0x39;
constexpr std::uint32_t kItWaitRegMem = 0x3c;
constexpr std::uint32_t kItCopyData = 0x40;
constexpr std::uint32_t kItPfpSyncMe = 0x42;
constexpr std::uint32_t kItEventWrite = 0x46;
constexpr std::uint32_t kItEventWriteEop = 0x47;
constexpr std::uint32_t kItEventWriteEos = 0x48;
constexpr std::uint32_t kItReleaseMem = 0x49;
constexpr std::uint32_t kItDmaData = 0x50;
constexpr std::uint32_t kItAcquireMem = 0x58;
constexpr std::uint32_t kItRewind = 0x59;
constexpr std::uint32_t kItSetConfigReg = 0x68;
constexpr std::uint32_t kItGetLodStats = 0x89;
constexpr std::uint32_t kComputeRegBase = 0x200;
constexpr std::uint32_t kForceStartAtZero = 1u << 2;
constexpr std::size_t kCsStartX = 0x04;
constexpr std::size_t kCsNumThreadX = 0x07;
constexpr std::size_t kCsPgmLo = 0x0c;
constexpr std::size_t kCsPgmHi = 0x0d;
constexpr std::size_t kCsPgmRsrc1 = 0x12;
constexpr std::size_t kCsPgmRsrc2 = 0x13;
constexpr std::size_t kCsUserData0 = 0x40;
constexpr std::uint32_t kHeaderShaderTypeBit = 1u << 1;
constexpr std::uint32_t kRewindReady = 0x80000000u;
constexpr std::uint32_t kIndirectSizeMask = 0xfffffu;
constexpr std::uint32_t kIndirectChain = 1u << 20;
constexpr std::uint32_t kIndirectValid = 1u << 23;
constexpr std::uint32_t kIndirectVmidMask = 0xffu << 24;
constexpr unsigned kMaxIndirectDepth = 4;
constexpr unsigned kMaxOpsIndirectDepth = 32;
constexpr std::size_t kMaxIndirectHops = 4096;
constexpr unsigned kMaxNestedChains = 64;
constexpr std::size_t kMaxWords = 4u << 20;
constexpr std::size_t kMaxDraws = 1u << 16;

// GNM PatchFlipRequest replaces the last 64 DWORDs of the submitted DCB.
constexpr std::size_t kFlipDwords = 64;
constexpr std::uint32_t kPatchedFlip = 0x68750776u;
constexpr std::uint32_t kLabelWriteHeader = 0xc0033700u;
constexpr std::uint32_t kLabelWriteControl = 0x500u;
constexpr std::uint32_t kFlipNopHeader = 0xc0391000u;
constexpr std::uint32_t kFlipLabelNopHeader = 0xc0341000u;
constexpr std::uint32_t kFlipEopNopHeader = 0xc0331000u;
constexpr std::uint32_t kFlipEopHeader = 0xc0044700u;
constexpr std::uint32_t kEopEventIndex = 0x500u;
constexpr std::uint32_t kEopEventArguments = 0x3f03fu;
constexpr std::uint32_t kEopInterruptOnly = 0x01000000u;
constexpr std::uint32_t kEopInterruptOnLabel = 0x22000000u;
constexpr std::uint32_t kEopAddressHiMask = 0xffffu;
constexpr std::uint64_t kGuestAddressLimit = std::uint64_t{1} << 48;
using Error = MetalGraphicsPm4ErrorCode;

// sceGnmDrawInitDefaultHardwareState emits this full-range acquire after CLEAR_STATE.
constexpr std::array kGnmInitAcquire{0x2ec47fc0u, 0xffffffffu, 0u, 0u, 0u, 10u};

std::optional<MetalGraphicsPm4LabelWrite> DecodeLabel(std::uint32_t low, std::uint32_t high,
                                                     std::uint32_t value) {
    const auto address = (std::uint64_t{high} << 32) | low;
    if (address == 0 || (address & 3u) != 0 ||
        address > kGuestAddressLimit - sizeof(std::uint32_t)) {
        return {};
    }
    return MetalGraphicsPm4LabelWrite{address, value};
}

std::optional<MetalGraphicsPm4Error> DecodeFlip(
    std::span<const std::uint32_t, kFlipDwords> words, std::size_t offset,
    std::optional<MetalGraphicsPm4Flip>& output) {
    const auto error = [&](std::size_t packet_offset) {
        return MetalGraphicsPm4Error{Error::FlipSequence, 0, offset + packet_offset,
                                    words[packet_offset]};
    };
    const auto lock = DecodeLabel(words[2], words[3], words[4]);
    if (words[0] != kLabelWriteHeader || words[1] != kLabelWriteControl || !lock || lock->value != 1) {
        return error(0);
    }
    if (words[6] != kPatchedFlip) {
        return error(5);
    }

    MetalGraphicsPm4Flip flip{.lock = *lock, .completion_label = std::nullopt};
    switch (words[5]) {
    case kFlipNopHeader:
        break;
    case kFlipLabelNopHeader: {
        constexpr std::size_t label_offset = 0x3b;
        const auto label = words.subspan<label_offset>();
        flip.completion_label = DecodeLabel(label[2], label[3], label[4]);
        if (label[0] != kLabelWriteHeader || label[1] != kLabelWriteControl || !flip.completion_label) {
            return error(label_offset);
        }
        break;
    }
    case kFlipEopNopHeader: {
        constexpr std::size_t eop_offset = 0x3a;
        const auto eop = words.subspan<eop_offset>();
        if (eop[0] != kFlipEopHeader || (eop[1] & ~kEopEventArguments) != kEopEventIndex ||
            eop[5] != 0) {
            return error(eop_offset);
        }
        if (eop[3] == kEopInterruptOnly && eop[2] == 0 && eop[4] == 0) {
            flip.graphics_eop_interrupt = true;
            break;
        }
        if ((eop[3] & ~kEopAddressHiMask) != kEopInterruptOnLabel) {
            return error(eop_offset);
        }
        flip.completion_label = DecodeLabel(eop[2], eop[3] & kEopAddressHiMask, eop[4]);
        if (!flip.completion_label) {
            return error(eop_offset);
        }
        flip.graphics_eop_interrupt = true;
        break;
    }
    default:
        return error(5);
    }
    output = flip;
    return {};
}

void SetRegister(MetalGraphicsState& state, std::array<std::uint32_t, 0x50>& compute_regs,
                 std::uint32_t address, std::uint32_t value) {
    if (address >= kShaderBase + kComputeRegBase &&
        address < kShaderBase + kComputeRegBase + compute_regs.size()) {
        compute_regs[address - (kShaderBase + kComputeRegBase)] = value;
        return;
    }
    if (address >= kPsProgram && address < kPsProgram + state.programs.size() * kProgramStride) {
        const auto offset = address - kPsProgram;
        auto& program = state.programs[offset / kProgramStride];
        const auto word = offset % kProgramStride;
        if (word < program.words.size()) {
            program.words[word] = value;
        }
        return;
    }

    if (address >= kViewportXScale && address < kViewportXScale + 6) state.viewport.programmed = true;
    auto& shaders = state.shaders;
    if (address >= kPsInputs && address < kPsInputs + shaders.ps_inputs.size()) {
        shaders.ps_inputs[address - kPsInputs] = value;
        return;
    }
    if (address >= kBlendControl0 && address < kBlendControl0 + shaders.blend_control.size()) {
        shaders.blend_control[address - kBlendControl0] = value;
        return;
    }
    if (address >= kColorBase && address < kColorBase + kColorTargetStride * shaders.color_base.size()) {
        constexpr std::array<std::uint32_t MetalGuestColorTarget::*, 11> registers{
            &MetalGuestColorTarget::base, &MetalGuestColorTarget::pitch, &MetalGuestColorTarget::slice,
            &MetalGuestColorTarget::view, &MetalGuestColorTarget::info, &MetalGuestColorTarget::attrib,
            nullptr, &MetalGuestColorTarget::cmask_base, &MetalGuestColorTarget::cmask_slice,
            &MetalGuestColorTarget::fmask_base, &MetalGuestColorTarget::fmask_slice,
        };
        const auto slot = (address - kColorBase) / kColorTargetStride;
        const auto reg = (address - kColorBase) % kColorTargetStride;
        auto& target = state.ColorTarget(slot);
        if (reg < registers.size() && registers[reg]) target.*registers[reg] = value;
        if (reg == 11 || reg == 12) target.clear_words[reg - 11] = value;
        if (reg == 0) {
            target.extent = 0;
            shaders.color_base[slot] = value;
        }
        if (reg == kColorInfo - kColorBase) shaders.color_info[slot] = value;
    }

    switch (address) {
    case kBlendAlpha: state.blend_alpha_bits = value; break;
    case kPsInputEna: shaders.ps_input_ena = value; break;
    case kPsInputAddr: shaders.ps_input_addr = value; break;
    case kPsInControl: shaders.num_interp = value & 0x3fu; break;
    case kBarycentricControl: shaders.barycentric_control = value; break;
    case kZExportFormat: shaders.z_export_format = value; break;
    case kDepthShaderControl: shaders.depth_shader_control = value; break;
    case kClipperControl:
        shaders.clipper_control = value;
        state.viewport.clipper_control_written = true;
        break;
    case kVsOutputControl: shaders.vs_output_control = value; break;
    case kInstanceStepRate0: shaders.vgt_instance_step_rate_0 = value; break;
    case kInstanceStepRate1: shaders.vgt_instance_step_rate_1 = value; break;
    case kAaConfig: shaders.aa_config = value; break;
    case kColorCmask: state.color_cmask_base = value; break;
    case kColorCmask + 1: state.color_cmask_slice = value; break;
    case kColorCmask + 4: state.color_clear_words[0] = value; break;
    case kColorCmask + 5: state.color_clear_words[1] = value; break;
    case 0xa003: state.depth_render_override = value; break;
    case kPolygonControl: state.polygon_control = value; break;
    case kGsMode: state.geometry.mode = value; break;
    case kGsOutPrimitive: state.geometry.output_primitive = value; break;
    case kEsGsRingItemSize: state.geometry.input_stride = value; break;
    case kGsVertItemSize: state.geometry.output_stride = value; break;
    case kGsMaxVertOut: state.geometry.max_output_vertices = value & 0x7ffu; break;
    case kGsInstanceCount: state.geometry.instance_count = value; break;
    case kStreamoutConfig: state.geometry.streamout_config = value; break;
    case kStages: state.stage_enable = value; break;
    case kLsHsConfig: state.ls_hs_config = value; break;
    case kTessConfig: state.tess_config = value; break;
    case kPrimitive: state.primitive = value; break;
    case kIndexOffset: state.index_offset = value; break;
    case kIndexType: state.index_type = value; break;
    case kIndexBaseHi: state.index_base = (state.index_base & 0xffffffffu) |
                                         (std::uint64_t{value & 0xffu} << 32); break;
    case kIndexBaseLo: state.index_base = (state.index_base & 0xff00000000ull) | (value & ~1u); break;
    case kPrimitiveRestart: state.primitive_restart = value; break;
    case kNumIndices: state.num_indices = value; break;
    case kNumInstances: state.instances = value; break;
    case kColorExport: state.color_export = value; break;
    case kColorTargetMask: state.color_target_mask = value; break;
    case kColorShaderMask: shaders.color_shader_mask = value; break;
    case kColorControl: shaders.color_control = value; break;
    case kViewportXScale: state.viewport.xscale = std::bit_cast<float>(value); break;
    case kViewportXScale + 1: state.viewport.xoffset = std::bit_cast<float>(value); break;
    case kViewportXScale + 2: state.viewport.yscale = std::bit_cast<float>(value); break;
    case kViewportXScale + 3: state.viewport.yoffset = std::bit_cast<float>(value); break;
    case kViewportXScale + 4: state.viewport.zscale = std::bit_cast<float>(value); break;
    case kViewportXScale + 5: state.viewport.zoffset = std::bit_cast<float>(value); break;
    case kViewportControl: state.viewport.control = value; break;
    case kDepthRenderControl: state.depth.render_control = value; break;
    case kDepthView: state.depth.view = value; break;
    case kDepthHtileBase: state.depth.htile_base = value; break;
    case kDepthHtileSurface: state.depth.htile_surface = value; break;
    case kStencilClear: state.depth.stencil_clear = value; break;
    case kDepthClear: state.depth.clear_value_bits = value; break;
    case kScreenScissor: state.scissor.screen_tl = value; state.scissor.programmed = true; break;
    case kScreenScissor + 1: state.scissor.screen_br = value; state.scissor.programmed = true; break;
    case kWindowOffset: state.scissor.window_offset = value; break;
    case kWindowScissor: state.scissor.window_tl = value; state.scissor.programmed = true; break;
    case kWindowScissor + 1: state.scissor.window_br = value; state.scissor.programmed = true; break;
    case kGenericScissor: state.scissor.generic_tl = value; state.scissor.programmed = true; break;
    case kGenericScissor + 1: state.scissor.generic_br = value; state.scissor.programmed = true; break;
    case kViewportScissor0: state.scissor.vport_tl = value; state.scissor.programmed = true; break;
    case kViewportScissor0 + 1: state.scissor.vport_br = value; state.scissor.programmed = true; break;
    case kModeControl:
        state.scissor.mode_control = value;
        state.scissor.mode_control_written = true;
        break;
    case kPolyOffset: state.poly_offset.clamp = std::bit_cast<float>(value); break;
    case kPolyOffset + 1: state.poly_offset.front_scale = std::bit_cast<float>(value); break;
    case kPolyOffset + 2: state.poly_offset.front_offset = std::bit_cast<float>(value); break;
    case kPolyOffset + 3: state.poly_offset.back_scale = std::bit_cast<float>(value); break;
    case kPolyOffset + 4: state.poly_offset.back_offset = std::bit_cast<float>(value); break;
    case kDepthInfo: state.depth.z_info = value; break;
    case kDepthInfo + 1: state.depth.stencil_info = value; break;
    case kDepthInfo + 2: state.depth.z_read_base = value; break;
    case kDepthInfo + 3: state.depth.stencil_read_base = value; break;
    case kDepthInfo + 4: state.depth.z_write_base = value; break;
    case kDepthInfo + 5: state.depth.stencil_write_base = value; break;
    case kDepthInfo + 6: state.depth.size = value; break;
    case kDepthInfo + 7: state.depth.slice = value; break;
    case kStencilControl: state.depth.stencil_control = value; break;
    case kStencilControl + 1: state.depth.stencil_ref_front = value; break;
    case kStencilControl + 2: state.depth.stencil_ref_back = value; break;
    case kDepthControl:
        state.depth.control = value;
        state.depth.control_written = true;
        break;
    }
}

struct Submission {
    MetalGraphicsState state;
    std::array<std::uint32_t, 0x50> compute_regs;
    const MetalGraphicsPm4ReadWords& read_words;
    const MetalGraphicsPm4CheckVideoOutLabel& check_label;
    std::vector<MetalGuestDraw>* draws;
    std::vector<MetalGraphicsOp>* flat_ops;
    std::vector<MetalGraphicsBatchOp>* batch_ops;
    bool allow_ops = false;
    std::size_t remaining_words;
    std::size_t remaining_hops = kMaxIndirectHops;
    std::size_t draw_count = 0;
    std::vector<std::vector<std::uint32_t>>& ib_scratch;
    std::vector<std::uint32_t>& owned_chain;
    std::deque<std::vector<MetalGuestDraw>>* free_draws;
    std::size_t* free_draw_capacity;
    unsigned nested_chains = 0;

    void EmitCommand(auto command) {
        if (batch_ops) batch_ops->emplace_back(std::move(command));
        else flat_ops->emplace_back(std::move(command));
    }

    std::optional<Error> WriteRegisters(std::uint32_t first, std::uint32_t limit,
                                       std::span<const std::uint32_t> values) {
        if (first >= limit || values.size() > limit - first) {
            return Error::RegisterRange;
        }
        for (std::uint32_t i = 0; i < values.size(); ++i) {
            SetRegister(state, compute_regs, first + i, values[i]);
        }
        return {};
    }

    std::optional<Error> SetRegisters(std::span<const std::uint32_t> body,
                                      std::uint32_t base, std::uint32_t range) {
        if (body.size() < 2) {
            return Error::PacketLength;
        }
        const auto selector = body.front();
        const auto offset = selector & 0xffffu;
        const auto values = body.subspan(1);
        if (selector != offset) {
            // Neo GNM uses indexed register writes (bits 31:28) in CI/Liverpool register spaces.
            const bool neo_distribution =
                (base == kContextBase && selector == 0x100002aau) ||
                (base == kUconfigBase && selector == 0x40000258u) ||
                (allow_ops && (selector & 0x0fff0000u) == 0);
            if (!neo_distribution || (!allow_ops && values.size() != 1)) {
                return Error::RegisterRange;
            }
        }
        // Only a packet contained by a single unmodified register array
        // can bypass the per-word decoder. Preserve all earlier flag checks.
        if (offset >= range || values.size() > range - offset) return Error::RegisterRange;
        const auto write_bank = [&](auto& bank, std::uint32_t start) {
            if (start >= bank.size() || values.size() > bank.size() - start) return false;
            auto* out = bank.data() + start;
            if (values.size() == 1) out[0] = values.front();
            else if (values.size() == 2) std::copy_n(values.data(), 2, out);
            else if (values.size() == 4) std::copy_n(values.data(), 4, out);
            else std::copy(values.begin(), values.end(), out);
            return true;
        };
        if (base == kShaderBase) {
            const auto relative = offset - (kPsProgram - kShaderBase);
            const auto slot = relative / kProgramStride;
            if (slot < state.programs.size() &&
                write_bank(state.programs[slot].words, relative % kProgramStride)) return {};
            if (write_bank(compute_regs, offset - kComputeRegBase)) return {};
        }
        if (base == kContextBase) {
            if (write_bank(state.shaders.ps_inputs, offset - (kPsInputs - kContextBase))) return {};
            if (write_bank(state.shaders.blend_control, offset - (kBlendControl0 - kContextBase))) return {};
        }
        return WriteRegisters(base + offset, base + range, values);
    }

    void SetIndexBase(std::uint32_t low, std::uint32_t high) {
        state.index_base = (std::uint64_t{high & 0xffu} << 32) | (low & ~1u);
    }

    std::optional<Error> Draw(std::span<const std::uint32_t> body, std::uint32_t opcode) {
        const std::size_t expected_words = opcode == pm4::kItDrawIndex2 ? 5 :
                                          (opcode == kItDrawIndexOffset2 || opcode == pm4::kItDrawIndexIndirect) ? 4 : 2;
        if (body.size() != expected_words) {
            return Error::PacketLength;
        }
        if (draw_count == kMaxDraws) {
            return Error::Limit;
        }
        const auto emit = [&](std::uint32_t count, std::uint32_t initiator,
                              std::optional<MetalIndexBuffer> indices, std::uint64_t args = 0) {
            ++draw_count;
            const auto set_indirect_offsets = [&](MetalGuestDraw& draw) {
                if (opcode != pm4::kItDrawIndexIndirect) return;
                draw.state.shaders.vertex_sgpr_offset = static_cast<std::uint16_t>(body[1]);
                draw.state.shaders.instance_sgpr_offset = static_cast<std::uint16_t>(body[2]);
            };
            // PM4 state is large. Construct the snapshot in its final slot rather
            // than copying it to the stack and then into the execution stream.
            if (batch_ops) {
                if (batch_ops->empty() || !std::holds_alternative<MetalGraphicsDrawBatch>(batch_ops->back())) {
                    auto& b = std::get<MetalGraphicsDrawBatch>(batch_ops->emplace_back(MetalGraphicsDrawBatch{}));
                    if (!free_draws->empty()) {
                        b.draws.swap(free_draws->front());
                        *free_draw_capacity -= b.draws.capacity();
                        free_draws->pop_front();
                    } else {
                        b.draws.reserve(32);
                    }
                }
                auto& storage = std::get<MetalGraphicsDrawBatch>(batch_ops->back()).draws;
                set_indirect_offsets(storage.emplace_back(state, count, initiator, indices, args));
                return;
            }
            if (draws) set_indirect_offsets(draws->emplace_back(state, count, initiator, indices, args));
            if (flat_ops) {
                auto& op = flat_ops->emplace_back(std::in_place_type<MetalGuestDraw>, state,
                                                 count, initiator, indices, args);
                set_indirect_offsets(std::get<MetalGuestDraw>(op));
            }
        };
        if (opcode == pm4::kItDrawIndexIndirect) {
            if (!allow_ops) return Error::Opcode;
            const auto args = state.indirect_args_addr + body[0];
            if (!state.indirect_args_addr || args % 4 || args > kGuestAddressLimit - 5 * sizeof(std::uint32_t)) {
                return Error::PacketFlags;
            }
            // GNM expresses the two optional SGPR destinations as SH register offsets.
            const auto user_base = state.stage_enable == 0x45 ? 0x14cu :
                                   state.stage_enable == 0xb0 ? 0xccu : 0x4cu;
            const auto valid_sgpr = [user_base](std::uint32_t loc) {
                return !loc || (loc >= user_base && loc - user_base < 16);
            };
            if (!valid_sgpr(body[1]) || !valid_sgpr(body[2])) return Error::PacketFlags;
            emit(0, body[3], MetalIndexBuffer{state.index_base, state.num_indices}, args);
        } else if (opcode == pm4::kItDrawIndexAuto) {
            state.num_indices = body[0];
            emit(body[0], body[1], std::nullopt);
        } else {
            auto first_index = body[1];
            if (opcode == pm4::kItDrawIndex2) {
                SetIndexBase(body[1], body[2]);
                first_index = 0;
            }
            state.num_indices = body[body.size() - 2];
            emit(state.num_indices, body.back(), MetalIndexBuffer{state.index_base, body[0], first_index});
        }
        return {};
    }

    std::optional<MetalGraphicsPm4Error> Decode(std::span<const std::uint32_t> words,
                                               std::uint64_t address, unsigned depth,
                                               std::optional<MetalGraphicsPm4Flip>* flip = nullptr) {
        std::vector<std::uint32_t> local_chain;
        auto& chain_buf = depth == 1 ? owned_chain : local_chain;
        bool previous_was_clear = false;
        bool read_indirect = false;
        for (std::size_t offset = 0; offset < words.size();) {
            const bool follows_clear = std::exchange(previous_was_clear, false);
            const Pm4Type3Header header{words[offset]};
            const auto error = [&](Error code) {
                return MetalGraphicsPm4Error{code, address, offset, header.raw};
            };
            if (header.PacketType() == pm4::kType2) {
                ++offset;
                continue;
            }
            if (header.PacketType() == pm4::kType0) {
                const auto count = header.TotalDwords();
                if (count > words.size() - offset) {
                    return error(Error::Truncated);
                }
                if (const auto failure = WriteRegisters(header.raw & 0xffffu, kRegisterCount,
                                                        words.subspan(offset + 1, count - 1))) {
                    return error(*failure);
                }
                offset += count;
                continue;
            }
            if (header.PacketType() != pm4::kType3) {
                return error(Error::PacketType);
            }
            const auto disallowed_flags = allow_ops ? (0xffu & ~kHeaderShaderTypeBit) : 0xffu;
            if ((header.raw & disallowed_flags) != 0) {
                return error(Error::PacketFlags);
            }
            const auto opcode = header.Opcode();
            const auto count = header.Count() == 0x3fffu ? 1u : header.TotalDwords();
            if (count == 1 && opcode != pm4::kItNop) {
                return error(Error::PacketLength);
            }
            if (count > words.size() - offset) {
                return error(Error::Truncated);
            }
            const auto body = words.subspan(offset + 1, count - 1);
            std::optional<Error> packet_error;
            switch (opcode) {
            case kItContextControl:
                if (body.size() != 2) {
                    return error(Error::PacketLength);
                }
                if (body[0] != 0x80000000u || body[1] != 0x80000000u) {
                    return error(Error::PacketFlags);
                }
                break;
            case kItClearState: {
                if (body.size() != 1) {
                    return error(Error::PacketLength);
                }
                if (body[0] != 0) {
                    return error(Error::PacketFlags);
                }
                const auto saved_indirect_base = state.indirect_args_addr;
                state = {};
                state.indirect_args_addr = saved_indirect_base;
                state.instances = 0;
                // Nonzero reset values from Liverpool Regs::SetDefaults.
                state.color_target_mask = 0xdeadbeefu;
                state.shaders.num_interp = 2;
                state.shaders.clipper_control = 0x00090000u;
                state.viewport.clipper_control_written = true;
                previous_was_clear = true;
                break;
            }
            case kItSetBase: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 3) {
                    return error(Error::PacketLength);
                }
                const auto base_index = body[0] & 0xfu;
                if (base_index > 3u) {
                    return error(Error::PacketFlags);
                }
                if (base_index == 1u) { // DrawIndexIndirPatchTable
                    state.indirect_args_addr = (std::uint64_t{body[2] & 0xffffu} << 32) | body[1];
                }
                break;
            }
            case kItIndexBufferSize:
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 1) {
                    return error(Error::PacketLength);
                }
                state.num_indices = body[0];
                break;
            case kItDispatchDirect: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 4) {
                    return error(Error::PacketLength);
                }
                auto& regs = compute_regs;
                regs[1] = body[0];
                regs[2] = body[1];
                regs[3] = body[2];
                regs[0] = body[3];
                if ((body[3] & 1u) == 0 || body[0] == 0 || body[1] == 0 || body[2] == 0) {
                    break;
                }
                const auto shader_addr =
                    ((std::uint64_t{regs[kCsPgmHi] & 0xffu} << 32) | regs[kCsPgmLo]) << 8;
                const std::array wg{regs[kCsNumThreadX] & 0xffffu,
                                    regs[kCsNumThreadX + 1] & 0xffffu,
                                    regs[kCsNumThreadX + 2] & 0xffffu};
                const std::array partial_wg{regs[kCsNumThreadX] >> 16,
                                            regs[kCsNumThreadX + 1] >> 16,
                                            regs[kCsNumThreadX + 2] >> 16};
                if (shader_addr == 0 || wg[0] == 0 || wg[1] == 0 || wg[2] == 0) {
                    return error(Error::PacketFlags);
                }
                std::array<std::uint32_t, 16> ud{};
                std::copy_n(regs.begin() + kCsUserData0, ud.size(), ud.begin());
                std::array<std::uint32_t, 3> start{};
                if ((body[3] & kForceStartAtZero) == 0) {
                    std::copy_n(regs.begin() + kCsStartX, start.size(), start.begin());
                }
                EmitCommand(MetalGraphicsPm4Dispatch{
                    shader_addr, ud, wg, partial_wg, {body[0], body[1], body[2]}, 0,
                    regs[kCsPgmRsrc1], regs[kCsPgmRsrc2], start});
                break;
            }
            case kItDispatchIndirect: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 2 && body.size() != 3) {
                    return error(Error::PacketLength);
                }
                auto& regs = compute_regs;
                const std::uint64_t args_addr =
                    body.size() == 2
                        ? (state.indirect_args_addr + body[0])
                        : ((std::uint64_t{body[1] & 0xffffu} << 32) | body[0]);
                const auto initiator = regs[0] = body.back();
                if ((initiator & 1u) == 0) {
                    break;
                }
                const auto shader_addr =
                    ((std::uint64_t{regs[kCsPgmHi] & 0xffu} << 32) | regs[kCsPgmLo]) << 8;
                const std::array wg{regs[kCsNumThreadX] & 0xffffu,
                                    regs[kCsNumThreadX + 1] & 0xffffu,
                                    regs[kCsNumThreadX + 2] & 0xffffu};
                const std::array partial_wg{regs[kCsNumThreadX] >> 16,
                                            regs[kCsNumThreadX + 1] >> 16,
                                            regs[kCsNumThreadX + 2] >> 16};
                if (shader_addr == 0 || args_addr == 0 || (args_addr & 3u) != 0 ||
                    args_addr > kGuestAddressLimit - 12 || wg[0] == 0 || wg[1] == 0 || wg[2] == 0) {
                    return error(Error::PacketFlags);
                }
                std::array<std::uint32_t, 16> ud{};
                std::copy_n(regs.begin() + kCsUserData0, ud.size(), ud.begin());
                EmitCommand(MetalGraphicsPm4Dispatch{
                    shader_addr, ud, wg, partial_wg, {0, 0, 0}, args_addr,
                    regs[kCsPgmRsrc1], regs[kCsPgmRsrc2]});
                break;
            }
            case kItReleaseMem: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 6) {
                    return error(Error::PacketLength);
                }
                const auto data_control = body[1];
                const auto int_sel = (data_control >> 24) & 0x7u;
                const auto data_sel = (data_control >> 29) & 0x7u;
                if (data_sel > 4u) {
                    return error(Error::PacketFlags);
                }
                using Kind = MetalGraphicsPm4Fence::DataKind;
                const auto kind = data_sel == 0 ? Kind::None
                                 : data_sel == 1 ? Kind::Data32
                                 : data_sel == 2 ? Kind::Data64
                                 : data_sel == 3 ? Kind::GpuClock64
                                                 : Kind::PerfCounter;
                const auto target_addr = (std::uint64_t{body[3] & 0xffffu} << 32) | body[2];
                if (kind != Kind::None &&
                    (target_addr == 0 || (target_addr & 3u) != 0 ||
                     target_addr > kGuestAddressLimit - sizeof(std::uint64_t))) {
                    return error(Error::PacketFlags);
                }
                const auto value = (std::uint64_t{body[5]} << 32) | body[4];
                EmitCommand(MetalGraphicsPm4Fence{target_addr, value, kind, int_sel != 0});
                break;
            }
            case kItDmaData: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 6) {
                    return error(Error::PacketLength);
                }
                const auto control = body[0];
                const auto dst_sel = (control >> 20) & 3u;
                const auto src_sel = (control >> 29) & 3u;
                const auto src_lo = body[1];
                const auto src_hi = body[2];
                const auto dst_lo = body[3];
                const auto dst_hi = body[4];
                const auto cmd = body[5];
                const auto num_bytes = cmd & 0x1fffffu;
                const bool sas_reg = ((cmd >> 26) & 1u) != 0;
                const bool das_reg = ((cmd >> 27) & 1u) != 0;
                if (dst_lo == 0x3022Cu || sas_reg || das_reg || num_bytes == 0) {
                    break;
                }
                if (dst_sel == 2u) {
                    return error(Error::PacketFlags);
                }
                using SrcKind = MetalGraphicsPm4Dma::SrcKind;
                using DstKind = MetalGraphicsPm4Dma::DstKind;
                const auto src_kind = src_sel == 2u ? SrcKind::Data
                                     : src_sel == 1u ? SrcKind::Gds
                                                     : SrcKind::Memory;
                const auto dst_kind = dst_sel == 1u ? DstKind::Gds : DstKind::Memory;
                const auto src_addr = (std::uint64_t{src_hi} << 32) | src_lo;
                const auto dst_addr = (std::uint64_t{dst_hi} << 32) | dst_lo;
                EmitCommand(MetalGraphicsPm4Dma{
                    src_kind, dst_kind, src_addr, dst_addr, src_lo, num_bytes});
                break;
            }
            case kItMemSemaphore: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 2) {
                    return error(Error::PacketLength);
                }
                const auto sem_addr = (std::uint64_t{body[1] & 0xffu} << 32) | (body[0] & ~7u);
                const auto sem_sel = (body[1] >> 29) & 0x7u;
                const bool write_one = ((body[1] >> 20) & 1u) != 0;
                if (sem_addr == 0 || (sem_sel != 6u && sem_sel != 7u)) {
                    return error(Error::PacketFlags);
                }
                EmitCommand(MetalGraphicsPm4Semaphore{sem_addr, sem_sel == 6u, write_one});
                break;
            }
            case kItSetPredication:
            case kItStrmoutBufferUpdate:
            case kItCopyData:
            case kItGetLodStats:
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                break;
            case kItAcquireMem:
                if (body.size() != kGnmInitAcquire.size()) {
                    return error(Error::PacketLength);
                }
                if (!allow_ops &&
                    (!follows_clear || draw_count != 0 || !std::ranges::equal(body, kGnmInitAcquire))) {
                    return error(Error::Opcode);
                }
                break;
            case kItPfpSyncMe:
                if (body.size() != 1) {
                    return error(Error::PacketLength);
                }
                break;
            case kItEventWrite:
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 1 && body.size() != 3) {
                    return error(Error::PacketLength);
                }
                break;
            case kItEventWriteEop: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 5) {
                    return error(Error::PacketLength);
                }
                const auto data_control = body[2];
                const auto data_sel = (data_control >> 29) & 0x7u;
                const auto int_sel = (data_control >> 24) & 0x3u;
                if (data_sel > 4u) {
                    return error(Error::PacketFlags);
                }
                using Kind = MetalGraphicsPm4Fence::DataKind;
                const auto kind = data_sel == 0 ? Kind::None
                                 : data_sel == 1 ? Kind::Data32
                                 : data_sel == 2 ? Kind::Data64
                                 : data_sel == 3 ? Kind::GpuClock64
                                                 : Kind::PerfCounter;
                const auto target_addr =
                    (std::uint64_t{data_control & kEopAddressHiMask} << 32) | body[1];
                if (kind != Kind::None &&
                    (target_addr == 0 || (target_addr & 3u) != 0 ||
                     target_addr > kGuestAddressLimit - sizeof(std::uint64_t))) {
                    return error(Error::PacketFlags);
                }
                const auto value = (std::uint64_t{body[4]} << 32) | body[3];
                EmitCommand(MetalGraphicsPm4Fence{target_addr, value, kind, int_sel != 0});
                break;
            }
            case kItEventWriteEos: {
                if (!allow_ops) {
                    return error(Error::Opcode);
                }
                if (body.size() != 4) {
                    return error(Error::PacketLength);
                }
                const auto cmd = (body[2] >> 29) & 0x7u;
                if (cmd == 1u) { // GDS store not yet supported
                    return error(Error::PacketFlags);
                }
                const auto target_addr =
                    (std::uint64_t{body[2] & kEopAddressHiMask} << 32) | body[1];
                if (target_addr == 0 || (target_addr & 3u) != 0 ||
                    target_addr > kGuestAddressLimit - sizeof(std::uint32_t)) {
                    return error(Error::PacketFlags);
                }
                EmitCommand(
                    MetalGraphicsPm4Fence{target_addr, body[3],
                                          MetalGraphicsPm4Fence::DataKind::Data32, false});
                break;
            }
            case kItRewind: {
                if (body.size() != 1) {
                    return error(Error::PacketLength);
                }
                if (depth != 0) {
                    return error(Error::Opcode);
                }
                const auto payload =
                    std::atomic_ref<std::uint32_t>{const_cast<std::uint32_t&>(body[0])}.load(
                        std::memory_order_acquire);
                if ((payload & kRewindReady) == 0) {
                    return error(Error::RewindPending);
                }
                break;
            }
            case kItWaitRegMem: {
                if (body.size() != 6) {
                    return error(Error::PacketLength);
                }
                const auto fn = static_cast<std::uint8_t>(body[0] & 0x7u);
                const bool mem_space = ((body[0] >> 4) & 1u) != 0;
                // GNM InsertWaitFlipDone compares the full low word of an eight-byte VideoOut label.
                const auto label = DecodeLabel(body[1] & ~3u, body[2] & 0xffffu, body[3]);
                if (!allow_ops) {
                    if (!check_label || depth != 0 || read_indirect || draw_count != 0 ||
                        body[0] != 0x13u || !label || (body[1] & 3u) != 0 || body[2] > 0xffffu ||
                        label->address % sizeof(std::uint64_t) || label->value != 0 ||
                        body[4] != 0xffffffffu || body[5] != 10) {
                        return error(Error::Opcode);
                    }
                    const auto ready = check_label(label->address);
                    if (!ready) {
                        return error(Error::Opcode);
                    }
                    if (!*ready) {
                        auto pending = error(Error::WaitPending);
                        pending.wait_address = label->address;
                        return pending;
                    }
                    break;
                }
                if (!mem_space || fn > 6u || !label) {
                    return error(Error::Opcode);
                }
                // Preserve early lazy VideoOut wait before reading trailing IBs when at root with no prior ops.
                if (check_label && depth == 0 && !read_indirect &&
                    (batch_ops ? batch_ops->empty() : flat_ops->empty()) &&
                    body[0] == 0x13u && (body[1] & 3u) == 0 && body[2] <= 0xffffu &&
                    label->address % sizeof(std::uint64_t) == 0 && label->value == 0 &&
                    body[4] == 0xffffffffu && body[5] == 10) {
                    if (const auto ready = check_label(label->address)) {
                        if (!*ready) {
                            auto pending = error(Error::WaitPending);
                            pending.wait_address = label->address;
                            return pending;
                        }
                        break;
                    }
                }
                EmitCommand(MetalGraphicsPm4Wait{label->address, body[3], body[4], fn});
                break;
            }
            case pm4::kItNop:
                if (!body.empty() && body.front() == kPatchedFlip) {
                    return error(Error::FlipSequence);
                }
                break;
            case kItWriteData: {
                const bool is_patched_flip =
                    depth == 0 && flip && words.size() - offset == kFlipDwords &&
                    (!allow_ops || words[offset + 6] == kPatchedFlip);
                if (is_patched_flip) {
                    const auto flip_err =
                        DecodeFlip(words.subspan(offset).first<kFlipDwords>(), offset, *flip);
                    if (!flip_err && allow_ops && *flip) {
                        EmitCommand(**flip);
                    }
                    return flip_err;
                }
                if (allow_ops && body.size() >= 4) {
                    const auto dst_sel = (body[0] >> 8) & 0xfu;
                    const bool wr_one_addr = (body[0] & (1u << 16)) != 0;
                    const auto dst_addr = (std::uint64_t{body[2]} << 32) | body[1];
                    const auto word_count = body.size() - 3;
                    if (!wr_one_addr && (dst_sel == 2u || dst_sel == 5u) &&
                        dst_addr != 0 && (dst_addr & 3u) == 0 &&
                        word_count * sizeof(std::uint32_t) <= kGuestAddressLimit - dst_addr) {
                        for (std::size_t i = 0; i < word_count; ++i) {
                            EmitCommand(MetalGraphicsPm4Fence{
                                dst_addr + i * sizeof(std::uint32_t), body[3 + i],
                                MetalGraphicsPm4Fence::DataKind::Data32, false});
                        }
                        break;
                    }
                }
                return error(Error::FlipSequence);
            }
            case pm4::kItSetShReg:
                packet_error = SetRegisters(body, kShaderBase, 0x400);
                break;
            case kItSetConfigReg:
                packet_error = SetRegisters(body, kConfigBase,
                                            allow_ops ? (kRegisterCount - kConfigBase)
                                                      : (kShaderBase - kConfigBase));
                break;
            case pm4::kItSetContextReg: {
                packet_error = SetRegisters(body, kContextBase, 0x400);
                if (packet_error) break;
                // GNM appends the visible extent to known CB register packets as a Type 3 NOP.
                const auto first = kContextBase + (body.front() & 0xffffu);
                if (first < kColorBase || first >= kColorBase + kColorTargetStride * kMetalColorTargetCount) break;
                const auto offset_in_colors = first - kColorBase;
                const auto reg = offset_in_colors % kColorTargetStride;
                const auto payload_count = header.Count();
                const bool color_packet = reg == 0 &&
                    (payload_count == 0x0e || payload_count == 0x0d || payload_count == 0x0b);
                const bool cmask_packet = reg == kColorCmask - kColorBase && payload_count == 0x04;
                const auto next = words.subspan(offset + count);
                if ((color_packet || cmask_packet) && next.size() >= 2 &&
                    next.front() == 0xc0001000u) {
                    state.ColorTarget(offset_in_colors / kColorTargetStride).extent = next[1];
                }
                break;
            }
            case pm4::kItSetUconfigReg:
                packet_error = SetRegisters(body, kUconfigBase, 0x1000);
                break;
            case kItIndexType:
            case kItNumInstances:
                if (body.size() != 1) {
                    return error(Error::PacketLength);
                }
                if (opcode == kItIndexType) state.index_type = body[0];
                else state.instances = body[0];
                break;
            case kItIndexBase:
                if (body.size() != 2) {
                    return error(Error::PacketLength);
                }
                SetIndexBase(body[0], body[1]);
                break;
            case pm4::kItDrawIndex2:
            case pm4::kItDrawIndexAuto:
            case kItDrawIndexOffset2:
            case pm4::kItDrawIndexIndirect:
                packet_error = Draw(body, opcode);
                break;
            case pm4::kItIndirectBuffer: {
                if (body.size() != 3) {
                    return error(Error::PacketLength);
                }
                const auto child_count = body[2] & kIndirectSizeMask;
                const bool is_chain = (body[2] & kIndirectChain) != 0;
                if (body[1] > 0xffffu || (body[0] & 3u) != 0 ||
                    (body[0] == 0 && body[1] == 0) || child_count == 0 ||
                    (body[2] & ~(kIndirectSizeMask | kIndirectChain | kIndirectValid |
                                 kIndirectVmidMask)) != 0) {
                    return error(Error::IndirectBuffer);
                }
                const unsigned max_depth = allow_ops ? kMaxOpsIndirectDepth : kMaxIndirectDepth;
                const bool depth_exceeded = (!is_chain || !allow_ops) && depth >= max_depth;
                if (depth_exceeded || remaining_hops == 0 || child_count > remaining_words) {
                    return error(Error::Limit);
                }
                const auto child_address = (std::uint64_t{body[1]} << 32) | body[0];
                read_indirect = true;
                remaining_words -= child_count;
                --remaining_hops;
                // Follow a chain at the end of a buffer in this loop. GT7 can chain hundreds, so recursion runs out of stack.
                if (is_chain && allow_ops && offset + count == words.size()) {
                    chain_buf.resize(child_count);
                    if (!read_words || !read_words(child_address, chain_buf)) {
                        return error(Error::IndirectRead);
                    }
                    words = chain_buf;
                    address = child_address;
                    offset = 0;
                    flip = nullptr;  // Only the submitted buffer itself ends in a flip.
                    read_indirect = false;
                    continue;
                }
                const unsigned next_depth = (is_chain && allow_ops) ? depth : depth + 1;
                std::vector<std::uint32_t> fallback_child;
                auto& child = (next_depth < ib_scratch.size() && next_depth > depth)
                                  ? ib_scratch[next_depth]
                                  : fallback_child;
                child.resize(child_count);
                if (!read_words || !read_words(child_address, child)) {
                    return error(Error::IndirectRead);
                }
                // Commands follow this chain, so it can't replace the buffer. Its depth doesn't grow, so count it here.
                const bool nested_chain = is_chain && allow_ops;
                if (nested_chain && nested_chains >= kMaxNestedChains) {
                    return error(Error::Limit);
                }
                nested_chains += nested_chain;
                if (const auto nested = Decode(child, child_address, next_depth)) {
                    return nested;
                }
                nested_chains -= nested_chain;
                break;
            }
            default:
                return error(Error::Opcode);
            }
            if (packet_error) {
                return error(*packet_error);
            }
            offset += count;
        }
        return {};
    }
};

std::variant<std::size_t, MetalGraphicsPm4Error> DecodeSubmission(
    MetalGraphicsState& state, std::array<std::uint32_t, 0x50>& compute_regs,
    std::vector<std::vector<std::uint32_t>>& ib_scratch,
    std::vector<std::uint32_t>& owned_chain,
    std::vector<MetalGuestDraw>* draws,
    std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
    const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
    const MetalGraphicsPm4CheckVideoOutLabel& check_label,
    std::vector<MetalGraphicsOp>* ops, std::vector<MetalGraphicsBatchOp>* batches = nullptr,
    std::deque<std::vector<MetalGuestDraw>>* free_draws = nullptr, std::size_t* free_draw_capacity = nullptr) {
    if (!ccb.empty()) {
        return MetalGraphicsPm4Error{Error::ConstantEngine, 0, 0, ccb.front()};
    }
    if (dcb.size() > kMaxWords) {
        return MetalGraphicsPm4Error{Error::Limit, 0, 0, dcb.front()};
    }
    if (ib_scratch.size() < kMaxOpsIndirectDepth + 2) {
        ib_scratch.resize(kMaxOpsIndirectDepth + 2);
    }
    std::vector<MetalGraphicsOp> flat_ops;
    std::vector<MetalGraphicsBatchOp> batch_ops;
    if (batches) batch_ops.reserve(64);
    Submission submission{state, compute_regs, read_words, check_label, draws, ops ? &flat_ops : nullptr,
                          batches ? &batch_ops : nullptr, ops || batches, kMaxWords - dcb.size(),
                          kMaxIndirectHops, 0, ib_scratch, owned_chain, free_draws, free_draw_capacity};
    std::optional<MetalGraphicsPm4Flip> decoded_flip;
    if (const auto error = submission.Decode(dcb, 0, 0, flip ? &decoded_flip : nullptr)) {
        return *error;
    }
    state = submission.state;
    compute_regs = submission.compute_regs;
    if (flip) {
        *flip = decoded_flip;
    }
    if (ops) *ops = std::move(flat_ops);
    if (batches) *batches = std::move(batch_ops);
    return submission.draw_count;
}

} // namespace

std::variant<std::size_t, MetalGraphicsPm4Error> MetalGraphicsPm4Decoder::DecodeBatches(
    std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
    const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
    const MetalGraphicsPm4CheckVideoOutLabel& check_label, std::vector<MetalGraphicsBatchOp>* ops) {
    return DecodeSubmission(state_, compute_regs_, ib_scratch_, owned_chain_, nullptr, dcb, ccb,
                            read_words, flip, check_label, nullptr, ops, &free_draws_, &free_draw_capacity_);
}

void MetalGraphicsPm4Decoder::RecycleDrawBatch(MetalGraphicsDrawBatch&& batch) {
    // Limit retained memory even after an unusually large submission. Reuse in
    // stream order so repeated passes tend to get their previous capacity.
    constexpr std::size_t limit = (16u << 20) / sizeof(MetalGuestDraw);
    if (!batch.draws.capacity() || batch.draws.capacity() > limit - free_draw_capacity_) return;
    free_draw_capacity_ += batch.draws.capacity();
    batch.draws.clear();
    free_draws_.push_back(std::move(batch.draws));
}

std::variant<std::size_t, MetalGraphicsPm4Error> MetalGraphicsPm4Decoder::DecodeCommands(
    std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
    const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
    const MetalGraphicsPm4CheckVideoOutLabel& check_label, std::vector<MetalGraphicsOp>* ops) {
    return DecodeSubmission(state_, compute_regs_, ib_scratch_, owned_chain_, nullptr, dcb, ccb, read_words, flip, check_label, ops);
}

MetalGraphicsPm4Result MetalGraphicsPm4Decoder::Decode(
    std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
    const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
    const MetalGraphicsPm4CheckVideoOutLabel& check_label, std::vector<MetalGraphicsOp>* ops) {
    std::vector<MetalGuestDraw> draws;
    const auto result = DecodeSubmission(state_, compute_regs_, ib_scratch_, owned_chain_, &draws, dcb, ccb, read_words, flip, check_label, ops);
    if (const auto* error = std::get_if<MetalGraphicsPm4Error>(&result)) return *error;
    return draws;
}

} // namespace armgt
