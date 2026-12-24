#include "armgt/shadgt_graphics_bridge.hpp"

#include "gcn_compile_memory.hpp"
#include "shadgt_stage_compiler.hpp"
#include "common/recoverable.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/frontend/decode.h"
#include "shader_recompiler/info.h"
#include "shader_recompiler/ir/ir_emitter.h"
#include "shader_recompiler/ir/passes/resource_pass.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/recompiler.h"
#include "shader_recompiler/runtime_info.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <xxhash.h>

namespace armgt {
namespace {

constexpr Shader::Profile kMetalSpirvProfile{
    .emulate_null_images = true,
    .supported_spirv = 0x00010500,
    .subgroup_size = 32,
};

using Constants = GcnHullCompilation::TessellationConstants;
using ConstantWords = decltype(Constants::words);
static_assert(sizeof(Shader::TessellationDataConstantBuffer) == sizeof(ConstantWords));

// GCN half-border clamps the sample center to the edge of the image. Linear taps
// beyond that edge still use the sampler border color.
void LowerBorderSamples(Shader::IR::Program& program) {
    namespace IR = Shader::IR;
    using Type = AmdGpu::ImageType;
    if (program.info.samplers.empty()) return;
    for (auto* block : program.blocks) {
        for (auto& inst : block->Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::ImageSampleExplicitLod:
            case IR::Opcode::ImageSampleDrefExplicitLod:
            case IR::Opcode::ImageGradient:
            case IR::Opcode::ImageSampleImplicitLod:
            case IR::Opcode::ImageSampleDrefImplicitLod:
            case IR::Opcode::ImageGather:
            case IR::Opcode::ImageGatherDref:
                break;
            default:
                continue;
            }
            const auto handle = inst.Arg(0).U32();
            const auto& resource = program.info.samplers[handle >> 16];
            const auto sampler = Shader::EffectiveSampler(resource.GetSharp(program.info));
            const std::array modes{sampler.clamp_x.Value(), sampler.clamp_y.Value(),
                                   sampler.clamp_z.Value()};
            using Clamp = AmdGpu::ClampMode;
            if (std::ranges::none_of(modes, [](Clamp mode) {
                    return mode == Clamp::ClampHalfBorder || mode == Clamp::MirrorOnceHalfBorder ||
                           mode == Clamp::MirrorOnceBorder;
                })) continue;
            const auto& image = program.info.images[handle & 0xffff];
            const auto type = image.GetSharp(program.info).GetViewType(image.is_array);
            // Cube direction vectors and array-layer indices are not normalized UVs.
            if (type == Type::Cube) continue;
            const unsigned axes = type == Type::Color3D ? 3 :
                type == Type::Color1D || type == Type::Color1DArray ? 1 : 2;
            IR::IREmitter ir{*block, IR::Block::InstructionList::s_iterator_to(inst)};
            auto coords = inst.Arg(1);
            for (unsigned axis = 0; axis < axes; ++axis) {
                const auto mode = modes[axis];
                const bool mirror = mode == Clamp::MirrorOnceHalfBorder || mode == Clamp::MirrorOnceBorder;
                if (!mirror && mode != Clamp::ClampHalfBorder) continue;
                IR::F32 value{type == Type::Color1D ? coords : ir.CompositeExtract(coords, axis)};
                if (mirror) value = IR::F32{ir.FPAbs(value)};
                if (mode != Clamp::MirrorOnceBorder) value = ir.FPSaturate(value);
                coords = type == Type::Color1D ? IR::Value{value} : ir.CompositeInsert(coords, value, axis);
            }
            inst.SetArg(1, coords);
        }
    }
}

bool HasOnlyRasterEffects(const Shader::IR::Program& program) {
    const auto& info = program.info;
    const bool ordinary_vertex = info.hw_stage == Shader::HwStage::Vertex &&
                                 info.sw_stage == Shader::SwStage::Vertex;
    const bool fragment = info.hw_stage == Shader::HwStage::Fragment &&
                          info.sw_stage == Shader::SwStage::Fragment;
    // Sampling an image affects the exported value but cannot write back
    // into guest resources. Keep both the resource and instruction checks
    // for image stores, atomics and all other non-raster effects.
    if ((!ordinary_vertex && !fragment) || info.uses_dma || info.uses_direct ||
        !info.fmasks.empty() ||
        std::ranges::any_of(info.images, [](const auto& image) {
            return image.is_written || image.is_atomic;
        }) ||
        std::ranges::any_of(info.buffers, [](const Shader::BufferResource& buffer) {
            return buffer.is_written || buffer.buffer_type == Shader::BufferType::GdsBuffer;
        })) {
        return false;
    }

    for (const auto* block : program.blocks) {
        for (const auto& inst : block->Instructions()) {
            using Shader::IR::Opcode;
            switch (inst.GetOpcode()) {
            case Opcode::ConditionRef:
            case Opcode::Prologue:
            case Opcode::Epilogue:
            case Opcode::Discard:
            case Opcode::DiscardCond:
            case Opcode::SetAttribute:
                break;
            default:
                if (inst.MayHaveSideEffects()) return false;
                break;
            }
        }
    }
    return true;
}

std::optional<std::array<u32, 2>> TrackFormattedStores(Shader::IR::Program& program,
                                                       const Shader::RuntimeInfo& runtime,
                                                       NativeStoreCoverageInputs* coverage_inputs) {
    namespace IR = Shader::IR;
    auto& info = program.info;
    if (!info.images.empty() || info.uses_dma || info.uses_direct ||
        info.buffers.size() >= Shader::NUM_BUFFERS) return std::nullopt;
    std::optional<u32> output;
    for (u32 i = 0; i < info.buffers.size(); ++i) {
        const auto& resource = info.buffers[i];
        if (!resource.is_written) continue;
        if (output || !resource.is_formatted || resource.buffer_type != Shader::BufferType::Guest) return std::nullopt;
        output = i;
    }
    if (!output) return std::nullopt;
    std::vector<IR::Inst*> stores;
    for (auto* block : program.blocks) {
        for (auto& inst : block->Instructions()) {
            if (!Shader::Optimization::IsBufferInstruction(inst) || inst.Arg(0).U32() != *output) continue;
            if (inst.GetOpcode() != IR::Opcode::StoreBufferU32 && inst.GetOpcode() != IR::Opcode::StoreBufferF32) {
                return std::nullopt;
            }
            stores.push_back(&inst);
        }
    }
    if (stores.empty()) return std::nullopt;
    if (coverage_inputs) {
        *coverage_inputs = {};
        const bool no_shared = runtime.hw_stage != Shader::HwStage::Compute ||
                               runtime.hw.cs.shared_memory_size == 0;
        if (no_shared) {
            bool pure = true;
            u16 ud_mask = 0;
            std::vector<u32> flat_dws;
            std::vector<std::pair<u32, u32>> const_buf_dws;
            std::vector<const IR::Inst*> worklist;
            std::vector<const IR::Inst*> visited;
            const auto enqueue_val = [&](const IR::Value& v) {
                if (v.IsImmediate()) return;
                const IR::Inst* ins = v.Inst();
                if (!ins) return;
                if (std::ranges::find(visited, ins) == visited.end()) {
                    visited.push_back(ins);
                    worklist.push_back(ins);
                }
            };
            for (const auto* st : stores) enqueue_val(st->Arg(1));
            for (const auto* block : program.blocks) {
                for (const auto& inst : block->Instructions()) {
                    if (inst.GetOpcode() == IR::Opcode::ConditionRef ||
                        inst.GetOpcode() == IR::Opcode::DiscardCond) {
                        for (size_t k = 0; k < inst.NumArgs(); ++k) enqueue_val(inst.Arg(k));
                    }
                }
            }
            const char* fail_reason = nullptr;
            int fail_op = -1;
            const auto run_slice = [&](bool& is_pure) {
                while (!worklist.empty() && is_pure) {
                    const IR::Inst* cur = worklist.back();
                    worklist.pop_back();
                    using Op = IR::Opcode;
                    const auto op = cur->GetOpcode();
                    if (op == Op::GetUserData) {
                        const u32 reg = static_cast<u32>(cur->Arg(0).ScalarReg());
                        if (reg < 16) ud_mask |= static_cast<u16>(1u << reg);
                        else { is_pure = false; fail_reason = "ud>=16"; fail_op = static_cast<int>(op); }
                    } else if (op == Op::ReadConst) {
                        const u16 off = cur->Flags<u16>();
                        if (off != 0) flat_dws.push_back(off);
                        else { is_pure = false; fail_reason = "rc0"; fail_op = static_cast<int>(op); }
                    } else if (op == Op::ReadConstBuffer) {
                        const u16 off = cur->Flags<IR::BufferInstInfo>().flatbuf_off_dw;
                        if (off != 0) {
                            flat_dws.push_back(off);
                        } else if (cur->Arg(0).IsImmediate() && cur->Arg(1).IsImmediate() &&
                                   cur->Arg(0).U32() < info.buffers.size() &&
                                   !info.buffers[cur->Arg(0).U32()].is_written) {
                            const u32 h = cur->Arg(0).U32();
                            const u32 dw = cur->Arg(1).U32();
                            if (info.buffers[h].buffer_type == Shader::BufferType::Flatbuf) {
                                flat_dws.push_back(dw);
                            } else if (info.buffers[h].buffer_type == Shader::BufferType::Guest) {
                                const_buf_dws.push_back({h, dw});
                            } else {
                                is_pure = false; fail_reason = "rcb_type"; fail_op = static_cast<int>(op);
                            }
                        } else {
                            is_pure = false; fail_reason = "rcb0"; fail_op = static_cast<int>(op);
                        }
                    } else if (Shader::Optimization::IsBufferInstruction(*cur)) {
                        if (op == Op::LoadBufferU32 && cur->Arg(0).IsImmediate() &&
                            cur->Arg(0).U32() < info.buffers.size() &&
                            info.buffers[cur->Arg(0).U32()].buffer_type == Shader::BufferType::Flatbuf &&
                            cur->Arg(1).IsImmediate() && (cur->Arg(1).U32() & 3u) == 0) {
                            flat_dws.push_back(cur->Arg(1).U32() / 4);
                        } else {
                            is_pure = false;
                            fail_reason = "buf";
                            fail_op = static_cast<int>(op);
                        }
                    } else if (op == Op::ConditionRef || op == Op::DiscardCond ||
                               op == Op::Prologue || op == Op::Epilogue) {
                        for (size_t k = 0; k < cur->NumArgs(); ++k) enqueue_val(cur->Arg(k));
                    } else if (cur->MayHaveSideEffects()) {
                        is_pure = false;
                        fail_reason = "sidefx";
                        fail_op = static_cast<int>(op);
                    } else {
                        for (size_t k = 0; k < cur->NumArgs(); ++k) enqueue_val(cur->Arg(k));
                    }
                }
            };
            run_slice(pure);
            if (!pure && fail_reason) {
                static int s_cov_dbg = 0;
                if (s_cov_dbg < 6) {
                    ++s_cov_dbg;
                    std::fprintf(stderr, "[armgt-cov-impure] hash=%#llx reason=%s op=%d bufs=%zu shmem=%u\n",
                                 static_cast<unsigned long long>(info.pgm_hash), fail_reason, fail_op,
                                 info.buffers.size(), runtime.hw.cs.shared_memory_size);
                }
            }
            if (pure) {
                std::sort(flat_dws.begin(), flat_dws.end());
                flat_dws.erase(std::unique(flat_dws.begin(), flat_dws.end()), flat_dws.end());
                std::sort(const_buf_dws.begin(), const_buf_dws.end());
                const_buf_dws.erase(std::unique(const_buf_dws.begin(), const_buf_dws.end()), const_buf_dws.end());
                coverage_inputs->pure = true;
                coverage_inputs->user_data_mask = ud_mask;
                coverage_inputs->flat_dwords = flat_dws;
                coverage_inputs->const_buf_dwords = const_buf_dws;

                // Extend slice to stored values to detect deterministic uniform-word fills.
                bool value_pure = true;
                for (const auto* st : stores) {
                    for (size_t k = 2; k < st->NumArgs(); ++k) enqueue_val(st->Arg(k));
                }
                run_slice(value_pure);
                if (value_pure) {
                    std::sort(flat_dws.begin(), flat_dws.end());
                    flat_dws.erase(std::unique(flat_dws.begin(), flat_dws.end()), flat_dws.end());
                    std::sort(const_buf_dws.begin(), const_buf_dws.end());
                    const_buf_dws.erase(std::unique(const_buf_dws.begin(), const_buf_dws.end()), const_buf_dws.end());
                    coverage_inputs->value_pure = true;
                    coverage_inputs->value_user_data_mask = ud_mask;
                    coverage_inputs->value_flat_dwords = std::move(flat_dws);
                    coverage_inputs->value_const_buf_dwords = std::move(const_buf_dws);
                }
            }
        }
    }
    const auto coverage = static_cast<u32>(info.buffers.size());
    auto mask_resource = info.buffers[*output];
    mask_resource.used_types = IR::Type::U32;
    info.buffers.push_back(mask_resource);
    for (auto* store : stores) {
        auto& block = *store->GetParent();
        IR::IREmitter ir{block, IR::Block::InstructionList::s_iterator_to(*store)};
        ir.StoreBufferU32(1, ir.Imm32(coverage), store->Arg(1), ir.Imm32(~0u), store->Flags<IR::BufferInstInfo>());
    }
    return std::array{*output, coverage};
}

} // namespace

AmdGpu::ShaderProgram DecodeGcnProgramResources(u32 resources1, u32 resources2) {
    AmdGpu::ShaderProgram program{};
    program.settings = std::bit_cast<decltype(program.settings)>(std::array{resources1, resources2});
    return program;
}

void SetGcnStageResources(Shader::RuntimeInfo& runtime, const AmdGpu::ShaderProgram& program) {
    const auto& settings = program.settings;
    runtime.props = {
        .fp_denorm_mode32 = settings.fp_denorm_mode32,
        .fp_denorm_mode16_64 = settings.fp_denorm_mode64,
        .fp_round_mode32 = settings.fp_round_mode32,
        .fp_round_mode16_64 = settings.fp_round_mode64,
        .num_user_data = settings.num_user_regs,
        .num_input_vgprs = settings.vgpr_comp_cnt,
        .num_allocated_vgprs = program.NumVgprs(),
    };
}

bool ConfigureGcnHullRuntime(Shader::RuntimeInfo& runtime, const AmdGpu::ShaderProgram& program,
                             u32 ls_hs_config, u32 tess_config) {
    runtime.Initialize(Shader::HwStage::Hull, Shader::SwStage::TessellationControl);
    SetGcnStageResources(runtime, program);
    const auto config = std::bit_cast<AmdGpu::LsHsConfig>(ls_hs_config);
    auto& hull = runtime.sw.tcs;
    hull.num_input_control_points = config.hs_input_control_points;
    hull.num_threads = config.hs_output_control_points;
    hull.tess_type = std::bit_cast<AmdGpu::TessellationConfig>(tess_config).type;
    hull.offchip_lds_enable = program.settings.oc_lds_en;
    return runtime.props.num_user_data <= Shader::NUM_USER_DATA_REGS &&
           hull.num_input_control_points != 0 && hull.num_input_control_points <= 32 &&
           hull.num_threads != 0 && hull.num_threads <= 32 &&
           (hull.tess_type == AmdGpu::TessellationType::Triangle ||
            hull.tess_type == AmdGpu::TessellationType::Quad);
}

u32 FragmentFirstCornerParams(std::span<const u32> code) {
    struct Reads {
        u32 blended = 0, corners = 0;
        u32 Params() const { return blended & corners; }
        void Add(u32 op, u32 attribute) { (op == 2 ? corners : blended) |= 1u << (attribute & 31u); }
    };
    // Almost every shader fails this quick look at words that resemble VINTRP instructions.
    Reads quick;
    for (const auto word : code) {
        if (word >> 26 == 0x32u) quick.Add((word >> 16) & 3u, (word >> 10) & 63u);
    }
    if (!quick.Params()) return 0;
    Reads reads;
    Shader::Gcn::GcnCodeSlice slice(code.data(), code.data() + code.size());
    Shader::Gcn::GcnDecodeContext decoder;
    while (!slice.atEnd()) {
        const auto inst = decoder.decodeInstruction(slice);
        if (inst.opcode == Shader::Gcn::Opcode::V_INTERP_P2_F32) reads.Add(1, inst.control.vintrp.attr);
        if (inst.opcode == Shader::Gcn::Opcode::V_INTERP_MOV_F32) reads.Add(2, inst.control.vintrp.attr);
    }
    return reads.Params();
}

std::vector<u32> EmitNativeGcnStage(Shader::Info& info, Shader::RuntimeInfo& runtime,
                                    std::span<const u32> code, std::string& error,
                                    bool bind_guest_buffers,
                                    Shader::Backend::SPIRV::GeometryComputeConfig* geometry,
                                    bool* has_only_raster_effects,
                                    std::optional<std::array<u32, 2>>* store_coverage,
                                    NativeStoreCoverageInputs* coverage_inputs) {
    Shader::Profile profile = kMetalSpirvProfile;
    if (runtime.hw_stage == Shader::HwStage::Compute) {
        profile.max_viewport_width = 16384;
        profile.max_viewport_height = 16384;
        profile.max_shared_memory_size = 32768;
        profile.support_int8 = true;
        profile.support_int16 = true;
        profile.support_int64 = true;
        profile.support_float16 = true;
        profile.supports_image_load_store_lod = true;
    }
    // Each native stage binds the guest byte lengths and shadGT's buffer-validity mask.
    profile.emulate_buffer_robustness = bind_guest_buffers || runtime.hw_stage == Shader::HwStage::Compute ||
                                        runtime.hw_stage == Shader::HwStage::Local || geometry;
    profile.robust_vector_load_fast_path = profile.emulate_buffer_robustness;
    if (runtime.hw_stage == Shader::HwStage::Fragment) info.first_corner_params = FragmentFirstCornerParams(code);
    Shader::Pools pools;
    auto program = Shader::TranslateProgram(code, pools, info, runtime, profile);
    if (info.translation_failed) {
        error = "GCN shader translation failed";
        return {};
    }
    if (geometry && geometry->stage == Shader::Backend::SPIRV::GeometryComputeStage::Geometry) {
        using Shader::IR::Attribute;
        for (u32 index = 0; index < Shader::IR::NumAttributes; ++index) {
            const auto attribute = static_cast<Attribute>(index);
            if (!info.stores.GetAny(attribute)) continue;
            if (attribute != Attribute::Position0 && attribute != Attribute::RenderTargetIndex &&
                !Shader::IR::IsParam(attribute)) {
                error = "Unsupported GS output attribute";
                return {};
            }
            for (u32 component = 0; component < 4; ++component) {
                if (info.stores.Get(attribute, component)) {
                    geometry->outputs.push_back({attribute, component});
                }
            }
        }
    }
    LowerBorderSamples(program);
    if (store_coverage) *store_coverage = TrackFormattedStores(program, runtime, coverage_inputs);
    Shader::Backend::Bindings bindings{};
    auto spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime, program, bindings, geometry);
    if (auto* scope = GcnCompileMemoryScope::Current()) {
        for (auto& table : scope->ImageTables()) {
            for (const auto* block : program.blocks) {
                for (const auto& inst : block->Instructions()) {
                    if (&inst == table.row && inst.GetOpcode() == Shader::IR::Opcode::ReadLane) {
                        table.broadcast_id = inst.Definition<u32>();
                    }
                }
            }
            table.row = nullptr;
        }
    }
    if (spirv.empty()) error = "GCN shader produced no SPIR-V";
    if (has_only_raster_effects) {
        *has_only_raster_effects = !spirv.empty() && HasOnlyRasterEffects(program);
    }
    return spirv;
}

bool GcnHullCompilation::TessellationConstants::Matches(
    std::span<const u32, SrtLayout::kUserDataDwords> user_data, SrtReadContext reader,
    std::string& error) const {
    GcnCompileMemoryScope memory(reader);
    std::array<u32, 4> descriptor;
    if (pointer_register) {
        if (*pointer_register >= user_data.size() - 1) {
            error = "Hull tessellation descriptor pointer exceeds user registers";
            return false;
        }
        const auto base = (u64{user_data[*pointer_register + 1] & 0xffffu} << 32) |
                          user_data[*pointer_register];
        if (!base || !memory.Copy(base + u64{descriptor_dword} * sizeof(u32),
                                  std::as_writable_bytes(std::span{descriptor}))) {
            error = "Hull tessellation descriptor requires CPU-visible guest memory";
            return false;
        }
    } else {
        if (descriptor_dword > user_data.size() - descriptor.size()) {
            error = "Hull tessellation descriptor exceeds user registers";
            return false;
        }
        std::memcpy(descriptor.data(), user_data.data() + descriptor_dword, sizeof(descriptor));
    }
    const auto sharp = std::bit_cast<AmdGpu::Buffer>(descriptor);
    ConstantWords current;
    if (!sharp.base_address || !memory.Copy(sharp.base_address, std::as_writable_bytes(std::span{current}))) {
        error = fmt::format("Hull tessellation constants require CPU-visible guest memory at {:#x}",
                            u64{sharp.base_address});
        return false;
    }
    // RuntimeInfo::InitFromTessConstants and the hull transform specialize
    // only the two strides and the output base. Patch counts and patch bases
    // become patch-local indices. Other fields remain live shader inputs.
    const auto now = std::bit_cast<Shader::TessellationDataConstantBuffer>(current);
    const auto compiled = std::bit_cast<Shader::TessellationDataConstantBuffer>(words);
    if (!GcnCompileMemoryScope::ValidTessellationConstants(now) ||
        now.ls_stride != compiled.ls_stride || now.hs_cp_stride != compiled.hs_cp_stride ||
        now.hs_output_base != compiled.hs_output_base) {
        error = "Hull tessellation constants changed since compilation";
        return false;
    }
    return true;
}

bool CompileGcnGraphicsToSpirv(GcnGraphicsStage stage, std::span<const std::uint32_t> gcn_words,
                               std::vector<std::uint32_t>& spirv, std::string& error) {
    error.clear();
    if (gcn_words.empty()) {
        spirv.clear();
        error = "empty GCN graphics shader";
        return false;
    }

    try {
        const Common::RecoverableScope recoverable;
        const GcnCompileMemoryScope memory({});
        Shader::RuntimeInfo runtime{};
        switch (stage) {
        case GcnGraphicsStage::Vertex:
            runtime.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
            break;
        case GcnGraphicsStage::Fragment: {
            runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
            auto& color = runtime.hw.fs.color_buffers[0];
            color.data_format = AmdGpu::DataFormat::Format8_8_8_8;
            color.num_format = AmdGpu::NumberFormat::Unorm;
            color.export_format = AmdGpu::ShaderExportFormat::ABGR_32;
            color.swizzle = AmdGpu::IdentityMapping;
            break;
        }
        default:
            spirv.clear();
            error = "unsupported GCN graphics stage";
            return false;
        }

        const std::array<u32, Shader::ShaderParams::NumShaderUserData> user_data{};
        const Shader::ShaderParams params{
            .user_data = user_data,
            .code = gcn_words,
            .hash = XXH3_64bits(gcn_words.data(), gcn_words.size_bytes()),
        };
        Shader::Info info(runtime.hw_stage, runtime.sw_stage, params);
        spirv = EmitNativeGcnStage(info, runtime, gcn_words, error);
        return !spirv.empty();
    } catch (const std::exception& exception) {
        spirv.clear();
        error = exception.what();
        return false;
    }
}

std::optional<GcnHullCompilation> CompileGcnHullToSpirv(const GcnHullProgram& input,
                                                       SrtReadContext reader, std::string& error) {
    error.clear();
    if (input.code.empty()) {
        error = "empty GCN hull shader";
        return std::nullopt;
    }

    Shader::RuntimeInfo runtime{};
    if (!ConfigureGcnHullRuntime(runtime, DecodeGcnProgramResources(input.resources1, input.resources2),
                                 input.ls_hs_config, input.tess_config)) {
        error = "invalid Direct Metal hull registers";
        return std::nullopt;
    }
    const auto& hull = runtime.sw.tcs;

    GcnCompileMemoryScope memory(reader);
    try {
        const Common::RecoverableScope recoverable;
        const Shader::ShaderParams params{
            .user_data = input.user_data, .code = input.code, .hash = input.orb_hash,
        };
        Shader::Info info(runtime.hw_stage, runtime.sw_stage, params);
        info.pgm_base = input.address;
        auto spirv = EmitNativeGcnStage(info, runtime, input.code, error);
        if (!memory.FailedAddress() && !spirv.empty() && memory.TessellationConstants()) {
            if (const auto layout = SrtLayout::Prepare(info.srt_info)) {
                const auto pointer_register = static_cast<u32>(info.tess_consts_ptr_base);
                return GcnHullCompilation{std::move(spirv), *layout, hull.ls_stride,
                    hull.NumOutputControlPoints(),
                    {.pointer_register = pointer_register == Shader::IR::NumScalarRegs ?
                         std::nullopt : std::optional{pointer_register},
                     .descriptor_dword = static_cast<u32>(info.tess_consts_dword_offset),
                     .words = *memory.TessellationConstants()}};
            }
            error = "GCN hull shader produced an unsupported SRT layout";
        }
        if (error.empty()) error = "GCN hull shader produced no usable SPIR-V";
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    if (const auto address = memory.FailedAddress()) {
        error = fmt::format("unreadable or GPU-owned GCN hull input at {:#x}", *address);
    }
    return std::nullopt;
}

} // namespace armgt
