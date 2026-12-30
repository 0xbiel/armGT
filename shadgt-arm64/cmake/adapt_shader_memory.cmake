function(armgt_shader_memory_replace source_var original replacement source_file)
    string(REPLACE "${original}" "${replacement}" patched "${${source_var}}")
    if(patched STREQUAL "${${source_var}}")
        message(FATAL_ERROR "armGT shader memory adapter did not match ${source_file}")
    endif()
    set("${source_var}" "${patched}" PARENT_SCOPE)
endfunction()

set(_read_capture "common/read_capture.h")
set(_recompiler "shader_recompiler/recompiler.cpp")
set(_shader_info "shader_recompiler/info.h")
set(_shader_decode "shader_recompiler/frontend/decode.h")
set(_copy_shader "shader_recompiler/frontend/copy_shader.cpp")
set(_fetch_shader "shader_recompiler/frontend/fetch_shader.cpp")
set(_shader_translate "shader_recompiler/frontend/translate/translate.cpp")
set(_interpolation "shader_recompiler/frontend/translate/vector_interpolation.cpp")
set(_attribute_emit "shader_recompiler/backend/spirv/emit_spirv_context_get_set.cpp")
set(_emit_context "shader_recompiler/backend/spirv/spirv_emit_context.cpp")
set(_ring_access "shader_recompiler/ir/passes/ring_access_elimination.cpp")
set(_resource_header "shader_recompiler/resource.h")
set(_resource_patching "shader_recompiler/ir/passes/resource_patching_pass.cpp")
set(_shader_info_collection "shader_recompiler/ir/passes/shader_info_collection_pass.cpp")
set(_spirv_emit "shader_recompiler/backend/spirv/emit_spirv.cpp")
set(_pull_header "video_core/renderer_vulkan/geometry_vertex_pull.h")
set(_pull_source "video_core/renderer_vulkan/geometry_vertex_pull.cpp")
set(_shader_memory_sources
    "${_pull_header}" "${_pull_source}"
    "${_recompiler}" "${_read_capture}" "${_shader_info}" "${_shader_decode}" "${_copy_shader}"
    "${_fetch_shader}" "${_shader_translate}" "${_ring_access}" "${_resource_header}" "${_resource_patching}"
    "${_shader_info_collection}" "${_spirv_emit}" "${_interpolation}" "${_attribute_emit}" "${_emit_context}")
foreach(_source IN LISTS _shader_memory_sources)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SHADGT}/src/${_source}")
    file(READ "${SHADGT}/src/${_source}" "_adapt_${_source}")
endforeach()

# Dealership geometry exports position, five complete vec4 parameters and
# the array layer. Keep the existing per-component and layer validation.
armgt_shader_memory_replace("_adapt_${_pull_header}" "std::array<std::array<u32, 4>, 4> params"
    "std::array<std::array<u32, 4>, 5> params" "${_pull_header}")
armgt_shader_memory_replace("_adapt_${_pull_source}" "config.outputs.size() != 21)"
    "config.outputs.size() != 21 && config.outputs.size() != 25)" "${_pull_source}")
armgt_shader_memory_replace("_adapt_${_pull_source}" "config.outputs.size() == 17 ? 3 : 4"
    "(u32(config.outputs.size()) - 5) / 4" "${_pull_source}")
armgt_shader_memory_replace("_adapt_${_pull_source}" "std::array<Id, 4> params"
    "std::array<Id, 5> params" "${_pull_source}")

# Make existing builds pick up the adjacent adapted header as well.
armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
#include "shader_recompiler/resource.h"
]=] [=[
#include "resource.h"
]=] "${_shader_info}")

# Unused read slots can hold constants with an MSAA array type but impossible sample bits.
# Array reads of that type cannot be translated at all, so there it is always an unused slot.
# Canonicalize before both resource patching and SPIR-V type selection.
armgt_shader_memory_replace("_adapt_${_resource_header}" [=[
        if (!image.Valid()) {
            image = AmdGpu::Image::Null(is_depth);
]=] [=[
        if (!image.Valid() || (!is_written && image.GetType() == AmdGpu::ImageType::Color2DMsaaArray &&
                               (is_array || image.base_level != 0 || image.last_level > 3))) {
            image = AmdGpu::Image::Null(is_depth);
]=] "${_resource_header}")

armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
#include "shader_recompiler/info.h"
]=] [=[
#include "gcn_compile_memory.hpp"
#include "gcn_image_table.hpp"
#include "shader_recompiler/info.h"
]=] "${_resource_patching}")

armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
    u32 image_binding = descriptors.Add(image_res);
]=] [=[
    u32 image_binding = descriptors.Add(image_res);
    if (info.sw_stage == SwStage::TessellationEval &&
        inst.GetOpcode() == IR::Opcode::ImageSampleRaw && !image_res.is_depth &&
        !image_res.is_array && !image_res.is_r128 && image_res.post_op == SharpFetchPostOp::None &&
        image_res.sharp_fetch.summary == SharpFetch<AmdGpu::Image>::Summary::Invalid) {
        if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
            if (const auto table = armgt::DecodeImageTable(resource.sharps[0], image_binding)) {
                scope->RecordImageTable(*table);
            }
        }
    }
]=] "${_resource_patching}")

armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
    if (AmdGpu::IsFmask(image.GetDataFmt())) {
        ASSERT_MSG(!is_written, "FMask storage instructions are not supported");
]=] [=[
    if (AmdGpu::IsFmask(image.GetDataFmt())) {
        ASSERT_MSG(!is_written, "FMask storage instructions are not supported");
        // Folded FMask instructions can leave no reflected image or sampler binding.
        if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
            scope->RecordSharpWord(image_res.sharp_fetch, 1, 0x03f00000u);
            scope->RecordSharpWord(image_res.sharp_fetch, 3, 0x80000000u);
            if (inst.GetOpcode() == IR::Opcode::ImageQueryDimensions) {
                scope->RecordSharpWord(image_res.sharp_fetch, 2, 0x0fffffffu);
            }
        }
]=] "${_resource_patching}")

# GCN MIMG instructions with DA=1 always include the slice VGPR in vaddr even when the runtime T#
# has a non-array type (Color1D/Color2D/Color2DMsaa), and unnormalized coordinates with explicit
# LOD are expressed in texels of the sampled mip level rather than mip 0.
armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
        const auto lod_arg = [&] -> IR::Value {
            switch (view_type) {
            case AmdGpu::ImageType::Color1D: // x, [lod]
                return body->Arg(1);
            case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
            case AmdGpu::ImageType::Color2D:      // x, y, [lod]
                return body->Arg(2);
            case AmdGpu::ImageType::Color2DArray: // x, y, slice, [lod]
            case AmdGpu::ImageType::Cube:         // x, y, face, [lod]
            case AmdGpu::ImageType::Color3D:      // x, y, z, [lod]
                return body->Arg(3);
            case AmdGpu::ImageType::Color2DMsaa:
            case AmdGpu::ImageType::Color2DMsaaArray:
            default:
                UNREACHABLE_MSG("Invalid image type {}", view_type);
            }
        }();
]=] [=[
        const auto lod_arg = [&] -> IR::Value {
            switch (view_type) {
            case AmdGpu::ImageType::Color1D: // x[, slice if da=1], [lod]
                return body->Arg(inst_info.is_array ? 2 : 1);
            case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
                return body->Arg(2);
            case AmdGpu::ImageType::Color2D: // x, y[, slice if da=1], [lod]
                return body->Arg(inst_info.is_array ? 3 : 2);
            case AmdGpu::ImageType::Color2DArray: // x, y, slice, [lod]
            case AmdGpu::ImageType::Cube:         // x, y, face, [lod]
            case AmdGpu::ImageType::Color3D:      // x, y, z, [lod]
                return body->Arg(3);
            case AmdGpu::ImageType::Color2DMsaa:
            case AmdGpu::ImageType::Color2DMsaaArray:
            default:
                UNREACHABLE_MSG("Invalid image type {}", view_type);
            }
        }();
]=] "${_resource_patching}")

armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
    const bool is_msaa = view_type == AmdGpu::ImageType::Color2DMsaa ||
                         view_type == AmdGpu::ImageType::Color2DMsaaArray;
    const bool unnormalized = sampler.force_unnormalized || inst_info.is_unnormalized;
    const bool needs_dimentions = (!is_msaa && unnormalized) || (is_msaa && !unnormalized);
    const auto dimensions =
        needs_dimentions ? ir.ImageQueryDimension(handle, ir.Imm32(0u), ir.Imm1(false), inst_info)
                         : IR::Value{};
    const auto get_coord = [&](u32 coord_idx, u32 dim_idx) -> IR::Value {
        const auto coord = get_addr_reg(coord_idx);
        if (is_msaa) {
            // For MSAA images preserve the unnormalized coord or manually unnormalize it
            if (unnormalized) {
                return ir.ConvertFToU(32, coord);
            } else {
                const auto dim =
                    ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
                return ir.ConvertFToU(32, ir.FPMul(coord, dim));
            }
        }
        if (unnormalized) {
            // Normalize the coordinate for sampling, dividing by its corresponding dimension.
            const auto dim =
                ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
            return ir.FPDiv(coord, dim);
        }
        return coord;
    };

    // Now we can load body components as noted in Table 8.9 Image Opcodes with Sampler
    const IR::Value coords = [&] -> IR::Value {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x
            addr_reg = addr_reg + 1;
            return get_coord(addr_reg - 1, 0);
        case AmdGpu::ImageType::Color1DArray: // x, slice
        case AmdGpu::ImageType::Color2D:      // x, y
        case AmdGpu::ImageType::Color2DMsaa:  // x, y
            addr_reg = addr_reg + 2;
            return ir.CompositeConstruct(get_coord(addr_reg - 2, 0), get_coord(addr_reg - 1, 1));
        case AmdGpu::ImageType::Color2DArray: // x, y, slice
        case AmdGpu::ImageType::Cube:         // x, y, face
        case AmdGpu::ImageType::Color3D:      // x, y, z
            addr_reg = addr_reg + 3;
            return ir.CompositeConstruct(get_coord(addr_reg - 3, 0), get_coord(addr_reg - 2, 1),
                                         get_coord(addr_reg - 1, 2));
        default:
            UNREACHABLE();
        }
    }();

    ASSERT(!inst_info.has_lod || !inst_info.has_lod_clamp);
    const bool explicit_lod = inst_info.has_lod || inst_info.force_level0;
    const IR::F32 lod = inst_info.has_lod        ? get_addr_reg(addr_reg++)
                        : inst_info.force_level0 ? ir.Imm32(0.0f)
                                                 : IR::F32{};
    const IR::F32 lod_clamp = inst_info.has_lod_clamp ? get_addr_reg(addr_reg++) : IR::F32{};
]=] [=[
    // Advance across coordinate VGPRs first so explicit LOD is known before unnormalized
    // coordinate division. When DA=1 on a non-array T#, GCN still places a slice VGPR before LOD.
    const u32 coord_base = addr_reg;
    switch (view_type) {
    case AmdGpu::ImageType::Color1D: // x[, slice if da=1]
        addr_reg += inst_info.is_array ? 2 : 1;
        break;
    case AmdGpu::ImageType::Color1DArray: // x, slice
        addr_reg += 2;
        break;
    case AmdGpu::ImageType::Color2D:     // x, y[, slice if da=1]
    case AmdGpu::ImageType::Color2DMsaa: // x, y[, slice if da=1]
        addr_reg += inst_info.is_array ? 3 : 2;
        break;
    case AmdGpu::ImageType::Color2DArray:     // x, y, slice
    case AmdGpu::ImageType::Color2DMsaaArray: // x, y, slice
    case AmdGpu::ImageType::Cube:             // x, y, face
    case AmdGpu::ImageType::Color3D:          // x, y, z
        addr_reg += 3;
        break;
    default:
        UNREACHABLE();
    }

    ASSERT(!inst_info.has_lod || !inst_info.has_lod_clamp);
    const bool explicit_lod = inst_info.has_lod || inst_info.force_level0;
    const IR::F32 lod = inst_info.has_lod        ? get_addr_reg(addr_reg++)
                        : inst_info.force_level0 ? ir.Imm32(0.0f)
                                                 : IR::F32{};
    const IR::F32 lod_clamp = inst_info.has_lod_clamp ? get_addr_reg(addr_reg++) : IR::F32{};

    const bool is_msaa = view_type == AmdGpu::ImageType::Color2DMsaa ||
                         view_type == AmdGpu::ImageType::Color2DMsaaArray;
    const bool unnormalized = sampler.force_unnormalized || inst_info.is_unnormalized;
    const bool needs_dimentions = (!is_msaa && unnormalized) || (is_msaa && !unnormalized);
    IR::U32 dim_lod = ir.Imm32(0u);
    if (!is_msaa && unnormalized && inst_info.has_lod) {
        if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
            scope->RecordSharpWord(sampler_res.sharp_fetch, 2, 0x0c000000u);
            if (sampler.mip_filter.Value() != AmdGpu::MipFilter::None) {
                scope->RecordSharpWord(sampler_res.sharp_fetch, 1, 0x00ffffffu);
            }
        }
    }
    if (!is_msaa && unnormalized && inst_info.has_lod &&
        sampler.mip_filter.Value() != AmdGpu::MipFilter::None) {
        const auto base_dims =
            ir.ImageQueryDimension(handle, ir.Imm32(0u), ir.Imm1(true), inst_info);
        const auto num_levels = IR::U32{ir.CompositeExtract(base_dims, 3)};
        const auto max_level =
            IR::U32{ir.ISub(ir.IMax(num_levels, ir.Imm32(1u), false), ir.Imm32(1u))};
        const float min_lod = std::max(0.0f, sampler.MinLod());
        const float max_lod = std::clamp(sampler.MaxLod(), min_lod, 31.0f);
        const auto clamped_f =
            IR::F32{ir.FPMin(IR::F32{ir.FPMax(lod, ir.Imm32(min_lod))}, ir.Imm32(max_lod))};
        const auto rounded_f =
            sampler.mip_filter.Value() == AmdGpu::MipFilter::Point
                ? IR::F32{ir.FPFloor(IR::F32{ir.FPAdd(clamped_f, ir.Imm32(0.5f))})}
                : IR::F32{ir.FPFloor(clamped_f)};
        dim_lod = ir.IMin(IR::U32{ir.ConvertFToU(32, rounded_f)}, max_level, false);
    }
    const auto dimensions =
        needs_dimentions ? ir.ImageQueryDimension(handle, dim_lod, ir.Imm1(false), inst_info)
                         : IR::Value{};
    const auto get_coord = [&](u32 coord_idx, u32 dim_idx) -> IR::Value {
        const auto coord = get_addr_reg(coord_idx);
        if (is_msaa) {
            // For MSAA images preserve the unnormalized coord or manually unnormalize it
            if (unnormalized) {
                return ir.ConvertFToU(32, coord);
            } else {
                const auto dim =
                    ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
                return ir.ConvertFToU(32, ir.FPMul(coord, dim));
            }
        }
        if (unnormalized) {
            // Normalize the coordinate for sampling, dividing by its corresponding dimension.
            const auto dim =
                ir.ConvertUToF(32, 32, IR::U32{ir.CompositeExtract(dimensions, dim_idx)});
            return ir.FPDiv(coord, dim);
        }
        return coord;
    };

    // Now we can load body components as noted in Table 8.9 Image Opcodes with Sampler
    const IR::Value coords = [&] -> IR::Value {
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x
            return get_coord(coord_base, 0);
        case AmdGpu::ImageType::Color1DArray: // x, slice
            return ir.CompositeConstruct(get_coord(coord_base, 0), get_addr_reg(coord_base + 1));
        case AmdGpu::ImageType::Color2D:     // x, y
        case AmdGpu::ImageType::Color2DMsaa: // x, y
            return ir.CompositeConstruct(get_coord(coord_base, 0), get_coord(coord_base + 1, 1));
        case AmdGpu::ImageType::Color2DArray: // x, y, slice
            return ir.CompositeConstruct(get_coord(coord_base, 0), get_coord(coord_base + 1, 1),
                                         get_addr_reg(coord_base + 2));
        case AmdGpu::ImageType::Color2DMsaaArray: // x, y, slice
            return ir.CompositeConstruct(get_coord(coord_base, 0), get_coord(coord_base + 1, 1),
                                         ir.ConvertFToU(32, get_addr_reg(coord_base + 2)));
        case AmdGpu::ImageType::Cube:    // x, y, face
        case AmdGpu::ImageType::Color3D: // x, y, z
            return ir.CompositeConstruct(get_coord(coord_base, 0), get_coord(coord_base + 1, 1),
                                         get_coord(coord_base + 2, 2));
        default:
            UNREACHABLE();
        }
    }();
]=] "${_resource_patching}")

armgt_shader_memory_replace("_adapt_${_resource_patching}" [=[
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x, [lod]
            return {body->Arg(0), body->Arg(1)};
        case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
        case AmdGpu::ImageType::Color2D:      // x, y, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(2)};
        case AmdGpu::ImageType::Color2DMsaa: // x, y. (sample is passed on different argument)
        {
            auto skip_lod = false;
            if (inst_info.has_lod) {
                const auto mipid = body->Arg(2);
                if (mipid.IsImmediate() && mipid.U32() == 0) {
                    // if image_x_mip refers to a MSAA image, and mipid is 0, it is safe to be
                    // skipped and fragid is taken from the next arg
                    LOG_WARNING(Render_Recompiler, "Encountered a _mip instruction with MSAA "
                                                   "image, and mipid is 0, skipping LoD");
                    inst_info.has_lod.Assign(false);
                    skip_lod = true;
                } else {
                    UNREACHABLE_MSG(
                        "Encountered a _mip instruction with MSAA image, and mipid is non-zero");
                }
            }
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(skip_lod ? 3 : 2)};
        }
]=] [=[
        switch (view_type) {
        case AmdGpu::ImageType::Color1D: // x[, slice if da=1], [lod]
            return {body->Arg(0), body->Arg(inst_info.is_array ? 2 : 1)};
        case AmdGpu::ImageType::Color1DArray: // x, slice, [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)), body->Arg(2)};
        case AmdGpu::ImageType::Color2D: // x, y[, slice if da=1], [lod]
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)),
                    body->Arg(inst_info.is_array ? 3 : 2)};
        case AmdGpu::ImageType::Color2DMsaa: // x, y[, slice if da=1]. (sample on next arg)
        {
            const u32 extra_arg = inst_info.is_array ? 3 : 2;
            auto skip_lod = false;
            if (inst_info.has_lod) {
                const auto mipid = body->Arg(extra_arg);
                if (mipid.IsImmediate() && mipid.U32() == 0) {
                    // if image_x_mip refers to a MSAA image, and mipid is 0, it is safe to be
                    // skipped and fragid is taken from the next arg
                    LOG_WARNING(Render_Recompiler, "Encountered a _mip instruction with MSAA "
                                                   "image, and mipid is 0, skipping LoD");
                    inst_info.has_lod.Assign(false);
                    skip_lod = true;
                } else {
                    UNREACHABLE_MSG(
                        "Encountered a _mip instruction with MSAA image, and mipid is non-zero");
                }
            }
            return {ir.CompositeConstruct(body->Arg(0), body->Arg(1)),
                    body->Arg(skip_lod ? extra_arg + 1 : extra_arg)};
        }
]=] "${_resource_patching}")

armgt_shader_memory_replace("_adapt_${_shader_info_collection}" [=[
#include "core/emulator_settings.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
#include "video_core/buffer_cache/buffer_cache.h"
]=] [=[
#include <algorithm>
#include "common/logging/log.h"
#include "core/emulator_settings.h"
#include "shader_recompiler/ir/microinstruction.h"
#include "shader_recompiler/ir/program.h"
#include "shader_recompiler/profile.h"
]=] "${_shader_info_collection}")

armgt_shader_memory_replace("_adapt_${_read_capture}" [=[
#include "common/types.h"
]=] [=[
#include "common/types.h"
#include "gcn_compile_memory.hpp"
]=] "${_read_capture}")

armgt_shader_memory_replace("_adapt_${_read_capture}" [=[
inline void CopyGuest(void* dest, const void* source, size_t size) {
]=] [=[
inline void CopyGuest(void* dest, const void* source, size_t size) {
    if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
        scope->Copy(reinterpret_cast<VAddr>(source), {static_cast<std::byte*>(dest), size});
        return;
    }
]=] "${_read_capture}")

armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
#include "common/read_capture.h"
]=] [=[
#include "common/read_capture.h"
#include "common/recoverable.h"
]=] "${_shader_info}")

# Inline descriptors refer to the host register snapshot. Pointers in that snapshot
# name guest addresses and go through CopyGuest.
armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
        const u32* base = user_data.data();
        if (ptr_index != IR::NumScalarRegs) {
            std::memcpy(&base, &user_data[ptr_index], sizeof(base));
            base = reinterpret_cast<const u32*>(VAddr(base) & 0xFFFFFFFFFFFFULL);
        }
        // PERF-063: on the recorder, guest bytes captured at decode are read from the capture.
        Common::CopyGuest(&data, base + dword_offset, sizeof(T));
]=] [=[
        const auto bytes = std::as_bytes(user_data);
        const auto offset = std::size_t{dword_offset} * sizeof(u32);
        const auto copy_registers = [&](void* dst, std::size_t start, std::size_t size) {
            if (start > bytes.size() || size > bytes.size() - start) {
                if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
                    scope->RecordFailure(0);
                }
                return false;
            }
            std::memcpy(dst, bytes.data() + start, size);
            return true;
        };
        if (ptr_index == IR::NumScalarRegs) {
            return copy_registers(&data, offset, sizeof(T)) ? data : T{};
        }
        VAddr base;
        if (!copy_registers(&base, std::size_t{ptr_index} * sizeof(u32), sizeof(base))) {
            return T{};
        }
        base &= 0xFFFFFFFFFFFFULL;
        if (base == 0) {
            if (auto* scope = armgt::GcnCompileMemoryScope::Current()) {
                scope->RecordFailure(0);
                return T{};
            }
        }
        // PERF-063: on the recorder, guest bytes captured at decode are read from the capture.
        Common::CopyGuest(&data, reinterpret_cast<const void*>(base + offset), sizeof(T));
]=] "${_shader_info}")

armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
        ASSERT(user_data.size() <= NUM_USER_DATA_REGS);
]=] [=[
        const auto* compile_memory = armgt::GcnCompileMemoryScope::Current();
        if (compile_memory && srt_info.walker_func && user_data.size() != NUM_USER_DATA_REGS) {
            throw Common::RecoverableFailure{"invalid GCN shader walker user data"};
        }
        ASSERT(user_data.size() <= NUM_USER_DATA_REGS);
]=] "${_shader_info}")

armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
                                 flattened_ud_src.data(), preflight.Get());
]=] [=[
                                 flattened_ud_src.data(), preflight.Get());
            if (compile_memory && compile_memory->FailedAddress()) {
                throw Common::RecoverableFailure{"GCN shader walker could not read guest memory"};
            }
]=] "${_shader_info}")

armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
        VAddr tess_constants_addr = buf.base_address;
        Common::CopyGuest(&tess_constants,
                          reinterpret_cast<TessellationDataConstantBuffer*>(tess_constants_addr),
                          sizeof(tess_constants));
]=] [=[
        auto* compile_memory = armgt::GcnCompileMemoryScope::Current();
        if (compile_memory && compile_memory->FailedAddress()) {
            throw Common::RecoverableFailure{"GCN shader could not read a tessellation descriptor"};
        }
        VAddr tess_constants_addr = buf.base_address;
        Common::CopyGuest(&tess_constants,
                          reinterpret_cast<TessellationDataConstantBuffer*>(tess_constants_addr),
                          sizeof(tess_constants));
        if (compile_memory && compile_memory->FailedAddress()) {
            throw Common::RecoverableFailure{"GCN shader could not read tessellation constants"};
        }
        if (compile_memory) {
            const auto& c = tess_constants;
            if (!armgt::GcnCompileMemoryScope::ValidTessellationConstants(c)) {
                throw Common::RecoverableFailure{"invalid GCN tessellation constants"};
            }
            armgt::GcnCompileMemoryScope::TessellationWords words;
            static_assert(sizeof(words) == sizeof(c));
            std::memcpy(words.data(), &c, sizeof(words));
            if (!compile_memory->RecordTessellationConstants(words)) {
                throw Common::RecoverableFailure{"GCN tessellation constants changed during compilation"};
            }
        }
]=] "${_shader_info}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
const u32* GetFetchShaderCode(const Info& info, u32 sgpr_base) {
]=] [=[
const u32* GetFetchShaderCode(const Info& info, u32 sgpr_base) {
    if (armgt::GcnCompileMemoryScope::Current()) {
        throw Common::RecoverableFailure{"raw GCN fetch shader addresses require direct mapping"};
    }
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_shader_decode}" [=[
#include "shader_recompiler/frontend/instruction.h"
]=] [=[
#include "gcn_fetch_code.hpp"
#include "shader_recompiler/frontend/instruction.h"
]=] "${_shader_decode}")

armgt_shader_memory_replace("_adapt_${_shader_decode}" [=[
    GcnCodeSlice(const u32* ptr, const u32* end) : m_ptr(ptr), m_end(end) {}
    GcnCodeSlice(const GcnCodeSlice& other) = default;
    ~GcnCodeSlice() = default;

    u32 at(u32 id) const {
        return m_ptr[id];
    }

    u32 readu32() {
        return *(m_ptr++);
    }

    u64 readu64() {
        const u64 value = *(u64*)m_ptr;
        m_ptr += 2;
        return value;
    }

    bool atEnd() const {
        return m_ptr == m_end;
    }

private:
    const u32* m_ptr{};
    const u32* m_end{};
]=] [=[
    GcnCodeSlice(const u32* ptr, const u32* end)
        : m_ptr(ptr), m_end(end), m_check_main_bounds(armgt::GcnCompileMemoryScope::Current()) {}
    explicit GcnCodeSlice(armgt::GcnFetchCode& fetch) : m_fetch(&fetch) {}
    GcnCodeSlice(const GcnCodeSlice& other) = default;
    ~GcnCodeSlice() = default;

    u32 at(u32 id) const {
        if (m_fetch) {
            return m_fetch->Peek32(id);
        }
        CheckMainWords(std::size_t{id} + 1);
        return m_ptr[id];
    }

    u32 readu32() {
        if (m_fetch) {
            return m_fetch->Read32();
        }
        CheckMainWords(1);
        return *(m_ptr++);
    }

    u64 readu64() {
        if (m_fetch) {
            return m_fetch->Read64();
        }
        CheckMainWords(2);
        u64 value;
        std::memcpy(&value, m_ptr, sizeof(value));
        m_ptr += 2;
        return value;
    }

    bool atEnd() const {
        return !m_fetch && m_ptr == m_end;
    }

private:
    void CheckMainWords(std::size_t count) const {
        if (m_check_main_bounds &&
            (m_ptr == m_end || count > static_cast<std::size_t>(m_end - m_ptr))) {
            throw Common::RecoverableFailure{"truncated GCN shader instruction"};
        }
    }

    const u32* m_ptr{};
    const u32* m_end{};
    armgt::GcnFetchCode* m_fetch{};
    bool m_check_main_bounds{};
]=] "${_shader_decode}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
    const auto* code = GetFetchShaderCode(info, info.fetch_shader_sgpr_base);
    const u32* ptr = code;
    while (true) {
        const u32 word0 = *(ptr++);
]=] [=[
    std::optional<armgt::GcnFetchCode> fetch;
    const u32* code{};
    if (auto* memory = armgt::GcnCompileMemoryScope::Current()) {
        fetch.emplace(*memory, info.user_data, info.fetch_shader_sgpr_base);
    } else {
        code = GetFetchShaderCode(info, info.fetch_shader_sgpr_base);
    }
    const u32* ptr = code;
    const auto read_word = [&] { return fetch ? fetch->Read32() : *(ptr++); };
    while (true) {
        const u32 word0 = read_word();
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
        u32 base_sgpr{};
]=] [=[
        u32 base_sgpr{};
        bool initialized{};
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
            loads[sdst] = VsharpLoad{offset, sbase * 2};
]=] [=[
            if (fetch && sdst >= loads.size()) {
                throw Common::RecoverableFailure{"invalid GCN fetch shader scalar destination"};
            }
            loads[sdst] = VsharpLoad{offset, sbase * 2, true};
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
            const u32 word1 = *(ptr++);
            const u32 srsrc = ((word1 >> 16) & 0x1f) * 4;
]=] [=[
            const u32 word1 = read_word();
            const u32 srsrc = ((word1 >> 16) & 0x1f) * 4;
            if (fetch && (srsrc >= loads.size() || !loads[srsrc].initialized)) {
                throw Common::RecoverableFailure{"uninitialized GCN fetch shader scalar resource"};
            }
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
            attrib.sgpr_base = loads[srsrc].base_sgpr;
]=] [=[
            if (fetch && (std::size_t{attrib.dest_vgpr} + attrib.num_elements > IR::NumVectorRegs ||
                          out_fetch_data.attributes.size() > IR::NumParams)) {
                throw Common::RecoverableFailure{"invalid GCN fetch shader attribute registers"};
            }
            attrib.sgpr_base = loads[srsrc].base_sgpr;
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_fetch_shader}" [=[
    out_fetch_data.size = (ptr - code) * sizeof(u32);
]=] [=[
    out_fetch_data.size = fetch ? fetch->SizeBytes() : (ptr - code) * sizeof(u32);
]=] "${_fetch_shader}")

armgt_shader_memory_replace("_adapt_${_shader_translate}" [=[
        if (runtime_info.hw.cs.tgid_enable[0]) {
            ir.SetScalarReg(dst_sreg++,
                            (runtime_info.hw.cs.known_zero_workgroup_mask & 0x1)
                                ? ir.Imm32(0)
                                : ir.GetAttributeU32(IR::Attribute::WorkgroupId, 0));
        }
        if (runtime_info.hw.cs.tgid_enable[1]) {
            ir.SetScalarReg(dst_sreg++,
                            (runtime_info.hw.cs.known_zero_workgroup_mask & 0x2)
                                ? ir.Imm32(0)
                                : ir.GetAttributeU32(IR::Attribute::WorkgroupId, 1));
        }
        if (runtime_info.hw.cs.tgid_enable[2]) {
            ir.SetScalarReg(dst_sreg++,
                            (runtime_info.hw.cs.known_zero_workgroup_mask & 0x4)
                                ? ir.Imm32(0)
                                : ir.GetAttributeU32(IR::Attribute::WorkgroupId, 2));
        }
]=] [=[
        for (u32 axis = 0; axis < 3; ++axis) {
            if (!runtime_info.hw.cs.tgid_enable[axis]) continue;
            const auto* scope = armgt::GcnCompileMemoryScope::Current();
            const auto id = scope ? scope->WorkgroupId(axis) : std::nullopt;
            const auto workgroup = id ? ir.Imm32(*id)
                : (runtime_info.hw.cs.known_zero_workgroup_mask & (1u << axis))
                    ? ir.Imm32(0) : ir.GetAttributeU32(IR::Attribute::WorkgroupId, axis);
            ir.SetScalarReg(dst_sreg++, workgroup);
        }
]=] "${_shader_translate}")

armgt_shader_memory_replace("_adapt_${_shader_translate}" [=[
        const auto* code = GetFetchShaderCode(info, code_sgpr_base);
        GcnCodeSlice slice(code, code + std::numeric_limits<u32>::max());
]=] [=[
        std::optional<armgt::GcnFetchCode> fetch;
        const u32* code{};
        if (auto* memory = armgt::GcnCompileMemoryScope::Current()) {
            fetch.emplace(*memory, info.user_data, code_sgpr_base);
        } else {
            code = GetFetchShaderCode(info, code_sgpr_base);
        }
        GcnCodeSlice slice = fetch ? GcnCodeSlice(*fetch)
                                  : GcnCodeSlice(code, code + std::numeric_limits<u32>::max());
]=] "${_shader_translate}")

armgt_shader_memory_replace("_adapt_${_shader_translate}" [=[
            TranslateInstruction(sub_inst);
]=] [=[
            if (fetch && sub_inst.opcode == Opcode::S_SWAPPC_B64) {
                throw Common::RecoverableFailure{"nested GCN fetch shaders are unsupported"};
            }
            TranslateInstruction(sub_inst);
]=] "${_shader_translate}")

armgt_shader_memory_replace("_adapt_${_shader_translate}" [=[
        const auto* code = GetFetchShaderCode(info, code_sgpr_base);
        file.WriteRaw<u8>(code, fetch_data.size);
]=] [=[
        if (auto* memory = armgt::GcnCompileMemoryScope::Current()) {
            const armgt::GcnFetchCode fetch(*memory, info.user_data, code_sgpr_base);
            std::vector<u8> bytes(fetch_data.size);
            fetch.Copy(0, std::as_writable_bytes(std::span{bytes}));
            file.WriteRaw<u8>(bytes.data(), bytes.size());
        } else {
            const auto* code = GetFetchShaderCode(info, code_sgpr_base);
            file.WriteRaw<u8>(code, fetch_data.size);
        }
]=] "${_shader_translate}")

# The copy shader's EXP sources address the entire eight-bit vector register file.
armgt_shader_memory_replace("_adapt_${_copy_shader}" [=[
    ASSERT_MSG(code[0] == token_mov_vcchi, "First instruction is not s_mov_b32 vcc_hi, #imm");

    std::array<s32, 64> offsets{};
]=] [=[
    ASSERT_MSG(code.size() >= 2 && code.front() == token_mov_vcchi,
               "Invalid or truncated copy shader prologue");

    std::array<s32, 256> offsets{};
]=] "${_copy_shader}")

armgt_shader_memory_replace("_adapt_${_copy_shader}" [=[
            sources[inst.dst[0].code] =
                (inst.src[0].code - Gcn::OperandFieldRange::SignedConstIntPosMin + 1)
                << (inst.src[1].code - Gcn::OperandFieldRange::SignedConstIntPosMin + 1);
]=] [=[
            const u32 value = inst.src[0].code - Gcn::OperandFieldRange::SignedConstIntPosMin + 1;
            const u32 shift = inst.src[1].code - Gcn::OperandFieldRange::SignedConstIntPosMin + 1;
            sources[inst.dst[0].code] = value << (shift & 31u);
]=] "${_copy_shader}")

armgt_shader_memory_replace("_adapt_${_copy_shader}" [=[
            sources[inst.dst[0].code] += inst.control.sopk.simm;
]=] [=[
            auto& source = sources[inst.dst[0].code];
            source = static_cast<u32>(source) + static_cast<u32>(inst.control.sopk.simm);
]=] "${_copy_shader}")

armgt_shader_memory_replace("_adapt_${_copy_shader}" [=[
            sources[inst.dst[0].code] = ((1 << src0) - 1) << src1;
]=] [=[
            sources[inst.dst[0].code] = ((1u << (src0 & 31u)) - 1u) << (src1 & 31u);
]=] "${_copy_shader}")

armgt_shader_memory_replace("_adapt_${_copy_shader}" [=[
                offsets[inst.src[1].code] += sources[index];
]=] [=[
                offsets[inst.src[1].code] =
                    inst.control.mubuf.offset + static_cast<u32>(sources[index]);
]=] "${_copy_shader}")

armgt_shader_memory_replace("_adapt_${_ring_access}" [=[
                const auto output_size = gs_info.output_vertices * dwords_per_vertex * sizeof(u32);
]=] [=[
                const auto output_size = u64{gs_info.output_vertices} * dwords_per_vertex * sizeof(u32);
                ASSERT_MSG(comp_ofs && output_size, "Invalid GS copy shader ring stride");
]=] "${_ring_access}")

armgt_shader_memory_replace("_adapt_${_recompiler}" [=[
#include "shader_recompiler/frontend/control_flow_graph.h"
]=] [=[
#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shadgt_fragment_quad.hpp"
]=] "${_recompiler}")
armgt_shader_memory_replace("_adapt_${_recompiler}" [=[
    translator.EmitPrologue(program.blocks.front());
]=] [=[
    if (program.info.hw_stage == HwStage::Fragment) {
        armgt::LowerFragmentQuadBranches(cfg);
    }
    translator.EmitPrologue(program.blocks.front());
]=] "${_recompiler}")

# Demote to helper invocation became core in SPIR-V 1.6.
armgt_shader_memory_replace("_adapt_${_spirv_emit}" [=[
        if (info.has_discard) {
            ctx.AddCapability(spv::Capability::DemoteToHelperInvocation);
        }
]=] [=[
        if (info.has_discard) {
            if (ctx.profile.supported_spirv < 0x00010600) {
                ctx.AddExtension("SPV_EXT_demote_to_helper_invocation");
            }
            ctx.AddCapability(spv::Capability::DemoteToHelperInvocation);
        }
]=] "${_spirv_emit}")

# GT7 stores the number of a reflection cube at each corner of a triangle and reads the corners one
# by one, while other components of the same attribute are blended. An input has one interpolation
# mode, so the numbers were blended too and the pixels between two corners showed every cube in
# between. Give such attributes a second, flat input 40 locations higher for the first corner; the
# Metal source step adds the matching vertex output. Metal has no dependable way to read the other
# two corners (vertex_value returns garbage on M3 with macOS 27), so their difference stays zero.
armgt_shader_memory_replace("_adapt_${_shader_info}" [=[
    std::array<Interpolation, IR::NumParams> fs_interpolation{};
]=] [=[
    std::array<Interpolation, IR::NumParams> fs_interpolation{};
    u32 first_corner_params{}; // Attributes that are blended and also read at their corners.
]=] "${_shader_info}")
armgt_shader_memory_replace("_adapt_${_interpolation}" [=[
    if (profile.supports_amd_shader_explicit_vertex_parameter ||
        profile.supports_fragment_shader_barycentric) {
]=] [=[
    if (((info.first_corner_params >> attr_index) & 1u) && !attr.is_flat) {
        if (src_select != 2) {
            SetDst(inst.dst[0], ir.Imm32(0.0f));
        } else if (attr.IsDefault()) {
            SetDst(inst.dst[0], ir.Imm32(DefaultValTable[attr.default_value][inst.control.vintrp.chan]));
        } else {
            SetDst(inst.dst[0], ir.GetAttribute(attrib, inst.control.vintrp.chan, 1));
        }
        return;
    }
    if (profile.supports_amd_shader_explicit_vertex_parameter ||
        profile.supports_fragment_shader_barycentric) {
]=] "${_interpolation}")
armgt_shader_memory_replace("_adapt_${_attribute_emit}" [=[
        const Id value = [&] {
            if (param.is_array) {
]=] [=[
        const Id value = [&] {
            if (index == 1 && ctx.hw_stage == HwStage::Fragment &&
                ((ctx.info.first_corner_params >> param_index) & 1u)) {
                return ctx.OpLoad(param.component_type,
                                  ctx.OpAccessChain(param.pointer_type, param.id_array[1], ctx.ConstU32(comp)));
            }
            if (param.is_array) {
]=] "${_attribute_emit}")
armgt_shader_memory_replace("_adapt_${_emit_context}" [=[
                                               false, false, primary == Qualifier::PerVertex);
]=] [=[
                                               false, false, primary == Qualifier::PerVertex);
            if ((info.first_corner_params >> i) & 1u) {
                const Id first = Name(DefineInput(F32[4], input.param_index + 40),
                                      fmt::format("fs_first_attr{}", i));
                Decorate(first, spv::Decoration::Flat);
                input_params[i].id_array[1] = first;
            }
]=] "${_emit_context}")

foreach(_source IN LISTS _shader_memory_sources)
    file(CONFIGURE OUTPUT "${ARMGT_PATCHED_SHADER}/${_source}"
        CONTENT "${_adapt_${_source}}" @ONLY)
endforeach()

# Existing compiler dependency files can still point to the donor decode.h.
set_property(SOURCE
    "${ARMGT_PATCHED_SHADER}/${_copy_shader}"
    "${SHADGT}/src/shader_recompiler/frontend/decode.cpp"
    "${SHADGT}/src/shader_recompiler/frontend/format.cpp"
    "${ARMGT_PATCHED_SHADER}/${_recompiler}"
    "${SHADGT}/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp"
    APPEND PROPERTY OBJECT_DEPENDS "${ARMGT_PATCHED_SHADER}/${_shader_decode}")
