// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "armgt/metal_graphics_pm4.hpp"
#include "shader_recompiler/runtime_info.h"
#include "video_core/amdgpu/regs_depth.h"
#include "video_core/amdgpu/regs_primitive.h"

#include <bit>
#include <string>

namespace armgt {

// Follows shadGT's BuildRuntimeInfo and the color target pass of RefreshGraphicsKey.
inline bool BuildMetalFragmentRuntime(const MetalGraphicsState& state, Shader::RuntimeInfo& runtime,
                                      std::string& error, bool raster_fetch = false) {
    const auto& context = state.shaders;
    Shader::HwFragmentRuntimeInfo fragment{};
    if (context.num_interp > fragment.inputs.size()) {
        error = "Fragment interpolator count exceeds the PS input table";
        return false;
    }

    fragment.en_flags = std::bit_cast<AmdGpu::PsInput>(context.ps_input_ena);
    fragment.addr_flags = std::bit_cast<AmdGpu::PsInput>(context.ps_input_addr);
    fragment.num_inputs = context.num_interp;
    fragment.front_face_all_bits =
        std::bit_cast<AmdGpu::BarycentricControl>(context.barycentric_control).front_face_all_bits;
    if (fragment.addr_flags.sample_coverage_ena && fragment.en_flags.sample_coverage_ena) {
        fragment.num_samples = std::bit_cast<AmdGpu::AaConfig>(context.aa_config).NumSamples();
    }
    for (u32 i = 0; i < fragment.num_inputs; ++i) {
        const auto input = std::bit_cast<AmdGpu::PsInputControl>(context.ps_inputs[i]);
        fragment.inputs[i] = {
            .param_index = u8(input.input_offset),
            .is_default = bool(input.use_default),
            .is_flat = bool(input.flat_shade),
            .default_value = u8(input.default_value),
        };
    }

    using Export = AmdGpu::ShaderExportFormat;
    fragment.z_export_format = static_cast<Export>(context.z_export_format);
    if (fragment.z_export_format > Export::ABGR_32) {
        error = "Invalid fragment depth export format";
        return false;
    }
    const auto depth = std::bit_cast<AmdGpu::DepthShaderControl>(context.depth_shader_control);
    const u8 stencil_export = depth.stencil_op_val_export_enable | depth.stencil_test_val_export_enable;
    fragment.mrtz_mask = depth.z_export_enable | (stencil_export << 1) |
                         (depth.mask_export_enable << 2) | (depth.coverage_to_mask_enable << 3);

    using Factor = AmdGpu::BlendControl::BlendFactor;
    using Func = AmdGpu::BlendControl::BlendFunc;
    const auto is_dual_source = [](Factor factor) {
        return factor >= Factor::Src1Color && factor <= Factor::InvSrc1Alpha;
    };

    using ColorMode = AmdGpu::ColorControl::OperationMode;
    const auto color_mode = std::bit_cast<AmdGpu::ColorControl>(context.color_control).mode;
    if (color_mode != ColorMode::Normal && color_mode != ColorMode::Disable) {
        error = "Unsupported fragment color operation mode";
        return false;
    }

    const AmdGpu::ColorBufferMask target_mask{state.color_target_mask};
    const AmdGpu::ColorExportFormat color_export{state.color_export};
    for (u32 i = 0; i < fragment.color_buffers.size() && color_mode != ColorMode::Disable; ++i) {
        const AmdGpu::ColorBuffer target{
            .base_address = context.color_base[i],
            .info = {.raw = context.color_info[i]},
        };
        if (!target || !target_mask.GetMask(i)) {
            continue;
        }

        auto& color = fragment.color_buffers[i];
        color.export_format = color_export.GetFormat(i);
        const auto target_format = static_cast<AmdGpu::DataFormat>(target.info.format);
        const auto components = AmdGpu::NumComponents(target_format);
        if (components == 0 || color.export_format > Export::ABGR_32) {
            error = "Invalid fragment color format for target " + std::to_string(i);
            return false;
        }
        if (i != 0 && fragment.dual_source_blending && color.export_format != Export::Zero) {
            error = "Fragment dual-source blending requires a single color target";
            return false;
        }
        color.data_format = target.GetDataFmt();
        color.num_format = target.GetNumberFmt();
        color.num_conversion = target.GetNumberConversion();
        color.swizzle = target.Swizzle();
        const bool native_bgra = target_format == AmdGpu::DataFormat::Format8_8_8_8 &&
            (color.num_format == AmdGpu::NumberFormat::Unorm || color.num_format == AmdGpu::NumberFormat::Srgb);
        const bool native_bgr10 = target_format == AmdGpu::DataFormat::Format2_10_10_10 &&
                                  color.num_format == AmdGpu::NumberFormat::Unorm;
        if ((native_bgra || native_bgr10) && target.info.comp_swap == AmdGpu::ColorBuffer::SwapMode::Alternate) {
            // Metal's BGR attachment stores logical RGBA output in BGRA byte order.
            color.swizzle = AmdGpu::IdentityMapping;
        }

        const auto blend = std::bit_cast<AmdGpu::BlendControl>(context.blend_control[i]);
        if (!blend.enable || target.info.blend_bypass || color.export_format == Export::Zero) {
            continue;
        }
        if ((blend.color_func == Func::Min || blend.color_func == Func::Max) &&
            blend.color_src_factor == Factor::SrcColor && blend.color_dst_factor == Factor::DstColor) {
            error = "Fragment blend self-scaling requires a matching attachment pipeline";
            return false;
        }
        const bool dual_source = is_dual_source(blend.color_src_factor) || is_dual_source(blend.color_dst_factor) ||
            (blend.separate_alpha_blend &&
             (is_dual_source(blend.alpha_src_factor) || is_dual_source(blend.alpha_dst_factor)));
        if (dual_source) {
            if (i != 0) {
                error = "Fragment dual-source blend factors require color target 0";
                return false;
            }
            fragment.dual_source_blending = true;
        }
        const auto reads_alpha = [](Factor factor) {
            return (factor >= Factor::SrcAlpha && factor <= Factor::OneMinusDstAlpha) ||
                   factor == Factor::SrcAlphaSaturate || factor == Factor::Src1Alpha ||
                   factor == Factor::InvSrc1Alpha;
        };
        const auto is_source_only = [](Factor factor) {
            return factor == Factor::Zero || factor == Factor::One ||
                   factor == Factor::SrcColor || factor == Factor::OneMinusSrcColor ||
                   factor == Factor::SrcAlpha || factor == Factor::OneMinusSrcAlpha;
        };
        const bool separate_alpha = blend.separate_alpha_blend;
        const Factor eff_alpha_src = separate_alpha ? blend.alpha_src_factor : blend.color_src_factor;
        const Factor eff_alpha_dst = separate_alpha ? blend.alpha_dst_factor : blend.color_dst_factor;
        const Func eff_alpha_func = separate_alpha ? blend.alpha_func : blend.color_func;
        const bool lane_dependent =
            blend.color_src_factor != eff_alpha_src || blend.color_dst_factor != eff_alpha_dst ||
            blend.color_func != eff_alpha_func || reads_alpha(blend.color_src_factor) ||
            reads_alpha(blend.color_dst_factor);
        if (components == 4 && color.swizzle.a != AmdGpu::CompSwizzle::Alpha && lane_dependent) {
            const bool swizzled_alpha =
                i == 0 && !dual_source && separate_alpha &&
                blend.color_func == Func::Add && blend.color_src_factor == Factor::SrcAlpha &&
                blend.color_dst_factor == Factor::OneMinusSrcAlpha &&
                blend.alpha_func == Func::Add && blend.alpha_src_factor == Factor::Zero &&
                blend.alpha_dst_factor == Factor::OneMinusSrcAlpha;
            const bool linear_func =
                blend.color_func == Func::Add || blend.color_func == Func::Subtract ||
                blend.color_func == Func::ReverseSubtract;
            const bool swizzled_factors =
                i == 0 && !dual_source && !swizzled_alpha && linear_func && blend.color_func == eff_alpha_func &&
                is_source_only(blend.color_src_factor) && is_source_only(blend.color_dst_factor) &&
                is_source_only(eff_alpha_src) && is_source_only(eff_alpha_dst);
            if (raster_fetch && i == 0 && color.num_format == AmdGpu::NumberFormat::Unorm &&
                NeedsReversedAlphaFetch(context.color_info[i], context.blend_control[i])) {
                // Export the regular swizzled color. The raster pipeline reads
                // the corresponding destination lane before writing it.
                continue;
            }
            if (swizzled_alpha) {
                color.blend_swizzled_alpha = 1;
                fragment.dual_source_blending = true;
            } else if (swizzled_factors) {
                color.blend_swizzled_factors = 1;
                color.swizzled_color_src = blend.color_src_factor;
                color.swizzled_color_dst = blend.color_dst_factor;
                color.swizzled_alpha_src = eff_alpha_src;
                color.swizzled_alpha_dst = eff_alpha_dst;
                fragment.dual_source_blending = true;
            } else {
                error = "Fragment blend with remapped alpha requires a matching attachment pipeline";
                return false;
            }
        }
    }

    runtime.hw.fs = fragment;
    error.clear();
    return true;
}

} // namespace armgt
