#pragma once

#import <Metal/Metal.h>

#include <array>
#include <compare>
#include <cstdint>
#include <optional>
#include <string>

namespace armgt {

struct MetalColorPipelineState {
    std::uint32_t blend = 0;
    std::uint32_t info = 0;
    std::uint32_t write_mask = 0xf;

    auto operator<=>(const MetalColorPipelineState&) const = default;
};

namespace metal_color_blend {

struct Equation {
    MTLBlendFactor source;
    MTLBlendFactor destination;
    MTLBlendOperation operation;
};

inline std::optional<Equation> DecodeEquation(std::uint32_t control, std::string& error) {
    // Indexed by Liverpool BlendControl encodings from video_core/amdgpu/regs_color.h.
    constexpr std::array factors{
        MTLBlendFactorZero,
        MTLBlendFactorOne,
        MTLBlendFactorSourceColor,
        MTLBlendFactorOneMinusSourceColor,
        MTLBlendFactorSourceAlpha,
        MTLBlendFactorOneMinusSourceAlpha,
        MTLBlendFactorDestinationAlpha,
        MTLBlendFactorOneMinusDestinationAlpha,
        MTLBlendFactorDestinationColor,
        MTLBlendFactorOneMinusDestinationColor,
        MTLBlendFactorSourceAlphaSaturated,
    };
    constexpr std::array operations{
        MTLBlendOperationAdd,
        MTLBlendOperationSubtract,
        MTLBlendOperationMin,
        MTLBlendOperationMax,
        MTLBlendOperationReverseSubtract,
    };

    const auto source = control & 0x1fu;
    const auto operation = (control >> 5) & 0x7u;
    const auto destination = (control >> 8) & 0x1fu;
    const auto decode_factor = [&](std::uint32_t factor) -> std::optional<MTLBlendFactor> {
        if (factor < factors.size()) return factors[factor];
        if (factor == 19) return MTLBlendFactorBlendAlpha;
        if (factor == 20) return MTLBlendFactorOneMinusBlendAlpha;
        return std::nullopt;
    };
    const auto src_factor = decode_factor(source);
    const auto dst_factor = decode_factor(destination);
    if (!src_factor || !dst_factor) {
        error = "Unsupported guest color blend factors " + std::to_string(source) + " and " +
                std::to_string(destination);
        return std::nullopt;
    }
    if (operation >= operations.size()) {
        error = "Unsupported guest color blend operation " + std::to_string(operation);
        return std::nullopt;
    }

    const auto op = operations[operation];
    if ((op == MTLBlendOperationMin || op == MTLBlendOperationMax) &&
        (*src_factor != MTLBlendFactorOne || *dst_factor != MTLBlendFactorOne)) {
        // Liverpool can scale inputs to min/max. Metal min/max ignores the factors.
        error = "Scaled guest color min/max blending is unsupported";
        return std::nullopt;
    }
    return Equation{*src_factor, *dst_factor, op};
}

} // namespace metal_color_blend

[[nodiscard]] inline bool SetMetalColorBlend(MTLRenderPipelineColorAttachmentDescriptor* attachment,
                                             std::uint32_t blend, std::uint32_t info,
                                             std::uint32_t write_mask, std::string& error) {
    constexpr std::uint32_t kSeparateAlphaBlend = 1u << 29;
    constexpr std::uint32_t kBlendEnable = 1u << 30;
    constexpr std::uint32_t kReservedBlendBits = 0x7u << 13;
    constexpr std::uint32_t kBlendClamp = 1u << 15;
    constexpr std::uint32_t kBlendBypass = 1u << 16;
    constexpr std::array channels{
        MTLColorWriteMaskRed, MTLColorWriteMaskGreen, MTLColorWriteMaskBlue, MTLColorWriteMaskAlpha,
    };

    if (write_mask > 0xfu) {
        error = "Guest color write mask exceeds one attachment";
        return false;
    }

    MTLColorWriteMask metal_write_mask = MTLColorWriteMaskNone;
    for (std::uint32_t channel = 0; channel < channels.size(); ++channel) {
        if ((write_mask & (1u << channel)) != 0) {
            metal_write_mask |= channels[channel];
        }
    }

    const bool enabled = write_mask != 0 && (blend & kBlendEnable) != 0 && (info & kBlendBypass) == 0;
    if (enabled) {
        // Fixed-point Metal render targets clamp blend outputs natively (matching CB_COLOR_INFO.BLEND_CLAMP).
        (void)kBlendClamp;
        if ((blend & kReservedBlendBits) != 0) {
            error = "Unsupported guest color blend reserved bits";
            return false;
        }
        const auto rgb = metal_color_blend::DecodeEquation(blend, error);
        if (!rgb) {
            return false;
        }
        const auto alpha = (blend & kSeparateAlphaBlend) != 0
                               ? metal_color_blend::DecodeEquation(blend >> 16, error)
                               : rgb;
        if (!alpha) {
            return false;
        }

        const auto cb_fmt = (info >> 2) & 0x1fu;
        const auto comp_swap = (info >> 11) & 0x3u;
        const bool four_comp = cb_fmt == 9 || cb_fmt == 10 || cb_fmt == 12 || cb_fmt == 14;
        const bool moves_alpha = four_comp && (comp_swap == 2 || comp_swap == 3);
        const auto raw_src_c = blend & 0x1fu;
        const auto raw_op_c = (blend >> 5) & 0x7u;
        const auto raw_dst_c = (blend >> 8) & 0x1fu;
        const bool sep = (blend & kSeparateAlphaBlend) != 0;
        const auto raw_src_a = sep ? ((blend >> 16) & 0x1fu) : raw_src_c;
        const auto raw_op_a = sep ? ((blend >> 21) & 0x7u) : raw_op_c;
        const auto raw_dst_a = sep ? ((blend >> 24) & 0x1fu) : raw_dst_c;
        const auto reads_alpha = [](std::uint32_t f) {
            return (f >= 4 && f <= 7) || f == 10;
        };
        const auto is_source_only = [](std::uint32_t f) {
            return f <= 5;
        };
        const bool lane_dependent = moves_alpha &&
            (raw_src_c != raw_src_a || raw_dst_c != raw_dst_a || raw_op_c != raw_op_a ||
             reads_alpha(raw_src_c) || reads_alpha(raw_dst_c));
        const auto reads_constant_alpha = [](std::uint32_t factor) { return factor == 19 || factor == 20; };
        if (lane_dependent &&
            (reads_constant_alpha(raw_src_c) || reads_constant_alpha(raw_dst_c) ||
             reads_constant_alpha(raw_src_a) || reads_constant_alpha(raw_dst_a))) {
            error = "Swizzled guest color target requires lane-dependent constant-alpha blending";
            return false;
        }
        const bool swizzled_alpha = lane_dependent && sep &&
            raw_op_c == 0 && raw_src_c == 4 && raw_dst_c == 5 &&
            raw_op_a == 0 && raw_src_a == 0 && raw_dst_a == 5;
        const bool linear_op = raw_op_c == 0 || raw_op_c == 1 || raw_op_c == 4;
        const bool swizzled_factors = lane_dependent && !swizzled_alpha &&
            linear_op && raw_op_c == raw_op_a &&
            is_source_only(raw_src_c) && is_source_only(raw_dst_c) &&
            is_source_only(raw_src_a) && is_source_only(raw_dst_a);

        if (swizzled_alpha) {
            attachment.sourceRGBBlendFactor = MTLBlendFactorSource1Color;
            attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSource1Alpha;
            attachment.rgbBlendOperation = MTLBlendOperationAdd;
            attachment.sourceAlphaBlendFactor = MTLBlendFactorSource1Alpha;
            attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSource1Alpha;
            attachment.alphaBlendOperation = MTLBlendOperationAdd;
        } else if (swizzled_factors) {
            attachment.sourceRGBBlendFactor = MTLBlendFactorOne;
            attachment.destinationRGBBlendFactor = MTLBlendFactorOneMinusSource1Color;
            attachment.rgbBlendOperation = rgb->operation;
            attachment.sourceAlphaBlendFactor = MTLBlendFactorOne;
            attachment.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSource1Alpha;
            attachment.alphaBlendOperation = rgb->operation;
        } else {
            attachment.sourceRGBBlendFactor = rgb->source;
            attachment.destinationRGBBlendFactor = rgb->destination;
            attachment.rgbBlendOperation = rgb->operation;
            attachment.sourceAlphaBlendFactor = alpha->source;
            attachment.destinationAlphaBlendFactor = alpha->destination;
            attachment.alphaBlendOperation = alpha->operation;
        }
    }
    attachment.blendingEnabled = enabled;
    attachment.writeMask = metal_write_mask;
    return true;
}

} // namespace armgt
