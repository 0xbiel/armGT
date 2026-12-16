#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_depth.hpp"
#include "armgt/metal_shader_reduction.hpp"
#include "shader_recompiler/info.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <optional>

namespace armgt {
namespace metal_binding_detail {

inline std::optional<MetalGuestTextureFormat> ImageFormat(const AmdGpu::Image& image, bool depth) {
    using Data = AmdGpu::DataFormat;
    using Number = AmdGpu::NumberFormat;
    using Format = MetalGuestTextureFormat;
    struct Mapping {
        Data data;
        Number number;
        Format format;
        bool depth = false;
    };
    constexpr std::array formats{
        Mapping{Data::Format8, Number::Unorm, Format::R8Unorm},
        Mapping{Data::Format8, Number::Uint, Format::R8Uint},
        Mapping{Data::Format8_8, Number::Unorm, Format::Rg8Unorm},
        Mapping{Data::Format8_8_8_8, Number::Unorm, Format::Rgba8Unorm},
        Mapping{Data::Format8_8_8_8, Number::Srgb, Format::Rgba8Srgb},
        Mapping{Data::Format8_8_8_8, Number::Uint, Format::Rgba8Uint},
        Mapping{Data::Format2_10_10_10, Number::Unorm, Format::Rgb10a2Unorm},
        Mapping{Data::Format16, Number::Float, Format::R16Float},
        Mapping{Data::Format16, Number::Unorm, Format::R16Unorm},
        Mapping{Data::Format16, Number::Uint, Format::R16Uint},
        Mapping{Data::Format16_16, Number::Float, Format::Rg16Float},
        Mapping{Data::Format16_16_16_16, Number::Float, Format::Rgba16Float},
        Mapping{Data::Format16_16_16_16, Number::Unorm, Format::Rgba16Unorm},
        Mapping{Data::Format16_16_16_16, Number::Uint, Format::Rgba16Uint},
        Mapping{Data::Format10_11_11, Number::Float, Format::Rg11b10Float},
        Mapping{Data::Format32, Number::Float, Format::R32Float},
        Mapping{Data::Format32, Number::Uint, Format::R32Uint},
        Mapping{Data::Format32, Number::Sint, Format::R32Sint},
        Mapping{Data::Format32_32, Number::Uint, Format::Rg32Uint},
        Mapping{Data::Format32_32_32_32, Number::Float, Format::Rgba32Float},
        Mapping{Data::Format32_32_32_32, Number::Uint, Format::Rgba32Uint},
        Mapping{Data::FormatBc1, Number::Unorm, Format::Bc1Unorm},
        Mapping{Data::FormatBc1, Number::Srgb, Format::Bc1Srgb},
        Mapping{Data::FormatBc3, Number::Unorm, Format::Bc3Unorm},
        Mapping{Data::FormatBc3, Number::Srgb, Format::Bc3Srgb},
        Mapping{Data::FormatBc4, Number::Unorm, Format::Bc4Unorm},
        Mapping{Data::FormatBc5, Number::Unorm, Format::Bc5Unorm},
        Mapping{Data::FormatBc6, Number::Unorm, Format::Bc6hUfloat},
        Mapping{Data::FormatBc6, Number::Snorm, Format::Bc6hSfloat},
        Mapping{Data::FormatBc6, Number::Float, Format::Bc6hUfloat},
        Mapping{Data::FormatBc7, Number::Unorm, Format::Bc7Unorm},
        Mapping{Data::FormatBc7, Number::Srgb, Format::Bc7Srgb},
        Mapping{Data::Format16, Number::Unorm, Format::Depth16, true},
        Mapping{Data::Format32, Number::Float, Format::Depth32, true},
    };
    const auto data = image.GetDataFmt();
    const auto number = image.GetNumberFmt();
    const auto match = std::ranges::find_if(formats, [&](const Mapping& mapping) {
        return mapping.depth == depth && mapping.data == data && mapping.number == number;
    });
    return match != formats.end() ? std::optional{match->format} : std::nullopt;
}

inline std::optional<MetalGuestTextureType> ImageType(AmdGpu::ImageType type) {
    switch (type) {
    case AmdGpu::ImageType::Color1D:
    case AmdGpu::ImageType::Color2D:
        return MetalGuestTextureType::Texture2D;
    case AmdGpu::ImageType::Color1DArray:
    case AmdGpu::ImageType::Color2DArray:
    case AmdGpu::ImageType::Cube:
        return MetalGuestTextureType::Texture2DArray;
    case AmdGpu::ImageType::Color3D:
        return MetalGuestTextureType::Texture3D;
    case AmdGpu::ImageType::Color2DMsaa:
        return MetalGuestTextureType::Texture2DMultisample;
    default:
        return std::nullopt;
    }
}

} // namespace metal_binding_detail

inline bool HasEmulatedMetalClamp(std::uint32_t word0) noexcept {
    const auto is_emu = [](std::uint32_t mode) noexcept {
        return mode == 4u || mode == 5u || mode == 7u;
    };
    return is_emu(word0 & 7u) || is_emu((word0 >> 3) & 7u) || is_emu((word0 >> 6) & 7u);
}

struct MetalSamplerValidity {
    std::uint32_t offset;
    bool valid;
    bool depth_comparison;
    bool lowered_2d_addressing;
    bool unsupported = false;
    bool has_emulated_clamp = false;

    bool Matches(std::span<const u32> flat) const {
        std::array<u32, 4> words;
        if (offset > flat.size() || flat.size() - offset < words.size()) return false;
        std::ranges::copy(flat.subspan(offset, words.size()), words.begin());
        const auto raw = std::bit_cast<AmdGpu::Sampler>(words);
        if (unsupported) {
            const auto eff = std::bit_cast<std::array<u32, 4>>(Shader::EffectiveSampler(raw));
            return !DecodeMetalGuestSampler(eff, depth_comparison, lowered_2d_addressing).has_value();
        }
        if (raw.Valid() != valid) return false;
        // Invalid guest descriptors use the compiled default. A live descriptor must
        // still bind on Metal or the compiler needs to specialize away its dead uses.
        if (!valid) return true;
        if (HasEmulatedMetalClamp(words[0]) != has_emulated_clamp) return false;
        const auto decoded = DecodeMetalGuestSampler(words, depth_comparison, lowered_2d_addressing);
        return decoded && CanBindMetalGuestSamplerReduction(*decoded);
    }
};

struct MetalImageFloatFormatGuard {
    std::uint32_t word1_offset = 0;
    bool allow_null = false;

    bool Matches(std::span<const u32> flat) const noexcept {
        if (word1_offset >= flat.size()) return false;
        const std::uint32_t w1 = flat[word1_offset];
        if (allow_null && (MetalGuestTextureAddress(0, w1) >= kLiverpoolGpuAddressLimit ||
                           ((w1 >> 20) & 63u) == 0u)) return true;
        return DecodeMetalGuestFloatTextureFormat(w1).has_value();
    }
};

struct MetalImageUnsupported {
    std::uint32_t offset = 0;
    bool is_depth = false;
    bool is_array = false;
    bool allow_null = false;

    bool Matches(std::span<const u32> flat) const {
        std::array<u32, 8> words{};
        if (offset > flat.size() || flat.size() - offset < words.size()) return false;
        std::ranges::copy(flat.subspan(offset, words.size()), words.begin());
        const auto sharp = std::bit_cast<AmdGpu::Image>(words);
        const bool null_sharp = !IsAddressableMetalGuestTexture(sharp.Address()) ||
                                static_cast<std::uint32_t>(sharp.GetDataFmt()) == 0u || HasNonSquareCubeFaces(words);
        auto format = metal_binding_detail::ImageFormat(sharp, is_depth);
        auto type = metal_binding_detail::ImageType(sharp.GetViewType(is_array));
        if (allow_null && null_sharp) {
            if (!format) format = is_depth ? MetalGuestTextureFormat::Depth32 : MetalGuestTextureFormat::Rgba8Unorm;
            if (!type) type = is_array ? MetalGuestTextureType::Texture2DArray : MetalGuestTextureType::Texture2D;
        }
        if (!format || !type) return true;
        const bool supported = (allow_null && null_sharp) || (is_depth ?
            DecodeMetalGuestSampledDepth(words, *format, *type).has_value() :
            DecodeMetalGuestTexture(words, *format, *type).has_value());
        return !supported;
    }
};

struct MetalReductionSampler {
    std::uint32_t binding;
    MetalGuestSampler sampler;
};

inline void AppendMetalImageBindings(const Shader::Info& info, std::uint32_t first_binding,
                                     MetalVerifiedShaderStage& stage,
                                     std::vector<MetalSamplerValidity>& sampler_validity,
                                     std::vector<MetalReductionSampler>& reductions, bool allow_writable,
                                     std::vector<MetalImageUnsupported>* image_unsupported = nullptr,
                                     std::optional<std::uint32_t> table_image = std::nullopt) {
    using ImageFetch = Shader::SharpFetch<AmdGpu::Image>;
    using SamplerFetch = Shader::SharpFetch<AmdGpu::Sampler>;
    const auto flat_dwords = info.flattened_ud_buf.size();
    const bool allow_null = stage.bind_shadgt_aux_data;
    auto next_binding = first_binding;
    for (std::uint32_t index = 0; index < info.images.size(); ++index) {
        const auto& image = info.images[index];
        const auto binding = next_binding;
        next_binding += image.NumBindings(info);
        if (table_image == index) continue;
        const auto& fetch = image.sharp_fetch;
        const bool supported_post_op =
            image.post_op == Shader::SharpFetchPostOp::None ||
            image.post_op == Shader::SharpFetchPostOp::ConvertCubeTo2DArray;
        const bool supported_fetch =
            (fetch.summary == ImageFetch::Summary::SingleLoad ||
             fetch.summary == ImageFetch::Summary::MultiLoad) &&
            fetch.FitsIn(flat_dwords);
        if ((!allow_writable && image.is_written) || image.is_atomic || image.is_r128 ||
            image.mip_fallback_mode != Shader::MipStorageFallbackMode::None ||
            !supported_post_op || !supported_fetch) {
            std::fprintf(stderr,
                             "[armgt-metal] AppendMetalImageBindings skipped flags binding=%u "
                             "written=%d atomic=%d r128=%d mip_fb=%u post_op=%u summary=%u\n",
                             binding, image.is_written ? 1 : 0, image.is_atomic ? 1 : 0,
                             image.is_r128 ? 1 : 0,
                             static_cast<unsigned>(image.mip_fallback_mode),
                             static_cast<unsigned>(image.post_op),
                             static_cast<unsigned>(fetch.summary));
            continue;
        }

        const auto sharp = image.GetSharp(info);
        const auto words = std::bit_cast<std::array<std::uint32_t, 8>>(sharp);
        const bool null_sharp = !IsAddressableMetalGuestTexture(sharp.Address()) ||
                                static_cast<std::uint32_t>(sharp.GetDataFmt()) == 0u || HasNonSquareCubeFaces(words);
        auto format = metal_binding_detail::ImageFormat(sharp, image.is_depth);
        auto type = metal_binding_detail::ImageType(sharp.GetViewType(image.is_array));
        if (allow_null && null_sharp) {
            if (!format) {
                format = image.is_depth ? MetalGuestTextureFormat::Depth32
                                        : MetalGuestTextureFormat::Rgba8Unorm;
            }
            if (!type) {
                type = image.is_array ? MetalGuestTextureType::Texture2DArray
                                      : MetalGuestTextureType::Texture2D;
            }
        }
        if (!format || !type) {
            if (image_unsupported && fetch.summary == ImageFetch::Summary::SingleLoad) {
                image_unsupported->push_back({fetch.offsets[0], image.is_depth, image.is_array, allow_null});
            }
            std::fprintf(stderr,
                             "[armgt-metal] AppendMetalImageBindings skipped format/type binding=%u "
                             "data_fmt=%u num_fmt=%u view_type=%u depth=%d\n",
                             binding, static_cast<unsigned>(sharp.GetDataFmt()),
                             static_cast<unsigned>(sharp.GetNumberFmt()),
                             static_cast<unsigned>(sharp.GetViewType(image.is_array)),
                             image.is_depth ? 1 : 0);
            continue;
        }

        const bool supported = (allow_null && null_sharp) || (image.is_depth ?
            DecodeMetalGuestSampledDepth(words, *format, *type).has_value() :
            DecodeMetalGuestTexture(words, *format, *type).has_value());
        if (supported) {
            MetalVerifiedShaderImage entry{0, binding, fetch.offsets[0], *format, *type, index, allow_null,
                                           image.is_written,
                                           image.post_op == Shader::SharpFetchPostOp::ConvertCubeTo2DArray};
            if (fetch.summary == ImageFetch::Summary::MultiLoad) {
                MetalVerifiedShaderImage::MultiLoad ml{};
                ml.load_mask = fetch.load_mask;
                for (std::size_t w = 0; w < 8; ++w) {
                    ml.offsets[w] = static_cast<std::uint32_t>(fetch.offsets[w]);
                    ml.immediates[w] = fetch.immediates[w];
                }
                entry.multi_load = ml;
            }
            const bool has_word1 = !entry.multi_load || (entry.multi_load->load_mask & (1u << 1));
            const bool has_word3 = !entry.multi_load || (entry.multi_load->load_mask & (1u << 3));
            const bool srgb_used = index < info.image_srgb_used.size() && info.image_srgb_used[index];
            if (!image.is_written && !image.is_depth && !srgb_used && has_word1 && has_word3 &&
                DecodeMetalGuestFloatTextureFormat(words[1]).has_value()) {
                entry.dynamic_float_format = true;
            }
            stage.images.push_back(std::move(entry));
        } else {
            if (image_unsupported && fetch.summary == ImageFetch::Summary::SingleLoad) {
                image_unsupported->push_back({fetch.offsets[0], image.is_depth, image.is_array, allow_null});
            }
            std::fprintf(stderr,
                         "[armgt-metal] AppendMetalImageBindings decode failed binding=%u "
                         "data_fmt=%u num_fmt=%u tile_idx=%u w=%u h=%u d=%u words=[%#x %#x %#x %#x %#x %#x %#x %#x]\n",
                         binding, static_cast<unsigned>(sharp.GetDataFmt()),
                         static_cast<unsigned>(sharp.GetNumberFmt()),
                         (words[3] >> 20) & 0x1fu,
                         static_cast<unsigned>(sharp.width + 1),
                         static_cast<unsigned>(sharp.height + 1),
                         static_cast<unsigned>(sharp.depth + 1),
                         words[0], words[1], words[2], words[3],
                         words[4], words[5], words[6], words[7]);
        }
    }

    using SamplerSource = decltype(MetalVerifiedShaderSampler::source);
    for (const auto& sampler : info.samplers) {
        const auto binding = next_binding++;
        const auto& fetch = sampler.sharp_fetch;
        const bool inline_sampler = fetch.summary == SamplerFetch::Summary::MultiLoad &&
                                    fetch.load_mask == 0;
        if (sampler.post_op != Shader::SharpFetchPostOp::None ||
            (!inline_sampler && (fetch.summary != SamplerFetch::Summary::SingleLoad ||
                                 !fetch.FitsIn(flat_dwords)))) {
            std::fprintf(stderr, "[armgt-metal] Unsupported sampler source binding=%u "
                         "summary=%u load_mask=%#x post_op=%u\n", binding,
                         static_cast<unsigned>(fetch.summary), fetch.load_mask,
                         static_cast<unsigned>(sampler.post_op));
            continue;
        }

        const auto descriptor = sampler.GetSharp(info);
        const auto words = std::bit_cast<std::array<u32, 4>>(Shader::EffectiveSampler(descriptor));
        const auto mirror_border_axis = [&](unsigned shift) {
            const auto mode = (words[0] >> shift) & 7u;
            return mode == 5 || mode == 7;
        };
        // Mirroring coordinates before implicit derivatives could change the chosen mip.
        const bool mirror_uv = mirror_border_axis(0) || mirror_border_axis(3);
        const bool lowered_2d_addressing = (mirror_uv || mirror_border_axis(6)) &&
            MetalSamplerUsesOnly2DImages(stage.program.spirv, 0, binding, mirror_uv);
        if (const auto decoded = DecodeMetalGuestSampler(words, sampler.is_depth, lowered_2d_addressing);
            decoded && CanBindMetalGuestSamplerReduction(*decoded)) {
            if (!inline_sampler) {
                const bool emu_clamp = descriptor.Valid() && HasEmulatedMetalClamp(words[0]);
                sampler_validity.push_back({fetch.offsets[0], descriptor.Valid(), sampler.is_depth,
                                            lowered_2d_addressing, false, emu_clamp});
            }
            const auto source = inline_sampler || !descriptor.Valid() ? SamplerSource{words}
                : SamplerSource{std::uint32_t{fetch.offsets[0]}};
            stage.samplers.push_back({0, binding, source, sampler.is_depth, lowered_2d_addressing});
        } else if (decoded && !descriptor.force_unnormalized && !descriptor.force_degamma &&
                   info.hw_stage == Shader::HwStage::Fragment) {
            reductions.push_back({binding, *decoded});
        } else {
            if (!inline_sampler && !decoded) {
                sampler_validity.push_back({fetch.offsets[0], false, sampler.is_depth, lowered_2d_addressing, true});
            }
            std::fprintf(stderr, "[armgt-metal] Unsupported sampler state binding=%u "
                         "words=[%#x %#x %#x %#x]\n", binding,
                         words[0], words[1], words[2], words[3]);
        }
    }
}

} // namespace armgt
