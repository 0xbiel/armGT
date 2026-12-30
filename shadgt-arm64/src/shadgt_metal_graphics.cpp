#include "armgt/shadgt_metal_graphics.hpp"

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_shader_buffer_bounds.hpp"
#include "armgt/metal_image_table.hpp"
#include "armgt/metal_stage_index.hpp"
#include "armgt/metal_stage_budget.hpp"
#include "armgt/metal_stage_payload.hpp"
#include <sys/file.h>
#include <xxhash.h>
#include "armgt/shadgt_graphics_bridge.hpp"
#include "common/recoverable.h"
#include "gcn_compile_memory.hpp"
#include "gcn_shader_reader.hpp"
#include "shadgt_fragment_runtime.hpp"
#include "shadgt_metal_fragment_transition.hpp"
#include "shadgt_metal_image_bindings.hpp"
#include "shadgt_metal_sampled_image.hpp"
#include "armgt/metal_shader_reduction.hpp"
#include "shadgt_stage_compiler.hpp"
#include "video_core/amdgpu/regs_primitive.h"
#include "video_core/renderer_vulkan/geometry_vertex_pull.h"

#include <algorithm>
#include <ranges>
#include <bit>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <unistd.h>

namespace armgt {
namespace {

u32 MapVertexOutputs(std::span<Shader::OutputMap, 3> outputs, u32 output_control) {
    using Output = Shader::Output;
    const auto control = std::bit_cast<AmdGpu::VsOutputControl>(output_control);
    u32 count = 0;
    if (control.vs_out_misc_enable) {
        outputs[count++] = {
            control.use_vtx_point_size ? Output::PointSize : Output::None,
            control.use_vtx_edge_flag ? Output::EdgeFlag :
                (control.use_vtx_gs_cut_flag ? Output::GsCutFlag : Output::None),
            control.use_vtx_kill_flag ? Output::KillFlag :
                (control.use_vtx_render_target_idx ? Output::RenderTargetIndex : Output::None),
            control.use_vtx_viewport_idx ? Output::ViewportIndex : Output::None,
        };
    }
    for (auto first : {0u, 4u}) {
        if (first == 0 ? !control.vs_out_ccdist0_enable : !control.vs_out_ccdist1_enable) continue;
        auto& distances = outputs[count++];
        for (u32 i = 0; i < distances.size(); ++i) {
            const auto index = first + i;
            distances[i] = control.IsClipDistEnabled(index) ? Output(u32(Output::ClipDist0) + index) :
                control.IsCullDistEnabled(index) ? Output(u32(Output::CullDist0) + index) : Output::None;
        }
    }
    return count;
}

void SetVertexOutputs(Shader::HwVertexRuntimeInfo& output, const MetalGuestShaderContext& state) {
    const auto clip = std::bit_cast<AmdGpu::ClipperControl>(state.clipper_control);
    output.user_clip_plane_mask = clip.user_clip_plane_enable;
    output.clip_disable = clip.clip_disable;
    output.emulate_depth_negative_one_to_one = clip.clip_space == AmdGpu::ClipSpace::MinusWToW;
    output.num_outputs = MapVertexOutputs(output.outputs, state.vs_output_control);
}

struct CanonicalShaderContextKey {
    // Vertex fields consumed by SetVertexOutputs & VS/LS/ES runtime.
    u32 clipper_flags = 0; // user_clip_plane_enable | clip_disable | clip_space
    u32 vs_output_control = 0;
    u16 vertex_sgpr_offset = 0;
    u16 instance_sgpr_offset = 0;
    u32 step_rate_0 = 0;
    u32 step_rate_1 = 0;
    bool has_fragment = false;
    // Fragment fields consumed by BuildMetalFragmentRuntime & SetFragmentColorWriteMasks.
    u32 ps_input_ena = 0;
    u32 ps_input_addr = 0;
    u32 num_interp = 0;
    u32 front_face_all_bits = 0;
    u32 num_samples = 0;
    u32 z_export_format = 0;
    u32 mrtz_mask = 0;
    u32 color_mode = 0;
    std::array<u32, 32> ps_inputs{};
    struct ActiveTarget {
        u32 export_format = 0;
        u32 write_mask = 0;
        u32 data_format = 0;
        u32 num_format = 0;
        u32 comp_swap = 0;
        u32 blend_shader_mode = 0; // 0=none, 1=dual, 2=swz_alpha, 3=swz_factors, 4=error, 5=fetch
        u32 blend_swizzle_pack = 0;
        bool operator==(const ActiveTarget&) const = default;
    };
    std::array<ActiveTarget, kMetalColorTargetCount> targets{};
    u64 hash = 0;

    bool operator==(const CanonicalShaderContextKey&) const = default;
};

u64 HashCanonicalShaderContext(const CanonicalShaderContextKey& k) noexcept {
    u64 h = 1469598103934665603ull;
    const auto mix = [&](u64 v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
    };
    mix(k.clipper_flags | (u64{k.vs_output_control} << 32));
    mix(u64{k.vertex_sgpr_offset} | (u64{k.instance_sgpr_offset} << 16) | (u64{k.has_fragment} << 32) |
        (u64{k.color_mode} << 40));
    mix(u64{k.step_rate_0} | (u64{k.step_rate_1} << 32));
    if (!k.has_fragment) return h;
    mix(u64{k.ps_input_ena} | (u64{k.ps_input_addr} << 32));
    mix(u64{k.num_interp} | (u64{k.front_face_all_bits} << 16) | (u64{k.num_samples} << 24) |
        (u64{k.mrtz_mask} << 32) | (u64{k.z_export_format} << 40));
    const u32 n_interp = std::min<u32>(k.num_interp, 32u);
    for (u32 i = 0; i < n_interp; ++i) mix(k.ps_inputs[i]);
    for (u32 i = 0; i < kMetalColorTargetCount; ++i) {
        const auto& t = k.targets[i];
        if (!t.write_mask) continue;
        mix((u64{i} << 56) | u64{t.write_mask} | (u64{t.export_format} << 8) | (u64{t.data_format} << 16) |
            (u64{t.num_format} << 24) | (u64{t.comp_swap} << 32) | (u64{t.blend_shader_mode} << 40));
        if (t.blend_swizzle_pack) mix(t.blend_swizzle_pack);
    }
    return h;
}

CanonicalShaderContextKey MakeCanonicalShaderContext(const MetalGraphicsState& state, bool has_fragment) noexcept {
    CanonicalShaderContextKey key{};
    const auto& s = state.shaders;
    const auto clip = std::bit_cast<AmdGpu::ClipperControl>(s.clipper_control);
    key.clipper_flags = static_cast<u32>(clip.user_clip_plane_enable) |
                        (static_cast<u32>(clip.clip_disable) << 8) |
                        (static_cast<u32>(clip.clip_space) << 9);
    key.vs_output_control = s.vs_output_control;
    key.vertex_sgpr_offset = s.vertex_sgpr_offset;
    key.instance_sgpr_offset = s.instance_sgpr_offset;
    key.step_rate_0 = s.vgt_instance_step_rate_0;
    key.step_rate_1 = s.vgt_instance_step_rate_1;
    key.has_fragment = has_fragment;
    key.color_mode = (s.color_control >> 4) & 7u;
    if (!has_fragment) {
        // Without a PS, CompileMetalRasterPrograms only validates color_mode <= 1.
        key.color_mode = key.color_mode <= 1u ? 0u : key.color_mode;
        key.hash = HashCanonicalShaderContext(key);
        return key;
    }
    key.ps_input_ena = s.ps_input_ena;
    key.ps_input_addr = s.ps_input_addr;
    key.num_interp = s.num_interp;
    key.front_face_all_bits =
        std::bit_cast<AmdGpu::BarycentricControl>(s.barycentric_control).front_face_all_bits;
    const auto en_flags = std::bit_cast<AmdGpu::PsInput>(s.ps_input_ena);
    const auto addr_flags = std::bit_cast<AmdGpu::PsInput>(s.ps_input_addr);
    if (addr_flags.sample_coverage_ena && en_flags.sample_coverage_ena) {
        key.num_samples = std::bit_cast<AmdGpu::AaConfig>(s.aa_config).NumSamples();
    }
    const u32 n_interp = std::min<u32>(s.num_interp, 32u);
    for (u32 i = 0; i < n_interp; ++i) {
        const auto in = std::bit_cast<AmdGpu::PsInputControl>(s.ps_inputs[i]);
        key.ps_inputs[i] = static_cast<u32>(in.input_offset) |
                           (static_cast<u32>(in.use_default) << 8) |
                           (static_cast<u32>(in.flat_shade) << 9) |
                           (static_cast<u32>(in.default_value) << 10);
    }
    key.z_export_format = s.z_export_format;
    const auto depth = std::bit_cast<AmdGpu::DepthShaderControl>(s.depth_shader_control);
    const u32 stencil_export = depth.stencil_op_val_export_enable | depth.stencil_test_val_export_enable;
    key.mrtz_mask = static_cast<u32>(depth.z_export_enable) | (stencil_export << 1) |
                    (static_cast<u32>(depth.mask_export_enable) << 2) |
                    (static_cast<u32>(depth.coverage_to_mask_enable) << 3);

    using ColorMode = AmdGpu::ColorControl::OperationMode;
    using Export = AmdGpu::ShaderExportFormat;
    using Factor = AmdGpu::BlendControl::BlendFactor;
    using Func = AmdGpu::BlendControl::BlendFunc;
    const auto cmode = static_cast<ColorMode>(key.color_mode);
    if (cmode != ColorMode::Normal) {
        key.hash = HashCanonicalShaderContext(key);
        return key;
    }

    const auto is_dual_source = [](Factor f) noexcept {
        return f >= Factor::Src1Color && f <= Factor::InvSrc1Alpha;
    };
    const auto reads_alpha = [](Factor f) noexcept {
        return (f >= Factor::SrcAlpha && f <= Factor::OneMinusDstAlpha) ||
               f == Factor::SrcAlphaSaturate || f == Factor::Src1Alpha || f == Factor::InvSrc1Alpha;
    };
    const auto is_source_only = [](Factor f) noexcept {
        return f == Factor::Zero || f == Factor::One ||
               f == Factor::SrcColor || f == Factor::OneMinusSrcColor ||
               f == Factor::SrcAlpha || f == Factor::OneMinusSrcAlpha;
    };
    const AmdGpu::ColorBufferMask target_mask{state.color_target_mask};
    const AmdGpu::ColorExportFormat color_export{state.color_export};
    for (u32 i = 0; i < kMetalColorTargetCount; ++i) {
        const AmdGpu::ColorBuffer target{
            .base_address = s.color_base[i],
            .info = {.raw = s.color_info[i]},
        };
        const u32 mask = target_mask.GetMask(i);
        if (!target || !mask) continue;
        auto& out = key.targets[i];
        const auto exp_fmt = color_export.GetFormat(i);
        out.export_format = static_cast<u32>(exp_fmt);
        out.write_mask = mask;
        const auto raw_fmt = static_cast<AmdGpu::DataFormat>(target.info.format);
        out.data_format = static_cast<u32>(target.GetDataFmt());
        out.num_format = static_cast<u32>(target.GetNumberFmt());
        out.comp_swap = static_cast<u32>(target.info.comp_swap);

        const auto blend = std::bit_cast<AmdGpu::BlendControl>(s.blend_control[i]);
        if (!blend.enable || target.info.blend_bypass || exp_fmt == Export::Zero) continue;
        if ((blend.color_func == Func::Min || blend.color_func == Func::Max) &&
            blend.color_src_factor == Factor::SrcColor && blend.color_dst_factor == Factor::DstColor) {
            out.blend_shader_mode = 4;
            continue;
        }
        const bool dual = is_dual_source(blend.color_src_factor) || is_dual_source(blend.color_dst_factor) ||
            (blend.separate_alpha_blend &&
             (is_dual_source(blend.alpha_src_factor) || is_dual_source(blend.alpha_dst_factor)));
        if (dual) {
            out.blend_shader_mode = 1;
            continue;
        }
        const auto components = AmdGpu::NumComponents(raw_fmt);
        auto swz = target.Swizzle();
        const bool native_bgra = raw_fmt == AmdGpu::DataFormat::Format8_8_8_8 &&
            (target.GetNumberFmt() == AmdGpu::NumberFormat::Unorm ||
             target.GetNumberFmt() == AmdGpu::NumberFormat::Srgb);
        const bool native_bgr10 = raw_fmt == AmdGpu::DataFormat::Format2_10_10_10 &&
                                  target.GetNumberFmt() == AmdGpu::NumberFormat::Unorm;
        if ((native_bgra || native_bgr10) && target.info.comp_swap == AmdGpu::ColorBuffer::SwapMode::Alternate) {
            swz = AmdGpu::IdentityMapping;
        }
        const bool sep = blend.separate_alpha_blend;
        const Factor eff_asrc = sep ? blend.alpha_src_factor : blend.color_src_factor;
        const Factor eff_adst = sep ? blend.alpha_dst_factor : blend.color_dst_factor;
        const Func eff_afunc = sep ? blend.alpha_func : blend.color_func;
        const bool lane_dep =
            blend.color_src_factor != eff_asrc || blend.color_dst_factor != eff_adst ||
            blend.color_func != eff_afunc || reads_alpha(blend.color_src_factor) ||
            reads_alpha(blend.color_dst_factor);
        if (components == 4 && swz.a != AmdGpu::CompSwizzle::Alpha && lane_dep) {
            const bool swz_alpha =
                i == 0 && sep &&
                blend.color_func == Func::Add && blend.color_src_factor == Factor::SrcAlpha &&
                blend.color_dst_factor == Factor::OneMinusSrcAlpha &&
                blend.alpha_func == Func::Add && blend.alpha_src_factor == Factor::Zero &&
                blend.alpha_dst_factor == Factor::OneMinusSrcAlpha;
            const bool linear_func =
                blend.color_func == Func::Add || blend.color_func == Func::Subtract ||
                blend.color_func == Func::ReverseSubtract;
            const bool swz_factors =
                i == 0 && !swz_alpha && linear_func && blend.color_func == eff_afunc &&
                is_source_only(blend.color_src_factor) && is_source_only(blend.color_dst_factor) &&
                is_source_only(eff_asrc) && is_source_only(eff_adst);
            if (i == 0 && target.GetNumberFmt() == AmdGpu::NumberFormat::Unorm &&
                NeedsReversedAlphaFetch(s.color_info[i], s.blend_control[i])) {
                out.blend_shader_mode = 5;
            } else if (swz_alpha) {
                out.blend_shader_mode = 2;
            } else if (swz_factors) {
                out.blend_shader_mode = 3;
                out.blend_swizzle_pack =
                    static_cast<u32>(blend.color_src_factor) |
                    (static_cast<u32>(blend.color_dst_factor) << 8) |
                    (static_cast<u32>(eff_asrc) << 16) |
                    (static_cast<u32>(eff_adst) << 24);
            } else {
                out.blend_shader_mode = 4;
            }
        }
    }
    key.hash = HashCanonicalShaderContext(key);
    return key;
}

const CanonicalShaderContextKey& CachedCanonicalShaderContext(const MetalGraphicsState& state,
                                                              bool has_fragment) noexcept {
    struct Memo {
        bool valid = false;
        u32 clipper_control = 0;
        u32 vs_output_control = 0;
        u16 vertex_sgpr_offset = 0;
        u16 instance_sgpr_offset = 0;
        u32 step_rate_0 = 0;
        u32 step_rate_1 = 0;
        u32 color_control = 0;
        u32 ps_input_ena = 0;
        u32 ps_input_addr = 0;
        u32 num_interp = 0;
        u32 barycentric_control = 0;
        u32 aa_config = 0;
        u32 z_export_format = 0;
        u32 depth_shader_control = 0;
        u32 color_target_mask = 0;
        u32 color_export = 0;
        u32 active_base_mask = 0;
        std::array<u32, 32> ps_inputs{};
        std::array<u32, kMetalColorTargetCount> color_info{};
        std::array<u32, kMetalColorTargetCount> blend_control{};
        CanonicalShaderContextKey canonical{};
    };
    static thread_local std::array<Memo, 2> s_memo{};
    Memo& m = s_memo[has_fragment ? 1 : 0];
    const auto& s = state.shaders;
    bool hit = m.valid &&
               m.clipper_control == s.clipper_control &&
               m.vs_output_control == s.vs_output_control &&
               m.vertex_sgpr_offset == s.vertex_sgpr_offset &&
               m.instance_sgpr_offset == s.instance_sgpr_offset &&
               m.step_rate_0 == s.vgt_instance_step_rate_0 &&
               m.step_rate_1 == s.vgt_instance_step_rate_1 &&
               m.color_control == s.color_control;
    u32 base_mask = 0;
    const u32 n_interp = has_fragment ? std::min<u32>(s.num_interp, 32u) : 0u;
    if (hit && has_fragment) {
        hit = m.ps_input_ena == s.ps_input_ena &&
              m.ps_input_addr == s.ps_input_addr &&
              m.num_interp == s.num_interp &&
              m.barycentric_control == s.barycentric_control &&
              m.aa_config == s.aa_config &&
              m.z_export_format == s.z_export_format &&
              m.depth_shader_control == s.depth_shader_control &&
              m.color_target_mask == state.color_target_mask &&
              m.color_export == state.color_export &&
              (n_interp == 0 || std::memcmp(m.ps_inputs.data(), s.ps_inputs.data(), n_interp * sizeof(u32)) == 0);
        if (hit && ((s.color_control >> 4) & 7u) == static_cast<u32>(AmdGpu::ColorControl::OperationMode::Normal)) {
            const AmdGpu::ColorBufferMask target_mask{state.color_target_mask};
            for (u32 i = 0; i < kMetalColorTargetCount; ++i) {
                if (target_mask.GetMask(i) && s.color_base[i] != 0) {
                    base_mask |= (1u << i);
                }
            }
            if (base_mask != m.active_base_mask) {
                hit = false;
            } else {
                u32 bm = base_mask;
                while (bm) {
                    const u32 i = static_cast<u32>(__builtin_ctz(bm));
                    bm &= bm - 1u;
                    if (m.color_info[i] != s.color_info[i] || m.blend_control[i] != s.blend_control[i]) {
                        hit = false;
                        break;
                    }
                }
            }
        }
    }
    if (hit) return m.canonical;

    m.valid = true;
    m.clipper_control = s.clipper_control;
    m.vs_output_control = s.vs_output_control;
    m.vertex_sgpr_offset = s.vertex_sgpr_offset;
    m.instance_sgpr_offset = s.instance_sgpr_offset;
    m.step_rate_0 = s.vgt_instance_step_rate_0;
    m.step_rate_1 = s.vgt_instance_step_rate_1;
    m.color_control = s.color_control;
    if (has_fragment) {
        m.ps_input_ena = s.ps_input_ena;
        m.ps_input_addr = s.ps_input_addr;
        m.num_interp = s.num_interp;
        m.barycentric_control = s.barycentric_control;
        m.aa_config = s.aa_config;
        m.z_export_format = s.z_export_format;
        m.depth_shader_control = s.depth_shader_control;
        m.color_target_mask = state.color_target_mask;
        m.color_export = state.color_export;
        if (n_interp) std::memcpy(m.ps_inputs.data(), s.ps_inputs.data(), n_interp * sizeof(u32));
        base_mask = 0;
        const AmdGpu::ColorBufferMask target_mask{state.color_target_mask};
        for (u32 i = 0; i < kMetalColorTargetCount; ++i) {
            if (target_mask.GetMask(i) && s.color_base[i] != 0) {
                base_mask |= (1u << i);
                m.color_info[i] = s.color_info[i];
                m.blend_control[i] = s.blend_control[i];
            }
        }
        m.active_base_mask = base_mask;
    }
    m.canonical = MakeCanonicalShaderContext(state, has_fragment);
    return m.canonical;
}

bool MatchesCanonicalShaderContext(const CanonicalShaderContextKey& expected,
                                   const MetalGraphicsState& state) noexcept {
    const auto& current = CachedCanonicalShaderContext(state, expected.has_fragment);
    return expected.hash == current.hash && expected == current;
}

auto CaptureShaderContext(const MetalGraphicsState& state, bool has_fragment = true) {
    return [expected = MakeCanonicalShaderContext(state, has_fragment)](
               const MetalGraphicsState& current) {
        return MatchesCanonicalShaderContext(expected, current);
    };
}

std::optional<MetalGuestShaderBuffer> FetchGuestBuffer(const Shader::BufferResource& resource,
                                                       std::span<const u32> flat, VAddr program,
                                                       const GuestMemoryMap* memory, bool graphics) {
    if (!resource.sharp_fetch.FitsIn(flat.size())) return std::nullopt;
    if (resource.post_op == Shader::SharpFetchPostOp::OffsetByProgramBase) {
        constexpr auto address_limit = u64{1} << 40;
        AmdGpu::Buffer sharp;
        if (!resource.sharp_fetch.Fetch(flat.data(), &sharp) || program >= address_limit ||
            sharp.base_address >= address_limit - program) {
            return std::nullopt;
        }
    }
    struct ResourceData {
        std::span<const u32> flattened_ud_buf;
        VAddr pgm_base;
    };
    const auto sharp = resource.GetSharp(ResourceData{flat, program});
    const auto words = std::bit_cast<std::array<u32, 4>>(sharp);
    // shadGT has already lowered formatting and swizzled addressing for this V#.
    // The transport supplies raw bytes and specializes on the same descriptor controls.
    const std::uint64_t address = sharp.base_address;
    if (graphics && resource.post_op == Shader::SharpFetchPostOp::None &&
        IsImpossibleGuestBuffer(words[0], words[1], words[2], words[3])) return MetalGuestShaderBuffer{};
    if (!sharp.Valid()) return std::nullopt;
    const bool huge = sharp.num_records != std::numeric_limits<u32>::max() && sharp.GetSize() > kHugeGuestBuffer;
    const bool unmapped = graphics && memory && address && sharp.num_records &&
        ((!memory->IsValidMapping(address, 1) && memory->MappedRanges(address, sharp.GetSize()).empty()) ||
         (huge && memory->MappedAreaEnd(address, address + sharp.GetSize()) < address + sharp.GetSize()));
    if (!sharp.num_records || !address || unmapped) {
        return MetalGuestShaderBuffer{0, 0, static_cast<u32>(sharp.stride), words[3], bool(sharp.swizzle_enable)};
    }
    std::uint64_t byte_size = sharp.GetSize();
    const bool open_ended = sharp.num_records == std::numeric_limits<std::uint32_t>::max();
    if (open_ended) {
        if (!memory) return std::nullopt;
        const auto limit = address + std::min(byte_size, (std::uint64_t{1} << 40) - address);
        const auto end = std::min(limit, memory->MappedAreaEnd(address, limit));
        if (end <= address) return std::nullopt;
        byte_size = end - address;
    }
    if (byte_size == 0 || byte_size > (std::uint64_t{1} << 40) - address) {
        return std::nullopt;
    }
    return MetalGuestShaderBuffer{address, byte_size, static_cast<std::uint32_t>(sharp.stride),
                                  words[3], bool(sharp.swizzle_enable), open_ended};
}

using TessellationConstants = GcnHullCompilation::TessellationConstants;

struct DescriptorWord {
    u32 offset;
    u32 mask;
    u32 value;
};

// Modes 0..3 share the native addressing path. Pin the high bit on each such
// axis and all three bits on the others, including the mirror bit. The disk
// reader must accept the same mixed-axis guards that specialization writes.
constexpr u32 SamplerClampMask(u32 word) noexcept {
    u32 mask = 0;
    for (const u32 shift : {0u, 3u, 6u}) {
        mask |= ((word >> shift) & 4u) ? 7u << shift : 4u << shift;
    }
    return mask;
}

constexpr bool HasSamplerClampGuard(const DescriptorWord& word) noexcept {
    const auto required = SamplerClampMask(word.value);
    return (word.mask & required) == required;
}

static_assert(SamplerClampMask(4u | (2u << 3)) == 0x127u);
static_assert(HasSamplerClampGuard({0, 0x13fu, 0x24u}));
static_assert(HasSamplerClampGuard({0, 0x1ffu, 0x24u}));
static_assert(!HasSamplerClampGuard({0, 0x13eu, 0x24u})); // Missing X mirror bit.
static_assert(!HasSamplerClampGuard({0, 0x03fu, 0x24u})); // Missing Z discriminator.

bool FetchProgramsMatch(std::span<const GcnCompileMemoryScope::FetchProgram> programs,
                        std::span<const u32, 16> registers, SrtReadContext reader) {
    constexpr auto limit = GcnCompileMemoryScope::kGuestAddressLimit;
    std::array<std::byte, GcnCompileMemoryScope::kMaxFetchBytes> storage;
    for (const auto& program : programs) {
        const auto reg = program.pointer_register;
        const auto address = u64{registers[reg]} | (u64{registers[reg + 1]} << 32);
        const auto bytes = std::span{storage}.first(program.bytes.size());
        if (address == 0 || address % sizeof(u32) != 0 || address > limit - bytes.size() ||
            reader.read(reader.context, address, bytes) != SrtReadStatus::Ok ||
            !std::ranges::equal(bytes, program.bytes)) {
            return false;
        }
    }
    return true;
}

struct BufferResolveSpec {
    std::uint32_t stage_buffer_index = 0;
    Shader::BufferResource resource{};
    bool graphics = true;
    std::optional<MetalShaderBufferExtent> prefix;
};

struct StageClosureSpec {
    std::optional<SrtLayout> layout;
    std::optional<TessellationConstants> constants;
    std::vector<DescriptorWord> descriptor_words;
    std::vector<MetalSamplerValidity> sampler_validity;
    std::vector<MetalImageUnsupported> image_unsupported;
    std::vector<MetalImageFloatFormatGuard> image_float_guards;
    std::vector<GcnCompileMemoryScope::FetchProgram> fetch_programs;
    std::vector<BufferResolveSpec> buffer_specs;
};

void AttachStageClosures(MetalVerifiedShaderStage& stage, const StageClosureSpec& spec);

// An unresolved T# may be the tail of each row in a structured buffer.
// Capture only the addressing rule. The actual texture words can change on
// every draw, independently of the descriptor pointing to the buffer.
std::optional<MetalImageTable> PrepareImageTable(const MetalVerifiedShaderStage& stage,
                                                const Shader::Info& info,
                                                GcnCompileMemoryScope& scope,
                                                const GuestMemoryMap* memory) {
    if (info.sw_stage != Shader::SwStage::TessellationEval || scope.ImageTables().size() != 1 ||
        info.images.size() > MetalImageTable::kFirstValidityBit) return std::nullopt;
    const auto& table = scope.ImageTables().front();
    if (table.image >= info.images.size() || table.buffer >= info.buffers.size() ||
        !table.broadcast_id || table.stride < 32 || table.stride > 512 || table.offset > table.stride - 32)
        return std::nullopt;
    const auto& buffer = info.buffers[table.buffer];
    if (buffer.buffer_type != Shader::BufferType::Guest || buffer.is_written ||
        buffer.post_op != Shader::SharpFetchPostOp::None) return std::nullopt;
    const auto source = FetchGuestBuffer(buffer, info.flattened_ud_buf, info.pgm_base, memory, true);
    if (!source || !source->address || source->swizzled || source->open_ended ||
        source->stride != table.stride || source->byte_size % table.stride ||
        source->byte_size > 32u * table.stride) return std::nullopt;
    const auto rows = static_cast<u32>(source->byte_size / table.stride);
    u32 binding = static_cast<u32>(info.buffers.size());
    for (u32 i = 0; i < table.image; ++i) binding += info.images[i].NumBindings(info);
    auto expanded = ExpandMetalImageTable(stage.program.spirv.Get(), binding, table.image,
                                          table.broadcast_id, rows);
    // The row count determines the number of Metal arguments, so it must
    // participate in the ordinary specialization checks on every rebind.
    if (expanded) scope.RecordSharpWord(buffer.sharp_fetch, 2, ~0u);
    return expanded;
}

void AttachImageTable(MetalVerifiedShaderStage& stage, const Shader::BufferResource& buffer,
                      u32 stride, u32 offset, MetalImageTable expanded) {
    auto& srt = *stage.srt;
    const auto base = srt.dword_count;
    const auto count = expanded.bindings.size();
    stage.program.spirv = std::move(expanded.spirv);
    for (u32 i = 0; i < count; ++i) {
        MetalVerifiedShaderImage image{0, expanded.bindings[i], static_cast<u32>(base + i * 8),
                                       MetalGuestTextureFormat::Rgba8Unorm, MetalGuestTextureType::Texture2D,
                                       MetalImageTable::kFirstValidityBit + i, true};
        image.dynamic_float_format = true;
        stage.images.push_back(std::move(image));
    }
    // A cached SRT walk covers the V# but has no dependency on the table
    // contents. Always refresh the appended words from the current backing.
    srt.peek_shared_flat = {};
    srt.refresh_verified = {};
    stage.program.srt_prog_hash = 0;
    srt.dword_count += count * 8;
    srt.refresh = [original = std::move(srt.refresh), base, buffer, stride, offset, count](
        const MetalShaderInputMemory& mem, std::span<const u32, 16> ud,
        std::span<u32> flat, std::string& error) {
        if (flat.size() != base + count * 8 || !original(mem, ud, flat.first(base), error)) return false;
        const auto src = FetchGuestBuffer(buffer, flat.first(base), 0, &mem.map, true);
        if (!src || !src->address || src->swizzled || src->open_ended ||
            src->stride != stride || src->byte_size != count * stride) {
            error = "Image table buffer layout changed";
            return false;
        }
        std::array<std::byte, 32 * 512> bytes;
        const auto reader = ReadShaderMemory(mem);
        if (reader.read(reader.context, src->address, std::span{bytes}.first(src->byte_size)) != SrtReadStatus::Ok) {
            error = "Cannot read the current image descriptor table";
            return false;
        }
        for (u32 i = 0; i < count; ++i) {
            std::memcpy(flat.data() + base + i * 8, bytes.data() + i * stride + offset, 8 * sizeof(u32));
        }
        return true;
    };
}

// A buffer that the shader reads but the stage doesn't list. Its descriptor was unreadable when the
// stage was built, often because GT7 was just writing it. Such a stage can never draw.
bool MissesUsedBuffer(std::span<const u32> words, const MetalVerifiedShaderStage& stage) {
    constexpr u32 op_variable = 59, op_load = 61, op_access_chain = 65, op_in_bounds_access_chain = 66,
                  op_array_length = 68, op_decorate = 71, binding = 33, uniform = 2, storage_buffer = 12;
    std::vector<std::pair<u32, u32>> bindings; // variable id, binding
    std::vector<u32> buffers;
    for (std::size_t at = 5; at < words.size();) {
        const u32 count = words[at] >> 16, op = words[at] & 0xffffu;
        if (!count || count > words.size() - at) return false;
        const auto* arg = words.data() + at + 1;
        if (op == op_decorate && count == 4 && arg[1] == binding) {
            bindings.emplace_back(arg[0], arg[2]);
        } else if (op == op_variable && count >= 4 && (arg[2] == uniform || arg[2] == storage_buffer)) {
            buffers.push_back(arg[1]);
        } else if ((op == op_load || op == op_access_chain || op == op_in_bounds_access_chain ||
                    op == op_array_length) && count >= 4 && std::ranges::find(buffers, arg[2]) != buffers.end()) {
            const auto found = std::ranges::find(bindings, arg[2], &std::pair<u32, u32>::first);
            if (found != bindings.end()) {
                const auto slot = found->second;
                const bool flat = stage.srt && stage.srt->flat_buffer && stage.srt->flat_buffer->descriptor_binding == slot;
                if (!flat && std::ranges::find(stage.buffers, slot, &MetalVerifiedShaderBuffer::descriptor_binding) ==
                                 stage.buffers.end()) return true;
            }
        }
        at += count;
    }
    return false;
}

bool SetStageBindings(MetalVerifiedShaderStage& stage, const Shader::Info& info,
                      GcnCompileMemoryScope& scope, std::string& error,
                      const GuestMemoryMap* memory, bool allow_writable = false,
                      StageClosureSpec* out_spec = nullptr) {
    const auto layout = SrtLayout::Prepare(info.srt_info);
    if (!layout) {
        error = "GCN shader produced an unsupported SRT layout";
        return false;
    }
    StageClosureSpec spec;
    spec.layout = *layout;
    if (scope.TessellationConstants()) {
        const auto pointer = static_cast<u32>(info.tess_consts_ptr_base);
        spec.constants = TessellationConstants{
            pointer == Shader::IR::NumScalarRegs ? std::nullopt : std::optional{pointer},
            static_cast<u32>(info.tess_consts_dword_offset), *scope.TessellationConstants(),
        };
    }
    stage.bind_shadgt_aux_data = true;
    auto& srt = stage.srt.emplace();
    srt.dword_count = layout->FlatDwordCount();
    const auto flat_resource = std::ranges::find(info.buffers, Shader::BufferType::Flatbuf,
                                                &Shader::BufferResource::buffer_type);
    if (flat_resource != info.buffers.end()) {
        const auto slot = static_cast<u32>(flat_resource - info.buffers.begin());
        srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, slot, slot};
    }
    for (u32 binding = 0; binding < info.buffers.size(); ++binding) {
        const auto& resource = info.buffers[binding];
        if (resource.buffer_type == Shader::BufferType::Flatbuf) {
            continue;
        }
        if (resource.buffer_type == Shader::BufferType::SharedMemory) {
            stage.buffers.push_back(MetalVerifiedShaderBuffer{
                0, binding, 0, 0, 0, binding, {}, true, true,
                MetalVerifiedShaderBuffer::Kind::SharedMemory});
            continue;
        }
        if (resource.buffer_type == Shader::BufferType::GdsBuffer) {
            stage.buffers.push_back(MetalVerifiedShaderBuffer{
                0, binding, 0, 0, 0, binding, {}, resource.is_written, true,
                MetalVerifiedShaderBuffer::Kind::GdsBuffer});
            continue;
        }
        if (resource.buffer_type != Shader::BufferType::Guest ||
            (!allow_writable && resource.is_written)) {
            if (allow_writable || std::getenv("ARMGT_RASTER_DUMP_DIR")) std::fprintf(stderr,
                         "[armgt-metal] SetStageBindings skipped buffer shader=%#llx binding=%u "
                         "type=%u written=%d compute=%d\n",
                         static_cast<unsigned long long>(info.pgm_base), binding,
                         static_cast<unsigned>(resource.buffer_type), resource.is_written, allow_writable);
            continue;
        }
        const auto buffer = FetchGuestBuffer(resource, info.flattened_ud_buf, info.pgm_base,
                                             memory, !allow_writable);
        if (!buffer) {
            struct ResourceData {
                std::span<const u32> flattened_ud_buf;
                VAddr pgm_base;
            };
            const bool in_range = resource.sharp_fetch.FitsIn(info.flattened_ud_buf.size());
            const auto sharp = in_range ? resource.GetSharp(ResourceData{info.flattened_ud_buf, info.pgm_base})
                                        : AmdGpu::Buffer{};
            const auto w = std::bit_cast<std::array<u32, 4>>(sharp);
            std::fprintf(stderr,
                         "[armgt-metal] SetStageBindings failed buffer shader=%#llx binding=%u written=%d "
                         "post_op=%u words=[%#x %#x %#x %#x] compute=%d in_range=%d\n",
                         static_cast<unsigned long long>(info.pgm_base), binding, resource.is_written,
                         static_cast<unsigned>(resource.post_op), w[0], w[1], w[2], w[3], allow_writable, in_range);
            // Only this descriptor may use the stage. A readable one builds it again.
            for (std::size_t word = 0; word < resource.sharp_fetch.offsets.size(); ++word) {
                scope.RecordSharpWord(resource.sharp_fetch, word, 0xffffffffu);
            }
            continue;
        }
        MetalVerifiedShaderBuffer source{0, binding, 0, buffer->stride,
                                         buffer->control_word, binding, {}, resource.is_written,
                                         true};
        source.null_descriptor = !buffer->address;
        source.swizzled = buffer->swizzled;
        std::optional<MetalShaderBufferExtent> prefix;
        // Even a small compute descriptor can include a neighboring release
        // label. Narrow only if every load and observable bounds check fits.
        const bool compute_prefix = allow_writable && !buffer->swizzled &&
                                    buffer->byte_size > sizeof(u32);
        if (!resource.is_written && (compute_prefix || buffer->byte_size > kPs4PageSize)) {
            prefix = ProveMetalShaderBufferExtent(stage.program.spirv, source.descriptor_set,
                source.descriptor_binding, srt.flat_buffer ? srt.flat_buffer->descriptor_set : 0,
                srt.flat_buffer ? srt.flat_buffer->descriptor_binding : 0,
                srt.flat_buffer ? std::span<const u32>{info.flattened_ud_buf} : std::span<const u32>{});
        }
        spec.buffer_specs.push_back(BufferResolveSpec{
            static_cast<std::uint32_t>(stage.buffers.size()), resource, !allow_writable, std::move(prefix)});
        stage.buffers.push_back(std::move(source));
    }
    std::vector<MetalReductionSampler> reductions;
    auto table = PrepareImageTable(stage, info, scope, memory);
    AppendMetalImageBindings(info, static_cast<u32>(info.buffers.size()), stage, spec.sampler_validity,
                             reductions, allow_writable, &spec.image_unsupported,
                             table ? std::optional{scope.ImageTables().front().image} : std::nullopt);

    // Retain the source of a rejected binding so a supported rebind can be recompiled.
    // Skip raw 0xffffffff pinning for descriptors already guarded by semantic unsupported checks,
    // which prevents live float uniforms in dead slots from forcing per-frame recompiles.
    const auto record_unbound = [&](const auto& fetch) {
        for (std::size_t word = 0; word < fetch.offsets.size(); ++word) {
            scope.RecordSharpWord(fetch, word, 0xffffffffu);
        }
    };
    std::vector<u32> missing_bindings;
    if (stage.images.size() != info.images.size()) {
        u32 img_slot = static_cast<u32>(info.buffers.size());
        for (u32 index = 0; index < info.images.size(); ++index) {
            const u32 count = info.images[index].NumBindings(info);
            if (std::ranges::none_of(stage.images, [&](const auto& binding) {
                    return binding.shader_image_index == index;
                })) {
                for (u32 k = 0; k < count; ++k) missing_bindings.push_back(img_slot + k);
                const auto& fetch = info.images[index].sharp_fetch;
                const bool guarded = fetch.summary == Shader::SharpFetch<AmdGpu::Image>::Summary::SingleLoad &&
                    std::ranges::any_of(spec.image_unsupported, [&](const auto& u) {
                        return u.offset == fetch.offsets[0];
                    });
                if (!guarded) record_unbound(fetch);
            }
            img_slot += count;
        }
    }
    if (stage.samplers.size() != info.samplers.size()) {
        auto slot = static_cast<u32>(info.buffers.size());
        for (const auto& image : info.images) slot += image.NumBindings(info);
        for (const auto& sampler : info.samplers) {
            if (std::ranges::find(stage.samplers, slot, &MetalVerifiedShaderSampler::descriptor_binding) ==
                stage.samplers.end()) {
                missing_bindings.push_back(slot);
                const auto& fetch = sampler.sharp_fetch;
                const bool guarded = fetch.summary == Shader::SharpFetch<AmdGpu::Sampler>::Summary::SingleLoad &&
                    std::ranges::any_of(spec.sampler_validity, [&](const auto& sv) {
                        return sv.unsupported && sv.offset == fetch.offsets[0];
                    });
                if (!guarded) record_unbound(fetch);
            }
            ++slot;
        }
    }

    const bool specialize = info.hw_stage == Shader::HwStage::Fragment && srt.flat_buffer &&
                            !missing_bindings.empty();
    if (specialize || !reductions.empty()) {
        auto words = stage.program.spirv.Get();
        if (specialize) {
            for (const auto& guard : SpecializeMetalFlatBranches(words, 0,
                     srt.flat_buffer->descriptor_binding, info.flattened_ud_buf, missing_bindings)) {
                spec.descriptor_words.push_back({guard.offset, ~0u, guard.value});
            }
        }
        for (const auto& reduction : reductions) {
            if (EmulateMetalSamplerReduction(words, 0, reduction.binding, reduction.sampler)) {
                // Only the implicit LOD query uses this sampler. The transformed shader
                // addresses the contributing texels itself, including the final mip clamp.
                constexpr std::array<u32, 4> lod_sampler{0, 0xfff000u, 1u << 26, 0};
                stage.samplers.push_back({0, reduction.binding, lod_sampler, false});
            }
        }
        stage.program.spirv = std::move(words);
    }
    if (!allow_writable && info.hw_stage == Shader::HwStage::Fragment) ProveMetalSampledLayerPrefixes(stage);
    const auto remember = [&](u32 offset, u32 mask) {
        spec.descriptor_words.push_back({offset, mask, info.flattened_ud_buf[offset] & mask});
    };
    // A T# whose type has bit 3 clear (word 3 bit 31) is invalid: the slot is unused by this draw's
    // material and is bound as a null image, so its other bits (often stale float constants) do
    // not affect the translation. Pin only "still invalid"; pinning the raw bits made a new
    // permutation for every distinct leftover value (600+ identical-SPIR-V variants of one PS).
    // Channel selectors only reach shader code for storage images (resource_patching_pass applies
    // DstSelect when is_written); sampled images take the swizzle from the live T# view.
    constexpr u32 kImageValidBit = 0x80000000u;
    for (const auto& image : stage.images) {
        const bool has_word1 = !image.multi_load || (image.multi_load->load_mask & (1u << 1));
        const bool has_word3 = !image.multi_load || (image.multi_load->load_mask & (1u << 3));
        const u32 word1 = image.multi_load ? image.multi_load->offsets[1] : image.descriptor_dword + 1;
        const u32 word3 = image.multi_load ? image.multi_load->offsets[3] : image.descriptor_dword + 3;
        if (has_word3 && word3 < info.flattened_ud_buf.size() &&
            !(info.flattened_ud_buf[word3] & kImageValidBit)) {
            remember(word3, kImageValidBit);
            continue;
        }
        if (has_word3 && word3 < info.flattened_ud_buf.size() && !image.writable && image.shader_image_index &&
            info.images[*image.shader_image_index].is_array && (info.flattened_ud_buf[word3] >> 28) == 15u) {
            remember(word3, 0xf0000000u); // Empty for this type, whatever the other bits say.
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
                std::fprintf(stderr, "[armgt-metal] Unused array texture %u ignored in shader %#llx at %#llx\n",
                             *image.shader_image_index, static_cast<unsigned long long>(info.pgm_hash),
                             static_cast<unsigned long long>(info.pgm_base));
            }
            continue;
        }
        if (has_word3 && word3 < info.flattened_ud_buf.size() && !image.writable &&
            HasInvalidMsaaArrayLevels(info.flattened_ud_buf[word3])) {
            // A legal sample count must trigger a new specialization.
            remember(word3, 0xf00cf000u);
            continue;
        }
        if (image.dynamic_float_format && has_word1) {
            spec.image_float_guards.push_back({word1, image.allow_null && stage.bind_shadgt_aux_data});
        } else if (has_word1) {
            remember(word1, 0x3ff00000u); // Data and number formats.
        }
        if (has_word3) remember(word3, image.writable ? 0xf0000fffu : 0xf0000000u); // Type (+ selectors).
    }
    for (const auto& sampler : stage.samplers) {
        if (const auto* offset = std::get_if<u32>(&sampler.source)) {
            // Address modes are decoded from the live S# into the MTLSamplerState at bind time,
            // except half-border / mirror-once-border modes (4/5/7) which rewrite SPIR-V. When a
            // validity check guards this sampler and no axis uses an emulated mode, any non-emulated
            // wrap/mirror/clamp/border mode shares the exact same SPIR-V.
            const auto sv_it = std::ranges::find(spec.sampler_validity, *offset, &MetalSamplerValidity::offset);
            const bool guarded = sv_it != spec.sampler_validity.end();
            const u32 clamp_mask = !guarded || sv_it->has_emulated_clamp
                ? SamplerClampMask(info.flattened_ud_buf[*offset]) : 0u;
            remember(*offset, clamp_mask | (1u << 15) | (1u << 20));
        }
    }
    for (const auto& word : scope.FlatDependencies()) {
        if (word.offset >= info.flattened_ud_buf.size()) {
            error = "Image or sampler specialization exceeds the SRT layout";
            return false;
        }
        remember(word.offset, word.mask);
    }
    if (static const bool s_trace_spec = std::getenv("ARMGT_TRACE_SPEC") != nullptr; s_trace_spec) {
        static std::atomic<std::uint32_t> s_lines{0};
        if (s_lines.fetch_add(1, std::memory_order_relaxed) < 3000) {
            std::uint64_t h = 1469598103934665603ull;
            for (const auto w : stage.program.gcn) {
                h ^= w;
                h *= 1099511628211ull;
            }
            std::uint64_t sh = 1469598103934665603ull;
            for (const auto w : stage.program.spirv) {
                sh ^= w;
                sh *= 1099511628211ull;
            }
            std::string words = fmt::format(" spirv={:016x} imgs=", sh);
            for (const auto& img : stage.images) {
                words += fmt::format("{}/{},", static_cast<unsigned>(img.format), static_cast<unsigned>(img.type));
            }
            for (const auto& dw : spec.descriptor_words) {
                words += fmt::format(" {}:{:x}={:x}", dw.offset, dw.mask, dw.value);
            }
            std::fprintf(stderr, "[spec] stage=%u code=%016llx sv=%zu iu=%zu consts=%d fetch=%zu dw=%zu%s\n",
                         static_cast<unsigned>(info.hw_stage), static_cast<unsigned long long>(h),
                         spec.sampler_validity.size(), spec.image_unsupported.size(),
                         spec.constants ? 1 : 0, spec.fetch_programs.size(), spec.descriptor_words.size(),
                         words.c_str());
        }
    }
    spec.fetch_programs = scope.FetchPrograms();
    AttachStageClosures(stage, spec);
    if (table) {
        const auto& layout = scope.ImageTables().front();
        AttachImageTable(stage, info.buffers[layout.buffer], layout.stride, layout.offset, std::move(*table));
    }
    if (out_spec) *out_spec = std::move(spec);
    return true;
}

bool LowMemoryMode() noexcept {
    static const bool enabled = [] {
        const char* value = std::getenv("ARMGT_LOW_MEMORY");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
constexpr std::size_t kSpecMatchMaxReads = 12;
struct ShaderMemoryEpoch {
    const GuestMemoryMap* map = nullptr;
    std::uint64_t mapping = 0;
    std::uint64_t epoch = 0;
    MetalShaderInputMemory::Queue queue = MetalShaderInputMemory::Queue::Graphics;

    ShaderMemoryEpoch() = default;
    explicit ShaderMemoryEpoch(const MetalShaderInputMemory& memory)
        : map(&memory.map), mapping(memory.map.MappingGeneration()), epoch(memory.reuse_epoch), queue(memory.queue) {}
    bool operator==(const ShaderMemoryEpoch&) const = default;
};

struct SpecMatchEntry {
    std::uint64_t spec_id = 0;
    // A program-relative buffer can resolve to a different mapping even
    // when the stage, descriptor words and write sequence are identical.
    std::uint64_t program_address = 0;
    ShaderMemoryEpoch source;
    std::uint64_t write_seq = 0;
    std::array<u32, 16> vals{};
    std::array<GuestMemoryRange, kSpecMatchMaxReads> reads{};
    std::uint8_t n_regs = 0;
    std::uint8_t read_count = 0;
    bool reads_overflow = true;
    bool matched = false;
};

struct LastRefreshReads {
    std::array<GuestMemoryRange, kSpecMatchMaxReads> ranges{};
    std::uint8_t count = 0;
    bool overflow = true;
    void Reset() noexcept { count = 0; overflow = false; }
    void Add(GuestMemoryRange r) noexcept {
        if (overflow) return;
        for (std::uint8_t i = 0; i < count; ++i) {
            if (ranges[i].address == r.address && ranges[i].size == r.size) return;
        }
        if (count < kSpecMatchMaxReads) {
            ranges[count++] = r;
        } else {
            overflow = true;
        }
    }
    void AddAll(std::span<const GuestMemoryRange> src) noexcept {
        for (const auto& r : src) Add(r);
    }
};

inline LastRefreshReads& ThreadLastRefreshReads() noexcept {
    static thread_local LastRefreshReads last_reads;
    return last_reads;
}

inline bool CheckFetchProgramsCached(const MetalShaderInputMemory& memory,
                                     std::uint64_t write_sequence,
                                     std::span<const u32, 16> registers,
                                     std::span<const GcnCompileMemoryScope::FetchProgram> fetch_programs,
                                     LastRefreshReads* reads_out) {
    constexpr std::size_t kFetchCacheSets = 128;
    constexpr std::size_t kFetchCacheWays = 2;
    struct FetchCacheSlot {
        std::uint64_t gen = 0;
        std::uint64_t address = 0;
        std::uint64_t write_sequence = 0;
        std::size_t size = 0;
        std::array<std::byte, GcnCompileMemoryScope::kMaxFetchBytes> bytes{};
    };
    struct FetchBytesCache {
        ShaderMemoryEpoch source;
        std::uint64_t gen = 1;
        std::array<FetchCacheSlot, kFetchCacheSets * kFetchCacheWays> slots{};
        std::array<std::uint8_t, kFetchCacheSets> victim{};
    };
    static thread_local FetchBytesCache fetch_cache;
    const ShaderMemoryEpoch source{memory};
    if (fetch_cache.source != source) {
        ++fetch_cache.gen;
        if (fetch_cache.gen == 0) {
            for (auto& s : fetch_cache.slots) s.gen = 0;
            fetch_cache.gen = 1;
        }
        fetch_cache.source = source;
    }
    constexpr auto limit = GcnCompileMemoryScope::kGuestAddressLimit;
    for (const auto& program : fetch_programs) {
        const auto reg = program.pointer_register;
        const auto address = u64{registers[reg]} | (u64{registers[reg + 1]} << 32);
        const auto sz = program.bytes.size();
        if (address == 0 || address % sizeof(u32) != 0 || address > limit - sz) {
            return false;
        }
        if (reads_out) reads_out->Add({address, sz});
        const std::size_t set_idx =
            static_cast<std::size_t>(((address >> 4) ^ (address >> 11)) & (kFetchCacheSets - 1));
        FetchCacheSlot* set_base = &fetch_cache.slots[set_idx * kFetchCacheWays];
        FetchCacheSlot* target = nullptr;
        for (std::size_t w = 0; w < kFetchCacheWays; ++w) {
            auto& s = set_base[w];
            if (s.gen != fetch_cache.gen) {
                if (!target) target = &s;
                continue;
            }
            if (s.address == address && s.size >= sz) {
                if (s.write_sequence == write_sequence ||
                    !memory.map.WrittenSince(s.write_sequence, {address, s.size})) {
                    s.write_sequence = write_sequence;
                    if (std::memcmp(s.bytes.data(), program.bytes.data(), sz) != 0) {
                        return false;
                    }
                    goto next_program;
                }
                target = &s;
                break;
            }
        }
        if (!target) {
            const std::uint8_t v = fetch_cache.victim[set_idx];
            fetch_cache.victim[set_idx] = static_cast<std::uint8_t>((v + 1u) & (kFetchCacheWays - 1));
            target = &set_base[v];
        }
        {
            const auto base_reader = ReadShaderMemory(memory);
            const auto dst = std::span{target->bytes}.first(sz);
            if (base_reader.read(base_reader.context, address, dst) != SrtReadStatus::Ok) {
                if (reads_out) reads_out->overflow = true;
                return false;
            }
            target->gen = fetch_cache.gen;
            target->address = address;
            target->write_sequence = write_sequence;
            target->size = sz;
            if (std::memcmp(target->bytes.data(), program.bytes.data(), sz) != 0) {
                return false;
            }
        }
    next_program:;
    }
    return true;
}

inline std::vector<SpecMatchEntry>& ThreadSpecMatchCache() {
    // Each entry also owns its read dependencies. Keep a small per-thread
    // working set in low-memory mode and revalidate collisions normally.
    static thread_local std::vector<SpecMatchEntry> spec_cache(LowMemoryMode() ? 512 : 65536);
    return spec_cache;
}

inline std::size_t MaskedSpecHash(std::uint64_t spec_id, std::uint16_t mask,
                                  std::span<const u32, 16> ud,
                                  u32* packed_out, std::uint8_t& n_out) noexcept {
    std::uint64_t h = (spec_id * 0x9e3779b97f4a7c15ull) ^ 0xcbf29ce484222325ull;
    std::uint16_t m = mask;
    std::uint8_t n = 0;
    while (m) {
        const unsigned ri = static_cast<unsigned>(__builtin_ctz(m));
        m &= static_cast<std::uint16_t>(m - 1u);
        const u32 w = ud[ri];
        packed_out[n++] = w;
        h ^= (static_cast<std::uint64_t>(ri) << 32) | w;
        h *= 0x100000001b3ull;
    }
    n_out = n;
    return static_cast<std::size_t>(h ^ (h >> 16));
}

inline bool SpecMatchEntryValid(SpecMatchEntry& e, std::uint64_t spec_id, const ShaderMemoryEpoch& source,
                                std::uint64_t write_seq,
                                const u32* packed, std::uint8_t n_regs) noexcept {
    if (e.spec_id != spec_id || e.source != source ||
        e.n_regs != n_regs || (n_regs && std::memcmp(e.vals.data(), packed, n_regs * sizeof(u32)) != 0)) {
        return false;
    }
    if (e.write_seq == write_seq) return true;
    if (e.reads_overflow) return false;
    for (std::uint8_t i = 0; i < e.read_count; ++i) {
        if (source.map->WrittenSince(e.write_seq, e.reads[i])) return false;
    }
    e.write_seq = write_seq;
    return true;
}

struct SharedRefreshResult {
    std::vector<u32> flat;
    std::uint64_t write_sequence = 0;
    std::vector<GuestMemoryRange> reads;
};

struct SharedWalkKey {
    std::uint64_t program_hash = 0;
    std::size_t flat_dwords = 0;
    std::uint8_t n_regs = 0;
    std::array<u32, 16> vals{};
    bool Matches(const SharedWalkKey& o) const noexcept {
        return program_hash == o.program_hash && flat_dwords == o.flat_dwords && n_regs == o.n_regs &&
               (n_regs == 0 || std::memcmp(vals.data(), o.vals.data(), n_regs * sizeof(u32)) == 0);
    }
};

struct SharedWalkSlot {
    std::uint64_t gen = 0;
    SharedWalkKey key{};
    SharedRefreshResult result{};

    // The walker initializes the entire requested span. Keep scratch storage at
    // its high-water size but never expose words from a longer previous walk.
    std::span<u32> Prepare(std::size_t count) {
        if (result.flat.size() < count) result.flat.resize(count);
        return std::span{result.flat}.first(count);
    }

    // Only the indirect portion belongs to the walk key. A borrower consumes
    // the live inline registers and the cached tail before the next lookup.
    std::span<const u32> WordsFor(std::span<const u32, 16> registers) noexcept {
        std::memcpy(result.flat.data(), registers.data(), registers.size_bytes());
        return std::span{result.flat}.first(key.flat_dwords);
    }
};

struct SharedWalkCache {
    static constexpr std::size_t kWays = 4;
    struct Set {
        std::uint64_t gen = 0;
        std::array<std::uint32_t, kWays> ids{};
        std::uint8_t count = 0;
        std::uint8_t victim = 0;
    };

    explicit SharedWalkCache(std::size_t count) : slots(count * kWays), sets(count) {}

    ShaderMemoryEpoch source;
    std::uint64_t gen = 1;
    SharedWalkSlot* last_slot = nullptr;
    std::vector<SharedWalkSlot> slots;
    std::vector<Set> sets;
    std::uint32_t used = 0;

    // Return the matching entry or a slot ready to populate. A failed walk
    // leaves the slot invalid, even if it replaced the most recent hit.
    SharedWalkSlot& Lookup(const MetalShaderInputMemory& memory, std::uint64_t sequence,
                           const SharedWalkKey& key, std::uint64_t hash) {
        const ShaderMemoryEpoch current{memory};
        if (source != current) {
            if (++gen == 0) {
                for (auto& slot : slots) slot.gen = 0;
                for (auto& set : sets) set.gen = 0;
                gen = 1;
            }
            source = current;
            last_slot = nullptr;
            used = 0;
        }
        const auto validate = [&](SharedWalkSlot& slot) -> SharedWalkSlot& {
            auto& result = slot.result;
            if (sequence != result.write_sequence) {
                for (const auto& range : result.reads) {
                    if (memory.map.WrittenSince(result.write_sequence, range)) {
                        slot.gen = 0;
                        last_slot = nullptr;
                        return slot;
                    }
                }
                result.write_sequence = sequence;
            }
            last_slot = &slot;
            return slot;
        };
        if (last_slot && last_slot->key.Matches(key)) return validate(*last_slot);
        // Most synchronization epochs use a small fraction of the table.
        // Assign slots in encounter order to keep their words and read logs
        // hot, while preserving the original four-way conflict behavior.
        auto& set = sets[(hash ^ (hash >> 16)) & (sets.size() - 1)];
        if (set.gen != gen) {
            set.gen = gen;
            set.count = 0;
        }
        SharedWalkSlot* empty = nullptr;
        for (std::size_t i = 0; i < set.count; ++i) {
            auto& slot = slots[set.ids[i]];
            if (slot.gen != gen) {
                if (!empty) empty = &slot;
            } else if (slot.key.Matches(key)) {
                return validate(slot);
            }
        }
        if (empty) return *empty;
        if (set.count < kWays) {
            set.ids[set.count++] = used;
            return slots[used++];
        }
        auto& slot = slots[set.ids[set.victim++ & (kWays - 1)]];
        if (last_slot == &slot) last_slot = nullptr;
        slot.gen = 0;
        return slot;
    }
};

inline SharedWalkCache& ThreadSharedWalkCache(const MetalShaderInputMemory& memory) {
    // ASC acquires advance a different epoch. Switching queues must neither
    // evict the other queue's tables nor share data when the counters coincide.
    if (memory.queue == MetalShaderInputMemory::Queue::Compute) {
        static thread_local SharedWalkCache compute{128};
        return compute;
    }
    static thread_local SharedWalkCache graphics{2048};
    return graphics;
}

inline std::uint64_t BuildSharedWalkKey(std::uint64_t prog_hash, std::size_t flat_dwords,
                                        std::uint16_t walk_reg_mask,
                                        std::span<const u32, 16> registers,
                                        SharedWalkKey& out) noexcept {
    out.program_hash = prog_hash;
    out.flat_dwords = flat_dwords;
    std::uint64_t wh = (prog_hash ^ (flat_dwords * 0x9e3779b97f4a7c15ull)) ^ 0xcbf29ce484222325ull;
    std::uint16_t wm = walk_reg_mask;
    std::uint8_t wn = 0;
    while (wm) {
        const unsigned ri = static_cast<unsigned>(__builtin_ctz(wm));
        wm &= static_cast<std::uint16_t>(wm - 1u);
        const u32 w = registers[ri];
        out.vals[wn++] = w;
        wh ^= (static_cast<std::uint64_t>(ri) << 32) | w;
        wh *= 0x100000001b3ull;
    }
    out.n_regs = wn;
    return wh;
}

// An unaddressable T# can have a valid type and an unsupported format. Its
// placeholder Metal format is usable only while the descriptor remains null.
// Derive this check from the pinned format for both live and disk stages.
std::vector<MetalSampledImageGuard> SampledImageGuards(const MetalVerifiedShaderStage& stage,
                                                       std::span<const DescriptorWord> descriptors) {
    std::vector<MetalSampledImageGuard> result;
    for (const auto& image : stage.images) {
        if (!image.allow_null) continue;
        if (image.dynamic_float_format) {
            if (!image.writable) result.emplace_back(image, false);
            continue;
        }
        u32 word1;
        if (image.multi_load && !(image.multi_load->load_mask & 2u)) {
            word1 = image.multi_load->immediates[1];
        } else {
            const u32 offset = image.multi_load ? image.multi_load->offsets[1] : image.descriptor_dword + 1;
            const auto pinned = std::ranges::find_if(descriptors, [&](const DescriptorWord& dw) {
                return dw.offset == offset && (dw.mask & 0x3ff00000u) == 0x3ff00000u;
            });
            if (pinned == descriptors.end()) continue;
            word1 = pinned->value;
        }
        AmdGpu::Image sharp{};
        sharp.data_format = (word1 >> 20) & 63u;
        sharp.num_format = (word1 >> 26) & 15u;
        // Zero format is always null. A depth fetch with non-depth format
        // is also replaced by a null descriptor before format selection.
        if (!sharp.data_format || image.format == MetalGuestTextureFormat::Depth16 ||
            image.format == MetalGuestTextureFormat::Depth32) continue;
        if (!metal_binding_detail::ImageFormat(sharp, false)) result.emplace_back(image, true);
    }
    return result;
}

void AttachStageClosures(MetalVerifiedShaderStage& stage, const StageClosureSpec& spec) {
    for (const auto& bspec : spec.buffer_specs) {
        if (bspec.stage_buffer_index >= stage.buffers.size()) continue;
        auto& dst = stage.buffers[bspec.stage_buffer_index];
        using Summary = Shader::SharpFetch<AmdGpu::Buffer>::Summary;
        using PostOp = Shader::SharpFetchPostOp;
        using AddressMode = MetalVerifiedShaderBuffer::AddressMode;
        const auto op = bspec.resource.post_op;
        // GetSharp canonicalizes invalid descriptor types and impossible VA
        // ranges to null. The raw fast decoder rejects those same words, even
        // immediately after recompilation. Reuse the compiler's decoder for
        // null compute slots so a real replacement still forces a new variant.
        const bool fast_post_op = (bspec.graphics || !dst.null_descriptor) &&
            (op == PostOp::None || op == PostOp::OffsetByProgramBase || op == PostOp::ReadConstPointer);
        dst.fast_address_mode = op == PostOp::ReadConstPointer ? AddressMode::ScalarPointer :
                                op == PostOp::OffsetByProgramBase ? AddressMode::ProgramRelative :
                                                                   AddressMode::Descriptor;
        dst.read_extent = bspec.prefix && !dst.writable && dst.relaxed_bounds
            ? std::make_shared<const MetalShaderBufferExtent>(*bspec.prefix) : nullptr;
        if (fast_post_op && bspec.resource.sharp_fetch.summary == Summary::SingleLoad) {
            dst.fast_single_load_offset = bspec.resource.sharp_fetch.offsets[0];
            dst.fast_graphics = bspec.graphics;
            dst.fast_multi_load.reset();
            dst.resolve = {};
            continue;
        }
        if (fast_post_op && bspec.resource.sharp_fetch.summary == Summary::MultiLoad) {
            MetalVerifiedShaderBuffer::FastMultiLoad ml{};
            ml.load_mask = static_cast<std::uint8_t>(bspec.resource.sharp_fetch.load_mask);
            for (std::size_t wi = 0; wi < 4; ++wi) {
                ml.offsets[wi] = bspec.resource.sharp_fetch.offsets[wi];
                ml.immediates[wi] = bspec.resource.sharp_fetch.immediates[wi];
            }
            dst.fast_single_load_offset = std::numeric_limits<std::uint32_t>::max();
            dst.fast_graphics = bspec.graphics;
            dst.fast_multi_load = ml;
            dst.resolve = {};
            continue;
        }
        dst.fast_single_load_offset = std::numeric_limits<std::uint32_t>::max();
        dst.fast_address_mode = AddressMode::Descriptor;
        dst.fast_multi_load.reset();
        dst.resolve =
            [resource = bspec.resource, graphics = bspec.graphics](
                const MetalGuestGraphicsProgram& guest, std::span<const u32> flat, const GuestMemoryMap* memory) {
                return FetchGuestBuffer(resource, flat, guest.Address(), memory, graphics);
            };
    }
    if (!spec.layout || !stage.srt) return;
    auto& srt = *stage.srt;
    const auto& layout = spec.layout;
    const auto& constants = spec.constants;
    const auto& descriptor_words = spec.descriptor_words;
    const auto& sampler_validity = spec.sampler_validity;
    const auto& image_unsupported = spec.image_unsupported;
    const auto& image_float_guards = spec.image_float_guards;
    auto image_guards = SampledImageGuards(stage, descriptor_words);
    const auto& fetch_programs_ref = spec.fetch_programs;
    const bool needs_refresh_for_match = constants || !stage.buffers.empty() || !descriptor_words.empty() ||
                                         !sampler_validity.empty() || !image_unsupported.empty() ||
                                         !image_float_guards.empty() || !image_guards.empty() ||
                                         !fetch_programs_ref.empty();
    // Batch selection and the later snapshot walk the same SRT for each draw. Reuse a
    // successful walk within one guest synchronization epoch while the renderer has not
    // written any guest range it read (see MetalShaderInputMemory).
    using RefreshResult = SharedRefreshResult;
    struct RefreshKeyHash {
        std::size_t operator()(const std::array<u32, 16>& key) const noexcept {
            std::uint64_t h = 0xcbf29ce484222325ull;
            for (const u32 w : key) {
                h ^= w;
                h *= 0x100000001b3ull;
            }
            return static_cast<std::size_t>(h);
        }
    };
    struct RefreshMemo {
        std::mutex mu;
        ShaderMemoryEpoch source;
        std::unordered_map<std::array<u32, 16>, RefreshResult, RefreshKeyHash> results;
    };
    const bool inline_spec =
        std::ranges::any_of(sampler_validity, [](const auto& s) { return s.offset < 16; }) ||
        std::ranges::any_of(image_unsupported, [](const auto& u) { return u.offset < 16; }) ||
        std::ranges::any_of(image_float_guards, [](const auto& g) { return g.word1_offset < 16; }) ||
        std::ranges::any_of(image_guards, [](const auto& g) { return g.inline_mask != 0; });
    std::uint16_t spec_reg_mask = 0;
    std::uint64_t spec_id = 0;
    if (needs_refresh_for_match) {
        spec_reg_mask = layout->InputRegMask();
        if (constants.has_value()) {
            spec_reg_mask = 0xffffu;
        } else {
            const auto mark_span = [&](std::uint32_t off, std::uint32_t count) {
                for (std::uint32_t k = 0; k < count && off + k < 16u; ++k) {
                    spec_reg_mask |= static_cast<std::uint16_t>(1u << (off + k));
                }
            };
            for (const auto& dw : descriptor_words) mark_span(dw.offset, 1);
            for (const auto& sv : sampler_validity) mark_span(sv.offset, 4);
            for (const auto& iu : image_unsupported) mark_span(iu.offset, 8);
            for (const auto& ig : image_float_guards) mark_span(ig.word1_offset, 1);
            for (const auto& guard : image_guards) spec_reg_mask |= guard.inline_mask;
            for (const auto& fp : spec.fetch_programs) mark_span(fp.pointer_register, 2);
            for (const auto& bs : spec.buffer_specs) {
                const auto& sf = bs.resource.sharp_fetch;
                using Summary = Shader::SharpFetch<AmdGpu::Buffer>::Summary;
                if (sf.summary == Summary::SingleLoad) {
                    mark_span(sf.offsets[0], 4);
                } else if (sf.summary == Summary::MultiLoad) {
                    for (std::size_t wi = 0; wi < sf.offsets.size(); ++wi) {
                        if (sf.load_mask & (1u << wi)) mark_span(sf.offsets[wi], 1);
                    }
                } else {
                    spec_reg_mask = 0xffffu;
                }
                if (bs.prefix) {
                    for (const auto& fw : bs.prefix->flat_words) mark_span(fw.offset, 1);
                }
            }
            for (const auto& b : stage.buffers) {
                if (b.kind == MetalVerifiedShaderBuffer::Kind::Guest && !b.resolve) {
                    if (b.descriptor_dword < 16u) mark_span(b.descriptor_dword, 4);
                }
            }
        }
        static std::atomic<std::uint64_t> s_next_spec_id{1};
        spec_id = s_next_spec_id.fetch_add(1, std::memory_order_relaxed);
    }
    // Store one immutable set of specialization guards for the refresh,
    // screened and general match paths, including copies in cached stages.
    struct StageChecks {
        std::vector<DescriptorWord> descriptors;
        std::vector<MetalVerifiedShaderBuffer> buffers;
        std::vector<MetalSamplerValidity> samplers;
        std::vector<MetalImageUnsupported> unsupported;
        std::vector<MetalImageFloatFormatGuard> formats;
        std::vector<MetalSampledImageGuard> image_guards;
        std::vector<GcnCompileMemoryScope::FetchProgram> fetch_programs;

        bool BuffersMatch(const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
                          std::span<const u32> flat) const {
            return MatchMetalGuestShaderBuffers(buffers, program, flat, memory.map, memory.ignore_empty_slots);
        }

        bool Match(const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program,
                   std::span<const u32> flat, LastRefreshReads* reads) const {
            const auto matches = [&](const auto& guard) { return guard.Matches(flat); };
            return std::ranges::all_of(samplers, matches) && std::ranges::all_of(unsupported, matches) &&
                   std::ranges::all_of(formats, matches) && std::ranges::all_of(image_guards, matches) &&
                   (fetch_programs.empty() || CheckFetchProgramsCached(memory, memory.map.RendererWriteSequence(),
                                                                       program.UserData(), fetch_programs, reads)) &&
                   BuffersMatch(memory, program, flat);
        }
    };
    const auto checks = std::make_shared<const StageChecks>(
        descriptor_words, stage.buffers, sampler_validity, image_unsupported,
        image_float_guards, std::move(image_guards), fetch_programs_ref);
    const auto memo = (!layout->ProgramHash() || constants) ? std::make_shared<RefreshMemo>() : nullptr;
    srt.refresh = [layout = *layout, constants, checks, inline_spec, spec_reg_mask, spec_id, memo](
                    const MetalShaderInputMemory& memory,
                    std::span<const u32, 16> registers, std::span<u32> flat, std::string& refresh_error) {
        const auto& descriptor_words = checks->descriptors;
        const auto& sampler_validity = checks->samplers;
        const auto& image_unsupported = checks->unsupported;
        const auto& image_float_guards = checks->formats;
        const auto& image_guards = checks->image_guards;
        const auto& fetch_programs = checks->fetch_programs;
        constexpr std::size_t kMaxMemoEntries = 2048;
        const bool reusable = memory.reuse_epoch != 0;
        const auto write_sequence = memory.map.RendererWriteSequence();
        auto& last_reads = ThreadLastRefreshReads();
        last_reads.overflow = true;
        // All specialization variants on this queue can share the same SRT walk.
        const std::uint64_t prog_hash = layout.ProgramHash();
        const std::uint16_t walk_reg_mask = layout.InputRegMask();
        const RefreshResult* shared_hit = nullptr;
        SharedWalkSlot* target_slot = nullptr;
        SharedWalkKey skey;
        SharedWalkCache* walk_cache_ptr = nullptr;
        if (reusable && prog_hash) {
            walk_cache_ptr = &ThreadSharedWalkCache(memory);
            const auto hash = BuildSharedWalkKey(prog_hash, flat.size(), walk_reg_mask, registers, skey);
            auto& slot = walk_cache_ptr->Lookup(memory, write_sequence, skey, hash);
            if (slot.gen == walk_cache_ptr->gen) shared_hit = &slot.result;
            else target_slot = &slot;
        }
        // Fast reject on specialization mismatch directly against cached flat words: zero copies, zero allocs.
        if (shared_hit) {
            const auto cached_flat = std::span{shared_hit->flat}.first(flat.size());
            const auto copy_hit_to_flat = [&] {
                std::memcpy(flat.data(), registers.data(), 16 * sizeof(u32));
                if (flat.size() > 16) {
                    std::memcpy(flat.data() + 16, cached_flat.data() + 16, (flat.size() - 16) * sizeof(u32));
                }
            };
            // Only reuse the flat words here. Buffer validation still uses
            // the live program address in the match and binding paths.
            if (reusable && spec_id != 0) {
                std::array<u32, 16> packed_ud;
                std::uint8_t n_ud = 0;
                const std::size_t sslot = MaskedSpecHash(spec_id, spec_reg_mask, registers, packed_ud.data(), n_ud);
                auto& cache = ThreadSpecMatchCache();
                auto& e = cache[sslot & (cache.size() - 1)];
                if (SpecMatchEntryValid(e, spec_id, ShaderMemoryEpoch{memory}, write_sequence, packed_ud.data(), n_ud) &&
                    e.matched) {
                    copy_hit_to_flat();
                    return true;
                }
            }
            if (!std::ranges::all_of(descriptor_words, [&](const DescriptorWord& word) {
                    const u32 val = (word.offset < 16) ? registers[word.offset] : cached_flat[word.offset];
                    return (val & word.mask) == word.value;
                })) {
                refresh_error = "Image or sampler specialization changed";
                return false;
            }
            if (inline_spec) copy_hit_to_flat();
            const std::span<const u32> check_span = inline_spec ? std::span<const u32>{flat}
                                                                : std::span<const u32>{cached_flat};
            if (!std::ranges::all_of(sampler_validity, [&](const auto& expected) {
                    return expected.Matches(check_span);
                }) || !std::ranges::all_of(image_unsupported, [&](const auto& expected) {
                    return expected.Matches(check_span);
                }) || !std::ranges::all_of(image_float_guards, [&](const auto& expected) {
                    return expected.Matches(check_span);
                }) || !std::ranges::all_of(image_guards, [&](const auto& expected) {
                    return expected.Matches(check_span);
                })) {
                refresh_error = "Image or sampler specialization changed";
                return false;
            }
            last_reads.Reset();
            last_reads.AddAll(shared_hit->reads);
            if (!constants.has_value()) {
                if (!fetch_programs.empty() &&
                    !CheckFetchProgramsCached(memory, write_sequence, registers, fetch_programs, &last_reads)) {
                    refresh_error = "GCN fetch program changed or is unavailable";
                    return false;
                }
                if (!inline_spec) copy_hit_to_flat();
                return true;
            }
        }
        const bool use_per_shader_memo = reusable && memo;
        std::array<u32, 16> key;
        ShaderMemoryEpoch source;
        if (use_per_shader_memo) {
            source = ShaderMemoryEpoch{memory};
            std::ranges::copy(registers, key.begin());
            std::scoped_lock memo_lock(memo->mu);
            if (memo->source != source) {
                memo->results.clear();
                memo->source = source;
            } else if (const auto found = memo->results.find(key);
                       found != memo->results.end() && found->second.flat.size() == flat.size()) {
                auto& result = found->second;
                if (result.write_sequence == write_sequence ||
                    std::ranges::none_of(result.reads, [&](const GuestMemoryRange& read) {
                        return memory.map.WrittenSince(result.write_sequence, read);
                    })) {
                    result.write_sequence = write_sequence;
                    last_reads.Reset();
                    last_reads.AddAll(result.reads);
                    std::ranges::copy(result.flat, flat.begin());
                    return true;
                }
                memo->results.erase(found);
            }
        }
        static thread_local std::vector<GuestMemoryRange> reads;
        reads.clear();
        const bool need_extra_reads = constants.has_value() || !fetch_programs.empty();
        if (reusable && (!shared_hit || need_extra_reads)) {
            const SrtRecordingReader extra_reads{memory, reads};
            const auto reader = extra_reads.Context();
            if (constants && !constants->Matches(registers, reader, refresh_error)) return false;
            if (!FetchProgramsMatch(fetch_programs, registers, reader)) {
                refresh_error = "GCN fetch program changed or is unavailable";
                return false;
            }
            if (!shared_hit) {
                // The shared layout must own its dependencies even when the last
                // fetch program or constant read came from the same page.
                const std::size_t reads_before = reads.size();
                const SrtRecordingReader layout_reads{memory, reads};
                if (const auto result = layout.Refresh(registers, layout_reads.Context(), flat); !result) {
                    refresh_error = "Shader SRT references unavailable guest memory";
                    if (result.bytes) refresh_error += fmt::format(" at {:#x} ({} bytes)", result.guest_address, result.bytes);
                    return false;
                }
                if (target_slot && walk_cache_ptr) {
                    target_slot->key = skey;
                    std::ranges::copy(flat, target_slot->Prepare(flat.size()).begin());
                    target_slot->result.write_sequence = write_sequence;
                    target_slot->result.reads.assign(reads.begin() + reads_before, reads.end());
                    target_slot->gen = walk_cache_ptr->gen;
                    walk_cache_ptr->last_slot = target_slot;
                }
            }
        } else if (!reusable) {
            const auto reader = ReadShaderMemory(memory);
            if (constants && !constants->Matches(registers, reader, refresh_error)) return false;
            if (!FetchProgramsMatch(fetch_programs, registers, reader)) {
                refresh_error = "GCN fetch program changed or is unavailable";
                return false;
            }
            if (const auto result = layout.Refresh(registers, reader, flat); !result) {
                refresh_error = "Shader SRT references unavailable guest memory";
                if (result.bytes) refresh_error += fmt::format(" at {:#x} ({} bytes)", result.guest_address, result.bytes);
                return false;
            }
        }
        if (shared_hit) {
            std::memcpy(flat.data(), registers.data(), 16 * sizeof(u32));
            if (flat.size() > 16) {
                std::memcpy(flat.data() + 16, shared_hit->flat.data() + 16, (flat.size() - 16) * sizeof(u32));
            }
            if (reusable) {
                last_reads.Reset();
                last_reads.AddAll(shared_hit->reads);
                last_reads.AddAll(reads);
            }
            if (use_per_shader_memo) {
                std::scoped_lock memo_lock(memo->mu);
                if (memo->source == source && memo->results.size() < kMaxMemoEntries) {
                    std::vector<u32> merged(flat.begin(), flat.end());
                    if (reads.empty()) {
                        memo->results.insert_or_assign(
                            key, RefreshResult{std::move(merged), write_sequence, shared_hit->reads});
                    } else {
                        reads.insert(reads.end(), shared_hit->reads.begin(), shared_hit->reads.end());
                        memo->results.insert_or_assign(
                            key, RefreshResult{std::move(merged), write_sequence, reads});
                    }
                }
            }
            return true;
        }
        if (reusable) {
            last_reads.Reset();
            last_reads.AddAll(reads);
        }
        if (!std::ranges::all_of(descriptor_words, [&](const DescriptorWord& word) {
                return (flat[word.offset] & word.mask) == word.value;
            }) || !std::ranges::all_of(sampler_validity, [&](const auto& expected) {
                return expected.Matches(flat);
            }) || !std::ranges::all_of(image_unsupported, [&](const auto& expected) {
                return expected.Matches(flat);
            }) || !std::ranges::all_of(image_float_guards, [&](const auto& expected) {
                return expected.Matches(flat);
            }) || !std::ranges::all_of(image_guards, [&](const auto& expected) {
                return expected.Matches(flat);
            })) {
            refresh_error = "Image or sampler specialization changed";
            return false;
        }
        if (use_per_shader_memo) {
            std::scoped_lock memo_lock(memo->mu);
            if (memo->source == source && memo->results.size() < kMaxMemoEntries) {
                memo->results.insert_or_assign(
                    key, RefreshResult{std::vector<u32>(flat.begin(), flat.end()), write_sequence, reads});
            }
        }
        return true;
    };

    if (const std::uint64_t verified_prog_hash = layout->ProgramHash(); verified_prog_hash != 0) {
        const std::uint16_t verified_walk_mask = layout->InputRegMask();
        const std::size_t expected_dwords = srt.dword_count;
        srt.peek_shared_flat = [layout = *layout, verified_prog_hash, verified_walk_mask, expected_dwords](
            const MetalShaderInputMemory& memory,
            std::span<const u32, 16> registers) -> std::span<const u32> {
            if (memory.reuse_epoch == 0) return {};
            auto& cache = ThreadSharedWalkCache(memory);
            const auto write_sequence = memory.map.RendererWriteSequence();
            SharedWalkKey skey;
            const auto hash = BuildSharedWalkKey(verified_prog_hash, expected_dwords, verified_walk_mask,
                                                 registers, skey);
            auto* target_slot = &cache.Lookup(memory, write_sequence, skey, hash);
            if (target_slot->gen == cache.gen) return target_slot->WordsFor(registers);
            auto& walk_reads = target_slot->result.reads;
            walk_reads.clear();
            const SrtRecordingReader recording{memory, walk_reads};
            const auto reader = recording.Context();
            const auto flat = target_slot->Prepare(expected_dwords);
            if (!layout.Refresh(registers, reader, flat)) {
                target_slot->gen = 0;
                return {};
            }
            target_slot->gen = cache.gen;
            target_slot->key = skey;
            target_slot->result.write_sequence = write_sequence;
            cache.last_slot = target_slot;
            return flat;
        };
    } else if (!layout->ProgramKey() && srt.dword_count == SrtLayout::kUserDataDwords &&
               !constants && fetch_programs_ref.empty()) {
        // This layout is exactly the draw's inline register file.
        srt.peek_shared_flat = [](const MetalShaderInputMemory&, std::span<const u32, 16> registers)
            -> std::span<const u32> { return registers; };
    }

    if (needs_refresh_for_match) {
        stage.program.srt_prog_hash = layout->ProgramHash();
        stage.program.quick_desc_words.clear();
        stage.program.quick_desc_words.reserve(descriptor_words.size());
        for (const auto& dw : descriptor_words) {
            stage.program.quick_desc_words.push_back({dw.offset, dw.mask, dw.value});
        }
        std::uint16_t reg_mask = spec_reg_mask;
        for (const auto& ur : stage.program.user_registers) {
            if (ur.user_register < 16u) reg_mask |= static_cast<std::uint16_t>(1u << ur.user_register);
        }
        stage.program.spec_reg_mask = reg_mask;
        // A shared walk now includes the live inline descriptors as well. Hull
        // constants still need the independent guest-memory check in refresh.
        const bool zero_copy_match_ok = srt.peek_shared_flat && !constants;
        if (zero_copy_match_ok && !descriptor_words.empty()) {
            stage.program.matches_screened_flat = [checks](const MetalShaderInputMemory& memory,
                                                          const MetalGuestGraphicsProgram& program,
                                                          std::span<const u32> flat) {
                return checks->Match(memory, program, flat, nullptr);
            };
        }
        stage.program.matches_specialization = [refresh = srt.refresh, peek = srt.peek_shared_flat,
                                                dwords = srt.dword_count, checks,
                                                zero_copy_match_ok, spec_reg_mask, spec_id](
            const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& program) {
            const auto ud = program.UserData();
            const bool can_memo = memory.reuse_epoch != 0;
            std::uint64_t write_seq = 0;
            ShaderMemoryEpoch source;
            std::size_t slot_idx = 0;
            std::array<u32, 16> packed_ud;
            std::uint8_t n_ud = 0;
            std::vector<SpecMatchEntry>* spec_cache_ptr = nullptr;
            if (can_memo) {
                spec_cache_ptr = &ThreadSpecMatchCache();
                write_seq = memory.map.RendererWriteSequence();
                source = ShaderMemoryEpoch{memory};
                slot_idx = MaskedSpecHash(spec_id, spec_reg_mask, ud, packed_ud.data(), n_ud) &
                           (spec_cache_ptr->size() - 1);
                auto& e = (*spec_cache_ptr)[slot_idx];
                if (e.program_address == program.Address() &&
                    SpecMatchEntryValid(e, spec_id, source, write_seq, packed_ud.data(), n_ud)) {
                    return e.matched;
                }
            }
            if (can_memo && zero_copy_match_ok && peek) {
                const auto cached_flat = peek(memory, ud);
                if (cached_flat.size() == dwords) {
                    LastRefreshReads fetch_reads;
                    fetch_reads.Reset();
                    const bool ok =
                        std::ranges::all_of(checks->descriptors, [&](const DescriptorWord& word) {
                            const u32 val = (word.offset < 16u) ? ud[word.offset] : cached_flat[word.offset];
                            return (val & word.mask) == word.value;
                        }) &&
                        checks->Match(memory, program, cached_flat, &fetch_reads);
                    auto& e = (*spec_cache_ptr)[slot_idx];
                    e.spec_id = spec_id;
                    e.program_address = program.Address();
                    e.source = source;
                    e.write_seq = write_seq;
                    e.n_regs = n_ud;
                    if (n_ud) std::memcpy(e.vals.data(), packed_ud.data(), n_ud * sizeof(u32));
                    const bool inline_only = cached_flat.data() == ud.data();
                    const auto* ls = inline_only ? nullptr : ThreadSharedWalkCache(memory).last_slot;
                    if (inline_only) {
                        e.reads_overflow = false;
                        e.read_count = 0;
                    } else if (ls && ls->result.flat.data() == cached_flat.data() && !fetch_reads.overflow &&
                        ls->result.reads.size() + fetch_reads.count <= kSpecMatchMaxReads) {
                        e.reads_overflow = false;
                        std::uint8_t rc = 0;
                        for (const auto& r : ls->result.reads) e.reads[rc++] = r;
                        for (std::uint8_t i = 0; i < fetch_reads.count; ++i) e.reads[rc++] = fetch_reads.ranges[i];
                        e.read_count = rc;
                    } else {
                        e.reads_overflow = true;
                        e.read_count = 0;
                    }
                    e.matched = ok;
                    return ok;
                }
            }
            static thread_local std::string error;
            // Keep the scratch at its high-water size: refresh writes every word, so growing and
            // zero-filling it whenever consecutive draws alternate SRT sizes was pure memset.
            static thread_local std::vector<u32> flat_storage;
            if (flat_storage.size() < dwords) flat_storage.resize(dwords);
            const std::span<u32> flat{flat_storage.data(), dwords};
            const bool ok = refresh(memory, ud, flat, error) && checks->BuffersMatch(memory, program, flat);
            if (spec_cache_ptr) {
                auto& e = (*spec_cache_ptr)[slot_idx];
                const auto& lr = ThreadLastRefreshReads();
                e.spec_id = spec_id;
                e.program_address = program.Address();
                e.source = source;
                e.write_seq = write_seq;
                e.n_regs = n_ud;
                if (n_ud) std::memcpy(e.vals.data(), packed_ud.data(), n_ud * sizeof(u32));
                e.reads_overflow = lr.overflow;
                e.read_count = lr.overflow ? 0 : lr.count;
                for (std::uint8_t i = 0; i < e.read_count; ++i) e.reads[i] = lr.ranges[i];
                e.matched = ok;
            }
            return ok;
        };
    } else {
        std::uint16_t reg_mask = 0;
        for (const auto& ur : stage.program.user_registers) {
            if (ur.user_register < 16u) reg_mask |= static_cast<std::uint16_t>(1u << ur.user_register);
        }
        stage.program.spec_reg_mask = reg_mask;
    }
}

struct StageAttributes {
    Shader::Info::AttributeFlags loads;
    Shader::Info::AttributeFlags stores;
};

bool SetFragmentColorWriteMasks(MetalVerifiedShaderStage& stage, const MetalGraphicsState& state,
                                const Shader::HwFragmentRuntimeInfo& runtime,
                                const Shader::Info::AttributeFlags& stores, std::string& error) {
    using Shader::IR::Attribute;
    if (runtime.dual_source_blending &&
        stores.GetAny(Attribute::RenderTarget0) != stores.GetAny(Attribute::RenderTarget1)) {
        error = "Fragment dual-source blending requires both source exports";
        return false;
    }
    const AmdGpu::ColorBufferMask target_mask{state.color_target_mask};
    for (u32 slot = 0; slot < stage.color_write_masks.size(); ++slot) {
        const auto attribute = Attribute::RenderTarget0 + slot;
        const auto enabled = target_mask.GetMask(slot);
        const auto& swizzle = runtime.color_buffers[slot].swizzle;
        u32 write_mask = 0;
        if (!runtime.dual_source_blending || slot == 0) {
            for (u32 component = 0; component < 4; ++component) {
                // The exporter selects a guest source lane for each Metal output lane.
                if (stores.Get(attribute, component) && (enabled & (1u << swizzle.Map(component)))) {
                    write_mask |= 1u << component;
                }
            }
        }
        stage.color_write_masks[slot] = write_mask;
    }
    stage.color_write_mask = stage.color_write_masks[0];
    return true;
}

struct StageCacheKey {
    std::uint64_t hash = 0;
    std::uint32_t rsrc1 = 0;
    std::uint32_t rsrc2 = 0;
    std::uint32_t hw_sw = 0;
    bool operator==(const StageCacheKey&) const = default;
};

struct StageCacheKeyHash {
    std::size_t operator()(const StageCacheKey& k) const noexcept {
        std::uint64_t h = k.hash ^ ((std::uint64_t{k.rsrc1} << 32) | k.rsrc2);
        h *= 0x100000001b3ull;
        h ^= k.hw_sw;
        return static_cast<std::size_t>(h ^ (h >> 29));
    }
};

bool ReadStageBytes(std::FILE* file, off_t pos, std::span<std::byte> bytes) {
    while (!bytes.empty()) {
        const auto count = ::pread(::fileno(file), bytes.data(), bytes.size(), pos);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        pos += count;
        bytes = bytes.subspan(static_cast<std::size_t>(count));
    }
    return true;
}

struct DiskStageSpirv {
    std::shared_ptr<std::FILE> file;
    off_t offset = 0;
    std::uint32_t size_field = 0;

    bool Read(std::vector<u32>& spirv) const {
        if (size_field & stage_payload::kPacked) {
            std::vector<std::uint8_t> packed(stage_payload::PayloadBytes(size_field));
            return ReadStageBytes(file.get(), offset, std::as_writable_bytes(std::span{packed})) &&
                   stage_payload::Unpack(packed, spirv);
        }
        spirv.resize(size_field);
        return ReadStageBytes(file.get(), offset, std::as_writable_bytes(std::span{spirv}));
    }
};

struct CachedGraphicsStage {
    Shader::RuntimeInfo in_runtime{};
    u32 out_ls_stride = 0;
    std::array<u32, 16> user_data{};
    MetalVerifiedShaderStage stage{};
    StageAttributes attributes{};
    std::optional<DiskStageSpirv> disk_spirv;
    std::optional<SrtLayout> layout;
    mutable std::once_flag raster_effects_checked;
    mutable bool raster_only = false;

    // The stage becomes visible to other readers before the append
    // finishes. Publish its identity once, without mutating that stage.
    std::array<std::uint64_t, 2> appended_id{};
    std::atomic_bool appended{false};

    std::array<std::uint64_t, 2> Specialization() const {
        return appended.load(std::memory_order_acquire) ? appended_id : stage.program.disk_specialization;
    }

    // Analyze only a selected, materialized stage. The on-disk entry keeps
    // its original exact guards, even if a race replay selects it first.
    mutable std::once_flag loop_checked;
    struct LoopExtent {
        std::size_t slot = 0;
        std::shared_ptr<const MetalShaderBufferExtent> extent;
    };
    mutable std::array<LoopExtent, 2> loop_extents{};
    void AttachLoopExtent(MetalVerifiedShaderStage& selected) const {
        static const bool enabled = [] {
            const auto* value = std::getenv("ARMGT_METAL_LOOP_BOUNDS");
            return value && std::strcmp(value, "1") == 0;
        }();
        if (!enabled || in_runtime.sw_stage != Shader::SwStage::Fragment ||
            !selected.srt || !selected.srt->flat_buffer) return;
        std::call_once(loop_checked, [&] {
            const auto& flat = *selected.srt->flat_buffer;
            using Mode = MetalVerifiedShaderBuffer::AddressMode;
            // The same loop may read a V# and a scalar pointer. Limit work to
            // one of each and keep their guards and proven sizes independent.
            std::array<std::optional<std::size_t>, 2> slots{};
            for (std::size_t slot = 0; slot < selected.buffers.size(); ++slot) {
                const auto& source = selected.buffers[slot];
                const auto& ml = source.fast_multi_load;
                if (!source.fast_graphics || source.writable || source.swizzled || source.stride ||
                    !source.relaxed_bounds || source.null_descriptor || source.read_extent ||
                    source.kind != MetalVerifiedShaderBuffer::Kind::Guest || !ml) continue;
                const bool scalar = source.fast_address_mode == Mode::ScalarPointer;
                if (!scalar && ((ml->load_mask & 4u) || ml->immediates[2] != UINT32_MAX)) continue;
                if (!slots[scalar]) slots[scalar] = slot;
                if (slots[0] && slots[1]) break;
            }
            if (!slots[0] && !slots[1]) return;
            std::array<MetalShaderLoopTarget, 2> targets{};
            std::size_t count = 0;
            for (const auto slot : slots) {
                if (!slot) continue;
                const auto& source = selected.buffers[*slot];
                loop_extents[count].slot = *slot;
                targets[count++] = {source.descriptor_set, source.descriptor_binding};
            }
            ProveMetalShaderLoopReadExtents(selected.program.spirv.Get(), std::span{targets}.first(count),
                flat.descriptor_set, flat.descriptor_binding, selected.srt->dword_count);
            for (std::size_t i = 0; i < count; ++i) {
                if (targets[i].extent) loop_extents[i].extent =
                    std::make_shared<const MetalShaderBufferExtent>(std::move(*targets[i].extent));
            }
        });
        for (const auto& bound : loop_extents) {
            if (bound.extent) selected.buffers[bound.slot].read_extent = bound.extent;
        }
    }

    bool VerifyCachedImageEffects(const MetalGuestGraphicsProgram& guest, const MetalGuestShader& binary,
                                  const MetalShaderInputMemory& memory, const std::vector<u32>& words) const {
        // Older entries classified all image sampling as a potential side effect.
        // Limit the extra compile to short fragment programs. A long shader can
        // cost an entire frame to recompile and retains its conservative flags.
        constexpr std::size_t max_recheck_words = 256;
        if (in_runtime.hw_stage != Shader::HwStage::Fragment ||
            in_runtime.sw_stage != Shader::SwStage::Fragment || stage.images.empty() ||
            binary.code.size() > max_recheck_words) return false;

        // Each disk entry pins one specialization. Use the same IR proof as a
        // cold compile, since unbound storage writes can be absent from SPIR-V.
        std::call_once(raster_effects_checked, [&] {
            try {
                GcnCompileMemoryScope scope(ReadShaderMemory(memory));
                const Common::RecoverableScope recoverable;
                auto runtime = in_runtime;
                Shader::Info info(runtime.hw_stage, runtime.sw_stage, {guest.UserData(), binary.code, binary.hash});
                info.pgm_base = guest.Address();
                std::string error;
                bool only_raster = false;
                const auto emitted = EmitNativeGcnStage(info, runtime, binary.code, error, true, nullptr,
                                                        &only_raster);
                raster_only = only_raster && !scope.FailedAddress() && !emitted.empty() && emitted == words;
            } catch (const std::exception&) {
                // Failure to revalidate leaves the original cache entry usable.
            }
        });
        return raster_only;
    }
};

struct DiskStageRecord {
    std::uint64_t offset;
    std::uint32_t size;
    StageCacheKey key;
    bool allow_packed;
};

using GraphicsStageCandidates = std::vector<std::shared_ptr<const CachedGraphicsStage>>;

struct DiskStageBucket {
    std::shared_ptr<std::FILE> file;
    std::vector<DiskStageRecord> records;
    std::once_flag load;
    GraphicsStageCandidates stages;
};

struct GraphicsStageCache {
    // In-memory stages compiled this run. Disk index entries are only offsets, so they get their
    // own (much larger) budget: sharing one cap let a full index block every new stage from being
    // cached or persisted, freezing the disk cache at its oldest content.
    static constexpr std::size_t kMaxTotal = 32768;
    static constexpr std::size_t kMaxIndexed = 262144;
    static constexpr std::size_t kMaxNewVariants = 256;
    // Keep at least the previous 32 variants for large stages. Small
    // descriptor specializations can share a bounded per-key byte budget.
    static constexpr std::size_t kMinVariants = 32;
    static constexpr std::size_t kMaxVariants = 512;
    static constexpr std::size_t kVariantBytes = 4u << 20;
    static constexpr std::uint32_t kDiskMagic = 0x47434E35u; // 'GCN5'
    static constexpr std::uint32_t kPackedMagic = 0x47434E36u; // 'GCN6'
    std::uint32_t disk_magic = kDiskMagic;
    mutable std::shared_mutex mutex;
    std::mutex disk_mutex;
    std::filesystem::path disk_path;
    std::optional<std::uint64_t> disk_limit;
    bool disk_writable = false;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> disk_append_file{nullptr, &std::fclose};
    std::unordered_map<StageCacheKey, GraphicsStageCandidates, StageCacheKeyHash> buckets;
    std::unordered_map<StageCacheKey, std::shared_ptr<DiskStageBucket>, StageCacheKeyHash> disk_buckets;
    std::size_t total = 0;
    std::size_t indexed_records = 0;
    std::atomic<std::uint64_t> hits{0};
    std::atomic<std::uint64_t> misses{0};
};

GraphicsStageCache& GetGraphicsStageCache() {
    static GraphicsStageCache cache;
    return cache;
}

// A record may move when a bounded stage file is compacted. Identify its
// two resident spans without fetching rejected candidates' SPIR-V, which
// has a separate two-word Metal identity. This does not change the file.
using SpecializationId = std::array<std::uint64_t, 2>;

// Size, fixed fields and both word counts precede the variable payloads.
// Once even this prefix no longer fits, avoid compressing new stages on
// the submission thread. A smaller stage may still fit after a large miss.
constexpr std::size_t kMinimumStageRecord = 3 * sizeof(std::uint32_t) + sizeof(StageCacheKey) +
    sizeof(CachedGraphicsStage::in_runtime) + sizeof(CachedGraphicsStage::out_ls_stride) +
    sizeof(CachedGraphicsStage::user_data) + sizeof(CachedGraphicsStage::attributes);

// Marks shaders translated with a separate input for the first corner. Records from before that are
// translated again. armGT up to 0.3.16 would load these shaders without the vertex output they need, so
// their records end with an extra byte, which it rejects.
constexpr std::uint8_t kFirstCornerFlag = 64u;
std::uint8_t CornerFlags(std::span<const u32> gcn) { return FragmentFirstCornerParams(gcn) ? kFirstCornerFlag : 0u; }

SpecializationId SerializeGraphicsStageEntry(std::vector<std::uint8_t>& out, const StageCacheKey& key,
                                             const CachedGraphicsStage& entry, const StageClosureSpec& spec,
                                             const MetalShaderWords& code, bool allow_packed) {
    const auto w = [&](const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };
    const auto wpod = [&](const auto& v) { w(&v, sizeof(v)); };
    const auto wu32 = [&](std::uint32_t v) { wpod(v); };
    wpod(key);
    wpod(entry.in_runtime);
    wpod(entry.out_ls_stride);
    wpod(entry.user_data);
    wpod(entry.attributes);

    const auto& st = entry.stage;
    wu32(static_cast<std::uint32_t>(st.program.gcn.size()));
    if (!st.program.gcn.empty()) w(st.program.gcn.data(), st.program.gcn.size() * sizeof(u32));
    const auto prefix = out.size() + sizeof(std::uint32_t);
    const auto packed = allow_packed ? stage_payload::Pack(code.Get()) : std::vector<std::uint8_t>{};
    if (packed.empty()) {
        wu32(static_cast<std::uint32_t>(code.size()));
        if (!code.empty()) w(code.data(), code.size() * sizeof(u32));
    } else {
        wu32(stage_payload::kPacked | static_cast<std::uint32_t>(packed.size()));
        w(packed.data(), packed.size());
    }
    const auto tail = out.size();
    wpod(st.program.resources1);
    wpod(st.program.resources2);
    const std::uint8_t has_orb = st.program.orb_hash.has_value() ? 1u : 0u;
    wpod(has_orb);
    if (has_orb) wpod(*st.program.orb_hash);
    wu32(static_cast<std::uint32_t>(st.program.user_registers.size()));
    for (const auto& r : st.program.user_registers) wpod(r);

    const std::uint8_t sflags = (st.bind_shadgt_aux_data ? 1u : 0u) |
                                (st.has_only_raster_effects ? 2u : 0u) |
                                (st.srt.has_value() ? 4u : 0u) |
                                (st.srt && st.srt->flat_buffer ? 8u : 0u) | CornerFlags(st.program.gcn);
    wpod(sflags);
    if (st.srt) {
        wu32(static_cast<std::uint32_t>(st.srt->dword_count));
        if (st.srt->flat_buffer) {
            const auto& fb = *st.srt->flat_buffer;
            wpod(fb.descriptor_set);
            wpod(fb.descriptor_binding);
            const std::uint8_t has_idx = fb.shader_buffer_index.has_value() ? 1u : 0u;
            wpod(has_idx);
            if (has_idx) wpod(*fb.shader_buffer_index);
        }
    }

    wu32(static_cast<std::uint32_t>(st.buffers.size()));
    for (const auto& b : st.buffers) {
        wpod(b.descriptor_set);
        wpod(b.descriptor_binding);
        wpod(b.descriptor_dword);
        wpod(b.stride);
        wpod(b.control_word);
        const std::uint8_t has_idx = b.shader_buffer_index.has_value() ? 1u : 0u;
        wpod(has_idx);
        if (has_idx) wpod(*b.shader_buffer_index);
        const std::uint8_t bflags = (b.writable ? 1u : 0u) | (b.relaxed_bounds ? 2u : 0u) |
                                    (b.null_descriptor ? 4u : 0u) | (b.swizzled ? 8u : 0u);
        wpod(bflags);
        const std::uint8_t bkind = static_cast<std::uint8_t>(b.kind);
        wpod(bkind);
    }

    wu32(static_cast<std::uint32_t>(st.images.size()));
    for (const auto& img : st.images) {
        wpod(img.descriptor_set);
        wpod(img.descriptor_binding);
        wpod(img.descriptor_dword);
        wpod(img.format);
        wpod(img.type);
        const std::uint8_t iflags = (img.shader_image_index ? 1u : 0u) | (img.allow_null ? 2u : 0u) |
                                    (img.writable ? 4u : 0u) | (img.convert_cube_to_2d_array ? 8u : 0u) |
                                    (img.sampled_layer_prefix ? 16u : 0u) | (img.multi_load ? 32u : 0u) |
                                    (img.dynamic_float_format ? 64u : 0u);
        wpod(iflags);
        if (img.shader_image_index) wpod(*img.shader_image_index);
        if (img.sampled_layer_prefix) wpod(*img.sampled_layer_prefix);
        if (img.multi_load) wpod(*img.multi_load);
    }

    wu32(static_cast<std::uint32_t>(st.samplers.size()));
    for (const auto& smp : st.samplers) {
        wpod(smp.descriptor_set);
        wpod(smp.descriptor_binding);
        const std::uint8_t s_inline = std::holds_alternative<std::array<u32, 4>>(smp.source) ? 1u : 0u;
        const std::uint8_t s_f = s_inline | (smp.depth_comparison ? 2u : 0u) |
                                 (smp.lowered_2d_addressing ? 4u : 0u);
        wpod(s_f);
        if (s_inline) wpod(std::get<std::array<u32, 4>>(smp.source));
        else wpod(std::get<u32>(smp.source));
    }

    // Closure spec
    const std::uint8_t cflags = (spec.layout ? 1u : 0u) | (spec.constants ? 2u : 0u);
    wpod(cflags);
    if (spec.layout) spec.layout->Serialize(out);
    if (spec.constants) {
        const std::uint8_t has_ptr = spec.constants->pointer_register ? 1u : 0u;
        wpod(has_ptr);
        if (has_ptr) wpod(*spec.constants->pointer_register);
        wpod(spec.constants->descriptor_dword);
        wpod(spec.constants->words);
    }
    wu32(static_cast<std::uint32_t>(spec.descriptor_words.size()));
    for (const auto& dw : spec.descriptor_words) wpod(dw);
    wu32(static_cast<std::uint32_t>(spec.sampler_validity.size()));
    for (const auto& sv : spec.sampler_validity) wpod(sv);
    wu32(static_cast<std::uint32_t>(spec.image_unsupported.size()));
    for (const auto& iu : spec.image_unsupported) wpod(iu);
    wu32(static_cast<std::uint32_t>(spec.image_float_guards.size()));
    for (const auto& ig : spec.image_float_guards) wpod(ig);
    wu32(static_cast<std::uint32_t>(spec.fetch_programs.size()));
    for (const auto& fp : spec.fetch_programs) {
        wpod(fp.pointer_register);
        wu32(static_cast<std::uint32_t>(fp.bytes.size()));
        if (!fp.bytes.empty()) w(fp.bytes.data(), fp.bytes.size());
    }
    wu32(static_cast<std::uint32_t>(spec.buffer_specs.size()));
    for (const auto& bs : spec.buffer_specs) {
        wpod(bs.stage_buffer_index);
        wpod(bs.resource);
        const std::uint8_t bf = (bs.graphics ? 1u : 0u) | (bs.prefix ? 2u : 0u);
        wpod(bf);
        if (bs.prefix) {
            wpod(bs.prefix->byte_size);
            wu32(static_cast<std::uint32_t>(bs.prefix->flat_words.size()));
            for (const auto& fw : bs.prefix->flat_words) wpod(fw);
        }
    }
    if (sflags & kFirstCornerFlag) wpod(kFirstCornerFlag);
    return {XXH3_64bits(out.data(), prefix), XXH3_64bits(out.data() + tail, out.size() - tail)};
}

bool DeserializeGraphicsStageEntry(const DiskStageRecord& record, StageCacheKey& key,
                                   CachedGraphicsStage& entry, const std::shared_ptr<std::FILE>& file,
                                   std::vector<std::uint8_t>& buf) {
    // The disk layout is header, GCN, SPIR-V, specialization metadata. Read small
    // records whole. For large ones read the header and metadata without fetching
    // megabytes of translated instructions for every rejected candidate.
    const auto record_offset = static_cast<off_t>(record.offset);
    std::uint32_t stored_size = 0;
    if (!ReadStageBytes(file.get(), record_offset - static_cast<off_t>(sizeof(stored_size)),
                        std::as_writable_bytes(std::span{&stored_size, 1})) || stored_size != record.size) return false;
    buf.resize(std::min<std::size_t>(record.size, 16 * 1024));
    if (!ReadStageBytes(file.get(), record_offset, std::as_writable_bytes(std::span{buf}))) return false;
    std::size_t off = 0;
    const auto r = [&](void* dst, std::size_t n) -> bool {
        if (off > buf.size() || n > buf.size() - off) return false;
        std::memcpy(dst, buf.data() + off, n);
        off += n;
        return true;
    };
    const auto rpod = [&](auto& v) -> bool { return r(&v, sizeof(v)); };
    if (!rpod(key) || !rpod(entry.in_runtime) || !rpod(entry.out_ls_stride) ||
        !rpod(entry.user_data) || !rpod(entry.attributes)) {
        return false;
    }
    auto& st = entry.stage;
    std::uint32_t n = 0;
    if (!rpod(n) || n > 65536) return false;
    const auto prefix_size = off + n * sizeof(u32) + sizeof(std::uint32_t);
    if (prefix_size > record.size) return false;
    if (prefix_size > buf.size()) {
        const auto start = buf.size();
        buf.resize(prefix_size);
        if (!ReadStageBytes(file.get(), record_offset + static_cast<off_t>(start),
                            std::as_writable_bytes(std::span{buf}.subspan(start)))) return false;
    }
    std::vector<u32> gcn(n);
    if (n && !r(gcn.data(), n * sizeof(u32))) return false;
    st.program.gcn = std::move(gcn);
    if (!rpod(n) || (!record.allow_packed && (n & stage_payload::kPacked))) return false;
    const auto instruction_bytes = stage_payload::PayloadBytes(n);
    if (!instruction_bytes || instruction_bytes > record.size - off) return false;
    // Specialization tests inspect GCN, registers and descriptors. Only the matching
    // variant needs its translated instructions in the renderer.
    entry.disk_spirv.emplace(DiskStageSpirv{file, record_offset + static_cast<off_t>(off), n});
    const auto header_hash = XXH3_64bits(buf.data(), off);
    off += instruction_bytes;
    if (buf.size() < record.size) {
        buf.resize(record.size - off);
        if (!ReadStageBytes(file.get(), record_offset + static_cast<off_t>(off),
                            std::as_writable_bytes(std::span{buf}))) return false;
        off = 0;
    }
    st.program.disk_specialization = {header_hash, XXH3_64bits(buf.data() + off, buf.size() - off)};
    if (!rpod(st.program.resources1) || !rpod(st.program.resources2)) return false;
    std::uint8_t has_orb = 0;
    if (!rpod(has_orb)) return false;
    if (has_orb) {
        std::uint64_t oh = 0;
        if (!rpod(oh)) return false;
        st.program.orb_hash = oh;
    }
    if (!rpod(n) || n > 64) return false;
    st.program.user_registers.resize(n);
    for (auto& ur : st.program.user_registers) {
        if (!rpod(ur)) return false;
    }

    std::uint8_t sflags = 0;
    if (!rpod(sflags) || (sflags & kFirstCornerFlag) != CornerFlags(st.program.gcn)) return false;
    st.bind_shadgt_aux_data = (sflags & 1u) != 0;
    st.has_only_raster_effects = (sflags & 2u) != 0;
    if (sflags & 4u) {
        auto& srt = st.srt.emplace();
        std::uint32_t dws = 0;
        if (!rpod(dws)) return false;
        srt.dword_count = dws;
        if (sflags & 8u) {
            MetalVerifiedShaderSrt::Binding fb{};
            std::uint8_t has_idx = 0;
            if (!rpod(fb.descriptor_set) || !rpod(fb.descriptor_binding) || !rpod(has_idx)) return false;
            if (has_idx) {
                std::uint32_t idx = 0;
                if (!rpod(idx)) return false;
                fb.shader_buffer_index = idx;
            }
            srt.flat_buffer = fb;
        }
    }

    if (!rpod(n) || n > 256) return false;
    st.buffers.resize(n);
    for (auto& b : st.buffers) {
        std::uint8_t has_idx = 0, bflags = 0, bkind = 0;
        if (!rpod(b.descriptor_set) || !rpod(b.descriptor_binding) || !rpod(b.descriptor_dword) ||
            !rpod(b.stride) || !rpod(b.control_word) || !rpod(has_idx)) return false;
        if (has_idx) {
            std::uint32_t idx = 0;
            if (!rpod(idx)) return false;
            b.shader_buffer_index = idx;
        }
        if (!rpod(bflags) || !rpod(bkind)) return false;
        b.writable = (bflags & 1u) != 0;
        b.relaxed_bounds = (bflags & 2u) != 0;
        b.null_descriptor = (bflags & 4u) != 0;
        b.swizzled = (bflags & 8u) != 0;
        b.kind = static_cast<MetalVerifiedShaderBuffer::Kind>(bkind);
    }

    if (!rpod(n) || n > 256) return false;
    st.images.resize(n);
    for (auto& img : st.images) {
        std::uint8_t iflags = 0;
        if (!rpod(img.descriptor_set) || !rpod(img.descriptor_binding) || !rpod(img.descriptor_dword) ||
            !rpod(img.format) || !rpod(img.type) || !rpod(iflags)) return false;
        img.allow_null = (iflags & 2u) != 0;
        img.writable = (iflags & 4u) != 0;
        img.convert_cube_to_2d_array = (iflags & 8u) != 0;
        img.dynamic_float_format = (iflags & 64u) != 0;
        if (iflags & 1u) { std::uint32_t v = 0; if (!rpod(v)) return false; img.shader_image_index = v; }
        if (iflags & 16u) { std::uint32_t v = 0; if (!rpod(v)) return false; img.sampled_layer_prefix = v; }
        if (iflags & 32u) { MetalVerifiedShaderImage::MultiLoad ml{}; if (!rpod(ml)) return false; img.multi_load = ml; }
    }

    if (!rpod(n) || n > 256) return false;
    st.samplers.resize(n);
    for (auto& smp : st.samplers) {
        std::uint8_t sf = 0;
        if (!rpod(smp.descriptor_set) || !rpod(smp.descriptor_binding) || !rpod(sf)) return false;
        smp.depth_comparison = (sf & 2u) != 0;
        smp.lowered_2d_addressing = (sf & 4u) != 0;
        if (sf & 1u) {
            std::array<u32, 4> arr{};
            if (!rpod(arr)) return false;
            smp.source = arr;
        } else {
            u32 off_w = 0;
            if (!rpod(off_w)) return false;
            smp.source = off_w;
        }
    }

    StageClosureSpec spec;
    std::uint8_t cflags = 0;
    if (!rpod(cflags)) return false;
    if (cflags & 1u) {
        auto lay = SrtLayout::Deserialize(buf, off);
        if (!lay) return false;
        spec.layout = *lay;
    }
    if (cflags & 2u) {
        TessellationConstants tc{};
        std::uint8_t has_ptr = 0;
        if (!rpod(has_ptr)) return false;
        if (has_ptr) { std::uint32_t pr = 0; if (!rpod(pr)) return false; tc.pointer_register = pr; }
        if (!rpod(tc.descriptor_dword) || !rpod(tc.words)) return false;
        spec.constants = tc;
    }
    if (!rpod(n) || n > 4096) return false;
    spec.descriptor_words.resize(n);
    for (auto& dw : spec.descriptor_words) if (!rpod(dw)) return false;
    if (!rpod(n) || n > 512) return false;
    spec.sampler_validity.resize(n);
    for (auto& sv : spec.sampler_validity) if (!rpod(sv)) return false;
    // Reject legacy records missing a bit needed to reconstruct an emulated
    // transform. Other axes can still use the compact native-mode guard.
    for (const auto& sampler : spec.sampler_validity) {
        if (sampler.has_emulated_clamp &&
            std::ranges::none_of(spec.descriptor_words, [&](const DescriptorWord& word) {
                return word.offset == sampler.offset && HasSamplerClampGuard(word);
            })) return false;
    }
    if (!rpod(n) || n > 512) return false;
    spec.image_unsupported.resize(n);
    for (auto& iu : spec.image_unsupported) if (!rpod(iu)) return false;
    if (!rpod(n) || n > 512) return false;
    spec.image_float_guards.resize(n);
    for (auto& ig : spec.image_float_guards) if (!rpod(ig)) return false;
    if (!rpod(n) || n > 64) return false;
    spec.fetch_programs.resize(n);
    for (auto& fp : spec.fetch_programs) {
        std::uint32_t bsz = 0;
        if (!rpod(fp.pointer_register) || !rpod(bsz) || bsz > GcnCompileMemoryScope::kMaxFetchBytes) return false;
        fp.bytes.resize(bsz);
        if (bsz && !r(fp.bytes.data(), bsz)) return false;
    }
    if (!rpod(n) || n > 256) return false;
    spec.buffer_specs.resize(n);
    for (auto& bs : spec.buffer_specs) {
        std::uint8_t bf = 0;
        if (!rpod(bs.stage_buffer_index) || !rpod(bs.resource) || !rpod(bf)) return false;
        bs.graphics = (bf & 1u) != 0;
        if (bf & 2u) {
            MetalShaderBufferExtent ext{};
            std::uint32_t fn = 0;
            if (!rpod(ext.byte_size) || !rpod(fn) || fn > 4096) return false;
            ext.flat_words.resize(fn);
            for (auto& fw : ext.flat_words) if (!rpod(fw)) return false;
            bs.prefix = std::move(ext);
        }
    }
    std::uint8_t last = 0;
    if ((sflags & kFirstCornerFlag) && (!rpod(last) || last != kFirstCornerFlag)) return false;
    if (off != buf.size()) return false;
    entry.layout = spec.layout;
    AttachStageClosures(st, spec);
    return true;
}

GraphicsStageCandidates GraphicsCandidatesFor(const StageCacheKey& key) {
    auto& cache = GetGraphicsStageCache();
    GraphicsStageCandidates candidates;
    std::shared_ptr<DiskStageBucket> disk;
    {
        std::shared_lock lock(cache.mutex);
        if (const auto it = cache.buckets.find(key); it != cache.buckets.end()) candidates = it->second;
        const auto pending = cache.disk_buckets.find(key);
        if (pending == cache.disk_buckets.end()) return candidates;
        disk = pending->second;
    }
    std::call_once(disk->load, [&] {
        std::vector<std::uint8_t> payload;
        for (const auto& record : disk->records) {
            StageCacheKey actual{};
            auto stage = std::make_shared<CachedGraphicsStage>();
            if (DeserializeGraphicsStageEntry(record, actual, *stage, disk->file, payload) && actual == key) {
                disk->stages.push_back(std::move(stage));
            }
        }
        disk->file.reset();
    });
    candidates.insert(candidates.begin(), disk->stages.begin(), disk->stages.end());
    return candidates;
}

void AppendGraphicsStageToDisk(const StageCacheKey& key, const CachedGraphicsStage& entry,
                               const StageClosureSpec& spec, MetalVerifiedShaderProgram& program) {
    auto& cache = GetGraphicsStageCache();
    std::unique_lock dlock(cache.disk_mutex);
    if (!cache.disk_writable) return;
    const auto magic = cache.disk_magic;
    dlock.unlock();
    std::vector<std::uint8_t> payload;
    payload.reserve(4096);
    const auto identity = SerializeGraphicsStageEntry(payload, key, entry, spec, program.spirv,
                                                       magic == GraphicsStageCache::kPackedMagic);
    if (payload.empty() || payload.size() > 16u * 1024u * 1024u) return;
    dlock.lock();
    if (!cache.disk_writable || magic != cache.disk_magic) return;
    if (!cache.disk_append_file) {
        cache.disk_append_file.reset(std::fopen(cache.disk_path.c_str(), "ab"));
        auto* file = cache.disk_append_file.get();
        if (!file || ::flock(::fileno(file), LOCK_EX | LOCK_NB) != 0 ||
            ::fseeko(file, 0, SEEK_END) != 0) {
            cache.disk_writable = false;
            cache.disk_append_file.reset();
            return;
        }
        if (::ftello(file) == 0) {
            if (std::fwrite(&magic, sizeof(magic), 1, file) != 1) {
                cache.disk_writable = false;
                return;
            }
        }
    }
    auto* file = cache.disk_append_file.get();
    const auto sz = static_cast<std::uint32_t>(payload.size());
    bool space_for_next = true;
    if (cache.disk_limit) {
        const auto start = ::ftello(file);
        if (start < 0) return;
        if (!FitsStageFile(*cache.disk_limit, start, sizeof(sz) + sz)) {
            cache.disk_writable = FitsStageFile(*cache.disk_limit, start, kMinimumStageRecord);
            return;
        }
        space_for_next = FitsStageFile(*cache.disk_limit, start + sizeof(sz) + sz, kMinimumStageRecord);
    }
    const bool saved = std::fwrite(&sz, sizeof(sz), 1, file) == 1 &&
                       std::fwrite(payload.data(), 1, sz, file) == sz && std::fflush(file) == 0;
    if (saved) program.disk_specialization = identity;
    cache.disk_writable = saved && space_for_next;
}

std::optional<MetalVerifiedShaderStage> CompileGraphicsStage(
    const MetalGuestGraphicsProgram& guest, MetalGuestShader binary, Shader::RuntimeInfo& runtime,
    const MetalShaderInputMemory& memory, std::string& error, StageAttributes* attributes = nullptr,
    Shader::Backend::SPIRV::GeometryComputeConfig* geometry = nullptr) {
    SetGcnStageResources(runtime, DecodeGcnProgramResources(guest.Resources1(), guest.Resources2()));
    if (runtime.props.num_user_data > guest.UserData().size()) {
        error = "Program declares more than 16 user registers";
        return {};
    }
    const bool cacheable = (geometry == nullptr && runtime.hw_stage != Shader::HwStage::Geometry);
    const Shader::RuntimeInfo in_runtime = runtime;
    const StageCacheKey cache_key{
        binary.hash, guest.Resources1(), guest.Resources2(),
        // Earlier domain entries had no representation for lane-indexed T#s.
        (runtime.sw_stage == Shader::SwStage::TessellationEval ? 1u << 16 : 0u) |
            (static_cast<std::uint32_t>(runtime.hw_stage) << 8) | static_cast<std::uint32_t>(runtime.sw_stage),
    };
    if (cacheable) {
        const auto candidates = GraphicsCandidatesFor(cache_key);
        std::array<std::uint32_t, 4> rejected{}; // runtime, code, user registers, specialization
        std::string reject_reason;
        if (!candidates.empty()) {
            // Use reuse_epoch=0 during specialization check so worker threads never race
            // on per-stage single-threaded RefreshMemo/SpecMatchMemo caches.
            const MetalShaderInputMemory check_memory = memory.fast_read_fn
                ? MetalShaderInputMemory(memory.map, memory.fast_read_fn, memory.fast_read_ctx, 0, 0)
                : MetalShaderInputMemory(memory.map, memory.read, 0, 0);
            // A lookup can scan hundreds of specializations of the same
            // shader. Share a walk only within this draw on this worker,
            // using the immutable interned program rather than a hash alone.
            const void* walk = nullptr;
            std::vector<u32> flat;
            std::uint64_t mapping = 0, writes = 0;
            const auto matches = [&](const CachedGraphicsStage& candidate) {
                const auto& program = candidate.stage.program;
                if (!program.matches_specialization) return true;
                const auto& layout = candidate.layout;
                if (candidates.size() < 2 || !layout || !layout->ProgramKey() ||
                    !program.matches_screened_flat) {
                    return program.matches_specialization(check_memory, guest);
                }
                if (walk != layout->ProgramKey() || flat.size() != layout->FlatDwordCount() ||
                    mapping != memory.map.MappingGeneration() ||
                    writes != memory.map.RendererWriteSequence()) {
                    walk = nullptr;
                    mapping = memory.map.MappingGeneration();
                    writes = memory.map.RendererWriteSequence();
                    flat.resize(layout->FlatDwordCount());
                    if (!layout->Refresh(guest.UserData(), ReadShaderMemory(check_memory), flat)) return false;
                    walk = layout->ProgramKey();
                }
                for (const auto& word : program.quick_desc_words) {
                    if (word.offset >= flat.size() || (flat[word.offset] & word.mask) != word.value) return false;
                }
                return program.matches_screened_flat(check_memory, guest, flat);
            };
            for (const auto& cand : candidates) {
                if (!(cand->in_runtime == in_runtime)) { ++rejected[0]; continue; }
                if (cand->stage.program.gcn != binary.code) { ++rejected[1]; continue; }
                const auto ud = guest.UserData();
                if (!std::ranges::all_of(cand->stage.program.user_registers, [&](const auto& reg) {
                        return reg.user_register < ud.size() && (ud[reg.user_register] & reg.mask) == reg.value;
                    })) {
                    ++rejected[2];
                    continue;
                }
                const bool matched = matches(*cand);
                if (!matched) {
                    ++rejected[3];
                    static const bool s_trace_reason = std::getenv("ARMGT_TRACE_SPEC") != nullptr;
                    if (s_trace_reason && reject_reason.empty() && cand->stage.srt && cand->stage.srt->refresh) {
                        std::vector<std::uint32_t> flat(cand->stage.srt->dword_count);
                        std::string why;
                        reject_reason = cand->stage.srt->refresh(check_memory, guest.UserData(), flat, why)
                            ? std::string("refresh-ok(buffers/fetch)") : why;
                    }
                }
                if (matched) {
                    MetalVerifiedShaderStage copy = cand->stage;
                    if (cand->disk_spirv) {
                        std::vector<u32> words;
                        if (!cand->disk_spirv->Read(words)) continue;
                        if (MissesUsedBuffer(words, copy)) {
                            // Saved by an older version. The complete stage built now replaces it.
                            static std::atomic<std::uint32_t> replaced{0};
                            if (replaced.fetch_add(1, std::memory_order_relaxed) < 8) {
                                std::fprintf(stderr, "[armgt-gcn-cache] Replacing an incomplete saved shader (%#llx)\n",
                                             static_cast<unsigned long long>(guest.Address()));
                            }
                            continue;
                        }
                        if (!copy.has_only_raster_effects) {
                            copy.has_only_raster_effects = cand->VerifyCachedImageEffects(guest, binary, memory, words);
                        }
                        copy.program.spirv = std::move(words);
                    } else {
                        copy.program.disk_specialization = cand->Specialization();
                        copy.program.spirv.PinCachedSource();
                    }
                    cand->AttachLoopExtent(copy);
                    copy.binding_lookup_cache.reset();
                    const auto h = GetGraphicsStageCache().hits.fetch_add(1, std::memory_order_relaxed) + 1;
                    if (h == 100 || (h % 1000) == 0) {
                        std::fprintf(stderr, "[armgt-gcn-cache] stats hits=%llu misses=%llu\n",
                                     static_cast<unsigned long long>(h),
                                     static_cast<unsigned long long>(GetGraphicsStageCache().misses.load(std::memory_order_relaxed)));
                    }
                    if (runtime.sw_stage == Shader::SwStage::TessellationControl) {
                        runtime.sw.tcs.ls_stride = cand->out_ls_stride;
                    }
                    if (attributes) *attributes = cand->attributes;
                    return copy;
                }
            }
        }
        if (static const bool s_trace_spec = std::getenv("ARMGT_TRACE_SPEC") != nullptr;
            s_trace_spec && !candidates.empty()) {
            static std::atomic<std::uint32_t> s_miss_lines{0};
            if (s_miss_lines.fetch_add(1, std::memory_order_relaxed) < 2000) {
                std::fprintf(stderr, "[spec-miss] stage=%u code=%016llx cands=%zu rej_runtime=%u rej_code=%u rej_ureg=%u rej_spec=%u why=%s\n",
                             static_cast<unsigned>(runtime.hw_stage), static_cast<unsigned long long>(binary.hash),
                             candidates.size(), rejected[0], rejected[1], rejected[2], rejected[3],
                             reject_reason.empty() ? "-" : reject_reason.c_str());
            }
        }
        GetGraphicsStageCache().misses.fetch_add(1, std::memory_order_relaxed);
    }
    GcnCompileMemoryScope scope(ReadShaderMemory(memory));
    try {
        const Common::RecoverableScope recoverable;
        Shader::Info info(runtime.hw_stage, runtime.sw_stage, {guest.UserData(), binary.code, binary.hash});
        info.pgm_base = guest.Address();
        MetalVerifiedShaderStage stage;
        auto spirv = EmitNativeGcnStage(info, runtime, binary.code, error, true, geometry,
                                        &stage.has_only_raster_effects);
        if (!scope.FailedAddress() && !spirv.empty()) {
            stage.program = {std::move(binary.code), std::move(spirv), guest.Resources1(),
                             guest.Resources2(), binary.hash, {}};
            StageClosureSpec spec;
            if (SetStageBindings(stage, info, scope, error, &memory.map, false, cacheable ? &spec : nullptr)) {
                const StageAttributes attrs{info.loads, info.stores};
                if (attributes) *attributes = attrs;
                const auto complete = [&] {
                    const auto words = stage.program.spirv.Get();
                    return !MissesUsedBuffer(words, stage);
                };
                if (cacheable && complete()) {
                    auto entry = std::make_shared<CachedGraphicsStage>();
                    entry->in_runtime = in_runtime;
                    entry->out_ls_stride = runtime.sw_stage == Shader::SwStage::TessellationControl
                        ? runtime.sw.tcs.ls_stride : 0u;
                    std::ranges::copy(guest.UserData(), entry->user_data.begin());
                    entry->stage = stage;
                    if (LowMemoryMode()) entry->stage.program.spirv = stage.program.spirv.CacheCopy();
                    entry->stage.binding_lookup_cache.reset();
                    entry->attributes = attrs;
                    entry->layout = spec.layout;
                    bool inserted = false;
                    {
                        auto& cache = GetGraphicsStageCache();
                        std::unique_lock lock(cache.mutex);
                        if (cache.total < GraphicsStageCache::kMaxTotal) {
                            auto& bucket = cache.buckets[cache_key];
                            if (bucket.size() < GraphicsStageCache::kMaxNewVariants) {
                                bucket.push_back(entry);
                                ++cache.total;
                                inserted = true;
                            }
                        }
                    }
                    // The disk format stores ordinary SRT walks only.
                    if (inserted && scope.ImageTables().empty()) {
                        AppendGraphicsStageToDisk(cache_key, *entry, spec, stage.program);
                        if (stage.program.disk_specialization != SpecializationId{}) {
                            entry->appended_id = stage.program.disk_specialization;
                            entry->appended.store(true, std::memory_order_release);
                        }
                    }
                    entry->AttachLoopExtent(stage);
                }
                return stage;
            }
        }
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    if (const auto address = scope.FailedAddress()) {
        const auto bytes = scope.FailedReadBytes();
        error = fmt::format("unreadable or GPU-owned shader input at {:#x} (shader={:#x} bytes={} mapped={} gpu={})",
                            *address, guest.Address(), bytes,
                            bytes && memory.map.IsValidMapping(*address, bytes) ? 1 : 0,
                            bytes && memory.map.IsSubresourceGpuWritten(*address, bytes) ? 1 : 0);
    }
    return {};
}

} // namespace

void OpenMetalGraphicsStageCache(const std::filesystem::path& directory) {
    if (directory.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) return;
    auto& cache = GetGraphicsStageCache();
    std::lock_guard disk_lock(cache.disk_mutex);
    const auto limit = StageFileLimit();
    const auto path_for = [&](std::uint32_t id) {
        return directory / fmt::format("armgt_gcn_stages_{:08x}.bin", id);
    };
    const auto legacy = path_for(GraphicsStageCache::kDiskMagic);
    const auto packed = path_for(GraphicsStageCache::kPackedMagic);
    const auto format = UsePackedStageFile(legacy, packed, limit.has_value());
    if (!format) return;
    const bool allow_packed = *format;
    const auto& path = allow_packed ? packed : legacy;
    if (cache.disk_path == path && cache.disk_limit == limit) return;
    cache.disk_append_file.reset();
    cache.disk_path = path;
    cache.disk_magic = allow_packed ? GraphicsStageCache::kPackedMagic : GraphicsStageCache::kDiskMagic;
    cache.disk_limit = limit;
    cache.disk_writable = !limit || *limit >= sizeof(GraphicsStageCache::kDiskMagic);
    {
        std::unique_lock lock(cache.mutex);
        cache.disk_buckets.clear();
        cache.indexed_records = 0;
    }
    std::vector<DiskStageRecord> kept_records;
    std::uint64_t dropped_bytes = 0;
    bool compact = false;
    // Keep the scanned inode pinned for lazy reads, even if another run replaces the file.
    const auto open_file = [&] {
        return std::shared_ptr<std::FILE>(std::fopen(path.c_str(), "rb"), [](std::FILE* f) {
            if (f) std::fclose(f);
        });
    };
    auto file = open_file();
    if (!file) return;
    {
        std::uint32_t magic = 0;
        if (!ReadStageBytes(file.get(), 0, std::as_writable_bytes(std::span{&magic, 1})) ||
            magic != cache.disk_magic) return;
        struct History {
            std::deque<DiskStageRecord> records;
            std::uint64_t bytes = 0;
        };
        std::unordered_map<StageCacheKey, History, StageCacheKeyHash> newest;
        const int fd = ::fileno(file.get());
        struct stat st{};
        if (::fstat(fd, &st) || st.st_size < static_cast<off_t>(sizeof(magic))) return;
        std::uint64_t pos = sizeof(magic);
        const auto end = static_cast<std::uint64_t>(st.st_size);
        constexpr auto header_bytes = sizeof(std::uint32_t) + sizeof(StageCacheKey);
        const auto record_bytes = [](const std::byte* data) -> std::size_t {
            std::uint32_t size = 0;
            std::memcpy(&size, data, sizeof(size));
            if (size < sizeof(StageCacheKey) || size > 16u * 1024u * 1024u) return 0;
            return sizeof(size) + size;
        };
        MetalStageIndex<header_bytes> index(path, fd);
        const bool indexed = index.Load(record_bytes);
        while (end - pos >= header_bytes) {
            std::array<std::byte, header_bytes> header;
            if (indexed) {
                if (!index.Next(header.data())) return;
            } else if (!ReadStageBytes(file.get(), static_cast<off_t>(pos), header)) {
                return;
            }
            const auto stride = record_bytes(header.data());
            if (!stride || stride > end - pos) break;
            index.Add(header.data());
            const auto sz = static_cast<std::uint32_t>(stride - sizeof(std::uint32_t));
            StageCacheKey key{};
            std::memcpy(&key, header.data() + sizeof(sz), sizeof(key));
            auto& [queue, bytes] = newest[key];
            queue.push_back({pos + sizeof(sz), sz, key, allow_packed});
            bytes += sizeof(sz) + sz;
            while (queue.size() > GraphicsStageCache::kMinVariants &&
                   (queue.size() > GraphicsStageCache::kMaxVariants ||
                    bytes > GraphicsStageCache::kVariantBytes)) {
                const auto removed = sizeof(sz) + queue.front().size;
                dropped_bytes += removed;
                bytes -= removed;
                queue.pop_front();
            }
            pos += sizeof(sz) + sz;
        }
        // Many small variants can expire while almost all bytes are still live.
        // Rewrite for a torn tail or when at least an eighth of the file is stale.
        if (limit) {
            // A second copy for compaction could exceed the requested budget.
            // Keep the readable prefix of damaged or oversized caches intact.
            if (pos != end || !FitsStageFile(*limit, end, kMinimumStageRecord)) cache.disk_writable = false;
        } else {
            compact = !indexed && (pos != end || dropped_bytes > end / 8);
            if (!compact) index.Save();
        }
        for (const auto& [key, history] : newest) {
            kept_records.insert(kept_records.end(), history.records.begin(), history.records.end());
        }
        std::ranges::sort(kept_records, {}, &DiskStageRecord::offset);
    }
    if (compact) {
        const auto tmp = std::filesystem::path(path.string() + ".compact");
        std::ifstream in(path, std::ios::binary);
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        const auto magic = cache.disk_magic;
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        std::vector<std::uint8_t> payload;
        std::vector<DiskStageRecord> compacted;
        for (const auto& record : kept_records) {
            payload.resize(record.size);
            in.seekg(static_cast<std::streamoff>(record.offset));
            if (!in.read(reinterpret_cast<char*>(payload.data()), record.size)) break;
            out.write(reinterpret_cast<const char*>(&record.size), sizeof(record.size));
            const auto offset = out.tellp();
            if (!out.write(reinterpret_cast<const char*>(payload.data()), record.size)) break;
            compacted.push_back({static_cast<std::uint64_t>(offset), record.size, record.key, allow_packed});
        }
        out.close();
        if (out.good() && compacted.size() == kept_records.size()) {
            std::filesystem::rename(tmp, path, ec);
            if (!ec) {
                kept_records.swap(compacted);
                file = open_file();
                if (!file) return;
            }
        }
        std::filesystem::remove(tmp, ec);
    }
    std::unique_lock lock(cache.mutex);
    // Index newest records first so a budget overflow drops the oldest stages, not recent tracks.
    for (const auto& record : std::views::reverse(kept_records)) {
        if (cache.indexed_records >= GraphicsStageCache::kMaxIndexed) break;
        auto& bucket = cache.disk_buckets[record.key];
        if (!bucket) {
            bucket = std::make_shared<DiskStageBucket>();
            bucket->file = file;
        }
        bucket->records.push_back(record);
        ++cache.indexed_records;
    }
    std::fprintf(stderr, "[armgt-gcn-cache] indexed %zu graphics stages for on-demand loading from %s\n",
                 cache.indexed_records, path.c_str());
}

namespace {

template <typename GetStage>
std::optional<MetalVerifiedRasterPrograms> BuildRasterPrograms(
    const MetalGraphicsState& state, bool with_fragment, GetStage&& compile, std::string& error) {
    using Stage = MetalGuestGraphicsStage;
    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Vertex, Shader::SwStage::Vertex);
    SetVertexOutputs(runtime.hw.vs, state.shaders);
    if (runtime.hw.vs.clip_disable || runtime.hw.vs.user_clip_plane_mask) {
        // Metal always clips to the view volume and has no plane registers. Rejecting the draw would lose the
        // whole frame, so draw it with normal clipping. At worst it covers some extra pixels.
        static std::atomic<int> reports{0};
        if (reports.fetch_add(1, std::memory_order_relaxed) < 8) {
            std::fprintf(stderr, "[armgt-metal] Drawing with normal clipping (clip=%#x viewport=%#x outputs=%#x vs=%#llx)\n",
                         state.shaders.clipper_control, state.viewport.control, state.shaders.vs_output_control,
                         static_cast<unsigned long long>(state.Program(Stage::Vs).Address()));
        }
        runtime.hw.vs.clip_disable = false;
        runtime.hw.vs.user_clip_plane_mask = 0;
    }
    runtime.sw.vs.vertex_sgpr_offset = state.shaders.vertex_sgpr_offset;
    runtime.sw.vs.instance_sgpr_offset = state.shaders.instance_sgpr_offset;
    runtime.sw.vs.step_rate_0 = state.shaders.vgt_instance_step_rate_0;
    runtime.sw.vs.step_rate_1 = state.shaders.vgt_instance_step_rate_1;
    auto vertex = compile(Stage::Vs, runtime, "Vertex");
    if (!vertex) return std::nullopt;

    std::optional<MetalVerifiedShaderStage> fragment;
    if (with_fragment) {
        runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
        if (!BuildMetalFragmentRuntime(state, runtime, error, /*raster_fetch=*/true)) return std::nullopt;
        StageAttributes attributes;
        fragment = compile(Stage::Ps, runtime, "Fragment", &attributes);
        if (!fragment || !SetFragmentColorWriteMasks(*fragment, state, runtime.hw.fs,
                                                     attributes.stores, error)) return std::nullopt;
    } else if (((state.shaders.color_control >> 4) & 7u) > 1) {
        error = "Unsupported color buffer operation without a fragment shader";
        return std::nullopt;
    }
    const bool has_fragment = fragment.has_value();
    return MetalVerifiedRasterPrograms{
        std::move(*vertex), std::move(fragment), CaptureShaderContext(state, has_fragment),
    };
}

} // namespace

std::optional<MetalVerifiedRasterPrograms> CompileMetalRasterPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error) {
    error.clear();
    const auto& state = draw.state;
    if (state.stage_enable != 0 || !PrepareMetalTriangleGeometry(draw, error)) {
        if (error.empty()) error = "Unsupported Metal raster stage mode";
        return std::nullopt;
    }
    const auto compile = [&](MetalGuestGraphicsStage stage, Shader::RuntimeInfo& runtime,
                             const char* name, StageAttributes* attributes = nullptr)
        -> std::optional<MetalVerifiedShaderStage> {
        const auto& program = state.Program(stage);
        const auto addr = program.Address();
        auto shader = ReadMetalGuestShader(memory, addr, kMaxMetalGraphicsShaderWords);
        if (!shader) {
            std::array<std::uint32_t, 4> w{};
            const bool rok = addr && memory.map.ReadNonFaulting(addr, w.data(), sizeof(w));
            error = fmt::format("{}: could not snapshot guest shader (addr=0x{:x} gpu_wr={} rok={} w=[{:08x} {:08x} {:08x} {:08x}])",
                                name, addr, addr ? memory.map.IsSubresourceGpuWritten(addr, 64) : false,
                                rok, w[0], w[1], w[2], w[3]);
            return std::nullopt;
        }
        auto compiled = CompileGraphicsStage(program, std::move(*shader), runtime, memory, error, attributes);
        if (!compiled) error = fmt::format("{}: {}", name, error);
        return compiled;
    };
    return BuildRasterPrograms(state, state.Program(MetalGuestGraphicsStage::Ps).Address() != 0, compile, error);
}

std::optional<MetalRecordedRasterProgram::Stage> FindMetalFragmentTransition(
    const MetalRecordedRasterProgram::Stage& current) {
    if (current.specialization == SpecializationId{}) return std::nullopt;
    const StageCacheKey key{current.hash, current.resources1, current.resources2,
                            (static_cast<std::uint32_t>(Shader::HwStage::Fragment) << 8) |
                                static_cast<std::uint32_t>(Shader::SwStage::Fragment)};
    const auto candidates = GraphicsCandidatesFor(key);
    const auto source = std::ranges::find_if(candidates, [&](const auto& candidate) {
        return candidate->Specialization() == current.specialization;
    });
    if (source == candidates.end()) return std::nullopt;
    const auto& before = (*source)->stage.program;
    // At a change of scene a common sampled image changes from an array
    // to a single image across many materials. Only predict a variant
    // already compiled with its own guards. Never patch a live descriptor.
    std::optional<MetalRecordedRasterProgram::Stage> best;
    auto score = std::numeric_limits<std::size_t>::max();
    for (const auto& candidate : candidates) {
        const auto& after = candidate->stage.program;
        const auto id = candidate->Specialization();
        if (id == SpecializationId{} || id == current.specialization ||
            after.srt_prog_hash != before.srt_prog_hash || after.gcn != before.gcn ||
            !(candidate->in_runtime == (*source)->in_runtime)) continue;
        const auto cost = ArrayToSingleImageTransition((*source)->stage, candidate->stage);
        if (!cost || *cost >= score) continue;
        score = *cost;
        best = current;
        best->specialization = id;
        if (!score) break;
    }
    return best;
}

std::optional<MetalVerifiedRasterPrograms> RestoreMetalRasterPrograms(const MetalRecordedRasterProgram& recorded) {
    // Reconstruct the compiler's input state without a draw or any guest
    // addresses. Color bounds, masks, canonical context and specialization
    // checks are identical to the cold path. No stage is compiled on a miss.
    if (recorded.context.num_interp > recorded.context.ps_inputs.size() ||
        std::ranges::any_of(recorded.context.color_base, [](auto base) { return base > 1; })) {
        return std::nullopt;
    }
    MetalGraphicsState state{};
    state.shaders = recorded.context;
    state.color_target_mask = recorded.color_target_mask;
    state.color_export = recorded.color_export;
    const auto restore = [&](MetalGuestGraphicsStage which, Shader::RuntimeInfo& runtime, const char*,
                             StageAttributes* attributes = nullptr) -> std::optional<MetalVerifiedShaderStage> {
        const auto& id = which == MetalGuestGraphicsStage::Vs ? recorded.vertex : recorded.fragment;
        if (id.specialization == SpecializationId{}) return std::nullopt;
        SetGcnStageResources(runtime, DecodeGcnProgramResources(id.resources1, id.resources2));
        if (runtime.props.num_user_data > 16) return std::nullopt;
        const StageCacheKey key{id.hash, id.resources1, id.resources2,
                                (static_cast<std::uint32_t>(runtime.hw_stage) << 8) |
                                    static_cast<std::uint32_t>(runtime.sw_stage)};
        for (const auto& candidate : GraphicsCandidatesFor(key)) {
            const auto& program = candidate->stage.program;
            if (candidate->Specialization() != id.specialization ||
                program.orb_hash != id.hash || program.resources1 != id.resources1 ||
                program.resources2 != id.resources2 || !(candidate->in_runtime == runtime) ||
                program.gcn.empty()) continue;
            auto stage = candidate->stage;
            if (candidate->disk_spirv) {
                std::vector<u32> words;
                if (!candidate->disk_spirv->Read(words) || words.empty()) continue;
                stage.program.spirv = std::move(words);
            } else {
                if (stage.program.spirv.empty()) continue;
                stage.program.disk_specialization = id.specialization;
                stage.program.spirv.PinCachedSource();
            }
            candidate->AttachLoopExtent(stage);
            stage.binding_lookup_cache.reset();
            if (attributes) *attributes = candidate->attributes;
            return stage;
        }
        return std::nullopt;
    };
    std::string error;
    return BuildRasterPrograms(state, recorded.fragment != MetalRecordedRasterProgram::Stage{}, restore, error);
}

std::optional<MetalVerifiedGeometryPrograms> CompileMetalGeometryPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error) {
    using Stage = MetalGuestGraphicsStage;
    using Shader::HwStage;
    using Shader::SwStage;
    using Shader::Backend::SPIRV::GeometryComputeConfig;
    using Shader::Backend::SPIRV::GeometryComputeStage;
    using Shader::IR::Attribute;

    error.clear();
    const auto& state = draw.state;
    if (!IsMetalGeometryLineDraw(draw)) {
        error = "The draw does not use the Metal ES and GS line mode";
        return std::nullopt;
    }
    const auto& registers = state.geometry;
    const auto mode = std::bit_cast<AmdGpu::GsMode>(registers.mode);
    const AmdGpu::GsInstances instances{.raw = registers.instance_count};
    const u32 invocations = instances.IsEnabled() ? instances.count : 1;
    const AmdGpu::GsOutPrimitiveType output{.raw = registers.output_primitive};
    const auto clip = std::bit_cast<AmdGpu::ClipperControl>(state.shaders.clipper_control);
    if (mode.onchip || registers.streamout_config || invocations != 1 ||
        output.GetPrimitiveType(0) != AmdGpu::GsOutputPrimitiveType::TriangleStrip ||
        registers.input_stride < 4 || registers.input_stride > 128 || registers.input_stride % 4 ||
        registers.max_output_vertices < 3 || registers.max_output_vertices > 256) {
        error = fmt::format("Unsupported Metal geometry registers (mode={:#x}, streamout={:#x}, "
                            "invocations={}, output primitive={:#x}, ES stride={}, max vertices={})",
                            registers.mode, registers.streamout_config, invocations,
                            registers.output_primitive, registers.input_stride,
                            registers.max_output_vertices);
        return std::nullopt;
    }
    if (clip.clip_disable || clip.user_clip_plane_enable || clip.clip_space != AmdGpu::ClipSpace::ZeroToW) {
        error = "Unsupported Metal geometry clip-space control";
        return std::nullopt;
    }

    const auto& copy = state.Program(Stage::Vs);
    auto copy_binary = ReadMetalGuestShader(memory, copy.Address(), kMaxMetalGraphicsShaderWords);
    // The pinned parser reads the first word unconditionally. Its subsequent instruction
    // reads are bounded by GcnCompileMemoryScope in CompileGraphicsStage.
    if (!copy_binary || copy_binary->code.size() < 2 || copy_binary->code.front() != 0xBEEB03FFu) {
        error = "VS copy: missing bounded guest shader or invalid prologue";
        return std::nullopt;
    }

    Shader::RuntimeInfo runtime{};
    const auto compile = [&](Stage stage, const char* name, StageAttributes& attributes,
                             GeometryComputeConfig* config = nullptr)
        -> std::optional<MetalVerifiedShaderStage> {
        const auto& guest = state.Program(stage);
        auto shader = ReadMetalGuestShader(memory, guest.Address(), kMaxMetalGraphicsShaderWords);
        if (!shader) {
            error = fmt::format("{}: could not snapshot guest shader", name);
            return std::nullopt;
        }
        auto result = CompileGraphicsStage(guest, std::move(*shader), runtime, memory, error,
                                           &attributes, config);
        if (!result) error = fmt::format("{}: {}", name, error);
        return result;
    };

    runtime.Initialize(HwStage::Export, SwStage::Vertex);
    runtime.hw.es.vertex_data_size = registers.input_stride;
    runtime.sw.vs.vertex_sgpr_offset = state.shaders.vertex_sgpr_offset;
    runtime.sw.vs.instance_sgpr_offset = state.shaders.instance_sgpr_offset;
    runtime.sw.vs.step_rate_0 = state.shaders.vgt_instance_step_rate_0;
    runtime.sw.vs.step_rate_1 = state.shaders.vgt_instance_step_rate_1;
    GeometryComputeConfig es_config{
        .stage = GeometryComputeStage::Export,
        .input_vertex_dwords = registers.input_stride,
        .input_offset_dwords = 4,
    };
    StageAttributes es_attributes;
    auto es = compile(Stage::Es, "Export", es_attributes, &es_config);
    if (!es) return std::nullopt;

    runtime.Initialize(HwStage::Geometry, SwStage::Geometry);
    auto& gs = runtime.hw.gs;
    gs.num_outputs = MapVertexOutputs(gs.outputs, state.shaders.vs_output_control);
    gs.num_invocations = invocations;
    gs.output_vertices = registers.max_output_vertices;
    gs.in_vertex_data_size = registers.input_stride;
    gs.out_vertex_data_size = registers.output_stride;
    gs.in_primitive = AmdGpu::PrimitiveType::LineList;
    for (u32 stream = 0; stream < gs.out_primitive.size(); ++stream) {
        gs.out_primitive[stream] = output.GetPrimitiveType(stream);
    }
    gs.mode = mode.mode;
    gs.vs_copy = copy_binary->code;
    gs.vs_copy_hash = copy_binary->hash;
    GeometryComputeConfig gs_config{
        .stage = GeometryComputeStage::Geometry,
        .input_vertex_dwords = registers.input_stride,
        .max_vertices = registers.max_output_vertices,
        .max_indices = (registers.max_output_vertices - 2) * 3,
    };
    StageAttributes gs_attributes;
    auto geometry = compile(Stage::Gs, "Geometry", gs_attributes, &gs_config);
    if (!geometry) return std::nullopt;
    for (u32 index = 0; index < Shader::IR::NumAttributes; ++index) {
        const auto attribute = static_cast<Attribute>(index);
        if (attribute != Attribute::Position0 && !Shader::IR::IsParam(attribute)) continue;
        for (u32 component = 0; component < 4; ++component) {
            if (gs_attributes.loads.Get(attribute, component) &&
                !es_attributes.stores.Get(attribute, component)) {
                error = fmt::format("Geometry reads unwritten ES ring attribute {} component {}",
                                    index, component);
                return std::nullopt;
            }
        }
    }

    runtime.Initialize(HwStage::Fragment, SwStage::Fragment);
    if (!BuildMetalFragmentRuntime(state, runtime, error)) {
        error = "Fragment: " + error;
        return std::nullopt;
    }
    StageAttributes ps_attributes;
    auto fragment = compile(Stage::Ps, "Fragment", ps_attributes);
    if (!fragment || !SetFragmentColorWriteMasks(*fragment, state, runtime.hw.fs,
                                                 ps_attributes.stores, error)) return std::nullopt;
    for (u32 param = 0; param < Shader::IR::NumParams; ++param) {
        const auto attribute = Attribute::Param0 + param;
        for (u32 component = 0; component < 4; ++component) {
            if (ps_attributes.loads.Get(attribute, component) &&
                !gs_attributes.stores.Get(attribute, component)) {
                error = fmt::format("Fragment reads unwritten GS parameter {} component {}", param, component);
                return std::nullopt;
            }
        }
    }

    const Vulkan::GeometryVertexPullConfig pull{
        .outputs = std::move(gs_config.outputs),
        .max_vertices = gs_config.max_vertices,
        .max_indices = gs_config.max_indices,
        .output_layer_enabled = true,
    };
    try {
        const auto pull_layout = Vulkan::ValidateGeometryVertexPull(pull);
        return MetalVerifiedGeometryPrograms{
            .export_stage = std::move(*es),
            .geometry_stage = std::move(*geometry),
            .copy_shader = {std::move(copy_binary->code), {}, copy.Resources1(), copy.Resources2(),
                            copy_binary->hash, {}},
            .vertex_pull_spirv = Vulkan::EmitGeometryVertexPull(pull),
            .fragment = std::move(*fragment),
            .layout = {
                .input_vertex_dwords = es_config.input_vertex_dwords,
                .max_vertices = gs_config.max_vertices,
                .max_indices = gs_config.max_indices,
                .component_count = static_cast<u32>(pull.outputs.size()),
                .layer_component = pull_layout.layer,
                .es_input_binding = es_config.input_binding,
                .es_output_binding = es_config.output_binding,
                .gs_input_binding = gs_config.input_binding,
                .gs_output_binding = gs_config.output_binding,
                .pull_scratch_binding = pull.scratch_binding,
            },
            .matches_context = [registers, match_shader_context = CaptureShaderContext(state)](
                                    const MetalGraphicsState& current) {
                return registers == current.geometry && match_shader_context(current);
            },
        };
    } catch (const std::exception& exception) {
        error = fmt::format("Geometry vertex pull: {}", exception.what());
        return std::nullopt;
    }
}

std::optional<MetalVerifiedTessellationPrograms> CompileMetalPatchPrograms(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error) {
    error.clear();
    if (!IsMetalPatchDraw(draw)) {
        error = "The draw does not use the Metal LS and HS patch mode";
        return std::nullopt;
    }
    const auto& state = draw.state;
    using Stage = MetalGuestGraphicsStage;
    constexpr std::array stages{Stage::Ls, Stage::Hs, Stage::Vs, Stage::Ps};
    constexpr std::array names{"Local", "Hull", "Domain", "Fragment"};
    std::array<std::optional<MetalGuestShader>, 4> shaders;
    for (std::size_t i = 0; i < shaders.size(); ++i) {
        const auto addr = state.Program(stages[i]).Address();
        shaders[i] = ReadMetalGuestShader(memory, addr, kMaxMetalGraphicsShaderWords);
        if (!shaders[i]) {
            std::array<std::uint32_t, 8> words{};
            const bool read_ok = addr && memory.map.ReadNonFaulting(addr, words.data(), sizeof(words));
            error = fmt::format("{}: could not snapshot guest shader (addr=0x{:x} stages=0x{:x} prim={} lshs=0x{:x} tess=0x{:x} mapped_end=0x{:x} gpu_wr={} read_ok={} w=[{:08x} {:08x} {:08x} {:08x}])",
                                names[i], addr, state.stage_enable, state.primitive, state.ls_hs_config,
                                state.tess_config,
                                addr ? memory.map.MappedAreaEnd(addr, addr + 4096) : 0ull,
                                addr ? memory.map.IsSubresourceGpuWritten(addr, 64) : false,
                                read_ok, words[0], words[1], words[2], words[3]);
            return std::nullopt;
        }
    }

    const auto tess = std::bit_cast<AmdGpu::TessellationConfig>(state.tess_config);
    if ((tess.type != AmdGpu::TessellationType::Triangle && tess.type != AmdGpu::TessellationType::Quad) ||
        (tess.topology != AmdGpu::TessellationTopology::TriangleCw &&
         tess.topology != AmdGpu::TessellationTopology::TriangleCcw) ||
        (tess.partitioning != AmdGpu::TessellationPartitioning::Integer &&
         tess.partitioning != AmdGpu::TessellationPartitioning::FracEven &&
         tess.partitioning != AmdGpu::TessellationPartitioning::FracOdd)) {
        error = "Unsupported Metal tessellation topology or partition mode";
        return std::nullopt;
    }
    MetalVerifiedTessellationPrograms programs;
    programs.ls_hs_config = state.ls_hs_config;
    programs.tess_config = state.tess_config;
    const std::array output{&programs.local, &programs.hull, &programs.domain, &programs.fragment};
    const auto compile = [&](std::size_t i, Shader::RuntimeInfo& runtime, StageAttributes* attributes = nullptr) {
        auto stage = CompileGraphicsStage(state.Program(stages[i]), std::move(*shaders[i]), runtime,
                                          memory, error, attributes);
        if (stage) {
            *output[i] = std::move(*stage);
            return true;
        }
        error = fmt::format("{}: {}", names[i], error);
        return false;
    };

    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Fragment, Shader::SwStage::Fragment);
    if (!BuildMetalFragmentRuntime(state, runtime, error)) {
        error = "Fragment: " + error;
        return std::nullopt;
    }
    StageAttributes ps_attributes;
    if (!compile(3, runtime, &ps_attributes) ||
        !SetFragmentColorWriteMasks(programs.fragment, state, runtime.hw.fs,
                                    ps_attributes.stores, error)) return std::nullopt;

    const auto& hs = state.Program(Stage::Hs);
    if (!ConfigureGcnHullRuntime(runtime, DecodeGcnProgramResources(hs.Resources1(), hs.Resources2()),
                                 state.ls_hs_config, state.tess_config)) {
        error = "Hull: invalid Direct Metal hull registers";
        return std::nullopt;
    }
    if (!compile(1, runtime)) return std::nullopt;
    const auto local_stride = runtime.sw.tcs.ls_stride;

    runtime.Initialize(Shader::HwStage::Vertex, Shader::SwStage::TessellationEval);
    SetVertexOutputs(runtime.hw.vs, state.shaders);
    runtime.sw.tes.tess_type = tess.type;
    runtime.sw.tes.tess_partitioning = tess.partitioning;
    runtime.sw.tes.tess_topology = tess.topology;
    if (!compile(2, runtime)) return std::nullopt;

    runtime.Initialize(Shader::HwStage::Local, Shader::SwStage::Vertex);
    runtime.hw.ls.ls_stride = local_stride;
    runtime.sw.vs.vertex_sgpr_offset = state.shaders.vertex_sgpr_offset;
    runtime.sw.vs.instance_sgpr_offset = state.shaders.instance_sgpr_offset;
    runtime.sw.vs.step_rate_0 = state.shaders.vgt_instance_step_rate_0;
    runtime.sw.vs.step_rate_1 = state.shaders.vgt_instance_step_rate_1;
    if (!compile(0, runtime)) return std::nullopt;
    programs.matches_context = CaptureShaderContext(state);
    return programs;
}

std::optional<std::array<std::vector<u32>, 4>> CompileMetalPatchSpirv(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error) {
    auto programs = CompileMetalPatchPrograms(memory, draw, error);
    if (!programs) return std::nullopt;
    return std::array{programs->local.program.spirv.Get(), programs->hull.program.spirv.Get(),
                      programs->domain.program.spirv.Get(), programs->fragment.program.spirv.Get()};
}

std::optional<MetalVerifiedShaderStage> CompileMetalHullStage(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw, std::string& error) {
    error.clear();
    if (!IsMetalPatchDraw(draw)) {
        error = "The draw does not use the Metal LS and HS patch mode";
        return std::nullopt;
    }
    const auto& state = draw.state;
    const auto& guest = state.Program(MetalGuestGraphicsStage::Hs);
    auto binary = ReadMetalGuestShader(memory, guest.Address());
    if (!binary) {
        error = "Could not snapshot the guest hull program";
        return std::nullopt;
    }
    Shader::RuntimeInfo runtime{};
    if (!ConfigureGcnHullRuntime(runtime, DecodeGcnProgramResources(guest.Resources1(), guest.Resources2()),
                                 state.ls_hs_config, state.tess_config)) {
        error = "Invalid Direct Metal hull registers";
        return std::nullopt;
    }
    return CompileGraphicsStage(guest, std::move(*binary), runtime, memory, error);
}

std::optional<MetalVerifiedComputeProgram> CompileMetalComputeProgram(
    const GuestMemoryMap& memory, const MetalGuestComputeDispatch& dispatch, std::string& error,
    const MetalShaderInputReader& read_input) {
    error.clear();
    if (!dispatch.shader_address || dispatch.workgroup_size[0] == 0 ||
        dispatch.workgroup_size[1] == 0 || dispatch.workgroup_size[2] == 0) {
        error = "Compute dispatch has invalid shader address or workgroup size";
        return std::nullopt;
    }
    auto binary = ReadMetalGuestShader(memory, dispatch.shader_address, kMaxMetalGraphicsShaderWords);
    if (!binary) {
        error = "Compute: could not snapshot guest shader";
        return std::nullopt;
    }
    AmdGpu::ComputeProgram cs_program{};
    cs_program.settings = std::bit_cast<decltype(cs_program.settings)>(
        std::array{dispatch.pgm_rsrc1, dispatch.pgm_rsrc2});
    Shader::RuntimeInfo runtime{};
    runtime.Initialize(Shader::HwStage::Compute, Shader::SwStage::Compute);
    runtime.props = {
        .fp_denorm_mode32 = cs_program.settings.fp_denorm_mode32,
        .fp_denorm_mode16_64 = cs_program.settings.fp_denorm_mode64,
        .fp_round_mode32 = cs_program.settings.fp_round_mode32,
        .fp_round_mode16_64 = cs_program.settings.fp_round_mode64,
        .num_user_data = cs_program.settings.num_user_regs,
        .num_input_vgprs = 0,
        .num_allocated_vgprs = (cs_program.settings.num_vgprs + 1u) * 4u,
    };
    if (runtime.props.num_user_data > dispatch.user_data.size()) {
        error = "Compute program declares more than 16 user registers";
        return std::nullopt;
    }
    runtime.hw.cs.shared_memory_size = cs_program.SharedMemSize();
    runtime.hw.cs.workgroup_size = dispatch.workgroup_size;
    runtime.hw.cs.tgid_enable = {
        cs_program.IsTgidEnabled(0),
        cs_program.IsTgidEnabled(1),
        cs_program.IsTgidEnabled(2),
    };
    runtime.hw.cs.known_zero_workgroup_mask = dispatch.KnownZeroWorkgroupMask();

    const MetalShaderInputMemory inputs{memory, read_input};
    GcnCompileMemoryScope scope(ReadShaderMemory(inputs), dispatch.KnownWorkgroupIds());
    try {
        const Common::RecoverableScope recoverable;
        Shader::Info info(runtime.hw_stage, runtime.sw_stage,
                          {dispatch.user_data, binary->code, binary->hash});
        info.pgm_base = dispatch.shader_address;
        std::optional<std::array<u32, 2>> coverage;
        NativeStoreCoverageInputs coverage_inputs{};
        auto spirv = EmitNativeGcnStage(info, runtime, binary->code, error, false, nullptr, nullptr,
                                        &coverage, &coverage_inputs);
        if (!scope.FailedAddress() && !spirv.empty()) {
            MetalVerifiedShaderStage stage;
            stage.program = {std::move(binary->code), std::move(spirv), dispatch.pgm_rsrc1,
                             dispatch.pgm_rsrc2, binary->hash, {}};
            if (SetStageBindings(stage, info, scope, error, &memory, true)) {
                using Sharp = Shader::SharpFetch<AmdGpu::Image>;
                const bool unresolved = std::ranges::any_of(info.images, [](const auto& image) {
                    return image.is_written && image.sharp_fetch.summary == Sharp::Summary::Invalid;
                });
                MetalStoreCoverageInputs metal_cov_inputs{
                    coverage_inputs.pure, coverage_inputs.user_data_mask, std::move(coverage_inputs.flat_dwords),
                    std::move(coverage_inputs.const_buf_dwords),
                    coverage_inputs.value_pure, coverage_inputs.value_user_data_mask,
                    std::move(coverage_inputs.value_flat_dwords),
                    std::move(coverage_inputs.value_const_buf_dwords)};
                return MetalVerifiedComputeProgram{
                    std::move(stage), dispatch.workgroup_size, dispatch.pgm_rsrc1, dispatch.pgm_rsrc2, coverage,
                    unresolved, std::move(metal_cov_inputs),
                };
            }
        }
    } catch (const std::exception& exception) {
        error = exception.what();
    }
    if (const auto address = scope.FailedAddress()) {
        error = fmt::format("Compute: unreadable or GPU-owned shader input at {:#x} ({} bytes)",
                            *address, scope.FailedReadBytes());
    } else if (!error.empty()) {
        error = "Compute: " + error;
    }
    return std::nullopt;
}

} // namespace armgt
