#pragma once

#include "metal_direct_cube_copy.h"

#include <armgt/direct/sky.hpp>
#include <armgt/guest_memory_map.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::metal::sky {
using U = std::uint32_t;
using Q = std::uint64_t;
using Registers = std::span<const U, 16>;
using Resource = MetalTessellationResourceKind;
using Shape = std::array<U, 3>;

// Keep raw flat[0..15] pristine and append the projected single-mip target T#
// at flat[SkyKernel::words..SkyKernel::words+7].
inline constexpr cube_copy::Layout kTargetLayout{64, 1, 1, true, true};
inline constexpr cube_copy::Layout kWeatherFull{256, 0, 1, true, false};
inline constexpr cube_copy::Layout kTargetSingleMip{64, 0, 1, true, false};
// R260: half-border XY, cube wrap enabled, linear min/mag, no mip filtering.
inline constexpr std::array<U, 4> kCubeSampler{0x24u, 0xfff000u, 0x02500000u, 0u};
inline constexpr std::array<U, 4> kEnvironmentSampler{0x24u, 0xfff000u, 0x0a500000u, 0u};
template <bool Weather>
inline constexpr U kFlatWords = direct::SkyProgram<Weather>::words + 8;

template <bool Weather>
struct Specialization {
    using Kernel = direct::SkyProgram<Weather>;
    typename Kernel::Images images{};
    typename Kernel::Saturate saturate_axes{};
    bool inactive_cube{};
    bool single_face{};
    bool CubeSampler(U index) const {
        return (Weather && index == 0) ||
               (index == Kernel::cube_sampler && images[Kernel::cube_image] == direct::ImageKind::Cube);
    }
    bool operator==(const Specialization&) const = default;
};

template <bool Weather>
struct BoundInputs {
    Specialization<Weather> spec{};
    std::array<MetalGuestTextureFormat, direct::SkyProgram<Weather>::image_count> formats{};
};

template <bool Weather, bool SingleFace = false>
inline bool SupportsGrid(const MetalGuestComputeDispatch& d) {
    const bool full = Weather && (d.user_data[6] & 0x0fffffffu) == ((255u << 14) | 255u);
    if (SingleFace && !full) return false;
    const Shape grid = full ? Shape{32, 32, SingleFace ? 1u : 6u} : Shape{8, 8, 6};
    return d.workgroup_size == Shape{8, 8, 1} &&
           (d.group_count == grid || (!Weather && d.group_count == Shape{4, 4, 6})) &&
           d.partial_workgroup_size == Shape{} && d.group_start == Shape{} && !d.indirect_args_address;
}

template <bool Weather = false, class Read>
std::optional<BoundInputs<Weather>> Bind(Registers regs, std::span<U> flat, Read read, bool liverpool,
                                        std::optional<Q> table_address = std::nullopt,
                                        const GuestMemoryMap* map = nullptr, bool single_face = false,
                                        std::string* error = nullptr) {
    using Kernel = direct::SkyProgram<Weather>;
    const auto reject = [&](const char* reason, int slot = -1) -> std::optional<BoundInputs<Weather>> {
        if (error) {
            *error = std::string("Direct sky rejected ") + reason;
            if (slot >= 0) *error += " at slot " + std::to_string(slot);
        }
        return {};
    };
    if (flat.size() != kFlatWords<Weather>) return reject("flat size");
    const auto valid = [](GuestMemoryRange r) {
        return r.address && !(r.address & 3u) && r.size && r.address <= kLiverpoolGpuAddressLimit - r.size;
    };

    std::ranges::copy(regs, flat.begin());

    // Validate all six faces of the parent before projecting a single mip.
    // The weather path can also update one face of a 256x256 target.
    // Clear base_level before Select() validates the full parent cube shape and projects onto `base_level`.
    auto target_view = flat.subspan<Kernel::words, 8>();
    std::copy_n(regs.begin() + 4, 8, target_view.begin());
    const U base_level = (target_view[3] >> 12) & 15u;
    const U last_level = (target_view[3] >> 16) & 15u;
    const bool full = Weather && (target_view[2] & 0x3fffu) == kWeatherFull.side - 1;
    const auto layout = full ? kWeatherFull : last_level == 0 ? kTargetSingleMip : kTargetLayout;
    if (base_level > layout.last) return reject("target mip");
    target_view[3] &= ~(15u << 12);
    const auto dst = cube_copy::Select(target_view, 0, base_level, layout);
    if (!dst) {
        // Report only non-address shape fields. Select may already have
        // projected the descriptor; use the original T# for this diagnostic.
        if (error) {
            *error = "Direct sky target side=" + std::to_string(layout.side) +
                " pitch=" + std::to_string(((regs[8] >> 13) & 16383u) + 1) +
                " minlod=" + std::to_string((regs[5] >> 8) & 4095u) +
                " flags=" + std::to_string((regs[10] >> 21) & 15u) +
                " addressable=" + std::to_string(IsAddressableMetalGuestTexture(MetalGuestTextureAddress(regs[4],regs[5])));
        }
        return {};
    }

    // A wide grid must never be reused against a smaller writable view.
    // Select above validates both dimensions, mip count, format and six faces.
    // Validate and read the uniform buffer prefix from user_data[0..3].
    auto params = flat.subspan<Kernel::params, Kernel::params_words>();
    const auto desc = regs.first<4>();
    const U stride = (desc[1] >> 16) & 16383u;
    if ((desc[1] & (liverpool ? 0xc0000000u : 0xc000ff00u)) || (desc[3] & 0xc7800000u) ||
        Q{desc[2]} * std::max(1u, stride) < params.size_bytes())
        return reject("uniform descriptor");
    const GuestMemoryRange params_range{desc[0] | (Q{desc[1] & 255u} << 32), params.size_bytes()};
    if (!valid(params_range) || cube_copy::Overlap(map, *dst, params_range) ||
        !read(params_range.address, std::as_writable_bytes(params)))
        return reject("uniform snapshot");
    // A one-face dispatch uses an integral face offset. Project just that
    // layer, so a full XY write cannot invalidate the other five faces.
    const U face_bits = params[Kernel::face_base];
    if (single_face) {
        if (!full) return reject("single face extent");
        U face = 0;
        if (face_bits & 0x7fffffffu) {
            for (face = 1; face < 6 && std::bit_cast<U>(float(face)) != face_bits; ++face) {}
            if (face == 6) return reject("face index");
        }
        target_view[5] = (target_view[5] & ~0x3ffffffu) | face | (face << 13);
    } else if (face_bits & 0x7fffffffu) return reject("face base");

    // Validate and read the 8-dword sampled image table from user_data[12..13].
    auto images = flat.subspan<Kernel::images, 8 * Kernel::image_count>();
    const GuestMemoryRange image_table{regs[12] | (Q{regs[13]} << 32), images.size_bytes()};
    if (!valid(image_table) || cube_copy::Overlap(map, *dst, image_table) ||
        !read(image_table.address, std::as_writable_bytes(images)))
        return reject("image table");

    BoundInputs<Weather> out{};
    out.spec.single_face = single_face;
    for (U i = 0; i < Kernel::image_count; ++i) {
        const auto d = images.subspan(8u * i, 8).template first<8>();
        if (HasReservedTextureSelector(d[3]) || ((d[1] >> 8) & 0xfffu) ||
            !IsAddressableMetalGuestTexture(MetalGuestTextureAddress(d[0], d[1])))
            return reject("image descriptor", i);
        const U type = d[3] >> 28;
        direct::ImageKind kind{};
        MetalGuestTextureType tex_type{};
        const bool environment = Kernel::Environment(i);
        if (type == 10u && Weather) {
            kind = direct::ImageKind::D3;
            tex_type = MetalGuestTextureType::Texture3D;
        } else if (type == 9u) {
            kind = direct::ImageKind::D2;
            tex_type = MetalGuestTextureType::Texture2D;
        } else if (type == 11u && (environment || i == Kernel::cube_image)) {
            // Validate the one- or two-level BGR1 parent without rewriting the guest T#.
            std::array<U, 8> probe{};
            std::ranges::copy(d, probe.begin());
            if (!cube_copy::Select(probe, 0, 0, environment ? kTargetLayout : kTargetSingleMip)) return reject("cube layout", i);
            kind = direct::ImageKind::Cube;
            tex_type = MetalGuestTextureType::Texture2DArray;
        } else if (type == 13u) {
            kind = direct::ImageKind::D2Array;
            tex_type = MetalGuestTextureType::Texture2DArray;
            const U logical = (d[4] & 8191u) + 1u;
            const U first = d[5] & 8191u;
            const U last = (d[5] >> 13) & 8191u;
            if (first > last || last >= logical || logical > kMaxMetalGuestArrayLayers ||
                MetalGuestArrayBackingLayers(d) > kMaxMetalGuestArrayLayers)
                return reject("array layers", i);
        } else {
            return reject("image type", i);
        }
        if (!Kernel::Accepts(i, kind)) return reject("image kind", i);
        const auto format = DecodeMetalGuestFloatTextureFormat(d[1]);
        if (!format) return reject("image format", i);
        bool oversized = false;
        const auto* texture = DecodeMetalGuestTextureCached(d, *format, tex_type, &oversized);
        if (!texture || oversized || texture->mips.empty() || !texture->layers || texture->sample_count != 1 ||
            texture->min_lod_fixed || IsSparsePrtLayout(texture->layout))
            return reject("image layout", i);
        const Q bytes = texture->GuestReadBytes();
        if (!bytes || bytes > kLiverpoolGpuAddressLimit - texture->address) return reject("image extent", i);
        const GuestMemoryRange range{texture->address, bytes};
        if (cube_copy::Overlap(map, *dst, range)) {
            // Only the exact same single-mip cube can be an inactive input.
            // CompileSky must prove the mode switch before dropping this slot;
            // Refresh recomputes this condition from the submitted flat buffer.
            const U mode = params[Kernel::cube_mode];
            if (environment || kind != direct::ImageKind::Cube || last_level || range.address != dst->address ||
                range.size != dst->size || mode == 0x40000000u || (mode & 0x7fffffffu) >= 0x7f800000u)
                return reject("output overlap", i);
            out.spec.inactive_cube = true;
        }
        out.spec.images[i] = kind;
        out.formats[i] = *format;
    }

    // Validate and read the 4-dword sampler table from user_data[14..15].
    auto samplers = flat.subspan<Kernel::samplers, 4 * Kernel::sampler_count>();
    const GuestMemoryRange sampler_table{regs[14] | (Q{regs[15]} << 32), samplers.size_bytes()};
    if (!valid(sampler_table) || cube_copy::Overlap(map, *dst, sampler_table) ||
        !read(sampler_table.address, std::as_writable_bytes(samplers)))
        return reject("sampler table");

    for (U i = 0; i < Kernel::sampler_count; ++i) {
        const auto s = samplers.subspan(4u * i, 4).template first<4>();
        // Reject depth comparison (bits 12..14), force-unnormalized (bit 15),
        // unsupported control bits (16..27), invalid LODs, unsupported filter bits,
        // and non-zero border color pointer bits.
        if ((s[0] & 0x0ffff000u) || (s[1] & 0xff000000u) ||
            (s[1] & 0xfffu) > ((s[1] >> 12) & 0xfffu) || (s[2] & 0x300fc000u) ||
            (s[3] & 0x3fffffffu))
            return reject("sampler", i);
        const U cx = s[0] & 7u;
        const U cy = (s[0] >> 3) & 7u;
        const U cz = (s[0] >> 6) & 7u;
        if (cx == 5u || cx == 7u || cy == 5u || cy == 7u || cz == 5u || cz == 7u) return reject("sampler", i);
        const auto decoded = DecodeMetalGuestSampler(s, false, false);
        if (!decoded || decoded->reduction != MetalGuestReduction::WeightedAverage ||
            decoded->depth_compare.has_value())
            return reject("sampler", i);
        if (out.spec.CubeSampler(i)) {
            if (!std::ranges::equal(s, i == 0 ? kEnvironmentSampler : kCubeSampler)) return reject("sampler", i);
            continue;
        }
        std::uint8_t sat = 0;
        if (cx == 4u) sat |= 1u;
        if (cy == 4u) sat |= 2u;
        out.spec.saturate_axes[i] = sat;
    }

    // Validate and read the 72-byte S_GETPC face table once its offset is known.
    auto faces = flat.subspan<Kernel::table, Kernel::face_words>();
    if (table_address) {
        const GuestMemoryRange face_table{*table_address, faces.size_bytes()};
        if (!valid(face_table) || cube_copy::Overlap(map, *dst, face_table) ||
            !read(face_table.address, std::as_writable_bytes(faces)))
            return reject("face table");
    } else {
        std::ranges::fill(faces, 0u);
    }

    return out;
}

template <bool Weather>
inline bool Refresh(const MetalShaderInputMemory& mem, Registers regs, std::span<U> flat, bool liverpool,
                    Q table_address, const Specialization<Weather>& expected) {
    const auto bound = Bind<Weather>(
        regs, flat, [&](auto a, auto b) { return mem.Read(a, b); }, liverpool, table_address, &mem.map, expected.single_face);
    return bound && bound->spec == expected;
}

template <bool Weather = false>
inline std::optional<MetalVerifiedComputeProgram> Compile(
    const MetalGuestComputeDispatch& d, const MetalGuestShader& shader, MetalTessellationMslStage& msl,
    const MetalShaderInputReader& read, bool liverpool, std::string& error,
    std::optional<MetalDirectComputeOverwrite>* overwrite = nullptr) {
    using Kernel = direct::SkyProgram<Weather>;
    const bool single = SupportsGrid<Weather, true>(d);
    if (!read || !d.shader_address || d.pgm_rsrc2 != 0xba0u || (!single && !SupportsGrid<Weather>(d))) {
        error = "Direct compute cannot prove sky grid " + std::to_string(d.group_count[0]) + "x" +
                std::to_string(d.group_count[1]) + "x" + std::to_string(d.group_count[2]) + " or register layout";
        return {};
    }
    std::array<U, kFlatWords<Weather>> snapshot{};
    const auto probe = Bind<Weather>(d.user_data, snapshot, read, liverpool, std::nullopt, nullptr, single, &error);
    if (!probe) return {};
    const auto kernel = direct::CompileSky<Weather>(shader.code, probe->spec.images, probe->spec.saturate_axes,
                                                    probe->spec.inactive_cube);
    if (!kernel) {
        error = "Direct compute cannot prove sky kernel";
        return {};
    }
    constexpr Q kFaceBytes = Kernel::face_words * sizeof(U);
    if (d.shader_address > kLiverpoolGpuAddressLimit - kFaceBytes - Q{kernel->table_offset}) {
        error = "Direct compute sky face table address out of range";
        return {};
    }
    const Q table_address = d.shader_address + kernel->table_offset;
    const auto bound = Bind<Weather>(d.user_data, snapshot, read, liverpool, table_address, nullptr, single);
    if (!bound || bound->spec != probe->spec) {
        error = "Direct compute requires disjoint sky face table and inputs";
        return {};
    }

    MetalVerifiedComputeProgram out{};
    out.workgroup_size = d.workgroup_size;
    out.pgm_rsrc1 = d.pgm_rsrc1;
    out.pgm_rsrc2 = d.pgm_rsrc2;
    auto& program = out.stage.program;
    program.gcn = shader.code;
    program.resources1 = d.pgm_rsrc1;
    program.resources2 = d.pgm_rsrc2;
    program.orb_hash = shader.hash;

    msl.shader.entry_point = "armgt_direct_sky";
    msl.shader.source = kernel->source;
    msl.resources.push_back({Resource::StorageBuffer, 0, 0, 0, {}, 1});
    msl.resources.push_back({Resource::StorageTexture, 0, 16, 0, {}, 1, false, true});
    out.stage.images.push_back(MetalVerifiedShaderImage{
        .descriptor_set = 0,
        .descriptor_binding = 16,
        .descriptor_dword = Kernel::words,
        .format = cube_copy::kFormat,
        .type = cube_copy::kType,
        .writable = true,
    });
    for (U i = 0; i < Kernel::image_count; ++i) {
        if (bound->spec.inactive_cube && i == Kernel::cube_image) continue;
        const auto kind = bound->spec.images[i];
        const auto tex_type = kind == direct::ImageKind::D2 ? MetalGuestTextureType::Texture2D :
                              kind == direct::ImageKind::D3 ? MetalGuestTextureType::Texture3D :
                                                             MetalGuestTextureType::Texture2DArray;
        msl.resources.push_back({Resource::Texture, 0, 17u + i, 1u + i, {}, 1});
        out.stage.images.push_back(MetalVerifiedShaderImage{
            .descriptor_set = 0,
            .descriptor_binding = 17u + i,
            .descriptor_dword = Kernel::images + 8u * i,
            .format = bound->formats[i],
            .type = tex_type,
            .dynamic_float_format = true,
        });
    }
    constexpr U kSamplerBase = 17 + Kernel::image_count;
    for (U i = 0; i < Kernel::total_samplers; ++i) {
        if (bound->spec.inactive_cube && i == Kernel::cube_sampler) continue;
        msl.resources.push_back({Resource::Sampler, 0, kSamplerBase + i, i, {}, 1});
        out.stage.samplers.push_back(MetalVerifiedShaderSampler{
            .descriptor_set = 0,
            .descriptor_binding = kSamplerBase + i,
            .source = Kernel::samplers + 4u * i,
            .depth_comparison = false,
            .lowered_2d_addressing = false,
        });
        if (i >= Kernel::sampler_count) {
            out.stage.samplers.back().source = direct::kWeatherSamplers[i - Kernel::sampler_count];
        } else if (bound->spec.CubeSampler(i)) {
            // As in SampleAddressing, cube wrap clamps taps to this face.
            // CompileSky proves no ordinary 2D sample shares this sampler.
            auto edge = i == 0 ? kEnvironmentSampler : kCubeSampler;
            edge[0] = 2u | (2u << 3);
            out.stage.samplers.back().source = edge;
        }
    }

    if (single && (!overwrite || !kernel->full_coverage)) {
        error = "Direct sky face requires a dispatch-specific grid check";
        return {};
    }
    if (overwrite && kernel->full_coverage) {
        auto& proof = overwrite->emplace();
        proof.matches_grid = single ? SupportsGrid<Weather, true> : SupportsGrid<Weather, false>;
        proof.lod = {0, 16, 0, false, true, {}};
        proof.coverage = {
            .descriptor_set = 0,
            .descriptor_binding = 16,
            .group_size = d.workgroup_size,
            .dimensions = 3,
        };
        for (U j = 0; j < 2; ++j) {
            proof.coverage.dynamic_inclusive_bounds[j] =
                MetalComputeBoundSource{.dword = Kernel::params + Kernel::bounds + j};
        }
    }

    auto& srt = out.stage.srt.emplace();
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, {}};
    srt.dword_count = kFlatWords<Weather>;
    srt.refresh = [table_address, liverpool, expected = bound->spec](
                      const auto& mem, auto regs, auto flat, auto& err) {
        if (Refresh(mem, regs, flat, liverpool, table_address, expected)) return true;
        err = "Direct compute sky descriptor or table changed";
        return false;
    };
    program.matches_specialization = [shader_address = d.shader_address, table_address, liverpool,
                                      expected = bound->spec](const auto& mem, const auto& prog) {
        if (prog.Address() != shader_address || prog.Resources2() != 0xba0u) return false;
        std::array<U, kFlatWords<Weather>> flat{};
        return Refresh(mem, prog.UserData(), flat, liverpool, table_address, expected);
    };
    return out;
}
} // namespace armgt::metal::sky
