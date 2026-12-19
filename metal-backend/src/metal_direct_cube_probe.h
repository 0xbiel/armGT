#pragma once

#include "metal_direct_cube_copy.h"

#include <armgt/guest_memory_map.hpp>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>

namespace armgt::metal {
// Called only for a newly declined kernel with ARMGT_DIRECT_PASS_STATS=1.
// Read the two images and bounded shape metadata. Never flush producers or disclose
// table contents, guest addresses, uniform data or texture pixels.
inline void ProbeDirectCubeImages(const MetalGuestComputeDispatch& d, const MetalGuestShader& shader,
                                  const GuestMemoryMap& memory,
                                  const std::function<bool(GuestMemoryRange)>& readable) {
    using U = std::uint32_t;
    const auto [x, y, z] = d.group_count;
    const auto words = shader.code.size();
    const bool one_face = z == 1 && x == 32 && words == 3295 && d.pgm_rsrc1 == 0x2c024au && d.pgm_rsrc2 == 0xba0u;
    if (d.workgroup_size != std::array<U, 3>{8, 8, 1} || !x || x > 32 || x != y || (z != 6 && !one_face) ||
        d.group_start != std::array<U, 3>{} || d.partial_workgroup_size != std::array<U, 3>{} ||
        d.indirect_args_address || !readable)
        return;
    const bool copy = words == 235 && d.pgm_rsrc1 == 0x2c00c2u && d.pgm_rsrc2 == 0xb84u;
    const bool filter = words == 154 && d.pgm_rsrc1 == 0x2c0104u && d.pgm_rsrc2 == 0xb88u;
    const bool convolve = (x == 8 || x == 4) && words == 207 && d.pgm_rsrc1 == 0x2c00c5u && d.pgm_rsrc2 == 0xb9cu;
    const bool lighting = (x == 8 || (x == 32 && words == 3295)) && d.pgm_rsrc2 == 0xba0u &&
                          ((words == 1198 && d.pgm_rsrc1 == 0x2c0186u) ||
                           (words == 3295 && d.pgm_rsrc1 == 0x2c024au));
    if (!convolve && !lighting && !filter && !(copy && x <= 16 && std::has_single_bit(x))) return;
    const auto read = [&](U root, U offset, std::span<U> image) {
        const auto address = d.user_data[root] | (std::uint64_t{d.user_data[root + 1]} << 32);
        if (!address || (address & 3u) || address > (1ull << 40) - 4u * offset - image.size_bytes()) return false;
        const GuestMemoryRange range{address + 4u * offset, image.size_bytes()};
        return memory.HasUniqueBacking(range) && readable(range) &&
               memory.VisitCpuSubresource(
                   range.address, range.size,
                   [](void* out, std::span<const std::byte> bytes) noexcept {
                       std::memcpy(out, bytes.data(), bytes.size());
                   },
                   image.data());
    };
    std::array<U, 8> source{}, target{};
    bool images_ready = false;
    if (convolve) {
        std::copy_n(d.user_data.begin(), 8, source.begin());
        images_ready = read(12, 0, target);
    } else if (lighting) {
        // Only the first sampled image and the six-face target.
        std::copy_n(d.user_data.begin() + 4, 8, target.begin());
        images_ready = read(12, 0, source);
    } else {
        images_ready = read(0, copy ? 8u : 182u, source) && read(copy ? 0u : 2u, 0, target);
    }
    if (!images_ready) {
        std::fprintf(stderr, "[armgt-direct-cube] words=%zu grid=%u table_ready=0\n", words, x);
        return;
    }
    const auto log = [&](const char* role, const auto& t, const auto& peer) {
        std::fprintf(stderr,
                     "[armgt-direct-cube] words=%zu grid=%u role=%s size=%ux%u data=%u number=%u layout=%u "
                     "kind=%u levels=%u/%u layers=%u/%u backing_layers=%u channels=%u/%u/%u/%u same_base=%u\n",
                     words, x, role, (t[2] & 16383u) + 1, ((t[2] >> 14) & 16383u) + 1, (t[1] >> 20) & 63u,
                     (t[1] >> 26) & 15u, (t[3] >> 20) & 31u, t[3] >> 28, (t[3] >> 12) & 15u, (t[3] >> 16) & 15u,
                     t[5] & 8191u, (t[5] >> 13) & 8191u, MetalGuestArrayBackingLayers(t), t[3] & 7u, (t[3] >> 3) & 7u,
                     (t[3] >> 6) & 7u, (t[3] >> 9) & 7u,
                     unsigned(MetalGuestTextureAddress(t[0], t[1]) ==
                              MetalGuestTextureAddress(peer[0], peer[1])));
    };
    log("source", source, target);
    log("target", target, source);
    if (lighting) {
        // Only inspect fixed-size image and sampler slots loaded from the
        // original user tables. No pixel, constant or secondary pointer reads.
        // The weather variant uses a larger table and its last scalar
        // buffer load reads dword 416 via a literal SMRD offset.
        const bool weather = words == 3295;
        const U image_count = weather ? 17 : 5, sampler_count = weather ? 7 : 3;
        static std::array<std::atomic_flag, 2> seen{};
        if (seen[weather].test_and_set(std::memory_order_relaxed)) return;
        U image_slots = 0, sampler_slots = 0;
        for (U pc = 0; pc < words;) {
            const auto op = direct::Decode(shader.code, pc);
            if (!op) return;
            pc += op->words;
            using F = direct::Format;
            const U dst = (op->lo >> 16) & 127;
            if (op->format == F::Sop1 || op->format == F::Sop2 || op->format == F::Sopk) {
                if (dst >= 12 && dst < 16) break;
            }
            if (op->format != F::Smrd) continue;
            const U start = (op->lo >> 15) & 127, root = (op->lo >> 9 & 63) * 2, off = op->lo & 255;
            if (op->lo & 256) {
                if (op->opcode == 3 && root == 12 && !(off % 8) && off / 8 < image_count)
                    image_slots |= 1u << (off / 8);
                if (op->opcode == 2 && root == 14 && !(off % 4) && off / 4 < sampler_count)
                    sampler_slots |= 1u << (off / 4);
            }
            if (start < 16 && start + (1u << (op->opcode & 7)) > 12) break;
        }
        if (image_slots != (1u << image_count) - 1 || sampler_slots != (1u << sampler_count) - 1) return;
        std::array<U, 16 * 8> views{};
        std::array<U, 7 * 4> samplers{};
        const auto mapping = memory.MappingGeneration(), sequence = memory.RendererWriteSequence();
        if (!read(12, 8, std::span{views}.first((image_count - 1) * 8)) ||
            !read(14, 0, std::span{samplers}.first(sampler_count * 4)) ||
            mapping != memory.MappingGeneration() || sequence != memory.RendererWriteSequence()) {
            std::fprintf(stderr, "[armgt-direct-sky] tables_ready=0\n");
            return;
        }
        for (U i = 0; i < image_count - 1; ++i) {
            char name[16]{};
            std::snprintf(name, sizeof(name), "input%u", i + 1);
            std::array<U, 8> t{};
            std::copy_n(views.begin() + 8 * i, 8, t.begin());
            if ((t[3] >> 28) < 8 || !MetalGuestTextureAddress(t[0], t[1]))
                std::fprintf(stderr, "[armgt-direct-sky] role=%s present=0\n", name);
            else
                log(name, t, target);
        }
        const U stride = (d.user_data[1] >> 16) & 16383u;
        const auto bytes = std::uint64_t{d.user_data[2]} * std::max(1u, stride);
        std::fprintf(stderr, "[armgt-direct-sky] tables_ready=1 prefix=%u linear=%u\n", unsigned(bytes >= (weather ? 417u : 81u) * 4),
                     unsigned(!(d.user_data[1] >> 30) && !(d.user_data[3] & 0xc7800000u)));
        for (U i = 0; i < sampler_count; ++i) {
            const U s = samplers[i * 4], f = samplers[i * 4 + 2], b = samplers[i * 4 + 3];
            std::fprintf(stderr,
                         "[armgt-direct-sky] sampler=%u clamp=%u/%u/%u min_mag=%u/%u mip=%u z=%u "
                         "border=%u default_lod=%u other=%u\n",
                         i, s & 7u, (s >> 3) & 7u, (s >> 6) & 7u, (f >> 22) & 3u, (f >> 20) & 3u,
                         (f >> 26) & 3u, (f >> 24) & 3u, b >> 30, unsigned(samplers[i * 4 + 1] == 0xfff000u),
                         unsigned((s & ~0x1ffu) || (f & ~0xff00000u) || (b & 0x3fffffffu)));
        }
        return;
    }
    if (convolve) {
        // Inspect only the mode and declared bounds. Never follow the buffer.
        std::array<U, 4> buffer{};
        const bool present = read(12, 8, buffer);
        const auto stride = (buffer[1] >> 16) & 16383u;
        const auto bytes = std::uint64_t{buffer[2]} * std::max(1u, stride);
        const auto s = d.user_data[8], f = d.user_data[10], b = d.user_data[11];
        std::fprintf(stderr,
                     "[armgt-direct-cube-convolve] clamp=%u/%u/%u min_mag=%u/%u mip=%u z=%u "
                     "border=%u default_lod=%u other=%u buffer_ready=%u linear=%u prefix=%u "
                     "stride0=%u stride4=%u unsized=%u\n",
                     s & 7u, (s >> 3) & 7u, (s >> 6) & 7u, (f >> 22) & 3u, (f >> 20) & 3u,
                     (f >> 26) & 3u, (f >> 24) & 3u, b >> 30, unsigned(d.user_data[9] == 0xfff000u),
                     unsigned((s & ~0x1ffu) || (f & ~0xff00000u) || (b & 0x3fffffffu)), unsigned(present),
                     unsigned(present && !(buffer[1] & 0xc0000000u) && !(buffer[3] & 0xc7800000u)),
                     unsigned(present && bytes >= 44 * sizeof(U)), unsigned(present && !stride),
                     unsigned(present && stride == 4), unsigned(present && buffer[2] == ~0u));
        return;
    }
    const auto layout = [copy](const auto& image, bool destination) {
        const auto side = (image[2] & 16383u) + 1;
        if (side == 64 || side == 128) {
            const auto single = side == 128 ? cube_copy::kSky128 : cube_copy::kSkyCopy;
            return destination ? cube_copy::TargetLayout(single, image) : single;
        }
        if (!copy && side == 32) {
            if (((image[1] >> 20) & 63u) == 7u)
                return destination ? cube_copy::TargetLayout(cube_copy::kSkySmall, image) : cube_copy::kSkySmall;
            if (destination) return cube_copy::kSmallTarget;
        }
        return destination ? cube_copy::kTarget : cube_copy::kSource;
    };
    const auto src = layout(source, false), dst = layout(target, true);
    const auto selected = [](auto image, U cube, U level, cube_copy::Layout shape) {
        return cube_copy::Select(image, cube, level, shape).has_value();
    };
    if (filter) {
        // Skip the coefficient table and weight. Only sampler mode and
        // destination shape determine whether this specialization can bind.
        std::array<U, 4> sampler{};
        std::array<U, 2> shape{};
        std::array<U, 1> cube{};
        if (!read(0, 190, sampler) || !read(0, 195, shape) || !read(2, 8, cube)) {
            std::fprintf(stderr, "[armgt-direct-cube-filter] ready=0\n");
            return;
        }
        const auto [s, lod, f, b] = sampler;
        const U side = shape[0] <= dst.last ? dst.side >> shape[0] : 0;
        const U native = shape[0] <= 14 ? ((target[2] & 16383u) + 1) >> shape[0] : 0;
        std::fprintf(stderr,
                     "[armgt-direct-cube-filter] ready=1 clamp=%u/%u/%u min_mag=%u/%u mip=%u z=%u "
                     "border=%u default_lod=%u other=%u cube_valid=%u mip_valid=%u extent=%u "
                     "last=%u dispatch_covers=%u source_ok=%u target_ok=%u native_extent=%u\n",
                     s & 7u, (s >> 3) & 7u, (s >> 6) & 7u, (f >> 22) & 3u, (f >> 20) & 3u,
                     (f >> 26) & 3u, (f >> 24) & 3u, b >> 30, unsigned(lod == 0xfff000u),
                     unsigned((s & ~0x1ffu) || (f & ~0xff00000u) || (b & 0x3fffffffu)),
                     unsigned(cube[0] < dst.cubes), unsigned(side != 0), unsigned(side && shape[1] == side),
                     unsigned(side && shape[1] == side - 1), unsigned(side && side <= x * 8),
                     unsigned(selected(source, 0, 0, src)), unsigned(selected(target, cube[0], shape[0], dst)),
                     unsigned(native && shape[1] == native));
    }
    if (copy) {
        std::array<U, 6> shape{};
        const bool ready = read(0, 16, shape);
        std::fprintf(stderr,
                     "[armgt-direct-cube-shape] ready=%u base_extent=%u cubes_valid=%u mips_valid=%u "
                     "same_level=%u backing_valid=%u source_ok=%u target_ok=%u native_extent=%u\n",
                     unsigned(ready), unsigned(ready && shape[4] == src.side && shape[5] == src.side),
                     unsigned(ready && shape[0] < dst.cubes && shape[2] == 0),
                     unsigned(ready && shape[3] <= src.last && shape[1] <= dst.last),
                     unsigned(ready && shape[1] == shape[3]),
                     unsigned((source[4] & 8191u) == 0 && (target[4] & 8191u) == dst.cubes - 1),
                     unsigned(ready && selected(source, shape[2], shape[3], src)),
                     unsigned(ready && selected(target, shape[0], shape[1], dst)),
                     unsigned(ready && shape[4] == ((target[2] & 16383u) + 1) &&
                              shape[5] == (((target[2] >> 14) & 16383u) + 1)));
    }
}
} // namespace armgt::metal
