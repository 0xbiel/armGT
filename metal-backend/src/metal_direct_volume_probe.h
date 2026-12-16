#pragma once

#include <armgt/direct/decode.hpp>
#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_backend.hpp>
#include <armgt/metal_guest_shader.hpp>

#include <array>
#include <cstdio>
#include <cstring>

namespace armgt::metal {

// Diagnostic only, called under the backend lock once per unique compute
// program in the bounded private probe. Compare bases within this sequence.
// Equality is not a storage or ownership proof. No addresses are reported.
struct DirectVolumeProbe {
    using U = std::uint32_t;
    using Q = std::uint64_t;
    using Group = std::array<U, 3>;
    std::array<Q, 3> prior{};

    template<class Readable>
    void Observe(const MetalGuestComputeDispatch& d, const MetalGuestShader& shader,
                 const GuestMemoryMap& map, Readable&& readable) {
        const auto n = shader.code.size();
        if (d.indirect_args_address || d.group_start != Group{}) return;
        const bool collated = d.workgroup_size == Group{8,8,1} && d.group_count == Group{15,9,1};
        const bool seed = collated && n == 107 && d.pgm_rsrc1 == 0x2c0102 && d.pgm_rsrc2 == 0x988;
        const bool light = collated && n == 744 && d.pgm_rsrc1 == 0x2c01ca && d.pgm_rsrc2 == 0x984;
        const bool filter = n == 150 && d.pgm_rsrc1 == 0x2c0088 && d.pgm_rsrc2 == 0x1384 &&
            d.workgroup_size == Group{4,4,4} && d.group_count == Group{30,17,32};
        if (!(seed || light || filter)) return;
        if (seed) prior = {};
        const auto previous = prior;
        if (filter) prior = {};
        if (light) prior[1] = prior[2] = 0;
        // Only walk the observed immediate-address SMRD loads. A different
        // program of the same size must not introduce another indirection.
        const auto load = [&](U pc, U op, U dst, U base, U offset) {
            const auto i = direct::Decode(shader.code, pc);
            return i && i->format == direct::Format::Smrd && i->opcode == op &&
                ((i->lo >> 15) & 127u) == dst && ((i->lo >> 9) & 63u) == base &&
                (i->lo & 511u) == (256u | offset);
        };
        if ((seed && !load(65,3,28,0,0)) || (filter && !load(25,4,0,0,0)) ||
            (light && (!load(2,1,44,0,0) || !load(90,4,4,22,0) || !load(143,4,20,22,16) ||
                       !load(66,3,12,22,32) || !load(167,2,32,22,44)))) return;
        const auto generation = map.MappingGeneration(), sequence = map.RendererWriteSequence();
        const auto pointer = [](const auto& words) { return Q{words[0]} | (Q{words[1]} << 32); };
        const auto copy = [&](Q address, std::span<U> out) {
            const GuestMemoryRange range{address, out.size_bytes()};
            return address && !(address & 3u) && address <= kLiverpoolGpuAddressLimit - range.size &&
                map.HasUniqueBacking(range) && !map.RangeMayFileAlias(address, range.size) && readable(range) &&
                map.VisitCpuSubresource(address, range.size,
                    [](void* dst, std::span<const std::byte> bytes) noexcept {
                        std::memcpy(dst, bytes.data(), bytes.size());
                    }, out.data());
        };
        const auto root = pointer(d.user_data);
        std::array<U, 2> child{};
        std::array<U, 48> words{};
        const auto table = std::span(words).first(seed ? 8 : light ? 48 : 16);
        const auto stable = [&] {
            return generation == map.MappingGeneration() && sequence == map.RendererWriteSequence();
        };
        if ((light && (!copy(root, child) || !stable())) ||
            !copy(light ? pointer(child) : root, table) || !stable()) {
            std::fprintf(stderr, "[armgt-direct-volume] words=%zu table_ready=0\n", n);
            return;
        }
        const U images = seed ? 1 : light ? 5 : 2;
        for (U i = 0; i < images; ++i) {
            const auto t = table.subspan(i * 8, 8);
            const auto base = MetalGuestTextureAddress(t[0], t[1]);
            const auto kind = t[3] >> 28;
            if (!IsAddressableMetalGuestTexture(base) || kind < 8 || HasReservedTextureSelector(t[3])) {
                std::fprintf(stderr, "[armgt-direct-volume] words=%zu image=%u bound=0\n", n, i);
                continue;
            }
            if (seed) prior[0] = base;
            if (light && i < 2) prior[1+i] = base;
            const auto pitch = (t[4] >> 13) & 16383u;
            const auto width = (t[2] & 16383u) + 1;
            std::fprintf(stderr, "[armgt-direct-volume] words=%zu image=%u output=%u size=%ux%ux%u pitch=%u "
                         "data=%u number=%u layout=%u kind=%u levels=%u/%u channels=%u/%u/%u/%u "
                         "same_seed=%u same_light=%u/%u\n", n, i, unsigned(i == 0 || (light && i == 1)),
                         width, ((t[2] >> 14) & 16383u) + 1, kind == 10 ? (t[4] & 8191u) + 1 : 1,
                         pitch ? pitch + 1 : width, (t[1] >> 20) & 63u, (t[1] >> 26) & 15u,
                         (t[3] >> 20) & 31u, kind, (t[3] >> 12) & 15u, (t[3] >> 16) & 15u,
                         t[3] & 7u, (t[3] >> 3) & 7u, (t[3] >> 6) & 7u, (t[3] >> 9) & 7u,
                         unsigned(base == previous[0]), unsigned(base == previous[1]), unsigned(base == previous[2]));
        }
        if (light) {
            // The optional depth sample and shadow branch have independent
            // live predicates. Never report a failed read as a false flag.
            std::array<U, 2> shadow_table{}, check_child{}, check_shadow{};
            std::array<U, 1> depth{}, shadow{};
            const auto at = [&](Q base, U offset, std::span<U> out) {
                return base && base < kLiverpoolGpuAddressLimit && copy(base + Q{offset} * 4, out);
            };
            if (load(42,0,20,22,126) && load(291,1,50,0,4) && load(303,0,20,25,48) &&
                at(root, 4, shadow_table) && at(pointer(child), 126, depth) &&
                at(pointer(shadow_table), 48, shadow) && copy(root, check_child) &&
                check_child == child && at(root, 4, check_shadow) && check_shadow == shadow_table &&
                stable()) {
                std::fprintf(stderr, "[armgt-direct-volume] words=%zu depth_enabled=%u shadow_enabled=%u\n",
                             n, unsigned(depth[0] != 0), unsigned(shadow[0] > 0));
            }
            const auto s = table.last<4>();
            std::fprintf(stderr, "[armgt-direct-volume] words=%zu clamp=%u/%u/%u pixel=%u min_mag=%u/%u "
                         "mip=%u z=%u border=%u default_lod=%u\n", n, s[0] & 7u, (s[0] >> 3) & 7u,
                         (s[0] >> 6) & 7u, (s[0] >> 15) & 1u, (s[2] >> 22) & 3u, (s[2] >> 20) & 3u,
                         (s[2] >> 26) & 3u, (s[2] >> 24) & 3u, s[3] >> 30, unsigned(s[1] == 0xfff000u));
        }
    }
};

} // namespace armgt::metal
