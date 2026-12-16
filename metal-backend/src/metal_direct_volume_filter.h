#pragma once

#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/metal_guest_texture.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace armgt::metal {

// Prove the write footprint independently of the filter arithmetic. Each
// 4x4x4 group adds its shifted group ID to the original local XYZ. The only
// EXEC update excludes lanes outside the three inclusive limits in the SRT.
// No later instruction may redirect a store, change EXEC or bypass a lane.
inline bool DirectVolumeFilterProgram(const direct::Program& program) {
    using U = std::uint32_t;
    using F = direct::Format;
    const auto& p = program.instructions;
    if (!program || program.loops || p.size() < 24 || p.size() > 192 ||
        p.back().format != F::Sopp || p.back().opcode != 1) return false;
    const auto scalar = [&](U n, U op, U dst, U a, U b) {
        const auto& i = p[n];
        return i.format == F::Sop2 && i.opcode == op && ((i.lo >> 16) & 127) == dst &&
               (i.lo & 255) == a && ((i.lo >> 8) & 255) == b;
    };
    const auto load = [&](const direct::Instruction& i, U count, U dst, U off) {
        return i.format == F::Smrd && i.opcode < 5 && (1u << i.opcode) == count &&
               ((i.lo >> 15) & 127) == dst && (i.lo & 0x7fff) == (256u | off);
    };
    const auto move = [](const direct::Instruction& i, U op, U dst, U src) {
        return i.format == F::Sop1 && i.opcode == op && ((i.lo >> 16) & 127) == dst &&
               (i.lo & 255) == src;
    };
    // Two user SGPRs hold the table root. Group IDs start at S2.
    if (!move(p[0], 3, 107, 255) || !load(p[1], 2, 6, 16) || !load(p[2], 1, 5, 18) ||
        !scalar(3, 30, 2, 2, 130) || !scalar(4, 30, 106, 3, 130) || !scalar(5, 30, 3, 4, 130))
        return false;
    const auto add = [&](U n, U base, U axis) {
        const auto v = direct::DecodeVector(p[n]);
        return p[n].format == F::Vop2 && p[n].opcode == 37 && v && v->dst == 256 + axis &&
               v->src[0] == base && v->src[1] == 256 + axis;
    };
    const auto outside = [&](U n, U mask, U limit, U axis) {
        const auto& i = p[n];
        const auto v = direct::DecodeVector(i);
        return (i.format == F::Vopc ||
                (i.format == F::Vop3 && !(i.lo & 0x1ff00u) && !(i.hi >> 18))) &&
               i.opcode == 193 && v && !v->writes_exec && v->mask_dst == mask &&
               v->src[0] == limit && v->src[1] == 256 + axis;
    };
    if (!add(6, 106, 1) || !add(7, 3, 2) || !add(8, 2, 0) ||
        p[9].format != F::Sopp || p[9].opcode != 12 || (p[9].lo & 0xf00u) ||
        !outside(10, 2, 5, 2) || !outside(11, 106, 7, 1) || !outside(12, 4, 6, 0) ||
        !scalar(13, 17, 106, 106, 2) || !scalar(14, 27, 106, 4, 106) ||
        !move(p[15], 36, 106, 106) || p[16].format != F::Sopp || p[16].opcode != 8 ||
        p[16].pc + 1 + (p[16].lo & 0xffffu) != p.back().pc) return false;

    // A single table load supplies the two 3D images. All VM instructions
    // before the final store are RGB loads from that same image class.
    std::array<U, 256> pending{};
    U issued = 0, complete = 0;
    bool loaded = false, descriptors_ready = false;
    for (std::size_t n = 17; n + 1 < p.size(); ++n) {
        const auto& i = p[n];
        if (i.format == F::Smrd) {
            if (loaded || !load(i, 16, 0, 0)) return false;
            loaded = true;
        } else if (i.format == F::Sopp) {
            if (i.opcode != 12) return false;
            if (loaded && !(i.lo & 0xf00u)) descriptors_ready = true;
            const auto vmcnt = i.lo & 15u;
            if (issued > vmcnt) complete = std::max(complete, issued - vmcnt);
        } else if (i.format == F::Sop1 || i.format == F::Sop2) {
            const U dst = (i.lo >> 16) & 127u;
            if (dst < 16 || dst >= 104 ||
                (i.format == F::Sop1 ? i.opcode != 3 : i.opcode != 2)) return false;
            // The filter preserves the table root. Clamped neighbour
            // coordinates use extent minus one before the table reload.
            if (i.format == F::Sop2 && (loaded || (i.lo & 255u) < 5 ||
                (i.lo & 255u) > 7 || ((i.lo >> 8) & 255u) != 193)) return false;
            if (loaded && !descriptors_ready && ((i.lo & 255u) < 16 ||
                (i.format == F::Sop2 && ((i.lo >> 8) & 255u) < 16))) return false;
        } else if (i.format == F::Mimg) {
            const bool last = n + 2 == p.size();
            const auto addr = i.hi & 255u, data = (i.hi >> 8) & 255u;
            if (!descriptors_ready || addr > 253 || data > 253 || data < 3 ||
                i.lo != (0xf0000700u | ((last ? 8u : 0u) << 18)) ||
                (i.hi >> 16) != (last ? 0u : 2u)) return false;
            for (U j = 0; j < 3; ++j)
                if (pending[addr+j] > complete || pending[data+j] > complete) return false;
            if (last) return !addr && issued == 9 && complete == issued;
            if (++issued > 9) return false;
            std::fill_n(pending.begin() + data, 3, issued);
        } else {
            if (i.format != F::Vop1 && i.format != F::Vop2 &&
                i.format != F::Vop3 && i.format != F::Vopc) return false;
            const auto v = direct::DecodeVector(i);
            if (!v || v->form != direct::VectorForm::Normal || v->writes_exec ||
                (v->mask_dst != 0xffff && v->mask_dst != 106) ||
                (v->mask_src != 0xffff && v->mask_src != 106) ||
                (v->dst != 0xffff && (v->dst < 259 || v->dst >= 512 || pending[v->dst-256] > complete)))
                return false;
            for (U j = 0; j < v->count; ++j) {
                const U src = v->src[j];
                if ((src >= 256 && (src >= 512 || pending[src-256] > complete)) ||
                    (loaded && !descriptors_ready && src < 16)) return false;
            }
        }
    }
    return false;
}

// Both packed guest formats must yield the same native RGB channels.
// Format 7 stores B10 low and R11 high. The layout conversion already
// repacks the fields and reverses the outer selectors.
inline const MetalGuestTexture* DirectVolumeFilterImage(std::span<const std::uint32_t, 8> d) {
    const auto data = (d[1] >> 20) & 63u;
    const auto channels = d[3] & 0xfffu;
    const bool rgb = data == 6 && (channels == 0x3ac || channels == 0xfac);
    const bool packed_bgr = data == 7 && channels == 0x32e;
    if ((d[3] >> 28) != 10 || (d[3] & 0xff000u) || (d[1] & 0xfff00u) ||
        ((d[1] >> 26) & 15u) != 7 || (!rgb && !packed_bgr)) return nullptr;
    const auto* t = DecodeMetalGuestTextureCached(d, MetalGuestTextureFormat::Rg11b10Float,
                                                   MetalGuestTextureType::Texture3D);
    using S = MetalGuestSwizzle;
    if (!t || t->layers != 1 || t->mips.size() != 1 || t->sample_count != 1 ||
        t->guest_first_layer || t->mips.front().guest_offset || t->mips.front().depth <= 1 ||
        (t->layout != MetalGuestTextureLayout::Thin1D && t->layout != MetalGuestTextureLayout::Thick1D) ||
        t->repack_11_11_10 != packed_bgr || t->swizzle[0] != S::Red ||
        t->swizzle[1] != S::Green || t->swizzle[2] != S::Blue) return nullptr;
    return t;
}

} // namespace armgt::metal
