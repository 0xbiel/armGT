#pragma once

#include "metal_direct_compute.h"
#include "metal_direct_reflection_atlas.h"
#include "metal_direct_packed_filter.h"

#include <armgt/guest_memory_map.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <string>
#include <optional>
#include <span>
#include <vector>

namespace armgt::metal::cube_copy {
using direct::Format;
using direct::Instruction;
using U = std::uint32_t;
// Interpret only the operations needed to validate a four-quadrant
// IMAGE_LOAD_MIP -> MED3 -> IMAGE_STORE_MIP cube copy. Every write must
// have the exact XY predicate, source component, mip and layer provenance.
// A branch may only skip its entire quadrant when no active lanes remain.
class Proof {
public:
    static std::optional<std::array<U, 4>> Limits(const direct::Program& p) { return Proof{}.Run(p); }

private:
    enum Op {
        Unknown,
        Input,
        Const,
        Table,
        Local,
        Group,
        All,
        Add,
        Shl,
        Shr,
        And,
        Or,
        AndPair,
        Mul,
        Bfe,
        Gt,
        Sad,
        Pixel,
        Clamp
    };
    struct Node {
        Op op;
        U a, b;
        bool operator==(const Node&) const = default;
    };
    std::vector<Node> graph{{Unknown, 0, 0}};
    std::array<U, 512> reg{}, saved{};
    std::array<std::array<U, 2>, 4> addr{};
    std::array<U, 4> guard{}, clamp{};
    std::bitset<128> pending_s, saved_s;
    std::bitset<256> pending_v, saved_v;
    U block = 0, active = 0, end = 0, pc = 0;
    bool loaded = false, stored = false, need_branch = false;
    U Ref(Op op, U a = 0, U b = 0) {
        if ((op == Add || op == And || op == Or || op == Mul || op == AndPair) && a > b) std::swap(a, b);
        Node n{op, a, b};
        auto it = std::find(graph.begin(), graph.end(), n);
        if (it != graph.end()) return it - graph.begin();
        graph.push_back(n);
        return graph.size() - 1;
    }
    U T(U word) { return Ref(Table, word); }
    U C(U n) { return Ref(Const, n); }
    U Read(U r) const {
        if (r >= reg.size() || (r < 128 && pending_s[r]) || (r >= 256 && pending_v[r - 256])) return 0;
        return reg[r];
    }
    U Mask(U r) const { return (r <= 30 || r == 106) && !(r & 1) && Read(r) == Read(r + 1) ? Read(r) : 0; }
    bool Load(Instruction i) {
        const U op = i.opcode, off = i.lo & 255, to = (i.lo >> 15) & 127;
        if ((i.lo & 0x7f00u) != 0x100u || op < 1 || op > 4 || off + (1u << op) > 22 || to + (1u << op) > 32 ||
            Read(0) != Ref(Input, 0) || Read(1) != Ref(Input, 1))
            return false;
        for (U j = 0; j < (1u << op); ++j) {
            if (pending_s[to + j]) return false;
            reg[to + j] = T(off + j);
            pending_s.set(to + j);
        }
        return true;
    }
    bool Scalar(Instruction i) {
        U dst = (i.lo >> 16) & 127, x = i.lo & 255, y = (i.lo >> 8) & 255;
        U a = Read(x), b = Read(y);
        if (i.format == Format::Sop1) {
            if (i.opcode == 4) {
                if (dst != 126 || !active || !stored || end != pc || Mask(x) != Ref(All)) return false;
                // Values written on only one arm do not dominate the next quadrant.
                for (U j = 0; j < reg.size(); j++)
                    if (reg[j] != saved[j]) reg[j] = 0;
                pending_s |= saved_s;
                pending_v |= saved_v;
                active = end = 0;
                loaded = stored = false;
                ++block;
                return block < 4;
            }
            if ((dst >= 32 && dst != 106 && dst != 107) || pending_s[dst]) return false;
            if (i.opcode == 36) {
                if (active || dst > 106 || (dst & 1) || pending_s[dst + 1] || !Mask(x)) return false;
                active = Mask(x);
                saved = reg;
                saved_s = pending_s;
                saved_v = pending_v;
                need_branch = true;
                reg[dst] = reg[dst + 1] = Ref(All);
                return true;
            }
            if (i.opcode != 3 || !a || graph[a].op == Gt || graph[a].op == AndPair || graph[a].op == All) return false;
            reg[dst] = a;
            return true;
        }
        if ((dst >= 32 && dst != 106 && dst != 107) || pending_s[dst] || !a || !b) return false;
        Op op = Unknown;
        switch (i.opcode) {
        case 2:
            op = Add;
            break;
        case 14:
            op = And;
            break;
        case 15:
            if (dst > 106 || (dst & 1) || pending_s[dst + 1] || !Mask(x) || !Mask(y)) return false;
            reg[dst] = reg[dst + 1] = Ref(AndPair, a, b);
            return true;
        case 16:
            op = Or;
            break;
        case 30:
            op = Shl;
            break;
        case 32:
            op = Shr;
            break;
        case 38:
            op = Mul;
            break;
        case 39:
            op = Bfe;
            break;
        default:
            return false;
        }
        reg[dst] = Ref(op, a, b);
        return true;
    }
    bool Vector(Instruction i) {
        auto d = direct::DecodeVector(i);
        if (!d || d->form != direct::VectorForm::Normal || d->writes_exec ||
            (i.format == Format::Vop3 && ((i.lo & 0xf00u) || i.hi >> 27)))
            return false;
        U a = Read(d->src[0]), b = Read(d->src[1]), c = Read(d->src[2]);
        if (!a || (d->count >= 2 && !b) || (d->count >= 3 && !c)) return false;
        if (!active && i.opcode == 196 && (d->mask_dst <= 30 || d->mask_dst == 106) && !pending_s[d->mask_dst] &&
            !pending_s[d->mask_dst + 1]) {
            reg[d->mask_dst] = reg[d->mask_dst + 1] = Ref(Gt, a, b);
            return true;
        }
        if (d->dst < 256 || d->dst >= 268 || pending_v[d->dst - 256]) return false;
        if (i.format == Format::Vop1 && i.opcode == 1)
            reg[d->dst] = a;
        else if (i.opcode == 349 && b == C(0))
            reg[d->dst] = Ref(Sad, a, c);
        else if (i.opcode == 343 && c == C(0) && graph[a].op == Const && graph[a].a >= 0x3f800000u &&
                 graph[a].a < 0x7f800000u)
            reg[d->dst] = Ref(Clamp, a, b);
        else
            return false;
        return true;
    }
    bool Image(Instruction i) {
        bool read = i.opcode == 1;
        if ((!read && i.opcode != 9) || i.lo != (0xf0004f00u | (U(i.opcode) << 18)) || i.hi >> 21 || !active ||
            active != guard[block] || read == loaded || stored)
            return false;
        U base = (i.hi >> 16 & 31) * 4, offset = read ? 8 : 0, xy = 256 + (i.hi & 255), data = 256 + (i.hi >> 8 & 255);
        if (xy > 264 || data > 264 || base > 24) return false;
        for (U j = 0; j < 8; ++j) {
            U e = T(offset + j);
            if (j == 3) e = Ref(Or, C(0xd0000000u), Ref(And, e, C(0xfffffffu)));
            if (j == 4) {
                U depth = Ref(Add, Ref(Mul, Ref(Bfe, e, C(13u << 16)), C(6)), C(5));
                e = Ref(Or, Ref(And, C(8191), depth), Ref(And, e, C(0xffffe000u)));
            }
            if (Read(base + j) != e) return false;
        }
        const U cube = read ? 18 : 16;
        if (Read(xy) != addr[block][0] || Read(xy + 1) != addr[block][1] ||
            Read(xy + 2) != Ref(Add, Ref(Group, 2), Ref(Mul, C(6), T(cube))) || Read(xy + 3) != T(cube + 1))
            return false;
        for (U k = 0; k < 4; ++k) {
            if (read) {
                if (pending_v[data + k - 256]) return false;
                reg[data + k] = Ref(Pixel, k, block);
                pending_v.set(data + k - 256);
            } else {
                auto px = graph[Read(data + k)];
                if (px.op != Clamp || px.b != Ref(Pixel, k, block) || (clamp[k] && px.a != clamp[k])) return false;
                clamp[k] = px.a;
            }
        }
        if (read)
            loaded = true;
        else
            stored = true;
        return true;
    }
    std::optional<std::array<U, 4>> Run(const direct::Program& p) {
        if (!p || p.loops || p.instructions.empty() || p.instructions.size() > 256 ||
            p.control.size() != p.instructions.size())
            return {};
        graph.reserve(256);
        reg[0] = Ref(Input, 0);
        reg[1] = Ref(Input, 1);
        for (U k = 0; k < 3; ++k) reg[2 + k] = Ref(Group, k);
        for (U k = 0; k < 2; ++k) reg[256 + k] = Ref(Local, k);
        for (U j = 0; j < 65; ++j) reg[128 + j] = C(j);
        for (U j = 1; j <= 16; ++j) reg[192 + j] = C(-j);
        for (U j = 0; j < 8; ++j) reg[240 + j] = C(std::bit_cast<U>((j & 1 ? -0.5f : 0.5f) * float(1u << (j / 2))));
        for (U q = 0; q < 4; ++q) {
            std::array<U, 2> within{};
            for (U j = 0; j < 2; ++j) {
                U coord = Ref(Sad, Ref(Shl, Ref(Group, j), C(4)), Ref(Local, j));
                if (q & (1u << j)) coord = Ref(Sad, C(8), coord);
                addr[q][j] = coord;
                within[j] = Ref(Gt, Ref(Shr, T(20 + j), T(17)), coord);
            }
            guard[q] = Ref(AndPair, within[0], within[1]);
        }
        for (pc = 0; pc < p.instructions.size(); ++pc) {
            const auto& i = p.instructions[pc];
            reg[255] = C(i.hi);
            if (need_branch && (i.format != Format::Sopp || i.opcode != 8)) return {};
            if (end && pc > end) return {};
            bool ok = false;
            switch (i.format) {
            case Format::Sopp:
                if (i.opcode == 1) ok = i.lo == 0xbf810000u && pc + 1 == p.instructions.size() && end == pc;
                if (i.opcode == 8) {
                    ok = need_branch && p.control[pc].action == direct::FlowAction::SkipIf;
                    need_branch = false;
                    end = p.control[pc].target;
                }
                if (i.opcode == 12) {
                    if (!(i.lo & 0xf00u)) pending_s.reset();
                    if (!(i.lo & 15u)) pending_v.reset();
                    ok = !(i.lo & 0xf080u);
                }
                break;
            case Format::Smrd:
                ok = Load(i);
                break;
            case Format::Sop1:
            case Format::Sop2:
                ok = Scalar(i);
                break;
            case Format::Vop1:
            case Format::Vop3:
            case Format::Vopc:
                ok = Vector(i);
                break;
            case Format::Mimg:
                ok = Image(i);
                break;
            default:
                return {};
            }
            if (!ok) return {};
        }
        if (!stored || block != 3) return {};
        for (auto& c : clamp) c = graph[c].a;
        return clamp;
    }
};
} // namespace armgt::metal::cube_copy
namespace armgt::metal::cube_copy {
constexpr U kUserWords = 16;
constexpr U kWords = kUserWords + 22;
constexpr U kBinding = 16;
constexpr auto kType = MetalGuestTextureType::Texture2DArray;
constexpr auto kFormat = MetalGuestTextureFormat::Rg11b10Float;
struct Layout {
    U side, last, cubes;
    bool reverse, padded;
};
constexpr Layout kSource{256, 8, 1, false, true}, kTarget{256, 8, 3, false, true};
constexpr Layout kSmallTarget{32, 0, 3, false, false}, kSkyCopy{64, 6, 1, true, true};
constexpr Layout kSkySmall{32, 0, 1, true, false};
constexpr Layout kSky128{128, 7, 1, true, true};
constexpr Layout TargetLayout(Layout single, std::span<const U, 8> target) {
    if (single.reverse && single.cubes == 1) {
        const U count = (target[4] & 8191u) + 1;
        if (single.padded) {
            if (const auto atlas = FindDirectReflectionAtlas(single.side, single.last + 1, count))
                single.cubes = atlas->cubes;
        } else if (single.side == 32 && single.last == 0 &&
                   (FindDirectReflectionAtlas(64, 7, count) || FindDirectReflectionAtlas(128, 8, count))) {
            single.cubes = count;
        }
    }
    return single;
}
using Registers = std::span<const U, kUserWords>;
using Shape = std::array<U, 3>;

inline bool Overlap(const GuestMemoryMap* map, GuestMemoryRange a, GuestMemoryRange b) {
    return (a.address < b.address + b.size && b.address < a.address + a.size) ||
           (map && map->RangeMayFileAlias(a.address, a.size) && map->MayAlias(a, b));
}

// Preserve the backing count, pitch, padding and base address; project
// only the actual mip and the six consecutive faces used by this group.
// Decode the real array view after applying the two proven descriptor edits.
inline std::optional<GuestMemoryRange> Select(std::span<U, 8> d, U cube, U level, Layout layout) {
    const auto [side, last, cubes, reverse, padded] = layout;
    const U faces = 6 * cubes;
    // Data 7 physically exchanges red and blue when packed. The matching
    // reverse selectors restore RGB1 in Metal's native RG11B10 ordering.
    const U selectors = reverse ? 0x32eu : 0x3acu;
    if (cube >= cubes || level > last || (d[3] >> 28) != 11 || ((d[3] >> 20) & 31) != 13 ||
        bool(d[3] & (1u << 25)) != padded || (d[3] & 0xfffffu) != ((last << 16) | selectors) ||
        (d[1] & 0xfff00u) || ((d[1] >> 20) & 63) != (reverse ? 7u : 6u) || ((d[1] >> 26) & 15) != 7 ||
        (d[2] & 0x3fffu) != side - 1 || ((d[2] >> 14) & 0x3fffu) != side - 1 ||
        (d[4] & 8191u) != cubes - 1 || (d[5] & 0x3ffffffu) != ((faces - 1) << 13))
        return {};
    d[3] = (d[3] & 0x0ff00fffu) | 0xd0000000u | (level << 12) | (level << 16);
    d[4] = (d[4] & ~8191u) | (faces - 1);
    const U first = 6 * cube;
    d[5] = (d[5] & ~0x3ffffffu) | first | ((first + 5) << 13);
    bool oversized = false;
    const auto* t = DecodeMetalGuestTextureCached(d, kFormat, kType, &oversized);
    if (!t || oversized || t->layers != 6 || t->guest_first_layer != first || t->mips.size() != 1 ||
        t->sample_count != 1 || t->repack_11_11_10 != reverse || IsSparsePrtLayout(t->layout))
        return {};
    const auto& m = t->mips.front();
    if (m.width != (side >> level) || m.height != (side >> level) || m.depth != 1) return {};
    const GuestMemoryRange region{t->address + m.guest_offset, 6 * t->GuestLayerBytes(m)};
    // A six-face 256px weather target may be backed by 512-texel
    // rows. Keep the padded range intact for ownership and alias checks.
    const bool wide_sky = side == 256 && !last && cubes == 1 && reverse && !padded &&
                          ((d[4] >> 13) & 16383u) == 511 && m.pitch_blocks == 512;
    if (!region.size || region.size > ((wide_sky ? 3u : 2u) << 20)) return {};
    return region;
}

template <class Read> bool Bind(Registers regs, std::span<U> flat, Read read, const GuestMemoryMap* map = nullptr) {
    if (flat.size() != kWords) return false;
    auto t = flat.subspan(kUserWords);
    const GuestMemoryRange table{regs[0] | (std::uint64_t{regs[1]} << 32), t.size_bytes()};
    if (!table.address || (table.address & 3u) || table.address > (1ull << 40) - table.size ||
        !read(table.address, std::as_writable_bytes(t)))
        return false;
    std::ranges::copy(regs, flat.begin());
    // The guest guards coordinates against the base extent shifted by
    // target mip, and issues a same-coordinate load at the source mip.
    const auto src_layout = t[20] == kSky128.side ? kSky128 : t[20] == kSkyCopy.side ? kSkyCopy : kSource;
    if (t[20] != src_layout.side || t[20] != t[21] ||
        (src_layout.reverse ? t[19] != t[17] : t[19] > t[17])) return false;
    const auto target = TargetLayout(src_layout.reverse ? src_layout : kTarget, t.first<8>());
    auto dst = Select(t.first<8>(), t[16], t[17], target);
    auto src = Select(t.subspan<8, 8>(), t[18], t[19], src_layout);
    return dst && src && !Overlap(map, *dst, *src) && !Overlap(map, *dst, table) && !Overlap(map, *src, table);
}
inline bool Refresh(const MetalShaderInputMemory& mem, Registers regs, std::span<U> flat) {
    return Bind(regs, flat, [&](auto a, auto b) { return mem.Read(a, b); }, &mem.map);
}

inline std::string Emit(const std::array<U, 4>& limits) {
    std::string src = "#include <metal_stdlib>\nusing namespace metal;\n";
    src += kPackedFilterWrite;
    src += R"MSL(
kernel void armgt_direct_cube_copy(
        uint3 group [[threadgroup_position_in_grid]],
        uint3 lane [[thread_position_in_threadgroup]],
        texture2d_array<float, access::write> dst [[texture(0)]],
        texture2d_array<float, access::read> src [[texture(1)]]) {
    const uint4 limit=uint4()MSL";
    for (U i = 0; i < 4; i++) src += std::to_string(limits[i]) + (i < 3 ? "u, " : "u");
    src += R"MSL();
    if (group.z >= 6u) return;
    const uint2 size=uint2(dst.get_width(), dst.get_height());
    const uint2 base=16u*group.xy+lane.xy;
    for(uint q=0u;q<4u;++q) {
        uint2 xy=base+uint2((q&1u)*8u,(q>>1u)*8u);
        if(any(xy>=size))continue;
        // Packed unsigned input is non-negative. MED3(limit,value,+0)
        // maps NaNs to +0, keeps subnormals, and clips infinity to limit.
        uint4 pixel=as_type<uint4>(src.read(xy,group.z));
        pixel=select(min(limit,pixel),uint4(0u),pixel>uint4(0x7f800000u));
        dst.write(csFilteredPixel(as_type<float4>(pixel)),xy,group.z);
    }
}
)MSL";
    return src;
}

inline bool SupportsGrid(const MetalGuestComputeDispatch& d) {
    const auto [x, y, z] = d.group_count;
    return d.workgroup_size == Shape{8, 8, 1} && std::has_single_bit(x) && x <= 16 && x == y && z == 6 &&
           d.partial_workgroup_size == Shape{} && d.group_start == Shape{} && !d.indirect_args_address;
}

inline std::optional<MetalVerifiedComputeProgram>
Compile(const MetalGuestComputeDispatch& d, const MetalGuestShader& shader, const std::array<U, 4>& limits,
        MetalTessellationMslStage& msl, const MetalShaderInputReader& read, std::string& error,
        std::optional<MetalDirectComputeOverwrite>* overwrite) {
    // A smaller mip can use fewer XY groups. Covers still checks the
    // selected extent at dispatch, so a cropped grid preserves old pixels.
    if (!read || !SupportsGrid(d)) {
        error = "Direct compute cannot prove cube copy";
        return {};
    }
    std::array<U, kWords> snapshot{};
    if (!Bind(d.user_data, snapshot, read)) {
        error = "Direct compute requires disjoint cube views";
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
    msl.shader.entry_point = "armgt_direct_cube_copy";
    msl.shader.source = Emit(limits);
    for (U j = 0; j < 2; ++j) {
        msl.resources.push_back(
            {MetalTessellationResourceKind::StorageTexture, 0, kBinding + j, j, {}, 1, false, j == 0});
        out.stage.images.push_back({0, kBinding + j, kUserWords + j * 8, kFormat, kType, {}, false, j == 0});
    }
    if (overwrite) {
        auto& proof = overwrite->emplace();
        proof.lod = {0, kBinding, 0, false, true, {}};
        proof.coverage = {.descriptor_set = 0,
                          .descriptor_binding = kBinding,
                          .group_size = d.workgroup_size,
                          .texels_per_thread = {2, 2, 1},
                          .dimensions = 3};
        // A wider Z would touch another cube outside this six-face view.
        proof.matches_grid = SupportsGrid;
    }
    auto& srt = out.stage.srt.emplace();
    srt.dword_count = kWords;
    srt.refresh = [](const auto& mem, auto regs, auto flat, auto& err) {
        if (Refresh(mem, regs, flat)) return true;
        err = "Direct compute cube table changed";
        return false;
    };
    program.matches_specialization = [](const auto& mem, const auto& prog) {
        std::array<U, kWords> flat{};
        return Refresh(mem, prog.UserData(), flat);
    };
    return out;
}
} // namespace armgt::metal::cube_copy
