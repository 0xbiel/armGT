#pragma once

#include "metal_direct_volume_light.h"
#include "metal_direct_cube_copy.h"

namespace armgt::metal::volume::scatter {

// A work item owns one froxel, writing two independent RGB volumes. The
// scalar ABI is a 26 x float4 buffer followed by per-dispatch image tables.
// Keep the original extent words available for the guest's camera math.
struct Inputs {
    static constexpr U constants = 16;
    static constexpr U targets = constants + 104;
    static constexpr U sources = targets + 16;
    static constexpr U count = sources + 40;
    static constexpr std::array<U,8> filters{
        0x24,0xfff000,0xa500000,0, 0x20,0xfff000,0x2500000,0
    };

    struct Layout {
        bool volume, zero_ramp;
        bool operator==(const Layout&) const = default;
    };

    static Layout Shape(std::span<const U> flat) {
        return {flat[sources + 3] == 0xa5300924u, flat[sources + 35] == 0x94800000u};
    }

    template<class Read>
    static bool Resolve(RegisterWords regs, std::span<U> flat, Read read, const GuestMemoryMap* map) {
        if (flat.size() != count || (regs[1] & 0xffffff00u) != 16u << 16 ||
            regs[2] != 26 || regs[3] != 0x20077facu ||
            !std::ranges::equal(regs.subspan<4,8>(), filters)) return false;
        const GuestMemoryRange buffer{regs[0] | (Q{regs[1]&255u} << 32), 416};
        const GuestMemoryRange src{regs[12] | (Q{regs[13]} << 32), 160};
        const GuestMemoryRange dst{regs[14] | (Q{regs[15]} << 32), 64};
        auto load = [&](GuestMemoryRange r, U off) {
            return InputRange(r) && read(r.address,std::as_writable_bytes(flat.subspan(off,r.size/4)));
        };
        if (!load(buffer,constants) || !load(src,sources) || !load(dst,targets)) return false;
        std::ranges::copy(regs,flat.begin());
        const auto u = flat.subspan(constants);
        const auto w = u[100], h = u[101], z = u[102];
        if (!((w == 80 && h == 32) || (w == 40 && h == 16)) || z != 40) return false;
        std::array<GuestMemoryRange,7> storage{};
        for (U j = 0; j < 2; ++j) {
            const auto d = flat.subspan(targets + 8*j,8).first<8>();
            const auto r = Packed(d,w,h,z);
            if (!r || (d[2] & 0xfffffffu) != ((w-1) | ((h-1) << 14))) return false;
            storage[j] = *r;
        }
        for (U j = 0; j < 5; ++j) {
            const auto d = flat.subspan(sources + 8*j,8).first<8>();
            if ((d[1] & 0xfff00u) || d[6] || d[7]) return false;
            Pixel format = Pixel::Rg11b10Float;
            auto type = Texture::Texture2D;
            U width = 64, height = 64;
            if (!j) {
                if ((d[1] & ~255u) != 0x100000u) return false;
                format = Pixel::R8Unorm;
                if (Shape(flat).volume) {
                    type = Texture::Texture3D;
                    width = w;
                    height = h;
                } else {
                    // Constant white or black fallback, independent of the texel.
                    if (d[3] != 0x94800249u && d[3] != 0x94800000u) return false;
                    width = height = 1;
                }
            } else if (j < 3) {
                std::array<U,8> view;
                std::ranges::copy(d,view.begin());
                if (!cube_copy::Select(view,0,0,{64,1,1,true,true})) return false;
                type = Texture::Texture2DArray;
            } else if (j == 3) {
                if ((d[1] & ~255u) != 0x1c600000u || d[3] != 0x94d003acu) return false;
            } else if (Shape(flat).zero_ramp) {
                if ((d[1] & ~255u) != 0x100000u) return false;
                format = Pixel::R8Unorm;
                width = height = 1;
            } else {
                if ((d[1] & ~255u) != 0x1c200000u || d[3] != 0x94800004u) return false;
                width = 16;
                height = 1;
                format = Pixel::R16Float;
            }
            bool oversized = false;
            const bool cube = type == Texture::Texture2DArray;
            const auto* tex = DecodeMetalGuestTextureCached(d,format,type,&oversized);
            if (!tex || oversized || tex->sample_count != 1 || tex->guest_first_layer ||
                tex->min_lod_fixed || tex->mips.size() != (cube ? 2 : 1) || tex->layers != (cube ? 6 : 1) ||
                tex->mips[0].width != width || tex->mips[0].height != height ||
                (type==Texture::Texture3D && tex->mips[0].depth!=z) ||
                tex->mips[0].guest_offset || IsSparsePrtLayout(tex->layout)) return false;
            storage[j+2] = {tex->address,tex->GuestReadBytes()};
            if (!storage[j+2].size || !InputRange(storage[j+2])) return false;
        }
        for (U j = 0; j < 2; ++j) {
            for (auto r : {buffer,src,dst}) if (Overlap(map,storage[j],r)) return false;
            for (U k = j+1; k < storage.size(); ++k) if (Overlap(map,storage[j],storage[k])) return false;
        }
        return true;
    }

    static bool Refresh(const MetalShaderInputMemory& mem, RegisterWords regs, std::span<U> flat) {
        return Resolve(regs,flat,[&](auto a,auto s) { return mem.Read(a,s); },&mem.map);
    }
};

// The prologue makes a 3D ID from an 8x8 group. The stores below use that
// exact ID, not addresses inferred from the size or hash of the program.
class Kernel {
    std::array<Op,630> ops{};
    Inputs::Layout layout{};
    Text body;
    static Text N(U n) { return std::to_string(n); }
    static Text Vg(U n) { return "v[" + N(n) + "]"; }
    void Emit(const Text& line) { body += "    " + line + "\n"; }
    bool S1(U pc, U op, U dst, U src) const {
        const auto& i = ops[pc];
        return i.words && i.format == F::Sop1 && i.opcode == op &&
               ((i.lo >> 16) & 127u) == dst && (i.lo & 255u) == src;
    }
    bool S2(U pc, U op, U dst, U a, U b) const {
        const auto& i = ops[pc];
        return i.format == F::Sop2 && i.opcode == op && (i.lo & 0x7fffffu) == (dst << 16 | b << 8 | a);
    }
    bool Load(U pc, U op, U dst, U base, U offset) const {
        const auto& i = ops[pc];
        return i.format == F::Smrd && i.opcode == op &&
               (i.lo & 0x3fffffu) == (dst << 15 | base << 8 | 256u | offset);
    }
    bool Wait(U pc, U vm = 15, U lgkm = 0) const {
        const auto& i = ops[pc];
        return i.format == F::Sopp && i.opcode == 12 && (i.lo & 0xff0fu) == (lgkm << 8 | vm);
    }
    bool Branch(U pc, U op, U target) const {
        const auto& i = ops[pc];
        return i.format == F::Sopp && i.opcode == op &&
               int(pc) + 1 + static_cast<std::int16_t>(i.lo) == int(target);
    }
    bool Compare(U pc, U op, U a, U b) const {
        const auto& i = ops[pc];
        return i.format == F::Sopc && i.opcode == op && (i.lo & 65535u) == (b << 8 | a);
    }
    bool V(U pc, F form, U op, U dst, U mask, std::array<std::uint16_t,3> src, U n,
           bool exec = false) const {
        const auto& i = ops[pc];
        if (i.format != form || i.opcode != op ||
            (form == F::Vop3 && ((i.lo & 0x1ff00u) || (i.hi >> 27)))) return false;
        const auto d = direct::DecodeVector(i);
        return d && d->form == direct::VectorForm::Normal && d->dst == dst &&
               d->mask_dst == mask && d->writes_exec == exec && d->count == n &&
               std::equal(src.begin(), src.begin() + n, d->src.begin());
    }
    bool Image(U pc, U opcode, U mask, U texture, U data, U coord = 0, U sampler = 0) const {
        const auto& i = ops[pc];
        return i.format == F::Mimg && i.lo == (0xf0000000u | opcode << 18 | mask << 8) &&
               i.hi == ((sampler >> 2) << 21 | (texture >> 2) << 16 | data << 8 | coord);
    }

    bool Frame() const {
        return S1(0,3,107,255) && Load(2,10,28,0,100) &&
            S2(3,30,106,16,131) && S2(4,30,16,17,131) && Wait(5) && Compare(6,10,30,18) &&
            V(7,F::Vop2,37,264,106,{106,256},2) && V(8,F::Vop3,349,265,65535,{16,128,257},3) &&
            V(10,F::Vopc,193,65535,106,{29,265},2) && V(11,F::Vop3,256,256,65535,{128,129},2) &&
            ((ops[11].hi >> 18) & 511u) == 106u &&
            V(13,F::Vopc,193,65535,106,{28,264},2) && S2(14,10,16,129,128) &&
            V(15,F::Vop2,28,256,65535,{16,256},2) && V(16,F::Vop3,197,65535,16,{128,256},2) &&
            S2(18,27,106,16,106) && S1(19,36,106,106) && Branch(20,8,629) &&
            V(21,F::Vop1,1,266,65535,{18},1) &&
            Load(622,3,0,14,0) && Load(623,3,8,14,8) && Wait(624) &&
            Image(625,8,7,0,3,8) && Image(627,8,7,8,0,8) && ops[629].lo == 0xbf810000u;
    }

    // SGPR values are compile-time references to live words. Reject an
    // unproved read, including a read of an unspecialized mask or resource.
    using Scalars = std::array<Text,108>;
    Scalars s{};
    using Defined = std::array<bool,28>;
    Defined seen{};
    U flag_pc = 0, test16_pc = 0, test4_pc = 0;
    static bool Reserved(U v) { return v >= 8 && v <= 10; }
    bool Vector(const Op& i) {
        const auto d = direct::DecodeVector(i);
        if (!d || d->form != direct::VectorForm::Normal || d->writes_exec) return false;
        std::array<Text,3> src{};
        for (U j = 0; j < d->count; ++j) {
            const U r = d->src[j];
            if (r < s.size()) src[j] = s[r];
            else if (r >= 256 && r < 256 + seen.size() && seen[r-256]) src[j] = Vg(r-256);
            else src[j] = Literal(r,i.hi);
            if (src[j].empty()) return false;
        }
        if (d->mask_src != 65535 && (d->mask_src != 106 || !flag_pc)) return false;
        const auto expr = direct::EmitVector(i,src,d->mask_src == 106 ? "flag" : "");
        if (d->mask_dst != 65535) {
            if (expr.mask.empty() || !expr.value.empty() || d->dst != 65535) return false;
            U mask = d->mask_dst;
            if (mask != 106 && !(mask == 56 && i.pc == 37) &&
                !(mask == 16 && (i.pc == 122 || i.pc == 302)) && !(mask == 4 && i.pc == 421)) return false;
            s[mask].clear();
            s[mask+1].clear();
            if (mask == 106) flag_pc = i.pc;
            if (mask == 16) test16_pc = i.pc;
            if (mask == 4) test4_pc = i.pc;
            Emit((mask == 106 ? "flag" : "test" + N(mask)) + Text(" = ") + expr.mask + ";");
            return true;
        }
        if (d->dst < 256 || d->dst >= 256+seen.size() || Reserved(d->dst-256) ||
            !expr.mask.empty() || expr.value.empty()) return false;
        seen[d->dst-256] = true;
        Emit(Vg(d->dst-256) + " = " + expr.value + ";");
        return true;
    }

    bool LoadConstants(const Op& i) {
        if (i.opcode < 8 || i.opcode > 11 || (i.lo & 0x7f00u) != 256u) return false;
        const U start = (i.lo >> 15) & 127, count = 1u << (i.opcode - 8), off = i.lo & 255;
        if (start + count > 56 || off + count > 104) return false;
        if (start < 18 && start+count > 16) test16_pc = 0;
        if (start < 6 && start+count > 4) test4_pc = 0;
        for (U j = 0; j < count; ++j) s[start+j] = "u[" + N(off+j) + "]";
        return true;
    }

    bool Math(U begin, U end) {
        for (U pc = begin; pc < end;) {
            const auto& i = ops[pc];
            if (!i.words || pc+i.words > end) return false;
            if (i.format == F::Smrd) {
                if (!LoadConstants(i)) return false;
            } else if (i.format == F::Sop1 && i.opcode == 3 && (i.lo & 255u) == 255) {
                const U dst = (i.lo >> 16) & 127;
                if (dst != 106 && dst != 19 && dst != 16 && dst != 4) return false;
                if (dst == 106) flag_pc = 0;
                if (dst == 16) test16_pc = 0;
                if (dst == 4) test4_pc = 0;
                s[dst] = Literal(255,i.hi);
            } else if (i.format == F::Sopp && i.opcode == 12) {
                // All image and scalar reads are in program order.
            } else if (i.format == F::Vop1 || i.format == F::Vop2 ||
                       i.format == F::Vop3 || i.format == F::Vopc) {
                if (!Vector(i)) return false;
            } else return false;
            pc += i.words;
        }
        return true;
    }
    static Defined Both(Defined a, const Defined& b) {
        for (U i = 0; i < a.size(); ++i) a[i] = a[i] && b[i];
        return a;
    }
    // V_CUBEID plus the biased [-.5,.5]+1.5 cubemap coordinates are
    // already computed by the guest. Sample the same six array slices.
    bool Cube(U pc, U tex, U dst, U coord, bool explicit_lod, bool first) {
        if (!Image(pc,explicit_lod ? 36 : 39,7,tex,dst,coord,4) ||
            !seen[coord] || !seen[coord+1] || !seen[coord+2] || (explicit_lod && !seen[coord+3]))
            return false;
        const Text uv = "float2(dvF(" + Vg(coord) + "),dvF(" + Vg(coord+1) + ")) - 1.0f";
        const Text face = "uint(clamp(dvF(" + Vg(coord+2) + "),0.0f,5.0f))";
        const Text level = explicit_lod ? "dvF(" + Vg(coord+3) + ")" : "0.0f";
        Emit("{ const auto rgb = " + Text(first ? "first" : "second") +
             ".sample(env," + uv + "," + face + ",level(" + level + "));");
        for (U j = 0; j < 3; ++j) {
            seen[dst+j] = true;
            Emit("  " + Vg(dst+j) + " = as_type<uint>(rgb[" + N(j) + "]);");
        }
        Emit("}");
        return true;
    }

    bool Lighting() {
        if (!Load(234,11,16,0,64) || !V(238,F::Vop3,4,65535,106,{16,128},2) ||
            !Math(234,249) || flag_pc != 238 || !Branch(249,6,384)) return false;
        const auto initial = seen;
        const auto base = s;
        Emit("if (flag) {");
        if (!V(260,F::Vop3,4,65535,106,{18,128},2) || !Math(250,265) || flag_pc != 260 || !Branch(265,6,301)) return false;
        const auto middle = seen;
        const auto saved = s;
        Emit("if (flag) {");
        if (!Math(266,301)) return false;
        Emit("}");
        seen = Both(seen,middle);
        s = saved;
        if (!V(302,F::Vop3,2,65535,16,{242,283},2) || !V(301,F::Vopc,2,65535,106,{242,282},2) ||
            !Math(301,304) || test16_pc != 302 || flag_pc != 301 || !S2(304,15,106,16,106) || !S1(305,36,106,106) ||
            !Branch(306,8,328)) return false;
        const auto pair = seen;
        Emit("if (test16 && flag) {");
        if (!Math(307,315) || !Load(315,3,24,12,16) || !Load(316,3,32,12,8) ||
            !Math(317,324) || !Cube(324,24,4,0,true,false) || !Cube(326,32,0,0,true,true) ||
            !S2(328,21,126,106,126) || !Branch(329,8,382)) return false;
        const auto simple = seen;
        seen = pair;
        Emit("} else {");
        if (!Math(330,338) || !Load(338,3,32,12,16) || !Load(339,3,24,12,8) ||
            !Math(340,348) || !Cube(348,32,17,4,false,false) || !Cube(350,32,0,4,true,false) ||
            !Cube(352,24,14,4,false,true) || !Cube(354,24,11,4,true,true) ||
            !Math(356,382) || !S1(382,4,126,106) || !Branch(383,2,405)) return false;
        const auto blended = Both(seen,simple);
        seen = initial;
        s = base;
        Emit("}} else {");
        if (!Math(384,392) || !Load(392,3,24,12,16) || !Load(393,3,32,12,8) ||
            !Math(394,401) || !Cube(401,24,4,0,false,false) || !Cube(403,32,0,0,false,true))
            return false;
        Emit("}");
        seen = Both(seen,blended);
        s[16].clear();
        s[17].clear();
        for (U i = 24; i < 40; ++i) s[i].clear();
        return true;
    }

    bool Shadow() {
        if (!Math(405,413) || !S2(413,15,106,126,56) || !Math(414,423) || test4_pc != 421 || !Branch(423,6,441) ||
            !S1(424,36,106,4)) return false;
        const auto original = seen;
        Emit("if (test56) { if (test4) {");
        if (!Math(425,431) || !S2(431,21,126,106,126) || !Branch(432,8,440)) return false;
        Emit("} else {");
        seen = original;
        if (!Math(433,440) || !S1(440,4,126,106)) return false;
        Emit("}}");
        seen = original;
        if (!Load(441,3,24,12,0) || ops[442].lo != 0xb0040190u || !S2(443,36,5,140,140) ||
            !S2(444,30,6,165,148) || !S1(445,11,7,129) || !Wait(446) ||
            !Image(447,39,1,24,3,11,4)) return false;
        if (layout.volume) {
            if (!seen[11] || !seen[12] || !seen[13]) return false;
            Emit("v[3]=dvU(shadowMap.sample(shadowSampler,float3(dvF(v[11]),dvF(v[12]),dvF(v[13])),level(0.0f)).x);");
        } else {
            Emit("v[3] = (flat[" + N(Inputs::sources+3) + "] & 1u) != 0 ? 0x3f800000u : 0u;");
        }
        seen[3] = true;
        s[4].clear();
        if (!V(452,F::Vop3,13,65535,106,{128,32},2) || !Load(449,10,32,0,52) || !Load(450,10,36,0,24) || !Math(449,455) ||
            flag_pc != 452 || !Branch(455,6,479)) return false;
        const auto shadow = seen;
        Emit("if (flag) {");
        if (!Math(456,468) || flag_pc != 467 || !Branch(468,6,479)) return false;
        // S_CBRANCH_VCCZ observes the entire 64-lane wave. On Apple GPUs
        // that can span two SIMD groups. This point is group-uniform: the
        // grid contains only full groups, and c[76] and c[52] gate both
        // surrounding branches with scalar comparisons.
        Emit("threadgroup atomic_uint any_ramp;");
        Emit("if (!(id.x % 8 || id.y % 8)) atomic_store_explicit(&any_ramp,0u,memory_order_relaxed);");
        Emit("threadgroup_barrier(mem_flags::mem_threadgroup);");
        Emit("if (flag) atomic_store_explicit(&any_ramp,1u,memory_order_relaxed);");
        Emit("threadgroup_barrier(mem_flags::mem_threadgroup);");
        Emit("if (atomic_load_explicit(&any_ramp,memory_order_relaxed)) {");
        if (!Math(469,471) || !Load(471,3,24,12,32) || !Math(472,474) ||
            !Image(474,39,1,24,11,11,8) || !seen[11]) return false;
        if (layout.zero_ramp) Emit("v[11] = 0u;");
        else Emit("v[11] = as_type<uint>(ramp.sample(edge,float2(dvF(v[11]),0.5f),level(0.0f)).x);");
        if (!Math(476,479)) return false;
        Emit("}}");
        seen = shadow;
        s[4].clear();
        return true;
    }

    bool Tail() {
        if (!Math(479,548) || flag_pc != 545 || !S1(548,36,106,106)) return false;
        const auto initial = seen;
        Emit("if (flag) {");
        if (!Math(549,554) || !S2(554,21,126,106,126)) return false;
        Emit("} else {");
        const auto left = seen;
        seen = initial;
        if (!Math(555,560) || !S1(560,4,126,106)) return false;
        seen = Both(seen,left);
        Emit("}");
        if (!Math(561,591) || !S1(591,3,8,164) || !S1(592,3,11,128) || !S2(593,36,9,140,140) ||
            !S2(594,30,10,165,148) || !Math(595,606) || !Load(606,3,0,12,24) ||
            !Math(607,610) || !Image(610,39,7,0,3,3,8) || !seen[3] || !seen[4]) return false;
        Emit("{ const auto light = sky.sample(border,saturate(float2(dvF(v[3]),dvF(v[4]))),level(0.0f));");
        Emit("  v[3]=as_type<uint>(light.x); v[4]=as_type<uint>(light.y); v[5]=as_type<uint>(light.z); }");
        seen[5] = true;
        for (U k = 0; k < 8; ++k) s[k].clear();
        if (!Math(612,622)) return false;
        for (U i = 0; i < 6; ++i) if (!seen[i]) return false;
        return true;
    }

public:
    bool Decode(std::span<const U> code, Inputs::Layout shape) {
        layout = shape;
        if (code.size() != ops.size()) return false;
        for (U pc = 0; pc < code.size();) {
            const auto i = direct::Decode(code, pc);
            if (!i || !i->words || pc + i->words > code.size()) return false;
            ops[pc] = *i;
            pc += i->words;
        }
        if (!Frame()) return false;
        for (U j = 8; j <= 10; ++j) seen[j] = true;
        s[18] = "id.z";
        for (U i = 0; i < 4; ++i) s[28+i] = "u[" + N(100+i) + "]";
        if (!V(25,F::Vop3,4,65535,106,{16,128},2) || !Load(22,8,16,0,76) || !Math(22,32) || flag_pc != 25 || !Branch(32,6,622)) return false;
        const auto identity = seen;
        Emit("if (flag) {");
        if (!V(37,F::Vop3,4,65535,56,{16,128},2) || !Load(34,8,16,0,84) || !Math(33,42) || !S1(42,4,106,56) || !Branch(43,6,54)) return false;
        const auto screen = seen;
        Emit("if (test56) {");
        if (!Math(44,54)) return false;
        Emit("}");
        seen = screen;
        s[106].clear();
        if (!Math(54,131) || test16_pc != 122 || flag_pc != 124 || !S2(131,15,106,16,106)) return false;
        Emit("flag = test16 && flag;");
        if (!Math(132,225) || flag_pc != 217 || !S1(225,36,106,106)) return false;
        const auto incident = seen;
        Emit("if (flag) {");
        if (!Math(226,232)) return false;
        Emit("}");
        seen = incident;
        // The scalar load executes even for an empty EXEC mask.
        if (!Math(232,233) || !S1(233,4,126,106) || !Lighting() || !Shadow() || !Tail()) return false;
        Emit("}");
        for (U j = 0; j < 6; ++j) if (!identity[j]) return false;
        return true;
    }

    Text Source() const {
        return "#include <metal_stdlib>\nusing namespace metal;\n" + direct::VectorHelpers() +
            kPackedFilterWrite + R"MSL(
kernel void armgt_direct_compute(uint3 id [[thread_position_in_grid]],
        const device uint* flat [[buffer(0)]],
        texture3d<float,access::write> scatter [[texture(0)]],
        texture3d<float,access::write> sunlight [[texture(1)]],
        texture2d_array<float,access::sample> first [[texture(2)]],
        texture2d_array<float,access::sample> second [[texture(3)]],
        texture2d<float,access::sample> sky [[texture(4)]],
        texture2d<float,access::sample> ramp [[texture(5)]])MSL" +
            (layout.volume ? ", texture3d<float,access::sample> shadowMap [[texture(6)]]" : "") + R"MSL() {
    constexpr sampler shadowSampler(coord::normalized,s_address::repeat,t_address::clamp_to_edge,
                                    r_address::clamp_to_border,border_color::opaque_white,filter::linear);
    const device uint* u = flat + 16;
    if (id.x >= u[100] || id.y >= u[101] || id.z >= u[102]) return;
    constexpr sampler env(coord::normalized,address::clamp_to_edge,filter::linear,mip_filter::linear);
    constexpr sampler edge(coord::normalized,s_address::repeat,t_address::clamp_to_edge,filter::linear);
    constexpr sampler border(coord::normalized,address::clamp_to_zero,filter::linear);
    uint v[28] = {};
    v[8]=id.x; v[9]=id.y; v[10]=id.z;
    bool flag=false,test16=false,test56=false,test4=false;
)MSL" + body + R"MSL(
    scatter.write(csFilteredPixel(float4(dvF(v[3]),dvF(v[4]),dvF(v[5]),1)),id);
    sunlight.write(csFilteredPixel(float4(dvF(v[0]),dvF(v[1]),dvF(v[2]),1)),id);
}
)MSL";
    }
};

inline bool Grid(const MetalGuestComputeDispatch& d) {
    return d.shader_address && d.pgm_rsrc1 == 0x2c01c6u && d.pgm_rsrc2 == 0xba0u &&
           d.workgroup_size == Group{8,8,1} && d.group_start == Group{} &&
           d.partial_workgroup_size == Group{} && !d.indirect_args_address &&
           (d.group_count == Group{10,4,40} || d.group_count == Group{5,2,40});
}

inline std::optional<MetalVerifiedComputeProgram> Compile(
        const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
        MetalTessellationMslStage& msl, Text& error, const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite) {
    if (!Grid(dispatch) || !read) {
        error = "Direct compute unproven scatter dispatch";
        return {};
    }
    std::array<U,Inputs::count> flat{};
    const U width = 8 * dispatch.group_count[0];
    if (!Inputs::Resolve(dispatch.user_data,flat,read,nullptr) || flat[Inputs::constants+100] != width) {
        error = "Direct compute invalid scatter resources";
        return {};
    }
    const auto layout = Inputs::Shape(flat);
    Kernel kernel;
    if (!kernel.Decode(shader.code,layout)) {
        error = "Direct compute unproven scatter frame";
        return {};
    }
    MetalVerifiedComputeProgram result{};
    result.workgroup_size = dispatch.workgroup_size;
    result.pgm_rsrc1 = dispatch.pgm_rsrc1;
    result.pgm_rsrc2 = dispatch.pgm_rsrc2;
    auto& stage = result.stage;
    stage.program.gcn = shader.code;
    stage.program.orb_hash = shader.hash;
    stage.program.resources1 = dispatch.pgm_rsrc1;
    stage.program.resources2 = dispatch.pgm_rsrc2;
    stage.program.matches_specialization = [width,layout](const auto& memory, const auto& program) {
        std::array<U,Inputs::count> words{};
        return Inputs::Refresh(memory,program.UserData(),words) && words[Inputs::constants+100] == width &&
               Inputs::Shape(words) == layout;
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count = Inputs::count;
    srt.refresh = [width,layout](const auto& memory,auto regs,auto words,auto& message) {
        if (Inputs::Refresh(memory,regs,words) && words[Inputs::constants+100] == width &&
            Inputs::Shape(words) == layout) return true;
        message = "Direct compute scatter descriptor or table changed";
        return false;
    };
    stage.srt = std::move(srt);
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    for (U slot = 0; slot < 6; ++slot) {
        const bool output = slot < 2;
        const auto format = slot != 5 ? Pixel::Rg11b10Float :
                            layout.zero_ramp ? Pixel::R8Unorm : Pixel::R16Float;
        const auto type = output ? Texture::Texture3D : slot < 4 ? Texture::Texture2DArray : Texture::Texture2D;
        const auto offset = output ? Inputs::targets + 8*slot : Inputs::sources + 8*(slot-1);
        stage.images.push_back({0,16+slot,offset,format,type,{},false,output});
        msl.resources.push_back({output ? Resource::StorageTexture : Resource::Texture,0,16+slot,slot,{},1,false,output});
    }
    if (layout.volume) {
        stage.images.push_back({0,22,Inputs::sources,Pixel::R8Unorm,Texture::Texture3D,{},false,false});
        msl.resources.push_back({Resource::Texture,0,22,6,{},1});
    }
    msl.shader.entry_point = "armgt_direct_compute";
    msl.shader.source = kernel.Source();
    if (overwrite) {
        constexpr U x = Inputs::constants + 100;
        auto& proof = overwrite->emplace();
        proof.lod = {0,16,0,false,true,{}};
        proof.coverage = {.descriptor_set = 0, .descriptor_binding = 16, .group_size = {8,8,1},
                          .dimensions = 3, .exclusive_bounds = Group{x,x+1,x+2}};
        auto& [lod,coverage] = proof.additional.emplace_back(proof.lod,proof.coverage);
        lod.descriptor_binding = coverage.descriptor_binding = 17;
    }
    return result;
}

} // namespace armgt::metal::volume::scatter
