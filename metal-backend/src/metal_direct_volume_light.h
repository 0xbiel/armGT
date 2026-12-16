#pragma once

#include "metal_direct_volume_seed.h"

namespace armgt::metal::volume {

using Texture = MetalGuestTextureType;
using Pixel = MetalGuestTextureFormat;

// The nested SRT holds two independently written volumes and two read-only
// images. The camera, scattering coefficients and fog terms are dynamic.
// All reads are restricted to the active SMRD ranges, with a second proof
// at SRT upload to catch stale or GPU-owned tables.
struct LightInputs {
    static constexpr U depth_view = 16 + 130;
    static constexpr U count = depth_view + 8;
    bool depth = false;
    bool zero_history = false;

    bool operator==(const LightInputs&) const = default;

    template<class Read>
    static std::optional<LightInputs> Resolve(RegisterWords regs, std::span<U> flat,
                                              Read read, const GuestMemoryMap* map) {
        if (flat.size() != count) return {};
        const auto address = [](std::span<const U> v) { return Q{v[0]} | (Q{v[1]} << 32); };
        const GuestMemoryRange root{address(regs), 24};
        std::array<U, 6> pointers{};
        if (!InputRange(root) || !read(root.address, std::as_writable_bytes(std::span(pointers)))) return {};
        const GuestMemoryRange table{address(pointers), 128 * 4};
        const GuestMemoryRange camera{address(std::span(pointers).subspan(2)), 94 * 4};
        const GuestMemoryRange shadow{address(std::span(pointers).subspan(4)), 49 * 4};
        if (!InputRange(table) || !InputRange(camera) || !InputRange(shadow)) return {};
        std::ranges::copy(regs, flat.begin());
        auto u = flat.subspan(16);
        std::ranges::fill(u, 0u);
        auto load = [&](U offset, U n) {
            return read(table.address + 4 * offset, std::as_writable_bytes(u.subspan(offset, n)));
        };
        if (!read(shadow.address + 48 * 4, std::as_writable_bytes(u.subspan<129,1>())) || u[129] ||
            !read(camera.address + 93 * 4, std::as_writable_bytes(u.subspan<128,1>())) ||
            !load(0,32) || !load(44,4) || !load(68,16) || !load(100,27)) return {};
        LightInputs result;
        const auto width = u[100], height = u[101], depth = u[102];
        // Unnormalized pixel coordinates, clamp to edge, no mip filtering,
        // comparison, border color, bias or anisotropy.
        if (u[44] != 0x8092u || u[45] != 0xfff000u || u[46] != 0x2500000u || u[47]) return {};

        std::array<GuestMemoryRange,5> images{};
        for (U j = 0; j < 4; ++j) {
            auto t = u.subspan(8 * j, 8).first<8>();
            if (j == 2 && ((t[1] >> 20) & 63u) == 1) {
                // All four component selectors are hardware ZERO. With a
                // clamp sampler the single texel's contents are immaterial.
                if ((t[1] & 0x3c0fff00u) || (t[3] >> 28) != 10 ||
                    ((t[3] >> 20) & 31u) != 19 || (t[3] & 0xfffffu)) return {};
                const auto* history = DecodeMetalGuestTextureCached(t, Pixel::R8Unorm, Texture::Texture3D);
                if (!history || history->layers != 1 || history->mips.size() != 1 ||
                    history->sample_count != 1 || history->guest_first_layer) return {};
                const auto& m = history->mips.front();
                if (m.width != 1 || m.height != 1 || m.depth != 1 || m.guest_offset ||
                    m.pitch_blocks != 256) return {};
                images[j] = {history->address, history->GuestReadBytes()};
                if (!images[j].size || !InputRange(images[j])) return {};
                result.zero_history = true;
                continue;
            }
            const auto range = Packed(t, width, height, depth);
            if (!range || (t[2] & 0x0fffffffu) != (u[2] & 0x0fffffffu)) return {};
            images[j] = *range;
        }
        if (u[126]) {
            if (!load(32,8)) return {};
            const auto d = u.subspan<32,8>();
            if ((d[3] >> 28) != 9 || (d[3] & 0xffffu) != 4 || ((d[3] >> 20) & 31u) != 14 ||
                DecodeMetalGuestFloatTextureFormat(d[1]) != Pixel::R16Float) return {};
            const auto* t = DecodeMetalGuestTextureCached(d, Pixel::R16Float, Texture::Texture2D);
            if (!t || t->layers != 1 || t->sample_count != 1 || t->guest_first_layer ||
                t->layout != MetalGuestTextureLayout::Thin2D || u[125] >= t->mips.size()) return {};
            const auto mip = t->mips[u[125]];
            if (mip.width < (u[2] & 16383u) + 1 || mip.height < ((u[2] >> 14) & 16383u) + 1) return {};
            // Materialize just the selected mip. Other levels can still
            // belong to preceding GPU passes or have sparse backing.
            auto view = flat.subspan<depth_view,8>();
            std::ranges::copy(d, view.begin());
            view[3] = (d[3] & ~0xff000u) | (u[125] << 12) | (u[125] << 16);
            images[4] = {t->address + mip.guest_offset, t->GuestLayerBytes(mip)};
            if (!images[4].size || !InputRange(images[4])) return {};
            const auto* selected = DecodeMetalGuestTextureCached(view, Pixel::R16Float, Texture::Texture2D);
            if (!selected || selected->mips.size() != 1 || selected->mips.front() != mip ||
                selected->address + mip.guest_offset != images[4].address ||
                selected->GuestLayerBytes(mip) != images[4].size) return {};
            result.depth = true;
        }
        for (U j = 0; j < 2; ++j) {
            for (const auto& range : {root, table, camera, shadow})
                if (Overlap(map, images[j], range)) return {};
            for (U k = j + 1; k < (result.depth ? 5u : 4u); ++k)
                if (Overlap(map, images[j], images[k])) return {};
        }
        return result;
    }

    bool Refresh(const MetalShaderInputMemory& mem, RegisterWords regs, std::span<U> flat) const {
        return Resolve(regs, flat, [&](auto a, auto s) { return mem.Read(a, s); }, &mem.map) == *this;
    }
};

// Prove the EXEC transitions separately from the vector arithmetic. Once
// initialized, each active lane advances its own slice monotonically. A lane
// that leaves either integration loop rejoins with its last slice counter.
class Light {
    struct Value {
        Text name;
        bool uniform = false;
    };
    static constexpr std::array<U,6> accumulators{6,7,8,21,22,23};
    std::array<Op,744> ops{};
    std::array<Value,44> v{};
    std::array<Text,108> s{};
    bool zero_history = false;
    Text body, indent = "    ";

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
        if (!S1(0,3,107,255) || !Load(2,1,44,0,0) || !S2(3,30,106,2,131) ||
            !V(4,F::Vop3,349,256,65535,{106,128,256},3) || !S2(6,30,106,3,131) ||
            !Wait(7) || !Load(8,1,2,44,100) || !V(9,F::Vop3,349,257,65535,{106,128,257},3) ||
            !Load(11,0,52,44,102) || !Wait(12) || !V(13,F::Vopc,193,65535,106,{3,257},2) ||
            !V(14,F::Vop3,193,65535,4,{2,256},2) || !S2(16,27,106,4,106) ||
            !S1(17,36,106,106) || !Branch(18,8,743)) return false;
        // The only conditional read before integration is the optional mip.
        if (!Load(19,4,4,44,68) || !V(21,F::Vop1,5,259,65535,{256},1) ||
            !V(27,F::Vop1,5,260,65535,{257},1) || !Wait(29) || !Load(42,0,20,44,126) || !Load(45,1,2,44,121) ||
            !Wait(59) || !Compare(60,7,128,20) || !Branch(64,4,75) || !Load(65,0,4,44,125) ||
            !Load(66,3,12,44,32) || !Wait(67) || !V(68,F::Vop1,1,258,65535,{4},1) ||
            !Image(69,1,1,12,2) || !Wait(71,0,15) || !Branch(74,2,78) || !Load(75,0,4,44,123) ||
            !Wait(76) || !V(77,F::Vop1,1,261,65535,{4},1) || !Load(86,1,2,0,2) ||
            !Load(88,1,46,44,118) || !Load(89,0,58,44,120) || !Load(90,4,4,44,0) ||
            !Wait(96) || !Load(97,0,2,2,93) || !Wait(101)) return false;
        if (!S1(137,3,50,128) || !S1(138,4,48,126) || !V(139,F::Vop1,1,258,65535,{50},1) ||
            !V(140,F::Vopc,145,65535,106,{50,281},2,true) || !Branch(141,8,291) ||
            !Load(142,3,36,44,103) || !Load(143,4,20,44,16) || !Load(144,1,2,44,115) ||
            !S1(145,3,106,255) || !Wait(149) || !V(153,F::Vop1,1,258,65535,{50},1) ||
            !Image(154,0,6,28,12) || !Load(157,2,28,44,111) || !Load(167,2,32,44,44) ||
            !Load(173,0,51,44,117) || !Load(188,0,60,44,124) || !Wait(189,0) ||
            !V(207,F::Vop1,5,261,65535,{50},1) || !Image(208,39,7,20,9,3,32) || !S2(210,2,50,50,129) || !Wait(262,0,15) ||
            !Image(286,8,7,4,6) || !Image(288,8,7,12,41) || !Branch(290,2,139)) return false;
        // The live shadow table must disable the indirect, PC-relative path.
        // Its instructions are unreachable under the rechecked specialization.
        if (!Load(291,1,50,0,4) || !S1(292,4,126,48) || !V(293,F::Vop2,27,261,65535,{129,257},2) ||
            !V(294,F::Vop2,26,281,65535,{129,261},2) || ops[295].format != F::Sopk ||
            ops[295].opcode || ((ops[295].lo >> 16) & 127u) || !S2(296,36,1,140,140) ||
            !S2(297,30,2,165,148) || !S1(298,11,3,129) || !V(299,F::Vop2,37,280,106,{129,280},2) ||
            !V(300,F::Vopc,147,65535,106,{258,280},2,true) || !Branch(301,8,728) ||
            !Wait(302) || !Load(303,0,20,50,48) || !Wait(304) || !Compare(305,8,20,128) ||
            !S2(306,11,36,126,128) || !S1(307,4,106,36) || !Branch(308,6,578)) return false;
        return Load(578,4,20,44,16) && Load(579,3,36,44,103) && Load(580,1,60,44,115) &&
            S1(581,3,106,255) && Wait(585) && Image(586,0,6,28,12) && Load(592,2,28,44,111) &&
            Load(602,2,32,44,44) && Load(613,0,36,44,117) && Wait(634,0) &&
            V(661,F::Vop1,5,261,65535,{258},1) && Image(662,39,7,20,9,3,32) && Wait(687,0,15) && Load(711,0,20,44,124) &&
            Image(713,8,7,4,6) && Wait(715) && Image(724,8,7,12,9) &&
            V(726,F::Vop2,37,258,106,{129,258},2) && Branch(727,2,300) && S1(728,4,126,48) &&
            V(729,F::Vopc,212,65535,106,{52,258},2,true) && Branch(730,8,743) &&
            V(731,F::Vop1,1,259,65535,{255},1) && V(733,F::Vop1,1,260,65535,{255},1) &&
            V(735,F::Vop1,1,261,65535,{255},1) && Image(737,8,7,4,3) && Image(739,8,7,12,3) &&
            V(741,F::Vop2,37,258,106,{129,258},2) && Branch(742,2,729) && Branch(743,1,744);
    }


    void Words(U dst, U offset, U count) {
        for (U j = 0; j < count; ++j) s[dst+j] = "u[" + std::to_string(offset+j) + "]";
    }
    bool First(U pc, U dst) {
        const auto d = direct::DecodeVector(ops[pc]);
        if (ops[pc].format != F::Vop1 || !d || d->form != direct::VectorForm::ReadFirstLane ||
            d->dst != dst || d->count != 1 || d->src[0] < 256 || d->src[0] >= 256 + v.size()) return false;
        const auto& src = v[d->src[0] - 256];
        if (!src.uniform || src.name.empty()) return false;
        s[dst] = src.name;
        return true;
    }
    bool Math(U begin, U end) {
        for (U pc = begin; pc < end;) {
            const auto& i = ops[pc];
            if (!i.words || pc + i.words > end ||
                (i.format != F::Vop1 && i.format != F::Vop2 && i.format != F::Vop3)) return false;
            const U op = i.opcode + (i.format == F::Vop1 ? 384u : i.format == F::Vop2 ? 256u : 0u);
            switch (op) {
            case 259: case 264: case 273: case 274: case 287: case 293: case 321: case 385:
            case 389: case 390: case 392: case 418: case 421: case 423: case 426: case 430: case 435: break;
            default: return false;
            }
            const auto d = direct::DecodeVector(i);
            if (!d || d->form != direct::VectorForm::Normal || d->writes_exec || d->mask_src != 65535 ||
                d->mask_dst != (pc == 604 ? 106 : 65535) || d->dst < 258 || d->dst >= 256 + v.size())
                return false;
            const U r = d->dst - 256;
            if (pc >= 139 && pc != 150 &&
                (r < 5 || (r >= 14 && r <= 20) || r == 24 || r == 25)) return false;
            if (pc == 150 && r != 2) return false;
            if ((pc > 21 && r == 3) || (pc > 27 && r == 4)) return false;
            std::array<Text,3> args;
            bool uniform = true;
            for (U j = 0; j < d->count; ++j) {
                const U reg = d->src[j];
                if (reg >= 256 && reg < 256 + v.size()) {
                    args[j] = v[reg - 256].name;
                    uniform &= v[reg - 256].uniform;
                } else if (reg < s.size()) args[j] = s[reg];
                else args[j] = Literal(reg, i.hi);
                if (args[j].empty()) return false;
            }
            const auto expr = direct::EmitVector(i, args, {});
            if (expr.value.empty() || (pc != 604 && !expr.mask.empty())) return false;
            if (pc == 604) s[106].clear(); // discarded carry cannot be consumed as a scalar
            v[r] = {"t" + std::to_string(pc), uniform};
            body += indent + "[[maybe_unused]] const uint " + v[r].name + " = " + expr.value + ";\n";
            pc += i.words;
        }
        return true;
    }
    bool Camera(bool depth) {
        v[0] = {"id.x"};
        v[1] = {"id.y"};
        Words(2,100,2);
        Words(52,102,1);
        if (!Math(20,29)) return false;
        Words(4,68,16);
        if (!Math(30,42) || !Math(43,45)) return false;
        s[2].clear();
        s[3].clear();
        if (!Math(46,59)) return false;
        Words(2,121,2);
        if (!Math(61,64)) return false;
        s[4].clear();
        if (depth) {
            for (U r = 12; r < 20; ++r) s[r].clear();
            v[2] = {"as_type<uint>(depthMap.read(id.xy,0u).x)"};
            if (!Math(72,74)) return false;
        } else v[5] = {"u[123]", true};
        if (!Math(78,86)) return false;
        for (U r = 2; r < 20; ++r) s[r].clear();
        if (!Math(87,88) || !First(91,54) || !Math(92,96)) return false;
        Words(46,118,2);
        Words(58,120,1);
        if (!Math(98,101)) return false;
        Words(2,128,1);
        return Math(102,122) && First(122,53) && First(123,59) && First(124,55) && Math(125,127) &&
               First(127,56) && Math(128,130) && First(130,57) && Math(131,137);
    }

    bool Triple(U r) const {
        return !v[r].name.empty() && !v[r+1].name.empty() && !v[r+2].name.empty();
    }
    Text RGB(U r) const {
        return "as_type<float3>(uint3(" + v[r].name + "," + v[r+1].name + "," + v[r+2].name + "))";
    }
    bool Store(U r, const Text& output) {
        if (!Triple(r)) return false;
        body += indent + output + ".write(csFilteredPixel(float4(" + RGB(r) + ",1.0f)),uint3(id.xy,z));\n";
        return true;
    }
    void Density() {
        body += indent + "const uint2 seed = as_type<uint2>(density.read(uint3(id.xy,z)).yz);\n";
        v[12] = {};
        v[13] = {};
    }
    bool Sample() {
        if (!Triple(3)) return false;
        if (zero_history) body += indent + "const uint3 sampled = uint3(0u);\n";
        else body += indent + "const float3 uvw = " + RGB(3) + " / extent;\n" +
                indent + "const uint3 sampled = as_type<uint3>(history.sample(historySampler,uvw,level(0.0f)).xyz);\n";
        v[9] = {};
        v[10] = {};
        v[11] = {};
        return true;
    }
    void Fog() {
        v[12] = {"seed.x"};
        v[13] = {"seed.y"};
        Words(28,111,4);
    }
    void History() {
        v[9] = {"sampled.x"};
        v[10] = {"sampled.y"};
        v[11] = {"sampled.z"};
    }
    bool Near() {
        s[50] = "z";
        s[106] = Literal(255, ops[145].hi);
        if (!Math(147,149)) return false;
        Words(36,103,8);
        Words(2,115,2);
        if (!Math(150,153)) return false;
        v[2] = {"z"};
        Density();
        if (!Math(156,157) || !Math(158,167) || !Math(168,173) || !Math(174,188)) return false;
        Fog();
        Words(51,117,1);
        Words(60,124,1);
        if (!Math(190,208) || !Sample()) return false;
        s[50] = "(z+1u)";
        if (!Math(211,262)) return false;
        History();
        return Math(263,286) && Store(6,"scatter") && Store(41,"transmit");
    }
    bool Far() {
        s[106] = Literal(255, ops[581].hi);
        if (!Math(583,585)) return false;
        Words(36,103,8);
        Words(60,115,2);
        Density();
        if (!Math(588,592) || !Math(593,602) || !Math(603,613)) return false;
        s[36].clear();
        if (!Math(614,634)) return false;
        Fog();
        Words(36,117,1);
        if (!Math(635,662) || !Sample() || !Math(664,687)) return false;
        History();
        if (!Math(688,711) || !Math(712,713) || !Store(6,"scatter")) return false;
        Words(20,124,1);
        return Math(716,724) && Store(9,"transmit");
    }

public:
    bool Decode(std::span<const U> code) {
        if (code.size() != ops.size()) return false;
        for (U pc = 0; pc < code.size();) {
            const auto i = direct::Decode(code, pc);
            if (!i || !i->words || pc + i->words > code.size()) return false;
            ops[pc] = *i;
            pc += i->words;
        }
        return Frame();
    }
    bool Lower(const LightInputs& inputs) {
        zero_history = inputs.zero_history;
        if (!Camera(inputs.depth) || v[24].name.empty() || v[25].name.empty()) return false;
        const Text near_limit = v[25].name;
        const Text far_limit = v[24].name;
        for (const U r : accumulators) {
            if (v[r].name.empty()) return false;
            const auto name = "a" + std::to_string(r);
            body += "    uint " + name + " = " + v[r].name + ";\n";
            v[r] = {name};
        }
        for (U r = 0; r < v.size(); ++r) {
            if (r == 5 || (r >= 9 && r <= 13) || r >= 24) v[r] = {};
        }
        s[2].clear();
        v[2] = {"z"};
        const auto initial_v = v;
        const auto initial_s = s;
        const auto finish = [&] {
            for (const U r : accumulators) {
                if (v[r].name.empty()) return false;
                body += indent + initial_v[r].name + " = " + v[r].name + ";\n";
            }
            body += "    }\n";
            return true;
        };
        // No visible writes remain once z reaches the physical depth.
        // Clipping here also bounds hostile or nonfinite camera constants.
        indent = "        ";
        body += "    uint z = 0u;\n"
                "    for (; z < u[102] && int(z) < as_type<int>(" + near_limit + "); ++z) {\n";
        if (!Near() || !finish()) return false;
        v = initial_v;
        s = initial_s;
        body += "    for (; z < u[102] && int(z) <= as_type<int>(" + far_limit + "+1u); ++z) {\n";
        if (!Far() || !finish()) return false;
        body += "    for (; z < u[102]; ++z) {\n";
        for (U j = 0; j < 3; ++j) v[3+j] = {Literal(255,ops[731+2*j].hi),true};
        if (!Store(3,"scatter") || !Store(3,"transmit")) return false;
        body += "    }\n";
        return true;
    }

    Text Source(const LightInputs& inputs) const {
        Text src = "#include <metal_stdlib>\nusing namespace metal;\n" + direct::VectorHelpers() +
            kPackedFilterWrite + R"MSL(
kernel void armgt_direct_compute(uint3 id [[thread_position_in_grid]],
                                const device uint* flat [[buffer(0)]],
                                texture3d<float, access::write> scatter [[texture(0)]],
                                texture3d<float, access::write> transmit [[texture(1)]],
                                texture3d<float, access::read> density [[texture(2)]])MSL";
        if (!inputs.zero_history)
            src += ",\n                                texture3d<float, access::sample> history [[texture(3)]]";
        if (inputs.depth) {
            src += ",\n                                texture2d<float, access::read> depthMap [[texture(";
            src += inputs.zero_history ? "3)]]" : "4)]]";
        }
        src += R"MSL() {
    const device uint* u = flat + 16;
    if (id.x > u[100] || id.y > u[101] || id.z != 0 ||
        id.x >= scatter.get_width() || id.y >= scatter.get_height()) return;
)MSL";
        if (!inputs.zero_history) {
            src += "    const float3 extent = float3(history.get_width(),history.get_height(),history.get_depth());\n"
                   "    constexpr sampler historySampler(coord::normalized, address::clamp_to_edge, filter::linear);\n";
        }
        return src + body + "}\n";
    }
};


inline std::optional<MetalVerifiedComputeProgram> CompileLight(
        const MetalGuestComputeDispatch& dispatch, const MetalGuestShader& shader,
        MetalTessellationMslStage& msl, Text& error, const MetalShaderInputReader& read,
        std::optional<MetalDirectComputeOverwrite>* overwrite = nullptr) {
    if (!dispatch.shader_address || dispatch.pgm_rsrc1 != 0x2c01cau || dispatch.pgm_rsrc2 != 0x984u ||
        dispatch.workgroup_size != Group{8,8,1} || dispatch.group_start != Group{} ||
        dispatch.partial_workgroup_size != Group{} || dispatch.indirect_args_address ||
        dispatch.group_count[2] != 1 || shader.code.size() != 744 || !read) {
        error = "Direct compute unproven light dispatch";
        return {};
    }
    Light kernel;
    if (!kernel.Decode(shader.code)) {
        error = "Direct compute unproven volume light frame";
        return {};
    }
    std::array<U,LightInputs::count> flat{};
    const auto inputs = LightInputs::Resolve(dispatch.user_data, flat, read, nullptr);
    if (!inputs) {
        error = "Direct compute invalid volume light inputs";
        return {};
    }
    if (!kernel.Lower(*inputs)) {
        error = "Direct compute unproven volume light program";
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
    stage.program.matches_specialization = [layout = *inputs](const auto& memory, const auto& program) {
        std::array<U,LightInputs::count> words{};
        return layout.Refresh(memory, program.UserData(), words);
    };
    MetalVerifiedShaderSrt srt{};
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0,0,{}};
    srt.dword_count = LightInputs::count;
    srt.refresh = [layout = *inputs](const auto& memory, auto regs, auto words, auto& message) {
        if (layout.Refresh(memory, regs, words)) return true;
        message = "Direct compute volume light descriptor or table changed";
        return false;
    };
    stage.srt = std::move(srt);
    msl.resources.push_back({Resource::StorageBuffer,0,0,0,{},1});
    U slot = 0;
    for (U j : {0u, 1u, 3u, 2u, 4u}) {
        if ((j == 2 && inputs->zero_history) || (j == 4 && !inputs->depth)) continue;
        const auto format = j == 4 ? Pixel::R16Float : Pixel::Rg11b10Float;
        const auto type = j == 4 ? Texture::Texture2D : Texture::Texture3D;
        const auto resource = j == 2 ? Resource::Texture : Resource::StorageTexture;
        const auto offset = j == 4 ? LightInputs::depth_view : 16+8*j;
        stage.images.push_back({0,16+slot,offset,format,type,{},false,j<2});
        msl.resources.push_back({resource,0,16+slot,slot,{},1,false,j<2});
        ++slot;
    }
    msl.shader.entry_point = "armgt_direct_compute";
    msl.shader.source = kernel.Source(*inputs);
    if (overwrite) *overwrite = ColumnWrites(100, true);
    return result;
}

} // namespace armgt::metal::volume
