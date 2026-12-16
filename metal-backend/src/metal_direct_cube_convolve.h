#pragma once

#include "metal_direct_cube_copy.h"
#include <armgt/direct/image.hpp>

#include <bit>

namespace armgt::metal::cube_convolve {
using U = std::uint32_t;
using Text = std::string;
using F = direct::Format;
using I = direct::Instruction;
using Action = direct::FlowAction;
using Shape = std::array<U, 3>;
constexpr U kTable = 16, kParameters = kTable + 12, kWords = kParameters + 44, kMaxTaps = 16;

// A single 8×8 GCN wave writes one tile on one cube face. The only
// READFIRSTLANE value must be uniform over all surviving lanes. Dynamically
// indexed loads select one of eight float4 pairs. No guest-derived pointer
// is followed on the GPU.
class Convolution {
    enum Tag {
        Invalid, Number, Source, Sampler, Pointer, Table, Parameter,
        Group, Lane, Base, Coord, Outside, Inside, GroupFloat, FaceFloat, Layer,
        Count, Counter, PairIndex, ByteIndex, PairOffset, Next, PairElement, LoopMask, CubeFace,
        Kind, ArrayKind, Cubes, Layers, LastLayer, LastMasked, Pitch, ArrayPitch, Temporary, Mask
    };
    struct Val {
        Tag tag = Invalid;
        U index = 0;
        Text text{};
        bool Is(Tag t, U i = 0) const { return tag == t && index == i; }
        bool IsMask() const { return tag == Mask || tag == Outside || tag == Inside || tag == LoopMask; }
    };
    static constexpr U kS = 128, kV = 24;
    std::array<Val, kS> s{};
    std::array<Val, kV> v{};
    std::bitset<kS> pendingS, writtenS, readS;
    std::bitset<kV> pendingV, writtenV, readV, beforeV, zeros;
    enum Phase { Begin, Armed, Active, Branch, Taps, Accumulate, Finished, Stored } phase = Begin;
    U endIf{}, head{}, induction = UINT_MAX, serial{};
    bool broadcast{}, sawBranch{}, sampled{};
    Text body, scc;
    static Text Num(U n) { return std::to_string(n) + "u"; }
    static Text Var(U n) { return "v" + std::to_string(n); }
    static Val C(U n) { return {Number, n, Num(n)}; }
    static bool Allowed(U i) { return i < 32 || i == 106 || i == 107; }
    static Val Literal(U i, U hi) {
        if (i >= 128 && i <= 192) return C(i - 128);
        if (i >= 193 && i <= 208) return C(192u - i);
        if (i >= 240 && i <= 247) return C(((126 + (i - 240) / 2) << 23) | ((i & 1u) << 31));
        if (i == 255) return C(hi);
        return {};
    }
    bool Loop() const { return phase == Taps || phase == Accumulate; }
    void Line(const Text& code) { body += (Loop() || phase == Branch ? "        " : "    ") + code + "\n"; }
    Text Save(const Text& arg, bool mask = false) {
        const auto name = "a" + std::to_string(serial++);
        Line(Text("const ") + (mask ? "bool " : "uint ") + name + "=" + arg + ";");
        return name;
    }
    Val ReadS(U i, U hi = 0) {
        if (i == 253 && !scc.empty()) return {Temporary, 0, "uint(" + scc + ")"};
        if (!Allowed(i)) return Literal(i, hi);
        if (pendingS[i]) return {};
        if (Loop() && !writtenS[i]) readS.set(i);
        return s[i];
    }
    Val ReadV(U i) {
        if (i >= kV || pendingV[i]) return {};
        if (Loop() && !writtenV[i]) readV.set(i);
        auto a = v[i];
        if (a.tag) a.text = Var(i);
        return a;
    }
    bool PutS(U i, Val a) {
        if (!Allowed(i) || pendingS[i] || !a.tag) return false;
        if (Loop() || phase == Branch) writtenS.set(i);
        s[i] = a;
        return true;
    }
    bool PutV(U i, Val a, const Text& code) {
        if (i >= kV || pendingV[i] || !a.tag || code.empty()) return false;
        if (Loop() || phase == Branch) writtenV.set(i);
        v[i] = a;
        Line(Var(i) + "=" + code + ";");
        return true;
    }
    bool PutMask(U i, Val a) {
        return !(i & 1) && a.IsMask() && PutS(i, a) && PutS(i + 1, a);
    }
    Val ReadMask(U i) {
        if (i == 126 && phase == Branch) return {Mask, 0, "true"};
        if (i == 128) return {Mask, 0, "false"};
        if (i & 1) return {};
        auto a = ReadS(i), b = ReadS(i + 1);
        if (!a.IsMask() || !b.Is(a.tag, a.index) || a.text != b.text) return {};
        return a;
    }
    bool Load(I i) {
        const U op = i.opcode, dst = i.lo >> 15 & 127, root = (i.lo >> 9 & 63) * 2, off = i.lo & 255;
        const bool fixed = i.lo & 256;
        if (op > 10 || (op > 3 && op < 8)) return false;
        const U n = 1u << (op & 7);
        if (dst % std::min(n, 4u)) return false;
        if (op < 8) {
            if (!ReadS(root).Is(Pointer) || !ReadS(root + 1).Is(Pointer, 1) || !fixed || off + n > 12) return false;
        } else {
            for (U j = 0; j < 4; ++j)
                if (!ReadS(root + j).Is(Table, 8 + j)) return false;
            if (fixed) {
                if (off + n > 44 || Loop()) return false;
            } else if (phase != Accumulate || n != 4 || off == 255 || !ReadS(off).Is(PairOffset)) {
                return false;
            }
        }
        for (U j = 0; j < n; ++j) {
            Val a{Table, off + j};
            if (op >= 8) {
                if (fixed)
                    a = {Parameter, off + j, "p[" + Num(off + j) + "]"};
                else
                    a = {PairElement, j, "p[" + Num(8 + j) + "+4u*(tap>>1u)]"};
            }
            if (!PutS(dst + j, a)) return false;
            pendingS.set(dst + j);
        }
        return true;
    }
    Val Binary(U op, Val a, Val b) {
        if (a.tag == Number && b.tag != Number && (op == 2 || op == 14 || op == 16 || op == 38))
            std::swap(a, b);
        switch (op) {
        case 2:
            if (a.tag == Counter && b.Is(Number, 1)) return {Next, 0, "(tap+1u)"};
            if (a.tag == ByteIndex && b.Is(Number, 32)) return {PairOffset};
            if (a.tag == Layers && b.Is(Number, 5)) return {LastLayer};
            break;
        case 14:
            if (a.tag == Counter && b.Is(Number, 1)) return {Temporary, 0, "(tap&1u)"};
            if (a.Is(Table, 3) && b.Is(Number, 0x0fffffffu)) return {Kind};
            if (a.Is(Table, 4) && b.Is(Number, 0xffffe000u)) return {Pitch};
            if (a.tag == LastLayer && b.Is(Number, 8191)) return {LastMasked};
            break;
        case 16:
            if (a.tag == Kind && b.Is(Number, 0xd0000000u)) return {ArrayKind};
            if ((a.tag == Pitch && b.tag == LastMasked) || (a.tag == LastMasked && b.tag == Pitch))
                return {ArrayPitch};
            if (!a.text.empty() && !b.text.empty()) return {Temporary, 0, Save(a.text + "|" + b.text)};
            break;
        case 30:
            if (a.tag == Group && a.index < 2 && b.Is(Number, 3))
                return {Base, a.index, Text("base.") + "xy"[a.index]};
            break;
        case 32:
            if (a.tag == Counter && b.Is(Number, 1)) return {PairIndex};
            break;
        case 38:
            if (a.tag == PairIndex && b.Is(Number, 16)) return {ByteIndex};
            if (a.tag == Cubes && b.Is(Number, 6)) return {Layers};
            break;
        case 39:
            if (a.Is(Table, 4) && b.Is(Number, 13u << 16)) return {Cubes};
            break;
        }
        return {};
    }
    bool Scalar(I i) {
        const U op = i.opcode, dst = i.lo >> 16 & 127, x = i.lo & 255, y = i.lo >> 8 & 255;
        if (i.format == F::Sop1) {
            if (op == 36) {
                if (phase != Begin || !ReadMask(x).Is(Inside) || (dst & 1)) return false;
                phase = Armed;
                return PutMask(dst, {Mask, 0, "true"});
            }
            if (op != 3) return false;
            auto a = ReadS(x, i.hi);
            return !a.text.empty() && !a.IsMask() && PutS(dst, a);
        }
        if (i.format == F::Sop2 && op == 27) {
            auto a = ReadMask(x), b = ReadMask(y);
            scc.clear();
            return phase == Begin && a.tag == Outside && b.tag == Outside && a.index != b.index &&
                   PutMask(dst, {Inside});
        }
        if (i.format == F::Sop2 && op == 11) {
            if (phase != Branch || scc.empty() || x != 126 || y != 128) return false;
            return PutMask(dst, {Mask, 0, scc});
        }
        const auto a = ReadS(x, i.hi), b = ReadS(y, i.hi);
        if (!a.tag || !b.tag || a.IsMask() || b.IsMask()) return false;
        if (i.format == F::Sopc) {
            if ((op != 0 && op != 1 && op != 6 && op != 7) || a.text.empty() || b.text.empty())
                return false;
            if (phase == Active && (!a.Is(Number, 0) || b.tag != Layer || op != 1)) return false;
            scc = Save(a.text + ((op & 1) ? "!=" : "==") + b.text, true);
            return true;
        }
        if (op == 10) {
            if (scc.empty() || a.text.empty() || b.text.empty()) return false;
            return PutS(dst, {Temporary, 0, Save(scc + "?" + a.text + ":" + b.text)});
        }
        auto result = Binary(op, a, b);
        if ((op == 14 || op == 16) && !result.text.empty()) scc = "(" + result.text + "!=0u)";
        else if (op != 38) scc.clear();
        return PutS(dst, result);
    }
    bool Vector(I i) {
        const auto d = direct::DecodeVector(i);
        if (!d || d->writes_exec || (d->form != direct::VectorForm::Normal &&
                                     d->form != direct::VectorForm::ReadFirstLane)) return false;
        std::array<Text, 3> expr;
        std::array<Val, 3> values;
        for (U j = 0; j < d->count; ++j) {
            auto r = d->src[j];
            auto& a = values[j];
            a = r >= 256 ? ReadV(r - 256) : ReadS(r, i.hi);
            if (!a.tag || a.IsMask() || a.text.empty()) return false;
            expr[j] = a.text;
        }
        const auto& [a, b, c] = values;
        if (d->form == direct::VectorForm::ReadFirstLane) {
            if (phase != Active || broadcast || a.tag != Layer) return false;
            broadcast = true;
            return PutS(d->dst, {Layer, 0, Save(a.text)});
        }
        Text mask;
        if (d->mask_src != 0xffff) {
            mask = ReadMask(d->mask_src).text;
            if (mask.empty()) return false;
        }
        auto output = direct::EmitVector(i, expr, mask);
        const U op = i.opcode + (i.format == F::Vop1 ? 384u : i.format == F::Vop2 ? 256u : 0u);
        if (d->mask_dst != 0xffff) {
            if (output.mask.empty() || !output.value.empty()) return false;
            if (phase == Begin && op == 195 && a.tag == Parameter && a.index < 2 && b.Is(Coord, a.index))
                return PutMask(d->mask_dst, {Outside, a.index});
            if (phase == Taps && op == 193 && a.tag == Counter && b.tag == Count && d->mask_dst == 106)
                return PutMask(106, {LoopMask, 0, b.text});
            if (phase != Branch && phase != Accumulate && phase != Active) return false;
            return PutMask(d->mask_dst, {Mask, 0, Save(output.mask, true)});
        }
        if (d->dst < 256 || d->dst >= 256 + kV || !output.mask.empty() || output.value.empty()) return false;
        const bool plain = i.format != F::Vop3 || !(i.lo & 0xf00u || i.hi & 0xf8000000u);
        // Fused projection matches the reference Metal path at face and texel
        // boundaries. Keep the general Direct MAD contract unchanged elsewhere.
        if (op == 287 || op == 289 || op == 321) {
            const bool negate_y = i.format == F::Vop3 && !(i.lo & 0xf00u) &&
                                  (i.hi & 0xf8000000u) == (2u << 29);
            if (d->count != 3 || (!plain && !negate_y)) return false;
            output.value = "dvU(fma(dvF(" + expr[0] + ")," + (negate_y ? "-" : "") +
                           "dvF(" + expr[1] + "),dvF(" + expr[2] + ")))";
        }
        Val val{Temporary};
        if (plain) {
            if (op == 349 && a.tag == Base && b.Is(Number, 0) && c.Is(Lane, a.index))
                val = {Coord, a.index};
            if (op == 389 && a.Is(Group, 2)) val = {GroupFloat};
            if (op == 259 && a.Is(Parameter, 4) && b.tag == GroupFloat) val = {FaceFloat};
            if (op == 392 && a.tag == FaceFloat) val = {Layer};
            if (op == 391 && a.Is(Parameter, 43)) val = {Count};
            if (op == 385) val = a;
            if (op == 324 && phase == Accumulate) val = {CubeFace};
        }
        return PutV(d->dst - 256, val, output.value);
    }
    bool Sample(I i) {
        if (phase != Accumulate || sampled || i.lo != (0xf0000f00u | (36u << 18)) || (i.hi >> 26)) return false;
        const auto op = direct::DecodeImage(i);
        if (!op || op->vaddr > kV - 4 || op->vdata > kV - 4) return false;
        for (U j = 0; j < 8; ++j)
            if (!ReadS(op->srsrc + j).Is(Source, j)) return false;
        for (U j = 0; j < 4; ++j)
            if (!ReadS(op->ssamp + j).Is(Sampler, j)) return false;
        std::array<Text, 4> address;
        for (U j = 0; j < 4; ++j) {
            const auto arg = ReadV(op->vaddr + j);
            if (!arg.tag || (j == 2 && (arg.tag != CubeFace || !writtenV[op->vaddr + j])) ||
                (j == 3 && !arg.Is(Parameter, 5))) return false;
            address[j] = arg.text;
        }
        // This kernel clamps within the projected face. Native cube samples
        // would blend a neighbouring face on the outer row of a lower mip.
        // Remove the SI +1 bias and present the proven CUBEID as an array slice.
        auto face_sample = *op;
        face_sample.da = true;
        for (U j = 0; j < 2; ++j)
            address[j] = "as_type<uint>(as_type<float>(" + address[j] + ")-1.0f)";
        auto expr = direct::EmitImage(face_sample, {"src", "smp", direct::ImageKind::D2Array}, address);
        if (!expr || expr->address_count != 4 || expr->result_count != 4) return false;
        Line("const uint4 value = as_type<uint4>(" + expr->expression + ");");
        for (U j = 0; j < 4; ++j) {
            if (!PutV(op->vdata + j, {Temporary}, "value[" + Num(j) + "]")) return false;
            pendingV.set(op->vdata + j);
        }
        sampled = true;
        return true;
    }
    bool Store(I i) {
        if (phase != Finished || i.lo != (0xf0004f00u | (8u << 18)) || (i.hi >> 21)) return false;
        U addr = i.hi & 255, data = i.hi >> 8 & 255, base = (i.hi >> 16 & 31) * 4;
        if (addr > kV - 3 || data > kV - 4) return false;
        for (U j = 0; j < 8; ++j) {
            auto a = ReadS(base + j);
            if (!(j == 3 ? a.tag == ArrayKind : j == 4 ? a.tag == ArrayPitch : a.Is(Table, j))) return false;
        }
        for (U j = 0; j < 4; ++j)
            if (!ReadV(data + j).tag) return false;
        if (!ReadV(addr).Is(Coord, 0) || !ReadV(addr + 1).Is(Coord, 1) || !ReadV(addr + 2).Is(Layer))
            return false;
        Line("const float4 color = as_type<float4>(uint4(" + Var(data) + "," + Var(data + 1) + "," +
             Var(data + 2) + "," + Var(data + 3) + "));");
        // Preserve the native packed render-target conversion of this pass.
        Line("dst.write(color,uint2(" + Var(addr) + "," + Var(addr + 1) + "),group.z);");
        phase = Stored;
        return true;
    }
    void OpenScope() {
        scc.clear();
        writtenS.reset();
        writtenV.reset();
        readS.reset();
        readV.reset();
        beforeV.reset();
        zeros.reset();
        for (U i = 0; i < kV; ++i) {
            if (v[i].tag) beforeV.set(i);
            if (v[i].Is(Number, 0)) zeros.set(i);
        }
    }
    void CloseScope() {
        scc.clear();
        for (U i = 0; i < kS; ++i)
            if (writtenS[i]) s[i] = {};
        for (U i = 0; i < kV; ++i)
            if (writtenV[i]) v[i] = beforeV[i] && v[i].tag ? Val{Temporary} : Val{};
        body += "    }\n";
    }
    bool BeginLoop(I i, U pc) {
        if (phase != Active || !sawBranch || head || pendingS.any() || pendingV.any()) return false;
        auto d = direct::DecodeVector(i);
        if (!d || d->count != 2 || d->src[0] >= 32 || !ReadS(d->src[0]).Is(Number, 0)) return false;
        OpenScope();
        induction = d->src[0];
        s[induction] = {Counter, 0, "tap"};
        phase = Taps;
        head = pc;
        return true;
    }
    bool Control(I i, direct::Control c, U end) {
        if (i.opcode == 12) {
            if (phase == Branch) return false;
            if (i.lo & 0xf080u) return false;
            if (!(i.lo & 0xf00u)) pendingS.reset();
            if (!(i.lo & 15u)) pendingV.reset();
            return true;
        }
        if (i.opcode == 8) {
            if (phase != Armed || c.action != Action::SkipIf || c.target != end) return false;
            phase = Active;
            Line("if (any(base+lane.xy>=uint2(p[0],p[1]))) return;");
            return true;
        }
        if (i.opcode == 4) {
            if (phase != Active || sawBranch || !broadcast || scc.empty() || c.action != Action::SkipIf ||
                c.target >= end) return false;
            Line("if (" + scc + ") {");
            sawBranch = true;
            endIf = c.target;
            phase = Branch;
            OpenScope();
            return true;
        }
        if (i.opcode == 6) {
            const auto condition = ReadMask(106);
            if (phase != Taps || c.action != Action::BreakIf || condition.tag != LoopMask || c.target >= end)
                return false;
            // Host validation independently bounds the integral count. This
            // branch is wave-uniform because only the scalar buffer supplies it.
            body += "    for (uint tap=0u; tap<min(" + condition.text + "," + Num(kMaxTaps) + "); ++tap) {\n";
            phase = Accumulate;
            return true;
        }
        if (i.opcode == 2) {
            if (phase != Accumulate || !sampled || pendingS.any() || pendingV.any() ||
                c.action != Action::BackEdge || c.target != head || s[induction].tag != Next) return false;
            const auto recurrence = writtenS & readS;
            const auto sums = writtenV & readV;
            if (recurrence.count() != 1 || !recurrence[induction] || sums.count() != 4 || (sums & ~zeros).any())
                return false;
            CloseScope();
            phase = Finished;
            return true;
        }
        return i.opcode == 1 && i.lo == 0xbf810000u && phase == Stored && c.action == Action::End;
    }
    bool NextInstruction(const direct::Program& p, U k) {
        auto i = p.instructions[k];
        auto c = p.control[k];
        if (phase == Armed && (i.format != F::Sopp || i.opcode != 8)) return false;
        if (phase == Stored && (i.format != F::Sopp || i.opcode != 1)) return false;
        if (phase == Branch && k == endIf) {
            if (!c.close || pendingV.any()) return false;
            CloseScope();
            phase = Active;
        }
        if (c.loop && !BeginLoop(i, k)) return false;
        if (!c.loop && phase == Taps && (i.format != F::Sopp || i.opcode != 6)) return false;
        switch (i.format) {
        case F::Smrd: return phase != Branch && Load(i);
        case F::Sop1:
        case F::Sop2:
        case F::Sopc: return Scalar(i);
        case F::Vopc:
        case F::Vop1:
        case F::Vop2:
        case F::Vop3: return Vector(i);
        case F::Mimg: return i.opcode == 36 ? Sample(i) : Store(i);
        case F::Sopp: return Control(i, c, p.instructions.size() - 1);
        default: return false;
        }
    }

public:
    bool Lower(const direct::Program& p) {
        if (!p || p.loops != 1 || p.instructions.empty() || p.instructions.size() > 207 ||
            p.control.size() != p.instructions.size()) return false;
        for (U i = 0; i < 8; ++i) s[i] = {Source, i};
        for (U i = 0; i < 4; ++i) s[i + 8] = {Sampler, i};
        for (U i = 0; i < 2; ++i) s[i + 12] = {Pointer, i};
        for (U i = 0; i < 3; ++i) s[i + 14] = {Group, i, Text("group.") + "xyz"[i]};
        for (U i = 0; i < 2; ++i) v[i] = {Lane, i};
        for (U k = 0; k < p.instructions.size(); ++k)
            if (!NextInstruction(p, k)) return false;
        return phase == Stored;
    }
    Text SourceText() const {
        Text prefix = "#include <metal_stdlib>\nusing namespace metal;\n";
        prefix += direct::VectorHelpers();
        prefix += direct::ImageHelpers();
        prefix += R"MSL(
kernel void armgt_direct_cube_convolve(
        uint3 group [[threadgroup_position_in_grid]],
        uint3 lane [[thread_position_in_threadgroup]],
        const device uint* flat [[buffer(0)]],
        texture2d_array<float, access::write> dst [[texture(0)]],
        texture2d_array<float, access::sample> src [[texture(1)]]) {
    constexpr sampler smp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::nearest);
    const device uint* p = flat + 28;
    const uint2 base = group.xy * 8u;
    if (group.z >= 6u) return;
    uint v0=lane.x, v1=lane.y)MSL";
        for (U j = 2; j < kV; ++j) prefix += ", " + Var(j);
        return prefix + ";\n" + body + "}\n";
    }
};

using Registers = std::span<const U, 16>;
using Resource = MetalTessellationResourceKind;
using Q = std::uint64_t;
constexpr cube_copy::Layout kSky{64, 1, 1, true, true};

inline bool SupportsGrid(const MetalGuestComputeDispatch& d) {
    return d.workgroup_size == Shape{8, 8, 1} &&
           (d.group_count == Shape{8, 8, 6} || d.group_count == Shape{4, 4, 6}) &&
           d.partial_workgroup_size == Shape{} && d.group_start == Shape{} && !d.indirect_args_address;
}

template <class Read>
bool Bind(Registers regs, std::span<U> flat, Read read, bool liverpool, const GuestMemoryMap* map = nullptr) {
    if (flat.size() != kWords) return false;
    // Clamp-to-edge, linear texels and a point-selected mip. No LOD bias.
    constexpr U clamp = 2u | (2u << 3) | (2u << 6);
    constexpr U filters = (1u << 20) | (1u << 22) | (2u << 24) | (1u << 26);
    if (regs[8] != clamp || regs[9] != 0xfff000u || regs[10] != filters || regs[11]) return false;
    std::ranges::copy(regs, flat.begin());
    auto table = flat.subspan<kTable, 12>();
    auto p = flat.subspan<kParameters, 44>();
    const auto valid = [](GuestMemoryRange r) {
        return r.address && !(r.address & 3u) && r.address <= (1ull << 40) - r.size;
    };
    const GuestMemoryRange t{regs[12] | (Q{regs[13]} << 32), table.size_bytes()};
    if (!valid(t) || !read(t.address, std::as_writable_bytes(table))) return false;
    // Loads are scalar, not indexed. A large record count authorizes only
    // the 44-dword prefix used by the proven program and loop bound.
    const auto desc = table.subspan<8, 4>();
    const auto stride = (desc[1] >> 16) & 16383u;
    if ((desc[1] & (liverpool ? 0xc0000000u : 0xc000ff00u)) || (desc[3] & 0xc7800000u) ||
        Q{desc[2]} * std::max(1u, stride) < p.size_bytes()) return false;
    const GuestMemoryRange params{desc[0] | (Q{desc[1] & 255u} << 32), p.size_bytes()};
    if (!valid(params) || cube_copy::Overlap(map, t, params) ||
        !read(params.address, std::as_writable_bytes(p))) return false;
    // Validate as bits before any float conversion. Every face must be
    // inside this single cube, and every pair must be inside p[8..39].
    const U base_level = (table[3] >> 12) & 15u;
    if (base_level > kSky.last) return false;
    const U mip_side = kSky.side >> base_level;
    const U count = p[43];
    if (!p[0] || p[0] > mip_side || !p[1] || p[1] > mip_side || (p[4] & 0x7fffffffu) ||
        (p[5] & 0x7f800000u) == 0x7f800000u || count < std::bit_cast<U>(1.0f) ||
        count > std::bit_cast<U>(float(kMaxTaps))) return false;
    const float taps = std::bit_cast<float>(count);
    if (float(U(taps)) != taps) return false;
    table[3] &= ~(15u << 12);
    auto dst = cube_copy::Select(table.first<8>(), 0, base_level, kSky);
    auto raw = flat.first<8>();
    std::array<U, 8> src{};
    std::ranges::copy(raw, src.begin());
    if (!dst || !cube_copy::Select(src, 0, 0, kSky)) return false;
    bool oversized = false;
    const auto* image = DecodeMetalGuestTextureCached(raw, cube_copy::kFormat, cube_copy::kType, &oversized);
    if (!image || oversized || image->layers != 6 || image->guest_first_layer || image->mips.size() != 2 ||
        !image->repack_11_11_10) return false;
    const GuestMemoryRange input{image->address, image->GuestReadBytes()};
    return input.size && input.size <= 1u << 20 && !cube_copy::Overlap(map, *dst, input) &&
           !cube_copy::Overlap(map, *dst, t) && !cube_copy::Overlap(map, *dst, params) &&
           !cube_copy::Overlap(map, input, t) && !cube_copy::Overlap(map, input, params);
}

inline bool Refresh(const MetalShaderInputMemory& mem, Registers regs, std::span<U> flat, bool liverpool) {
    return Bind(regs, flat, [&](auto a, auto b) { return mem.Read(a, b); }, liverpool, &mem.map);
}

inline std::optional<MetalVerifiedComputeProgram> Compile(
    const MetalGuestComputeDispatch& d, const MetalGuestShader& shader, const direct::Program& p,
    MetalTessellationMslStage& msl, const MetalShaderInputReader& read, bool liverpool, std::string& error,
    std::optional<MetalDirectComputeOverwrite>* overwrite) {
    Convolution kernel;
    if (!read || !SupportsGrid(d) || !kernel.Lower(p)) {
        error = "Direct compute cannot prove cube convolution";
        return {};
    }
    std::array<U, kWords> snapshot{};
    if (!Bind(d.user_data, snapshot, read, liverpool)) {
        error = "Direct compute requires bounded cube convolution inputs";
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
    msl.shader.entry_point = "armgt_direct_cube_convolve";
    msl.shader.source = kernel.SourceText();
    msl.resources.push_back({Resource::StorageBuffer, 0, 0, 0, {}, 1});
    msl.resources.push_back({Resource::StorageTexture, 0, 16, 0, {}, 1, false, true});
    msl.resources.push_back({Resource::Texture, 0, 17, 1, {}, 1});
    out.stage.images.push_back({0, 16, kTable, cube_copy::kFormat, cube_copy::kType, {}, false, true});
    out.stage.images.push_back({0, 17, 0, cube_copy::kFormat, cube_copy::kType, {}});
    if (overwrite) {
        auto& proof = overwrite->emplace();
        proof.matches_grid = SupportsGrid;
        proof.lod = {0, 16, 0, false, true, {}};
        proof.coverage = {
            .descriptor_set = 0, .descriptor_binding = 16, .group_size = d.workgroup_size, .dimensions = 3};
        for (U j = 0; j < 2; ++j)
            proof.coverage.dynamic_exclusive_bounds[j] = MetalComputeBoundSource{.dword = kParameters + j};
    }
    auto& srt = out.stage.srt.emplace();
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, {}};
    srt.dword_count = kWords;
    srt.refresh = [liverpool](const auto& mem, auto regs, auto flat, auto& err) {
        if (Refresh(mem, regs, flat, liverpool)) return true;
        err = "Direct compute cube convolution table changed";
        return false;
    };
    program.matches_specialization = [liverpool](const auto& mem, const auto& prog) {
        std::array<U, kWords> flat{};
        return Refresh(mem, prog.UserData(), flat, liverpool);
    };
    return out;
}
} // namespace armgt::metal::cube_convolve
