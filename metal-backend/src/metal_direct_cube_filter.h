#pragma once

#include "metal_direct_cube_copy.h"
#include <armgt/direct/image.hpp>
#include <armgt/direct/vector.hpp>

#include <array>
#include <bit>
#include <bitset>
#include <climits>
#include <cstdint>
#include <optional>
#include <span>
#include <string>

namespace armgt::metal::cube_filter {
using U = std::uint32_t;
using Text = std::string;
using F = direct::Format;
using I = direct::Instruction;
using Action = direct::FlowAction;

constexpr U kFirst = 16, kSecond = 16 + 197, kCount = kSecond + 9, kTaps = 32;
constexpr U kVectors = 20, kScalars = 108;

// The loop may carry three colour sums as mutable VGPRs. Its only
// scalar recurrence must be a zero-based induction variable compared
// with tap 31 before a single increment. Vector arithmetic is lowered
// from the live program. Tags separately prove the guard, array view,
// resource offsets and store coordinates required for native binding.
class Filter {
    enum Tag {
        Invalid,
        Number,
        Root,
        Group,
        Local,
        Block,
        X,
        Y,
        TargetLevel,
        LastCoord,
        Table,
        Output,
        BasisOffset,
        BasisCoeff,
        Counter,
        Successor,
        TapShift,
        TapOffset,
        Tap,
        CubeBase,
        Layer,
        KindMask,
        ArrayKind,
        Depth,
        Bases,
        LastFace,
        FaceMask,
        Pitch,
        ArrayPitch,
        Face,
        Temporary
    };
    struct Value {
        Tag tag;
        U index = 0;
        bool operator==(const Value&) const = default;
    };
    using Regs = std::array<Value, kScalars>;
    Regs s{};
    std::array<Value, kVectors> v{};
    std::bitset<kScalars> pendingS, readS, writtenS;
    std::bitset<kVectors> pendingV, writtenV;
    bool expectExit = false, guarded = false, loop = false, closed = false, sample = false, store = false, test = false;
    U induction = UINT_MAX, head = 0;
    Text body;
    const bool projected;

    static bool Allowed(U x) { return x < 40 || x == 106 || x == 107; }
    static Value C(U n) { return {Number, n}; }
    static Value A(U n) { return {Table, n}; }
    static Value B(U n) { return {Output, n}; }
    static Text Var(U n) { return "v" + std::to_string(n); }
    static Text Digits(U n) { return std::to_string(n) + "u"; }
    static Value Literal(U n, U hi) {
        if (n >= 128 && n <= 192) return C(n - 128);
        if (n >= 193 && n <= 208) return C(192u - n);
        if (n >= 240 && n <= 247) return C(((126 + (n - 240) / 2) << 23) | ((n & 1u) << 31));
        if (n == 255) return C(hi);
        return {};
    }
    Value ReadS(U r, U hi = 0) {
        if (!Allowed(r)) return Literal(r, hi);
        if (pendingS[r]) return {};
        if (loop && !writtenS[r]) readS.set(r);
        return s[r];
    }
    Value ReadV(U r) const { return r < kVectors && !pendingV[r] ? v[r] : Value{}; }
    bool WriteS(U r, Value val) {
        if (!Allowed(r) || pendingS[r] || !val.tag) return false;
        if (loop) writtenS.set(r);
        s[r] = val;
        return true;
    }
    bool WriteV(U r, Value val) {
        if (r >= kVectors || pendingV[r] || !val.tag) return false;
        if (loop) writtenV.set(r);
        v[r] = val;
        return true;
    }
    // Dynamic scalar offsets are bytes. Only one 3x3 matrix row per
    // face and a bounded stream of 32 float4 taps may supply a read.
    bool Load(I i) {
        U dst = i.lo >> 15 & 127, root = (i.lo >> 9 & 63) * 2, offset = i.lo & 255;
        if (i.opcode > 3 || (root != 0 && root != 2) || ReadS(root) != Value{Root, root} ||
            ReadS(root + 1) != Value{Root, root + 1})
            return false;
        const U width = 1u << i.opcode;
        if (dst % std::min(width, 4u)) return false;
        Value from{};
        if (i.lo & 256) {
            if (loop || offset + width > (root == 0 ? 197u : 9u)) return false;
            from = root ? B(offset) : A(offset);
        } else {
            if (root || offset == 255) return false;
            const auto o = ReadS(offset);
            if (o.tag == BasisOffset && !loop && o.index % 4 == 0 && o.index / 4 + width <= 39)
                from = {BasisCoeff, o.index / 4};
            if (o.tag == TapOffset && loop && width == 4) from = {Tap, 0};
        }
        if (!from.tag) return false;
        for (U j = 0; j < width; ++j) {
            if (!WriteS(dst + j, {from.tag, from.index + j})) return false;
            pendingS.set(dst + j);
        }
        return true;
    }
    static Value Binary(U op, Value a, Value b) {
        if (a.tag == Number && b.tag != Number && (op == 2 || op == 14 || op == 16 || op == 38)) std::swap(a, b);
        switch (op) {
        case 2:
            if (a.tag == BasisOffset && b.tag == Number && b.index <= 152 - a.index)
                return {BasisOffset, a.index + b.index};
            if (a.tag == TapShift && b == C(54 * 4)) return {TapOffset};
            if (a.tag == Counter && b == C(1)) return {Successor};
            if (a.tag == Bases && b == C(5)) return {LastFace};
            break;
        case 14:
            if (a == B(3) && b == C(0xfffffffu)) return {KindMask};
            if (a == B(4) && b == C(0xffffe000u)) return {Pitch};
            if (a.tag == LastFace && b == C(8191u)) return {FaceMask};
            break;
        case 16:
            if (a.tag == KindMask && b == C(0xd0000000u)) return {ArrayKind};
            if ((a.tag == Pitch && b.tag == FaceMask) || (b.tag == Pitch && a.tag == FaceMask)) return {ArrayPitch};
            break;
        case 30:
            if (a.tag == Group && a.index < 2 && b == C(3)) return {Block, a.index};
            if (a.tag == Counter && b == C(4)) return {TapShift};
            break;
        case 38:
            if (a == Value{Group, 2} && b == C(12)) return {BasisOffset, 0};
            if (a == B(8) && b == C(6)) return {CubeBase};
            if (a.tag == Depth && b == C(6)) return {Bases};
            break;
        case 39:
            if (a == B(4) && b == C(13u << 16)) return {Depth};
            break;
        }
        return {};
    }
    bool Scalar(I i) {
        const U dst = i.lo >> 16 & 127;
        auto a = ReadS(i.lo & 255, i.hi);
        if (!a.tag) return false;
        if (i.format == F::Sop1) return i.opcode == 3 && WriteS(dst, a);
        auto b = ReadS(i.lo >> 8 & 255, i.hi);
        if (!b.tag) return false;
        if (i.format == F::Sopc) {
            if (!loop || test || i.opcode != 4 || a.tag != Counter || b != C(kTaps - 1)) return false;
            test = true;
            return true;
        }
        if (test) return false;
        return WriteS(dst, Binary(i.opcode, a, b));
    }
    static Text Arg(Value a) {
        switch (a.tag) {
        case Number:
            return Digits(a.index);
        case Group:
            return Text("group.") + "xyz"[a.index];
        case Block:
            return Text("base.") + "xy"[a.index];
        case BasisCoeff:
            return "u[" + Digits(a.index) + "+3u*group.z]";
        case Tap:
            return "u[" + Digits(54 + a.index) + "+4u*tap]";
        case Counter:
            return "tap";
        case Successor:
            return "(tap+1u)";
        case Table:
            if (a.index >= 194) return "u[" + Digits(a.index) + "]";
            break;
        case CubeBase:
            return "cubeBase";
        default:
            break;
        }
        return {};
    }
    bool Vector(I i) {
        const auto d = direct::DecodeVector(i);
        if (!d || d->form != direct::VectorForm::Normal || d->mask_src != 0xffff) return false;
        std::array<Text, 3> args;
        std::array<Value, 3> src{};
        for (U k = 0; k < d->count; ++k) {
            const U r = d->src[k];
            if (r >= 256) {
                src[k] = ReadV(r - 256);
                args[k] = Var(r - 256);
            } else {
                src[k] = ReadS(r, i.hi);
                args[k] = Arg(src[k]);
            }
            if (!src[k].tag || args[k].empty()) return false;
        }
        if (d->writes_exec) {
            if (guarded || expectExit || i.format != F::Vopc || i.opcode != 212 || src[0] != A(196) ||
                src[1].tag != LastCoord || pendingS[106] || pendingS[107])
                return false;
            s[106] = s[107] = {};
            expectExit = true;
            return true;
        }
        if (d->dst < 256 || d->dst >= 256 + kVectors || d->mask_dst != 0xffff) return false;
        const U dst = d->dst - 256;
        const U id = i.opcode + (i.format == F::Vop1 ? 384 : i.format == F::Vop2 ? 256 : 0);
        const auto [a, b, c] = src;
        Value val{Temporary};
        switch (id) {
        case 385:
            if (i.format != F::Vop1) return false;
            val = a == A(195) ? Value{TargetLevel} : a;
            break;
        case 349:
            if (b != C(0)) return false;
            if (a.tag == Block && c == Value{Local, a.index})
                val = {a.index ? Y : X};
            else if (a == Value{Group, 2} && c.tag == CubeBase)
                val = {Layer};
            else
                return false;
            break;
        case 276:
            if ((a.tag == X && b.tag == Y) || (a.tag == Y && b.tag == X))
                val = {LastCoord};
            else
                return false;
            break;
        case 324:
            if (!loop || (i.lo & 0x800u) || (i.hi & 0x18000000u)) return false;
            val = {Face};
            break;
        case 259:
        case 264:
        case 287:
        case 289:
        case 321:
        case 325:
        case 326:
        case 327:
        case 340:
        case 390:
        case 423:
        case 426:
        case 430:
            break;
        default:
            return false;
        }
        const auto mode = projected ? direct::MultiplyAdd::Contract : direct::MultiplyAdd::Separate;
        const auto expr = direct::EmitVector(i, args, {}, mode);
        if (expr.value.empty() || !expr.mask.empty() || !WriteV(dst, val)) return false;
        body += (loop ? "        " : "    ") + Var(dst) + " = " + expr.value + ";\n";
        return true;
    }
    bool Sample(I i) {
        if (!loop || sample || i.lo != (0xf0000700u | (36u << 18)) || (i.hi >> 26)) return false;
        const auto op = direct::DecodeImage(i);
        if (!op || op->vaddr > kVectors - 4 || op->vdata > kVectors - 3) return false;
        for (U j = 0; j < 8; ++j)
            if (ReadS(op->srsrc + j) != A(182 + j)) return false;
        for (U j = 0; j < 4; ++j)
            if (ReadS(op->ssamp + j) != A(190 + j)) return false;
        std::array<Text, 4> addr;
        for (U j = 0; j < 4; ++j) {
            if (!ReadV(op->vaddr + j).tag) return false;
            addr[j] = Var(op->vaddr + j);
        }
        if (ReadV(op->vaddr + 2).tag != Face || !writtenV[op->vaddr + 2]) return false;
        // Packed sky faces clamp to the face edge after projection, matching
        // SampleAddressing on lowered 2D-array cube views. A native cube would
        // interpolate across a neighbouring face at low mips.
        auto sample_op = *op;
        if (projected) {
            sample_op.da = true;
            for (U j = 0; j < 2; ++j)
                addr[j] = "as_type<uint>(as_type<float>(" + addr[j] + ")-1.0f)";
        }
        const auto kind = projected ? direct::ImageKind::D2Array : direct::ImageKind::Cube;
        auto expr = direct::EmitImage(sample_op, {"src", "smp", kind}, addr);
        if (!expr || expr->address_count != 4 || expr->result_count != 3) return false;
        body += "        uint3 sampled = as_type<uint3>((" + expr->expression + ").rgb);\n";
        for (U j = 0; j < 3; ++j) {
            if (!WriteV(op->vdata + j, {Temporary})) return false;
            pendingV.set(op->vdata + j);
            body += "        " + Var(op->vdata + j) + " = sampled[" + Digits(j) + "];\n";
        }
        sample = true;
        return true;
    }
    bool Store(I i) {
        if (!closed || store || i.lo != (0xf0004700u | (9u << 18)) || (i.hi >> 21)) return false;
        U addr = i.hi & 255, data = i.hi >> 8 & 255, base = (i.hi >> 16 & 31) * 4;
        if (addr > kVectors - 4 || data > kVectors - 3) return false;
        for (U j = 0; j < 8; ++j) {
            Value expected = j == 3 ? Value{ArrayKind} : j == 4 ? Value{ArrayPitch} : B(j);
            if (ReadS(base + j) != expected) return false;
        }
        if (ReadV(addr).tag != X || ReadV(addr + 1).tag != Y || ReadV(addr + 2).tag != Layer ||
            ReadV(addr + 3).tag != TargetLevel)
            return false;
        for (U k = 0; k < 3; ++k)
            if (!ReadV(data + k).tag) return false;
        body += "    const float3 rgb = as_type<float3>(uint3(" + Var(data) + "," + Var(data + 1) + "," +
                Var(data + 2) +
                "));\n"
                "    dst.write(" + (projected ? "float4(rgb,1.0f)" : "csFilteredPixel(float4(rgb,1.0f))") +
                ",uint2(" +
                Var(addr) + "," + Var(addr + 1) + "),group.z);\n";
        store = true;
        return true;
    }
    bool Begin(const direct::Program& p, U pc) {
        if (!guarded || loop || closed || pendingV.any()) return false;
        // Only one scalar induction variable may carry across the backedge.
        // Discover the update structurally and prove the loop bound below.
        for (U j = pc; j < p.instructions.size(); ++j) {
            auto& i = p.instructions[j];
            if (i.format == F::Sop2 && i.opcode == 2) {
                const U d = i.lo >> 16 & 127, a = i.lo & 255, b = i.lo >> 8 & 255;
                if ((a == d && b == 129) || (b == d && a == 129)) {
                    if (induction != UINT_MAX || !Allowed(d) || ReadS(d) != C(0)) return false;
                    induction = d;
                }
            }
            if (p.control[j].action == Action::BackEdge) break;
        }
        if (induction == UINT_MAX) return false;
        s[induction] = {Counter};

        head = pc;
        loop = true;
        body += "    for (uint tap=0u; tap<32u; ++tap) {\n";
        return true;
    }
    bool Control(const I& i, const direct::Control& c, U end) {
        if (i.opcode == 12) {
            if (i.lo & 0xf080u) return false;
            if (!(i.lo & 0xf00u)) pendingS.reset();
            if (!(i.lo & 15u)) pendingV.reset();
            return true;
        }
        if (i.opcode == 8) {
            if (!expectExit || c.action != Action::SkipIf || c.target != end) return false;
            expectExit = false;
            guarded = true;
            body += "    if (any(base+lane.xy >= uint2(u[196]))) return;\n";
            return true;
        }
        if (i.opcode == 5) {
            if (!loop || !test || !sample || c.action != Action::BackEdge || c.target != head || pendingS.any() ||
                pendingV.any() || s[induction].tag != Successor)
                return false;
            auto carried = readS & writtenS;
            if (carried.count() != 1 || !carried[induction]) return false;
            // A temporary from one iteration cannot authorize an image
            // coordinate after the loop. Mutable VGPR arithmetic is real MSL.
            for (U k = 0; k < kScalars; ++k)
                if (writtenS[k]) s[k] = {};
            for (U k = 0; k < kVectors; ++k)
                if (writtenV[k]) v[k] = {Temporary};
            loop = false;
            closed = true;
            test = false;
            body += "    }\n";
            return true;
        }
        return i.opcode == 1 && i.lo == 0xbf810000u && store && c.action == Action::End;
    }
    bool Next(const direct::Program& p, U k) {
        auto& i = p.instructions[k];
        if (expectExit && (i.format != F::Sopp || i.opcode != 8)) return false;
        if (store && (i.format != F::Sopp || i.opcode != 1)) return false;
        if (p.control[k].loop && !Begin(p, k)) return false;
        switch (i.format) {
        case F::Smrd:
            return Load(i);
        case F::Sop1:
        case F::Sop2:
        case F::Sopc:
            return Scalar(i);
        case F::Vopc:
        case F::Vop1:
        case F::Vop2:
        case F::Vop3:
            return Vector(i);
        case F::Mimg:
            return i.opcode == 36 ? Sample(i) : Store(i);
        case F::Sopp:
            return Control(i, p.control[k], p.instructions.size() - 1);
        default:
            return false;
        }
    }

public:
    explicit Filter(bool array) : projected(array) {}
    bool Lower(const direct::Program& p) {
        if (!p || p.loops != 1 || p.instructions.empty() || p.instructions.size() > 256 ||
            p.control.size() != p.instructions.size())
            return false;
        for (U k = 0; k < 4; ++k) s[k] = {Root, k};
        for (U k = 0; k < 3; ++k) s[4 + k] = {Group, k};
        for (U k = 0; k < 2; ++k) v[k] = {Local, k};
        for (U k = 0; k < p.instructions.size(); ++k)
            if (!Next(p, k)) return false;
        return store && closed;
    }
    Text Source() const {
        Text prefix = "#include <metal_stdlib>\nusing namespace metal;\n";
        prefix += direct::VectorHelpers();
        prefix += direct::ImageHelpers();
        if (!projected) prefix += kPackedFilterWrite;
        prefix += R"MSL(
kernel void armgt_direct_cube_filter(
        uint3 group [[threadgroup_position_in_grid]],
        uint3 lane [[thread_position_in_threadgroup]],
        const device uint* flat [[buffer(0)]],
        texture2d_array<float, access::write> dst [[texture(0)]],
        )MSL";
        prefix += projected ? "texture2d_array" : "texturecube";
        prefix += R"MSL(<float, access::sample> src [[texture(1)]]) {
    constexpr sampler smp(coord::normalized, address::)MSL";
        prefix += projected ? "clamp_to_edge" : "repeat";
        prefix += R"MSL(, filter::linear, mip_filter::linear);
    const device uint* u = flat + 16;
    const uint2 base = group.xy * 8u;
    const uint cubeBase = 6u*u[205];
    if (group.z >= 6u) return;
    uint v0=lane.x, v1=lane.y)MSL";
        for (U i = 2; i < kVectors; ++i) prefix += "," + Var(i) + "=0u";
        return prefix + ";\n" + body + "}\n";
    }
};

using Registers = std::span<const U, 16>;
using Shape = std::array<U, 3>;
using Resource = MetalTessellationResourceKind;
using Q = std::uint64_t;
inline bool ValidSampler(std::span<const U, 4> d) {
    // Match the native constant sampler, including seamless cube edges.
    constexpr U linear = 1, zLinear = 2, mipLinear = 2;
    constexpr U filters = (linear << 20) | (linear << 22) | (zLinear << 24) | (mipLinear << 26);
    return d[0] == 0 && d[1] == 0xfff000u && d[2] == filters && d[3] == 0;
}
inline bool Projected(std::span<const U> flat) {
    if (flat.size() != kCount) return false;
    const U side = (flat[kFirst + 184] & 16383u) + 1;
    return side == cube_copy::kSkyCopy.side || side == cube_copy::kSky128.side;
}
template <class Read> bool Bind(Registers regs, std::span<U> flat, Read read, const GuestMemoryMap* map = nullptr) {
    if (flat.size() != kCount) return false;
    std::ranges::copy(regs, flat.begin());
    auto a = flat.subspan<kFirst, 197>();
    auto b = flat.subspan<kSecond, 9>();
    const GuestMemoryRange primary{regs[0] | (Q{regs[1]} << 32), a.size_bytes()};
    const GuestMemoryRange target{regs[2] | (Q{regs[3]} << 32), b.size_bytes()};
    auto valid = [](GuestMemoryRange r) {
        return r.address && !(r.address & 3u) && r.address <= (1ull << 40) - r.size;
    };
    if (!valid(primary) || !valid(target) || cube_copy::Overlap(map, primary, target) ||
        !read(primary.address, std::as_writable_bytes(a)) || !read(target.address, std::as_writable_bytes(b)))
        return false;
    const U src_side = (a[184] & 16383u) + 1;
    const auto src_layout = src_side == cube_copy::kSky128.side ? cube_copy::kSky128
                          : src_side == cube_copy::kSkyCopy.side ? cube_copy::kSkyCopy
                                                                 : cube_copy::kSource;
    const bool small = (b[2] & 16383u) + 1 == cube_copy::kSmallTarget.side;
    const auto dst_layout = src_layout.reverse
        ? (small ? cube_copy::kSkySmall : src_layout)
        : (small ? cube_copy::kSmallTarget : cube_copy::kTarget);
    if (!ValidSampler(a.subspan<190, 4>()) || a[195] > dst_layout.last || !a[196] ||
        a[196] > (dst_layout.side >> a[195])) return false;
    const auto layout = cube_copy::TargetLayout(dst_layout, b.first<8>());
    auto dst = cube_copy::Select(b.first<8>(), b[8], a[195], layout);
    std::array<U, 8> probe{};
    auto raw = a.subspan<182, 8>();
    std::ranges::copy(raw, probe.begin());
    if (!dst || !cube_copy::Select(probe, 0, 0, src_layout)) return false;
    // Explicit, per-tap LOD can cross any pair of levels. Keep all source
    // faces and the complete mip chain. Never substitute a base-only cube.
    bool oversized = false;
    const auto* image = DecodeMetalGuestTextureCached(raw, cube_copy::kFormat, cube_copy::kType, &oversized);
    if (!image || oversized || image->layers != 6 || image->guest_first_layer ||
        image->mips.size() != src_layout.last + 1 || image->repack_11_11_10 != src_layout.reverse) return false;
    const GuestMemoryRange src{image->address, image->GuestReadBytes()};
    if (!src.size || src.size > 4u << 20) return false;
    return !cube_copy::Overlap(map, *dst, src) && !cube_copy::Overlap(map, *dst, primary) &&
           !cube_copy::Overlap(map, *dst, target) && !cube_copy::Overlap(map, src, primary) &&
           !cube_copy::Overlap(map, src, target);
}
inline bool Refresh(const MetalShaderInputMemory& mem, Registers regs, std::span<U> flat) {
    return Bind(regs, flat, [&](auto a, auto b) { return mem.Read(a, b); }, &mem.map);
}
inline bool SupportsGrid(const MetalGuestComputeDispatch& d) {
    const auto [x, y, z] = d.group_count;
    return d.workgroup_size == Shape{8, 8, 1} && x && x <= 32 && x == y && z == 6 &&
           d.partial_workgroup_size == Shape{} && d.group_start == Shape{} && !d.indirect_args_address;
}

inline std::optional<MetalVerifiedComputeProgram> Compile(const MetalGuestComputeDispatch& d,
                                                          const MetalGuestShader& shader, const direct::Program& p,
                                                          MetalTessellationMslStage& msl,
                                                          const MetalShaderInputReader& read, std::string& error,
                                                          std::optional<MetalDirectComputeOverwrite>* overwrite) {
    if (!read || !SupportsGrid(d)) {
        error = "Direct compute cannot prove cube filter";
        return {};
    }
    std::array<U, kCount> snapshot{};
    if (!Bind(d.user_data, snapshot, read)) {
        error = "Direct compute requires disjoint filtered cube views";
        return {};
    }
    const bool projected = Projected(snapshot);
    Filter kernel(projected);
    if (!kernel.Lower(p)) {
        error = "Direct compute cannot prove cube filter";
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
    msl.shader.entry_point = "armgt_direct_cube_filter";
    msl.shader.source = kernel.Source();
    msl.resources.push_back({Resource::StorageBuffer, 0, 0, 0, {}, 1});
    msl.resources.push_back({Resource::StorageTexture, 0, 16, 0, {}, 1, false, true});
    msl.resources.push_back({Resource::Texture, 0, 17, 1, {}, 1});
    out.stage.images.push_back({0, 16, kSecond, cube_copy::kFormat, cube_copy::kType, {}, false, true});
    out.stage.images.push_back({0, 17, kFirst + 182, cube_copy::kFormat, cube_copy::kType, {}});
    if (overwrite) {
        auto& proof = overwrite->emplace();
        proof.lod = {0, 16, 0, false, true, {}};
        proof.coverage = {
            .descriptor_set = 0, .descriptor_binding = 16, .group_size = d.workgroup_size, .dimensions = 3};
        proof.coverage.dynamic_exclusive_bounds[0] = proof.coverage.dynamic_exclusive_bounds[1] =
            MetalComputeBoundSource{.dword = kFirst + 196};
        proof.matches_grid = SupportsGrid;
    }
    auto& srt = out.stage.srt.emplace();
    srt.flat_buffer = MetalVerifiedShaderSrt::Binding{0, 0, {}};
    srt.dword_count = kCount;
    srt.refresh = [projected](const auto& mem, auto regs, auto flat, auto& err) {
        if (Refresh(mem, regs, flat) && Projected(flat) == projected) return true;
        err = "Direct compute cube filter table changed";
        return false;
    };
    program.matches_specialization = [projected](const auto& mem, const auto& prog) {
        std::array<U, kCount> flat{};
        return Refresh(mem, prog.UserData(), flat) && Projected(flat) == projected;
    };
    return out;
}
} // namespace armgt::metal::cube_filter
