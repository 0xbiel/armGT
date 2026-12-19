// armGT Direct. Fragment-stage hardware inputs, interpolation and color exports.
// AMD Sea Islands ISA §§10.4,11 and CIK 3D Register Reference SPI controls.
#include <armgt/direct/io.hpp>
#include <armgt/direct/image.hpp>
#include <armgt/direct/vector.hpp>
#include <armgt/direct/triangle_fetch.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <string_view>

namespace armgt::direct {
namespace {
using U = std::uint32_t;
using Text = std::string;
constexpr auto NoReg = IoNoRegister;
constexpr std::string_view Channels = "xyzw";

Text Num(U n) { return std::to_string(n); }
Text V(U reg) { return "v" + Num(reg); }
Text Bits(const Text& v) { return "as_type<uint>(" + v + ")"; }
Text F(U reg) { return "as_type<float>(" + V(reg) + ")"; }

IoPlan Fail(const char* reason, U pc = 0xffffffffu) {
    IoPlan p;
    p.error = reason;
    if (pc != 0xffffffffu) p.error += " at word " + Num(pc);
    return p;
}

enum class Interp : std::uint8_t { None, Flat, Perspective, Linear, Vertex };
struct Link {
    U slot{};
    bool fill{}, flat{}, raw{}, first_vertex{}, replay{};
    U value{};
    U round_mask{};
    std::array<U,4> lane{3,3,3,3};
};

struct Vin {
    U src{}, attr{}, channel{}, dst{};
    explicit Vin(const Instruction& ins) :
        src(ins.lo & 255), attr((ins.lo >> 10) & 63), channel((ins.lo >> 8) & 3),
        dst((ins.lo >> 18) & 255) {}
};

struct Inputs {
    std::array<Link,32> link{};
    std::array<Interp,32> slot{};
    std::array<Interp,256> native{};
    std::array<bool,256> second{};
    std::array<U,256> last_read{}; // Last fused interpolation reading this native register, plus one.
    std::array<std::uint16_t,256> pair{};
    U nopen{};
    bool vertex{}, gradients{};
    bool position{}, front{}, coverage{};
    Interp bary{Interp::None};
    Inputs() { pair.fill(NoReg); }
};

struct Outputs {
    U used{};
    std::array<U,8> mask{};
    bool vm{}, done{};
};

void Append(Text& dst, const Text& item) {
    if (!dst.empty()) dst += ", ";
    dst += item;
}

bool SystemInputs(const IoState& s, Inputs& in, IoPlan& plan) {
    if (s.input_ena != s.input_addr || (s.input_ena & ~0x7f77u) ||
        (s.baryc & ~0x1131111u) || ((s.baryc >> 16) & 3) == 3) return false;
    if (s.render_target_array_index &&
        (!(s.input_addr & (1u<<13)) || (s.ancillary & ~3u))) return false;
    const auto set = [&](U d, const Text& e) { plan.init += V(d) + " = " + e + ";\n"; };
    U reg = 0;
    for (U bit = 0; bit < 15; ++bit) {
        if (!(s.input_addr & (1u << bit))) continue;
        if (bit < 7) {
            // At 1x, sample, center and centroid all denote the pixel center.
            // Metal allows only a single center perspective mode per barycentric input.
            const auto mode = bit < 3 ? Interp::Perspective : Interp::Linear;
            if (!s.barycentrics || !s.triangles) return false;
            in.native[reg] = in.native[reg + 1] = mode;
            in.second[reg + 1] = true;
            if (!(plan.raw_barycentric_mask & (1u << bit))) {
                if (s.per_vertex || s.experimental_gradients) return false;
                reg += 2;
                continue;
            }
            if (in.bary != Interp::None && in.bary != mode) return false;
            in.bary = mode;
            set(reg++, Bits("direct_bc.y"));
            set(reg++, Bits("direct_bc.z"));
        } else if (bit < 12) {
            in.position = true;
            auto p = Text("direct_pos.") + Channels[bit - 8];
            if (bit < 10 && (s.baryc & 0x100000u)) p = "floor(" + p + ")";
            // SPI POS_W_FLOAT carries clip W, not the reciprocal supplied by Metal.
            if (bit == 11) p = "1.0f / " + p;
            set(reg++, Bits(p));
        } else if (bit == 12) {
            in.front = true;
            set(reg++, (s.baryc & 0x1000000u) ? "(direct_front ? 1u : 0u)"
                                               : Bits("direct_front ? 1.0f : -1.0f"));
        } else if (bit == 13) {
            if (s.ancillary & ~0x07ff0003u) return false;
            const auto bits = Num(s.ancillary) + "u";
            set(reg++, s.render_target_array_index ?
                "(((direct_layer & 2047u) << 16) | " + bits + ")" : bits);
        } else {
            in.coverage = true;
            set(reg++, "direct_coverage");
        }
    }
    plan.input_vgprs = static_cast<std::uint16_t>(reg);
    return true;
}

bool Resolve(const IoState& s, Inputs& in, std::span<const Instruction> code, U& at) {
    // Track the actual VS slots, not the ordinal in the PS interpolation table.
    std::array<int,32> owner{};
    owner.fill(-1);
    for (U i=0; i<s.num_interp; ++i) {
        const auto control = s.input_cntl[i];
        if (control & ~0x4073fu) return false; // no wrap/sprite modes
        auto& link = in.link[i];
        link.flat = (control & 0x400u) != 0;
        link.fill = (control & 0x20u) && !link.flat;
        link.raw = (control & 0x20u) && link.flat;
        link.value = (control >> 8) & 3;
        if (!link.fill) {
            const auto& vs = s.varyings[control & 31];
            link.slot = vs.slot;
            link.first_vertex = !link.flat && s.first_vertex_param.has_value();
            link.replay = s.replay_endpoints;
            if(s.triplet) {
                for(U c=0;c<4;++c)link.lane[c]=s.triplet->Lane(control & 31,c);
            }
            if (s.experimental_integer_rounding && !link.flat) {
                if (vs.integer_mask & ~U(vs.mask)) return false;
                link.round_mask = vs.integer_mask;
            }
        }
    }
    for (U k=0; k<code.size(); ++k) {
        const auto& ins = code[k];
        if (ins.format != Format::Vintrp) continue;
        at = ins.pc;
        const Vin v(ins);
        if (ins.words != 1 || ins.lo >> 26 != 50 || ins.opcode != ((ins.lo >> 16) & 3) ||
            ins.opcode > 2 || v.attr >= s.num_interp || (ins.opcode == 2 && v.src > 2))
            return false;
        const auto& link = in.link[v.attr];
        if (link.fill) continue;
        const auto param = s.input_cntl[v.attr] & 31;
        const auto& producer = s.varyings[param];
        if (link.slot >= 32 || (producer.mask & ~15u) || !(producer.mask & (1u << v.channel))) return false;
        auto& claim = owner[link.slot];
        if (claim >= 0 && static_cast<U>(claim) != param) return false;
        claim = static_cast<int>(param);
        if (ins.opcode==2 && link.first_vertex) {
            in.slot[triangle::FirstVertexSlot]=Interp::Flat;
            continue;
        }
        // Only the proved MOV lane is gathered. Keep the other lanes of
        // this same PARAM on their native hardware interpolation path.
        if (ins.opcode==2 && link.lane[v.channel]<3) continue;
        auto& mode = in.slot[link.slot];
        Interp wanted = Interp::None;
        if (link.raw || (ins.opcode == 2 && !link.flat)) wanted = Interp::Vertex;
        else if (link.flat) wanted = Interp::Flat;
        else wanted = in.native[v.src];
        if (wanted == Interp::None) return false;
        if (mode != Interp::None && mode != wanted) {
            if (mode == Interp::Flat || wanted == Interp::Flat) return false;
            wanted = Interp::Vertex;
        }
        if (wanted == Interp::Vertex) {
            if (!s.triangles) return false;
            if (s.per_vertex) in.vertex = true;
            else if (s.experimental_gradients && s.barycentrics) in.gradients = true;
            else return false;
        }
        mode = wanted;
    }
    for (U k=0; k<code.size(); ++k) {
        const auto& ins = code[k];
        if (ins.format != Format::Vintrp || ins.opcode == 2) continue;
        const Vin v(ins);
        const auto& link = in.link[v.attr];
        if (!link.fill && !link.flat && in.slot[link.slot] != Interp::Vertex)
            in.last_read[v.src] = k + 1;
    }
    return true;
}

Text Field(const Link& link, U channel, const Text& accessor={}) {
    if (link.fill) {
        // DEFAULT_VAL 0..3 select black/white RGB and zero/one alpha.
        return (link.value & (channel == 3 ? 1u : 2u)) ? "1.0f" : "0.0f";
    }
    return "direct_in.p" + Num(link.slot) + accessor + "." + Channels[channel];
}

Text VertexParam(const Inputs& in, const Link& link, U channel, U selector, bool mov = false) {
    if (in.gradients) {
        const auto field = Num(link.slot) + "." + Channels[channel];
        const auto base = "direct_p0_" + field;
        const bool rounded = mov && (link.round_mask & (1u << channel));
        if (selector == 2) return rounded ? "rint(" + base + ")" : base;
        const auto slope = (selector == 0 ? "direct_p10_" : "direct_p20_") + field;
        if (rounded) return "(rint(" + base + " + " + slope + ") - rint(" + base + "))";
        return link.raw ? "(" + base + " + " + slope + ")" : slope;
    }
    const auto base = Field(link,channel,".get(vertex_index::first)");
    if (selector == 2) return base;
    const auto other = Field(link,channel, selector == 0 ? ".get(vertex_index::second)"
                                                       : ".get(vertex_index::third)");
    return link.raw ? other : "(" + other + " - " + base + ")";
}

bool IsOpen(const Inputs& in, U reg) {
    return reg < in.pair.size() && in.pair[reg] != NoReg;
}

bool WriteConflicts(const Inputs& in, U reg, U k) {
    return reg >= in.pair.size() || IsOpen(in,reg) || in.last_read[reg] > k+1;
}

bool Interpolate(Inputs& in, const Instruction& ins, U k, IoStep& step) {
    const Vin v(ins);
    const auto& link = in.link[v.attr];
    const auto per_vertex = !link.fill && in.slot[link.slot] == Interp::Vertex;
    const auto param = static_cast<std::uint16_t>((v.attr << 2) | v.channel);
    if (ins.opcode == 2) {
        if (WriteConflicts(in,v.dst,k)) return false;
        step.dst = static_cast<std::uint16_t>(v.dst);
        if (link.first_vertex) {
            const U lane = link.replay && v.src!=2 ? v.src+1 : v.channel;
            step.expr=Bits(Field(Link{triangle::FirstVertexSlot},lane));
            return true;
        }
        if (link.lane[v.channel]<3) {
            constexpr const char* endpoint[]{"direct_t10.","direct_t20.","direct_t0."};
            step.expr=Bits(Text(endpoint[v.src])+Channels[link.lane[v.channel]]);
            return true;
        }
        step.expr = Bits(per_vertex ? VertexParam(in,link,v.channel,v.src,true) :
            v.src == 2 ? Field(link,v.channel) : "0.0f");
        return true;
    }
    if (IsOpen(in,v.src)) return false;
    if (per_vertex) {
        if (WriteConflicts(in,v.dst,k)) return false;
        const auto z = ins.opcode == 0 ? VertexParam(in,link,v.channel,2) : F(v.dst);
        const auto slope = VertexParam(in,link,v.channel,ins.opcode);
        step.dst = static_cast<std::uint16_t>(v.dst);
        step.expr = Bits("fma(" + slope + ", " + F(v.src) + ", " + z + ")");
        step.reads.push_back(static_cast<std::uint16_t>(v.src));
        if (ins.opcode == 1) step.reads.push_back(step.dst);
        return true;
    }
    if (!link.fill && !link.flat) {
        if (in.native[v.src] == Interp::None || in.second[v.src] != bool(ins.opcode)) return false;
    }
    if (ins.opcode == 0) {
        if (WriteConflicts(in,v.dst,k)) return false;
        in.pair[v.dst] = param;
        ++in.nopen;
    } else {
        if (in.pair[v.dst] != param || in.last_read[v.dst] > k+1) return false;
        --in.nopen;
        in.pair[v.dst] = NoReg;
        step.dst = static_cast<std::uint16_t>(v.dst);
        step.expr = Bits(Field(link,v.channel));
    }
    return true;
}

// A VOP2 can run in a subset of the lanes between fused P1 and P2.
// Require an adjacent save/restore of EXEC around one VGPR-only operation.
// SafeBetween still checks that operation's VGPR reads and writes, and
// PlanIo rejects any branch into this sequence while the pair is open.
bool MaskedVectorStep(std::span<const Instruction> code, U k) {
    if (k+2 >= code.size()) return false;
    const auto& save = code[k];
    const auto& restore = code[k+2];
    const U pair = (save.lo >> 16) & 127;
    if (save.format != Format::Sop1 || save.opcode != 36 || save.words != 1 ||
        pair >= 104 || (pair & 1) || (save.lo & 255) != 106 ||
        restore.format != Format::Sop1 || restore.opcode != 4 || restore.words != 1 ||
        ((restore.lo >> 16) & 127) != 126 || (restore.lo & 255) != pair ||
        code[k+1].format != Format::Vop2) return false;
    const auto op = DecodeVector(code[k+1]);
    return op && op->form == VectorForm::Normal && op->dst >= 256 && op->dst < 512 &&
           op->mask_dst == NoReg && !op->writes_exec;
}

bool SafeBetween(std::span<const Instruction> code, const Inputs& in, U k,
                 bool allow_deferred_sample_width, IoStep& step) {
    const auto& ins = code[k];
    // Merging two VINTRP steps is allowed only if no intervening instruction
    // consumes the partial sum, changes its lanes or touches its destination.
    switch (ins.format) {
    case Format::Sopp:
        return !in.nopen || ins.opcode == 0 || ins.opcode == 12;
    case Format::Sop1:
        if (!in.nopen) return true;
        if (ins.opcode >= 32) return MaskedVectorStep(code,k);
        if (((ins.lo >> 16) & 127) < 126) return true;
        return k >= 2 && MaskedVectorStep(code,k-2);
    case Format::Sopk:
    case Format::Sop2:
        return !in.nopen || ((ins.lo >> 16) & 127) < 126;
    case Format::Sopc:
    case Format::Smrd: return true;
    case Format::Vopc:
    case Format::Vop1:
    case Format::Vop2:
    case Format::Vop3: {
        const auto op = DecodeVector(ins);
        if (!op || (in.nopen && (op->writes_exec || op->form == VectorForm::RelativeSource)))
            return false;
        for (U j=0; j<op->count; ++j) {
            if (op->src[j] >= 256 && IsOpen(in,op->src[j]-256)) return false;
        }
        return op->dst == NoReg || op->dst < 256 || !WriteConflicts(in,op->dst-256,k);
    }
    case Format::Mimg:
    case Format::Mubuf:
    case Format::Mtbuf: {
        // Conservative upper bounds for read-only fragment loads. Decline
        // stores, atomics, and reads that might address an open temporary.
        const U op = ins.opcode;
        const bool image = ins.format == Format::Mimg;
        const U src = ins.hi & 255, dst = (ins.hi >> 8) & 255;
        U src_count{}, dst_count{};
        if (image) {
            switch (op) {
            case 14: src_count=1; break; // mip for GET_RESINFO
            case 32: case 39: case 96: src_count=3; break;
            case 0: case 1: case 36: case 40: case 47: src_count=4; break;
            default: return false;
            }
            // A non-array IMAGE_SAMPLE reads two coordinates for a 2D
            // view. The same encoding on a cube or volume reads a third.
            // Keep both XY and all result hazards unconditional and let
            // Prepare prove the bound view for this exact instruction.
            if (allow_deferred_sample_width && op==32 && IsOpen(in,src+2)) {
                const auto sample=DecodeImage(ins);
                if (!sample || sample->da || sample->r128 || sample->tfe || sample->lwe) return false;
                step.requires_2d_sample=true;
                src_count=2;
            }
            dst_count = std::popcount((ins.lo >> 8) & 15u) + ((ins.lo >> 16) & 1u);
        } else {
            if (op >= (ins.format == Format::Mtbuf ? 4u : 16u) ||
                (op >= 4 && op <= 7) || (ins.lo & (3u << 15))) return false;
            src_count = ((ins.lo >> 12) & 1u) + ((ins.lo >> 13) & 1u);
            constexpr U raw_width[] = {1,2,4,3};
            dst_count = op < 4 ? 1u+op : op >= 12 ? raw_width[op-12] : 1u;
            dst_count += (ins.hi >> 23) & 1u;
        }
        for (U n=0; n<src_count; ++n) if (IsOpen(in,src+n)) return false;
        for (U n=0; n<dst_count; ++n) if (WriteConflicts(in,dst+n,k)) return false;
        return true;
    }
    case Format::Ds:
        if (IsOpen(in,ins.hi & 255)) return false;
        if (ins.opcode == 13) return !IsOpen(in,(ins.hi >> 8) & 255);
        return (ins.opcode == 54 || IsQuadBroadcast(ins)) && !WriteConflicts(in,ins.hi >> 24,k);
    case Format::Exp:
    case Format::Vintrp: return false;
    }
    return false;
}

Text TargetType(IoTarget t) {
    switch (t) {
    case IoTarget::Float: return "float4";
    case IoTarget::UInt: return "uint4";
    case IoTarget::SInt: return "int4";
    default: return {};
    }
}

Text ColorValue(U fmt, IoTarget type, U component, U reg) {
    const auto src = V(reg);
    const auto lane = component & 1 ? ".y" : ".x";
    if (fmt == 1 || fmt == 2 || fmt == 9) {
        if (type == IoTarget::Float) return F(reg);
        if (type == IoTarget::UInt) return src;
        if (type == IoTarget::SInt) return "as_type<int>(" + src + ")";
        return {};
    }
    if (fmt == 4 && type == IoTarget::Float)
        return "float(as_type<half2>(" + src + ")" + lane + ")";
    if (fmt == 5 && type == IoTarget::Float)
        return "(float(as_type<ushort2>(" + src + ")" + lane + ") / 65535.0f)";
    if (fmt == 6 && type == IoTarget::Float)
        return "max(-1.0f, float(as_type<short2>(" + src + ")" + lane + ") / 32767.0f)";
    if (fmt == 7 && type == IoTarget::UInt)
        return "uint(as_type<ushort2>(" + src + ")" + lane + ")";
    if (fmt == 8 && type == IoTarget::SInt)
        return "int(as_type<short2>(" + src + ")" + lane + ")";
    return {};
}

// Keep the terminal group contiguous with a single VM snapshot. The first
// EXP is either MRTZ or, for raster depth, the sole masked color export.
// A secondary null export is legal only on the explicit EXEC=0 path.
bool DepthExports(const IoState& s,std::span<const Instruction> code,
                  const std::vector<bool>& target) {
    const bool raster=IsRasterDepthOnly(s.z_export_format,s.depth_shader_control,s.target_mask);
    const bool depth_only=raster || IsGreaterDepthExport(s.z_export_format,s.depth_shader_control);
    if (depth_only) {
        if (s.spi_color_format!=4 || s.target_mask || s.shader_mask!=15 ||
            std::any_of(s.targets.begin(),s.targets.end(),[](auto t){ return t!=IoTarget::Absent; }))
            return false;
    } else if (!IsLessDepthExport(s.z_export_format,s.depth_shader_control) ||
               s.spi_color_format!=0x44 || s.target_mask!=0x3f || s.shader_mask!=0x3f ||
               s.targets[0]!=IoTarget::Float || s.targets[1]!=IoTarget::Float) return false;
    while (!code.empty() && code.front().format!=Format::Exp) code=code.subspan(1);
    const U last=raster?1u:depth_only?2u:3u;
    if (code.size()!=last+1 && code.size()!=last+4) return false;
    constexpr U exp=62u<<26, vm=1u<<12, done=1u<<11, packed=1u<<10, mrtz=8u<<4;
    const auto matches=[&](U i,U form) {
        return code[i].format==Format::Exp && code[i].lo==(exp|form) &&
               (!i || !target[code[i].pc]);
    };
    const auto end=[&](U i) {
        return code[i].format==Format::Sopp && code[i].opcode==1 && !target[code[i].pc];
    };
    if (raster) {
        if (!matches(0,vm|done|packed|15u) || !end(1)) return false;
        return code.size()==2 || ((s.depth_shader_control&(1u<<6)) && s.null_exports_killed &&
            code[2].lo==0xbefe0480u && matches(3,vm|done|packed) && end(4));
    }
    if (!matches(0,mrtz|vm|1u) || (!depth_only && !matches(1,(1u<<4)|packed|3u)) ||
        !matches(last-1,done|packed|15u) || !end(last)) return false;
    return code.size()==last+1 || ((s.depth_shader_control&(1u<<6)) && s.null_exports_killed &&
        code[last+1].lo==0xbefe0480u && matches(last+2,mrtz|vm|done) && end(last+3));
}

bool Export(const IoState& s, const Instruction& ins, Outputs& out, IoStep& step) {
    const U bits = ins.lo;
    if (ins.words != 2 || ins.opcode || bits >> 26 != 62 || (bits & 0x03ffe000u)) return false;
    const U target = (bits >> 4) & 63;
    const U en = bits & 15;
    const bool packed = bits & 1024, done = bits & 2048, vm = bits & 4096;
    if (target==8 && s.z_export_format) {
        if (!en) return s.null_exports_killed && vm && done;
        out.vm=true;
        const auto source=static_cast<std::uint16_t>(ins.hi&255u);
        step.reads.push_back(source);
        step.code="result.z = "+F(source)+";\n";
        return true;
    }
    if (!en) return (target < 8 || target == 9) && s.null_exports_killed && vm && done;
    if (target >= 8 || (packed && en != 3 && en != 12 && en != 15)) return false;
    out.done |= done;
    out.vm |= vm;
    const U fmt = (s.spi_color_format >> (target*4)) & 15;
    const auto type = s.targets[target];
    const U write = out.mask[target];
    // An unbound secondary MRT must not become a second MSL color field.
    if (!write) return true;
    if (packed != (fmt >= 4 && fmt <= 8) || (fmt == 1 && en != 1) ||
        (fmt == 2 && (en & ~3u)) || (write & ~en)) return false;
    if (out.used & (1u << target)) return false;
    out.used |= 1u << target;
    for (U c=0; c<4; ++c) {
        if (!(write & (1u << c))) continue;
        const U source = (ins.hi >> (8u * (packed ? c/2 : c))) & 255;
        const auto val = ColorValue(fmt,type,c,source);
        if (val.empty()) return false;
        if (std::find(step.reads.begin(),step.reads.end(),source) == step.reads.end())
            step.reads.push_back(static_cast<std::uint16_t>(source));
        step.code += "result.c" + Num(target) + "." + Channels[c] + " = " + val + ";\n";
    }
    return true;
}

// Lab path only. Solve A = P0 + bx * P10 + by * P20 using the screen
// derivatives of the linear barycentric coordinates and of the attributes.
// Put every derivative above divergent guest control flow.
Text GradientPrologue(const Inputs& in) {
    Text src = R"MSL(
const float2 direct_dx = dfdx(direct_aff.yz);
const float2 direct_dy = dfdy(direct_aff.yz);
const float direct_det = fma(direct_dx.x, direct_dy.y, -direct_dx.y * direct_dy.x);
const bool direct_ok = isfinite(direct_det) && abs(direct_det) > 1.0e-30f;
const float direct_inv = direct_ok ? (1.0f / direct_det) : 0.0f;
)MSL";
    if (in.bary == Interp::Perspective) {
        // Clip-space reciprocal W is itself a screen-linear varying. Recover its
        // value at each vertex to convert affine coordinates to perspective.
        src += R"MSL(
const float direct_rx = dfdx(direct_pos.w);
const float direct_ry = dfdy(direct_pos.w);
const float direct_r10 = fma(direct_rx, direct_dy.y, -direct_ry * direct_dx.y) * direct_inv;
const float direct_r20 = fma(direct_ry, direct_dx.x, -direct_rx * direct_dy.x) * direct_inv;
const float direct_r0 = fma(-direct_aff.y, direct_r10, fma(-direct_aff.z, direct_r20, direct_pos.w));
const float3 direct_rw = float3(direct_r0, direct_r0 + direct_r10, direct_r0 + direct_r20);
const float3 direct_bc = (direct_ok && abs(direct_pos.w) > 1.0e-30f)
    ? direct_aff * direct_rw / direct_pos.w : direct_aff;
)MSL";
    } else if (in.bary == Interp::Linear) {
        src += "const float3 direct_bc = direct_aff;\n";
    }
    for (U i=0; i<32; ++i) {
        if (in.slot[i] != Interp::Vertex) continue;
        const auto id = Num(i);
        const auto a = "direct_in.p" + id;
        const auto ax = "direct_ax_" + id, ay = "direct_ay_" + id;
        const auto p0 = "direct_p0_" + id, p10 = "direct_p10_" + id, p20 = "direct_p20_" + id;
        src += "const float4 " + ax + " = dfdx(" + a + ");\n";
        src += "const float4 " + ay + " = dfdy(" + a + ");\n";
        src += "const float4 " + p10 + " = fma(" + ax + ", float4(direct_dy.y), -" +
               ay + " * direct_dx.y) * direct_inv;\n";
        src += "const float4 " + p20 + " = fma(" + ay + ", float4(direct_dx.x), -" +
               ax + " * direct_dy.x) * direct_inv;\n";
        src += "const float4 " + p0 + " = fma(float4(-direct_aff.y), " + p10 +
               ", fma(float4(-direct_aff.z), " + p20 + ", " + a + "));\n";
    }
    return src;
}


// One verified USCALED byte triplet per submitted vertex. The draw guard
// has already checked the entire index range. No helper invocation may
// access an out-of-range primitive, even at a triangle edge.
void TripletInterface(IoPlan& plan) {
    static_assert(triangle::IndexSlot==28 && triangle::VertexSlot==29 && triangle::ParamsSlot==30);
    plan.declarations += R"MSL(
struct DirectTriangle {
    uint stride_words, vertex_count, first, elements, index_size;
    int base_vertex;
};
inline float3 direct_endpoint(uint pid, uint corner, device const uchar* indices,
                              device const uint* source, constant DirectTriangle& cfg) {
    if(pid>=cfg.elements/3u)return float3(0.f);
    uint v=cfg.first+pid*3u+corner;
    if(cfg.index_size) {
        uint raw;
        if(cfg.index_size==2u)raw=reinterpret_cast<device const ushort*>(indices)[v];
        else if(cfg.index_size==4u)raw=reinterpret_cast<device const uint*>(indices)[v];
        else return float3(0.f);
        v=raw+as_type<uint>(cfg.base_vertex);
        if(cfg.base_vertex<0 ? v>raw : v<raw)return float3(0.f);
    }
    if(v>=cfg.vertex_count)return float3(0.f);
    const uint word=source[v*cfg.stride_words];
    return float3(float(word&255u),float((word>>8)&255u),float((word>>16)&255u)*(1.f/255.f));
}
)MSL";
    Append(plan.parameters,"uint direct_pid [[primitive_id]]");
    Append(plan.parameters,"device const uchar* direct_indices [[buffer(28)]]");
    Append(plan.parameters,"device const uint* direct_vertices [[buffer(29)]]");
    Append(plan.parameters,"constant DirectTriangle& direct_triangle [[buffer(30)]]");
    plan.init += R"MSL(
const float3 direct_t0 = direct_endpoint(direct_pid, 0u, direct_indices, direct_vertices, direct_triangle);
const float3 direct_t10 = direct_endpoint(direct_pid, 1u, direct_indices, direct_vertices, direct_triangle) - direct_t0;
const float3 direct_t20 = direct_endpoint(direct_pid, 2u, direct_indices, direct_vertices, direct_triangle) - direct_t0;
)MSL";
}


void Interface(const IoState& state, const Inputs& in, const Outputs& out, IoPlan& plan) {
    if (in.vertex) plan.declarations += "#include <metal_vertex_value>\n";
    Text fields;
    for (U n=0; n<32; ++n) {
        const auto mode = in.slot[n];
        if (mode == Interp::None) continue;
        fields += (mode == Interp::Vertex && in.vertex) ? "    vertex_value<float4> p" : "    float4 p";
        fields += Num(n) + " [[user(locn" + Num(n) + ")";
        if (mode == Interp::Flat) fields += ", flat";
        if (mode == Interp::Linear || (mode == Interp::Vertex && in.gradients))
            fields += ", center_no_perspective";
        if (mode == Interp::Perspective)
            fields += state.samples == 2 ? ", sample_perspective" : ", center_perspective";
        fields += "]];\n";
    }
    if (in.gradients) {
        fields += "    float3 bc [[barycentric_coord, center_no_perspective]];\n";
        plan.approximate = true;
        plan.init = "const float3 direct_aff = direct_in.bc;\n" + GradientPrologue(in) + plan.init;
    } else if (in.bary != Interp::None) {
        fields += in.bary == Interp::Linear ?
            "    float3 bc [[barycentric_coord, center_no_perspective]];\n" :
            "    float3 bc [[barycentric_coord, center_perspective]];\n";
        plan.init = "const float3 direct_bc = direct_in.bc;\n" + plan.init;
    }
    if (!fields.empty()) {
        plan.declarations += "struct DirectInput {\n" + fields + "};\n";
        Append(plan.parameters,"DirectInput direct_in [[stage_in]]");
    }
    if (in.position || (in.gradients && in.bary == Interp::Perspective))
        Append(plan.parameters,"float4 direct_pos [[position]]");
    if (in.front) Append(plan.parameters,"bool direct_front [[front_facing]]");
    if (in.coverage) Append(plan.parameters,"uint direct_coverage [[sample_mask]]");

    if (state.render_target_array_index)
        Append(plan.parameters,"uint direct_layer [[render_target_array_index]]");
    if (state.triplet) TripletInterface(plan);
    plan.output_mask = out.used;
    if (!out.used && !state.z_export_format) return;
    plan.declarations += "struct DirectOutput {\n";
    for (U n=0; n<8; ++n) {
        if (!(out.used & (1u << n))) continue;
        plan.declarations += "    " + TargetType(state.targets[n]) + " c" + Num(n) +
                             " [[color(" + Num(n) + ")]];\n";
    }
    if (state.z_export_format)
        plan.declarations += IsGreaterDepthExport(state.z_export_format,state.depth_shader_control)
            ? "    float z [[depth(greater)]];\n" : "    float z [[depth(less)]];\n";
    plan.declarations += "};\n";
}
} // namespace

std::optional<std::uint8_t> FirstVertexParam(const IoState& state, std::span<const Instruction> code) {
    if (!state.triangles || state.assembly!=TriangleAssembly::List || state.samples!=1 ||
        state.triplet || state.per_vertex || state.experimental_gradients ||
        state.experimental_integer_rounding || state.num_interp>32) return {};
    for (const auto& varying:state.varyings)
        if (varying.mask && varying.slot==triangle::FirstVertexSlot) return {};
    std::optional<std::uint8_t> source;
    for (const auto& ins:code) {
        if (ins.format!=Format::Vintrp || ins.opcode!=2) continue;
        const Vin v(ins);
        if (v.attr>=state.num_interp) return {};
        const auto control=state.input_cntl[v.attr];
        if (control&0x420u) continue; // fill and flat inputs already have their own route
        const U p=control&31u;
        if (state.replay_endpoints ? (v.channel || v.src>2 || state.varyings[p].mask!=15)
                                   : v.src!=2) return {};
        if ((source && p!=*source) || state.varyings[p].slot!=p ||
            !(state.varyings[p].mask&(1u<<v.channel))) return {};
        source=static_cast<std::uint8_t>(p);
    }
    return source;
}

IoPlan PlanIo(const IoState& state, std::span<const Instruction> code, U live_barycentrics) {
    if (code.empty() || code.size() > 65536 || state.num_interp > 32 || !state.SupportedSampleRate() ||
        (!state.z_export_format && (state.depth_shader_control&1u)))
        return Fail("unsupported fragment configuration");
    IoPlan plan;
    Inputs in;
    Outputs out;
    plan.raw_barycentric_mask = state.RawBarycentricMask(live_barycentrics & 0x70u);
    if (live_barycentrics & ~U(plan.raw_barycentric_mask)) return Fail("live raw barycentric input");
    if (state.assembly != TriangleAssembly::List) {
        if (!state.triangles || state.triplet || state.per_vertex || state.experimental_gradients)
            return Fail("unsupported strip or fan inputs");
        for (U n=0; n<state.num_interp; ++n)
            if (state.input_cntl[n] & 0x400u) return Fail("unsupported strip or fan provoking vertex");
    }
    if (state.replay_endpoints && !state.first_vertex_param)
        return Fail("missing endpoint source");
    if (state.first_vertex_param && FirstVertexParam(state,code)!=state.first_vertex_param)
        return Fail("unverified first-vertex copy");
    if (state.triplet && !triangle::CoversMoves(state,code)) return Fail("unverified vertex triplet");
    if (!SystemInputs(state,in,plan)) return Fail("unsupported fragment input registers");
    U at = 0xffffffffu;
    if (!Resolve(state,in,code,at)) return Fail("unavailable interpolation source",at);
    if (state.samples == 2 && (in.link[0].slot >= in.slot.size() ||
        in.slot[in.link[0].slot] != Interp::Perspective)) return Fail("missing sample interpolation");
    U required = 0;
    for (U target=0; target<8; ++target) {
        if (state.targets[target] == IoTarget::Absent) continue;
        const U mask = (state.target_mask >> (target*4)) & 15;
        if (mask & ~(state.shader_mask >> (target*4))) return Fail("uncovered color target mask");
        out.mask[target] = mask;
        if (mask) required |= 1u << target;
    }
    const bool raster=IsRasterDepthOnly(state.z_export_format,state.depth_shader_control,state.target_mask);
    if (!required && !raster && !IsGreaterDepthExport(state.z_export_format,state.depth_shader_control))
        return Fail("no writable color target");

    // A branch must not enter the middle of a fused pair or return to an
    // interpolation that assumes the original native barycentric registers.
    if (code.back().pc >= 65536) return Fail("oversized program");
    std::vector<bool> branch_to(code.back().pc+1);
    U last = 0;
    std::vector<U> interp_pc;
    for (U k=0; k<code.size(); ++k) {
        const auto& ins=code[k];
        if (ins.pc > code.back().pc || (k && ins.pc <= code[k-1].pc)) return Fail("unordered program");
        if (ins.format == Format::Vintrp) { last=k+1; interp_pc.push_back(ins.pc); }
    }
    for (const auto& ins : code) {
        if (ins.format != Format::Sopp || ins.opcode < 2 || ins.opcode > 9) continue;
        const auto target = static_cast<std::int32_t>(ins.pc)+1+
            std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(ins.lo));
        if (target < 0 || static_cast<U>(target) >= branch_to.size()) return Fail("bad branch",ins.pc);
        if (static_cast<U>(target) <= ins.pc) {
            const auto first=std::lower_bound(interp_pc.begin(),interp_pc.end(),static_cast<U>(target));
            if (first != interp_pc.end() && *first <= ins.pc) return Fail("loop crosses interpolation",ins.pc);
        }
        branch_to[static_cast<U>(target)] = true;
    }
    if ((state.z_export_format || raster) && !DepthExports(state,code,branch_to))
        return Fail("unsupported fragment depth exports");
    plan.steps.resize(code.size());
    for (U k=0; k<code.size(); ++k) {
        const auto& ins=code[k];
        auto& step=plan.steps[k];
        if (in.nopen && branch_to[ins.pc]) return Fail("branch enters interpolation",ins.pc);
        if (ins.format == Format::Vintrp) {
            if (!Interpolate(in,ins,k,step)) return Fail("unsafe VINTRP pair",ins.pc);
        } else if (ins.format == Format::Exp) {
            if (in.nopen || !Export(state,ins,out,step)) return Fail("unsupported export",ins.pc);
        } else if (k < last && !SafeBetween(code,in,k,state.allow_deferred_sample_width,step))
            return Fail("interpolation dependency",ins.pc);
    }
    if (in.nopen) return Fail("unterminated interpolation");
    if (!out.vm || !out.done || out.used != required) return Fail("incomplete export coverage");
    Interface(state,in,out,plan);
    return plan;
}

} // namespace armgt::direct
