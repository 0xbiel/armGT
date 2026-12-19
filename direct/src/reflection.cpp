#include <armgt/direct/reflection.hpp>
#include <armgt/direct/vector.hpp>

#include "full_exec.hpp"
#include "lower.hpp"

#include <algorithm>
#include <memory>
#include <utility>

namespace armgt::direct {
namespace {
using namespace lower;
using F = Format;
using A = FlowAction;
using K = ReflectionKernel;

// Track descriptor identity and lane invariance independently from the
// runtime numerical values. Crossing a branch loses unshared provenance.
enum Tag : unsigned char {
    Unknown, Uniform, User, LiteralValue, Parameter, Image, Target, Sampler,
    Group, Lane, Base, Coord, Face, FaceStride, FaceRecord, ArrayBase, ArrayScale, ArraySum, FaceBits, PitchBits, TypeBits, ArrayFaces, ArrayType,
};
struct Fact {
    Tag tag{};
    U value{};
    bool operator==(const Fact&) const = default;
    bool UniformValue() const { return tag != Unknown && tag != Lane && tag != Coord; }
};

struct Facts {
    std::array<Fact,slots> r{};
    Fact Read(U index, U literal = 0) const {
        if (index < 128 || (index >= vgpr && index < slots)) return r[index];
        if (index <= 192) return {LiteralValue, index - 128};
        if (index <= 208) return {LiteralValue, 192u - index};
        if (index == 255) return {LiteralValue,literal};
        return {};
    }
    bool Block(U base, U n, Tag t, U offset) const {
        if (base >= slots || n > slots - base) return false;
        for (U i = 0; i < n; ++i) if (r[base+i] != Fact{t,offset+i}) return false;
        return true;
    }
    void Join(const Facts& other) {
        for (U i = 0; i < slots; ++i) if (r[i] != other.r[i]) r[i] = {};
    }
};

Text CheckPair(U r) { return "((" + Name(r) + "|" + Name(r + 1) + ")!=0u)"; }

class Reflection {
    static constexpr unsigned kVectorCount = 56;
    Program program;
    Facts state;
    std::vector<Operation> ops;
    U written{}, textures{}, filters{}, broadcasts{}, rows{};

    bool Load(const Instruction& i, Operation& op) {
        const U dst = i.lo >> 15 & 127, root = (i.lo >> 9 & 63) * 2;
        const U n = 1u << (i.opcode & 7), off = i.lo & 255;
        const bool absolute = i.lo & 256;
        if (dst + n > 80 || dst % std::min(n,4u)) return false;
        Tag kind{};
        U base{}, index{};
        if (i.opcode == 3 && absolute && !(off & 7) && state.Block(root,2,User,8) && off < K::image_count * 8) {
            kind = Image; base = K::images; index = off;
        } else if (i.opcode == 3 && absolute && !(off & 7) && state.Block(root,2,User,12) && off < 16) {
            kind = Target; base = K::targets; index = off;
        } else if (i.opcode == 2 && absolute && !(off & 3) && state.Block(root,2,User,10) && off < 8) {
            kind = Sampler; base = K::samplers; index = off;
        } else if (i.opcode >= 8 && i.opcode <= 12 && state.Block(root,4,User,0)) {
            base = K::params;
            kind = Parameter;
            if (absolute) index = off;
            else if (off == 255 && i.words == 2) index = i.hi;
            else if (off < 104 && state.r[off].tag == FaceRecord) {
                const U offset = state.r[off].value;
                if ((offset & 3) || offset / 4 > K::params_words - 6 * n) return false;
                for (U j = 0; j < n; ++j) {
                    state.r[dst+j] = {Uniform};
                    op.Write(dst+j, "flat[" + Literal(base+offset/4+j) + "+" + Literal(n) + "*group.z]");
                }
                ++rows;
                return true;
            } else return false;
            if (index > K::params_words - n) return false;
        } else return false;
        for (U j=0; j<n; ++j) {
            op.Write(dst+j, "flat[" + Literal(base+index+j) + "]");
            state.r[dst+j] = {kind,index+j};
        }
        return true;
    }


    static bool ScalarOp(const Instruction& i, Operation& op) {
        const U dst = i.lo >> 16 & 127, x = i.lo & 255, y = i.lo >> 8 & 255;
        if (i.format == F::Sop1 && i.opcode == 52 && dst < 104 && x < 104) {
            const auto a = Name(x);
            op.Write(dst, "(" + a + ">=0x80000000u?0u-" + a + ":" + a + ")");
            op.Write(scc, "(" + a + "!=0u)");
            return true;
        }
        if (i.format == F::Sop2 && i.opcode == 3 && dst == 107 && x == 128 && y < 104) {
            op.Write(dst, "(0u-" + Name(y) + ")");
            op.Write(scc, "(" + Name(y) + "==0x80000000u)");
            return true;
        }
        if (i.format == F::Sop2 && i.opcode == 39 && dst == vcc && x < 104 && y == 255 &&
            i.hi == 13u << 16) {
            op.Write(dst, "(" + Name(x) + "&8191u)");
            op.Write(scc, "((" + Name(x) + "&8191u)!=0u)");
            return true;
        }
        return Scalar(i, op);
    }

    static bool TileArithmetic(const Instruction& i, Operation& op) {
        if (i.format == F::Vop1 && i.opcode == 43 && (i.lo & 511) >= 256) {
            op.masked = true;
            op.Write(vgpr + (i.lo >> 17 & 255), "dvU(1.0f/dvF(" + Name(i.lo & 511) + "))");
            return true;
        }
        if (i.format != F::Vop3 || (i.hi >> 27) || (i.lo >> 8 & 511) != vcc) return false;
        const U dst = vgpr + (i.lo & 255), x = i.hi & 511, y = i.hi >> 9 & 511, c = i.hi >> 18 & 511;
        if (x == 255 || y == 255) return false;
        const auto a = Source(x, 0), b = Source(y, 0);
        if (a.empty() || b.empty()) return false;
        op.masked = true;
        Text mask;
        if (i.opcode == 294 && !c) {
            op.Write(dst, "(" + a + "-" + b + ")");
            mask = a + "<" + b;
        } else if (i.opcode == 374 && c == 128 && dst + 1 < slots) {
            op.Write(dst, "(" + a + "*" + b + ")");
            op.Write(dst + 1, "mulhi(" + a + "," + b + ")");
            mask = "false";
        } else if (i.opcode == 296 && c < 104 && !(c & 1u)) {
            const auto carry = CheckPair(c);
            op.Write(dst, "(" + a + "+" + b + "+uint(" + carry + "))");
            mask = "(" + a + ">~" + b + ")||((" + a + "==~" + b + ")&&" + carry + ")";
        } else return false;
        op.setup = "[[maybe_unused]] const uint pred=0u-uint(" + CheckPair(exec) + "&&(" + mask + "));\n";
        op.Write(vcc, "pred");
        op.Write(vcc + 1, "pred");
        return true;
    }

    bool ScalarStep(const Instruction& i, Operation& op) {
        const U dst = i.lo >> 16 & 127, x = i.lo & 255, y = i.lo >> 8 & 255;
        const auto a = state.Read(x,i.hi), b = state.Read(y,i.hi);
        if (!ScalarOp(i,op)) return false;
        Fact result{};
        const U code = i.opcode;
        const bool same = i.format == F::Sop1 && (code == 3 || code == 4) && x == dst;
        if (same) { op.writes.clear(); return true; }
        if (i.format == F::Sop1 && code == 3) result = a;
        if (i.format == F::Sopk && code == 0) result = {LiteralValue,U(std::int16_t(i.lo))};
        if (i.format == F::Sop1 && code == 11 && a == Fact{LiteralValue,1}) result = {LiteralValue,0x80000000u};
        if (i.format == F::Sop2) {
            if (a.tag == LiteralValue && b.tag == LiteralValue) {
                if (code == 30) result = {LiteralValue,a.value << (b.value & 31)};
                if (code == 36) result = {LiteralValue,((1u << (a.value & 31)) - 1u) << (b.value & 31)};
            }
            if (code == 30 && a.tag == Group && a.value < 2 && b == Fact{LiteralValue,3}) result = {Base,a.value};
            if (code == 2 && a == Fact{Parameter,303} && b == Fact{Group,2}) result = {Face};
            if (code == 38 && a.tag == Face && b.tag == LiteralValue && (b.value == 16 || b.value == 64))
                result = {FaceStride,b.value};
            if (code == 2 && a.tag == FaceStride && b.tag == LiteralValue &&
                ((a.value == 16 && (b.value == 496 || b.value == 592 || b.value == 688)) ||
                 (a.value == 64 && b.value == 784))) result = {FaceRecord,b.value};
            if (code == 39 && a.tag == Target && a.value % 8 == 4) result = {ArrayBase,a.value};
            if (code == 38 && a.tag == ArrayBase && b == Fact{LiteralValue,6}) result = {ArrayScale,a.value};
            if (code == 2 && a.tag == ArrayScale && b == Fact{LiteralValue,5}) result = {ArraySum,a.value};
            if (code == 14 && a == Fact{LiteralValue,8191} && b.tag == ArraySum) result = {FaceBits,b.value};
            if (code == 14 && a.tag == Target && a.value % 8 == 4 && b == Fact{LiteralValue,0xffffe000u}) result = {PitchBits,a.value};
            if (code == 16 && a.tag == FaceBits && b == Fact{PitchBits,a.value}) result = {ArrayFaces,a.value};
            if (code == 14 && a.tag == Target && a.value % 8 == 3 && b == Fact{LiteralValue,0x0fffffffu})
                result = {TypeBits,a.value};
            if (code == 16 && a == Fact{LiteralValue,0xd0000000u} && b.tag == TypeBits) result = {ArrayType,b.value};
        }
        for (auto& w : op.writes) {
            if (w.dst >= vgpr) return false;
            const bool select = i.format == F::Sop2 && (code == 10 || code == 11);
            const bool active = select && code == 11 && x == exec && y == 128;
            const bool scalar = a.UniformValue() && (i.format == F::Sop1 || b.UniformValue());
            state.r[w.dst] = (active || scalar) && (!select || state.r[scc].UniformValue()) ? Fact{Uniform} : Fact{};
            if (w.dst == dst && result.tag) state.r[w.dst] = result;
        }
        return true;
    }


    bool Vector(const Instruction& i, Operation& op) {
        const auto d = DecodeVector(i);
        if (!d) {
            bool consistent = false;
            if (i.format == F::Vop1) consistent = state.Read(i.lo&511u).UniformValue();
            if (i.format == F::Vop3) {
                consistent = state.Read(i.hi&511u).UniformValue() && state.Read(i.hi>>9&511u).UniformValue();
                if (i.opcode == 296) consistent &= state.Read(i.hi>>18&511u).UniformValue();
            }
            if (!TileArithmetic(i,op)) return false;
            for (const auto& w : op.writes) {
                if (w.dst >= vgpr + kVectorCount) return false;
                state.r[w.dst] = consistent ? Fact{Uniform} : Fact{};
            }
            return true;
        }
        const auto a = state.Read(d->src[0],i.hi);
        if (d->form == VectorForm::ReadFirstLane) {
            if (d->dst >= 80 || !a.UniformValue()) return false;
            op.Write(d->dst, Name(d->src[0]));
            state.r[d->dst] = {Uniform};
            ++broadcasts;
            return true;
        }
        if (d->form != VectorForm::Normal || (d->dst != 0xffff &&
            (d->dst < vgpr || d->dst >= vgpr + kVectorCount))) return false;
        bool uniform = d->mask_src == 0xffff || state.Read(d->mask_src).UniformValue();
        std::array<Text,3> expr;
        for (U j = 0; j < d->count; ++j) {
            expr[j] = Source(d->src[j], i.hi);
            if (expr[j].empty() || d->src[j] >= vgpr + kVectorCount) return false;
            uniform &= state.Read(d->src[j],i.hi).UniformValue();
        }
        auto out = EmitVector(i, expr, d->mask_src == 0xffff ? Text{} : CheckPair(d->mask_src),
                              MultiplyAdd::Contract);
        if (out.value.empty() != (d->dst == 0xffff) || out.mask.empty() != (d->mask_dst == 0xffff)) return false;
        Fact result = uniform ? Fact{Uniform} : Fact{};
        if (i.format == F::Vop1 && i.opcode == 1) result = a;
        if (i.format == F::Vop3 && i.opcode == 349 && !(i.lo & 0xf00u) && !(i.hi>>27) &&
            a.tag == Base && state.Read(d->src[1]) == Fact{LiteralValue,0} &&
            state.Read(d->src[2]) == Fact{Lane,a.value}) result = {Coord,a.value};
        if (!out.value.empty()) {
            op.masked = true;
            op.Write(d->dst, std::move(out.value));
            state.r[d->dst] = result;
        }
        if (!out.mask.empty()) {
            const U pair = d->mask_dst;
            if ((pair & 1u) || (pair >= 80 && pair != vcc)) return false;
            op.mask_test = d->dst == 0xffff;
            if (op.mask_test) out.mask = CheckPair(exec) + "&&(" + out.mask + ")";
            op.setup = "[[maybe_unused]] const uint pred=0u-uint(" + out.mask + ");\n";
            op.Write(pair, "pred");
            op.Write(pair+1, "pred");
            state.r[pair] = state.r[pair+1] = uniform ? Fact{Uniform} : Fact{};
            if (d->writes_exec) {
                op.Write(exec, "pred");
                op.Write(exec+1, "pred");
                state.r[exec] = state.r[exec+1] = {};
            }
        }
        return true;
    }


    std::optional<U> SamplerIndex(U r) const {
        if (state.Block(r,4,Sampler,0)) return 0;
        if (state.Block(r,4,Sampler,4)) return 1;
        if (state.Block(r,4,User,4)) return 2;
        if (r + 4 > 80) return {};
        std::array<U,4> words{};
        for (U j=0; j<4; ++j) {
            if (state.r[r+j].tag != LiteralValue) return {};
            words[j] = state.r[r+j].value;
        }
        if (words == K::shadow) return K::sampler_count;
        for (U j=1; j<K::inline_samplers.size(); ++j)
            if (words == K::inline_samplers[j]) return j+2;
        return {};
    }

    bool Sample(const Instruction& i, Operation& op) {
        auto d = DecodeImage(i);
        if (!d || d->tfe != d->comparison || d->lwe != d->comparison || d->unorm || d->r128 || d->auxiliary_bit) return false;
        const auto word = state.r[d->srsrc];
        if (word.tag != Image || (word.value & 7) || !state.Block(d->srsrc,8,Image,word.value)) return false;
        const U t = word.value/8;
        const auto kind = K::Kind(t);
        const auto img = "img" + std::to_string(t);
        const auto sampler = d->needs_sampler ? SamplerIndex(d->ssamp) : std::optional<U>{0};
        if (!sampler) return false;
        const bool cmp = *sampler == K::sampler_count;
        if (d->comparison != cmp || (cmp && (t != 2 && t != 3))) return false;
        const bool info = d->opcode == 14;
        if (d->opcode != 0 && !info && d->opcode != 39 && d->opcode != 36 && d->opcode != 47) return false;
        std::array<Text,4> coords;
        for (U j=0; j<4 && d->vaddr+j<kVectorCount; ++j) {
            coords[j] = Name(vgpr+d->vaddr+j);
            if (t < 2 && !info && j < 2) coords[j] = "as_type<uint>(dvF(" + coords[j] + ")-1.0f)";
        }
        if (t==10 && d->opcode==0 && !coords[2].empty())
            coords[2]="(img10.get_array_size()==1u?0u:"+coords[2]+")";
        op.masked = true;
        if (cmp) {
            if (d->opcode != 47 || d->dmask != 1 || d->vaddr+2 >= kVectorCount || d->vdata+1 >= kVectorCount) return false;
            op.setup = "const uint2 shadow=compareShadow(" + img + ",float2(dvF(" + coords[1] + "),dvF(" +
                coords[2] + ")),dvF(" + coords[0] + "),flat+" + Literal(K::ShadowMask(t)) + ");\n";
            op.Write(vgpr+d->vdata,"shadow.x");
            op.Write(vgpr+d->vdata+1,"shadow.y");
            state.r[vgpr+d->vdata] = {};
            state.r[vgpr+d->vdata+1] = {};
        } else {
            const ImageBinding binding{img,"smp" + std::to_string(*sampler),kind,K::Scalar(t)};
            const auto result = EmitImage(*d,binding,coords);
            if (!result || result->is_uint != (info || K::Scalar(t)==ImageScalar::UInt) || result->zero_status || result->sparse_status ||
                d->vdata + result->result_count > kVectorCount) return false;
            const bool uniform = info && state.Read(vgpr+d->vaddr).UniformValue();
            op.setup = "const uint4 color=as_type<uint4>(" + result->expression + ");\n";
            for (U j=0; j<result->result_count; ++j) {
                op.Write(vgpr+d->vdata+j, "color[" + Literal(result->lanes[j]) + "]");
                state.r[vgpr+d->vdata+j] = uniform ? Fact{Uniform} : Fact{};
            }
        }
        if (d->needs_sampler) filters |= 1u<<*sampler;
        textures |= 1u<<t;
        return true;
    }

    bool Store(const Instruction& i, Operation& op) {
        const U d = (i.hi>>16 & 31)*4, v = i.hi>>8 & 255, addr = i.hi & 255;
        const U target = state.r[d].value;
        if ((target != 0 && target != 8) || (i.hi>>21) ||
            i.lo != (target ? 0xf0204100u : 0xf0204f00u) || !state.Block(d,3,Target,target) ||
            state.r[d+3] != Fact{ArrayType,target+3} || state.r[d+4] != Fact{ArrayFaces,target+4} ||
            !state.Block(d+5,3,Target,target+5) || !state.Block(vgpr+addr,2,Coord,0) ||
            addr+2 >= kVectorCount || state.r[vgpr+addr+2].tag != Face ||
            v+(target ? 1u : 4u) > kVectorCount || (written & (1u<<(target/8)))) return false;
        const auto c = Name(vgpr+v);
        const auto value = target ? "float4(dvF(" + c + "))" :
            "as_type<float4>(uint4(" + c + "," + Name(vgpr+v+1) + "," + Name(vgpr+v+2) + "," + Name(vgpr+v+3) + "))";
        op.masked = true;
        op.effect = "dst" + std::to_string(target/8) + ".write(" + value + ",group.xy*8u+lane.xy,group.z);\n";
        written |= 1u<<(target/8);
        return true;
    }


    bool Step(const Instruction& i, Operation& op) {
        switch (i.format) {
        case F::Smrd: return Load(i, op);
        case F::Mimg: return i.opcode == 8 ? Store(i, op) : Sample(i, op);
        case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: return Vector(i, op);
        case F::Sop1: case F::Sop2: case F::Sopc: case F::Sopp: case F::Sopk: return ScalarStep(i, op);
        default: return false;
        }
    }

    bool Lower() {
        for (U i=0; i<14; ++i) state.r[i] = {User,i};
        for (U i=0; i<3; ++i) state.r[14+i] = {Group,i};
        for (U i=0; i<2; ++i) state.r[vgpr+i] = {Lane,i};
        state.r[exec] = state.r[exec+1] = {Uniform};
        const auto n = program.instructions.size();
        std::vector<std::unique_ptr<Facts>> joins(n);
        ops.resize(n);
        bool fall = true;
        for (U pc=0; pc<n; ++pc) {
            const auto& i = program.instructions[pc];
            const auto& c = program.control[pc];
            if (joins[pc]) {
                if (fall) state.Join(*joins[pc]);
                else state = *joins[pc];
                joins[pc].reset();
            } else if (!fall) return false;
            if (c.loop || c.target <= pc) return false;
            if (c.action == A::Execute) {
                if (!Step(i,ops[pc])) return false;
            } else if (c.action == A::End) {
                if (pc+1 != n || i.lo != 0xbf810000u) return false;
                break;
            } else if (c.action != A::SkipIf && c.action != A::Else && c.action != A::Pass) return false;
            fall = c.action != A::Else && !(i.format == F::Sopp && i.opcode == 2);
            if (!fall || c.target != pc+1) {
                if (c.target >= n) return false;
                if (joins[c.target]) joins[c.target]->Join(state);
                else joins[c.target] = std::make_unique<Facts>(state);
            }
        }
        return written == 3 && broadcasts == 2 && rows == 4 &&
            textures == (1u<<K::image_count)-1 && filters == (1u<<(K::sampler_count+1))-1;
    }

    Text SourceText(const Analysis& analysis) const {
        Text source = "#include <metal_stdlib>\nusing namespace metal;\n";
        source += VectorHelpers();
        source += ImageHelpers();
        source += R"MSL(
// The compute binder exposes normalized depth via a color view. Apply
// less-equal at each texel BEFORE the bilinear mix, including white borders.
inline uint2 compareShadow(texture2d<float> t, float2 uv, float depth,
                           const device uint* pages) {
    uint columns = pages[0];
    if (!all(isfinite(uv))) return uint2(0u,1u);
    uv = clamp(uv, -1.0f, 2.0f);
    float2 texel = uv * float2(t.get_width(),t.get_height()) - 0.5f;
    int2 origin = int2(floor(texel));
    float2 f = fract(texel);
    float4 test;
    for (uint n=0u; n<4u; ++n) {
        uint2 pos=uint2(origin + int2(n & 1u,n >> 1));
        bool border = any(pos >= uint2(t.get_width(),t.get_height()));
        if (!border && columns) {
            uint page = (pos.y>>7)*columns + (pos.x>>8);
            if ((pages[1+(page>>5)] & (1u<<(page&31)))==0u) return uint2(0u,1u);
        }
        float sample = border ? 1.0f : t.read(pos).r;
        test[n] = float(depth <= sample);
    }
    return uint2(dvU(mix(mix(test.x,test.y,f.x),mix(test.z,test.w,f.x),f.y)),0u);
}
kernel void armgt_direct_reflection(
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lane [[thread_position_in_threadgroup]],
    const device uint* flat [[buffer(0)]],
    texture2d_array<float,access::write> dst0 [[texture(0)]],
    texture2d_array<float,access::write> dst1 [[texture(1)]])MSL";
        for (U i=0; i<K::image_count; ++i)
            source += ",\n    " + TextureType({"","",K::Kind(i),K::Scalar(i)}) + " img" + std::to_string(i) +
                " [[texture(" + std::to_string(i+2) + ")]]";
        for (U i=0; i<K::sampler_count; ++i)
            source += ",\n    sampler smp" + std::to_string(i) + " [[sampler(" + std::to_string(i) + ")]]";
        source += "){\nif(any(group>=uint3(dst0.get_width()/8u,dst0.get_height()/8u,6u)))return;\n";
        for (U r=0; r<slots; ++r) {
            if (!analysis.registers[r]) continue;
            const auto name = Name(r);
            if (name.empty()) return {};
            Text value = r == scc ? "false" : "0u";
            if (analysis.pc.front().needed[r]) {
                if (r < 14) value = "flat[" + Literal(r) + "]";
                else if (r < 17) value = Text("group.") + "xyz"[r-14];
                else if (r == exec || r == exec+1) value = "0xffffffffu";
                else if (r == vgpr || r == vgpr+1) value = Text("lane.") + "xy"[r-vgpr];
            }
            source += (r == scc ? "bool " : "uint ") + name + "=" + value + ";\n";
        }
        return source + Emit(program,ops,analysis,false) + "}\n";
    }
public:
    std::optional<K> Run(std::span<const U> code) {
        if (code.size() != K::code_words || !(program = AnalyzeFlow(code)) || !Lower()) return {};
        RefineExec(program,ops,kVectorCount);
        auto source = SourceText(Analyze(program,ops));
        if (source.empty() || source.size() > (192u<<10)) return {};
        return K{std::move(source)};
    }
};
} // namespace

std::optional<ReflectionKernel> CompileReflection(std::span<const std::uint32_t> code) {
    return Reflection{}.Run(code);
}
} // namespace armgt::direct
