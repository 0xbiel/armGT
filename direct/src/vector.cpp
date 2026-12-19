#include <armgt/direct/vector.hpp>
#include "vector_order.hpp"

#include <utility>

namespace armgt::direct {
namespace {

// Sea Islands ISA, chapters 6, 12 and 13. Use the VOP3 numbering for all
// encodings. The two literal-K operations occupy holes in this numbering.
using U = std::uint16_t;
using Text = std::string;
constexpr U kVcc = 106, kM0 = 124, kLiteral = 255, kVgpr = 256;
enum Op : U {
    CndMask = 256, ReadLane, WriteLane, Add, Sub, SubRev,
    Mul = 264, Mul24 = 267,
    Min = 271, Max, MinI, MaxI, MinU, MaxU,
    Lshr = 277, LshrRev, Ashr, AshrRev, Lshl, LshlRev, And, Or, Xor,
    Mac = 287, MadMK, MadAK, Bcnt, MbcntLo, MbcntHi, AddI, SubI, SubRevI,
    AddC = 296, Ldexp = 299, PackRtz = 303, PackU16,
    Mad = 321, MadU24 = 323, CubeId = 324, CubeS, CubeT, CubeMa, Bfe, BfeI, Bfi, Fma,
    Min3 = 337, Min3U = 339, Max3 = 340, Max3U = 342, Med3 = 343, Med3I, Sad = 349,
    PackByte, MulLoU = 361, MulHiU, MulLoI,
    Mov = 385, ReadFirstLane, F32I32 = 389, F32U32, U32F32, I32F32,
    F16F32 = 394, F32F16, Offset4 = 398,
    Byte0 = 401, Byte1, Byte2, Byte3,
    Fract = 416, Trunc, Ceil, Rndne, Floor, Exp, Log = 423, Rcp = 426, Rsq = 430,
    Sqrt = 435, Sin = 437, Cos, Not, Reverse, FirstHigh, FirstLow, MovRelS = 451,
};

constexpr U Opcode(const Instruction& ins) {
    return U(ins.opcode + (ins.format == Format::Vop1 ? 384u :
                           ins.format == Format::Vop2 ? 256u : 0u));
}

constexpr bool Pair(U s) {
    return (s < 104 && !(s & 1)) || s == kVcc;
}

constexpr bool Source(U s, bool literal) {
    return s < 104 || s == 106 || s == 107 || s == kM0 || (s >= 126 && s <= 208) ||
           (s >= 240 && s <= 247) || (s >= 251 && s <= 253) ||
           (s == kLiteral && literal) || (s >= kVgpr && s < 512);
}

constexpr bool LaneSelector(U s) {
    return s < 104 || s == kM0 || (s >= 128 && s <= 208);
}

constexpr bool FloatCompare(U op) { return op < 32; }
constexpr bool ClassCompare(U op) { return op == 136 || op == 152; }
constexpr bool IntCompare(U op) {
    return ((op & 0xe0u) == 0x80 || (op & 0xe0u) == 0xc0) && (op & 15u) < 8;
}

struct Modifiers {
    U absolute{}, neg{}, scale{};
    bool clamp{};
};

constexpr Modifiers Mods(const Instruction& ins) {
    if (ins.format != Format::Vop3) return {};
    return {U((ins.lo >> 8) & 7), U(ins.hi >> 29), U((ins.hi >> 27) & 3),
            bool(ins.lo & 0x800u)};
}

// Only allow modifier bits with a defined operand. In particular, MAC's
// accumulator is implicit and CNDMASK's third source is a scalar predicate.
constexpr bool ValidMods(U op, Modifiers m) {
    if (!m.absolute && !m.neg && !m.scale && !m.clamp) return true;
    unsigned allowed = 0;
    bool output = false;
    if (FloatCompare(op) || op == CndMask || op == PackRtz) {
        allowed = 3;
    } else {
        switch (op) {
        case Mov: case I32F32: case U32F32: case F16F32: case PackByte:
            allowed = 1;
            break;
        case Fract: case Trunc: case Ceil: case Rndne: case Floor:
        case Exp: case Log: case Rcp: case Rsq: case Sqrt: case Sin: case Cos: case Ldexp:
            allowed = 1;
            output = true;
            break;
        case F32I32: case F32U32: case F32F16: case Offset4:
        case Byte0: case Byte1: case Byte2: case Byte3:
            output = true;
            break;
        case Add: case Sub: case SubRev: case Mul: case Min: case Max: case Mac:
            allowed = 3;
            output = true;
            break;
        case Mad: case Fma: case CubeId: case CubeS: case CubeT: case CubeMa:
        case Min3: case Max3: case Med3:
            allowed = 7;
            output = true;
            break;
        default: return false;
        }
    }
    return !((m.absolute | m.neg) & ~allowed) && (output || (!m.scale && !m.clamp));
}

Text SignBits(const Text& bits, unsigned slot, Modifiers m) {
    const auto flag = 1u << slot;
    if (m.absolute & flag) {
        return "(" + bits + ((m.neg & flag) ? "|0x80000000u)" : "&0x7fffffffu)");
    }
    if (m.neg & flag) return "(" + bits + "^0x80000000u)";
    return bits;
}

Text SignedFloat(const Text& bits, unsigned slot, Modifiers m) {
    Text result = "dvF(" + bits + ")";
    if (m.absolute & (1u << slot)) result = "fabs(" + result + ")";
    if (m.neg & (1u << slot)) result = "(-" + result + ")";
    return result;
}

Text Output(Text result, Modifiers m) {
    constexpr const char* scales[] = {"", "*2.0f", "*4.0f", "*0.5f"};
    if (m.scale) result = "(" + result + ")" + scales[m.scale];
    if (m.clamp) result = "dvSat(" + result + ")";
    return "dvU(" + result + ")";
}

Text Compare(U op, const Text& a, const Text& b) {
    const auto pred = op & 15;
    // The upper eight floating predicates are complements in reverse
    // order. Keep the negation on the comparison for unordered inputs.
    if (pred >= 8) return "(!" + Compare(U(15 - pred), a, b) + ")";
    if (pred == 0) return "(false)";
    if (pred == 7) return FloatCompare(op) ? "(!isnan(" + a + ")&&!isnan(" + b + "))" : "(true)";
    if (pred == 5 && FloatCompare(op)) return "(dvLg(" + a + "," + b + "))";
    constexpr const char* signs[] = {"", "<", "==", "<=", ">", "!=", ">="};
    return "(" + a + signs[pred] + b + ")";
}

} // namespace

std::optional<VectorOp> DecodeVector(const Instruction& ins) {
    const U op = Opcode(ins);
    const bool wide = ins.format == Format::Vop3;
    const bool lane = op == ReadLane || op == WriteLane;
    const bool immediate = op == MadMK || op == MadAK;
    switch (ins.format) {
    case Format::Vop1:
        if (ins.opcode > 70) return std::nullopt;
        break;
    case Format::Vop2:
        if (ins.opcode > 49) return std::nullopt;
        break;
    case Format::Vopc:
        if (ins.opcode > 255) return std::nullopt;
        break;
    case Format::Vop3:
        if (ins.opcode > 454 || immediate || (ins.lo & 0x1f000u)) return std::nullopt;
        break;
    default: return std::nullopt;
    }
    const U dst = wide ? U(ins.lo & 255) : U((ins.lo >> 17) & 255);
    const auto bits = wide ? ins.hi : ins.lo;
    const U a = U(bits & 511);
    const U b = wide ? U((bits >> 9) & 511) :
                        U(((bits >> 9) & 255) + (lane ? 0 : kVgpr));
    const U c = wide ? U((bits >> 18) & 511) : 0;
    if (ins.words != 1 + (wide || immediate || a == kLiteral) ||
        !Source(a, !wide) || !ValidMods(op, Mods(ins))) return std::nullopt;
    VectorOp out;
    out.src[0] = a;
    if (op < 256) {
        if ((!FloatCompare(op) && !IntCompare(op) && !ClassCompare(op)) || !Source(b, false)) return std::nullopt;
        out.mask_dst = wide ? dst : kVcc;
        if (!Pair(out.mask_dst)) return std::nullopt;
        out.writes_exec = (op & 16) != 0;
        out.src[1] = b;
        out.count = 2;
        return out;
    }
    out.dst = U(dst + kVgpr);
    out.count = 1;
    if (op >= 384) {
        switch (op) {
        case Mov: case F32I32: case F32U32: case U32F32: case I32F32: case F16F32: case F32F16:
        case Offset4: case Byte0: case Byte1: case Byte2: case Byte3:
        case Fract: case Trunc: case Ceil: case Rndne: case Floor:
        case Exp: case Log: case Rcp: case Rsq: case Sqrt: case Sin: case Cos:
        case Not: case Reverse: case FirstHigh: case FirstLow:
            break;
        case ReadFirstLane:
            if (a < kVgpr || (dst >= 104 && dst != kVcc && dst != kVcc + 1)) return std::nullopt;
            out.form = VectorForm::ReadFirstLane;
            out.dst = dst;
            break;
        case MovRelS:
            if (a < kVgpr) return std::nullopt;
            out.form = VectorForm::RelativeSource;
            out.src[1] = kM0;
            out.count = 2;
            break;
        default: return std::nullopt;
        }
        return out;
    }
    if (!Source(b, false)) return std::nullopt;
    out.src[1] = b;
    out.count = 2;
    switch (op) {
    case CndMask:
        out.mask_src = wide ? c : kVcc;
        if (!Pair(out.mask_src)) return std::nullopt;
        break;
    case ReadLane:
        if (a < kVgpr || dst >= 104 || !LaneSelector(b)) return std::nullopt;
        out.form = VectorForm::ReadLane;
        out.dst = dst;
        break;
    case WriteLane:
        if (a >= kVgpr || !LaneSelector(b)) return std::nullopt;
        out.form = VectorForm::WriteLane;
        out.src[2] = out.dst;
        out.count = 3;
        break;
    case Mac:
        out.src[2] = out.dst;
        out.count = 3;
        break;
    case MadMK: case MadAK:
        if (a < 128) return std::nullopt;
        out.src[2] = kLiteral;
        out.count = 3;
        break;
    case MbcntLo: case MbcntHi:
        out.form = op == MbcntLo ? VectorForm::MaskCountLow : VectorForm::MaskCountHigh;
        break;
    case AddC:
        out.mask_src = kVcc;
        [[fallthrough]];
    case AddI: case SubI: case SubRevI:
        if (wide) return std::nullopt; // VOP3b uses a different scalar-destination field.
        out.mask_dst = kVcc;
        break;
    case Add: case Sub: case SubRev: case Mul: case Mul24:
    case Min: case Max: case MinI: case MaxI: case MinU: case MaxU:
    case Lshr: case LshrRev: case Ashr: case AshrRev: case Lshl: case LshlRev:
    case And: case Or: case Xor: case Bcnt: case Ldexp: case PackRtz: case PackU16:
    case MulLoU: case MulHiU: case MulLoI:
        break;
    case Mad: case CubeId: case CubeS: case CubeT: case CubeMa: case Bfe: case BfeI:
    case Bfi: case Fma: case MadU24: case Min3: case Min3U: case Max3: case Max3U: case Med3: case Med3I: case Sad: case PackByte:
        if (!Source(c, false)) return std::nullopt;
        out.src[2] = c;
        out.count = 3;
        break;
    default: return std::nullopt;
    }
    return out;
}

VectorExpr EmitVector(const Instruction& ins, const std::array<Text, 3>& src, const Text& mask) {
    return EmitVector(ins, src, mask, MultiplyAdd::Separate);
}

VectorExpr EmitVector(const Instruction& ins, const std::array<Text, 3>& src,
                      const Text& mask, MultiplyAdd multiply_add) {
    const auto decoded = DecodeVector(ins);
    if (!decoded || decoded->form != VectorForm::Normal) return {};
    for (unsigned i = 0; i < decoded->count; ++i) {
        if (src[i].empty()) return {};
    }
    const auto op = Opcode(ins);
    const auto mods = Mods(ins);
    // Keep common register names and literals short. Protect precedence
    // when an input is itself a compound expression.
    const auto atom = [](const Text& s) {
        return s.find_first_of("+-*/%&|^><=?:,") == Text::npos ? s : "(" + s + ")";
    };
    const auto a = atom(src[0]);
    const auto b = atom(src[1]);
    const auto c = atom(src[2]);
    const auto raw = [](Text value) -> VectorExpr { return {std::move(value), {}}; };
    const auto fp = [&](Text value) { return raw(Output(std::move(value), mods)); };
    if (op < 256) {
        if (FloatCompare(op))
            return {{}, Compare(op, SignedFloat(a, 0, mods), SignedFloat(b, 1, mods))};
        if (ClassCompare(op)) return {{}, "dvClass(" + a + "," + b + ")"};
        if (op & 64) return {{}, Compare(op, a, b)};
        return {{}, Compare(op, "dvI(" + a + ")", "dvI(" + b + ")")};
    }

    switch (op) {
    case Mov: return raw(SignBits(a, 0, mods));
    case CndMask:
        if (mask.empty()) return {};
        return raw("((" + mask + ")?" + SignBits(b, 1, mods) + ":" + SignBits(a, 0, mods) + ")");
    case Min: case Max: case Min3: case Max3: case Med3: {
        const char* function = op == Min ? "dvMin" : op == Max ? "dvMax" :
                               op == Min3 ? "dvMin3" : op == Max3 ? "dvMax3" : "dvMed3";
        using detail::OrderForm;
        const auto form = detail::OrderFor(ins, *decoded);
        switch (form) {
        case OrderForm::MinNormal: function = "dvMinNormal"; break;
        case OrderForm::MaxNormal: function = "dvMaxNormal"; break;
        case OrderForm::MaxZero: function = "dvMaxZero"; break;
        case OrderForm::MedZero: function = "dvMedZero"; break;
        case OrderForm::MedBound: function = "dvMedBound"; break;
        default: break;
        }
        auto expression = Text(function) + "(";
        if (form != OrderForm::MaxZero) expression += SignBits(a, 0, mods) + ",";
        expression += SignBits(b, 1, mods);
        if (form == OrderForm::General && op != Min && op != Max)
            expression += "," + SignBits(c, 2, mods);
        expression += ")";
        if (mods.scale || mods.clamp) return fp("dvF(" + expression + ")");
        return raw(std::move(expression));
    }
    case AddC:
        if (mask.empty()) return {};
        return {"(" + a + "+" + b + "+uint(" + mask + "))",
                "(" + a + ">~" + b + "||((" + mask + ")&&" + a + "==~" + b + "))"};
    case AddI: return {"(" + a + "+" + b + ")", "(" + a + ">~" + b + ")"};
    case MulHiU: return raw("dvMulHi(" + a + "," + b + ")");
    case MulLoU: case MulLoI: return raw("(" + a + "*" + b + ")");
    case Mul24: return raw("((" + a + "&0xffffffu)*(" + b + "&0xffffffu))");
    case MadU24: return raw("((" + a + "&0xffffffu)*(" + b + "&0xffffffu)+" + c + ")");
    case Max3U: return raw("max(max(" + a + "," + b + ")," + c + ")");
    case SubI: return {"(" + a + "-" + b + ")", "(" + a + "<" + b + ")"};
    case SubRevI: return {"(" + b + "-" + a + ")", "(" + b + "<" + a + ")"};
    case PackU16: return raw("(min(" + a + ",65535u)|(min(" + b + ",65535u)<<16u))");
    case FirstHigh: return raw("(" + a + "!=0u?clz(" + a + "):0xffffffffu)");
    case Min3U: return raw("min(min(" + a + "," + b + ")," + c + ")");
    case Med3I:
        // Select the middle signed dword without overflowing at INT_MIN or INT_MAX.
        return raw("as_type<uint>(max(min(dvI(" + a + "),dvI(" + b + ")),min(max(dvI(" +
                   a + "),dvI(" + b + ")),dvI(" + c + "))))");
    case MinI: case MaxI:
        return raw(Text("as_type<uint>(") + (op == MinI ? "min" : "max") +
                   "(dvI(" + a + "),dvI(" + b + ")))");
    case MinU: case MaxU: return raw(Text(op == MinU ? "min(" : "max(") + a + "," + b + ")");
    case Lshr: return raw("(" + a + ">>(" + b + "&31u))");
    case LshrRev: return raw("(" + b + ">>(" + a + "&31u))");
    case Lshl: return raw("(" + a + "<<(" + b + "&31u))");
    case LshlRev: return raw("(" + b + "<<(" + a + "&31u))");
    case Ashr: return raw("as_type<uint>(dvI(" + a + ")>>(" + b + "&31u))");
    case AshrRev: return raw("as_type<uint>(dvI(" + b + ")>>(" + a + "&31u))");
    case And: return raw("(" + a + "&" + b + ")");
    case Or: return raw("(" + a + "|" + b + ")");
    case Xor: return raw("(" + a + "^" + b + ")");
    case Not: return raw("(~" + a + ")");
    case Reverse: return raw("reverse_bits(" + a + ")");
    case FirstLow: return raw("(" + a + "!=0u?ctz(" + a + "):0xffffffffu)");
    case BfeI: return raw("dvBfeI(" + a + "," + b + "," + c + ")");
    case Bcnt: return raw("(popcount(" + a + ")+" + b + ")");
    case Bfe: return raw("((" + a + ">>(" + b + "&31u))&((1u<<(" + c + "&31u))-1u))");
    case Bfi: return raw("((" + a + "&" + b + ")|(~" + a + "&" + c + "))");
    case Sad: return raw("(max(" + a + "," + b + ")-min(" + a + "," + b + ")+" + c + ")");
    case F32I32: return fp("float(dvI(" + a + "))");
    case F32U32: return fp("float(" + a + ")");
    case F32F16: return fp("float(as_type<half>(ushort(" + a + ")))");
    case Offset4: return fp("float(int((" + a + "&15u)^8u)-8)*0.0625f");
    case Byte0: case Byte1: case Byte2: case Byte3:
        return fp("float((" + a + ">>" + std::to_string((op - Byte0) * 8) + "u)&255u)");
    case PackRtz:
        return raw("(dvHalf(" + SignBits(a, 0, mods) + ")|(dvHalf(" +
                   SignBits(b, 1, mods) + ")<<16u))");
    default: break;
    }

    const Text x = SignedFloat(a, 0, mods);
    switch (op) {
    case F16F32: return raw("uint(as_type<ushort>(half(" + x + ")))");
    case PackByte: return raw("dvPackByte(" + x + "," + b + "," + c + ")");
    case U32F32: return raw("dvUint(" + x + ")");
    case I32F32: return raw("dvInt(" + x + ")");
    case Fract: return fp("dvFract(" + x + ")");
    case Trunc: return fp("trunc(" + x + ")");
    case Ceil: return fp("ceil(" + x + ")");
    case Rndne: return fp("rint(" + x + ")");
    case Floor: return fp("floor(" + x + ")");
    case Exp: return fp("exp2(" + x + ")");
    case Log: return fp("log2(" + x + ")");
    case Rcp: return fp("1.0f/" + x);
    case Rsq: return fp("rsqrt(" + x + ")");
    case Sqrt: return fp("sqrt(" + x + ")");
    case Sin: return fp("dvSin(" + x + ")");
    case Cos: return fp("dvCos(" + x + ")");
    case Ldexp: return fp("ldexp(" + x + ",dvI(" + b + "))");
    default: break;
    }

    const Text y = SignedFloat(b, 1, mods);
    switch (op) {
    case Add: return fp(x + "+" + y);
    case Sub: return fp(x + "-" + y);
    case SubRev: return fp(y + "-" + x);
    case Mul: return fp(x + "*" + y);
    default: break;
    }

    const Text z = SignedFloat(c, 2, mods);
    const char* mad = multiply_add == MultiplyAdd::Contract ? "fma(" : "dvMad(";
    switch (op) {
    case Mac: case MadAK: case Mad:
        return fp(mad + x + "," + y + "," + z + ")");
    case MadMK: return fp(mad + x + "," + z + "," + y + ")");
    case Fma: return fp("fma(" + x + "," + y + "," + z + ")");
    case CubeId: case CubeS: case CubeT: case CubeMa:
        return fp("dvCube(" + x + "," + y + "," + z + ")." + "xyzw"[op - CubeId]);
    default: return {};
    }
}

std::string VectorHelpers() {
    // Requires raw uint sources, round-to-nearest arithmetic and DX10
    // clamping. The explicit pack rounds toward zero, even on overflow.
    return R"MSL(
inline float dvF(uint x){return as_type<float>(x);}
inline uint dvU(float x){return as_type<uint>(x);}
inline int dvI(uint x){return as_type<int>(x);}
inline bool dvLg(float x,float y){return x<y || x>y;}
inline float dvSat(float x){return fmin(fmax(x,0.0f),1.0f);}
inline float dvFract(float x){return x-floor(x);}
inline float dvMad(float x,float y,float z){
#pragma clang fp contract(off)
    return x*y+z;
}
inline uint dvInt(float x){
    if(isnan(x)) return 0u;
    if(x>=2147483648.0f) return 0x7fffffffu;
    if(x<=-2147483648.0f) return 0x80000000u;
    return as_type<uint>(int(x));
}
inline uint dvUint(float x){
    if(!(x>0.0f)) return 0u;
    if(x>=4294967296.0f) return 0xffffffffu;
    return uint(x);
}
inline uint dvPackByte(float x,uint lane,uint previous){
    uint shift=(lane&3u)*8u;
    return (previous&~(255u<<shift))|(min(255u,dvUint(rint(x)))<<shift);
}
inline uint dvMulHi(uint x,uint y){
    uint a=x&65535u,b=x>>16u,c=y&65535u,d=y>>16u;
    uint carry=b*c+((a*c)>>16u);
    return b*d+(carry>>16u)+(((carry&65535u)+a*d)>>16u);
}
inline bool dvClass(uint x,uint classes){
    uint m=x&0x7fffffffu;
    uint k=m==0u?0u:m<0x800000u?1u:m<0x7f800000u?2u:3u;
    k=m>0x7f800000u?((m>>22u)&1u):((x>>31u)!=0u?5u-k:6u+k);
    return (classes&(1u<<k))!=0u;
}
inline uint dvBfeI(uint x,uint o,uint w){
    o&=31u;
    w&=31u;
    if(w==0u) return 0u;
    if(o+w>=32u) return as_type<uint>(dvI(x)>>o);
    return as_type<uint>(dvI(x<<(32u-o-w))>>(32u-w));
}
inline uint dvHalf(uint x){
    uint s=(x>>16u)&0x8000u,m=x&0x7fffffffu;
    if(m>=0x7f800000u) return s|0x7c00u|(m>0x7f800000u?0x200u|((m>>13u)&1023u):0u);
    if(m>=0x47800000u) return s|0x7bffu;
    if(m>=0x38800000u) return s|((m-0x38000000u)>>13u);
    if(m<0x33800000u) return s;
    return s|(((m&0x7fffffu)|0x800000u)>>(126u-(m>>23u)));
}
inline float dvSin(float x){return fabs(x)>256.0f?0.0f:sin((x-rint(x))*6.283185307179586f);}
inline float dvCos(float x){return fabs(x)>256.0f?1.0f:cos((x-rint(x))*6.283185307179586f);}
// Sea Islands non-IEEE min/max compare full subnormals. Use a signed
// integer rank, with both zeros at rank 0. Select the original operand
// so that a tie keeps src1 for MIN and src0 for MAX.
inline int dvRank(uint x){return dvI(dvI(x)<0 ? 0x80000000u-x : x);}
inline bool dvNanBits(uint x){return (x&0x7fffffffu)>0x7f800000u;}
inline int dvLowRank(uint x){return dvNanBits(x) ? 0x7fffffff : dvRank(x);}
inline int dvHighRank(uint x){return dvNanBits(x) ? (-2147483647-1) : dvRank(x);}
inline uint dvMin(uint a,uint b){return dvLowRank(a)<dvLowRank(b)?a:b;}
inline uint dvMax(uint a,uint b){
    return !dvNanBits(a) && dvRank(a)>=dvHighRank(b)?a:b;
}
inline uint dvMin3(uint a,uint b,uint c){
    int x=dvLowRank(a),y=dvLowRank(b),z=dvLowRank(c);
    return (x<y && x<z)?a:(y<z?b:c);
}
inline uint dvMax3(uint a,uint b,uint c){
    int x=dvHighRank(a),y=dvHighRank(b),z=dvHighRank(c);
    return (x>=y && x>=z && !dvNanBits(a))?a:(y>=z && !dvNanBits(b)?b:c);
}
inline uint dvMed3(uint a,uint b,uint c){
    if(dvNanBits(a)||dvNanBits(b)||dvNanBits(c))return dvMin3(a,b,c);
    int x=dvRank(a),y=dvRank(b),z=dvRank(c);
    bool ab=x>=y,ac=x>=z,bc=y>=z;
    return ab!=ac?a:(ab==bc?b:c);
}
// A known nonzero normal threshold cannot tie a flushed subnormal.
// Use the comparison only as a predicate and return the unmodified bits.
inline uint dvMinNormal(uint a,uint b){return dvF(b)<dvF(a)?b:a;}
inline uint dvMaxNormal(uint a,uint b){return dvF(b)>dvF(a)?b:a;}
inline uint dvMaxZero(uint b){return b<=0x7f800000u?b:0u;}
inline uint dvMedBound(uint a,uint b){
    return b==0x80000000u?b:(b>0x7f800000u?0u:min(a,b));
}
// With +0 last, equal nonnegative ranks choose b. Negative pairs choose
// their maximum. A NaN ranks below negatives, two NaNs select +0.
inline uint dvMedZero(uint a,uint b){
    bool x=a>0x7f800000u && a!=0x80000000u;
    bool y=b>0x7f800000u && b!=0x80000000u;
    uint v=(a&0x7fffffffu)<(b&0x7fffffffu)?a:b;
    return (x!=y || dvNanBits(v))?0u:v;
}
inline float4 dvCube(float x,float y,float z){
    if(fabs(z)>=fabs(x)&&fabs(z)>=fabs(y))
        return float4(z<0.0f?5.0f:4.0f,z<0.0f?-x:x,-y,z*2.0f);
    if(fabs(y)>=fabs(x))
        return float4(y<0.0f?3.0f:2.0f,x,y<0.0f?-z:z,y*2.0f);
    return float4(x<0.0f?1.0f:0.0f,x<0.0f?z:-z,-y,x*2.0f);
}
)MSL";
}

} // namespace armgt::direct
