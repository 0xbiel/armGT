#include <armgt/direct/air_vector.hpp>
#include <armgt/direct/vector.hpp>
#include "vector_order.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace armgt::direct::air {
namespace {

using Text = std::string;
using Inputs = std::array<std::string_view, 4>;

struct Step {
    std::string_view pattern;
    std::array<std::uint8_t, 3> operands;
    std::uint8_t declaration;
};
struct Recipe {
    std::uint16_t start{};
    std::uint8_t count{};
    std::uint8_t result{255};
    constexpr bool Valid() const noexcept { return result != 255; }
};
struct Programs {
    std::array<Recipe, 455> value, mask;
    std::array<Recipe, 4> input;
    std::array<Recipe, 8> output;
    std::array<Recipe, std::size_t(detail::OrderForm::Count)> order;
};

#include "air_vector_tables.inc"

constexpr unsigned Opcode(const Instruction& ins) noexcept {
    if (ins.format == Format::Vop1) return 384u + ins.opcode;
    if (ins.format == Format::Vop2) return 256u + ins.opcode;
    return ins.opcode;
}

// Parameters 0..2 are i32 sources. Parameter 3 is the incoming i1 mask.
// Steps refer only to parameters or earlier steps, indexed from 4.
template <std::size_t Capacity>
Text Execute(Builder& out, Recipe recipe, const Inputs& args) {
    std::array<Text, Capacity> values;
    Text line;
    for (unsigned i = 0; i < recipe.count; ++i) {
        const auto& step = kSteps[recipe.start + i];
        if (step.declaration) out.Declare(kIntrinsics[step.declaration]);
        auto rest = step.pattern;
        line.clear();
        unsigned slot = 0;
        for (auto at = rest.find('%'); at != rest.npos; at = rest.find('%')) {
            line.append(rest.substr(0, at));
            const auto reg = step.operands[slot++];
            if (reg < 4) line.append(args[reg]);
            else line.append(values[reg - 4]);
            rest.remove_prefix(at + 1);
        }
        line.append(rest);
        values[i] = out.Assign(line);
    }
    return std::move(values[recipe.result - 4]);
}

Text Run(Builder& out, Recipe recipe, const Inputs& args) {
    if (recipe.result < 4) return Text(args[recipe.result]);
    if (recipe.result == 253) return "false";
    if (recipe.result == 254) return "true";
    if (recipe.count <= 8) return Execute<8>(out, recipe, args);
    return Execute<kLargestProgram>(out, recipe, args);
}

bool FastAluEnabled() noexcept {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_FAST_ALU");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    return enabled;
}

bool FastFmaEnabled() noexcept {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_FAST_FMA");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled;
}

Text EmitFloatUnary(Builder& out, std::string_view arg, std::string_view decl, std::string_view call_prefix) {
    if (!decl.empty()) out.Declare(decl);
    const auto f = out.Assign("bitcast i32 " + Text(arg) + " to float");
    const auto r = out.Assign(Text(call_prefix) + f + (decl.empty() ? "" : ") nounwind readnone willreturn"));
    return out.Assign("bitcast float " + r + " to i32");
}

Text EmitFloatBinary(Builder& out, std::string_view a, std::string_view b, std::string_view decl, std::string_view fn) {
    out.Declare(decl);
    const auto fa = out.Assign("bitcast i32 " + Text(a) + " to float");
    const auto fb = out.Assign("bitcast i32 " + Text(b) + " to float");
    const auto r = out.Assign("call float " + Text(fn) + "(float " + fa + ", float " + fb + ") nounwind readnone willreturn");
    return out.Assign("bitcast float " + r + " to i32");
}

Text EmitFastTrig(Builder& out, std::string_view a, bool is_cos) {
    out.Declare(kIntrinsics[9]);  // fabs
    out.Declare(kIntrinsics[18]); // rint
    out.Declare(is_cos ? "declare float @air.fast_cos.f32(float)" : "declare float @air.fast_sin.f32(float)");
    const auto f = out.Assign("bitcast i32 " + Text(a) + " to float");
    const auto af = out.Assign("call float @air.fabs.f32(float " + f + ") nounwind readnone willreturn");
    const auto oob = out.Assign("fcmp ogt float " + af + ", 2.560000e+02");
    const auto ri = out.Assign("call float @air.rint.f32(float " + f + ") nounwind readnone willreturn");
    const auto frac = out.Assign("fsub float " + f + ", " + ri);
    const auto rad = out.Assign("fmul float " + frac + ", 0x401921FB60000000");
    const auto trig = out.Assign(Text(is_cos ? "call float @air.fast_cos.f32(float " : "call float @air.fast_sin.f32(float ") +
                                 rad + ") nounwind readnone willreturn");
    const auto bits = out.Assign("bitcast float " + trig + " to i32");
    return out.Assign(Text(is_cos ? "select i1 " : "select i1 ") + oob +
                      (is_cos ? ", i32 1065353216, i32 " : ", i32 0, i32 ") + bits);
}

bool FastPackRtzEnabled() noexcept {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_FAST_PACK_RTZ");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled;
}

Text EmitPackedHalfRtz(Builder& out, const Inputs& args) {
    // The native two-lane conversion rounds to even. For normal magnitudes,
    // correct it by one ULP if it rounded up. Do not trust half arithmetic
    // for subnormals, NaN payloads, signed zeros, or the guest finite clamp.
    const auto i32x2 = [](unsigned n) { return "<i32 " + std::to_string(n) + ", i32 " + std::to_string(n) + ">"; };
    const auto bitop = [&](std::string_view op, const Text& a, unsigned n) {
        return out.Assign(Text(op) + " <2 x i32> " + a + ", " + i32x2(n));
    };
    const auto choose = [&](const Text& c, const Text& yes, const Text& no) {
        return out.Assign("select <2 x i1> " + c + ", <2 x i32> " + yes + ", <2 x i32> " + no);
    };
    const auto lo = out.Assign("insertelement <2 x i32> poison, i32 " + Text(args[0]) + ", i32 0");
    const auto bits = out.Assign("insertelement <2 x i32> " + lo + ", i32 " + Text(args[1]) + ", i32 1");
    const auto m = bitop("and", bits, 0x7fffffffu);
    const auto sign = bitop("and", bitop("lshr", bits, 16), 0x8000u);
    const auto f = out.Assign("bitcast <2 x i32> " + m + " to <2 x float>");
    const auto half = out.Assign("fptrunc <2 x float> " + f + " to <2 x half>");
    const auto round = out.Assign("fpext <2 x half> " + half + " to <2 x float>");
    const auto above = out.Assign("fcmp ogt <2 x float> " + round + ", " + f);
    const auto adjust = out.Assign("zext <2 x i1> " + above + " to <2 x i16>");
    const auto raw = out.Assign("bitcast <2 x half> " + half + " to <2 x i16>");
    const auto trunc = out.Assign("sub <2 x i16> " + raw + ", " + adjust);
    const auto positive = out.Assign("zext <2 x i16> " + trunc + " to <2 x i32>");
    const auto over = bitop("icmp uge", m, 0x47800000u);
    const auto saturated = choose(over, i32x2(0x7bffu), positive);
    const auto normal = bitop("icmp uge", m, 0x38800000u);
    const auto exp = bitop("lshr", m, 23);
    const auto delta = out.Assign("sub <2 x i32> " + i32x2(126) + ", " + exp);
    const auto shift = bitop("and", delta, 31);
    const auto mantissa = bitop("or", bitop("and", m, 0x7fffffu), 0x800000u);
    const auto tiny = out.Assign("lshr <2 x i32> " + mantissa + ", " + shift);
    const auto nonzero = bitop("icmp uge", m, 0x33800000u);
    const auto regular = choose(normal, saturated, choose(nonzero, tiny, i32x2(0)));
    const auto nan = bitop("icmp ugt", m, 0x7f800000u);
    const auto payload = bitop("or", bitop("and", bitop("lshr", m, 13), 1023), 0x7e00u);
    const auto special = bitop("icmp uge", m, 0x7f800000u);
    const auto code = choose(special, choose(nan, payload, i32x2(0x7c00u)), regular);
    const auto signed_code = out.Assign("or <2 x i32> " + code + ", " + sign);
    const auto short_pair = out.Assign("trunc <2 x i32> " + signed_code + " to <2 x i16>");
    return out.Assign("bitcast <2 x i16> " + short_pair + " to i32");
}

std::optional<Text> TryFastAlu(Builder& out, unsigned op, detail::OrderForm order, const Inputs& args) {
    if (!FastAluEnabled()) return std::nullopt;
    switch (op) {
    case 303: // V_CVT_PKRTZ_F16_F32
        if (FastPackRtzEnabled()) return EmitPackedHalfRtz(out, args);
        return std::nullopt;
    case 421: // V_EXP_F32
        return EmitFloatUnary(out, args[0], "declare float @air.fast_exp2.f32(float)", "call float @air.fast_exp2.f32(float ");
    case 423: // V_LOG_F32
        return EmitFloatUnary(out, args[0], "declare float @air.fast_log2.f32(float)", "call float @air.fast_log2.f32(float ");
    case 426: // V_RCP_F32
        return EmitFloatUnary(out, args[0], "", "fdiv reassoc nsz arcp contract afn float 1.000000e+00, ");
    case 430: // V_RSQ_F32
        return EmitFloatUnary(out, args[0], "declare float @air.fast_rsqrt.f32(float)", "call float @air.fast_rsqrt.f32(float ");
    case 435: // V_SQRT_F32
        return EmitFloatUnary(out, args[0], "declare float @air.fast_sqrt.f32(float)", "call float @air.fast_sqrt.f32(float ");
    case 437: // V_SIN_F32
        return EmitFastTrig(out, args[0], false);
    case 438: // V_COS_F32
        return EmitFastTrig(out, args[0], true);
    case 287: // V_MAC_F32
    case 289: // V_MADAK_F32
    case 321: // V_MAD_F32
        if (!FastFmaEnabled()) return std::nullopt;
    {
        out.Declare(kIntrinsics[10]); // @air.fma.f32
        const auto fa = out.Assign("bitcast i32 " + Text(args[0]) + " to float");
        const auto fb = out.Assign("bitcast i32 " + Text(args[1]) + " to float");
        const auto fc = out.Assign("bitcast i32 " + Text(args[2]) + " to float");
        const auto r = out.Assign("call float @air.fma.f32(float " + fa + ", float " + fb + ", float " + fc + ") nounwind readnone willreturn");
        return out.Assign("bitcast float " + r + " to i32");
    }
    case 288: // V_MADMK_F32 (a * c + b)
        if (!FastFmaEnabled()) return std::nullopt;
    {
        out.Declare(kIntrinsics[10]); // @air.fma.f32
        const auto fa = out.Assign("bitcast i32 " + Text(args[0]) + " to float");
        const auto fc = out.Assign("bitcast i32 " + Text(args[2]) + " to float");
        const auto fb = out.Assign("bitcast i32 " + Text(args[1]) + " to float");
        const auto r = out.Assign("call float @air.fma.f32(float " + fa + ", float " + fc + ", float " + fb + ") nounwind readnone willreturn");
        return out.Assign("bitcast float " + r + " to i32");
    }
    case 271: // V_MIN_F32
        if (order == detail::OrderForm::General) {
            return EmitFloatBinary(out, args[0], args[1], kIntrinsics[2], "@air.fmin.f32");
        }
        return std::nullopt;
    case 272: // V_MAX_F32
        if (order == detail::OrderForm::General) {
            return EmitFloatBinary(out, args[0], args[1], kIntrinsics[1], "@air.fmax.f32");
        }
        return std::nullopt;
    case 337: // V_MIN3_F32
    {
        out.Declare(kIntrinsics[2]); // @air.fmin.f32
        const auto fa = out.Assign("bitcast i32 " + Text(args[0]) + " to float");
        const auto fb = out.Assign("bitcast i32 " + Text(args[1]) + " to float");
        const auto fc = out.Assign("bitcast i32 " + Text(args[2]) + " to float");
        const auto m0 = out.Assign("call float @air.fmin.f32(float " + fa + ", float " + fb + ") nounwind readnone willreturn");
        const auto m1 = out.Assign("call float @air.fmin.f32(float " + m0 + ", float " + fc + ") nounwind readnone willreturn");
        return out.Assign("bitcast float " + m1 + " to i32");
    }
    case 340: // V_MAX3_F32
    {
        out.Declare(kIntrinsics[1]); // @air.fmax.f32
        const auto fa = out.Assign("bitcast i32 " + Text(args[0]) + " to float");
        const auto fb = out.Assign("bitcast i32 " + Text(args[1]) + " to float");
        const auto fc = out.Assign("bitcast i32 " + Text(args[2]) + " to float");
        const auto m0 = out.Assign("call float @air.fmax.f32(float " + fa + ", float " + fb + ") nounwind readnone willreturn");
        const auto m1 = out.Assign("call float @air.fmax.f32(float " + m0 + ", float " + fc + ") nounwind readnone willreturn");
        return out.Assign("bitcast float " + m1 + " to i32");
    }
    // Keep V_MED3_F32 on its bit-exact selector recipes. In particular,
    // min/max sorting (HDR limit, NaN, 0) produces the limit instead of
    // zero, turning an invalid lighting component into a bright emitter.
    default:
        return std::nullopt;
    }
}

} // namespace

// Decoded ops with no generated template (the generator cannot express
// half conversions, and the table was not regenerated for them). Each
// lowering mirrors the EmitVector MSL expression in vector.cpp exactly.
struct ManualVector {
    bool value{}, mask{};
};

std::optional<ManualVector> ManualShape(unsigned op) {
    switch (op) {
    case 294:                                   // V_SUB_I32 (VCC = borrow)
    case 295:                                   // V_SUBREV_I32 (VCC = borrow)
        return ManualVector{true, true};
    case 304:                                   // V_CVT_PK_U16_U32
    case 339:                                   // V_MIN3_U32
    case 342:                                   // V_MAX3_U32
    case 350:                                   // V_CVT_PK_U8_F32
    case 361:                                   // V_MUL_LO_U32
    case 362:                                   // V_MUL_HI_U32
    case 394:                                   // V_CVT_F16_F32
    case 441:                                   // V_FFBH_U32
        return ManualVector{true, false};
    default: return std::nullopt;
    }
}

Text ManualUnsigned(Builder& out, bool max, std::string_view a, std::string_view b) {
    const std::string_view decl = max ? "declare i32 @air.max.u.i32(i32, i32)"
                                      : "declare i32 @air.min.u.i32(i32, i32)";
    out.Declare(decl);
    return out.Assign(Text("call i32 @air.") + (max ? "max" : "min") + ".u.i32(i32 " + Text(a) +
                      ", i32 " + Text(b) + ") nounwind readnone willreturn");
}

Text ManualValue(Builder& out, unsigned op, const Inputs& args) {
    const Text a(args[0]), b(args[1]), c(args[2]);
    switch (op) {
    case 294: return out.Assign("sub i32 " + a + ", " + b);
    case 295: return out.Assign("sub i32 " + b + ", " + a);
    case 304: {  // min(a,65535u)|(min(b,65535u)<<16u)
        const auto lo = ManualUnsigned(out, false, a, "65535");
        const auto hi = ManualUnsigned(out, false, b, "65535");
        return out.Assign("or i32 " + lo + ", " + out.Assign("shl i32 " + hi + ", 16"));
    }
    case 339: return ManualUnsigned(out, false, ManualUnsigned(out, false, a, b), c);
    case 342: return ManualUnsigned(out, true, ManualUnsigned(out, true, a, b), c);
    case 350: {  // dvPackByte(float x, uint lane, uint previous)
        out.Declare("declare float @air.rint.f32(float)");
        const auto f = out.Assign("bitcast i32 " + a + " to float");
        const auto r = out.Assign("call float @air.rint.f32(float " + f + ") nounwind readnone willreturn");
        // dvUint: !(x>0) -> 0, then min(255u, uint(x)). NaN compares false.
        const auto positive = out.Assign("fcmp ogt float " + r + ", 0.000000e+00");
        const auto low = out.Assign("select i1 " + positive + ", float " + r + ", float 0.000000e+00");
        const auto big = out.Assign("fcmp oge float " + low + ", 2.550000e+02");
        const auto clamped = out.Assign("select i1 " + big + ", float 2.550000e+02, float " + low);
        const auto byte = out.Assign("fptoui float " + clamped + " to i32");
        const auto shift = out.Assign("shl i32 " + out.Assign("and i32 " + b + ", 3") + ", 3");
        const auto keep = out.Assign("xor i32 " + out.Assign("shl i32 255, " + shift) + ", -1");
        return out.Assign("or i32 " + out.Assign("and i32 " + c + ", " + keep) + ", " +
                          out.Assign("shl i32 " + byte + ", " + shift));
    }
    case 361: return out.Assign("mul i32 " + a + ", " + b);
    case 362: {
        const auto wide = out.Assign("mul i64 " + out.Assign("zext i32 " + a + " to i64") + ", " +
                                     out.Assign("zext i32 " + b + " to i64"));
        return out.Assign("trunc i64 " + out.Assign("lshr i64 " + wide + ", 32") + " to i32");
    }
    case 394: {  // uint(as_type<ushort>(half(x))), round to nearest even
        const auto f = out.Assign("bitcast i32 " + a + " to float");
        const auto h = out.Assign("fptrunc float " + f + " to half");
        return out.Assign("zext i16 " + out.Assign("bitcast half " + h + " to i16") + " to i32");
    }
    case 441: {  // a!=0u ? clz(a) : 0xffffffffu
        out.Declare("declare i32 @air.clz.i32(i32, i1)");
        const auto zero = out.Assign("icmp eq i32 " + a + ", 0");
        const auto count = out.Assign("call i32 @air.clz.i32(i32 " + a + ", i1 false) nounwind readnone willreturn");
        return out.Assign("select i1 " + zero + ", i32 -1, i32 " + count);
    }
    default: return {};
    }
}

std::optional<VectorResult> BuildVector(Builder& out, const Instruction& ins,
                                        const std::array<Text, 3>& src, const Text& mask) {
    const auto meta = DecodeVector(ins);
    if (!meta || meta->form != VectorForm::Normal) return std::nullopt;
    const auto op = Opcode(ins);
    const auto manual = ManualShape(op);
    if (!manual && op >= kPrograms.value.size()) return std::nullopt;
    const auto order = detail::OrderFor(ins, *meta);
    const auto value = manual ? Recipe{} : order == detail::OrderForm::General ? kPrograms.value[op] :
                                           kPrograms.order[std::size_t(order)];
    const auto predicate = manual ? Recipe{} : kPrograms.mask[op];
    const bool has_value = manual ? manual->value : value.Valid();
    const bool has_mask = manual ? manual->mask : predicate.Valid();
    if (has_value != (meta->dst != 0xffff) || has_mask != (meta->mask_dst != 0xffff) ||
        (meta->mask_src != 0xffff && mask.empty())) return std::nullopt;
    // Always-true/false comparisons have no data dependencies. Liveness
    // deliberately drops their encoded operands, including for CMPX.
    if (!manual && !value.Valid() && (predicate.result == 253 || predicate.result == 254))
        return VectorResult{{}, Run(out, predicate, {})};
    for (unsigned i = 0; i < meta->count; ++i)
        if (src[i].empty()) return std::nullopt;

    Inputs args{src[0], src[1], src[2], mask};
    std::array<Text, 3> modified;
    unsigned output = 0;
    if (ins.format == Format::Vop3) {
        const auto abs = ins.lo >> 8;
        const auto neg = ins.hi >> 29;
        for (unsigned i = 0; i < meta->count; ++i) {
            const auto mod = ((abs >> i) & 1) | (((neg >> i) & 1) << 1);
            if (!mod) continue;
            modified[i] = Run(out, kPrograms.input[mod], Inputs{args[i]});
            args[i] = modified[i];
        }
        output = ((ins.hi >> 27) & 3u) | ((ins.lo >> 9) & 4u);
    }
    VectorResult result;
    if (has_value) {
        if (manual) result.value = ManualValue(out, op, args);
        else if (auto fast = TryFastAlu(out, op, order, args)) result.value = std::move(*fast);
        else result.value = Run(out, value, args);
        if (output) result.value = Run(out, kPrograms.output[output], Inputs{result.value});
    }
    if (has_mask) {
        // Only V_SUB_I32 and V_SUBREV_I32 have a manual mask: the unsigned
        // borrow of minuend < subtrahend.
        const bool reversed = op == 295;
        result.mask = manual ? out.Assign("icmp ult i32 " + Text(args[reversed]) + ", " + Text(args[!reversed]))
                             : Run(out, predicate, args);
    }
    return result;
}

} // namespace armgt::direct::air
