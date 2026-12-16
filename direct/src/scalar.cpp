#include "lower.hpp"

#include <charconv>
#include <utility>

namespace armgt::direct::lower {
namespace {

bool IsReg(U r) { return r < 104 || (r >= 106 && r <= 124) || r == 126 || r == 127; }
bool IsPair(U r) {
    return (r & 1u) == 0 && IsReg(r) && IsReg(r + 1);
}
bool IsWrite(U r) {
    return r < 104 || r == vcc || r == vcc + 1 || r == 124 || r == exec || r == exec + 1;
}

// A scalar pair may also contain two independent raw values. In particular
// the two words of VCC are often reused as ordinary constants. Only the
// instructions that write lane masks expand a boolean to two all-bits masks.
Text High(U r) {
    if (IsPair(r)) return Name(r + 1);
    if (r >= 128 && r <= 192) return "0u";
    if (r >= 193 && r <= 208) return "0xffffffffu";
    return {};
}

Text SignedLess(const Text& a, const Text& b) {
    return "(as_type<int>(" + a + ")<as_type<int>(" + b + "))";
}
Text Choice(const Text& a, const Text& b) { return "(scc?" + a + ":" + b + ")"; }
Text NonZero(const Text& a, const Text& b) { return "((" + a + "|" + b + ")!=0u)"; }

void WritePair(Operation& out, U dst, Text lo, Text hi, bool flag) {
    if (flag) out.Write(scc, NonZero(lo, hi));
    out.Write(dst, std::move(lo));
    out.Write(dst + 1, std::move(hi));
}

bool Boolean(Operation& out, U dst, U op, U x, U y, const Text& a, const Text& b) {
    const bool wide = (op & 1) != 0;
    auto word = [op](const Text& lhs, const Text& rhs) -> Text {
        switch (op & ~1u) {
        case 14: return "(" + lhs + "&" + rhs + ")";
        case 16: return "(" + lhs + "|" + rhs + ")";
        case 18: return "(" + lhs + "^" + rhs + ")";
        case 20: return "(" + lhs + "&~" + rhs + ")";
        case 22: return "(" + lhs + "|~" + rhs + ")";
        case 24: return "(~(" + lhs + "&" + rhs + "))";
        case 26: return "(~(" + lhs + "|" + rhs + "))";
        case 28: return "(~(" + lhs + "^" + rhs + "))";
        default: return {};
        }
    };
    if (wide) {
        auto ah = High(x), bh = High(y);
        if (!IsPair(dst) || ah.empty() || bh.empty()) return false;
        WritePair(out, dst, word(a,b), word(ah,bh), true);
    } else {
        const auto value = word(a,b);
        out.Write(scc, "(" + value + "!=0u)");
        out.Write(dst, value);
    }
    return true;
}

bool Compare(Operation& out, U op, const Text& a, const Text& b) {
    Text expr;
    switch (op) {
    case 0: case 6: expr = "(" + a + "==" + b + ")"; break;
    case 1: case 7: expr = "(" + a + "!=" + b + ")"; break;
    case 2: expr = SignedLess(b,a); break;
    case 3: expr = "!" + SignedLess(a,b); break;
    case 4: expr = SignedLess(a,b); break;
    case 5: expr = "!" + SignedLess(b,a); break;
    case 8: expr = "(" + a + ">" + b + ")"; break;
    case 9: expr = "(" + a + ">=" + b + ")"; break;
    case 10: expr = "(" + a + "<" + b + ")"; break;
    case 11: expr = "(" + a + "<=" + b + ")"; break;
    case 12: case 13:
        expr = "(((" + a + ">>(" + b + "&31u))&1u)==" + (op == 13 ? "1u)" : "0u)");
        break;
    default: return false;
    }
    out.Write(scc, std::move(expr));
    return true;
}

} // namespace

Text Name(U r) {
    if (r == scc) return "scc";
    if (r >= spill && r < vgpr) return "lds" + std::to_string(r-spill);
    if (r >= vgpr && r < slots) return "v" + std::to_string(r - vgpr);
    if (IsReg(r)) return "s" + std::to_string(r);
    return {};
}

Text Literal(U bits) {
    if (bits < 256) return std::to_string(bits) + "u";
    char data[12]{'0','x'};
    auto last = std::to_chars(data + 2, data + 10, bits, 16).ptr;
    *last++ = 'u';
    return Text(data, last);
}

Text Source(U r, U literal) {
    if (IsReg(r) || (r >= vgpr && r < slots)) return Name(r);
    if (r >= 128 && r <= 192) return Literal(r - 128);
    if (r >= 193 && r <= 208) return Literal(192u - r);
    if (r >= 240 && r <= 247) {
        constexpr std::array<U, 4> magnitude{0x3f000000, 0x3f800000, 0x40000000, 0x40800000};
        return Literal(magnitude[(r-240)/2] | ((r & 1u) << 31));
    }
    if (r == 251) return "uint((s106|s107)==0u)";
    if (r == 252) return "uint((s126|s127)==0u)";
    if (r == 253) return "uint(scc)";
    if (r == 255) return Literal(literal);
    return {};
}

bool Scalar(const Instruction& inst, Operation& out) {
    const U dst = (inst.lo >> 16) & 127, x = inst.lo & 255, y = (inst.lo >> 8) & 255;
    const U op = inst.opcode;
    if (inst.format == Format::Sopp)
        return op == 0 || op == 12; // S_NOP / S_WAITCNT, ordered register dataflow
    if (inst.format != Format::Sopc && !IsWrite(dst)) return false;
    if (inst.format == Format::Sopk) {
        const auto immediate = Literal(static_cast<U>(static_cast<std::int16_t>(inst.lo & 0xffff)));
        if (op == 7 && dst < 104) // S_CMPK_LT_I32 reads SDST and writes only SCC.
            return Compare(out, 4, Name(dst), immediate);
        if (op != 0) return false;
        out.Write(dst, immediate);
        return true;
    }
    const auto a = Source(x, inst.hi);
    if (a.empty()) return false;
    if (inst.format == Format::Sop1) {
        if (op == 3 || op == 11) {
            out.Write(dst, op == 3 ? a : "reverse_bits(" + a + ")");
            return true;
        }
        auto ah = High(x);
        if (!IsPair(dst) || ah.empty()) return false;
        switch (op) {
        case 4: WritePair(out, dst, a, ah, false); return true;
        case 8: WritePair(out, dst, "(~" + a + ")", "(~" + ah + ")", true); return true;
        case 10:
            // Whole-quad expansion is an identity only at full-quad entry.
            // The caller verifies the straight-line prologue before lowering.
            if (dst != exec || x != exec) return false;
            WritePair(out, exec, a, ah, true);
            return true;
        case 36:
            if (dst == exec) return false;
            WritePair(out, dst, "s126", "s127", false);
            WritePair(out, exec, "(s126&" + a + ")", "(s127&" + ah + ")", true);
            return true;
        default: return false;
        }
    }
    const auto b = Source(y, inst.hi);
    if (b.empty()) return false;
    if (inst.format == Format::Sopc) return Compare(out, op, a, b);
    if (inst.format != Format::Sop2) return false;
    if (op >= 14 && op <= 29) return Boolean(out, dst, op, x, y, a, b);
    switch (op) {
    case 0: case 2: {
        const auto sum = "(" + a + "+" + b + ")";
        // S_ADD_I32 sets the signed overflow flag. Keep the sum unsigned
        // to avoid undefined behavior when the high bit changes.
        out.Write(scc, op == 0 ? "(" + sum + "<" + a + ")" :
            "(((" + a + "^" + sum + ")&(" + b + "^" + sum + ")&0x80000000u)!=0u)");
        out.Write(dst, sum);
        return true;
    }
    case 10: out.Write(dst, Choice(a,b)); return true;
    case 11: {
        const auto ah = High(x), bh = High(y);
        if (!IsPair(dst) || ah.empty() || bh.empty()) return false;
        WritePair(out, dst, Choice(a,b), Choice(ah,bh), false);
        return true;
    }
    case 30: case 32: case 34: {
        const auto count = "(" + b + "&31u)";
        const auto shift = op == 34 ? "as_type<uint>(as_type<int>(" + a + ")>>" + count + ")" :
            "(" + a + (op == 30 ? "<<" : ">>") + count + ")";
        out.Write(scc, "(" + shift + "!=0u)");
        out.Write(dst, shift);
        return true;
    }
    case 38: // S_MUL_I32 keeps the low 32 bits and leaves SCC unchanged.
        out.Write(dst, "(" + a + "*" + b + ")");
        return true;
    case 36:
        out.Write(dst, "(((1u<<(" + a + "&31u))-1u)<<(" + b + "&31u))");
        return true;
    default: return false;
    }
}

} // namespace armgt::direct::lower
