#include <armgt/direct/air_scalar.hpp>

#include <array>
#include <bit>
#include <utility>

namespace armgt::direct::air {
namespace {

using U = std::uint32_t;
using Text = std::string;
using Registers = std::array<Text,512>;
using Values = std::vector<ScalarValue>;
constexpr U kExec = 126, kVcc = 106, kScc = 128;

bool ScalarRegister(U s) {
    return s < 104 || (s >= kVcc && s <= 124) || s == kExec || s == kExec+1;
}
bool Destination(U s) {
    return s < 104 || s == kVcc || s == kVcc+1 || s == 124 || s == kExec || s == kExec+1;
}
bool InlineInt(U s) { return s >= 128 && s <= 208; }
bool RegisterPair(U s) { return !(s & 1) && ScalarRegister(s) && ScalarRegister(s+1); }
bool SingleSource(U s) {
    return ScalarRegister(s) || (s >= 256 && s < 512) || InlineInt(s) ||
           (s >= 240 && s <= 247) || s == 251 || s == 252 || s == 253 || s == 255;
}
bool PairSource(U s) { return RegisterPair(s) || InlineInt(s); }

// Keep every literal as an exact 32-bit pattern, including floating immediates.
Text Bits(U n) { return std::to_string(std::bit_cast<std::int32_t>(n)); }

bool Available(const Registers& regs, U s) {
    if (ScalarRegister(s) || (s >= 256 && s < 512)) return !regs[s].empty();
    if (s == 253) return !regs[kScc].empty();
    if (s == 251 || s == 252) {
        const U r = s == 251 ? kVcc : kExec;
        return !regs[r].empty() && !regs[r+1].empty();
    }
    return SingleSource(s);
}

Text Upper(const Registers& regs, U s) {
    if (InlineInt(s)) return s < 193 ? "0" : "-1";
    return regs[s+1]; // The caller has established RegisterPair(s).
}

Text Op(Builder& b, const char* opcode, const Text& x, const Text& y) {
    return b.Assign(Text(opcode) + " i32 " + x + ", " + y);
}
Text Invert(Builder& b, const Text& x) { return Op(b, "xor", x, "-1"); }

Text Logic(Builder& b, U op, const Text& x, const Text& y) {
    switch (op & ~1u) {
    case 14: return Op(b, "and", x, y);
    case 16: return Op(b, "or", x, y);
    case 18: return Op(b, "xor", x, y);
    case 20: return Op(b, "and", x, Invert(b, y));
    case 22: return Op(b, "or", x, Invert(b, y));
    case 24: return Invert(b, Op(b, "and", x, y));
    case 26: return Invert(b, Op(b, "or", x, y));
    case 28: return Invert(b, Op(b, "xor", x, y));
    default: return {};
    }
}

Text Compare(Builder& b, U op, const Text& x, const Text& y) {
    constexpr std::array<const char*,12> predicates{
        "icmp eq", "icmp ne", "icmp sgt", "icmp sge", "icmp slt", "icmp sle",
        "icmp eq", "icmp ne", "icmp ugt", "icmp uge", "icmp ult", "icmp ule"
    };
    if (op < predicates.size()) return Op(b, predicates[op], x, y);
    const auto shifted = Op(b, "lshr", x, Op(b, "and", y, "31"));
    const auto low = b.Assign("trunc i32 " + shifted + " to i1");
    return op == 13 ? low : b.Assign("xor i1 " + low + ", true");
}

} // namespace

std::string Source(Builder& b, const Registers& regs, U s, U literal) {
    if (!Available(regs, s)) return {};
    if (ScalarRegister(s) || s >= 256) return regs[s];
    if (InlineInt(s)) return Bits(s < 193 ? s-128 : 192u-s);
    if (s >= 240 && s <= 247) {
        const auto exponent = 126u + ((s-240) >> 1);
        return Bits(((s & 1) << 31) | (exponent << 23));
    }
    if (s == 255) return Bits(literal);
    Text flag;
    if (s == 253) {
        flag = regs[kScc];
    } else {
        const U r = s == 251 ? kVcc : kExec;
        const auto both = Op(b, "or", regs[r], regs[r+1]);
        flag = Op(b, "icmp eq", both, "0");
    }
    return b.Assign("zext i1 " + flag + " to i32");
}

std::optional<Values> BuildScalar(Builder& b, const Instruction& ins,
                                  const Registers& regs, const std::bitset<512>& live,
                                  bool quad_vote, bool whole_quad) {
    const U op = ins.opcode, dst = (ins.lo >> 16) & 127;
    const U x = ins.lo & 255, y = (ins.lo >> 8) & 255;
    const bool unary = ins.format == Format::Sop1;
    const bool binary = ins.format == Format::Sop2;
    const bool compare = ins.format == Format::Sopc;
    Values out;
    if (quad_vote && !(binary && op == 21 && dst < 104)) return std::nullopt;
    if (!compare && ins.format != Format::Sopp && !Destination(dst)) return std::nullopt;
    if (whole_quad) {
        if (!unary || op != 10 || dst != kExec || x >= 104 || (x & 1)) return std::nullopt;
        if (live[kExec]) out.push_back({kExec, "-1"});
        if (live[kExec+1]) out.push_back({kExec+1, "-1"});
        if (live[kScc]) out.push_back({kScc, "true"});
        return out;
    }
    if (ins.format == Format::Sopp) {
        if (op != 0 && op != 12) return std::nullopt;
        return out;
    }
    if (ins.format == Format::Sopk) {
        const auto immediate = std::to_string(static_cast<std::int16_t>(ins.lo));
        if (op == 7 && dst < 104) {
            if (!live[kScc]) return out;
            if (regs[dst].empty()) return std::nullopt;
            out.push_back({kScc, Compare(b, 4, regs[dst], immediate)});
            return out;
        }
        if (op != 0) return std::nullopt;
        if (live[dst]) out.push_back({dst, immediate});
        return out;
    }

    const bool save = unary && op == 36;
    const bool choice = binary && (op == 10 || op == 11);
    const bool logic = binary && op >= 14 && op <= 29;
    const bool add = binary && (op == 0 || op == 2);
    const bool shift = binary && (op == 30 || op == 32 || op == 34);
    const bool wide = unary ? op == 4 || op == 8 || op == 10 || save
                            : (logic || choice) && (op & 1);
    const bool flag = live[kScc] &&
        (compare || add || logic || shift || (unary && (op == 8 || op == 10 || save)));
    if (unary) {
        if (!wide && op != 3 && op != 11) return std::nullopt;
        if (op == 10 && (x != kExec || dst != kExec)) return std::nullopt;
        if (save && dst == kExec) return std::nullopt;
    } else if (binary) {
        if (!(choice || logic || add || shift || op == 36 || op == 38)) return std::nullopt;
    } else if (!compare || op > 13) {
        return std::nullopt;
    }
    if (wide) {
        if (!RegisterPair(dst) || !PairSource(x) || (binary && !PairSource(y)))
            return std::nullopt;
    } else if (!SingleSource(x) || (!unary && !SingleSource(y))) {
        return std::nullopt;
    }

    // Validate required reads before writing any IR. A dead half of a pair
    // needs no SSA value unless its nonzero result contributes to SCC.
    const U result = save ? kExec : dst;
    const bool lo = flag || (!compare && live[result]);
    const bool hi = wide && (flag || live[result+1]);
    if (lo && (!Available(regs, x) || (!unary && !Available(regs, y))))
        return std::nullopt;
    if (hi && (Upper(regs, x).empty() || (binary && Upper(regs, y).empty())))
        return std::nullopt;
    if (choice && (lo || hi) && regs[kScc].empty()) return std::nullopt;
    if (save) {
        for (U n=0; n<2; ++n) {
            if ((live[dst+n] || live[kExec+n] || flag) && regs[kExec+n].empty())
                return std::nullopt;
            if (live[dst+n]) out.push_back({dst+n, regs[kExec+n]});
        }
    }
    if (!lo && !hi) return out;

    std::array<Text,2> words;
    Text condition;
    for (U n=0; n<2; ++n) {
        if (!(n ? hi : lo)) continue;
        const auto operand = [&](U s) { return n ? Upper(regs,s) : Source(b,regs,s,ins.hi); };
        const Text lhs = operand(x);
        auto& value = words[n];
        if (unary) {
            if (op == 11) {
                b.Declare("declare i32 @air.reverse_bits.i32(i32)");
                value = b.Assign("call i32 @air.reverse_bits.i32(i32 " + lhs + ")");
            } else if (op == 8) {
                value = Invert(b, lhs);
            } else if (save) {
                value = Op(b, "and", regs[kExec+n], lhs);
            } else {
                value = lhs;
            }
            continue;
        }
        const Text rhs = operand(y);
        if (compare) {
            condition = Compare(b, op, lhs, rhs);
        } else if (logic) {
            value = Logic(b, op, lhs, rhs);
        } else if (choice) {
            value = b.Assign("select i1 " + regs[kScc] + ", i32 " + lhs + ", i32 " + rhs);
        } else if (add) {
            // Plain add has 32-bit wraparound. No signed-overflow assumption
            // is attached, including when SCC needs the signed overflow bit.
            value = Op(b, "add", lhs, rhs);
            if (flag && op == 0) condition = Op(b, "icmp ult", value, lhs);
            if (flag && op == 2) {
                const auto a = Op(b, "xor", lhs, value);
                const auto c = Op(b, "xor", rhs, value);
                condition = Op(b, "icmp slt", Op(b, "and", a, c), "0");
            }
        } else if (shift) {
            const auto count = Op(b, "and", rhs, "31");
            value = Op(b, op == 30 ? "shl" : op == 32 ? "lshr" : "ashr", lhs, count);
        } else if (op == 38) {
            value = Op(b, "mul", lhs, rhs);
        } else {
            const auto width = Op(b, "and", lhs, "31");
            const auto start = Op(b, "and", rhs, "31");
            const auto mask = Op(b, "sub", Op(b, "shl", "1", width), "1");
            value = Op(b, "shl", mask, start);
        }
    }
    if (flag) {
        if (condition.empty()) {
            const auto nonzero = wide ? Op(b, "or", words[0], words[1]) : words[0];
            condition = Op(b, "icmp ne", nonzero, "0");
        }
        if (quad_vote) {
            b.Declare("declare i1 @air.quad_any(i1) convergent");
            condition = b.Assign("call i1 @air.quad_any(i1 " + condition + ") convergent");
        }
        out.push_back({kScc, std::move(condition)});
    }
    if (!compare && live[result]) out.push_back({result, std::move(words[0])});
    if (wide && live[result+1]) out.push_back({result+1, std::move(words[1])});
    return out;
}

} // namespace armgt::direct::air

