#include "armgt/direct/decode.hpp"

namespace armgt::direct {
namespace {

// AMD Sea Islands ISA rev. 1.3, chapters 5–7 and 13. Decode in dwords, using
// masks rather than implementation-defined C++ bitfields or unaligned loads.
using U = std::uint32_t;
constexpr bool Between(U v, U a, U b) noexcept { return v >= a && v <= b; }
constexpr bool ScalarRegister(U v) noexcept {
    return v < 104 || Between(v, 106, 124) || v == 126 || v == 127;
}
constexpr bool ScalarValue(U v) noexcept {
    return ScalarRegister(v) || Between(v, 128, 208) || Between(v, 240, 247) ||
           Between(v, 251, 253);
}
constexpr bool ScalarSource(U v) noexcept { return v == 255 || ScalarValue(v); }
constexpr bool VectorSource(U v) noexcept { return v >= 254 || ScalarValue(v); }

constexpr bool Vop1(U op) noexcept {
    return op <= 8 || Between(op, 10, 26) || Between(op, 32, 70);
}
constexpr bool Compare(U op) noexcept {
    // All sixteen floating conditions, eight integer conditions, or CLASS.
    return op < 128 || (op & 15) < 8 || (op < 192 && (op & 15) == 8);
}
constexpr bool Vop3(U op) noexcept {
    if (op < 256) return Compare(op);
    if (op < 320) return op <= 287 || Between(op, 290, 305);
    if (op < 384) return op <= 375;
    return Vop1(op - 384);
}
constexpr bool DS(U op) noexcept {
    return op <= 20 || Between(op, 24, 83) || Between(op, 96, 115) ||
           Between(op, 118, 120) || op == 126 || Between(op, 128, 140) ||
           Between(op, 146, 147) || Between(op, 192, 204) ||
           Between(op, 210, 211) || Between(op, 222, 223) || op >= 253;
}
constexpr bool Buffer(U op) noexcept {
    return op <= 15 || op == 24 || op == 26 || Between(op, 28, 31) ||
           Between(op, 48, 51) || Between(op, 53, 64) || Between(op, 80, 83) ||
           Between(op, 85, 96) || Between(op, 112, 113);
}
constexpr bool Image(U op) noexcept {
    return op <= 5 || Between(op, 8, 11) || Between(op, 14, 18) ||
           Between(op, 20, 71) || Between(op, 76, 81) || Between(op, 84, 89) ||
           Between(op, 92, 96) || Between(op, 104, 111);
}
} // namespace

std::optional<Instruction> Decode(std::span<const std::uint32_t> code,
                                  std::uint32_t pc) noexcept {
    if (pc >= code.size()) return std::nullopt;
    const U lo = code[pc];
    const auto emit = [&](Format f, U op, bool extra = false) -> std::optional<Instruction> {
        U hi = 0;
        if (extra) {
            if (code.size() - pc < 2) return std::nullopt;
            hi = code[static_cast<std::size_t>(pc) + 1];
        }
        return Instruction{f, static_cast<std::uint16_t>(op), pc, lo, hi,
                           static_cast<std::uint8_t>(1 + extra)};
    };

    if ((lo >> 31) == 0) {
        const U src0 = lo & 511;
        if (!VectorSource(src0)) return std::nullopt;
        const U op = lo >> 25;
        if (op == 63) {
            const U unary = (lo >> 9) & 255;
            if (!Vop1(unary)) return std::nullopt;
            return emit(Format::Vop1, unary, src0 == 255);
        }
        if (op == 62) {
            const U cmp = (lo >> 17) & 255;
            if (!Compare(cmp)) return std::nullopt;
            return emit(Format::Vopc, cmp, src0 == 255);
        }
        if (op > 49) return std::nullopt;
        // MADMK and MADAK always have one inline K word, even if SRC0
        // selects the same literal. They cannot also use a scalar register.
        const bool k = op == 32 || op == 33;
        if (k && src0 < 128) return std::nullopt;
        return emit(Format::Vop2, op, k || src0 == 255);
    }

    if ((lo >> 30) == 2) {
        const U s0 = lo & 255, s1 = (lo >> 8) & 255, dst = (lo >> 16) & 127;
        switch (lo >> 23) {
        case 0x17f:
            if (dst > 26 || dst == 3) return std::nullopt;
            return emit(Format::Sopp, dst);
        case 0x17e:
            if (dst > 16 || !ScalarSource(s0) || !ScalarSource(s1)) return std::nullopt;
            return emit(Format::Sopc, dst, s0 == 255 || s1 == 255);
        case 0x17d:
            if (!(Between(s1, 3, 34) || Between(s1, 36, 50) || s1 == 52) ||
                !ScalarRegister(dst) || !ScalarSource(s0)) return std::nullopt;
            return emit(Format::Sop1, s1, s0 == 255);
        default: break;
        }
        if (!ScalarRegister(dst)) return std::nullopt;
        if ((lo >> 28) == 11) {
            const U op = (lo >> 23) & 31;
            if (!(op == 0 || Between(op, 2, 19) || op == 21)) return std::nullopt;
            return emit(Format::Sopk, op, op == 21);
        }
        const U op = (lo >> 23) & 127;
        if ((op > 11 && !Between(op, 14, 44)) ||
            !ScalarSource(s0) || !ScalarSource(s1)) return std::nullopt;
        return emit(Format::Sop2, op, s0 == 255 || s1 == 255);
    }

    if ((lo >> 27) == 24) {
        // SDST occupies bits 21:15. IMM=1 selects an 8-bit dword offset,
        // including 0xff. Only the register form admits the literal escape.
        const U op = (lo >> 22) & 31, offset = lo & 511;
        if (op >= 29) return emit(Format::Smrd, op);
        if (!(op <= 4 || Between(op, 8, 12)) || !ScalarRegister((lo >> 15) & 127) ||
            (offset < 255 && !ScalarRegister(offset))) return std::nullopt;
        return emit(Format::Smrd, op, offset == 255);
    }

    const U tag = lo >> 26;
    if (tag == 0x32) {
        const U op = (lo >> 16) & 3;
        if (op == 3) return std::nullopt;
        return emit(Format::Vintrp, op);
    }

    if (code.size() - pc < 2) return std::nullopt;
    const U hi = code[static_cast<std::size_t>(pc) + 1];
    switch (tag) {
    case 0x34: {
        const U op = (lo >> 17) & 511;
        const bool b = Between(op, 293, 298) || Between(op, 365, 366) ||
                       Between(op, 374, 375);
        if (!Vop3(op) || (lo & (b ? 0x18000u : 0x1f000u))) return std::nullopt;
        const U s0 = hi & 511, s1 = (hi >> 9) & 511, s2 = (hi >> 18) & 511;
        if (!VectorSource(s0) || s0 == 255 || (s1 < 256 && !ScalarValue(s1)) ||
            (s2 < 256 && !ScalarValue(s2))) return std::nullopt;
        return emit(Format::Vop3, op, true);
    }
    case 0x36: {
        const U op = (lo >> 18) & 255;
        if (!DS(op) || (lo & 0x10000)) return std::nullopt;
        return emit(Format::Ds, op, true);
    }
    case 0x38:
    case 0x3a: {
        if ((hi & 0x200000) || !ScalarValue(hi >> 24)) return std::nullopt;
        if (tag == 0x3a) return emit(Format::Mtbuf, (lo >> 16) & 7, true);
        const U op = (lo >> 18) & 127;
        if (!Buffer(op) || (lo & 0x2020000)) return std::nullopt;
        return emit(Format::Mubuf, op, true);
    }
    case 0x3c: {
        const U op = (lo >> 18) & 127;
        // PS4 fragment streams can carry an auxiliary bit at bit 0. Keep it
        // in lo for the lowering stage. It never changes length or opcode.
        if (!Image(op) || (lo & 0xfe) || (hi >> 26)) return std::nullopt;
        return emit(Format::Mimg, op, true);
    }
    case 0x3e: {
        const U tgt = (lo >> 4) & 63;
        if ((lo & 0x03ffe000) || !(tgt <= 9 || Between(tgt, 12, 15) || tgt >= 32))
            return std::nullopt;
        return emit(Format::Exp, 0, true);
    }
    default:
        return std::nullopt;
    }
}

} // namespace armgt::direct
