#pragma once

#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>

#include <array>
#include <cstdint>

namespace armgt::metal {

// Call only after Kernel has verified the reduction ABI, both stores to the
// same write-only view, the descriptor ranges, and the complete forward flow.
// For output (x,y) follow the one lane with global ID (2x,2y). On a 2D
// image each component is < 32768, so its sign bit is zero. Such a lane is
// either in the first arm or in its exact complement. The latter must keep
// the even lane through its last predicate. Both must write exactly (x,y).
inline bool DirectReductionCoversEvenLanes(const direct::Program& program) {
    using U = std::uint32_t;
    using direct::Format;
    enum Tag : std::uint8_t {
        Unknown,
        Zero,
        LocalX,
        LocalY,
        GroupX,
        GroupY,
        BaseX,
        BaseY,
        GlobalX,
        GlobalY,
        HalfX,
        HalfY,
        True,
        Saved
    };
    enum Phase { Initial, First, Other, Even } phase = Initial;
    std::array<Tag, 128> s{};
    std::array<Tag, 256> v{}, before{};
    s[14] = GroupX;
    s[15] = GroupY;
    v[0] = LocalX;
    v[1] = LocalY;
    const auto tag = [&](U r) {
        if (r < 104 || r == 106 || r == 107) return s[r];
        if (r == 128) return Zero;
        return r >= 256 && r < 512 ? v[r - 256] : Unknown;
    };
    const auto pair = [&](U r, Tag t) { return r < 107 && s[r] == t && s[r + 1] == t; };
    bool first = false, last = false;
    for (const auto& i : program.instructions) {
        const U op = i.opcode, a = i.lo & 255u, b = (i.lo >> 8) & 255u, dst = (i.lo >> 16) & 127u;
        switch (i.format) {
        case Format::Sopp:
            if (op != 1 && op != 8 && op != 12 && op != 0) return false;
            break;
        case Format::Smrd: {
            const U to = (i.lo >> 15) & 127u, count = 1u << (op & 7u);
            if (to + count > 108) return false;
            for (U j = 0; j < count; ++j) s[to + j] = Unknown;
            break;
        }
        case Format::Sopk:
            if (dst >= 108) return false;
            s[dst] = Unknown;
            break;
        case Format::Sop1:
            if (dst >= 108) return false;
            if (op == 3) {
                s[dst] = Unknown;
            } else if (op == 36 && dst < 107) {
                if (phase == Initial) {
                    before = v;
                    s[dst] = s[dst + 1] = Saved;
                    phase = First;
                } else if (phase == Other && pair(a, True)) {
                    s[dst] = s[dst + 1] = Unknown;
                    phase = Even;
                } else return false;
            } else return false;
            break;
        case Format::Sop2:
            if (op == 21 && dst == 126 && b == 126) { // S_ANDN2_B64 EXEC, saved, EXEC
                if (phase != First || !first || !pair(a, Saved)) return false;
                phase = Other;
                v = before; // Guest VGPRs written only in the first arm retain their old values here.
                s.fill(Unknown);
            } else if ((op == 15 || op == 17) && dst < 107) {
                const bool proven = op == 15 && pair(a, True) && pair(b, True);
                s[dst] = s[dst + 1] = proven ? True : Unknown;
            } else if (dst < 108 && (op == 30 || op == 38 || op == 0 || op == 2)) {
                const Tag input = tag(a);
                s[dst] = Unknown;
                if (op == 30 && b == 131) { // S_LSHL_B32 by 3
                    if (input == GroupX) s[dst] = BaseX;
                    if (input == GroupY) s[dst] = BaseY;
                }
            } else return false;
            break;
        case Format::Vop1:
        case Format::Vop2:
        case Format::Vop3:
        case Format::Vopc: {
            const auto d = direct::DecodeVector(i);
            if (!d || d->writes_exec || d->form != direct::VectorForm::Normal) return false;
            const auto x = tag(d->src[0]), y = tag(d->src[1]), z = tag(d->src[2]);
            Tag out = Unknown, mask = Unknown;
            if (i.format == Format::Vop3 && !(i.lo & 0xf00u) && !(i.hi >> 27)) {
                if (op == 349 && y == Zero) { // SAD(x, 0, z) = x + z
                    if (x == BaseX && z == LocalX) out = GlobalX;
                    if (x == BaseY && z == LocalY) out = GlobalY;
                    if ((x == GlobalX || x == GlobalY) && z == Zero) out = x;
                }
                // The sign-bit correction in signed division by two vanishes.
                if (op == 328 && d->src[1] == 159 && d->src[2] == 129 && (x == GlobalX || x == GlobalY)) out = Zero;
                if (op == 130 && x == Zero && y == Zero) mask = True;
            } else if (i.format == Format::Vop2) {
                // Even global coordinates imply even local IDs in 8x8 groups.
                if (op == 27 && d->src[0] == 129 && (y == LocalX || y == LocalY)) out = Zero;
                if (op == 37 && x == Zero) out = y;
                if (op == 37 && y == Zero) out = x;
                if (op == 24 && d->src[0] == 129 && (y == GlobalX || y == GlobalY))
                    out = y == GlobalX ? HalfX : HalfY;
            }
            if (d->dst != 0xffff) {
                if (d->dst < 256 || d->dst >= 512) return false;
                v[d->dst - 256] = out;
            }
            if (d->mask_dst != 0xffff) {
                if (d->mask_dst >= 107) return false;
                s[d->mask_dst] = s[d->mask_dst + 1] = mask;
            }
            break;
        }
        case Format::Ds:
            if (op != 53) return false;
            v[i.hi >> 24] = Unknown;
            break;
        case Format::Mimg:
            if (op == 39) {
                const U data = (i.hi >> 8) & 255u;
                if (data > 252) return false;
                for (U j = 0; j < 4; ++j) v[data + j] = Unknown;
            } else if (op == 8) {
                const U xy = i.hi & 255u;
                if (xy > 254 || v[xy] != HalfX || v[xy + 1] != HalfY) return false;
                if (phase == First && !first) first = true;
                else if (phase == Even && !last) last = true;
                else return false;
            } else return false;
            break;
        default:
            return false;
        }
    }
    return first && last;
}
} // namespace armgt::metal
