#include <armgt/direct/relative.hpp>

#include <algorithm>
#include <bitset>
#include <limits>

namespace armgt::direct {
namespace {

using U = std::uint32_t;
using I = Instruction;
using F = Format;
using Code = std::span<const I>;
using Pos = std::size_t;
constexpr U kVcc = 106, kM0 = 124, kExec = 126, kScc = 128;
constexpr Pos kMaxLookback = 128, kMaxLiveRange = 2048;

bool Is(const I& i, F f, U op) { return i.format == f && i.opcode == op; }
U S(const I& i) { return i.lo & 255; }
U S1(const I& i) { return (i.lo >> 8) & 255; }
U Sd(const I& i) { return (i.lo >> 16) & 127; }
U V(const I& i) { return i.lo & 511; }
U V1(const I& i) { return (i.lo >> 9) & 255; }
U Vd(const I& i) { return (i.lo >> 17) & 255; }
U Src(const I& i, U n) { return (i.hi >> (n * 9)) & 511; }
bool Pair(U n, U limit) { return !(n & 1) && n + 1 < limit; }
bool Mov(const I& i, U dst, U src, U width) {
    return Is(i, F::Sop1, width == 2 ? 4 : 3) && Sd(i) == dst && S(i) == src;
}
bool Branch(const I& i) {
    return i.format == F::Sopp && (i.opcode == 2 || (i.opcode >= 4 && i.opcode <= 9));
}
std::int64_t Target(const I& i) {
    return std::int64_t(i.pc) + 1 + std::int16_t(i.lo & 0xffff);
}
Pos Find(Code c, std::int64_t pc) {
    const auto it = std::lower_bound(c.begin(), c.end(), pc,
                                    [](const I& i, auto value) { return i.pc < value; });
    return it != c.end() && it->pc == pc ? static_cast<Pos>(it - c.begin()) : c.size();
}

// All indirect PC updates, unknown terminators and branch forks fail closed.
// Only the two proven conditional bodies and the loop backedge may be entered
// via a branch in the middle of the proof region.
bool Closed(Code c, Pos anchor, Pos last, Pos a, Pos b, Pos back) {
    U pc = 0;
    for (Pos p = 0; p < c.size(); ++p) {
        const I& i = c[p];
        const U raw[] = {i.lo, i.hi};
        const auto d = Decode(raw, 0);
        if (!d || d->format != i.format || d->opcode != i.opcode ||
            d->words != i.words || d->hi != i.hi || i.pc != pc ||
            pc > std::numeric_limits<U>::max() - i.words)
            return false;
        pc += i.words;
    }
    // The lower_bound calls below now have a strictly increasing input.
    for (Pos p = 0; p < c.size(); ++p) {
        const I& i = c[p];
        switch (i.format) {
        case F::Sopp:
            if (Branch(i)) {
                const Pos t = Find(c, Target(i));
                if (t == c.size() ||
                    (anchor < t && t <= last && p != a && p != b && p != back))
                    return false;
            } else if (i.opcode != 0 && i.opcode != 1 && i.opcode != 12) {
                return false;
            }
            break;
        case F::Sop1:
            if (i.opcode > 30 && i.opcode != 36) return false;
            break;
        case F::Sop2:
            if (i.opcode > 36) return false;
            break;
        case F::Sopk:
            if (i.opcode != 0) return false;
            break;
        default: break;
        }
    }
    return Is(c.back(), F::Sopp, 1);
}

// A small read/write model for the instructions allowed in the proof. Unknown
// formats and wider or indexed accesses not described here reject the match.
using Mask = std::bitset<129>;
struct Effects {
    Mask reads{}, writes{};
    U vector_dst = 256;
    bool valid = true;
    void read(U s, U n = 1) {
        if (s < 128) {
            if (s + n > 128) { valid = false; return; }
            for (U j = 0; j < n; ++j) reads[s+j] = true;
        } else if (s == 251 || s == 252) {
            read(s == 251 ? kVcc : kExec, 2);
        } else if (s == 253) {
            reads[kScc] = true;
        } else if (s == 254) {
            reads[kM0] = true;
        }
    }
    void write(U s, U n = 1) {
        if (s + n > 128 || s % std::min(n, 4u)) { valid = false; return; }
        for (U j = 0; j < n; ++j) writes[s+j] = true;
    }
};

bool EffectsOf(const I& i, Effects& e) {
    const U op = i.opcode;
    switch (i.format) {
    case F::Sopp:
        if (op == 4 || op == 5) e.reads[kScc] = true;
        if (op == 6 || op == 7) e.read(kVcc, 2);
        if (op == 8 || op == 9) e.read(kExec, 2);
        return Branch(i) || op == 1 || op == 12 || op == 0;
    case F::Sop1: {
        if (op != 3 && op != 4 && op != 8 && op != 10 && op != 11 && op != 36)
            return false;
        const U width = op == 3 || op == 11 ? 1 : 2;
        e.read(S(i), width);
        e.write(Sd(i), width);
        if (op == 8 || op == 10 || op == 36) e.writes[kScc] = true;
        if (op == 36) { e.read(kExec, 2); e.write(kExec, 2); }
        break;
    }
    case F::Sop2: {
        if (op != 10 && op != 11 && !(op >= 14 && op <= 29) && op != 36)
            return false;
        const U width = 1 + (op & 1);
        e.read(S(i), width);
        e.read(S1(i), width);
        e.write(Sd(i), width);
        if (op == 10 || op == 11) e.reads[kScc] = true;
        else if (op != 36) e.writes[kScc] = true;
        break;
    }
    case F::Sopk:
        if (op != 0) return false;
        e.write(Sd(i));
        break;
    case F::Sopc:
        if (op > 13) return false;
        e.read(S(i)); e.read(S1(i)); e.writes[kScc] = true;
        break;
    case F::Smrd:
        if (op > 4) return false;
        e.read(2 * ((i.lo >> 9) & 63), 2);
        if ((i.lo & 511) < 255) e.read(S(i));
        e.write((i.lo >> 15) & 127, 1U << op);
        break;
    case F::Vop1:
        switch (op) {
        case 1: case 5: case 8: case 14: case 32: case 37:
        case 39: case 42: case 46: case 51: break;
        default: return false;
        }
        e.read(V(i)); e.vector_dst = Vd(i);
        break;
    case F::Vop2:
        switch (op) {
        case 0: e.read(kVcc, 2); break;
        case 3: case 4: case 5: case 8: case 15: case 16:
        case 26: case 31: case 32: case 33: case 35: case 47: break;
        default: return false;
        }
        e.read(V(i)); e.vector_dst = Vd(i);
        break;
    case F::Vopc:
        if (op > 15 && !(op >= 128 && op <= 135) && !(op >= 192 && op <= 199))
            return false;
        e.read(V(i)); e.write(kVcc, 2);
        break;
    case F::Vop3:
        if (op <= 15) {
            if (S(i) & 1) return false;
            e.read(Src(i, 0)); e.read(Src(i, 1)); e.write(S(i), 2);
            break;
        }
        switch (op) {
        case 256: e.read(Src(i, 2), 2); break;
        case 259: case 260: case 264: case 272: case 287: case 292: case 303: break;
        case 321: case 324: case 325: case 326: case 327: case 328: case 330:
        case 331: case 340: case 343: e.read(Src(i, 2)); break;
        case 385: case 423: case 426: case 435: break;
        default: return false;
        }
        e.read(Src(i, 0));
        if (op < 384) e.read(Src(i, 1));
        e.vector_dst = S(i);
        break;
    case F::Vintrp:
        e.read(kM0); e.vector_dst = (i.lo >> 18) & 255;
        break;
    case F::Ds:
        // Private spill reads and writes depend on M0, not on any other
        // scalar operand. Keep LDS operations out of the guarded blocks.
        if ((op != 13 && op != 54) || (i.lo & 0x30000)) return false;
        e.read(kM0);
        if (op == 54) e.vector_dst = i.hi >> 24;
        break;
    case F::Mimg:
        if (op != 14 && op != 32 && op != 36 && op != 39) return false;
        e.read(4 * ((i.hi >> 16) & 31), 8);
        if (op != 14) e.read(4 * ((i.hi >> 21) & 31), 4);
        break;
    case F::Exp: break;
    default: return false;
    }
    return e.valid;
}


bool WritesPair(const Effects& e, U s) {
    return e.writes[s] || e.writes[s+1];
}

// Establish that the two EXEC restores use precisely the set of lanes which
// initialized the guard. Either value was copied to the other, or both were
// copied from the same unmodified VCC. A scalar early-out may bypass the
// entire region; only its fallthrough participates in the mask proof.
Pos MaskAnchor(Code c, Pos init, U saved) {
    constexpr Pos kMaxMaskLookback = 144;
    constexpr U none = 128;
    U other = none;
    for (Pos p = init; p > 0 && init - p < kMaxMaskLookback;) {
        const I& i = c[--p];
        // S_CBRANCH_SCC0 changes neither EXEC nor the saved mask. Closed
        // verifies a real instruction target beyond the M0 restore and
        // rejects any branch back into the region after the anchor.
        if (Is(i, F::Sopp, 4) && Target(i) > c[init].pc) continue;
        if (other == none && (Mov(i, kExec, saved, 2) || Mov(i, saved, kExec, 2))) return p;
        if (other != none && Mov(i, other, kVcc, 2)) return p;
        if (other == none && (Mov(i, kExec, kVcc, 2) || Mov(i, saved, kVcc, 2))) {
            other = Sd(i) == saved ? kExec : saved;
            continue;
        }
        Effects e;
        if (!EffectsOf(i, e) || Branch(i) || Is(i, F::Sopp, 1) ||
            WritesPair(e, saved) || WritesPair(e, kExec) || (other != none && WritesPair(e, kVcc)))
            return c.size();
    }
    return c.size();
}

bool GuardWrite(const I& i, U guard, U a, U b, U sgprs) {
    const U pred = Src(i, 2);
    return Is(i, F::Vop3, 256) && S(i) == guard && (i.lo & 0x1ff00) == 0 &&
           (i.hi >> 27) == 0 && Src(i, 0) == 128 + a && Src(i, 1) == 128 + b &&
           (pred == kVcc || Pair(pred, sgprs));
}
bool Test(const I& i, U guard, U limit) {
    return Is(i, F::Vopc, 214) && V(i) == 128 + limit && V1(i) == guard;
}

// Walk one guarded block backwards. No other branch, EXEC change, partial
// assignment, opaque VGPR write or overwrite of the saved lane mask is allowed.
Pos GuardBody(Code c, Pos restore, U saved, U guard, U selector, U limit, U sgprs) {
    if (!Mov(c[restore], kExec, saved, 2)) return c.size();
    bool set = false, change = false;
    for (Pos p = restore; p > 1 && restore - p < kMaxLookback;) {
        const I& i = c[--p];
        if (Is(i, F::Sopp, 8)) {
            if (Target(i) != c[restore].pc || !Test(c[p-1], guard, limit) ||
                !set || change != (limit == 1)) return c.size();
            return p - 1;
        }
        Effects e;
        if (!EffectsOf(i, e) || Branch(i) || Is(i, F::Sopp, 1) ||
            i.format == F::Mimg || i.format == F::Ds ||
            WritesPair(e, saved) || WritesPair(e, kExec))
            return c.size();
        if (e.vector_dst == guard) {
            if (change || !GuardWrite(i, guard, 4, 3, sgprs)) return c.size();
            change = true;
        }
        // Only the last definition reaches the multiply, with the same EXEC.
        if (e.vector_dst == selector && !set) {
            if (!Is(i, F::Vop1, 1) || V(i) != 128 + (2 - limit))
                return c.size();
            set = true;
        }
    }
    return c.size();
}

// The transformed code leaves M0 unchanged. Require that the fallthrough
// restores it from the original spare register before any use or exit.
Pos RestoreM0(Code c, Pos start, U spare) {
    for (Pos p = start; p < c.size() && p - start <= 32; ++p) {
        const I& i = c[p];
        if (Mov(i, kM0, spare, 1)) return p;
        Effects e;
        if (!EffectsOf(i, e) || Branch(i) || Is(i, F::Sopp, 1) ||
            e.writes[spare] || e.reads[kM0] || e.writes[kM0])
            return c.size();
    }
    return c.size();
}

// Reject any path reading an erased scalar result before a definite write.
// These instructions are allowed only after the selection. Vector results
// and VCC/EXEC cannot kill any tracked temporary; model scalar inputs only.
bool TailEffects(const I& i, Effects& e) {
    if (Is(i, F::Mimg, 0) || Is(i, F::Mimg, 40)) {
        e.read(4 * ((i.hi >> 16) & 31), 8);
        if (i.opcode == 40) e.read(4 * ((i.hi >> 21) & 31), 4);
    } else if (Is(i, F::Mubuf, 12) || Is(i, F::Mubuf, 14) || Is(i, F::Mubuf, 15)) {
        if (i.lo & (1u << 16)) return false; // no LDS destination
        e.read(4 * ((i.hi >> 16) & 31), 4);
        e.read(i.hi >> 24);
    } else if (Is(i, F::Sop2, 30)) {
        e.read(S(i)); e.read(S1(i)); e.write(Sd(i)); e.writes[kScc] = true;
    } else if (Is(i, F::Vopc, 149) || Is(i, F::Vop2, 22) || Is(i, F::Vop2, 27) ||
               Is(i, F::Vop2, 37) || Is(i, F::Vop1, 6) || Is(i, F::Vop1, 11)) {
        e.read(V(i));
    } else return EffectsOf(i, e);
    return e.valid;
}

// Join dirty and outstanding SMRD masks by union. A load is a definite
// kill only after lgkmcnt(0). Backedges must add no states to that union.
bool NoLiveOut(Code c, Pos start, const std::array<U,7>& regs, U sgprs) {
    struct Pending { std::uint8_t dirty, loading; };
    std::array<Pending, kMaxLiveRange> pending{};
    pending[0].dirty = 127;
    Pos last = start;
    for (Pos p = start; p <= last; ++p) {
        auto state = pending[p-start];
        if (!(state.dirty | state.loading)) continue;
        const I& i = c[p];
        Effects e;
        if (!TailEffects(i, e)) return false;
        // An out-of-allocation multi-register write must never be treated
        // as a definite kill of a subset of the live SGPRs.
        for (U s = sgprs; s < 104; ++s) {
            if (e.writes[s]) return false;
        }
        for (U b = 0; b < regs.size(); ++b) {
            const U bit = 1u << b;
            if (!((state.dirty | state.loading) & bit)) continue;
            if (e.reads[regs[b]]) return false;
            if (!e.writes[regs[b]]) continue;
            state.dirty &= ~bit;
            if (i.format == F::Smrd) state.loading |= bit;
            else state.loading &= ~bit;
        }
        if (Is(i, F::Sopp, 12) && !(i.lo & 0xf00)) state.loading = 0;
        if (!(state.dirty | state.loading) || Is(i, F::Sopp, 1)) continue;
        const auto add = [&](Pos n) {
            if (n < start || n >= c.size() || n - start >= pending.size()) return false;
            if (n <= p) {
                // A counted, masked loop may repeat only if its header was
                // already checked for every incoming dirty and pending bit.
                // No new state means the forward traversal is a fixed point.
                if (n + 1 >= p || !Is(i, F::Sopp, 2) || !Is(c[n], F::Vopc, 149) ||
                    !Is(c[n+1], F::Sopp, 8) || Target(c[n+1]) <= i.pc) return false;
                const auto header = pending[n-start];
                return !(state.dirty & ~header.dirty) && !(state.loading & ~header.loading);
            }
            pending[n-start].dirty |= state.dirty;
            pending[n-start].loading |= state.loading;
            last = std::max(last, n);
            return true;
        };
        if (Branch(i) && !add(Find(c, Target(i)))) return false;
        if (!Is(i, F::Sopp, 2) && !add(p+1)) return false;
    }
    return true;
}

} // namespace

std::optional<RelativeLoop> MatchRelativeLoop(Code c, Pos j, U vgprs, U sgprs) noexcept {
    if (j < 6 || j >= c.size() || c.size() - j <= 10 || !Is(c[j], F::Vop1, 2) ||
        vgprs == 0 || vgprs > 256 || sgprs == 0 || sgprs > 104) return std::nullopt;

    // AMD Sea Islands ISA §§6.2.3–4, 13. Repeatedly pick the lowest active
    // lane's offset and remove all lanes with that same offset. Equality is
    // reflexive for uint32, so each pass removes at least one active lane.
    const U tmp = Vd(c[j]), index = V(c[j]) - 256;
    const U saved = Sd(c[j-2]), rem = Sd(c[j-1]), spare = Sd(c[j-3]);
    const U match = S(c[j+1]);
    if (index >= vgprs || spare >= sgprs || tmp >= sgprs ||
        !Pair(saved, sgprs) || !Pair(rem, sgprs) || !Pair(match, sgprs))
        return std::nullopt;
    Mask temps;
    for (U s : {saved, saved+1, rem, rem+1, spare, tmp, match, match+1}) {
        if (temps[s]) return std::nullopt;
        temps[s] = true;
    }
    // SGPR0 is also the source of out-of-range scalar reads. Never erase it.
    if (!tmp || !rem || !match) return std::nullopt;
    const I& eq = c[j+1];
    const I& sub = c[j+3];
    if (!Mov(c[j-3], spare, kM0, 1) || !Mov(c[j-2], saved, kExec, 2) ||
        !Mov(c[j-1], rem, kExec, 2) ||
        !Is(eq, F::Vop3, 210) || (eq.lo & 0x1ff00) || eq.hi >> 18 ||
        Src(eq, 0) != tmp || Src(eq, 1) != 256+index ||
        !Mov(c[j+2], kM0, tmp, 1) || !Is(sub, F::Sop2, 21) ||
        Sd(sub) != rem || S(sub) != rem || S1(sub) != match ||
        !Mov(c[j+7], kExec, rem, 2) || !Is(c[j+8], F::Sopp, 5) ||
        Target(c[j+8]) != c[j].pc || !Mov(c[j+9], kExec, saved, 2))
        return std::nullopt;

    Pos mul = j - 4;
    if (Is(c[mul], F::Sopp, 12)) --mul;
    if (mul < 3 || !Is(c[mul], F::Vop2, 11) || V(c[mul]) != 131 ||
        Vd(c[mul]) != index) return std::nullopt;
    const U selector = V1(c[mul]);
    const Pos final_test = mul - 2;
    const U guard = V1(c[final_test]), mask = S(c[final_test-1]);
    if (guard >= vgprs || selector >= vgprs || selector == guard || !Pair(mask, sgprs) ||
        !Test(c[final_test], guard, 3) || !Is(c[final_test+1], F::Sopp, 8))
        return std::nullopt;

    // Initially g is 1 or 2. A lane with g == 1 sets selector = 1 and g to 3
    // or 4. Every other lane sets selector = 0 in the g <= 2 block. Restoring
    // the same EXEC before each predicate proves every selected lane has a
    // scaled offset in {0,3}. The final g <= 3 predicate stays in the caller.
    const Pos second = GuardBody(c, final_test-1, mask, guard, selector, 2, sgprs);
    if (second == c.size() || !second) return std::nullopt;
    const Pos first = GuardBody(c, second-1, mask, guard, selector, 1, sgprs);
    if (first == c.size() || !first) return std::nullopt;
    // Independent vector arithmetic may be scheduled after the conditional
    // move. Require a known single VGPR destination and no mask changes.
    Pos init = first - 1;
    while (!GuardWrite(c[init], guard, 1, 2, sgprs)) {
        const I& op = c[init];
        Effects e;
        if (!init || first - init >= kMaxLookback ||
            (op.format != F::Vop1 && op.format != F::Vop2 && op.format != F::Vop3) ||
            !EffectsOf(op, e) || e.vector_dst >= vgprs || e.vector_dst == guard || e.writes.any())
            return std::nullopt;
        --init;
    }
    const Pos anchor = MaskAnchor(c, init, mask);
    if (anchor == c.size()) return std::nullopt;

    RelativeLoop out{j, j+10, index, selector, {}, {}};
    for (U k = 0; k < 3; ++k) {
        const I& rel = c[j+4+k];
        const U base = V(rel) - 256, dest = Vd(rel);
        if (!Is(rel, F::Vop1, 67) || base >= vgprs || base+3 >= vgprs ||
            (k && base != out.base[0]+k) || dest >= vgprs || dest == index)
            return std::nullopt;
        out.base[k] = base;
        out.dst[k] = dest;
    }
    const auto overlaps = [&](U v) { return v >= out.base[0] && v <= out.base[2]+3; };
    if (overlaps(index)) return std::nullopt;
    for (U k = 0; k < 3; ++k) {
        if (overlaps(out.dst[k])) return std::nullopt;
        for (U n = 0; n < k; ++n)
            if (out.dst[k] == out.dst[n]) return std::nullopt;
    }

    const Pos last = RestoreM0(c, out.end, spare);
    if (last == c.size() || last+1 >= c.size() || Target(c[final_test+1]) != c[last+1].pc ||
        !Closed(c, anchor, last, first+1, second+1, j+8) ||
        !NoLiveOut(c, out.end, {tmp, match, match+1, rem, rem+1, kM0, kScc}, sgprs))
        return std::nullopt;
    return out;
}

} // namespace armgt::direct

