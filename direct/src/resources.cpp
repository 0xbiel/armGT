#include "resource_lane.hpp"

#include <armgt/direct/vector.hpp>
#include <algorithm>
#include <bitset>
#include <bit>
#include <cstddef>
#include <deque>
#include <utility>

namespace armgt::direct {
namespace {
using U = std::uint32_t;
using Error = ResourceError;
using Kind = ResourceKind;
constexpr U kRegisters = 104;
constexpr U kMaxWords = 65536;
constexpr U kMaxBlocks = 2048;
constexpr U kMaxResources = 2048;

enum class Origin : std::uint8_t { Undefined, Dynamic, Divergent, User, Root, Literal };
struct Value {
    Origin origin{Origin::Undefined};
    U bits{};
    U root{kNoSgpr};
    bool operator==(const Value&) const = default;
    bool Known() const { return origin == Origin::Literal; }
};
constexpr Value Dynamic{Origin::Dynamic};
// Unknown runtime data is distinct from a possibly uninitialized value.
// An offset may be computed dynamically only when its input is defined.
constexpr Value Runtime(Value a) { return a.origin == Origin::Undefined ? a : Dynamic; }
constexpr Value Runtime(Value a, Value b) {
    return a.origin == Origin::Undefined || b.origin == Origin::Undefined ? Value{} : Dynamic;
}
constexpr Value Literal(U n) { return {Origin::Literal, n}; }
using State = std::array<Value, kRegisters>;

Value Meet(Value a, Value b) {
    if (a == b) return a;
    if (a.origin == Origin::Undefined || b.origin == Origin::Undefined) return {};
    return {Origin::Divergent};
}

Value Scalar(const State& s, U n, U literal) {
    if (n < kRegisters) return s[n];
    if (n >= 128 && n <= 192) return Literal(n - 128);
    if (n >= 193 && n <= 208) return Literal(192u - n);
    if (n >= 240 && n <= 247) {
        const U sign = (n & 1u) << 31;
        return Literal(sign | (0x3f000000u + (((n - 240) >> 1) << 23)));
    }
    if (n == 255) return Literal(literal);
    return Dynamic;
}

Value Reverse(Value a) {
    if (!a.Known()) return Runtime(a);
    U x = a.bits, y = 0;
    for (U i = 0; i < 32; ++i, x >>= 1) y = (y << 1) | (x & 1);
    return Literal(y);
}

Value Op32(U op, Value a, Value b) {
    if (op == 10) return Meet(a, b);
    if (a.origin == Origin::Undefined || b.origin == Origin::Undefined) return {};
    if (!a.Known() || !b.Known()) return Dynamic;
    const auto x = a.bits, y = b.bits;
    switch (op) {
    case 0: case 2: return Literal(x + y);
    case 1: case 3: return Literal(x - y);
    case 14: return Literal(x & y);
    case 16: return Literal(x | y);
    case 18: return Literal(x ^ y);
    case 20: return Literal(x & ~y);
    case 22: return Literal(x | ~y);
    case 24: return Literal(~(x & y));
    case 26: return Literal(~(x | y));
    case 28: return Literal(~(x ^ y));
    case 30: return Literal(x << (y & 31));
    case 32: return Literal(x >> (y & 31));
    case 34: return Literal(U(std::bit_cast<std::int32_t>(x) >> (y & 31)));
    case 36: return Literal(((1u << (x & 31)) - 1) << (y & 31));
    case 38: return Literal(x * y);
    default: return Dynamic;
    }
}

Error Set(State& s, U dest, Value lo, bool pair = false, Value hi = Dynamic) {
    if (dest >= kRegisters) {
        if (dest == 106 || dest == 126 || (!pair && (dest == 107 || dest == 124 || dest == 127)))
            return Error::None;
        return Error::InvalidRegister;
    }
    if (pair && (dest & 1)) return Error::InvalidRegister;
    s[dest] = lo;
    if (pair) s[dest + 1] = hi;
    return Error::None;
}
Value Upper(const State& s, U n) {
    if (n < kRegisters) return n + 1 < kRegisters ? s[n + 1] : Value{};
    if (n >= 128 && n <= 208) return Literal(n >= 193 ? ~0u : 0u);
    return Dynamic;
}

Error Update(State& s, const Instruction& i) {
    const U dst = (i.lo >> 16) & 127, a = i.lo & 255, b = (i.lo >> 8) & 255;
    const U op = i.opcode;
    switch (i.format) {
    case Format::Sop1: {
        const auto src = Scalar(s, a, i.hi);
        switch (op) {
        case 3: return Set(s, dst, src);
        case 4:
            if (a < 128 && (a & 1)) return Error::InvalidRegister;
            return Set(s, dst, src, true, Upper(s, a));
        case 5: return Set(s, dst, dst < kRegisters ? Meet(src, s[dst]) : Dynamic);
        case 6:
            if (a < 128 && (a & 1)) return Error::InvalidRegister;
            if (dst >= kRegisters) return Set(s, dst, Dynamic, true);
            if (dst & 1) return Error::InvalidRegister;
            return Set(s, dst, Meet(src, s[dst]), true, Meet(Upper(s, a), s[dst+1]));
        case 7: return Set(s, dst, src.Known() ? Literal(~src.bits) : Runtime(src));
        case 8: case 10: case 12: case 45: {
            if (a < 128 && (a & 1)) return Error::InvalidRegister;
            const auto v = Runtime(src, Upper(s, a));
            return Set(s, dst, v, true, v);
        }
        case 11: return Set(s, dst, Reverse(src));
        case 36: case 37: case 38: case 39: case 40: case 41: case 42: case 43:
            return Set(s, dst, Dynamic, true); // saves the old EXEC
        case 13: case 15: case 17: case 19: case 21: case 23:
        case 25: case 26: case 44: case 52: return Set(s, dst, Runtime(src));
        case 14: case 16: case 18: case 20: case 22: case 24:
            if (a < 128 && (a & 1)) return Error::InvalidRegister;
            return Set(s, dst, Runtime(src, Upper(s, a)));
        default: return Error::Unsupported;
        }
    }
    case Format::Sop2: {
        if (op == 43) return Error::Unsupported;
        const auto left = Scalar(s, a, i.hi), right = Scalar(s, b, i.hi);
        const bool both = op == 11 || (op >= 15 && op <= 29 && (op & 1));
        const bool wide = both || ((op == 31 || op == 33 || op == 35) || op == 41 || op == 42);
        if ((wide && a < 128 && (a & 1)) || (both && b < 128 && (b & 1)))
            return Error::InvalidRegister;
        if (op == 11) return Set(s, dst, Meet(left, right), true, Meet(Upper(s, a), Upper(s, b)));
        if (wide || op == 37) {
            const auto v = Runtime(wide ? Runtime(left, Upper(s, a)) : left,
                                   both ? Runtime(right, Upper(s, b)) : right);
            return Set(s, dst, v, true, v);
        }
        return Set(s, dst, Op32(op, left, right));
    }
    case Format::Sopk:
        if (op == 0) return Set(s, dst, Literal(static_cast<U>(static_cast<std::int16_t>(i.lo))));
        if (op == 17 || op == 19 || op == 21) return Error::Unsupported;
        if (op >= 3 && op <= 14) return Error::None;
        if (op == 18) return Set(s, dst, Dynamic);
        if (op == 2 || op == 15 || op == 16)
            return Set(s, dst, dst < kRegisters ? Runtime(s[dst]) : Dynamic);
        return Error::Unsupported;
    case Format::Sopp:
        if (op <= 9 || op == 12) return Error::None;
        return Error::Unsupported;
    case Format::Vop1: case Format::Vop2:
        if (op == (i.format == Format::Vop1 ? 2 : 1)) return Set(s, (i.lo >> 17) & 255, Dynamic);
        return Error::None;
    case Format::Vop3:
        if (op < 256) return Set(s, i.lo & 255, Dynamic, true);
        if (op == 257 || op == 386) return Set(s, i.lo & 255, Dynamic);
        if ((op >= 293 && op <= 298) || (op >= 365 && op <= 366) || (op >= 374 && op <= 375))
            return Set(s, (i.lo >> 8) & 127, Dynamic, true);
        return Error::None;
    case Format::Sopc: case Format::Vopc: case Format::Vintrp: case Format::Ds:
    case Format::Exp: case Format::Mimg: case Format::Mubuf:
        return Error::None;
    default: return Error::Unsupported;
    }
}

// Descriptor identity is the complete tuple of input expressions. An SGPR
// number alone is never a cache key. The same tuple may be repacked or moved.
Error Capture(const State& s, Kind kind, U start, U count, ResourcePlan& plan, U& index) {
    if (count > 8 || start > kRegisters - count) return Error::InvalidRegister;
    Resource res;
    res.kind = kind;
    res.word_count = count;
    for (U k = 0; k < count; ++k) {
        const auto v = s[start + k];
        switch (v.origin) {
        case Origin::User: res.words[k] = {WordSource::UserSGPR, v.bits}; break;
        case Origin::Root: res.words[k] = {WordSource::RootWord, v.bits, v.root}; break;
        case Origin::Literal: res.words[k] = {WordSource::Constant, v.bits}; break;
        case Origin::Divergent: return Error::Divergent;
        case Origin::Undefined: return Error::Uninitialized;
        case Origin::Dynamic: return Error::Unresolved;
        }
    }
    for (U k = 0; k < plan.resources.size(); ++k) {
        const auto& prev = plan.resources[k];
        if (prev.kind == kind && prev.word_count == count && prev.words == res.words) {
            index = k;
            return Error::None;
        }
    }
    if (plan.resources.size() >= kMaxResources) return Error::Complexity;
    index = static_cast<U>(plan.resources.size());
    plan.resources.push_back(res);
    return Error::None;
}

Error Offset(const State& s, U n, bool scalar, ResourceUse& use) {
    if (n >= kRegisters && (scalar || n < 128 || n > 208)) return Error::InvalidRegister;
    const auto value = Scalar(s, n, 0);
    if (value.origin == Origin::Undefined) return Error::Uninitialized;
    if (value.Known()) {
        if (value.bits > ~0u - use.offset_bytes) return Error::Overflow;
        use.offset_bytes += value.bits;
    } else {
        // Only the address displacement can be data dependent. The binding
        // itself has to agree on every incoming control-flow edge.
        use.offset_sgpr = n;
        use.dynamic = true;
    }
    return Error::None;
}
void Require(Resource& r, const ResourceUse& use) {
    r.min_bytes = std::max(r.min_bytes, std::uint64_t{use.offset_bytes} + use.width_bytes);
    r.dynamic |= use.dynamic;
    r.formatted |= use.formatted;
}

Error Read(State& s, const Instruction& i, ResourcePlan* plan, ResourceUse& u) {
    const bool buffer = i.opcode >= 8;
    if ((!buffer && i.opcode > 4) || i.opcode > 12) return Error::Unsupported;
    const U base = ((i.lo >> 9) & 63) * 2;
    const U dst = (i.lo >> 15) & 127;
    const U count = 1u << (i.opcode & 7);
    if (base > kRegisters - (buffer ? 4 : 2) || dst > kRegisters - count ||
        dst % std::min(count, 4u)) return Error::InvalidRegister;
    u.width_bytes = count * 4;
    // The literal escape extends the immediate DWORD field. It does not
    // denote an SGPR supplying a byte offset. Check before converting.
    if ((i.lo & 256) || (i.lo & 255) == 255) {
        const U dword = (i.lo & 256) ? (i.lo & 255) : i.hi;
        if (dword > (~0u / 4)) return Error::Overflow;
        u.offset_bytes = dword * 4;
    } else if (auto e = Offset(s, i.lo & 255, true, u); e != Error::None) {
        if (plan) return e;
        u.dynamic = true;
    }
    u.offset_bytes &= ~3u;
    if (u.offset_bytes > ~0u - (u.width_bytes - 1)) return Error::Overflow;
    const auto a = s[base], b = s[base + 1];
    const bool root = !buffer && a.origin == Origin::User && b.origin == Origin::User &&
                      !(a.bits & 1u) && b.bits == a.bits + 1;
    if (plan) {
        if (auto e = Capture(s, buffer ? Kind::Buffer : Kind::RootMemory, base,
                             buffer ? 4 : 2, *plan, u.resource); e != Error::None) return e;
        if (!buffer && !root) return Error::Unresolved;
        Require(plan->resources[u.resource], u);
    }
    for (U k = 0; k < count; ++k) {
        s[dst + k] = root && !u.dynamic
            ? Value{Origin::Root, u.offset_bytes / 4 + k, a.bits} : Dynamic;
    }
    return Error::None;
}

Error VectorRead(const State& s, const Instruction& i, ResourcePlan& plan, ResourceUse& u) {
    const U base = ((i.hi >> 16) & 31) * 4, op = i.opcode;
    if (i.format == Format::Mimg) {
        const bool sampler = op >= 32 && op <= 96;
        if (!sampler && op != 0 && op != 1 && op != 14) return Error::Unsupported;
        const U count = (i.lo & (1u << 15)) ? 4 : 8;
        if (auto e = Capture(s, Kind::Image, base, count, plan, u.resource); e != Error::None) return e;
        if (sampler) return Capture(s, Kind::Sampler, ((i.hi >> 21) & 31) * 4, 4, plan, u.sampler);
        return Error::None;
    }
    if (i.lo & ((1u << 15) | (1u << 16))) return Error::Unsupported;
    if (op <= 3) u.formatted = true;
    else if (op >= 8 && op <= 15) {
        constexpr U bytes[] = {1, 1, 2, 2, 4, 8, 16, 12};
        u.width_bytes = bytes[op - 8];
    } else return Error::Unsupported;
    u.vector_offset = (i.lo >> 12) & 1;
    u.vector_index = (i.lo >> 13) & 1;
    u.dynamic = u.vector_offset || u.vector_index;
    u.offset_bytes = i.lo & 4095;
    if (auto e = Offset(s, i.hi >> 24, false, u); e != Error::None) return e;
    if (u.width_bytes && u.offset_bytes > ~0u - (u.width_bytes - 1)) return Error::Overflow;
    if (auto e = Capture(s, Kind::Buffer, base, 4, plan, u.resource); e != Error::None) return e;
    Require(plan.resources[u.resource], u);
    return Error::None;
}

struct Block {
    U start{}, end{}, target{kNoResource};
    State state{};
    bool fallthrough{}, seen{}, pending{};
};

bool Branch(const Instruction& i) {
    return i.format == Format::Sopp && (i.opcode == 2 || (i.opcode >= 4 && i.opcode <= 9));
}
bool Stop(const Instruction& i) { return i.format == Format::Sopp && i.opcode == 1; }
std::int64_t Target(const Instruction& i) {
    return static_cast<std::int64_t>(i.pc) + 1 + static_cast<std::int16_t>(i.lo);
}
ResourcePlan Failure(Error e, U pc) {
    ResourcePlan plan;
    plan.error = e;
    plan.error_pc = pc;
    return plan;
}
} // namespace

ResourcePlan AnalyzeResources(std::span<const U> code, std::span<const Instruction> ins, unsigned users) {
    return detail::AnalyzeLaneResources(code, ins, users, {});
}

ResourcePlan detail::AnalyzeFragmentPrefixLaneResources(std::span<const U> code,
                                                       std::span<const Instruction> ins, unsigned users) {
    if (users > 16 || code.empty() || code.size() > kMaxWords || ins.empty() || ins.size() > code.size())
        return Failure(Error::BadInput, 0);
    State scalar{};
    for (U i = 0; i < users; ++i) scalar[i] = {Origin::User, i};
    std::array<RestoredWord, 64> saves{};
    std::bitset<64> written;
    std::vector<RestoredWord> restores(ins.size());
    U bank = kNoResource, last_save = 0;
    bool prefix = true, recovered = false;
    for (std::size_t n = 0; n < ins.size(); ++n) {
        const auto& i = ins[n];
        if (Branch(i) || Stop(i)) prefix = false;
        if (Branch(i) && bank != kNoResource && Target(i) <= last_save)
            return Failure(Error::Unresolved, i.pc);
        if (i.format == Format::Vop2 && (i.opcode == 1 || i.opcode == 2)) {
            const auto v = DecodeVector(i);
            if (!v || i.words != 1) return Failure(Error::Unresolved, i.pc);
            const bool write = i.opcode == 2;
            const U lane = v->src[1] - 128u;
            const U reg = write ? v->dst : v->src[0];
            const U sgpr = write ? v->src[0] : v->dst;
            if (lane >= saves.size() || reg < 256 || sgpr >= kRegisters ||
                (write ? v->form != VectorForm::WriteLane : v->form != VectorForm::ReadLane))
                return Failure(Error::Unresolved, i.pc);
            if (write) {
                if (!prefix || (bank != kNoResource && bank != reg))
                    return Failure(Error::Unresolved, i.pc);
                written.set(lane);
                bank = reg;
                last_save = i.pc;
                const auto& src = scalar[sgpr];
                saves[lane] = src.origin == Origin::Root ? RestoredWord{src.root, src.bits} : RestoredWord{};
                continue;
            }
            if (reg != bank || !written[lane]) return Failure(Error::Unresolved, i.pc);
            if (saves[lane].root != kNoSgpr) {
                restores[n] = saves[lane];
                recovered = true;
                if (prefix) scalar[sgpr] = Value{Origin::Root, saves[lane].offset, saves[lane].root};
                continue;
            }
        }
        if (!prefix) continue;
        ResourceUse ignored;
        const auto error = i.format == Format::Smrd ? Read(scalar, i, nullptr, ignored) : Update(scalar, i);
        if (error != Error::None) return Failure(error, i.pc);
    }
    if (!recovered) return Failure(Error::Unresolved, 0);
    return AnalyzeLaneResources(code, ins, users, restores);
}

ResourcePlan detail::AnalyzeLaneResources(std::span<const U> code, std::span<const Instruction> ins,
                                          unsigned users, std::span<const RestoredWord> restores, bool packed_quad_stores) {
    if (!restores.empty() && restores.size() != ins.size()) return Failure(Error::BadInput, 0);
    const auto update = [&](State& state, U index) {
        const auto& i = ins[index];
        if (restores.empty() || restores[index].root == kNoSgpr) return Update(state, i);
        const auto [root, offset] = restores[index];
        const U dst = (i.lo >> 17) & 255;
        if (i.format != Format::Vop2 || i.opcode != 1 || i.words != 1 || !(i.lo & 256) ||
            ((i.lo >> 9) & 255) - 128u >= 64u || dst >= kRegisters ||
            root >= users || (root & 1) || root + 1 >= users || offset >= 0x40000000u)
            return Error::BadInput;
        return Set(state, dst, Value{Origin::Root, offset, root});
    };
    if (users > 16 || code.empty() || code.size() > kMaxWords || ins.empty() || ins.size() > code.size())
        return Failure(Error::BadInput, 0);
    std::vector<U> at(code.size(), kNoResource);
    std::vector<bool> leader(ins.size());
    leader[0] = true;
    U pc = 0;
    for (U j = 0; j < ins.size(); ++j) {
        const auto& i = ins[j];
        const auto fresh = Decode(code, pc);
        if (!fresh || i.pc != pc || i.lo != fresh->lo || i.hi != fresh->hi ||
            i.opcode != fresh->opcode || i.format != fresh->format || i.words != fresh->words)
            return Failure(Error::BadInput, pc);
        at[pc] = j;
        pc += i.words;
        if ((Stop(i) || Branch(i)) && j + 1 < ins.size()) leader[j + 1] = true;
    }
    if (pc != code.size()) return Failure(Error::BadInput, pc);
    for (const auto& i : ins) {
        if (!Branch(i)) continue;
        const auto dest = Target(i);
        if (dest < 0 || dest >= static_cast<std::int64_t>(code.size()) ||
            at[static_cast<U>(dest)] == kNoResource) return Failure(Error::BadControlFlow, i.pc);
        leader[at[static_cast<U>(dest)]] = true;
    }
    const auto count = static_cast<U>(std::count(leader.begin(), leader.end(), true));
    if (count > kMaxBlocks) return Failure(Error::Complexity, 0);
    std::vector<Block> blocks;
    blocks.reserve(count);
    std::vector<U> owner(ins.size());
    for (U j = 0; j < ins.size(); ++j) {
        if (leader[j]) {
            if (!blocks.empty()) blocks.back().end = j;
            blocks.emplace_back().start = j;
        }
        owner[j] = static_cast<U>(blocks.size() - 1);
    }
    blocks.back().end = static_cast<U>(ins.size());
    for (auto& b : blocks) {
        const auto& last = ins[b.end - 1];
        b.fallthrough = !Stop(last) && !(Branch(last) && last.opcode == 2);
        if (Branch(last)) b.target = owner[at[static_cast<U>(Target(last))]];
    }
    std::deque<U> work;
    auto distribute = [&](U n, const State& s) {
        auto& b = blocks[n];
        bool changed = !b.seen;
        if (!b.seen) {
            b.state = s;
            b.seen = true;
        } else {
            for (U k = 0; k < kRegisters; ++k) {
                const Value merged = Meet(b.state[k], s[k]);
                changed |= merged != b.state[k];
                b.state[k] = merged;
            }
        }
        if (changed && !b.pending) {
            b.pending = true;
            work.push_back(n);
        }
    };
    State initial{};
    for (U k = 0; k < users; ++k) initial[k] = {Origin::User, k};
    distribute(0, initial);

    // Reach a fixpoint before recording any descriptor. A backedge may
    // change the provenance at an instruction visited on the first pass.
    U steps = 0;
    while (!work.empty()) {
        const U n = work.front();
        work.pop_front();
        auto& b = blocks[n];
        b.pending = false;
        State s = b.state;
        for (U j = b.start; j < b.end; ++j) {
            const auto& i = ins[j];
            if (++steps > 16 * kMaxWords) return Failure(Error::Complexity, i.pc);
            ResourceUse dummy;
            const auto e = i.format == Format::Smrd ? Read(s, i, nullptr, dummy) : update(s, j);
            if (e != Error::None) return Failure(e, i.pc);
        }
        if (b.target != kNoResource) distribute(b.target, s);
        if (b.fallthrough) {
            if (n + 1 == blocks.size()) return Failure(Error::BadControlFlow, ins.back().pc);
            distribute(n + 1, s);
        }
    }
    const bool terminates = std::any_of(blocks.begin(), blocks.end(), [&](const auto& b) {
        return b.seen && Stop(ins[b.end - 1]);
    });
    if (!terminates) return Failure(Error::BadControlFlow, ins.back().pc);
    ResourcePlan plan;
    plan.resources.reserve(std::min<std::size_t>(ins.size(), 40));
    plan.uses.resize(ins.size());
    for (const auto& b : blocks) {
        if (!b.seen) continue;
        State s = b.state;
        for (U j = b.start; j < b.end; ++j) {
            const auto& i = ins[j];
            auto& u = plan.uses[j];
            u.reachable = true;
            Error e;
            if (i.format == Format::Smrd) e = Read(s, i, &plan, u);
            // The dedicated quad writer has already proved both stores and
            // maps them to a private per-patch Metal buffer, never a guest V#.
            else if (packed_quad_stores && i.format==Format::Mubuf && (i.opcode==29 || i.opcode==30))
                e = update(s, j);
            else if (i.format == Format::Mimg || i.format == Format::Mubuf) e = VectorRead(s, i, plan, u);
            else e = update(s, j);
            if (e != Error::None) return Failure(e, i.pc);
        }
    }
    return plan;
}
} // namespace armgt::direct
