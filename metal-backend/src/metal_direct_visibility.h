#pragma once

#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace armgt::metal::visibility {

using U = std::uint32_t;
using Text = std::string;
using F = direct::Format;
using Op = direct::Instruction;
constexpr U a = 16, b = 80;
constexpr U vcc = 106, exec = 126, zero = 128, one = 129, v = 256;

// Match the *operations* crossing the wave boundary before replacing them
// with threadgroup operations. The two 32-lane SIMD groups on Apple GPUs
// do not individually implement the guest's 64-lane ballots or scans.
class Match {
    std::span<const Op> ops;

    bool Take(F kind, U opcode, U fields, U mask, U high = 0) {
        if (ops.empty()) return false;
        const auto& i = ops.front();
        if (i.format != kind || i.opcode != opcode || (i.lo & mask) != fields ||
            i.hi != high || i.words != (kind == F::Vop3 || kind == F::Mubuf || kind == F::Ds ? 2 : 1))
            return false;
        ops = ops.subspan(1);
        return true;
    }
    bool S1(U op, U dst, U x) { return Take(F::Sop1, op, dst << 16 | x, 0x7f00ff); }
    bool S2(U op, U dst, U x, U y) { return Take(F::Sop2, op, dst << 16 | y << 8 | x, 0x7fffff); }
    bool Branch(U op, U pc) {
        return !ops.empty() && Take(F::Sopp, op, (pc - ops.front().pc - 1) & 65535, 65535);
    }
    bool Wait() { return Take(F::Sopp, 12, 0, 0); }
    bool Load(U op, U dst, U offset) { return Take(F::Smrd, op, dst << 15 | 256 | offset, 0x3fffff); }
    bool Move(U dst, U x) { return Take(F::Vop1, 1, dst << 17 | x, 0x1fe01ff); }
    bool V2(U op, U dst, U x, U y) { return Take(F::Vop2, op, dst << 17 | y << 9 | x, 0x1ffffff); }
    bool Compare(U op, U x, U y) { return Take(F::Vopc, op, y << 9 | x, 0x1ffff); }
    bool V3(U op, U dst, U x, U y, U z = 0) {
        return Take(F::Vop3, op, dst, 0x1ffff, z << 18 | y << 9 | x);
    }
    bool Record(U op, U s, U data, U idx, U offset = 0, bool glc = false) {
        return Take(F::Mubuf, op, 0x2000 | (glc ? 0x4000 : 0) | offset, 0x3ffff,
                    0x80000000u | ((s / 4) << 16) | data << 8 | idx);
    }
    bool End() { return Take(F::Sopp, 1, 0, 65535) && ops.empty(); }

public:
    explicit Match(std::span<const Op> instructions) : ops(instructions) {}

    bool Prefix() {
        // Global ID, lane bits 0..5, block count = ceil(count / 64).
        if (!S2(30, vcc, 2, 134) || !V2(37, 0, vcc, 0) || !Compare(212, 192, 0) ||
            !Branch(8, 102) || !V3(328, 1, v, 130, one) || !Load(0, 10, 8) ||
            !V3(328, 2, v, 131, one) || !Wait() || !S2(2, vcc, 10, 191) ||
            !S2(32, 11, vcc, 134) || !V3(328, 3, v, 132, one) ||
            !V3(328, 4, v, 133, one) || !V2(27, 5, one, 0) ||
            !V3(328, 6, v, one, one) || !S1(3, 12, zero) || !Move(7, zero)) return false;

        // Each in-range lane reads a count. Only lane zero has the carry.
        if (!S2(30, vcc, 12, 134) || !V3(349, 8, vcc, zero, v) ||
            !Take(F::Sopc, 4, 11u << 8 | 12u, 65535) || !Compare(196, 10, 8) ||
            !Branch(4, 102) || !Move(9, zero) || !S1(36, 2, vcc) ||
            !Branch(8, 38) || !Load(2, 4, 21) || !Wait() || !Record(12, 4, 9, 8) ||
            !Wait() || !V2(37, 9, v + 9, 7) || !S1(4, exec, 2)) return false;

        // Five DS_SWIZZLE stages, then add lane 31 to the high half.
        constexpr U bits[] = {5, 6, 1, 2, 3};
        for (U i = 0; i < 5; ++i) {
            if (!Take(F::Ds, 53, 30u << i, 0x3ffff, 10u << 24 | 9u) ||
                !V3(197, 2, zero, v + bits[i]) || !Wait() ||
                !V2(37, 10, v + (i ? 10 : 9), i ? 9 : 10) ||
                !V3(256, 9, v + 9, v + 10, 2)) return false;
        }
        // Increment the index, write y except out of bounds, carry lane
        // 63 to lane zero, repeat. Element zero's y is NOT overwritten.
        return V2(1, vcc, v + 9, 159) && V2(37, 10, vcc, 9) && V2(34, 8, one, 8) &&
               Compare(197, zero, 4) && V3(196, 2, 10, v + 8) && V2(0, 9, v + 9, 10) &&
               S1(36, vcc, 2) && Branch(8, 94) && Load(2, 4, 21) && Wait() &&
               V3(212, 2, 6, v + 8) && Record(28, 4, 9, 8, 4) && S1(4, exec, vcc) &&
               Compare(194, zero, 0) && S1(36, 2, vcc) && V2(1, vcc, v + 9, 191) &&
               Move(7, vcc) && S1(4, exec, 2) && S2(2, 12, 12, one) && Branch(2, 23) && End();
    }

    bool Reset() {
        // Global ID is group.x * 64 + lane. Sign matters for the dynamic
        // count, but the final V# record limit is an unsigned comparison.
        return Take(F::Smrd, 2, 8u << 15 | 3u << 8 | 12, 0x3fffff) &&
               S2(30, vcc, 4, 134) && Wait() &&
               Take(F::Smrd, 10, 4u << 15 | 9u << 8, 0x3fffff) &&
               V3(349, 0, vcc, zero, v) && Wait() &&
               Take(F::Smrd, 8, 5u << 8, 0x3fffff) && Wait() &&
               Compare(148, 0, 0) && Branch(8, 29) &&
               Take(F::Smrd, 10, 4u << 15 | 9u << 8 | 4, 0x3fffff) && Wait() &&
               Record(12, 4, 1, 0) && Wait() && Compare(149, zero, 1) &&
               Branch(8, 29) && Move(1, zero) &&
               Take(F::Smrd, 2, 3u << 8 | 16, 0x3fffff) && Wait() &&
               Load(10, 0, 0) && Wait() && V3(212, 4, 2, v) &&
               Record(28, 0, 1, 0) && End();
    }

    bool BatchPrefix() {
        // The two descriptor arrays live behind the indirect SRT's V# entries.
        const auto load = [&](U op, U dst, U base, U offset) {
            return Take(F::Smrd, op, dst << 15 | base << 8 | 256 | offset, 0x3fffff);
        };
        const auto test = [&](U op, U x, U y) {
            return Take(F::Sopc, op, y << 8 | x, 65535);
        };
        const auto scan = [&] {
            constexpr U bits[] = {5, 6, 1, 2, 3};
            for (U j = 0; j < 5; ++j) {
                U in = j ? 9 : 8, out = j ? 10 : 9;
                if (!Take(F::Ds, 53, 30u << j, 0x3ffff, out << 24 | in) ||
                    !V3(197, 30, zero, v + bits[j]) || !Wait() ||
                    !V2(37, out, v + out, in) || !V3(256, 9, v + in, v + out, 30)) return false;
            }
            return V2(1, vcc, v + 9, 159) && V2(37, 10, vcc, 9) &&
                   Compare(197, zero, 4) && V2(0, 9, v + 9, 10);
        };
        // One wave. The first lane initializes offsets[0]. The remaining
        // scalar loads give the record count and the maximum output budget.
        if (!load(3, 8, 2, 12) || !S2(30, vcc, 4, 134) || !V3(349, 0, vcc, zero, v) ||
            !Wait() || !load(11, 0, 8, 0) || !V3(197, 24, zero, v) || !S1(8, vcc, 24) ||
            !Wait() || !load(9, 26, 0, 0) || !load(10, 8, 8, 8) || !load(11, 16, 12, 0) ||
            !S1(36, vcc, vcc) || !Branch(8, 23) || !Move(1, zero) || !Wait() ||
            !V3(212, 28, 18, v + 1) || !Record(28, 16, 1, 1) || !S1(4, exec, vcc)) return false;
        for (U j = 1; j <= 4; ++j) if (!V3(328, j, v, one + j, one)) return false;
        if (!V2(27, 5, one, 0) || !V3(328, 6, v, one, one) ||
            !S1(3, 35, zero) || !S1(3, 36, zero) || !S1(3, 34, zero) || !Wait()) return false;
        // count[i] = sizes[indices[i]]. Run a second scan if this block
        // exceeds the cap: overflowing records are discarded, not truncated.
        if (!test(4, 35, 26) || !S2(11, 28, exec, zero) || !test(6, zero, 36) ||
            !S2(11, vcc, exec, zero) || !S2(15, 28, vcc, 28) || !V3(349, 7, 35, zero, v) ||
            !S1(4, vcc, 28) || !V3(132, 28, 26, v + 7) || !Branch(6, 179) ||
            !Move(8, zero) || !S1(36, vcc, 28) || !Branch(8, 58) ||
            !Record(12, 4, 8, 7) || !Wait() || !Record(12, 8, 8, 8) || !S1(4, exec, vcc) ||
            !Wait() || !scan() || !V3(349, 10, 34, zero, v + 9) || !V2(1, 37, v + 9, 191) ||
            !Compare(129, 27, 10) || !V3(256, 8, v + 8, zero, vcc) ||
            !S2(2, vcc, 34, 37) || !test(2, vcc, 27) || !S2(10, 36, one, zero) ||
            !test(2, vcc, 27) || !Branch(4, 160) || !scan() || !V2(1, 37, v + 9, 191)) return false;
        // Store the clipped counts and exclusive ends, then clear the tail.
        if (!S1(36, 28, 28) || !Branch(8, 175) || !V3(349, 9, 34, zero, v + 9) ||
            !V2(34, 10, one, 7) || !S1(4, 32, exec) || !V3(212, 30, 22, v + 7) ||
            !Record(28, 20, 8, 7) || !S1(4, exec, 32) || !V3(212, 30, 18, v + 10) ||
            !Record(28, 16, 9, 10) || !S1(4, exec, 28) || !S2(2, 35, 35, 192) ||
            !S2(2, 34, 34, 37) || !Branch(2, 38) || !S1(4, 4, exec) ||
            !V2(37, 1, 35, 0) || !Compare(212, 26, 1) || !Branch(8, 200) ||
            !Move(2, zero) || !V2(34, 3, one, 1) || !Move(4, 34) ||
            !S1(4, 8, exec) || !V3(212, 6, 22, v + 1) || !Record(28, 20, 2, 1) ||
            !S1(4, exec, 8) || !S2(2, 35, 35, 192) || !S1(4, 8, exec) ||
            !V3(212, 6, 18, v + 3) || !Record(28, 16, 4, 3) || !S1(4, exec, 8) ||
            !Branch(2, 180) || !S1(4, exec, 4)) return false;
        // Lane zero publishes total and a five-word indexed draw.
        if (!S1(8, vcc, 24) || !S1(36, vcc, vcc) || !Branch(8, 228) || !Move(0, 34) ||
            !load(8, 8, 0, 2) || !load(11, 0, 12, 8) || !S2(38, vcc, 34, 134) ||
            !Wait() || !Move(8, 8)) return false;
        for (U j = 1; j <= 3; ++j) if (!Move(j, zero)) return false;
        return Move(9, 8) && Move(4, vcc) && Move(5, one) && Move(6, zero) && Move(7, zero) &&
               Record(30, 0, 0, 8) && Record(30, 4, 4, 9) && Move(0, 8) &&
               Move(1, zero) && V3(212, 0, 6, v) && Record(28, 4, 1, 0, 16) && End();
    }

    bool Compact() {
        // Partition active lanes by v19. First lane atomically reserves
        // popcount(mask) records; both MBCNT halves supply rank in group.
        return Branch(8, 902) && Move(20, zero) && S1(4, 2, exec) && S1(20, 14, 2) &&
               V2(1, 15, v + 19, 14) && V3(194, 8, 15, v + 19) &&
               S1(36, 10, 8) && Branch(8, 894) && S2(31, vcc, one, 14) &&
               S1(36, 12, vcc) && Branch(8, 887) && Move(0, 15) && Load(2, 4, 21) &&
               S1(16, vcc, 8) && Move(20, vcc) && Wait() && Record(50, 4, 20, 0, 0, true) &&
               Wait() && V2(1, vcc, v + 20, 14) && S1(4, exec, 12) &&
               V3(292, 0, 9, zero) && V2(35, 0, 8, 0) && V2(37, 20, vcc, 0) &&
               S2(21, 2, 2, 8) && S2(15, 2, 2, 2) && S1(4, exec, 10) &&
               Branch(5, 871) && Load(2, 0, 17) && Wait() && Record(29, 0, 19, 24) && End();
    }
};

// For the bounded table a serial carry avoids five shared-memory exchanges
// per 64 records. Integer addition wraps identically across block boundaries.
constexpr auto kPrefix = R"MSL(
    if (group.x != 0u || lane != 0u) return;
    uint sum = 0u;
    for (uint i = 1u; i < u[24]; ++i) {
        sum += b1[(i - 1u) * 2u];
        b1[i * 2u + 1u] = sum;
    }
)MSL";

constexpr auto kCompact = R"MSL(
    threadgroup uint keys[64], bases[64];
    keys[lane] = key;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint leader = lane, rank = 0;
    if (key < u[39]) {
        for (uint i = 0; i < lane; ++i) {
            if (keys[i] == key) { leader = min(i, leader); ++rank; }
        }
        if (leader == lane) {
            uint total = 1;
            for (uint i = lane + 1; i < 64; ++i) total += uint(keys[i] == key);
            bases[lane] = atomic_fetch_add_explicit(b4 + 2u * key, total, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (visible && row < u[35]) {
        b3[2u * row] = key;
        b3[2u * row + 1u] = (key < u[39] ? bases[leader] : 0u) + rank;
    }
)MSL";

// Flat offsets are in dwords. The two tables carry direct V# descriptors;
// no nested guest pointer loads are admitted. The optional remap buffer at
// b+12 is dead only while the live b+20 specialization stays zero.
struct Slot { U offset, stride; bool writable = false; };
constexpr Slot kCounters{a + 21, 8, true};
constexpr Slot kCull[] = {
    {a, 128}, {a + 4, 4}, {a + 17, 8, true}, kCounters,
    {a + 25, 64}, {b, 4}, {b + 4, 4}, {b + 8, 4}
};

inline bool Layout(std::span<const U> u, bool cull) {
    if (u.size() != (cull ? b + 22 : a + 25) ||
        !u[a + 8] || u[a + 8] > 65535 || u[a + 8] > u[a + 23]) return false;
    if (!cull) return true;
    const auto objects = u[b + 18];
    return objects && objects <= u[b + 2] && objects <= u[b + 10] &&
           u[b + 16] == 36 && objects <= u[b + 6] / 36 &&
           objects <= u[a + 19] && u[b + 17] <= u[a + 19] - objects &&
           u[b + 19] == 1 && !u[b + 20] && u[b + 21] == ~0u &&
           u[a + 9] == 1 && u[a + 29] == 1 && u[a + 27] >= u[a + 29] &&
           u[a + 50] >= 1 && u[a + 50] <= 4;
}

inline bool Header(const Op& i) {
    // Program-length marker in VCC_HI. Both kernels overwrite VCC before
    // using it. No data/control dependency on the literal.
    return i.pc == 0 && i.format == F::Sop1 && i.opcode == 3 && i.words == 2 &&
           ((i.lo >> 16) & 127) == vcc + 1 && (i.lo & 255) == 255;
}

inline bool Prefix(const direct::Program& p) {
    return p && p.loops == 1 && !p.instructions.empty() && Header(p.instructions[0]) &&
           Match(std::span(p.instructions).subspan(1)).Prefix();
}

// Batch generation uses exactly two bounded descriptor tables, not
// arbitrary follow-on pointers. Offsets are in dwords in the flat SRT.
inline constexpr U batchInputs = a + 20, batchOutputs = batchInputs + 12;
inline constexpr U batchWords = batchOutputs + 16;
inline constexpr Slot kBatch[] = {
    {batchInputs, 16}, {batchInputs + 4, 4}, {batchInputs + 8, 4},
    {batchOutputs, 4, true}, {batchOutputs + 4, 4, true},
    {batchOutputs + 8, 16, true}, {batchOutputs + 12, 20, true},
};

inline constexpr U resetOutputs = batchInputs + 8, resetWords = resetOutputs + 4;
inline constexpr Slot kReset[] = {{batchInputs, 16}, {batchInputs + 4, 4}, {resetOutputs, 4, true}};

inline bool Reset(const direct::Program& p) {
    return p && !p.loops && !p.instructions.empty() && Header(p.instructions[0]) &&
           Match(std::span(p.instructions).subspan(1)).Reset();
}

// This is not a buffer clear: records outside the signed length and
// records whose dirty bit is zero must retain the previous wave's count.
inline constexpr auto kResetCounts = R"MSL(
    uint index = (group.x << 6u) + lid.x;
    if (index < 96u && int(index) < as_type<int>(b1[0]) && b2[index] != 0u)
        b3[index] = 0u;
)MSL";

inline bool BatchPrefix(const direct::Program& p) {
    return p && p.loops == 2 && !p.instructions.empty() && Header(p.instructions[0]) &&
           Match(std::span(p.instructions).subspan(1)).BatchPrefix();
}

// A single carry per lane block reproduces both prefix scans, including
// the second, clipped scan when the first block sum exceeds the budget.
inline constexpr auto kBatchPrefix = R"MSL(
    if (lane != 0u || any(group != uint3(0u))) return;
    uint n = b1[0], cap = b1[1], index = b1[2];
    if (n > 96u) return;
    b4[0] = 0u;
    uint total = 0u;
    bool clipped = false;
    for (uint block = 0u; block < n; block += 64u) {
        uint end = min(n, block + 64u);
        uint base = total, trial = base;
        for (uint i = block; i < end; ++i) {
            uint key = i < u[42] ? b2[i] : 0u;
            uint nitems = clipped || key >= u[46] ? 0u : b3[key];
            trial += nitems;
            if (as_type<int>(trial) > as_type<int>(cap)) nitems = 0u;
            b5[i] = nitems;
            b4[i + 1u] = trial;
        }
        if (!clipped && as_type<int>(trial) > as_type<int>(cap)) {
            clipped = true;
            trial = base;
            for (uint i = block; i < end; ++i) {
                trial += b5[i];
                b4[i + 1u] = trial;
            }
        }
        total = trial;
    }
    if (index < u[58]) {
        b6[index * 4u] = total;
        b6[index * 4u + 1u] = 0u;
        b6[index * 4u + 2u] = 0u;
        b6[index * 4u + 3u] = 0u;
    }
    if (index < u[62]) {
        b7[index * 5u] = total * 6u;
        b7[index * 5u + 1u] = 1u;
        b7[index * 5u + 2u] = 0u;
        b7[index * 5u + 3u] = 0u;
        b7[index * 5u + 4u] = 0u;
    }
)MSL";

class Cull {
    Text body;
    std::array<U, 32> provenance{};
    U stores{}, resources{}, loops{}, branches{};
    bool good = true;

    static Text Num(U n) { return std::to_string(n) + "u"; }
    static Text Sub(U n) { return "[" + std::to_string(n) + "]"; }

    Text Reg(U x) {
        if (x == exec) return "active";
        if (x == vcc) return "cc";
        if (x < 32) return "s" + Sub(x);
        if (x >= v && x < v + 48) return "r" + Sub(x - v);
        good = false;
        return {};
    }
    Text Read(U x, const Op& i) {
        if (x >= 128 && x <= 192) return Num(x - 128);
        if (x >= 193 && x <= 208) return Num(192u - x);
        if (x == 255 && i.words == 2) return Num(i.hi);
        return Reg(x);
    }
    Text Write(U x) {
        if (x < 32) provenance[x] = 0;
        if (x < 2) good = false;
        return Reg(x);
    }
    bool ScalarLoad(const Op& i) {
        if (i.opcode > 4 || !(i.lo & 256)) return false;
        const U src = (i.lo >> 8) & 126, dst = (i.lo >> 15) & 127;
        const U offset = i.lo & 255, width = 1u << i.opcode;
        if ((src != 0 && src != 2) || dst < 2 || dst + width > 32 ||
            (src && i.pc > 191) || offset + width > (src ? 22u : 55u)) return false;
        for (U j = 0; j < width; ++j) {
            const U word = (src ? b : a) + offset + j;
            provenance[dst + j] = word;
            body += Reg(dst + j) + "=u" + Sub(word) + ";\n";
        }
        return true;
    }
    bool Scalar(const Op& i) {
        const U dst = (i.lo >> 16) & 127;
        const Text x = Read(i.lo & 255, i);
        if (i.format == F::Sop1) {
            if (i.opcode == 36) {
                // Source and destination can both be VCC. Save before update.
                body += "{uint old=active;active=uint(active&&" + x + ");" + Write(dst) + "=old;}\n";
                return true;
            }
            if (i.opcode != 3 && i.opcode != 4) return false;
            body += Write(dst) + "=" + x + ";\n";
            return true;
        }
        const Text y = Read((i.lo >> 8) & 255, i);
        if (i.format == F::Sopc) {
            switch (i.opcode) {
            case 3: body += "scc=as_type<int>(" + x + ")>=as_type<int>(" + y + ");\n"; break;
            case 6: body += "scc=" + x + "==" + y + ";\n"; break;
            case 7: body += "scc=" + x + "!=" + y + ";\n"; break;
            case 8: body += "scc=" + x + ">" + y + ";\n"; break;
            default: return false;
            }
            return true;
        }
        const Text out = Write(dst) + "=";
        switch (i.opcode) {
        case 2: body += out + x + "+" + y + ";\n"; break;
        case 10: case 11: body += out + "scc?" + x + ":" + y + ";\n"; break;
        case 15: body += out + x + "&" + y + ";\n"; break;
        case 21: body += out + x + "^" + y + ";\n"; break;
        case 30: body += out + x + "<<(" + y + "&31u);\n"; break;
        default: return false;
        }
        return true;
    }
    bool Vector(const Op& i) {
        const auto inst = direct::DecodeVector(i);
        if (!inst || inst->form != direct::VectorForm::Normal) return false;
        std::array<Text, 3> args;
        for (U j = 0; j < inst->count; ++j) args[j] = Read(inst->src[j], i);
        const auto expr = direct::EmitVector(i, args,
            inst->mask_src == 65535 ? Text{} : "(" + Reg(inst->mask_src) + "!=0u)");
        if (expr.value.empty() != (inst->dst == 65535) ||
            expr.mask.empty() != (inst->mask_dst == 65535)) return false;
        body += "{";
        if (!expr.value.empty()) body += "uint val=" + expr.value + ";";
        if (!expr.mask.empty()) body += "bool pred=" + expr.mask + ";";
        if (!expr.value.empty()) body += Write(inst->dst) + "=val;";
        if (!expr.mask.empty()) body += Write(inst->mask_dst) + "=uint(pred);";
        if (inst->writes_exec) body += "active=uint(active&&pred);";
        body += "}\n";
        return true;
    }
    bool Memory(const Op& i) {
        const U descriptor = ((i.hi >> 16) & 31) * 4;
        const U idx = i.hi & 255, data = (i.hi >> 8) & 255, off = i.lo & 4095;
        if ((i.hi >> 21) != (128u << 3) || (i.lo & 0x3f003) != 0x2000 ||
            descriptor + 4 > provenance.size() || idx >= 48) return false;
        const U offset = provenance[descriptor];
        for (U j = 1; j < 4; ++j) if (provenance[descriptor + j] != offset + j) return false;
        if (offset == b + 12) return i.pc == 38 && i.opcode == 12; // specialized out
        const auto at = std::ranges::find(kCull, offset, &Slot::offset);
        if (at == std::end(kCull)) return false;
        const U slot = U(at - kCull) + 1;
        resources |= 1u << (slot - 1);
        const U width = i.opcode == 29 ? 2 : i.opcode - 11;
        if (width < 1 || width > 4 || off + width * 4 > at->stride ||
            data + width > 48 || at->writable != (i.opcode == 29)) return false;
        // Capture the index before a load can clobber its own VGPR.
        body += "{uint idx=" + Reg(v + idx) + ";";
        const Text valid = "idx<u" + Sub(offset + 2);
        for (U j = 0; j < width; ++j) {
            const auto arg = Reg(v + data + j);
            const auto cell = "b" + std::to_string(slot) + "[idx*" + Num(at->stride / 4) +
                              "+" + Num(off / 4 + j) + "]";
            if (at->writable) {
                if (offset != a + 17 || idx != 24 || off || data ||
                    (i.pc != 848 && i.pc != 865)) return false;
                body += "if (" + valid + ") " + cell + "=" + arg + ";";
            } else {
                body += arg + "=" + valid + "?" + cell + ":0u;";
            }
        }
        stores += at->writable;
        body += "}\n";
        return true;
    }
    bool Branch(const Op& i, const direct::Control& step) {
        using Action = direct::FlowAction;
        if (i.opcode == 12) return step.action == Action::Execute;
        // Only these structured EXECZ/SCC diamonds and three bounded loops
        // precede the ballot. No cross-lane operation is legal in this part.
        struct Edge { U pc, op, target; };
        static constexpr Edge edges[] = {
            {7,8,902},{13,5,18},{21,4,27},{26,2,31},{35,4,40},
            {70,4,104},{95,8,102},{103,2,123},{115,8,122},{127,4,154},
            {135,8,152},{138,8,152},{151,9,135},{153,2,186},
            {160,8,185},{163,8,185},{182,8,185},{184,2,160},
            {214,4,841},{261,8,840},{266,8,840},{350,8,840},{420,8,840},
            {490,8,840},{560,8,840},{630,8,840},{700,8,840},{770,8,840},
            {839,9,261},{843,8,850},{851,8,902},{860,8,867}
        };
        if (branches >= std::size(edges)) return false;
        const auto e = edges[branches++];
        if (i.pc != e.pc || i.opcode != e.op || (i.lo & 65535) != ((e.target - i.pc - 1) & 65535))
            return false;
        if (step.loop) {
            // At most four levels and one clip transform, with a final
            // iteration testing termination. Bound even malformed records.
            ++loops;
            body += "for (uint iter=0u;iter<5u;++iter) {\n";
        }
        switch (step.action) {
        case Action::SkipIf:
            body += i.opcode == 8 ? "if (active) {\n" :
                    i.opcode == 4 ? "if (scc) {\n" : "if (!scc) {\n";
            break;
        case Action::Else: body += "}else{\n"; break;
        case Action::BreakIf: body += "if (!active) break;\n"; break;
        case Action::BackEdge:
            if (i.opcode == 9) body += "if (!active) break;\n";
            body += "}\n"; break;
        default: return false;
        }
        return true;
    }

public:
    bool Translate(const direct::Program& p, Text& output, Text& error) {
        if (!p || p.loops != 4 || p.instructions.empty() || !Header(p.instructions[0])) return false;
        body = R"MSL(
    uint r[48]={}, s[32]={};
    uint active=1u, cc=0u, key=0xffffffffu, row=0u;
    bool scc=false, visible=false;
    r[0]=lane; s[4]=group.x;
)MSL";
        for (U j = 1; j < p.instructions.size(); ++j) {
            const auto& i = p.instructions[j];
            const auto& step = p.control[j];
            for (U k = 0; k < step.close; ++k) body += "}\n";
            if (i.pc == 868) {
                if (loops != 3 || branches != 32 || stores != 2 || resources != 0xf7 ||
                    !Match(std::span(p.instructions).subspan(j)).Compact()) return false;
                // All lanes must reach both barriers even when masked out.
                body += "if (active) { key=r[19]; row=r[24]; visible=true; }\n}\n}\n";
                body += kCompact;
                output = std::move(body);
                return true;
            }
            switch (i.format) {
            case F::Smrd: good &= ScalarLoad(i); break;
            case F::Sopp: good &= Branch(i, step); break;
            case F::Sopc: case F::Sop1: case F::Sop2: good &= Scalar(i); break;
            case F::Mubuf: good &= Memory(i); break;
            case F::Vop1: case F::Vop2: case F::Vop3: case F::Vopc: good &= Vector(i); break;
            default: return false;
            }
            if (!good) {
                error = "Unsupported visibility operation at " + std::to_string(i.pc);
                return false;
            }
        }
        return false;
    }
};

} // namespace armgt::metal::visibility
