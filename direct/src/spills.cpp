#include "spills.hpp"
#include "bindings.hpp"
#include "mask_coverage.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <utility>

namespace armgt::direct::lower {
namespace {

using F = Format;
using I = Instruction;
using Error = std::optional<SpillError>;

bool Is(const I& i, F f, U op) {
    return i.format == f && i.opcode == op;
}
bool Writes(const Operation& op, U r) {
    for (const auto& w : op.writes)
        if (w.dst == r)
            return true;
    return false;
}

template <class Visit> void Edges(const Program& p, U i, Visit visit) {
    const auto& ctrl = p.control[i];
    if (ctrl.action == FlowAction::End)
        return;
    visit(ctrl.target, true);
    if (ctrl.target != i + 1 && p.instructions[i].opcode != 2)
        visit(i + 1, false);
}

// Only three operations may construct a spill address. For wave lane L, the
// masked population counts sum to max(L-32,0) + min(L,32). Scaling by 4
// yields one unique dword in each 256-byte row. No branch or EXEC change
// may split this sequence or intervene before an access to its result.
struct Chain {
    enum Stage : unsigned char { Empty, High, Both, Scaled, Used };
    std::array<Stage, 256> stage{};
    U pending{};
    bool Clear() {
        if (pending)
            return false;
        stage.fill(Empty);
        return true;
    }
    bool Overwrite(U r) {
        if (stage[r] != Empty && stage[r] != Used)
            return false;
        stage[r] = Empty;
        return true;
    }
};

Error Addresses(const Program& p, std::vector<Operation>& ops, U vgprs, std::vector<U>& hidden,
                Registers& locals) {
    std::vector<bool> target(ops.size() + 1);
    for (U n = 0; n < ops.size(); ++n) {
        const U to = p.control[n].target;
        if (to != n + 1)
            target[to] = true;
    }
    Chain c;
    for (U n = 0; n < ops.size(); ++n) {
        const auto& ins = p.instructions[n];
        auto& op = ops[n];
        if (target[n] && !c.Clear())
            return SpillError{ins.pc, "split lane address"};
        // Legal encodings for MBCNT_HI(-1,0), MBCNT_LO(-1,tmp),
        // LSHLREV(2,tmp). No source modifiers, output modifiers or literals.
        if (Is(ins, F::Vop3, 292)) {
            const U r = ins.lo & 255;
            if (r >= vgprs || (ins.lo & 0x1ff00) || ins.hi != (193u | (128u << 9)) || !c.Overwrite(r))
                return SpillError{ins.pc, "unsafe high lane count"};
            c.stage[r] = Chain::High;
            ++c.pending;
            hidden[n] = vgpr + r;
            continue;
        }
        if (Is(ins, F::Vop2, 35)) {
            const U r = (ins.lo >> 17) & 255;
            if ((ins.lo & 511) != 193 || ((ins.lo >> 9) & 255) != r || c.stage[r] != Chain::High)
                return SpillError{ins.pc, "unsafe low lane count"};
            c.stage[r] = Chain::Both;
            hidden[n] = vgpr + r;
            continue;
        }
        if (Is(ins, F::Vop2, 36) || Is(ins, F::Vop3, 291))
            return SpillError{ins.pc, "unsupported lane count"};
        if (Is(ins, F::Vop2, 26)) {
            const U r = (ins.lo >> 17) & 255;
            if (c.stage[r] == Chain::Both && (ins.lo & 511) == 130 && ((ins.lo >> 9) & 255) == r) {
                c.stage[r] = Chain::Scaled;
                hidden[n] = vgpr + r;
                op = {};
                continue;
            }
        }
        if (ins.format == F::Ds && !IsQuadBroadcast(ins)) {
            U r = ins.hi & 255;
            if (c.stage[r] == Chain::Scaled) {
                --c.pending;
                c.stage[r] = Chain::Used;
            }
            if (c.stage[r] != Chain::Used || op.writes.size() != 1 || op.spill_source >= slots)
                return SpillError{ins.pc, "unproven lane address"};
            locals.set(spill + ((ins.lo >> 8) & 255));
        }
        for (const auto& w : op.writes) {
            if (w.dst < vgpr)
                continue;
            const auto r = w.dst - vgpr;
            // A register allocator can abandon a complete MBCNT pair
            // before the shift and reuse the temporary in a vector ALU
            // instruction. It is not a valid DS address. Keep both
            // definitions hidden so CheckVisibility still rejects any
            // use (including a read by this very overwrite).
            if (c.stage[r] == Chain::Both && op.writes.size() == 1 &&
                (ins.format == F::Vop1 || ins.format == F::Vop2 || ins.format == F::Vop3)) {
                c.stage[r] = Chain::Empty;
                --c.pending;
            } else if (!c.Overwrite(r)) {
                return SpillError{ins.pc, "overwritten lane address"};
            }
        }
        if ((p.control[n].action != FlowAction::Execute || Writes(op, exec) || Writes(op, exec + 1)) &&
            !c.Clear())
            return SpillError{ins.pc, "interrupted lane address"};
    }
    if (c.pending || locals.none())
        return SpillError{0, "no proven lane spill"};
    return std::nullopt;
}

bool FullSize(const I& ins) {
    // A 17-bit M0 size of 64 KiB, or an explicit all-bits unbounded size.
    if (Is(ins, F::Sop2, 36))
        return (ins.lo & 65535) == (129u | (144u << 8));
    return Is(ins, F::Sop1, 3) &&
           ((ins.lo & 255) == 193 || ((ins.lo & 255) == 255 && ins.hi == 0xffffffff));
}

// Propagate paths on which M0 might limit a lane access. A dominating safe
// definition ends a path. Every later unknown write starts a separate path.
Error CheckSize(const Program& p, const std::vector<Operation>& ops) {
    std::vector<bool> seen(ops.size());
    std::vector<U> work;
    const auto visit = [&](U n, bool) {
        if (n < ops.size() && !seen[n]) {
            seen[n] = true;
            work.push_back(n);
        }
    };
    visit(0, false);
    for (U n = 0; n < ops.size(); ++n)
        if (Writes(ops[n], 124) && !FullSize(p.instructions[n]))
            Edges(p, n, visit);
    while (!work.empty()) {
        const U n = work.back();
        work.pop_back();
        const auto& ins = p.instructions[n];
        if (ins.format == F::Ds && !IsQuadBroadcast(ins))
            return SpillError{ins.pc, "unknown M0 size"};
        if (!Writes(ops[n], 124))
            Edges(p, n, visit);
    }
    return std::nullopt;
}

// The tracked state describes only paths still at risk: a row has not
// yet been initialized for this lane, or an erased lane ID is still present.
// Each bit refers to the single lane's predicate in one even SGPR pair.
// uniform records that every lane in the quad agrees on that predicate.
enum Truth : unsigned char { Unknown, Off, On };
struct Masks {
    std::uint64_t zero{}, one{}, uniform{}, subset_exec{};
    // At joins of multiple hidden definitions a lane can satisfy
    // (saved,EXEC)=(0,0) or (1,1) without either bit being constant.
    // Keep the implication saved => EXEC for the complementary arm.
    std::uint64_t Subsets() const {
        return Get(exec)==On ? ~std::uint64_t{} : zero | subset_exec;
    }
    static std::uint64_t Bit(U s) { return std::uint64_t{1} << (s / 2); }
    Truth Get(U s) const {
        if (s == 128)
            return Off;
        if (s == 193)
            return On;
        if (s >= 128 || (s & 1))
            return Unknown;
        return (one & Bit(s)) ? On : (zero & Bit(s)) ? Off : Unknown;
    }
    bool Uniform(U s) const {
        return s == 128 || s == 193 || (s < 128 && !(s & 1) && (uniform & Bit(s)));
    }
    void Set(U s, Truth t, bool same = false) {
        const auto bit = Bit(s);
        if (bit == Bit(exec)) subset_exec = 0;
        else subset_exec &= ~bit;
        one = t == On ? one | bit : one & ~bit;
        zero = t == Off ? zero | bit : zero & ~bit;
        uniform = same ? uniform | bit : uniform & ~bit;
    }
    void Inactive(bool same) {
        // This path retains an erased value only for inactive lanes.
        // This fact about the saved bit applies to just this lane.
        zero |= subset_exec;
        one &= ~subset_exec;
        Set(exec, Off, same);
    }
    bool Merge(Masks f) {
        const auto a = zero & f.zero, b = one & f.one, c = uniform & f.uniform;
        const auto d = Subsets() & f.Subsets();
        if (a == zero && b == one && c == uniform && d == Subsets())
            return false;
        zero = a;
        one = b;
        uniform = c;
        subset_exec = d;
        return true;
    }
};

Truth Neg(Truth a) {
    return a == On ? Off : a == Off ? On : Unknown;
}
Truth And(Truth a, Truth b) {
    if (a == Off || b == Off)
        return Off;
    return a == On && b == On ? On : Unknown;
}
Truth Logic(U op, Truth a, Truth b) {
    if (op == 15)
        return And(a, b);
    if (op == 17)
        return Neg(And(Neg(a), Neg(b)));
    if (op == 21)
        return And(a, Neg(b));
    if (op == 23)
        return Neg(And(Neg(a), b));
    if (op == 25)
        return Neg(And(a, b));
    if (op == 27)
        return And(Neg(a), Neg(b));
    if (op == 19 || op == 29) {
        if (a == Unknown || b == Unknown)
            return Unknown;
        return (a == b) == (op == 29) ? On : Off;
    }
    return Unknown;
}

void Advance(Masks& f, const I& ins, const Operation& op, bool direct, Truth whole, Truth entry) {
    const auto x = f.Get(ins.lo & 255), y = f.Get((ins.lo >> 8) & 255), old = f.Get(exec);
    const auto xq = f.Uniform(ins.lo & 255), yq = f.Uniform((ins.lo >> 8) & 255), eq = f.Uniform(exec);
    const U dst = (ins.lo >> 16) & 127;
    const U lhs=ins.lo & 255;
    const bool contained=lhs<128 && !(lhs&1) && (f.Subsets() & Masks::Bit(lhs));
    bool scalar = false;
    for (const auto& w : op.writes) {
        if (w.dst >= 128)
            continue;
        f.Set(w.dst, Unknown);
        scalar = true;
    }
    if (!scalar)
        return;
    if (Is(ins, F::Sop1, 4))
        f.Set(dst, x, xq);
    else if (Is(ins, F::Sop1, 8))
        f.Set(dst, Neg(x), xq);
    else if (Is(ins, F::Sop1, 10)) {
        // Entry coverage may be partial in the guest. The alpha guard makes every
        // surviving Direct invocation active, while other guest quads may stay off.
        f.Set(exec, op.whole_quad ? whole : entry, true);
        // No lane in an inactive quad was selected in the source mask.
        if (op.whole_quad && whole == Off)
            f.Set(ins.lo & 255, Off, true);
    } else if (Is(ins, F::Sop1, 36)) {
        f.Set(dst, old, eq);
        f.Set(exec, And(old, x), (eq && xq) || (eq && old == Off) || (xq && x == Off));
    } else if (ins.format == F::Sop2 && ins.opcode >= 15 && ins.opcode <= 29 && (ins.opcode & 1)) {
        const auto bit = ins.opcode == 21 && ((ins.lo >> 8)&255)==exec && contained
                         ? Off : Logic(ins.opcode, x, y);
        const bool same =
            (xq && yq) || (bit != Unknown && ((xq && Logic(ins.opcode, x, Unknown) == bit) ||
                                              (yq && Logic(ins.opcode, Unknown, y) == bit)));
        f.Set(dst, bit, same);
        // A complementary arm executes with EXEC = saved & ~EXEC.
        // On lanes still at risk after a write in the first arm EXEC
        // was zero, so this lane's new EXEC equals its saved bit.
        const U saved = ins.lo & 255;
        if (ins.opcode == 21 && dst == exec && ((ins.lo >> 8) & 255) == exec &&
            old == Off && (saved < 104 || saved == 106) && !(saved & 1))
            f.subset_exec = Masks::Bit(saved);
    } else if (old == Off && (!direct || op.mask_test) &&
               (ins.format == F::Vopc || (ins.format == F::Vop3 && ins.opcode < 256))) {
        for (auto& w : op.writes)
            if (w.dst < 128)
                f.Set(w.dst, Off, eq);
    }
}

Registers Uses(const Analysis& a, U n, const Operation& op) {
    const auto& pc = a.pc[n];
    Registers r = pc.condition | pc.setup;
    for (std::size_t j = 0; j < op.writes.size(); ++j)
        r |= a.inputs[pc.first + j];
    return r;
}

bool NeedsNeighbors(const Frontend& ir, U n, U reg) {
    const auto& ins = ir.program.instructions[n];
    if (IsQuadBroadcast(ins)) return true;
    if (ins.format != F::Mimg)
        return false;
    // Explicit mip levels, integer loads and image dimensions do not
    // consult other lanes. Keep implicit LOD and unknown operations guarded.
    switch (ins.opcode) {
    case 0:
    case 1:
    case 14:
    case 36:
    case 39:
    case 47:
        return false;
    case 40: {
        const U base = vgpr + (ins.hi & 255);
        if (reg == base) return false; // Comparison reference, not coordinate.
        // Both AIR and MSL supply the depth-array layer as a separate
        // integer slice. Only U and V enter the implicit LOD calculation.
        // The active lane must still define the layer before sampling.
        if (reg != base + 3 || !(ins.lo & (1u << 14)) || n >= ir.resources.uses.size())
            return true;
        const auto id = ir.resources.uses[n].resource;
        if (id >= ir.layout.bindings.size()) return true;
        const auto& view = ir.layout.bindings[id].image;
        return !view || view->kind != ImageKind::D2Array || view->scalar != ImageScalar::Depth;
    }
    default:
        return true;
    }
}

// Resolve an inactive helper-lane dependency only when all four sampler
// words are compile-time constants. Dynamic descriptors remain unproven.
bool FixSampleLevel(Frontend& ir, U n) {
    auto& op = ir.ops[n];
    if (op.base_level_sample) return true;
    const auto image = DecodeImage(ir.program, n);
    if (!image || image->unorm || image->r128) return false;
    const bool compare = image->opcode == 40;
    if (!compare && (image->opcode != 32 || !image->da || image->tfe || image->lwe))
        return false;
    if (n >= ir.resources.uses.size()) return false;
    const auto& use = ir.resources.uses[n];
    const auto& bindings = ir.layout.bindings;
    if (use.resource >= bindings.size() || use.sampler >= bindings.size()) return false;
    const auto& view = bindings[use.resource].image;
    if (!view || view->IsInactive()) return false;
    if (compare) {
        // Both native backends emit this sparse PCF ABI at level zero.
        // Do not rewrite a status-reporting opcode: status validation
        // and instruction waiting must still see the original sample.
        if (!SparseDepthStatus(*image, {.kind=view->kind, .scalar=view->scalar,
                                       .known_zero_status=view->known_zero_status,
                                       .sparse_depth_status=view->sparse_depth_status})) return false;
    } else if ((view->kind != ImageKind::D2Array && view->kind != ImageKind::D2 &&
                view->kind != ImageKind::CubeArray) ||
               view->scalar != ImageScalar::Float) {
        return false;
    }
    const auto& sampler = bindings[use.sampler].resource;
    if (sampler.kind != ResourceKind::Sampler || sampler.word_count != 4) return false;
    const auto& s = sampler.words;
    for (U i = 0; i < 4; ++i)
        if (s[i].source != WordSource::Constant) return false;

    // CIK SQ_IMG_SAMP_WORD0..3. Normalized addressing, unrestricted LOD,
    // matching isotropic bilinear filters, no mip filter or bias. Neither
    // the chosen level nor the footprint depends on the quad derivatives.
    constexpr U linear = 1, z_linear = 2, max_lod = 4095;
    constexpr U address_modes = (1u << 9) - 1;
    if (compare) {
        constexpr U border=6, less_equal=3, opaque_white=2;
        return s[0].value == (border | (border << 3) | (less_equal << 12)) &&
               s[1].value == (max_lod << 12) &&
               s[2].value == ((linear << 20) | (linear << 22) | (z_linear << 24)) &&
               s[3].value == (opaque_white << 30);
    }
    if (view->kind == ImageKind::D2 || view->kind == ImageKind::CubeArray) {
        // DA consumes the same third operand in both forms: ignored for
        // D2, packed face and probe index for CubeArray. Restrict both to
        // the observed edge-clamped RGB tap; only the LOD may change.
        constexpr U edge = 2;
        if (image->dmask != 7 || !image->auxiliary_bit || image->offset ||
            s[0].value != (edge | (edge << 3))) return false;
    }
    if ((s[0].value & ~address_modes) || s[1].value != (max_lod << 12) ||
        s[2].value != ((linear << 20) | (linear << 22) | (z_linear << 24)) || s[3].value)
        return false;

    // The replacement changes only the call's LOD argument. Address uses,
    // destination writes and masking stay identical for liveness and waits.
    Operation replacement;
    if (!Image(BaseLevelForm(*image), use, ir.layout, replacement)) return false;
    op.setup = std::move(replacement.setup);
    op.base_level_sample = true;
    return true;
}

struct QuadCoverage {
    U last;
    Truth first, second;
};
Error CheckVisibility(Frontend& ir, const std::vector<U>& hidden,
                      const std::vector<Registers>& uses, U reg, bool direct, QuadCoverage coverage, Truth entry,
                      std::vector<Masks>& ambient, std::vector<Registers>& overwritten) {
    const auto& p = ir.program;
    const auto& ops = ir.ops;
    const bool local = reg < vgpr;
    const U count = static_cast<U>(ops.size());
    std::vector<Masks> in(count);
    std::vector<bool> seen(count);
    std::vector<U> work;
    const auto push = [&](U n, Masks m) {
        if (n >= count)
            return;
        if (seen[n]) {
            if (!in[n].Merge(m))
                return;
        } else {
            seen[n] = true;
            in[n] = m;
        }
        work.push_back(n);
    };
    Masks start;
    if (direct || entry == Off)
        start.Set(exec, entry, true);
    if (local || reg == slots)
        push(0, start);
    else {
        for (U n = 0; n < count; ++n) {
            if (hidden[n] != reg)
                continue;
            auto initial = ambient[n];
            if (initial.Get(exec) == Off)
                continue;
            initial.Set(exec, On, initial.Uniform(exec));
            push(n + 1, initial);
        }
    }
    while (!work.empty()) {
        const U n = work.back();
        work.pop_back();
        const auto& ins = p.instructions[n];
        auto f = in[n];
        // A sample can consult neighboring helper lanes for derivatives.
        // Require the entire guest quad to be inactive if the current
        // lane's erased value could affect such an operation.
        if (reg < slots && uses[n][reg] &&
            (f.Get(exec) != Off || (direct && !ops[n].masked && !ops[n].mask_test) ||
             (NeedsNeighbors(ir, n, reg) && (direct || !f.Uniform(exec)) && !FixSampleLevel(ir, n))))
            return SpillError{ins.pc, local ? "uninitialized lane spill" : "visible lane address"};
        if (Writes(ops[n], reg)) {
            // A pending asynchronous overwrite has not yet killed the guest address.
            if (!direct && !local && f.Get(exec) != Off)
                overwritten[n].set(reg);
            // Only inactive lanes can retain a previous value.
            if (f.Get(exec) == On || (direct && !ops[n].masked))
                continue;
            f.Inactive(f.Uniform(exec));
        }
        const Truth whole = n < coverage.last ? coverage.first : coverage.second;
        if (!direct && ops[n].whole_quad) {
            const U src = ins.lo & 255;
            if (whole == On && f.Get(src) == Off && f.Uniform(src))
                continue;
            if (whole == Off && f.Get(src) == On)
                continue;
        }
        Advance(f, ins, ops[n], direct, whole, entry);
        Edges(p, n, [&](U next, bool taken) {
            auto edge = f;
            // Only the zero-mask edge establishes the current bit. The
            // nonzero side can be taken because of another active lane.
            if (ins.format == F::Sopp && (ins.opcode >= 6 && ins.opcode <= 9) &&
                p.control[n].target != n + 1) {
                const U s = ins.opcode >= 8 ? exec : vcc;
                if (taken == ((ins.opcode & 1) == 0)) {
                    if (edge.Get(s) == On)
                        return;
                    const bool same = !direct || edge.Uniform(s);
                    if (s == exec) edge.Inactive(same);
                    else edge.Set(s, Off, same);
                } else if (direct && edge.Get(s) == Off)
                    return;
            }
            push(next, edge);
        });
    }
    if (reg == slots) {
        // A definition in an unreachable block cannot dirty any lane.
        for (U i = 0; i < count; ++i)
            if (!seen[i])
                in[i].Set(exec, Off, true);
        ambient = std::move(in);
    }
    return std::nullopt;
}

bool Vmem(const I& ins) {
    return ins.format == F::Mimg || ins.format == F::Mubuf;
}

// Only count real, unmasked IMAGE_SAMPLE issues. Inactive descriptors
// can lower to constants and cannot establish progress on the VM queue.
bool IssuedSample(const Frontend& ir, const FragmentState& state, U n) {
    const auto sample = DecodeImage(ir.program.instructions[n]);
    if (!sample || sample->opcode != 32 || !sample->auxiliary_bit || sample->da ||
        sample->unorm || sample->r128 || sample->tfe || sample->lwe || ir.ops[n].masked)
        return false;
    // A dead sample may disappear before InRange checks the live registers.
    // Validate its complete 2D coordinates, result and descriptors here.
    const auto components = static_cast<U>(std::popcount(sample->dmask));
    if (sample->vaddr + 2u > state.vgprs || sample->vdata + components > state.vgprs ||
        sample->srsrc + 8u > state.sgprs || sample->ssamp + 4u > state.sgprs)
        return false;
    const auto id = ir.resources.uses[n].resource;
    if (id >= ir.layout.bindings.size())
        return false;
    const auto& binding = ir.layout.bindings[id];
    const auto& view = binding.image;
    return !binding.metadata_only && view && view->kind == ImageKind::D2 &&
           view->scalar == ImageScalar::Float && !view->IsInactive() && !view->sparse_depth_status;
}

// A younger LDS operation in the parent arm covers every lane that
// issued an older private read in a nested arm. Require an intact
// AND_SAVEEXEC source and a forward-only path through the restore.
bool RestoresIssue(const Frontend& ir, U origin, U n) {
    const auto& p=ir.program;
    const auto& ins=p.instructions[n];
    if (n<=origin || !Is(ins,F::Sop1,4) || ((ins.lo>>16)&127)!=exec)
        return false;
    const U saved=ins.lo&255;
    if ((saved>=104 && saved!=vcc) || (saved&1)) return false;
    for (U k=origin+1; k<n; ++k) {
        const auto& written=ir.analysis.pc[k].written;
        if (written[saved] || written[saved+1]) return false;
    }
    return SavedCovers(ir,origin,saved);
}

// LDS and VMEM each complete in issue order (Sea Islands ISA §4.4).
// A nonzero threshold can retire a read if enough younger operations
// from the same queue were issued under the same EXEC. Never credit SMRD.
Error CheckWaits(const Frontend& ir, const FragmentState& state, const std::vector<U>& hidden,
                 const std::vector<Registers>& uses, const std::vector<Registers>& overwritten,
                 const Registers& tracked, std::span<const U> quad_samples) {
    const auto& p = ir.program;
    const auto& ops = ir.ops;
    const auto& analysis = ir.analysis;
    struct Point {
        U n, younger;
        bool steady, forward;
    };
    const U count = static_cast<U>(ops.size());
    struct Visit {
        U origin{};
        U youngest{};
    };
    std::vector<std::array<Visit, 4>> seen(count);
    std::vector<Point> work;
    for (U origin = 0; origin < count; ++origin) {
        const bool vm = Vmem(p.instructions[origin]);
        if (!vm && !Is(p.instructions[origin], F::Ds, 54) && !IsQuadBroadcast(p.instructions[origin]))
            continue;
        const auto& pending = analysis.pc[origin].written;
        const bool quad = vm && std::ranges::binary_search(quad_samples, origin);
        if (quad && !IssuedSample(ir, state, origin))
            return SpillError{p.instructions[origin].pc, "unproven quad sample issue"};
        if (vm && !quad && (pending & tracked).none())
            continue;
        // A VM write preceding an erased address must complete first.
        // When the write replaces an erased address, prevent an early
        // consumer from seeing that old value before the load completes.
        // For a sample reusing a broadcast destination, guard the
        // complete result through retirement, even its dead components.
        const auto& guarded = vm && !quad ? overwritten[origin] : pending;
        work.push_back({origin + 1, 0, true, true});
        while (!work.empty()) {
            auto [n, younger, steady, forward] = work.back();
            work.pop_back();
            if (n >= count)
                continue;
            auto& prev = seen[n][2 * forward + steady];
            if (prev.origin == origin + 1 && prev.youngest <= younger)
                continue;
            prev = {origin + 1, younger};
            const auto& ins = p.instructions[n];
            if (Is(ins, F::Sopp, 12) && (vm ? ins.lo & 15u : (ins.lo >> 8) & 31u) <= younger)
                continue;
            // PlanIo fuses native VINTRP pairs at P2. The guest P1 still
            // writes a partial sum, even when no lowered write survives.
            const bool partial = (!vm || quad) && Is(ins, F::Vintrp, 0) &&
                                 pending[vgpr + ((ins.lo >> 18) & 255)];
            if (partial || (hidden[n] < slots && pending[hidden[n]]) ||
                ((uses[n] | analysis.pc[n].written) & guarded).any() ||
                (quad && p.control[n].action != FlowAction::Execute)) {
                if (quad)
                    return SpillError{ins.pc, "pending quad sample"};
                return SpillError{ins.pc,
                                  vm ? "pending spill address write" : "pending lane spill read"};
            }
            if (Writes(ops[n], exec) || Writes(ops[n], exec + 1))
                steady = forward && !vm && !IsQuadBroadcast(p.instructions[origin]) &&
                         RestoresIssue(ir,origin,n);
            const bool same_queue = vm
                ? Vmem(ins) && (!quad || IssuedSample(ir, state, n))
                : ins.format == F::Ds && IsQuadBroadcast(ins) == IsQuadBroadcast(p.instructions[origin]);
            if (steady && same_queue)
                younger = std::min(younger + 1, 14u);
            // The saved-mask proof scans [origin, restore]. Once this
            // outstanding operation crosses a back edge, a write outside
            // that interval may invalidate the saved pair.
            Edges(p, n, [&](U next, bool) {
                work.push_back({next, younger, steady, forward && next>n});
            });
        }
    }
    return std::nullopt;
}

} // namespace

bool LowerSpill(const Instruction& ins, const FragmentState& state, Operation& op) {
    if (ins.format != F::Ds || (ins.opcode != 13 && ins.opcode != 54) || (ins.lo & 0x300ff) ||
        !state.extra_lds_bytes || state.extra_lds_bytes > 65536 || (state.extra_lds_bytes % 512) ||
        (ins.hi & 255) >= state.vgprs)
        return false;
    const U row = (ins.lo >> 8) & 255;
    if (row >= vgpr - spill || (row + 1) * 256 > state.extra_lds_bytes)
        return false;
    const bool load = ins.opcode == 54;
    const U r = load ? ins.hi >> 24 : (ins.hi >> 8) & 255;
    if (r >= state.vgprs || (load ? (ins.hi & 0xffff00) : (ins.hi >> 16)))
        return false;
    op.spill_source = load ? spill + row : vgpr + r;
    op.Write(load ? vgpr + r : spill + row, Name(op.spill_source));
    return true;
}

Error ProveSpills(Frontend& ir, const FragmentState& state, bool has_spills,
                  std::span<const U> quad_samples) {
    const U vgprs = state.vgprs;
    const auto& p = ir.program;
    auto& ops = ir.ops;
    auto& analysis = ir.analysis;
    if (!p || !vgprs || vgprs > 256 || ops.size() != p.instructions.size() ||
        p.control.size() != ops.size())
        return SpillError{0, "malformed spill program"};
    std::vector<U> hidden(ops.size(), slots);
    Registers check;
    if (has_spills) {
        if (auto e = Addresses(p, ops, vgprs, hidden, check))
            return e;
        if (auto e = CheckSize(p, ops))
            return e;
    }
    analysis = Analyze(p, ops);
    std::vector<Registers> uses;
    uses.reserve(ops.size());
    for (U n = 0; n < ops.size(); ++n) {
        uses.push_back(Uses(analysis, n, ops[n]));
        if (hidden[n] != slots)
            check.set(hidden[n]);
    }
    if (!has_spills) return CheckWaits(ir, state, hidden, uses, {}, check, quad_samples);
    // Check true wave control and then the branch decisions of one Metal
    // fragment. Ambient mask facts seed the address proof at each definition.
    U guarded = 0, first = 0, at = 0, first_loop = static_cast<U>(ops.size());
    bool prologue = false;
    for (const auto& edge : p.control)
        if (edge.action == FlowAction::BackEdge)
            first_loop = std::min(first_loop, edge.target);
    for (U n = 0; n < ops.size(); ++n) {
        const auto& i = p.instructions[n];
        if (!Is(i, F::Sop1, 10))
            continue;
        if (ops[n].whole_quad) {
            if (!guarded) first = n;
            ++guarded;
            at = n;
        } else {
            if (first_loop <= n)
                return SpillError{i.pc, "repeated entry WQM"};
            prologue = true;
        }
    }
    bool split = guarded == 1 || guarded == 2;
    for (U n = first; split && n < ops.size(); ++n) {
        const auto& edge = p.control[n];
        if (edge.action == FlowAction::BackEdge &&
            (edge.target <= first || (n >= at && edge.target <= at)))
            split = false;
    }
    std::vector<Registers> overwritten(ops.size());
    const auto prove = [&](bool direct, QuadCoverage whole, Truth entry) -> Error {
        std::vector<Masks> ambient;
        if (auto e =
                CheckVisibility(ir, hidden, uses, slots, direct, whole, entry, ambient, overwritten))
            return e;
        for (U r = spill; r < slots; ++r) {
            if (!check[r])
                continue;
            if (auto e =
                    CheckVisibility(ir, hidden, uses, r, direct, whole, entry, ambient, overwritten))
                return e;
        }
        return std::nullopt;
    };
    // Enumerate all quad outcomes of up to two non-repeating alpha votes.
    // In particular, keep the first vote's inactive mask known across
    // stores until the second vote. Advance discards impossible paths.
    // Fall back to the conservative join for more votes or repeated ones.
    for (const Truth entry : {Off, On}) {
        if (!prologue && entry == Off)
            continue;
        if (split) {
            for (const Truth a : {Off, On})
                for (const Truth b : {Off, On}) {
                    if (guarded == 1 && a != b) continue;
                    if (auto e = prove(false, {at, a, b}, entry)) return e;
                }
        } else if (auto e = prove(false, {at, Unknown, Unknown}, entry))
            return e;
    }
    if (auto e = prove(true, {at, On, On}, On))
        return e;
    return CheckWaits(ir, state, hidden, uses, overwritten, check, quad_samples);
}

} // namespace armgt::direct::lower
