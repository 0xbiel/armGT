#pragma once

#include "root_bound.hpp"
#include <armgt/direct/vector.hpp>

namespace armgt::direct::lower::root {

// A sentinel assigned after a material branch has to reach every lane.
// Track proven full masks and outstanding scalar loads through that prefix.
// At a join a mask must be full on both paths, but a pending write on
// either path prevents reusing its register as a save slot.
inline bool FullSentinel(const Frontend& ir, U at) {
    const auto& code=ir.program.instructions;
    const auto& control=ir.program.control;
    for (U i=at; i<code.size(); ++i) if (control[i].target<=at) return false;
    using Bits=std::uint64_t;
    const auto pair=[](U r) { return Bits{1}<<(r/2); };
    const auto active=pair(exec);
    struct Facts {
        Bits full=~Bits{}, pending{};
        void merge(Facts other) { full &= other.full; pending |= other.pending; }
    };
    std::vector<Facts> before(at+1);
    before[0].full=active;
    // A material loop can narrow EXEC before the sentinel. Revisit the
    // prefix whenever a backedge loses a full pair or adds a pending load.
    // Never use a partial solution if the bounded iteration fails to settle.
    for (U pass=0; pass<8; ++pass) {
        bool revisit=false;
        for (U i=0; i<at; ++i) {
            const auto target=control[i].target;
            const auto& x=code[i];
            auto next=before[i];
            Bits writes{};
            for (const auto& w:ir.ops[i].writes) if (w.dst<128) writes |= pair(w.dst);
            next.full &= ~writes;
            if (x.format==Format::Smrd) next.pending |= writes;
            if (Is(x,Format::Sopp,12) && !(x.lo&0x1f00)) next.pending=0;
            if (Is(x,Format::Sop1,4) && A(x)==exec && Dst(x)<103 && !(Dst(x)&1) &&
                (before[i].full&active)) next.full |= pair(Dst(x));
            if (writes&active) {
                const U save=Dst(x), source=A(x);
                if (Is(x,Format::Sop1,10) && save==exec && source==exec)
                    next.full=before[i].full&active;
                if (Is(x,Format::Sop1,36) && save<103 && !(save&1) && (before[i].full&active))
                    next.full |= pair(save);
                if (Is(x,Format::Sop1,4) && save==exec && source<103 && !(source&1) &&
                    (before[i].full&pair(source))) next.full |= active;
            }
            next.full &= ~next.pending;
            before[i+1].merge(next);
            if (target<=at && target!=i+1) {
                const auto prior=before[target];
                before[target].merge(next);
                if (target<=i && (prior.full!=before[target].full || prior.pending!=before[target].pending))
                    revisit=true;
            }
        }
        if (!revisit) return before[at].full & active;
    }
    return false;
}

// Both reloads must address the table already proved by Prove. The first
// selection loop can skip its candidate assignment when count == 0, so
// require a nonzero count unless the empty path also excludes both reloads.
inline bool SelectedPair(const Frontend& ir, U branch, U index, U shift_a, U shift_b, bool& empty_safe) {
    const auto& p = ir.program;
    const auto& code = p.instructions;
    const auto& pc = ir.analysis.pc;
    if (shift_b > 4096 || branch >= shift_a || shift_a >= shift_b) return false;
    const auto cmp = Guard(ir, branch, index);
    if (!cmp || cmp->count == index) return false;
    const U count = cmp->count;
    const auto rhs = [&](U i) { return vgpr + ((code[i].lo >> 9) & 255); };
    const auto low = [&](U i) { return code[i].lo & 511; };
    const U a = rhs(shift_a), b = rhs(shift_b);
    if (a == b) return false;

    const auto previous = [&](U i, auto matches) {
        while (i) {
            --i;
            if (matches(i)) return i;
        }
        return kNoResource;
    };
    const auto def = [&](U i, U r) {
        return previous(i, [&](U n) { return pc[n].written[r]; });
    };
    const auto exit = [&](U i) {
        return previous(i, [&](U n) { return Is(code[n], Format::Sopp, 8); });
    };
    const auto move = [&](U i, U from) {
        return i != kNoResource && Move(code[i]) && low(i) == from && !ir.ops[i].masked;
    };
    const auto restore = [&](U i) {
        return i != kNoResource && Is(code[i], Format::Sop1, 4) && Dst(code[i]) == exec &&
               A(code[i]) < 103 && !(A(code[i]) & 1);
    };
    const auto jump = [&](U i) { return p.control[i].target != i+1; };
    const auto pair = [&](U i, U r) { return pc[i].written[r] || pc[i].written[r+1]; };

    // The initial row A is selected + popcount(1). No wrap is possible
    // after the per-draw count check. A subsequent iteration has its own
    // unsigned check against the same retired count before loading.
    const U next = def(shift_a, a);
    if (next == kNoResource || !Is(code[next], Format::Vop2, 34) || low(next) != 129 ||
        ir.ops[next].masked) return false;
    const U selected = rhs(next);
    if (selected == a || selected == b) return false;
    const U pick = def(next, selected);
    if (pick == kNoResource || !Move(code[pick]) || ir.ops[pick].masked || low(pick) < vgpr) return false;
    const U candidate = low(pick);
    const U copy = def(pick, candidate);
    if (!move(copy, index) || copy <= branch || candidate == selected) return false;
    // The register holding the sentinel may be reused for arithmetic
    // inside the last EXECZ diamond. Its value on the skipped path is
    // the definition *before* that diamond. On the other path the final
    // candidate move kills every temporary, under the exact same EXEC.
    U sentinel = def(pick, selected);
    const U skip = exit(pick);
    if (skip != kNoResource && skip > copy && sentinel != kNoResource && sentinel > skip) {
        if (p.control[skip].target <= pick) return false;
        for (U i=skip+1; i<pick; ++i) {
            if (jump(i) || pair(i,exec)) return false;
            if (!pc[i].written[selected]) continue;
            const auto temp = DecodeVector(code[i]);
            if (!temp || temp->form != VectorForm::Normal || temp->dst != selected ||
                temp->writes_exec || ir.ops[i].masked) return false;
        }
        sentinel = def(skip, selected);
    }
    if (sentinel == kNoResource || !Move(code[sentinel]) || low(sentinel) != 193) return false;
    if (ir.ops[sentinel].masked && !FullSentinel(ir, sentinel)) return false;

    // The first iteration enters with EXEC active, index and the loop flag
    // zero, and count positive. Its two exits are therefore impossible.
    // Later exits keep the preceding candidate until a new one is captured.
    const U flag_exit = exit(branch);
    if (flag_exit == kNoResource || flag_exit < 3 || !restore(flag_exit-2) ||
        !Is(code[flag_exit-1], Format::Vopc, 214) || low(flag_exit-1) != 128) return false;
    if (cmp->first <= flag_exit) return false;
    const U head = flag_exit-2;
    const U entry = exit(head);
    if (entry == kNoResource || entry <= sentinel || p.control[entry].target <= pick) return false;
    const U saved = A(code[head]);
    const U save = def(head, saved);
    const U zero = def(head, rhs(flag_exit-1));
    const U init = def(head, index);
    if (save == kNoResource || save <= entry || !Is(code[save], Format::Sop1, 4) ||
        Dst(code[save]) != saved || A(code[save]) != exec || def(head, saved+1) != save ||
        !move(zero, 128) || zero <= entry || init == kNoResource || init <= entry ||
        !Is(code[init], Format::Sop1, 3) || A(code[init]) != 128) return false;
    for (U i=entry+1; i<copy; ++i) {
        if (i != flag_exit && i != branch && jump(i)) return false;
        if ((i < head || (i > flag_exit && i < cmp->first)) && pair(i, exec)) return false;
        if (i >= head && pc[i].written[index]) return false;
        if (i >= head && i <= branch && pc[i].written[candidate]) return false;
    }

    // Exclude the sentinel before either reload. The second loop saves
    // active EXEC and restores that exact mask before shifting the final B.
    const U gate = exit(next);
    if (gate == kNoResource) return false;
    const U check = exit(gate);
    if (check == kNoResource || check <= pick || p.control[check].target <= shift_b) return false;
    const U filter = def(check, exec);
    if (filter == kNoResource || def(check, exec+1) != filter) return false;
    // CMPX_NE_I32 updates EXEC directly; CMP_NE_I32 instead feeds
    // AND_SAVEEXEC through an intact predicate pair. In both encodings
    // the predicate must reject exactly the unselected sentinel.
    const bool fused = Is(code[filter], Format::Vopc, 149);
    if (!fused && !Is(code[filter], Format::Sop1, 36)) return false;
    const U pred = fused ? vcc : A(code[filter]);
    if (pred != vcc && (pred >= 103 || (pred & 1))) return false;
    const U valid = fused ? filter : def(filter, pred);
    if (valid == kNoResource || valid <= pick || (!fused && def(filter, pred+1) != valid) ||
        (code[valid].opcode != 133 && code[valid].opcode != 149)) return false;
    const auto test = DecodeVector(code[valid]);
    if (!test || test->mask_dst != pred || test->count != 2 || (fused && !test->writes_exec) ||
        test->src[0] != 193 || test->src[1] != selected) return false;
    const U restore_b = def(shift_b, exec);
    if (!restore(restore_b) || restore_b <= shift_a || def(shift_b, exec+1) != restore_b) return false;
    const U mask = A(code[restore_b]);
    for (U i=pick+1; i<restore_b; ++i) if (pc[i].written[selected]) return false;
    const U capture = def(restore_b, mask);
    if (capture == kNoResource || capture <= check || capture >= gate ||
        def(restore_b, mask+1) != capture ||
        !Is(code[capture], Format::Sop1, 36) || Dst(code[capture]) != mask) return false;
    const U initial = def(capture, b);
    if (!move(initial, selected) || initial <= check) return false;
    for (U i=check+1; i<capture; ++i) if (pair(i, exec) || jump(i)) return false;

    // The comparison and the signed minimum both consume the same root
    // count. The minimum is nonnegative because count is in [1,1024].
    const U again = exit(shift_a);
    if (again == kNoResource || again <= next+1 || !Is(code[again-1], Format::Vopc, 212) ||
        low(again-1) != count || rhs(again-1) != a) return false;
    const U source = def(cmp->first, count);
    Registers masks;
    masks.set(saved).set(saved+1);
    if (source == kNoResource || !Ready(ir, source, {save,count}, masks)) return false;
    // Index zero must survive until the first comparison. Waiting only
    // after its initialization could let an earlier load replace it.
    if (!Ready(ir, source, {init,count}, Registers{}.set(index))) return false;
    masks.reset().set(mask).set(mask+1);
    if (!Ready(ir, source, {capture,count}, masks) || !Ready(ir, source, {again-1,count}, {})) return false;
    masks.reset().set(pred).set(pred+1);
    if (!Ready(ir, source, {valid,count}, masks)) return false;
    // A guarded, straight-line iteration may reuse B as a temporary.
    // The last assignment before restoring EXEC must replace it with A.
    const U update = def(restore_b, b);
    if (update <= shift_a || !move(update, a) || p.control[again].target <= update)
        return false;
    U minimum=kNoResource;
    for (U i=initial+1; i<shift_b; ++i) {
        if (!pc[i].written[b]) continue;
        if (Move(code[i]) && low(i) == selected && def(i, selected) == pick) continue;
        if (i == update) continue;
        if (i > shift_a && i < update) {
            // The row register doubles as ALU scratch. The straight-line
            // and unchanged-EXEC checks below guarantee that the final
            // assignment overwrites it on precisely the same lanes.
            const auto op = DecodeVector(code[i]);
            if (op && op->form == VectorForm::Normal && op->dst == b &&
                !op->writes_exec && !ir.ops[i].masked) continue;
        }
        if (minimum != kNoResource || !Is(code[i], Format::Vop2, 17) || rhs(i) != a ||
            low(i) >= 104 || i <= next || i >= again) return false;
        const U cap = def(i, low(i));
        if (cap == kNoResource || cap <= gate || !Binary(code[cap], 2, low(i), count, 193) ||
            !Ready(ir, source, {cap,count}, Registers{}.set(low(i)))) return false;
        minimum = i;
    }
    if (minimum == kNoResource) return false;
    for (U i=gate+1; i<minimum; ++i) if (jump(i)) return false;
    for (U i=again+1; i<update; ++i)
        if (jump(i) || pc[i].written[a] || pair(i,exec)) return false;

    // Reject a branch into the middle of any proof, an early entry into
    // either loop or a backedge that invalidates the saved entry state.
    for (U i=0; i<code.size(); ++i) {
        if (!jump(i)) continue;
        const U t = p.control[i].target;
        if (t > sentinel && t <= shift_b && (i <= sentinel || i >= shift_b)) return false;
        if (t > entry && t <= pick) {
            if (i <= entry || i > pick) return false;
            if (t <= copy && !(i > copy && t == head)) return false;
        }
        if ((i > pick && t <= pick) || (i > check && t <= check)) return false;
        if (t > valid && t <= check) return false;
        if (t > check && t <= shift_b) {
            if (i <= check || i >= restore_b || t <= minimum || t > restore_b ||
                (t > again-1 && t <= update)) return false;
        }
    }
    // With count zero the first unsigned test fails. The scalar guard
    // clears both EXEC and the saved loop mask (all entering lanes still
    // have flag zero). The exit restores that cleared mask, then CMPX can
    // only remove lanes. EXECZ therefore jumps over the candidate move.
    // Reconvergence leaves -1 in selected; the proven sentinel test above
    // excludes both reloads. Do not infer this for a different loop exit.
    empty_safe = [&] {
        if (branch != cmp->first + 5 || !Binary(code[branch-2],15,saved,saved,vcc) ||
            flag_exit+1 != cmp->first || save+1 != head || zero >= save || init >= save) return false;
        for (U i=sentinel+1; i<entry; ++i) if (jump(i)) return false;
        const U leave = p.control[branch].target;
        if (leave >= pick || pick-leave <= 2 || !restore(leave) || A(code[leave]) != saved ||
            !Is(code[leave+1],Format::Vopc,214) || !Is(code[leave+2],Format::Sopp,8)) return false;
        const U join = p.control[leave+2].target;
        if (join <= pick || join > valid || p.control[entry].target != join) return false;
        for (U i=join; i<check; ++i) {
            if (pc[i].written[selected] || (i>filter && pair(i,exec))) return false;
            if (!jump(i)) continue;
            const U target = p.control[i].target;
            // Intervening material branches may skip forward to the
            // comparison or skip the entire pair, never into its body.
            if (target <= i || (target > valid && target <= shift_b)) return false;
        }
        return true;
    }();
    return true;
}
} // namespace armgt::direct::lower::root
