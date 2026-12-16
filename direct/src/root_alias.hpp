#pragma once

#include "root_bound.hpp"
#include "root_bound_pair.hpp"
#include <armgt/direct/buffer.hpp>
#include <bit>

namespace armgt::direct::lower::root {

// Follow one lane through the row-selection loop. A masked vector write
// preserves the prior value on inactive lanes. When the loop reconverges,
// the selected row must be valid, or still be the explicit -1 sentinel
// excluded by the shader before the later raw loads.
inline bool SelectedRow(const Frontend& ir, U branch, U scalar, U row, U shift) {
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const auto& pc=ir.analysis.pc;
    if (shift>4096 || branch>=shift) return false;
    for (U i=shift; i<code.size(); ++i)
        if (p.control[i].target<=shift) return false;

    U saved=kNoSgpr;
    for (U i=shift; i>branch; ) {
        const auto& x=code[--i];
        if (Is(x,Format::Sop1,4) && Dst(x)==exec && A(x)<103 && !(A(x)&1)) {
            saved=A(x);
            break;
        }
    }
    enum : U { Active=1, Condition=2, Saved=4, InRange=8, Selected=16, Sentinel=32 };
    using States=std::uint64_t;
    const auto bit=[](U s) { return States{1}<<s; };
    std::vector<States> in(shift+1), done(shift+1);
    in[0]=bit(Active)|bit(Active|Saved)|bit(Active|Condition)|bit(Active|Saved|Condition);
    for (U pass=0; pass<8; ++pass) {
        bool changed=false;
        for (U i=0; i<shift; ++i) {
            auto fresh=in[i]&~done[i];
            if (!fresh) continue;
            changed=true;
            done[i]|=fresh;
            const auto& x=code[i];
            const auto& op=ir.ops[i];
            const auto& dst=pc[i].written;
            const U target=p.control[i].target;
            const auto pair=[&](U s) { return dst[s] || dst[s+1]; };
            while (fresh) {
                const U before=std::countr_zero(fresh);
                fresh&=fresh-1;
                const bool active=before&Active;
                U after=before, unknown=0;
                if (dst[scalar]) after&=~InRange;
                if (dst[row] && (active || !op.masked)) {
                    after&=~(Selected|Sentinel);
                    if (Move(x)) {
                        if ((x.lo&511)==193) after|=Sentinel;
                        if ((x.lo&511)==scalar && (before&InRange)) after|=Selected;
                    }
                }
                if (saved!=kNoSgpr && pair(saved)) {
                    after&=~Saved;
                    if (Is(x,Format::Sop1,36) && Dst(x)==saved) {
                        if (active) after|=Saved;
                    } else unknown|=Saved;
                }
                const bool cmp=(Is(x,Format::Vopc,133)||Is(x,Format::Vopc,149)) &&
                    (x.lo&511)==193 && vgpr+((x.lo>>9)&255)==row;
                if (pair(vcc)) {
                    after&=~Condition;
                    if (!(cmp && (before&Sentinel))) unknown|=Condition;
                }
                if (pair(exec)) {
                    after&=~Active;
                    if (Is(x,Format::Sop1,4) && Dst(x)==exec && A(x)==saved) {
                        if (before&Saved) after|=Active;
                    } else if (Is(x,Format::Sop1,36)) {
                        if (active && (A(x)!=vcc || (before&Condition))) unknown|=Active;
                    } else if (op.mask_test) {
                        if (active && !(cmp && (before&Sentinel))) unknown|=Active;
                    } else if (Is(x,Format::Sop2,21) && Dst(x)==exec && A(x)==exec) {
                        if (active) unknown|=Active;
                    } else unknown|=Active;
                }
                // Unknown mask writers may produce either value. Never infer
                // a bound from one branch or assume an EXEC restore was safe.
                for (U mask=unknown;; mask=(mask-1)&unknown) {
                    const U out=after|mask;
                    if (target<=shift && !(Is(x,Format::Sopp,8) && active) &&
                        !(Is(x,Format::Sopp,9) && !active))
                        in[target]|=bit(out);
                    if (p.control[i].action!=FlowAction::End && !Is(x,Format::Sopp,2) &&
                        !(Is(x,Format::Sopp,9) && active) && !(Is(x,Format::Sopp,8) && !active))
                        in[i+1]|=bit(i==branch ? out|InRange : out);
                    if (!mask) break;
                }
            }
        }
        if (!changed) {
            for (U state=0; state<64; ++state)
                if ((in[shift]&bit(state)) && (!(state&Active)||!(state&Selected))) return false;
            return in[shift]!=0;
        }
    }
    return false;
}

// Each reload must cover exactly four raw 16-byte fields of the same
// 64-byte table as a previously proved dynamic SMRD row.
inline U ProveAlias(const Frontend& ir, RootBound& bound) {
    if (bound.stride!=64 || bound.width!=64) return kNoResource;
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const auto& uses=ir.resources.uses;
    const auto& rows=ir.layout.bindings;
    U raw=kNoResource;
    for (U i=0; i<rows.size(); ++i) {
        if (!IsInlineRoot(rows[i],rows[bound.resource].resource)) continue;
        if (raw!=kNoResource) return kNoResource;
        raw=i;
    }
    if (raw==kNoResource) return raw;
    struct Row {
        U first{kNoResource}, last{}, address{}, seen{}, shift{};
    };
    std::array<Row,2> groups{};
    U count=0, dynamic=kNoResource;
    for (U n=0; n<code.size(); ++n) {
        const auto& u=uses[n];
        if (u.resource==bound.resource && u.dynamic && dynamic==kNoResource) dynamic=n;
        if (u.resource!=raw) continue;
        const auto load=DecodeBufferLoad(code[n],u);
        if (!load || load->lanes!=4 || load->indexed || !load->offset ||
            u.offset_sgpr!=kNoSgpr || u.offset_bytes>=64 || (u.offset_bytes&15)) return kNoResource;
        if (count==8) return kNoResource;
        auto& row=groups[count++/4];
        const U bit=1u<<(u.offset_bytes/16);
        if (row.seen&bit) return kNoResource;
        row.seen|=bit;
        if (row.first==kNoResource) {
            row.first=n;
            row.address=vgpr+load->vaddr;
        }
        if (vgpr+load->vaddr!=row.address) return kNoResource;
        row.last=n;
    }
    if ((count!=4 && count!=8) || dynamic<2 || dynamic>=groups[0].first) return kNoResource;
    U previous=dynamic;
    for (auto& group:std::span(groups).first(count/4)) {
        U shift=group.first;
        while (shift && !ir.analysis.pc[shift-1].written[group.address]) --shift;
        if (!shift || --shift<=previous) return kNoResource;
        const auto& x=code[shift];
        if (!Is(x,Format::Vop2,26) || (x.lo&511)!=134 || vgpr+((x.lo>>17)&255)!=group.address)
            return kNoResource;
        for (U i=0; i<code.size(); ++i) {
            const auto t=p.control[i].target;
            if (t!=i+1 && t>shift && t<=group.last) return kNoResource;
            if (i<=shift || i>=group.last) continue;
            const auto& d=ir.analysis.pc[i].written;
            if (d[group.address] || d[exec] || d[exec+1]) return kNoResource;
        }
        group.shift=shift;
        previous=group.last;
    }
    U branch=dynamic-2;
    if (branch && Move(code[branch])) --branch;
    const U first=groups[0].shift, index=A(code[dynamic-1]);
    if (count==8) {
        if (!SelectedPair(ir,branch,index,first,groups[1].shift,bound.empty_pair_safe)) return kNoResource;
        bound.nonempty_alias=true;
        return raw;
    }
    const U row=vgpr+((code[first].lo>>9)&255);
    return SelectedRow(ir,branch,index,row,first) ? raw : kNoResource;
}
} // namespace armgt::direct::lower::root
