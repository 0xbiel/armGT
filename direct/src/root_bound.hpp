#pragma once

#include "bindings.hpp"

namespace armgt::direct::lower::root {

// A table row consists of consecutive fields read by SMRD using one shifted index.
// The table and its runtime count must come from one immutable root copy.
// Any extra entry into the region would bypass the index or offset proof.
inline bool Is(const Instruction& i, Format f, U op) {
    return i.format==f && i.opcode==op;
}
inline U Dst(const Instruction& i) { return (i.lo>>16)&127; }
inline U A(const Instruction& i) { return i.lo&255; }
inline U B(const Instruction& i) { return (i.lo>>8)&255; }
inline bool Binary(const Instruction& i, U op, U dst, U a, U b) {
    return Is(i,Format::Sop2,op) && Dst(i)==dst && A(i)==a && B(i)==b;
}
inline bool Move(const Instruction& i) { return Is(i,Format::Vop1,1); }

struct Compare {
    U first;
    U count;
};

// Prove that reaching the first load implies the unsigned index < count.
// Index initialization and the iteration count are deliberately immaterial.
inline std::optional<Compare> Guard(const Frontend& ir, U branch, U index) {
    const auto& p=ir.program;
    const auto& code=p.instructions;
    if (!Is(code[branch],Format::Sopp,8)) return std::nullopt;
    if (branch>=5 && Is(code[branch-5],Format::Sopc,10)) {
        const auto& cmp=code[branch-5];
        const U saved=Dst(code[branch-2]);
        // cselect(mask, EXEC, 0), ORN2(mask, mask, EXEC), EXEC &= mask.
        // On a failed comparison mask=~EXEC, so the EXECZ exit is taken.
        if (A(cmp)!=index || B(cmp)>=104 || saved>=104 || (saved&1) ||
            !Binary(code[branch-4],11,vcc,exec,128) ||
            !Binary(code[branch-3],23,vcc,vcc,exec) ||
            !Binary(code[branch-2],15,saved,saved,vcc) ||
            !Binary(code[branch-1],15,exec,exec,vcc)) return std::nullopt;
        return Compare{branch-5,B(cmp)};
    }
    if (branch>=2 && Is(code[branch-1],Format::Vopc,209)) {
        // V_CMPX_LT_U32 compares the scalar index with a scalar broadcast.
        // Every lane active at the comparison executed the same MOV.
        const auto& cmp=code[branch-1];
        if ((cmp.lo&511)!=index || !ir.analysis.pc[branch-1].written[exec]) return std::nullopt;
        const U rhs=(cmp.lo>>9)&255;
        for (U n=branch-1; n && branch-n<=2;) {
            const auto& mov=code[--n];
            if (!Move(mov)) break;
            if (((mov.lo>>17)&255)!=rhs) continue;
            const U count=mov.lo&511;
            if (count>=104 || !ir.analysis.pc[n].written[vgpr+rhs]) break;
            return Compare{n,count};
        }
    }
    return std::nullopt;
}

// Every path to the comparison (including a subsequent iteration) must
// have exactly this static root load as the reaching definition, retired
// by a full LGKM wait. Other definitions, pending reads and bypasses fail.
inline bool Ready(const Frontend& ir, U source, Compare cmp, const Registers& offsets) {
    const auto& p=ir.program;
    enum : unsigned char { Missing=1, Pending=2, Complete=4, OtherLoad=8, OffsetPending=16 };
    std::vector<unsigned char> in(p.instructions.size());
    std::vector<U> work;
    const auto push=[&](U n,unsigned char state) {
        if (n>=in.size() || !(state&~in[n])) return;
        in[n]|=state;
        work.push_back(n);
    };
    push(0,Missing);
    while (!work.empty()) {
        const U n=work.back();
        work.pop_back();
        const auto& i=p.instructions[n];
        auto state=in[n];
        // A delayed write to the index or address temporary could arrive
        // between the compare and the use, or after the offset arithmetic.
        const auto& written=ir.analysis.pc[n].written;
        const bool late=(state&OffsetPending) ||
                        (i.format==Format::Smrd && (written&offsets).any());
        if (n==source) {
            // SMRD may return out of order. A prior outstanding load
            // to the same register could overwrite the count after this one.
            if (state&OtherLoad) return false;
            state=Pending;
        } else if (written[cmp.count]) {
            state=(i.format==Format::Smrd || (state&OtherLoad)) ? OtherLoad : Missing;
        }
        if (late) state|=OffsetPending;
        if (Is(i,Format::Sopp,12) && !(i.lo&0x1f00)) {
            state=static_cast<unsigned char>(((state&(Missing|OtherLoad)) ? Missing : 0) |
                                             ((state&(Pending|Complete)) ? Complete : 0));
        }
        const auto& c=p.control[n];
        if (c.action==FlowAction::End) continue;
        push(c.target,state);
        if (c.target!=n+1 && !Is(i,Format::Sopp,2)) push(n+1,state);
    }
    return in[cmp.first]==Complete;
}

inline std::optional<RootBound> Prove(const Frontend& ir) {
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const auto& uses=ir.resources.uses;
    const auto& bindings=ir.layout.bindings;
    U root=kNoResource;
    for (U n=0;n<bindings.size();++n) {
        const auto& r=bindings[n].resource;
        if (r.kind!=ResourceKind::RootMemory || !r.dynamic) continue;
        if (root!=kNoResource || r.formatted) return std::nullopt;
        root=n;
    }
    if (root==kNoResource || uses.size()!=code.size()) return std::nullopt;
    U first=0,last=0,count=0;
    for (U n=0;n<code.size();++n) {
        if (uses[n].resource!=root || !uses[n].dynamic) continue;
        if (!count++) first=n;
        last=n;
    }
    if (!count || first<2 || last-first>128) return std::nullopt;
    const auto& shift=code[first-1];
    const U index=A(shift), base=Dst(shift);
    if (!Is(shift,Format::Sop2,30) || index>=104 || base>=104 ||
        B(shift)<130 || B(shift)>144) return std::nullopt;
    const U stride=1u<<(B(shift)-128), width=uses[first].width_bytes;
    if (!width || width>64 || count>stride/width) return std::nullopt;
    U branch=first-2;
    if (branch && Move(code[branch])) --branch;
    const auto cmp=Guard(ir,branch,index);
    if (!cmp || p.control[branch].target<=last) return std::nullopt;
    for (U i=0;i<code.size();++i) {
        const auto& c=p.control[i];
        if (c.target!=i+1 && c.target>cmp->first && c.target<=last) return std::nullopt;
        if (i<cmp->first || i>last) continue;
        if (i!=branch && c.action!=FlowAction::Execute) return std::nullopt;
        if (i<first-1 && ir.analysis.pc[i].written[index]) return std::nullopt;
    }
    Registers offsets, pending;
    offsets.set(index);
    // Scheduling can separate the offset adds from their loads. Track the
    // exact byte displacement of each live address, not instruction spacing.
    // No instruction may enter this straight-line region past the guard.
    std::array<U,104> displacement{};
    displacement.fill(kNoResource);
    displacement[base]=0;
    offsets.set(base);
    U next=0;
    for (U n=first;n<=last;++n) {
        const auto& x=code[n];
        const auto& written=ir.analysis.pc[n].written;
        const auto& u=uses[n];
        if (x.format==Format::Smrd) {
            if (x.opcode>4 || u.resource!=root || !u.dynamic || u.offset_bytes ||
                u.width_bytes!=width || u.offset_sgpr>=104 || pending[u.offset_sgpr] ||
                displacement[u.offset_sgpr]!=next) return std::nullopt;
            next+=width;
            pending|=written;
        } else if (Is(x,Format::Sop2,2) && A(x)==base && B(x)>=128 && B(x)<=192 &&
                   Dst(x)<104 && displacement[base]==0 && !pending[Dst(x)]) {
            offsets.set(Dst(x));
            displacement[Dst(x)]=B(x)-128;
            continue;
        } else if (Is(x,Format::Sopp,12)) {
            if (!(x.lo&0x1f00)) pending.reset();
        } else if (x.format!=Format::Sopc && x.format!=Format::Vop2 &&
                   x.format!=Format::Vop3 && !Move(x) && !Is(x,Format::Sop2,10)) {
            return std::nullopt;
        }
        for (U r=0;r<displacement.size();++r)
            if (written[r]) displacement[r]=kNoResource;
    }
    if (next!=count*width) return std::nullopt;
    U def=cmp->first;
    while (def && !ir.analysis.pc[def-1].written[cmp->count]) --def;
    if (!def) return std::nullopt;
    --def;
    const auto& source=code[def];
    const auto& u=uses[def];
    if (source.format!=Format::Smrd || source.opcode>4 || u.resource!=root || u.dynamic ||
        !Ready(ir,def,*cmp,offsets)) return std::nullopt;
    const U start=(source.lo>>15)&127;
    if (cmp->count<start || (cmp->count-start)*4>=u.width_bytes) return std::nullopt;
    const U at=u.offset_bytes+(cmp->count-start)*4;
    const RootBound result{root,root,at,stride,count*width};
    if (!result.Fits(0,bindings[root].resource.min_bytes)) return std::nullopt;
    return result;
}

} // namespace armgt::direct::lower
