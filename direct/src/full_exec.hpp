#pragma once
#include "lower.hpp"

namespace armgt::direct::lower {

// Each bit denotes a scalar pair proven to hold the full input mask for
// this fragment. Unknown data and partial writes erase the proof. At joins
// and on backedges the fact must survive every incoming path.
// A quad proof starts with no full pairs. The caller verifies that the
// first WQM precedes vector work. A saved pre-WQM mask is not sufficient.
inline bool FullExecAt(const Program& p, const std::vector<Operation>& ops,
                       const std::vector<bool>& required, std::vector<bool>* full=nullptr) {
    using Facts=std::uint64_t;
    constexpr Facts active=Facts{1}<<(exec/2);
    const auto n=p.instructions.size();
    const bool quad=!required.empty();
    if (!n || ops.size()!=n || p.control.size()!=n || (quad && required.size()!=n)) return false;
    std::vector<Facts> in(n);
    std::vector<bool> seen(n);
    std::vector<U> work;
    const auto push=[&](U at, Facts mask) {
        if (at>=n) return;
        if (seen[at]) {
            mask &= in[at];
            if (mask==in[at]) return;
        }
        seen[at]=true;
        in[at]=mask;
        work.push_back(at);
    };
    push(0,quad ? 0 : active);
    while (!work.empty()) {
        const U i=work.back();
        work.pop_back();
        const auto& c=p.control[i];
        const auto& ins=p.instructions[i];
        const auto& op=ops[i];
        const auto before=in[i];
        if ((quad ? required[i] : c.action==FlowAction::End) && !(before&active)) return false;
        if (c.action==FlowAction::End) continue;
        auto next=before;
        for (const auto& w:op.writes)
            if (w.dst<128) next &= ~(Facts{1}<<(w.dst/2));
        if (!op.writes.empty() && !op.masked && ins.format==Format::Sop1) {
            const U d=(ins.lo>>16)&127, a=ins.lo&255;
            const auto dest=Facts{1}<<(d/2);
            const bool source=a==193 || (a<128 && !(a&1) && (before&(Facts{1}<<(a/2))));
            if (ins.opcode==4 && source) next |= dest; // MOV_B64
            if (ins.opcode==10 && (quad || (before&active))) next |= active; // WQM_B64 EXEC, EXEC
            if (ins.opcode==36 && (before&active)) { // AND_SAVEEXEC_B64
                next |= dest;
                if (source) next |= active;
            }
        }
        push(c.target,next);
        if (c.target!=i+1 && !(ins.format==Format::Sopp && ins.opcode==2))
            push(i+1,next);
    }
    if (full) {
        full->resize(n);
        for (U i=0; i<n; ++i) (*full)[i]=seen[i] && (in[i]&active);
    }
    return true;
}

inline bool FullExecAtEveryExit(const Program& p, const std::vector<Operation>& ops) {
    return FullExecAt(p,ops,{});
}

// The forward-only tracker below is unsafe on backedges. For a loop we
// require the stronger fixed-point proof and modify only VGPR writes, so
// the scalar mask transfers used by the proof remain unchanged.
inline void RefineLoopExec(const Program& p,std::vector<Operation>& ops,U registers) {
    if (!registers) return;
    std::vector<bool> full;
    if (!FullExecAt(p,ops,{},&full)) return;
    for (U i=0; i<ops.size(); ++i) {
        auto& op=ops[i];
        if (!op.masked || !full[i]) continue;
        bool reused=false;
        for (const auto& w:op.writes) {
            if (w.dst<vgpr) { reused=false; break; }
            reused |= w.dst<vgpr+registers;
        }
        if (reused) op.masked=false;
    }
}

// The ordinary linear EXEC tracker forgets masks at control-flow joins.
// Prove a nonzero EXEC for this invocation before removing a redundant
// preserve-old-value predicate on a reused barycentric register. A caller
// may request the same fact at each PC. No facts about other lanes or
// full quads follow from a nonzero register pair.
inline void RefineExec(const Program& p,std::vector<Operation>& ops,U registers,
                       std::vector<bool>* nonzero=nullptr) {
    if ((!registers && !nonzero) || p.loops || ops.size()!=p.instructions.size() ||
        ops.size()!=p.control.size() || ops.empty()) return;
    using Facts=std::uint64_t;
    const auto pair=[](U reg) { return Facts{1}<<(reg/2); };
    const auto n=ops.size();
    // At each forward join keep only the nonzero pairs proved on all edges.
    std::vector<Facts> in(n+1,~Facts{0});
    std::vector<bool> jumped(n+1);
    if (nonzero) nonzero->resize(n);
    in[0]=pair(exec);
    for (U i=0; i<n; ++i) {
        const auto& ins=p.instructions[i];
        const auto& flow=p.control[i];
        auto& op=ops[i];
        const auto before=in[i];
        if (nonzero) (*nonzero)[i]=(before&pair(exec))!=0;
        auto next=before;
        for (const auto& w:op.writes) {
            if (w.dst<128) next &= ~pair(w.dst);
            if (w.dst>=vgpr && w.dst<vgpr+registers && (before&pair(exec)))
                op.masked=false;
        }
        if (ins.format==Format::Sop1 && !op.masked && !op.writes.empty()) {
            const U src=ins.lo&255, dst=(ins.lo>>16)&127;
            if (ins.opcode==4 && src<128 && !(src&1) && (before&pair(src)))
                next |= pair(dst); // S_MOV_B64 copies both halves
            if (ins.opcode==36 && (before&pair(exec)))
                next |= pair(dst); // S_AND_SAVEEXEC_B64 saves EXEC before masking it
            if (ins.opcode==10 && dst==exec && (op.whole_quad || (src==exec && (before&pair(exec)))))
                next |= pair(exec);
        }
        if (flow.target==i+1) {
            in[i+1]&=next;
            continue;
        }
        in[flow.target]&=next;
        jumped[flow.target]=true;
        if (flow.action==FlowAction::End || flow.action==FlowAction::Else) continue;
        // S_ANDN2_B64 sets SCC from the result. Falling through SCC0
        // proves that pair is nonzero, unless the predicate was promoted
        // to a quad vote or a branch can enter between the instructions.
        if (i && !jumped[i] && flow.action==FlowAction::SkipIf && ins.opcode==4) {
            const auto& prev=p.instructions[i-1];
            if (prev.format==Format::Sop2 && prev.opcode==21 &&
                !ops[i-1].quad_vote && !ops[i-1].masked)
                next |= pair((prev.lo>>16)&127);
        }
        in[i+1]&=next;
    }
}

} // namespace armgt::direct::lower
