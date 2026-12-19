#include <armgt/direct/compiler.hpp>

#include "bindings.hpp"
#include "full_exec.hpp"
#include "quad_broadcast.hpp"
#include "resource_lane.hpp"
#include "root_alias.hpp"
#include "sparse_status.hpp"
#include "spills.hpp"
#include "uniform_lane.hpp"
#include <armgt/direct/buffer.hpp>
#include <armgt/direct/relative.hpp>
#include <armgt/direct/vector.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstdlib>
#include <optional>
#include <utility>

namespace armgt::direct {
namespace {

using namespace lower;

bool PrefixLaneResourcesEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_PS_PREFIX_LANE_RESOURCES");
        return flag && std::string_view(flag) == "1";
    }();
    return enabled;
}

FragmentInfo Reject(Failure failure, U pc = 0, Text reason = {}) {
    FragmentInfo out;
    out.failure = failure;
    out.error_pc = pc;
    out.reason = std::move(reason);
    return out;
}

// AMD's scalar masks have one bit per lane. For fragment arithmetic a mask
// has only the current invocation's bit. Both halves hold its all-bits
// encoding until explicitly overwritten by an ordinary scalar instruction.
Text Test(U pair) {
    return "((" + Name(pair) + "|" + Name(pair+1) + ")!=0u)";
}

bool Vector(const Instruction& ins, const VectorOp& op, bool active, Operation& dst) {
    if (op.form != VectorForm::Normal) return false;
    std::array<Text,3> src;
    for (U j=0; j<op.count; ++j) {
        src[j] = Source(op.src[j],ins.hi);
        if (src[j].empty()) return false;
    }
    auto expr = EmitVector(ins,src,op.mask_src == 0xffff ? Text{} : Test(op.mask_src));
    if (expr.value.empty() != (op.dst == 0xffff) ||
        expr.mask.empty() != (op.mask_dst == 0xffff)) return false;
    if (!expr.value.empty()) {
        dst.masked = !active;
        dst.Write(op.dst, std::move(expr.value));
    }
    if (!expr.mask.empty()) {
        if (op.mask_dst >= exec || op.mask_dst == 124) return false;
        // CMPX clears inactive bits in both destinations. Carry-producing
        // ALU ops update the same lane as their VGPR write.
        dst.mask_test = !active && op.dst == 0xffff;
        if (dst.mask_test)
            expr.mask = Test(exec) + "&&(" + expr.mask + ")";
        dst.setup = "const uint pred=0u-uint(" + expr.mask + ");\n";
        dst.Write(op.mask_dst, "pred");
        dst.Write(op.mask_dst+1, "pred");
        if (op.writes_exec) {
            dst.Write(exec, "pred");
            dst.Write(exec+1, "pred");
        }
    }
    return true;
}

// A compiler sometimes uses a dedicated VGPR as a bank of scalar saves.
// WRITELANE/READLANE ignore EXEC. Each invocation can keep a private copy
// only when every write is unconditional and the saved value is uniform.
struct ScalarLaneSpills {
    U bank=slots, first=0, last_read=0;

    bool Lower(const Instruction& ins, const VectorOp& v, const FragmentState& state,
               U i, Operation& op) {
        const bool save=v.form==VectorForm::WriteLane;
        const U slot=v.src[1]-128u, reg=save?v.dst:v.src[0], scalar=save?v.src[0]:v.dst;
        if (ins.format!=Format::Vop2 || ins.words!=1 || state.extra_lds_bytes || slot>=64 ||
            scalar>=state.sgprs || reg<vgpr || reg>=vgpr+state.vgprs) return false;
        if (bank==slots) { bank=reg; first=i; }
        if (reg!=bank) return false;
        if (!save) last_read=i;
        op.spill_source=save?scalar:spill+slot;
        op.Write(save?spill+slot:scalar,Name(op.spill_source));
        return true;
    }

    // A restore must not race an earlier scalar load to the same register,
    // even on a skipped wait or a loop backedge. Union outstanding writes
    // at joins; a full LGKM drain is the only retirement we rely on.
    bool Retired(const Frontend& ir) const {
        const auto& p=ir.program;
        const U n=ir.ops.size();
        std::vector<std::bitset<104>> pending(n+1);
        bool changed;
        do {
            changed=false;
            for (U i=0; i<n; ++i) {
                auto out=pending[i];
                const auto& ins=p.instructions[i];
                const auto& op=ir.ops[i];
                if (ins.format==Format::Sopp && ins.opcode==12 && !(ins.lo&0x1f00u)) out.reset();
                if (ins.format==Format::Smrd || (ins.format==Format::Sop1 && ins.opcode==4 &&
                    (ins.lo&255u)==exec)) {
                    for (const auto& w:op.writes) {
                        if (w.dst>=out.size()) continue;
                        if (out[w.dst]) return false;
                        if (ins.format==Format::Smrd) out.set(w.dst);
                    }
                }
                if (ins.format==Format::Vop2 && (ins.opcode==1 || ins.opcode==2) &&
                    out[ins.opcode==1 ? op.writes.front().dst : op.spill_source]) return false;
                const U target=p.control[i].target;
                if (target<=i && (out&~pending[target]).any()) changed=true;
                pending[target]|=out;
                if (target!=i+1 && ins.format==Format::Sopp && ins.opcode!=1 && ins.opcode!=2)
                    pending[i+1]|=out;
            }
        } while (changed);
        return true;
    }

    bool Validate(Frontend& ir) const {
        if (bank==slots) return true;
        if (!last_read || !ir.relative.empty()) return false;
        auto& p=ir.program;
        auto& ops=ir.ops;
        auto a=Analyze(p,ops);
        if (a.pc[first].needed[bank]) {
            // The allocator can recycle the bank after its last read. A
            // masked overwrite is a kill only if EXEC covers every lane.
            U at=last_read+1;
            while (at<ops.size() && !a.pc[at].written[bank]) ++at;
            if (at==ops.size() || !ops[at].masked || ops[at].writes.size()!=1) return false;
            const auto format=p.instructions[at].format;
            // Only a pure, single-result vector operation. Liveness below
            // must still prove the new value does not read the old bank.
            if (format!=Format::Vop1 && format!=Format::Vop2 && format!=Format::Vop3) return false;
            std::vector<bool> required(ops.size());
            required[at]=true;
            if (!FullExecAt(p,ops,required)) return false;
            ops[at].masked=false;
            a=Analyze(p,ops);
            if (a.pc[first].needed[bank]) return false;
        }
        enum class Value { Unknown, Data, Flag, Low, High };
        std::array<Value,104> scalars{};
        std::array<Value,64> saved{};
        std::array<U,2> restored{};
        const U n=ops.size();
        U prefix=n, mask=slots;
        bool entry=true;
        for (U i=0; i<n; ++i) {
            const auto& ins=p.instructions[i];
            const auto& pc=a.pc[i];
            const auto& step=p.control[i];
            if (step.action!=FlowAction::Execute || step.loop) prefix=std::min(prefix,i);
            if (step.target<=last_read && i>last_read) return false;
            if (i<=last_read && (pc.written[bank] ||
                (ins.format==Format::Vintrp && vgpr+((ins.lo>>18)&255)==bank))) return false;
            for (const auto& w:ops[i].writes) {
                if (w.dst>=scalars.size()) continue;
                scalars[w.dst]=ins.format==Format::Smrd && !ir.resources.uses[i].dynamic
                    ? (ins.opcode==0 ? Value::Flag : Value::Data) : Value::Unknown;
            }
            if (entry && i<prefix && ins.format==Format::Sop1 && ins.opcode==4 && (ins.lo&255)==exec) {
                const U dst=(ins.lo>>16)&127;
                if (dst+1<scalars.size()) {
                    scalars[dst]=Value::Low;
                    scalars[dst+1]=Value::High;
                }
            }
            if (pc.written[exec] || pc.written[exec+1]) entry=false;
            if (ins.format!=Format::Vop2 || (ins.opcode!=1 && ins.opcode!=2)) continue;
            auto& op=ops[i];
            if (op.writes.size()!=1 || op.spill_source==slots) return false;
            const U dst=op.writes.front().dst, src=op.spill_source;
            if (ins.opcode==2) {
                if (i>=prefix || i>=last_read || saved[dst-spill]!=Value::Unknown ||
                    scalars[src]==Value::Unknown) return false;
                saved[dst-spill]=scalars[src];
            } else {
                const Value val=saved[src-spill];
                if (val==Value::Unknown) return false;
                if (val==Value::Data || val==Value::Flag) {
                    op.waited_scalar_flag=val==Value::Flag;
                    continue;
                }
                const U half=val==Value::High;
                if ((dst&1)!=half || restored[half] || (mask!=slots && (dst&~1u)!=mask)) return false;
                mask=dst&~1u;
                restored[half]=i;
                scalars[dst]=val;
            }
        }
        if (!Retired(ir)) return false;
        if (mask==slots) return true;
        // Entry coverage is a mask, not a numeric constant. Only accept a
        // terminal pair restore directly before the exports. The entry mask
        // for the current fragment is all ones; no helper work follows it.
        U tail=n-1;
        while (tail && p.instructions[tail-1].format==Format::Exp) --tail;
        if (!tail || tail==n-1 || p.instructions[--tail].lo!=(0xbefe0400u|mask) ||
            scalars[mask]!=Value::Low || scalars[mask+1]!=Value::High) return false;
        for (U i=0; i<tail; ++i) {
            const U target=p.control[i].target;
            if (target>tail || p.control[i].action==FlowAction::End) return false;
            for (U h=0; h<2; ++h) {
                const U at=restored[h];
                if (!at) continue;
                if ((i<at && target>at) || (i>=at && target<=at)) return false;
                if (i<=at) continue;
                const U r=mask+h;
                const auto& pc=a.pc[i];
                if (pc.condition[r] || pc.setup[r] || pc.written[r]) return false;
                for (U j=0; j<ops[i].writes.size(); ++j)
                    if (a.inputs[pc.first+j][r]) return false;
            }
        }
        p.instructions[tail].lo=0xbefe04c1u;
        ops[tail]={};
        return Scalar(p.instructions[tail],ops[tail]);
    }
};

bool LowerMaskedQuad(Frontend& ir, const IoState& io) {
    const auto group=ProveMaskedQuad(ir,io);
    if (!group) return false;
    auto& ops=ir.ops;
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const U join=p.control[group->branch].target;
    const auto outside=Analyze(p,ops).pc[join].needed;
    bool live_output=false;
    for (U i=group->branch+1; i<join && !live_output; ++i) {
        if (i==group->compare) continue;
        for (const auto& w : ops[i].writes)
            if (outside[w.dst]) { live_output=true; break; }
    }
    if (!live_output) {
        // ProveMaskedQuad proved this region writes only VGPRs (plus the local
        // CMPX) with no side effects, and `join` restores EXEC. When none of
        // those VGPRs are needed at `join` (e.g. a depth/stencil cutout pass),
        // elide the dead body so masked writes cannot leak undeclared VGPRs.
        for (U i=group->branch+1; i<join; ++i) ops[i]={};
        return true;
    }
    // The branch becomes quad-uniform. Reapply the original EXEC to
    // writes that were unconditional on its old lane-local fallthrough.
    ops[group->branch].quad_vote=true;
    for (U i=group->branch+1;i<group->compare;++i) {
        auto& op=ops[i];
        if (op.writes.empty()) continue;
        op.masked=true;
        const auto& ins=code[i];
        if (IsQuadBroadcast(ins)) {
            const auto src=Name(vgpr+(ins.hi&255));
            op.writes.front().expr="quad_broadcast("+Test(exec)+"?"+src+":0u, "+
                                   std::to_string(ins.lo&3)+"u)";
        }
    }
    const auto& cmp=code[group->compare];
    const auto v=DecodeVector(cmp);
    auto& op=ops[group->compare];
    op={};
    return v && Vector(cmp,*v,false,op) && op.mask_test;
}

bool Exports(const Program& p, bool& kill) {
    // Every exit must be reached through its own DONE export. Data-less
    // exports count as kills only after an explicit EXEC=0. A branch into
    // the middle of an export sequence would invalidate that proof.
    std::vector<bool> target(p.instructions.size()+1);
    for (U i=0; i<p.instructions.size(); ++i)
        if (p.control[i].target != i+1) target[p.control[i].target] = true;
    for (U i=0; i<p.instructions.size(); ++i) {
        const auto& inst = p.instructions[i];
        if (p.control[i].action == FlowAction::End) {
            if (!i || target[i] || p.instructions[i-1].format != Format::Exp ||
                !(p.instructions[i-1].lo & 2048)) return false;
        }
        if (inst.format != Format::Exp) continue;
        if (i+1>=p.instructions.size()) return false;
        if (bool(inst.lo & 2048) != (p.control[i+1].action == FlowAction::End)) return false;
        if (i && p.instructions[i-1].format == Format::Exp && target[i]) return false;
        if (!(inst.lo & 15)) {
            if (!i || target[i] || p.instructions[i-1].lo != 0xbefe0480u) return false;
            kill = true;
        }
    }
    return true;
}

bool ChangesExec(const Operation& op) {
    return std::any_of(op.writes.begin(),op.writes.end(),[](const auto& w) {
        return w.dst == exec || w.dst == exec+1;
    });
}

// S_AND_SAVEEXEC_B64 saves the outer coverage mask and selects the
// material. If any pixel passes, S_WQM_B64 temporarily enables its helpers
// for texture-coordinate arithmetic. Restore the selected pixels from VCC
// before sampling, then the outer mask at the join.
bool MaterialQuad(Frontend& ir, U i, std::optional<U>& material) {
    const auto& p=ir.program;
    auto& ops=ir.ops;
    const auto& code=p.instructions;
    if (material || i<4 || code[i].lo!=0xbefe0a7eu || code[i-1].lo!=0xbeea047eu) return false;
    U j=i-1;
    while (j && code[j-1].format==Format::Smrd) --j;
    if (j<3) return false;
    const U branch=j-1, save=j-2, join=p.control[branch].target;
    const U pair=(code[save].lo>>16)&127u;
    if (code[save-1].format!=Format::Vopc || code[save-1].opcode>7 ||
        (code[save].lo&0xff80ffffu)!=0xbe80246au || pair>=104 || (pair&1) ||
        code[branch].format!=Format::Sopp || code[branch].opcode!=8 ||
        p.control[branch].action!=FlowAction::SkipIf || join<=i+1 || join>=code.size() ||
        code[join].lo!=(0xbefe0400u|pair) || p.control[join].action!=FlowAction::Execute)
        return false;
    bool prologue=false;
    for (U k=0;k<code.size();++k) {
        const auto& ins=code[k];
        const auto& flow=p.control[k];
        if (!prologue) {
            if (ins.lo==0xbefe0a7eu && k<save) prologue=true;
            else if (ins.format!=Format::Smrd &&
                     !(ins.format==Format::Sop1 && (ins.opcode==3 || ins.opcode==4) &&
                       ((ins.lo>>16)&127u)<126u)) return false;
        }
        // All lanes must reach the same vote. No jump may bypass the save,
        // re-enter the helper region, or skip the outer restore.
        if (ins.format==Format::Ds || ops[k].whole_quad || (k<save-1 && flow.target>save-1) ||
            (k>i && flow.target<=i) || (k>i && k<join && flow.target>join) ||
            (k>=join && flow.target<join)) return false;
        if (k>=j && k<=i && (flow.action!=FlowAction::Execute || flow.loop || flow.close))
            return false;
    }
    bool waited=j==i-1;
    for (U k=j;k+1<i;++k)
        if (ir.resources.uses[k].dynamic) return false;
    U restored=0;
    for (U k=i+1;k<join;++k) {
        const auto& ins=code[k];
        if (p.control[k].action!=FlowAction::Execute || p.control[k].loop || p.control[k].close)
            return false;
        if (ins.lo==0xbefe046au) { restored=k; break; }
        if (ins.format==Format::Sopp && ins.opcode==12 && !(ins.lo&0x1f00u)) {
            waited=true;
            continue;
        }
        if (ins.format==Format::Sop1 && ins.opcode==3) {
            if (((ins.lo>>16)&127u)>=104 || ((ins.lo&255u)!=128 && (ins.lo&255u)!=255)) return false;
            continue;
        }
        const auto v=DecodeVector(ins);
        if (!waited || !v || v->form!=VectorForm::Normal || v->dst<vgpr || v->dst>=slots ||
            v->mask_src!=0xffff || v->mask_dst!=0xffff || v->writes_exec) return false;
    }
    if (!restored || !waited) return false;
    for (U k=restored+1;k<join;++k)
        if (p.control[k].target<=restored) return false;
    material=branch;
    ops[branch].quad_vote=true;
    ops[i].whole_quad=true;
    ops[i].Write(exec,"0xffffffffu");
    ops[i].Write(exec+1,"0xffffffffu");
    ops[i].Write(scc,"true");
    return true;
}

// Check all paths after lowering, including the masked body that follows
// the helper restore. Scalar side effects cannot escape the material.
bool ProveMaterialQuad(const Frontend& ir, U branch) {
    const auto& p=ir.program;
    const U pair=(p.instructions[branch-1].lo>>16)&127u;
    const U join=p.control[branch].target;
    const auto& outside=ir.analysis.pc[join].needed;
    for (U k=branch+1;k<join;++k) {
        for (const auto& w:ir.ops[k].writes)
            if (w.dst==pair || w.dst==pair+1 || (w.dst<vgpr && outside[w.dst])) return false;
    }
    std::vector<bool> required(p.instructions.size());
    required[branch-1]=true;
    return FullExecAt(p,ir.ops,required);
}


// Alpha-test idiom. Keep the surviving pixel mask in its original SGPR
// pair but execute the material for all four helper lanes if any survives.
// Only the final export can discard. A lane-local branch here breaks implicit
// texture gradients at the boundary of cutouts.
bool WholeQuad(const Program& p, std::size_t i, std::vector<Operation>& ops,
               std::optional<U>& early_branch) {
    const auto& code = p.instructions;
    const U saved = code[i].lo & 255u;
    if (saved >= 104 || saved%2 || ((code[i].lo >> 16) & 127) != exec) return false;
    std::size_t branch = i;
    bool lane_tail = false;
    while (branch) {
        const auto before = branch - 1;
        const auto& read = code[before];
        if (read.format == Format::Smrd && !lane_tail) {
            const U dst = (read.lo >> 15) & 127, width = 1u << (read.opcode & 7);
            if (dst < saved+2 && dst+width > saved) return false;
        } else if (PrefixLaneResourcesEnabled() && read.format == Format::Vop2 && read.opcode == 1 &&
                   ops[before].spill_source >= spill && ops[before].spill_source < spill+64 &&
                   ops[before].writes.size() == 1) {
            const U dst = ops[before].writes.front().dst;
            if (dst >= 104 || (dst >= saved && dst < saved+2)) return false;
            lane_tail = true;
        } else break;
        if (p.control[before].action != FlowAction::Execute || p.control[before].loop ||
            p.control[before].close) return false;
        branch = before;
    }
    if (lane_tail) {
        // These scalar restores do not change SCC or the vote's saved mask.
        // Require the scheduled full scalar-load retirement before the tail.
        if (!branch || code[branch-1].format != Format::Sopp || code[branch-1].opcode != 12 ||
            (code[branch-1].lo & 0x1f00u) || p.control[branch-1].action != FlowAction::Execute ||
            p.control[branch-1].loop || p.control[branch-1].close) return false;
        --branch;
    }
    if (branch < 2) return false;
    --branch;
    const auto& skip = p.control[branch];
    if (code[branch].format != Format::Sopp || code[branch].opcode != 4 ||
        skip.action != FlowAction::SkipIf || skip.target+3 != code.size() ||
        code[skip.target].lo != 0xbefe0480u || code[skip.target+1].format != Format::Exp ||
        (code[skip.target+1].lo & 15u)) return false;
    // The scheduler may insert a scalar move (often to m0) between the
    // mask update and SCC0. Resolve the same producer when revisiting a vote.
    const auto producer = [&](std::size_t at) -> std::optional<std::size_t> {
        if (!at) return std::nullopt;
        std::size_t update = at-1;
        if (update && code[update].format == Format::Sop1 && code[update].opcode == 3) {
            const U dst = (code[update].lo >> 16) & 127;
            if (dst == saved || dst == saved+1 || (code[update].lo & 255u) == 253) return std::nullopt;
            --update;
        }
        if (code[update].format != Format::Sop2 || code[update].opcode != 21 ||
            ((code[update].lo >> 16) & 127) != saved) return std::nullopt;
        return update;
    };
    const auto current = producer(branch);
    if (!current) return false;
    const std::size_t update = *current;
    // Require a reconverged quad at the vote. Preserve the branch's
    // dataflow proof if more control-flow forms are added in the future.
    std::size_t previous = 0;
    std::optional<std::size_t> early_vote;
    for (std::size_t k=0; k<branch; ++k) {
        const auto& ctrl = p.control[k];
        // An enclosing then-arm must not jump past the instruction
        // that sets SCC and arrive at its vote with a stale predicate.
        if (ctrl.action == FlowAction::Else && ctrl.target > update) return false;
        if (ctrl.action == FlowAction::SkipIf && ctrl.target > update) {
            // Consecutive alpha tests can refine the same saved mask.
            // The earlier proven vote branches uniformly for the quad.
            std::size_t expand = k+1;
            while (expand < update && code[expand].format == Format::Smrd) ++expand;
            const auto earlier = producer(k);
            if (!earlier || expand >= update || ctrl.target!=skip.target || code[k].opcode!=4 ||
                (code[update].lo&255u)!=saved) return false;
            if (!ops[*earlier].quad_vote) {
                // A material already running under WQM may refine coverage
                // without expanding EXEC again. Its first SCC0 must also be
                // quad-uniform or dead lanes stop providing derivatives.
                if (previous || early_branch || *earlier+1!=k || (code[*earlier].lo&255u)!=saved ||
                    ops[*earlier].writes.empty() || ops[*earlier].writes.front().dst!=scc)
                    return false;
                std::size_t entry=0;
                while (entry<*earlier && QuadSetup(code[entry])) ++entry;
                if (entry==*earlier || code[entry].lo!=0xbefe0a7eu) return false;
                for (std::size_t a=0; a<*earlier; ++a)
                    if (p.control[a].target>*earlier) return false;
                for (std::size_t a=k+1; a<update; ++a)
                    if (p.control[a].target<=k) return false;
                early_vote=*earlier;
                previous=k;
                continue;
            }
            if (early_vote || !ops[expand].whole_quad || (code[expand].lo&255u)!=saved) return false;
            previous = expand;
        }
        if (ctrl.action == FlowAction::BackEdge && k >= update) return false;
    }
    // Temporary EXEC narrowing is legal only if every path restores
    // whole-quad execution before this vote. The saved pixel mask itself
    // must survive intact, even across a lane-selecting branch.
    if (previous) {
        for (std::size_t k=previous+1; k<update; ++k)
            for (const auto& w : ops[k].writes)
                if (w.dst == saved || w.dst == saved+1) return false;
        // Later operations have not yet been lowered. They cannot be
        // predecessors of the point we are proving.
        for (std::size_t k=update; k<code.size(); ++k)
            if (p.control[k].target<=update && p.control[k].action!=FlowAction::End) return false;
        std::vector<bool> required(code.size());
        required[update] = true;
        if (early_vote) required[*early_vote]=true;
        if (!FullExecAt(p,ops,required)) return false;
    }
    for (const auto& ctrl : p.control)
        if (ctrl.action == FlowAction::BackEdge && ctrl.target <= i &&
            p.control[ctrl.target].loop && ctrl.target >= update) return false;
    auto& writes = ops[update].writes;
    if (writes.empty() || writes.front().dst != scc) return false;
    if (early_vote) {
        early_branch=static_cast<U>(*early_vote+1);
        auto& vote=ops[*early_vote];
        vote.writes.front().expr="quad_any("+vote.writes.front().expr+")";
        vote.quad_vote=true;
    }
    writes.front().expr = "quad_any(" + writes.front().expr + ")";
    ops[update].quad_vote = true;
    ops[i].whole_quad = true;
    ops[i].Write(exec, "0xffffffffu");
    ops[i].Write(exec+1, "0xffffffffu");
    ops[i].Write(scc, "true");
    return true;
}

void ReplaceRelative(const RelativeLoop& group, Program& p, Operation& op) {
    // The matcher proves that only the three selected VGPRs are observable
    // outside this lane-grouping loop. Keep the surrounding EXEC predicate.
    for (std::size_t i=group.begin; i<group.end; ++i) {
        auto& step = p.control[i];
        step.loop = false;
        step.action = FlowAction::Execute;
        step.target = static_cast<U>(i+1);
        if (i != group.begin) step.close = 0;
    }
    --p.loops;
    for (U j=0; j<3; ++j) {
        const auto base = vgpr + group.base[j];
        op.Write(vgpr+group.dst[j], "(" + Name(vgpr+group.index) + "==0u?" +
                 Name(base) + ":" + Name(base+3) + ")");
    }
}

bool InRange(const Registers& regs, const FragmentState& state) {
    for (U r=state.vgprs; r<256; ++r)
        if (regs[vgpr+r]) return false;
    for (U r=state.sgprs; r<104; ++r)
        if (regs[r]) return false;
    for (U r=108; r<124; ++r)
        if (regs[r]) return false;
    return true;
}

void SourceText(Fragment& result, const FragmentState& state, const Frontend& ir) {
    const auto& io = ir.io;
    const auto& layout = ir.layout;
    const auto& analysis = ir.analysis;
    const bool returns_value=result.outputs || result.writes_depth;
    const auto body = Emit(ir.program,ir.ops,analysis,returns_value);
    Text vars;
    for (U r=0; r<slots; ++r) {
        const bool input = r>=vgpr && r<vgpr+io.input_vgprs;
        if (!analysis.registers[r] && !input) continue;
        Text value = r==scc ? "false" : "0u";
        if (analysis.pc[0].needed[r]) {
            if (r < state.user_sgprs) {
                value = "args.user[" + std::to_string(r) + "]";
            } else if (r == exec || r == exec+1) {
                value = "0xffffffffu";
            }
        }
        vars += (r==scc ? "bool " : "uint ") + Name(r) + "=" + value + ";\n";
    }
    auto& s = result.msl;
    s.reserve(body.size()+vars.size()+layout.parameters.size()+8192);
    s = "#include <metal_stdlib>\nusing namespace metal;\n";
    if (ir.uses_math) s += VectorHelpers();
    if (layout.images) s += ImageHelpers();
    if (layout.loads) s += BufferLoadMSL();
    if (result.uses_parameters)
        s += "struct DirectParameters{uint user[16];uint bytes[31];uint stride[31];};\n";
    s += io.declarations;
    s += returns_value ? "\nfragment DirectOutput " : "\nfragment void ";
    s += kFragmentEntry;
    s += "(";
    s += io.parameters;
    if (result.uses_parameters) {
        if (!io.parameters.empty()) s += ",\n";
        s += "constant DirectParameters& args [[buffer(0)]]";
    }
    if (!layout.parameters.empty()) {
        if (!io.parameters.empty() || result.uses_parameters) s += ",\n";
        s += layout.parameters;
    }
    s += returns_value ? "){\nDirectOutput result{};\n" : "){\n";
    s += vars;
    s += io.init;
    s += body;
    s += "}\n";
}

} // namespace

FragmentInfo lower::Prepare(std::span<const U> words, const FragmentState& state, Frontend& ir) {
    if (!state.vgprs || state.vgprs > 256 || state.sgprs > 104 ||
        state.user_sgprs > 16 || state.user_sgprs > state.sgprs)
        return Reject(Failure::State);
    auto& p = ir.program;
    p = AnalyzeFlow(words);
    if (!p) return Reject(Failure::Control, p.error_pc, std::to_string(U(p.error)));
    FragmentInfo result;
    result.instruction_count = static_cast<U>(p.instructions.size());
    if (!Exports(p, result.may_discard)) return Reject(Failure::Exports);
    auto interface = state.io;
    interface.null_exports_killed = result.may_discard;
    auto& io = ir.io;
    io = PlanIo(interface, p.instructions);
    if (!io) return Reject(Failure::Interface, 0, io.error);
    auto& plan = ir.resources;
    plan = AnalyzeResources(words, p.instructions, state.user_sgprs);
    if (!plan && plan.error == ResourceError::Unresolved && PrefixLaneResourcesEnabled()) {
        auto rescued = detail::AnalyzeFragmentPrefixLaneResources(words, p.instructions, state.user_sgprs);
        if (rescued) plan = std::move(rescued);
    }
    if (!plan) return Reject(Failure::Resource, plan.error_pc, std::to_string(U(plan.error)));
    // A single linear R32_FLOAT X fetch is bit-identical to a checked
    // dword load. Keep the formatted provenance and require an exact live
    // descriptor at bind time. Only normalize IDXEN, zero displacement.
    if (state.indexed_r32_float) {
        for (std::size_t i=0; i<p.instructions.size(); ++i) {
            auto& ins=p.instructions[i];
            auto& use=plan.uses[i];
            if (!use.formatted) continue;
            if (ins.format!=Format::Mubuf || ins.lo!=0xe0002000u || (ins.hi>>24)!=128 ||
                !use.vector_index || use.vector_offset || use.offset_bytes || use.resource>=plan.resources.size())
                return Reject(Failure::Buffer,ins.pc,"unsupported formatted load");
            ins.lo=0xe0302000u;
            ins.opcode=12;
            use.formatted=false;
            use.width_bytes=4;
        }
    }
    auto& layout = ir.layout;
    if (auto failure=Bind(state,plan,p,layout); failure!=Failure::None)
        return Reject(failure);
    if (state.io.triplet && layout.buffers>=triangle::IndexSlot)
        return Reject(Failure::Limits,0,"vertex triplet buffer slot collision");
    auto& ops = ir.ops;
    ops.resize(p.instructions.size());
    bool active=true, prologue=true, has_spills=false, has_broadcasts=false;
    ScalarLaneSpills lanes;
    std::optional<U> first_lane, material, early_branch;
    for (std::size_t i=0; i<p.instructions.size(); ++i) {
        const auto& ins = p.instructions[i];
        const auto& ctrl = p.control[i];
        auto& op = ops[i];
        const auto& use = plan.uses[i];
        if (ctrl.close || ctrl.loop) active=false;
        if (ctrl.action != FlowAction::Execute) {
            prologue = false;
            if (ctrl.action == FlowAction::End) {
                if (!active) {
                    op.effect = "if((s126|s127)==0u)discard_fragment();\n";
                    result.may_discard = true;
                }
            } else if (ctrl.action == FlowAction::SkipIf || ctrl.action == FlowAction::BreakIf) {
                if (ins.opcode == 8) active=true;
                if (ins.opcode == 9) active=false;
            } else if (ctrl.action == FlowAction::Else || ctrl.action == FlowAction::BackEdge) {
                active = false;
            }
            continue;
        }
        switch (ins.format) {
        case Format::Sop1: case Format::Sop2: case Format::Sopk:
        case Format::Sopp: case Format::Sopc:
            if (ins.format == Format::Sop1 && ins.opcode == 10 && !prologue) {
                if (!WholeQuad(p,i,ops,early_branch) && !MaterialQuad(ir,i,material)) return Reject(Failure::Scalar,ins.pc);
                active = true;
            } else if (!Scalar(ins,op)) return Reject(Failure::Scalar,ins.pc);
            break;
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: {
            const auto v = DecodeVector(ins);
            if (!v) return Reject(Failure::Vector,ins.pc);
            if (v->form == VectorForm::ReadFirstLane) {
                const auto matched = MatchRelativeLoop(p.instructions,i,state.vgprs,state.sgprs);
                if (!matched) {
                    if (ins.format!=Format::Vop1) return Reject(Failure::Lane,ins.pc);
                    // Provisional until the EXEC and uniformity proofs below.
                    if (!first_lane) first_lane=ins.pc;
                    op.Write(v->dst,Name(v->src[0]));
                    break;
                }
                op.masked = !active;
                ReplaceRelative(*matched,p,op);
                ir.relative.push_back(*matched);
                ++result.relative_loops;
                i = matched->end-1;
                break;
            }
            if (v->form == VectorForm::MaskCountHigh || v->form == VectorForm::MaskCountLow) {
                if (!state.extra_lds_bytes) return Reject(Failure::Lane,ins.pc);
                has_spills=true;
                break;
            }
            if (v->form==VectorForm::ReadLane || v->form==VectorForm::WriteLane) {
                if (!lanes.Lower(ins,*v,state,i,op)) return Reject(Failure::Lane,ins.pc);
                break;
            }
            if (v->form != VectorForm::Normal) return Reject(Failure::Lane,ins.pc);
            if (!Vector(ins,*v,active,op)) return Reject(Failure::Vector,ins.pc);
            ir.uses_math |= !(ins.format == Format::Vop1 && ins.opcode == 1);
            break;
        }
        case Format::Vintrp: {
            const auto& step = io.steps[i];
            if (step.dst != IoNoRegister) {
                if (step.dst >= 256 || step.expr.empty()) return Reject(Failure::Interface,ins.pc);
                op.Write(vgpr+step.dst,step.expr);
                op.masked = !active;
            }
            break;
        }
        case Format::Exp:
            op.effect = io.steps[i].code;
            break;
        case Format::Ds:
            if (IsQuadBroadcast(ins)) {
                const U src=ins.hi&255, dst=ins.hi>>24;
                if (src>=state.vgprs || dst>=state.vgprs) return Reject(Failure::Lane,ins.pc);
                op.Write(vgpr+dst,"quad_broadcast("+Name(vgpr+src)+", "+std::to_string(ins.lo&3)+"u)");
                has_broadcasts=true;
                break;
            }
            if (!LowerSpill(ins,state,op)) return Reject(Failure::Lane,ins.pc,"unsupported spill");
            op.masked = !active;
            has_spills=true;
            break;
        case Format::Smrd:
            if (!ScalarLoad(ins,use,layout,op)) return Reject(Failure::Buffer,ins.pc);
            break;
        case Format::Mubuf:
            if (!VectorLoad(ins,use,layout,op)) return Reject(Failure::Buffer,ins.pc);
            op.masked = !active;
            break;
        case Format::Mimg: {
            const auto image=DecodeImage(p,i);
            if (!image || !Image(*image,use,layout,op)) return Reject(Failure::Image,ins.pc);
            if (io.steps[i].requires_2d_sample) {
                const auto& view=layout.bindings[use.resource].image;
                if (view->kind!=ImageKind::D2 || view->IsInactive())
                    return Reject(Failure::Interface,ins.pc,"unproved 2D sample between VINTRP steps");
            }
            result.images.push_back({use.resource,use.sampler,*image});
            op.masked = !active;
            break;
        }
        default: return Reject(Failure::Unsupported,ins.pc);
        }
        if (ChangesExec(op) && !(ins.format == Format::Sop1 && ins.opcode == 10)) {
            active = false;
            prologue = false;
        }
    }
    if (!lanes.Validate(ir)) return Reject(Failure::Lane,p.instructions[lanes.first].pc,"unproven scalar spill");
    // Control-flow joins invalidate the fast linear activity tracker.
    // Remove conservative discard tests only after proving every exit and
    // ruling out explicit null exports, before the common liveness pass.
    if (result.may_discard && !interface.null_exports_killed && FullExecAtEveryExit(p,ops)) {
        for (U i=0; i<p.instructions.size(); ++i)
            if (p.control[i].action==FlowAction::End) ops[i].effect.clear();
        result.may_discard=false;
    }
    if (first_lane && (has_spills || !ir.relative.empty() || p.loops))
        return Reject(Failure::Lane,*first_lane,has_spills ? "readfirstlane with spills" :
                      !ir.relative.empty() ? "readfirstlane with relative access" : "readfirstlane with loop");
    if (!has_spills && ir.relative.empty()) {
        const auto inputs=interface.input_addr & 0x77u;
        const U reused=(inputs & ~U(io.raw_barycentric_mask)) ? 2u*std::popcount(inputs) : 0u;
        std::vector<bool> nonzero;
        if (p.loops) RefineLoopExec(p,ops,reused);
        else RefineExec(p,ops,reused,first_lane ? &nonzero : nullptr);
        if (first_lane)
            if (auto pc=CheckUniformReads(ir,nonzero)) return Reject(Failure::Lane,*pc,"unproven uniform read");
    }
    std::vector<U> quad_samples;
    if (has_broadcasts && !ProveQuadBroadcasts(ir,interface,quad_samples)) {
        if (has_spills || first_lane || material || !LowerMaskedQuad(ir,interface))
            return Reject(Failure::Lane,0,"unproven quad broadcast");
    }
    if (has_spills || has_broadcasts) {
        if (auto err = ProveSpills(ir,state,has_spills,quad_samples))
            return Reject(Failure::Lane,err->pc,err->reason);
    } else ir.analysis = Analyze(p,ops);
    for (U i=0; i<p.instructions.size(); ++i) {
        const auto& ins = p.instructions[i];
        if (ins.format != Format::Mimg || !(ins.lo & (1u<<16))) continue;
        const auto& view = layout.bindings[plan.uses[i].resource].image;
        if (!view->sparse_depth_status && !view->IsInactive()) continue;
        const auto replacement=sparse::Prove(ir,i);
        if (!replacement)
            return Reject(Failure::Image,ins.pc,"unproven sparse depth feedback");
        // In the verified inactive case the ordinary shader forwards the
        // zero comparison result, never the +1.0 replacement. Prove limits
        // observation to status bit 0 and guarantees a preceding clear.
        if (view->IsInactive() && *replacement != 242u)
            return Reject(Failure::Image,ins.pc,"unproven inactive comparison fallback");
    }
    // A promoted SCC may steer the common discard branch only. Reject
    // any material that also consumes that predicate as lane-local data.
    if (early_branch && ir.analysis.pc[*early_branch+1].needed[scc])
        return Reject(Failure::Scalar,p.instructions[*early_branch].pc,"live early quad predicate");
    if (material && !ProveMaterialQuad(ir,*material))
        return Reject(Failure::Scalar,p.instructions[*material].pc,"unproven helper mask");
    const auto& body = ir.analysis;
    if (io.input_vgprs > state.vgprs || !InRange(body.registers, state)) return Reject(Failure::Register);
    const auto& incoming = body.pc[0].needed;
    if (incoming[scc] || incoming[124]) return Reject(Failure::Register);
    if (!io.output_mask && !interface.z_export_format) {
        if (result.may_discard && !(interface.depth_shader_control&(1u<<6)))
            return Reject(Failure::Exports,0,"disabled raster-depth discard");
        // All live operands influence coverage. Reject an implicit register
        // default that could incorrectly turn a cutout into an opaque draw.
        for (U r=state.user_sgprs; r<exec; ++r)
            if (incoming[r]) return Reject(Failure::Register,0,"undeclared coverage SGPR");
        for (U v=io.input_vgprs; v<state.vgprs; ++v)
            if (incoming[vgpr+v]) return Reject(Failure::Register,0,"undeclared coverage VGPR");
    }
    if (interface.z_export_format) {
        if (result.may_discard && !(interface.depth_shader_control&(1u<<6)))
            return Reject(Failure::Exports,0,"disabled MRTZ discard");
        // DepthExports proved that the first EXP is a scalar MRTZ write.
        // Never let a path that skips its producer read a zero-initialized
        // temporary in place of a declared fragment input.
        for (const auto& ins:p.instructions) {
            if (ins.format!=Format::Exp) continue;
            const U source=ins.hi&255u;
            if (source>=io.input_vgprs && incoming[vgpr+source])
                return Reject(Failure::Register,ins.pc,"undeclared MRTZ source");
            break;
        }
    }
    // Fused P1/P2 instructions read the qualified varying, not the raw
    // coordinates. Any other live use, even on just one branch, needs an
    // actual barycentric input of the correct mode and corner ordering.
    U live_barycentrics=0;
    for (U bit=0, reg=0; bit<7; ++bit) {
        if (!(interface.input_addr & (1u<<bit))) continue;
        if (incoming[vgpr+reg] || incoming[vgpr+reg+1]) live_barycentrics |= 1u<<bit;
        reg+=2;
    }
    if (live_barycentrics & ~U(io.raw_barycentric_mask)) {
        // A different raw qualifier changes only the signature and input
        // initialization. Native interpolation stays keyed to each source.
        io = PlanIo(interface,p.instructions,live_barycentrics);
        if (!io) return Reject(Failure::Interface,0,io.error);
    }
    result.uses_parameters = layout.dynamic || layout.loads;
    for (U r=0; r<state.user_sgprs; ++r)
        if (incoming[r]) result.uses_parameters = true;
    result.root_bound = root::Prove(ir);
    result.bindings = layout.bindings;
    if (state.prove_root_alias && result.root_bound) {
        const auto id=root::ProveAlias(ir,*result.root_bound);
        if (id!=kNoResource) result.bindings[id].root_alias=true;
    }
    result.outputs = io.output_mask;
    result.writes_depth = interface.z_export_format!=0;
    result.raster_depth_only = !result.outputs && IsRasterDepthOnly(
        interface.z_export_format, interface.depth_shader_control, interface.target_mask);
    result.approximate = io.approximate;
    result.triplet = state.io.triplet;
    result.removed_writes = body.removed;
    result.retained_writes = body.retained;
    return result;
}

Fragment CompileFragment(std::span<const std::uint32_t> words, const FragmentState& state) {
    Frontend ir;
    Fragment result;
    static_cast<FragmentInfo&>(result) = Prepare(words,state,ir);
    if (result.failure == Failure::None) SourceText(result,state,ir);
    return result;
}

} // namespace armgt::direct
