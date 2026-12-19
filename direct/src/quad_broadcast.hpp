#pragma once

#include "bindings.hpp"
#include "full_exec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cstdio>
#include <optional>

namespace armgt::direct::lower {

// Only static material flags loaded from a resolved scalar resource, or a
// proven whole-quad vote, may guard a cross-lane read. An arbitrary SCC
// may be lane-local in the translated program.
inline bool UniformQuadBranch(const Frontend& ir, U at, bool interpolated) {
    const auto& p=ir.program;
    const auto& ops=ir.ops;
    const auto& ins=p.instructions[at];
    if (p.control[at].action!=FlowAction::SkipIf || ins.format!=Format::Sopp ||
        ins.opcode!=4) return false;
    if (!interpolated && at+1<ops.size() && ops[at+1].whole_quad) return true;
    U reg=scc;
    bool waited=false;
    while (at) {
        if (p.control[at].close || p.control[at].loop) return false;
        --at;
        const auto& i=p.instructions[at];
        if (p.control[at].action!=FlowAction::Execute) return false;
        if (reg!=scc && i.format==Format::Sopp && i.opcode==12 && !(i.lo&0x1f00u))
            waited=true;
        if (std::ranges::none_of(ops[at].writes,[&](const auto& w){ return w.dst==reg; })) continue;
        if (reg!=scc)
            return ops[at].waited_scalar_flag ||
                   (waited && i.format==Format::Smrd && i.opcode==0 && !ir.resources.uses[at].dynamic);
        if (i.format!=Format::Sopc) return false;
        if (interpolated) {
            if (i.opcode!=7 || (i.lo&255u)!=128u) return false; // S_CMP_LG_U32 0, flag
            reg=(i.lo>>8)&255u;
        } else {
            if (i.opcode!=13 || ((i.lo>>8)&255u)!=128u) return false;
            reg=i.lo&255u;
        }
        if (reg>=104) return false;
    }
    return false;
}

// Only scalar setup may precede the initial whole-quad expansion. Some
// materials build constants with MOVK and BFM and drain LGKM before the
// first vector instruction. Neither half of EXEC may be a destination.
inline bool QuadSetup(const Instruction& ins) {
    const U dst=(ins.lo>>16)&127u;
    if (ins.format==Format::Smrd) return true;
    if (ins.format==Format::Sop1) return (ins.opcode==3 || ins.opcode==4) && dst<exec;
    if (ins.format==Format::Sopk) return ins.opcode==0 && dst<104;
    if (ins.format==Format::Sopp) return ins.opcode==12 && (ins.lo&65535u)==127u;
    if (ins.format!=Format::Sop2 || ins.opcode!=36 || (dst>=104 && dst!=vcc)) return false;
    // Inline integers 0..31 use scalar selectors 128..159.
    const U width=(ins.lo&255u)-128u, shift=((ins.lo>>8)&255u)-128u;
    return width && width<32 && shift<32 && width+shift<=32;
}

// CIK DS_SWIZZLE_B32 broadcasts a dword from another invocation, including
// helper lanes. Require whole-quad mode before vector work, one linear group
// of broadcasts and a full-EXEC definition for each source.
// Every branch skipping a definition must also skip the entire group.
inline bool ProveQuadBroadcasts(const Frontend& ir, const IoState& io, std::vector<U>& samples) {
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const auto& ops=ir.ops;
    const U n=static_cast<U>(code.size());
    U first=n,last=0,count=0,interpolated=0;
    std::array<std::uint8_t,256> lanes{};
    std::bitset<256> destinations;
    std::vector<bool> required(n);
    const auto fail_qb = [&](const char* why, U a = 0, U b = 0) {
        if (n >= 1000) {
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 12) {
                std::fprintf(stderr, "[qb-why] %s n=%u cnt=%u interp=%u first=%u last=%u a=%u b=%u\n",
                             why, n, count, interpolated, first, last, a, b);
            }
        }
        return false;
    };
    for (U i=0; i<n; ++i) {
        if (!IsQuadBroadcast(code[i])) continue;
        if (++count>15) return fail_qb("count>15", i);
        first=std::min(first,i);
        required[i]=true;
        last=i;
        const U src=vgpr+(code[i].hi&255u);
        U at=i;
        while (at && std::ranges::none_of(ops[at-1].writes,[&](const auto& w){ return w.dst==src; }))
            --at;
        if (!at || at>first) return fail_qb("writer-pos", i, at);
        const auto& writer=code[at-1];
        if (writer.format==Format::Vintrp) {
            // PlanIo has paired P1 and P2, checked the linked PARAM and
            // excluded partial sums, overwritten inputs and split pairs.
            // Accept only a native perspective varying at pixel center.
            const auto& step=ir.io.steps[at-1];
            const U attr=(writer.lo>>10)&63u;
            if (writer.opcode!=1 || (writer.lo&255u)!=1 || step.dst!=src-vgpr ||
                !step.reads.empty() || attr>=io.num_interp || io.input_cntl[attr]>=32)
                return fail_qb("vintrp", i, writer.opcode);
            lanes[src-vgpr]|=1u<<(code[i].lo&3u);
            destinations.set(code[i].hi>>24);
            ++interpolated;
        } else if (writer.format!=Format::Vop1 && writer.format!=Format::Vop2 &&
                   writer.format!=Format::Vop3) return fail_qb("writer-fmt", i, unsigned(writer.format));
        required[at-1]=true;
    }
    U guard = n;
    if (interpolated) {
        // Five distinct VGPRs each supply lanes 0, 1 and 2 exactly once.
        // The entire group is guarded by a single waited material flag.
        if (count!=15 || count!=interpolated || destinations.count()!=count ||
            std::ranges::count(lanes,7)!=5 || ir.io.approximate ||
            (io.input_addr&0x77u)!=1 || !ir.relative.empty() || !first) {
            const U flags = (unsigned(destinations.count()) & 31u) |
                            (unsigned(ir.io.approximate) << 5) |
                            (unsigned(!ir.relative.empty()) << 6);
            return fail_qb("interp-shape", flags, io.input_addr);
        }
        for (U k = first; k--;) {
            if (p.control[k].action == FlowAction::Execute) continue;
            if (p.control[k].target > last) guard = k;
            break;
        }
        if (guard >= first)
            return fail_qb("interp-guard", first, first ? p.control[first - 1].target : 0u);
        for (U r=0; r<lanes.size(); ++r)
            if (lanes[r] && destinations[r]) return fail_qb("interp-overlap", r);
    } else if (!count || count>9) return fail_qb("noninterp-count", count);
    bool whole=false;
    U next=n;
    std::vector<U> point(n);
    for (U i=n;i--;) {
        point[i]=next;
        if (required[i]) next=i;
    }
    for (U i=0;i<n;++i) {
        const auto& ins=code[i];
        const auto& flow=p.control[i];
        if (!whole) {
            if (ins.format==Format::Sop1 && ins.opcode==10 && !ops[i].whole_quad) whole=true;
            else if (!QuadSetup(ins)) return fail_qb("quad-setup", i, (unsigned(ins.format) << 16) | ins.opcode);
        } else if (interpolated && i<=last) {
            // Both halves of every interpolation and all cross-lane
            // reads must run under the original whole-quad expansion.
            if (i!=guard && flow.action!=FlowAction::Execute) return fail_qb("interp-flow", i, unsigned(flow.action));
            bool reuse=false;
            for (const auto& w:ops[i].writes) {
                if (w.dst==exec || w.dst==exec+1) return fail_qb("interp-exec", i, w.dst);
                if ((ins.format!=Format::Mimg && ins.format!=Format::Mubuf) || w.dst<vgpr)
                    continue;
                if (lanes[w.dst-vgpr]) return fail_qb("interp-lane-clobber", i, w.dst);
                reuse|=destinations[w.dst-vgpr];
            }
            // Only a sample in the straight-line prologue can reuse a
            // destination. CheckWaits must prove retirement before the flag.
            if (reuse) {
                if (i>=guard || ins.format!=Format::Mimg) return fail_qb("interp-reuse", i, unsigned(ins.format));
                samples.push_back(i);
            }
        }
        if (flow.target==i+1) continue;
        if (flow.target<=i) {
            if (i>=first && flow.target<=last) return fail_qb("back-edge", i, flow.target);
            continue;
        }
        if (i>=last || flow.target<=point[i]) continue;
        if (i>=first || flow.target<=last || !UniformQuadBranch(ir,i,interpolated!=0))
            return fail_qb("branch", i, flow.target);
    }
    if (!whole || !FullExecAt(p,ops,required)) return fail_qb("full-exec", unsigned(whole));
    return true;
}

struct MaskedQuad { U branch, compare; };

// Sea Islands ISA table 12.7. Disabled source lanes supply zero to a
// swizzle. Disabled destinations keep their prior contents. Run the
// shuffles convergently under a quad vote and retain EXEC as a data mask.
// The second EXECZ test exits inactive lanes before any further work.
inline std::optional<MaskedQuad> ProveMaskedQuad(const Frontend& ir, const IoState& io) {
    const auto& p=ir.program;
    const auto& code=p.instructions;
    const auto& ops=ir.ops;
    const U n=static_cast<U>(code.size());
    if (p.loops || !ir.relative.empty() || !ir.resources.resources.empty() ||
        io.input_addr!=2 || io.triplet || ir.io.approximate) return {};
    U first=n,count=0;
    for (U i=0;i<n;++i) {
        if (code[i].format!=Format::Ds) continue;
        if (!IsQuadBroadcast(code[i])) return {};
        first=std::min(first,i);
        if (i!=first+count) return {};
        ++count;
    }
    if (count!=3 || first<6) return {};
    const U branch=first-4, save=branch-1, join=p.control[branch].target;
    const auto exit=[&](U i) {
        return code[i].format==Format::Sopp && code[i].opcode==8 &&
               p.control[i].action==FlowAction::SkipIf && p.control[i].target==join;
    };
    const U pair=(code[save].lo>>16)&127;
    if (!exit(branch) || join<=first+4 || join>=n || pair>=104 || (pair&1) ||
        (code[save].lo&0xff80ffffu)!=0xbe80246au ||
        code[join].lo!=(0xbefe0400u|pair) || p.control[join].action!=FlowAction::Execute)
        return {};
    // The prologue must enter WQM before vector work. An earlier alpha
    // test is allowed only with its existing whole-quad vote and restore.
    bool whole=false;
    for (U i=0;i<=save;++i) {
        const auto& ins=code[i];
        if (!whole) {
            if (ins.lo==0xbefe0a7eu && !ops[i].whole_quad) whole=true;
            else if (!QuadSetup(ins)) return {};
        }
        if (p.control[i].action==FlowAction::Execute) continue;
        if (p.control[i].action!=FlowAction::SkipIf || ins.opcode!=4 ||
            p.control[i].target<=join || i+1>=save || !ops[i+1].whole_quad) return {};
    }
    std::vector<bool> required(n);
    required[save]=true;
    if (!whole || !FullExecAt(p,ops,required)) return {};

    // A native P1/P2 pair feeds a single absolute value. Broadcast
    // lanes 0,1,2 once each. Only the last read can replace its source.
    const auto& p1=code[first-3];
    const auto& p2=code[first-2];
    const auto& step=ir.io.steps[first-2];
    const U attr=(p2.lo>>10)&63;
    const auto& mov=code[first-1];
    if (p1.format!=Format::Vintrp || p1.opcode!=0 || (p1.lo&255) ||
        p2.format!=Format::Vintrp || p2.opcode!=1 || (p2.lo&255)!=1 ||
        step.dst==IoNoRegister || !step.reads.empty() || attr>=io.num_interp ||
        io.input_cntl[attr]>=32 || mov.format!=Format::Vop3 || mov.opcode!=385 ||
        (mov.lo&0x1ff00u)!=0x100u || mov.hi!=vgpr+step.dst) return {};
    const U src=mov.lo&255;
    U lanes=0;
    std::bitset<256> dst;
    for (U k=first;k<first+3;++k) {
        const auto& ins=code[k];
        const U out=ins.hi>>24;
        if ((ins.hi&255)!=src || (out==src && k!=first+2) || dst[out]) return {};
        lanes|=1u<<(ins.lo&3);
        dst.set(out);
    }
    if (lanes!=7) return {};

    // Exactly one CMPX and its EXECZ skip split the color-only body.
    // No scalar side effects, texture operations, alternate entries or
    // unguarded exits may cross the newly converged region.
    U compare=n;
    for (U i=branch+1;i<join;++i) {
        const auto& ins=code[i];
        const auto& op=ops[i];
        if (p.control[i].close || p.control[i].loop) return {};
        if (i==compare+1) {
            if (!exit(i)) return {};
            continue;
        }
        if (p.control[i].action!=FlowAction::Execute || !op.effect.empty()) return {};
        if (ins.format==Format::Vopc && ins.opcode==17 && compare==n &&
            i>=first+3 && i+2<join) {
            compare=i;
            continue;
        }
        if (ins.format==Format::Sopp && ins.opcode==12) continue;
        if (ins.format==Format::Vintrp && ins.opcode==0) continue;
        if (ins.format!=Format::Vintrp && ins.format!=Format::Ds &&
            ins.format!=Format::Vop1 && ins.format!=Format::Vop2 && ins.format!=Format::Vop3) return {};
        if (op.writes.size()!=1 || op.writes[0].dst<vgpr || !op.setup.empty()) return {};
    }
    if (compare==n) return {};
    const auto outside=Analyze(p,ops).pc[join].needed;
    if (outside[vcc] || outside[vcc+1] || outside[scc]) return {};
    return MaskedQuad{branch,compare};
}

} // namespace armgt::direct::lower
