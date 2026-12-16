#pragma once

#include <armgt/direct/air_vertex.hpp>
#include <armgt/direct/flow.hpp>
#include <armgt/direct/vector.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace armgt::direct::air::vertex {

// For a PARAM component, bit 2*index+bit means every VINTRP read requires
// that bit in dword zero of the PS V# described by sources[index]. Each
// path must prove the same condition, including paths through nested ELSEs.
struct PixelGuards {
    std::array<std::array<std::uint32_t,4>,32> masks{};
    std::array<PixelFlagSource,16> sources{};

    std::uint8_t Tag(PixelFlagSource source) {
        for (std::size_t i=0;i<sources.size();++i) {
            if (sources[i].base==kNoSgpr) sources[i]=source;
            if (sources[i]==source) return std::uint8_t(i+1);
        }
        return 0;
    }
};

inline std::optional<PixelGuards> ProvePixelGuards(std::span<const std::uint32_t> code,
                                                  unsigned users,const IoState& io) {
    using U=std::uint32_t;
    if (users<4 || users>16 || io.num_interp>32 || io.triplet || code.size()>1024) return {};
    const auto p=AnalyzeFlow(code);
    if (!p || p.loops) return {};
    const auto resources=AnalyzeResources(code,p.instructions,users);
    if (!resources) return {};

    struct Facts {
        // SGPRs contain index+1 when known. Pending scalar reads carry the
        // high bit until an LGKM=0 wait. Unknown input or a clobber kills it.
        std::array<std::uint8_t,104> origin{};
        U scc{},enabled{};
        bool seen{}, table_pending{};
        void Kill(U dst,U n) {
            for (U j=0;j<n && dst+j<origin.size();++j) origin[dst+j]=0;
        }
        void Merge(const Facts& src) {
            if (!seen) {*this=src;return;}
            for (U j=0;j<origin.size();++j)
                if (origin[j]!=src.origin[j]) origin[j]=0;
            scc&=src.scc;
            enabled&=src.enabled;
            table_pending|=src.table_pending;
        }
    };
    std::vector<Facts> incoming(p.instructions.size()+1);
    incoming[0].seen=true;
    PixelGuards result{};
    std::array<U,32> read{};
    for (U i=0;i<p.instructions.size();++i) {
        const auto& ins=p.instructions[i];
        const auto& flow=p.control[i];
        if (flow.target<=i || flow.target>=incoming.size()) return {};
        auto f=incoming[i];
        if (!f.seen) return {};
        const U lo=ins.lo,op=ins.opcode;
        switch (ins.format) {
        case Format::Smrd: {
            const U dst=(lo>>15)&127;
            if (op>12 || (op&7)>4 || dst+(1u<<(op&7))>104) return {};
            f.Kill(dst,1u<<(op&7));
            const auto& use=resources.uses[i];
            if (op<8) { f.table_pending=true; break; }
            if ((lo&511u)!=256u || use.offset_bytes || use.dynamic ||
                use.resource>=resources.resources.size()) break;
            const auto& r=resources.resources[use.resource];
            const auto& w=r.words[0];
            const bool indirect=w.source==WordSource::RootWord;
            const auto source=indirect ? PixelFlagSource{w.root_sgpr,w.value} : PixelFlagSource{w.value};
            if (!source.Matches(r) || source.base>users-(indirect?2:4) ||
                (indirect && f.table_pending)) break;
            if (const auto tag=result.Tag(source)) f.origin[dst]=std::uint8_t(128+tag);
            break;
        }
        case Format::Sop1: case Format::Sop2: case Format::Sopk:
            f.Kill((lo>>16)&127,2);
            f.scc=0;
            break;
        case Format::Sopc: {
            const U src=lo&255,bit=(lo>>8)&255;
            const U tag=src<104?f.origin[src]:0;
            f.scc=op==13 && tag && tag<=result.sources.size() && (bit==128 || bit==129)
                ?1u<<(2*(tag-1)+bit-128):0;
            break;
        }
        case Format::Sopp:
            if (op==12 && !((lo>>8)&15)) {
                for (auto& tag:f.origin) tag&=127;
                f.table_pending=false;
            }
            break;
        case Format::Vop1: case Format::Vop2: case Format::Vop3: case Format::Vopc: {
            const auto v=DecodeVector(ins);
            if (!v) return {};
            f.Kill(v->dst,1);
            f.Kill(v->mask_dst,2);
            break;
        }
        case Format::Vintrp: {
            const U attr=(lo>>10)&63,channel=(lo>>8)&3;
            if (attr>=io.num_interp || (io.input_cntl[attr]&32u)) return {};
            const U slot=io.input_cntl[attr]&31;
            if (io.varyings[slot].slot!=slot || !(io.varyings[slot].mask&(1u<<channel))) return {};
            auto& mask=result.masks[slot][channel];
            if (read[slot]&(1u<<channel)) mask&=f.enabled;
            else mask=f.enabled;
            read[slot]|=1u<<channel;
            break;
        }
        case Format::Mimg: case Format::Exp: break;
        default: return {};
        }
        incoming[flow.target].Merge(f);
        if (flow.action==FlowAction::SkipIf) {
            // S_CBRANCH_SCC0 falls through only for a set bit.
            if (ins.format==Format::Sopp && op==4) f.enabled|=f.scc;
            incoming[i+1].Merge(f);
        } else if (flow.target!=i+1 && flow.action!=FlowAction::Else && flow.action!=FlowAction::End) {
            return {};
        }
    }
    return result;
}

} // namespace armgt::direct::air::vertex
