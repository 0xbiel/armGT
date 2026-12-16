#pragma once

#include <armgt/direct/io.hpp>
#include <armgt/direct/vector.hpp>
#include <bit>
#include <optional>

namespace armgt::direct {
namespace integer_detail {

using U = std::uint32_t;
using Masks = std::array<std::uint8_t,32>;
using Program = std::span<const Instruction>;

// A proof may only span one entry path with the same EXEC scope. No branch
// is allowed to skip a VGPR definition and enter the middle of that region.
inline std::vector<bool> Entries(Program code,bool verified_fetch=false) {
    if (code.empty() || code.size()>65536 || code.back().pc>=65536) return {};
    std::vector<bool> entries(code.back().pc+1), starts(code.back().pc+1);
    U next=0;
    for (const auto& ins:code) {
        if (ins.pc!=next || ins.pc>=entries.size() || ins.words<1 || ins.words>2) return {};
        starts[ins.pc]=true;
        next=ins.pc+ins.words;
        if (ins.format==Format::Sopk && ins.opcode==17) return {};
        if (ins.format==Format::Sop2 && ins.opcode==43) return {};
        if (ins.format==Format::Sopp && ins.opcode>=23 && ins.opcode<=26) return {};
        if (ins.format==Format::Sop1 && (ins.opcode==32 || ins.opcode==34 || ins.opcode==50)) return {};
        if (ins.format==Format::Sop1 && ins.opcode==33 &&
            (!verified_fetch || ins.pc!=2 || (ins.lo&0x007f00ffu))) return {};
        if (ins.format!=Format::Sopp || ins.opcode<2 || ins.opcode>9) continue;
        const auto delta=std::bit_cast<std::int16_t>(static_cast<std::uint16_t>(ins.lo));
        const auto target=static_cast<std::int32_t>(next)+delta;
        if (target<0 || static_cast<U>(target)>=entries.size()) return {};
        entries[static_cast<U>(target)]=true;
    }
    for(U i=0;i<entries.size();++i)if(entries[i]&&!starts[i])return {};
    return entries;
}

inline bool ScalarOnly(const Instruction& i) {
    const U dst=(i.lo>>16)&127;
    switch(i.format) {
    case Format::Smrd: return ((i.lo>>15)&127)<104;
    case Format::Sopc: return true;
    case Format::Sop1: return (i.opcode==3 || i.opcode==4) && dst<125;
    case Format::Sop2: return i.opcode<43 && dst<125;
    case Format::Sopp: return i.opcode==0 || i.opcode==12;
    default: return false;
    }
}

inline Masks Vertex(Program code,bool verified_fetch=false) {
    const auto entries=Entries(code,verified_fetch);
    if(entries.empty()) return {};
    Masks proven{};
    std::array<bool,32> exported{};
    std::array<bool,256> converted{};
    for(const auto& i:code) {
        if(entries[i.pc]) converted.fill(false);
        if(ScalarOnly(i))continue;
        if(i.format==Format::Exp) {
            const U t=(i.lo>>4)&63;
            if(t<32)continue;
            const U param=t-32;
            if(exported[param] || i.lo&1024u) {
                proven[param]=0;
                exported[param]=true;
                continue;
            }
            exported[param]=true;
            for(U c=0;c<4;++c)
                if((i.lo&(1u<<c)) && converted[(i.hi>>(8*c))&255])
                    proven[param]|=1u<<c;
            continue;
        }
        if(i.format==Format::Mubuf && !(i.lo & 0x10000u) &&
           (i.opcode<=3 || (i.opcode>=8 && i.opcode<=15))) {
            constexpr U widths[]={1,2,4,3};
            const U width=i.opcode<=3?i.opcode+1u:i.opcode>=12?widths[i.opcode-12]:1u;
            const U d=(i.hi>>8)&255;
            const U n=width+((i.hi>>23)&1);
            if (d+n>256)return {};
            for(U j=0;j<n;++j)converted[d+j]=false;
            continue;
        }
        if(i.format==Format::Vop1 && (i.opcode==5 || i.opcode==6)) {
            // V_CVT_F32_{I32,U32} always returns a finite integral float.
            converted[(i.lo>>17)&255]=true;
            continue;
        }
        if(i.format==Format::Vop2 && i.opcode==1) continue; // V_READLANE writes an SGPR
        if(i.format==Format::Vop2 && i.opcode==2) {
            converted[(i.lo>>17)&255]=false; // V_WRITELANE can replace one lane
            continue;
        }
        const auto v=DecodeVector(i);
        if(!v || v->writes_exec) {
            converted.fill(false);
            continue;
        }
        if(v->dst>=256 && v->dst<512)converted[v->dst-256]=false;
    }
    return proven;
}

enum class Kind : std::uint8_t { None, D1, D2, P0, P1, P2 };
struct Tag { U id{}; Kind kind{}; };
struct Uses {
    unsigned moved{}, added{}, converted{};
    bool invalid{};
    void Mark(unsigned& bits,unsigned bit) {
        if(bits&bit)invalid=true;
        bits|=bit;
    }
    bool Complete() const { return !invalid && moved==7 && added==3 && converted==7; }
};

inline bool Delta(const Tag& t){return t.kind==Kind::D1 || t.kind==Kind::D2;}
inline bool Point(const Tag& t){return t.kind>=Kind::P0;}

inline Masks Pixel(Program code,const IoState& state) {
    const auto entries=Entries(code);
    if(entries.empty() || state.num_interp>32)return {};
    std::array<Uses,128> uses{};
    std::array<Tag,256> tags{};
    const auto reset=[&] {
        for (auto& u:uses) if(u.moved && !u.Complete()) u.invalid=true;
        tags.fill({});
    };
    const auto get=[&](U sel){return sel>=256 && sel<512?tags[sel-256]:Tag{};};
    const auto invalidate=[&](Tag t) {
        if(t.kind!=Kind::None)uses[t.id].invalid=true;
    };
    for (const auto& i:code) {
        if(entries[i.pc])reset();
        if(ScalarOnly(i))continue;
        if(i.format==Format::Vintrp) {
            const U dst=(i.lo>>18)&255, selector=i.lo&255;
            tags[dst]={};
            if(i.opcode!=2) continue;
            const U attr=(i.lo>>10)&63, ch=(i.lo>>8)&3;
            if(attr>=state.num_interp || selector>2)return {};
            const U ctl=state.input_cntl[attr];
            if(ctl&~0x4031fu) continue; // regular, non-flat, non-default source
            const U id=(ctl&31)*4+ch;
            auto& u=uses[id];
            u.Mark(u.moved,1u<<selector);
            tags[dst]={id,selector==0?Kind::D1:selector==1?Kind::D2:Kind::P0};
            continue;
        }
        const auto op=DecodeVector(i);
        if(!op || op->writes_exec || op->form!=VectorForm::Normal) {
            reset();
            continue;
        }
        auto a=get(op->src[0]), b=get(op->src[1]);
        Tag result{};
        if(i.format==Format::Vop2 && i.opcode==3 && a.id==b.id &&
            ((a.kind==Kind::P0&&Delta(b)) || (b.kind==Kind::P0&&Delta(a)))) {
            const auto delta=Delta(a)?a:b;
            const bool second=delta.kind==Kind::D1;
            auto& u=uses[delta.id];
            u.Mark(u.added,second?1:2);
            result={delta.id,second?Kind::P1:Kind::P2};
        } else if(i.format==Format::Vop1 && i.opcode==8 && Point(a)) {
            auto& u=uses[a.id];
            u.Mark(u.converted,1u<<(static_cast<U>(a.kind)-static_cast<U>(Kind::P0)));
        } else {
            for(U j=0;j<op->count;++j)invalidate(get(op->src[j]));
        }
        if(op->dst>=256 && op->dst<512)tags[op->dst-256]=result;
    }
    Masks ready{};
    for(U i=0;i<uses.size();++i)if(uses[i].Complete())ready[i/4]|=1u<<(i%4);
    return ready;
}

} // namespace integer_detail

// This establishes integral VS values and matching PS conversion patterns.
// It cannot bound numerical error from an experimental screen-space solve.
[[nodiscard]] inline std::array<std::uint8_t,32> ProveIntegerParams(
    std::span<const Instruction> vertex,std::span<const Instruction> pixel,const IoState& state,
    bool verified_fetch_return=false) {
    auto a=integer_detail::Vertex(vertex,verified_fetch_return);
    const auto b=integer_detail::Pixel(pixel,state);
    for(unsigned i=0;i<a.size();++i)a[i]&=b[i]&state.varyings[i].mask;
    return a;
}
} // namespace armgt::direct
