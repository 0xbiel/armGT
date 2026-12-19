#pragma once
// Prove one unpacked vertex byte or one byte triplet in armGT Direct.
// All programs must be decoded by Decode. No shader body is generated here.
#include <armgt/direct/integer.hpp>
#include <armgt/direct/triangle_link.hpp>

namespace armgt::direct::triangle {
using Code = std::span<const Instruction>;
namespace detail {
enum class Form : std::uint8_t { Unknown, Fetched, ConvertedUint, ConvertedFloat, Scaled };
struct Tag {
    Form form{};
    U offset{}, byte{};
    bool single{};
};
using Registers=std::array<Tag,256>;
using Exports=std::array<Tag,128>;

inline bool Fetch(Code code,Registers& regs) {
    if(code.size()<5 || code.size()>53 || code.size()%2==0)return false;
    const auto n=(code.size()-3)/2;
    std::array<U,104> loaded{};
    std::array<bool,64> table{};
    for(std::size_t i=0;i<n;++i) {
        const auto& op=code[i];
        if(op.format!=Format::Smrd || op.opcode!=2 || op.words!=1 ||
           ((op.lo>>8)&127)!=3 || (op.lo&3))return false; // s[2:3], imm dwords
        const U sgpr=(op.lo>>15)&127,offset=op.lo&255;
        if(sgpr<4 || sgpr>100 || (sgpr&3) || loaded[sgpr] || table[offset/4])return false;
        loaded[sgpr]=offset+1;
        table[offset/4]=true;
    }
    const auto wait=[&](std::size_t i,U count) {
        return code[i].format==Format::Sopp && code[i].opcode==12 && (code[i].lo&65535)==count;
    };
    if(!wait(n,127) || !wait(2*n+1,0))return false;
    const auto& ret=code.back();
    if(ret.format!=Format::Sop1 || ret.opcode!=32 || (ret.lo&0x007f00ffu))return false;
    for(std::size_t i=0;i<n;++i) {
        const auto& op=code[n+1+i];
        if(op.format!=Format::Mubuf || op.opcode>3 || op.words!=2 ||
           (op.lo&0x0203ffffu)!=0x2000u || (op.hi&0xffe000ffu)!=0x80000000u)
            return false; // idxen v0, zero scalar offset, no offset, no TFE or LDS
        const U sgpr=(op.hi>>16&31)*4,d=(op.hi>>8)&255;
        if(!d || d+op.opcode>=256 || sgpr>=loaded.size() || !loaded[sgpr])return false;
        const U offset=loaded[sgpr]-1;
        loaded[sgpr]=0;
        for(U c=0;c<=op.opcode;++c) {
            if(regs[d+c].form!=Form::Unknown)return false;
            if(op.opcode==0 || op.opcode==2)regs[d+c]={Form::Fetched,offset,c,op.opcode==0};
            else regs[d+c]={Form::Fetched,offset,4}; // occupied, unsupported width
        }
    }
    return true;
}

// VS and LS may reuse a descriptor quartet after issuing each load.
// Prove the whole stream against shared VGPR occupancy and a common wait.
inline bool InterleavedFetch(Code code,Registers& regs, unsigned max_groups=2) {
    if(code.size()<8 || (code.size()-2)%3 || (code.size()-2)/3>max_groups)return false;
    std::array<bool,64> offsets{};
    const auto tail=code.size()-2;
    for(std::size_t start=0;start<tail;start+=3) {
        const auto index=(code[start].lo&255)/4;
        if(offsets[index] || ((code[start].lo^code[0].lo)&0x3f8000u))return false;
        offsets[index]=true;
        const std::array row{code[start],code[start+1],code[start+2],code[tail],code[tail+1]};
        if(!Fetch(row,regs))return false;
    }
    return true;
}

inline bool Vertex(Code code, Registers regs, Exports& values) {
    const auto entries=integer_detail::Entries(code,true);
    if(entries.empty() || code.size()<4 || code.front().format!=Format::Sop1 ||
       code.front().opcode!=3 || (code.front().lo&0x007f00ffu)!=0x006b00ffu ||
       code[1].format!=Format::Sop1 || code[1].opcode!=33 ||
       code.back().format!=Format::Sopp || code.back().opcode!=1)return false;
    std::array<bool,32> seen{};
    // Forward branches may skip earlier writes. A fetched register is valid
    // only if no path textually before its use has written the register.
    // Discard every derived value across jumps, joins or EXEC transitions.
    auto barrier=[&] {
        for(auto& v:regs)if(v.form!=Form::Fetched)v={};
    };
    for(std::size_t k=2;k+1<code.size();++k) {
        const auto& i=code[k];
        if(entries[i.pc])barrier();
        if(integer_detail::ScalarOnly(i))continue;
        const U op=i.opcode;
        if(i.format==Format::Sopp && op>=2 && op<=9 && !(i.lo&32768)) {
            barrier();
            continue;
        }
        if(i.format==Format::Sop1 && (op==36 || op==4 || op==3)) {
            barrier();
            continue;
        }
        if(i.format==Format::Exp) {
            const U target=(i.lo>>4)&63;
            if(target<32)continue;
            const U p=target-32;
            if(seen[p] || (i.lo&1024))return false;
            seen[p]=true;
            for(U c=0;c<4;++c)
                if(i.lo&(1u<<c))values[p*4+c]=regs[(i.hi>>(8*c))&255];
            continue;
        }
        if(i.format==Format::Mubuf && (op<=3 || (op>=8 && op<=15)) && !(i.lo&0x10000u)) {
            constexpr U count[]={1,2,4,3};
            const U d=i.hi>>8&255;
            const U n=(op<=3?op+1:op<12?1:count[op-12])+((i.hi>>23)&1);
            if(d+n>regs.size())return false;
            for(U j=0;j<n;++j)regs[d+j]={};
            continue;
        }
        if(i.format==Format::Vop1 && (op==6 || op==7)) {
            const U s=i.lo&511;
            Tag t=s<256 ? Tag{} : regs[s-256];
            if(op==7 && t.form==Form::Fetched)t.form=Form::ConvertedUint;
            else if(op==6 && t.form==Form::ConvertedUint)t.form=Form::ConvertedFloat;
            else t={};
            regs[(i.lo>>17)&255]=t;
            continue;
        }
        if(i.format==Format::Vop2 && op==8 && (i.lo&511)==255 && i.hi==0x3b808081u) {
            Tag t=regs[i.lo>>9&255];
            if(t.form==Form::ConvertedFloat)t.form=Form::Scaled;
            else t={};
            regs[i.lo>>17&255]=t;
            continue;
        }
        if(i.format==Format::Vop2 && op==1) {
            if((i.lo>>17&255)>=125)return false;
            continue;
        }
        if(i.format==Format::Vop2 && op==2) {
            regs[i.lo>>17&255]={};
            continue;
        }
        const auto vector=DecodeVector(i);
        if(!vector || vector->form!=VectorForm::Normal)return false;
        if(vector->writes_exec)barrier();
        if(vector->dst>=256 && vector->dst<512)regs[vector->dst-256]={};
    }
    return true;
}
// The linker normalizes passthrough P0 to an ordinary flat input. It
// needs no gather, but must not alias a gathered PARAM or supply deltas.
inline bool FlatP0(const IoState& state,U ctl,U sel) {
    if((ctl&~31u)!=0x400u || sel!=2)return false;
    for(U j=0;j<state.num_interp;++j) {
        const U other=state.input_cntl[j];
        if((other&31)==(ctl&31) && other!=ctl)return false;
    }
    return true;
}
} // namespace detail

// Identifies a supported triplet. Any other requested endpoints must pass
// their own proof in PlanIo or the entire program still needs fallback.
[[nodiscard]] inline std::optional<Link> FindTriplet(
        Code fetch_for_s0,Code vertex,Code pixel,const IoState& state) {
    if(state.samples!=1 || !state.triangles || state.num_interp>32)return {};
    detail::Registers regs{};
    detail::Exports values{};
    if(!detail::Fetch(fetch_for_s0,regs) || !detail::Vertex(vertex,regs,values))return {};
    std::array<U,128> moves{};
    U channels=0;
    for(const auto& i:pixel) {
        if(i.format!=Format::Vintrp || i.opcode!=2)continue;
        const U a=i.lo>>10&63,c=i.lo>>8&3,sel=i.lo&255;
        if(a>=state.num_interp || sel>2)return {};
        const U ctl=state.input_cntl[a],p=ctl&31;
        if(!(state.varyings[p].mask&(1u<<c)))return {};
        if(detail::FlatP0(state,ctl,sel))continue;
        if(ctl&~0x4031fu)return {};
        auto& mask=moves[p*4+c];
        if(!mask)++channels;
        if(mask&(1u<<sel))return {};
        mask|=1u<<sel;
    }
    if(channels==1) {
        // R8_USCALED.x -> u32 -> f32 has exactly representable endpoints
        // and signed deltas for every input byte, including decreasing IDs.
        for(U i=0;i<moves.size();++i) {
            if(moves[i]!=7)continue;
            const auto t=values[i];
            if(!t.single || t.byte || t.form!=detail::Form::ConvertedFloat)return {};
            return Link{2,t.offset,{i,Absent,Absent},true};
        }
        return {};
    }
    const auto integers=integer_detail::Pixel(pixel,state);
    Link result{2};
    unsigned found=0;
    for(U i=0;i<moves.size();++i) {
        if(moves[i]!=7)continue;
        const auto t=values[i];
        if(t.single || t.byte>=3 || t.form!=(t.byte==2 ? detail::Form::Scaled : detail::Form::ConvertedFloat))
            return {};
        if(t.byte<2 && !(integers[i/4]&(1u<<(i%4))))return {};
        if((found && result.table_dword!=t.offset) || (found&(1u<<t.byte)))return {};
        result.table_dword=t.offset;
        result.components[t.byte]=i;
        found|=1u<<t.byte;
    }
    if(found!=7)return {};
    return result;
}

// Unlike a structural match from FindTriplet, a complete shader route can
// only accept the proved channels. Check the current PS mappings too.
[[nodiscard]] inline bool CoversMoves(const IoState& state,Code pixel) {
    if(!state.triplet || !state.triangles || state.per_vertex || state.samples!=1 ||
       state.experimental_gradients || state.experimental_integer_rounding ||
       state.num_interp>32)return false;
    const auto& link=*state.triplet;
    if(!link.Valid())return false;
    std::array<U,3> moved{};
    const auto integers=link.single ? integer_detail::Masks{} : integer_detail::Pixel(pixel,state);
    for(const auto& i:pixel) {
        if(i.format!=Format::Vintrp || i.opcode!=2)continue;
        const U a=i.lo>>10&63,c=i.lo>>8&3,sel=i.lo&255;
        if(a>=state.num_interp || sel>2)return false;
        const U ctl=state.input_cntl[a],p=ctl&31,lane=link.Lane(p,c);
        if(!(state.varyings[p].mask&(1u<<c)))return false;
        if(lane>=3 && detail::FlatP0(state,ctl,sel))continue;
        if((ctl&~0x4031fu) || lane>=3)return false;
        if(!link.single && lane<2 && !(integers[p]&(1u<<c)))return false;
        const U bit=1u<<sel;
        if(moved[lane]&bit)return false;
        moved[lane]|=bit;
    }
    return moved==(link.single ? std::array<U,3>{7,0,0} : std::array<U,3>{7,7,7});
}

} // namespace armgt::direct::triangle
