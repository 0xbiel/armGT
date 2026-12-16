#include <armgt/direct/air.hpp>
#include <armgt/direct/air_vertex.hpp>

#include <array>
#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

using namespace armgt::direct;
using namespace armgt::direct::air;

namespace {
using U=std::uint32_t;
using Code=std::vector<U>;
constexpr U end=0xbf810000u;
constexpr U position=0xf80008cfu;
constexpr U call=0xbe802100u;
constexpr U wait=0xbf8c0000u;
constexpr U mov(U d,U x) { return 0x7e000200u|(d<<17)|x; }
constexpr U load(U d,U offset) { return 0xc0000100u|(d<<15)|offset; }
constexpr U cmp(U s) { return 0xbf068000u|s; }
constexpr U write(U d,U s,U l) { return (2u<<25)|(d<<17)|((128+l)<<9)|s; }
constexpr U read(U d,U v,U l) { return (1u<<25)|(d<<17)|((128+l)<<9)|(256+v); }

Code Program(Code code,U xyzw=0x04040404u) {
    code.insert(code.end(),{position,xyzw,end});
    return code;
}

void Reject(const Code& code,const VertexState& s={}) {
    const auto module=BuildVertex(code,s);
    assert(!module && module.entry.failure!=Failure::None);
    assert(module.ir.empty() && module.entry.name.empty() && !module.entry.fetch &&
           !module.entry.requires_selector_guard);
    assert(module.entry.bindings.empty() && module.entry.buffer_controls.empty());
}

void Basic() {
    const auto pass=Program({mov(4,242)});
    const auto result=BuildVertex(pass,{});
    assert(result && result.entry.name==kVertexEntry && !result.entry.uses_parameters);
    assert(result.ir.find("!air.vertex =")!=std::string::npos);
    assert(result.ir.find("!air.fragment")==std::string::npos);
    assert(result.ir.find("!\"air.position\"")!=std::string::npos);
    assert(result.entry.instruction_count==3);
    assert(result.ir==BuildVertex(pass,{}).ir);
    Reject({});
    Reject(Program({}));
    Reject(Program({mov(4,2)}));
    Reject(Program({mov(4,258)}));
    Reject({position,0x00000000u});
    Reject({end});
    Reject({mov(4,128),position,0x04040404u,end,end});
    Reject({mov(4,128),position,0x04040404u,0xbf82fffcu,end});
    Reject({mov(4,128),position,0x04040404u,0xf800020fu,0x04040405u,end});
    Reject(Program({mov(4,128),0xbf840002u,0xf800020fu,0x04040404u}));
    VertexState s;
    s.vgprs=4;
    Reject(pass,s);
    s.vgprs=256;
    s.vgpr_comp_count=4;
    Reject(pass,s);
    s.vgpr_comp_count=0;
    Reject(Program({mov(4,259)}),s);
    s.vgpr_comp_count=3;
    assert(BuildVertex(Program({mov(4,259)}),s));
    s.user_sgprs=17;
    Reject(pass,s);
    s.user_sgprs=16;
    s.sgprs=15;
    Reject(pass,s);
}

void Branches() {
    VertexState s;
    s.user_sgprs=2;
    const auto choice=Program({cmp(0),0xbf840002u,mov(4,128),0xbf820001u,mov(4,242)});
    const auto module=BuildVertex(choice,s);
    assert(module && module.entry.uses_parameters);
    assert(module.ir.find("phi i32")!=std::string::npos);
    Reject(Program({cmp(0),0xbf840001u,mov(4,242)}),s);
    Reject(Program({mov(4,242),0xbf840001u,mov(4,128)}),s);
    // A scalar broadcast can be compared and branched on through VCCZ.
    assert(BuildVertex(Program({mov(4,242),mov(5,128),0x7d840a00u,
                                0xbf860001u,mov(4,128)}),s));
    // A comparison with varying v0 cannot select an entire wave locally.
    Reject(Program({mov(4,242),0x7d840000u,0xbf860001u,mov(4,128)}),s);
    Reject(Program({0x7d840000u,mov(4,106)}),s);
    Reject(Program({mov(4,126)}),s);
    // S_NOT_B64 consumes both words. A partial overwrite must not expose
    // the remaining wave mask as an ordinary scalar value.
    Reject(Program({0x7d840000u,0xbeea0380u,0xbe84086au,mov(4,5)}),s);
    Reject(Program({0x7d840000u,0xbe86046au,0xbe860380u,0xbe840806u,mov(4,5)}),s);
    assert(BuildVertex(Program({0x7d840000u,0xbeea0380u,0xbeeb0381u,
                                0xbe84086au,mov(4,5)}),s));
    // save EXEC, suppress work for inactive lanes, restore.
    const Code masked={mov(4,242),0x7d840000u,0xbe84246au,0xbf880001u,
                       mov(4,128),0xbefe0404u};
    assert(BuildVertex(Program(masked),s));
    Code broken=masked;
    broken.pop_back();
    Reject(Program(broken),s);
    broken=masked;
    broken[4]=0xbefe0404u; // Re-enabling inactive lanes inside the skip is unsafe.
    Reject(Program(broken),s);
    broken=masked;
    broken[4]=0xbe810380u; // Writes s1 for the whole wave.
    broken.push_back(mov(4,1));
    Reject(Program(broken),s);
}

void ComplementaryExec() {
    // Reduced R260 VS: both EXECZ pairs skip to the same final join.
    // v2 has no incoming value. Each active lane writes it in one arm.
    constexpr U eq0=0x7d840080u,ne1=0x7d0a0081u,eq2=0x7d040082u;
    constexpr U save16=0xbe90246au,save8=0xbe88246au;
    constexpr U other16=0x8afe7e10u,other8=0x8afe7e08u,restore=0xbefe0410u;
    const Code nested{
        eq0,save16,0xbf880001u,mov(2,240),
        other16,0xbf880007u,
        ne1,save8,0xbf880001u,mov(2,242),
        other8,0xbf880001u,mov(2,244),
        restore,position,0,0xf800022fu,0x02000000u,end};
    const auto result=BuildVertex(nested,{});
    assert(result && result.entry.output.varying_masks[2]==15);
    for (U i:{3,9,12}) {
        auto missing=nested;
        missing[i]=mov(4,128);
        Reject(missing);
    }
    auto wrong=nested;
    wrong[4]=0x8afe7e80u; // zero instead of the saved active mask
    Reject(wrong);
    wrong=nested;
    wrong[10]=0x8afe7e10u; // outer mask is not the nested save
    Reject(wrong);
    wrong=nested;
    wrong[6]=mov(4,258); // the second arm cannot read the first arm's v2
    Reject(wrong);
    wrong=nested;
    wrong.insert(wrong.begin()+4,0xbe900480u); // clobber before ANDN2
    Reject(wrong);
    // The pair is not exhaustive when the saved EXEC was itself masked.
    wrong=nested;
    wrong.insert(wrong.begin(),{eq0,0xbe94246au});
    wrong[15]=0xbefe0414u;
    Reject(wrong);

    // Like PARAM0 in the outline shader, v19 is written in the nested
    // arm only if a third predicate holds. v2 remains fully defined, but
    // a lane with v0 > 2 must have a prior v19 definition to export it.
    Code color{
        eq0,save16,0xbf880002u,mov(2,240),mov(19,240),
        other16,0xbf88000du,
        ne1,save8,0xbf880006u,mov(2,242),eq2,0xbe8a246au,0xbf880001u,
        mov(19,242),0xbefe040au,
        other8,0xbf880002u,mov(2,244),mov(19,244),
        restore,position,0,0xf800022fu,0x02000000u,0xf8000201u,19,end};
    const auto incomplete=BuildVertex(color,{});
    assert(!incomplete && incomplete.entry.failure==Failure::Exports && incomplete.entry.error_pc==25);
    color.insert(color.begin(),mov(19,128));
    assert(BuildVertex(color,{}));
}

void GuardedSelector() {
    // Reduced three-way selector: the first arm supplies v20:22, the
    // other arms load v19:22. Fetch already supplies v19, but not v20:22.
    std::array<U,15> fetch{0xc0840300u,0xc0860304u,0xc0880308u,0xc08a030cu,0xbf8c007fu,
        0xe00c2000u,0x80020400u,0xe00c2000u,0x80030800u,0xe00c2000u,0x80040c00u,
        0xe00c2000u,0x80051000u,wait,0xbe802000u};
    VertexState s;
    s.user_sgprs=8;
    s.vgprs=s.sgprs=24;
    s.fetch={fetch,[](U,U){return 0x20077facu;}};
    s.buffer_control=[](const Resource&){return 0x20077facu;};
    constexpr U load4=0xebf32000u,addr=0x80011301u;
    const Code code{call,0xd002016au,0x0001e50du,0x7e02110du,0xc2800520u,0xbf8c007fu,
        0x101c0a01u,0xbe90246au,0xbf880003u,mov(20,240),mov(21,242),mov(22,244),
        0x8afe7e10u,0xbf880011u,0x7d0a0281u,0xbe88246au,0xbf880009u,
        0x7d040282u,mov(15,243),mov(1,128),mov(2,128),0xbe8a246au,0xbf880002u,
        load4,addr,0xbefe040au,0x8afe7e08u,0xbf880003u,mov(1,128),load4,addr,
        0xbefe0410u,position,0,0xf800020fu,0x16151413u,end};
    Reject(code,s);
    s.allow_selector_guard=true;
    const auto guarded=BuildVertex(code,s);
    assert(guarded && guarded.entry.requires_selector_guard && guarded.entry.fetch &&
           guarded.entry.fetch->attributes[2].destination==12 &&
           guarded.entry.output.varying_masks[0]==15);
    const auto ordinary=BuildVertex(Program({call}),s);
    assert(ordinary && !ordinary.entry.requires_selector_guard);
    for (const auto& [index,value]:std::array<std::pair<U,U>,12>{{
            {1,0xd002006au}, // no abs
            {2,0x0001e50cu}, // test another channel
            {3,0x7e02110cu}, // convert another channel
            {6,mov(1,128)}, // clobber the selector
            {9,mov(19,240)}, // first arm missing v20
            {12,0x8afe7e80u}, {14,0x7d0a0282u}, {17,0x7d040283u},
            {18,0x7d840080u}, // clobber VCC
            {21,0xbe8a2480u}, {25,0xbefe0408u}, {30,addr-256u}}}) {
        auto bad=code;
        bad[index]=value;
        Reject(bad,s);
    }
    std::swap(fetch[10],fetch[12]); // the guarded attribute no longer defines v13
    Reject(code,s);
}

void ExplicitFloat4() {
    constexpr U load=(0x3au<<26)|(7u<<23)|(14u<<19)|(3u<<16)|0x3000u;
    constexpr U operands=0x80010400u;
    constexpr U control=0x20000facu; // the instruction supplies DFMT/NFMT
    const Code code=Program({mov(1,128),load,operands,wait},0x07060504u);
    VertexState s;
    s.user_sgprs=8;
    Reject(code,s);
    s.buffer_control=[](const Resource& r)->std::optional<U>{
        assert(r.formatted && r.dynamic && r.kind==ResourceKind::Buffer);
        return U{control};
    };
    const auto module=BuildVertex(code,s);
    assert(module && module.entry.bindings.size()==1 && module.entry.buffer_controls.size()==1);
    assert(module.entry.buffer_controls[0].explicit_float4);
    assert(module.entry.bindings[0].resource.min_bytes==16);
    Code raw=code;
    raw[1]=0xe0383000u;
    const auto plain=BuildVertex(raw,s);
    assert(plain && module.ir==plain.ir && plain.entry.buffer_controls.empty());
    const Code repeated=Program({mov(1,128),load,operands,load,operands,wait});
    assert(BuildVertex(repeated,s));
    // Single-VGPR indexed explicit float4 load (IDXEN=1, OFFEN=0).
    constexpr U load_idx=(0x3au<<26)|(7u<<23)|(14u<<19)|(3u<<16)|0x2000u;
    const Code code_idx=Program({load_idx,operands,wait},0x07060504u);
    const auto module_idx=BuildVertex(code_idx,s);
    assert(module_idx && module_idx.entry.bindings.size()==1 && module_idx.entry.buffer_controls.size()==1);
    assert(module_idx.entry.buffer_controls[0].explicit_float4);
    Code raw_idx=code_idx;
    raw_idx[0]=0xe0382000u;
    const auto plain_idx=BuildVertex(raw_idx,s);
    assert(plain_idx && module_idx.ir==plain_idx.ir && plain_idx.entry.buffer_controls.empty());
    Reject(Program({load,operands,wait}),s); // undefined byte offset
    Reject(Program({mov(1,128),load,operands,0xe0082000u,operands,wait}),s);
    for (U bit=0;bit<26;++bit) {
        if (bit==12) continue; // OFFEN=0 (IDXEN-only) is supported and verified above.
        auto bad=code;
        bad[1]^=1u<<bit;
        Reject(bad,s);
    }
    for (U bit=21;bit<32;++bit) {
        auto bad=code;
        bad[2]^=1u<<bit;
        Reject(bad,s);
    }
    s.vgprs=7;
    Reject(code,s);
    s.vgprs=8;
    assert(BuildVertex(code,s));
    s.user_sgprs=7;
    Reject(code,s);
    s.user_sgprs=8;
    for (U bit=0;bit<12;++bit) {
        s.buffer_control=[bit](const Resource&){return control^(1u<<bit);};
        Reject(code,s);
    }
}

void GuardedParams() {
    constexpr U float4=(0x3au<<26)|(7u<<23)|(14u<<19)|(3u<<16)|0x3000u;
    constexpr U flags=0xc0000000u|(8u<<22)|(2u<<15)|(2u<<9)|256u;
    constexpr U bit=0xbf000000u|(13u<<16)|(128u<<8)|2u;
    constexpr std::array<U,6> fetch{0xc0840300u,0xbf8c007fu,0xe00c2000u,
                                    0x80020400u,wait,0xbe802000u};
    VertexState s;
    s.user_sgprs=8;
    s.fetch={fetch,[](U,U){return 0x20077facu;}};
    s.buffer_control=[](const Resource&){return 0x20000facu;};
    const Code code{call,flags,wait,bit,0xbf840001u,mov(8,242),
                   bit+256u,0xbf840001u,mov(9,128),mov(1,128),
                   float4,0x80010c00u,wait,position,0x0f0e0d0cu,0xf8000203u,0x0908u,end};
    Reject(code,s);
    s.guarded_parameters=true;
    const auto built=BuildVertex(code,s);
    assert(built && built.entry.buffer_controls.size()==1 &&
           built.entry.buffer_controls[0].explicit_float4 &&
           built.entry.buffer_controls[0].required_flags==3);
    for (const auto& [index,value]:std::array<std::pair<U,U>,8>{{
            {1,flags|1u}, {2,0xbf8c0100u}, {3,bit^1u}, {4,0xbf850001u},
            {6,bit+512u}, {7,0xbf850001u}, {8,mov(5,128)}, {10,0xe0383000u}}}) {
        auto bad=code;
        bad[index]=value;
        Reject(bad,s);
    }
    auto clobber=code;
    clobber[4]=0xbf840002u;
    clobber.insert(clobber.begin()+6,flags);
    Reject(clobber,s);

    // Both P1 and P2 reads of each component must be dominated by the
    // matching flag, and by a completed read from the same PS descriptor.
    constexpr U pixel_load=0xc0000000u|(8u<<22)|(6u<<15)|256u;
    constexpr U p1=0xc8000000u,p2=p1|(1u<<16);
    const Code pixel{pixel_load,wait,bit+4,0xbf840002u,p1,p2,
                     bit+260,0xbf840002u,p1+256,p2+256,end};
    IoState io;
    io.num_interp=1;
    io.varyings[0]={0,3};
    s.pixel_io=&io;
    s.pixel_users=4;
    const auto paired=[&](const Code& vs,const Code& ps,U word=kNoSgpr) {
        s.pixel_code=ps;
        const auto module=BuildVertex(vs,s);
        if (!module) return false;
        assert(module.entry.buffer_controls.size()==1);
        const auto& control=module.entry.buffer_controls[0];
        assert(control.required_flags==3 && control.explicit_float4);
        if (control.pixel_flags==kNoSgpr) return false;
        assert(control.pixel_flags==0 && control.pixel_table_word==word);
        assert(module.ir.find("phi i32 [ 0,")!=std::string::npos);
        return true;
    };
    assert(paired(code,pixel));
    // Resolve s[4:7] from root s[0:1], then read its V# flags. Both scalar
    // loads have to complete. Mixed table and direct guards remain strict.
    constexpr U table=0xc0000000u|(2u<<22)|(4u<<15)|256u|12u;
    auto indirect=pixel;
    indirect[0]|=2u<<9;
    indirect.insert(indirect.begin(),{table,wait});
    assert(paired(code,indirect,12));
    auto pending=indirect;
    pending[1]=0xbf8c0100u;
    assert(!paired(code,pending,12));
    pending=indirect;
    pending[3]=0xbf8c0100u;
    assert(!paired(code,pending,12));
    auto mixed=indirect;
    mixed.insert(mixed.begin()+8,{pixel_load,wait});
    assert(!paired(code,mixed,12));
    auto moved=indirect;
    moved.insert(moved.begin()+8,{table+4,wait,indirect[2],wait});
    assert(!paired(code,moved,12));
    for (const auto& [index,value]:std::array<std::pair<U,U>,9>{{
            {0,pixel_load+1},{1,0xbf8c0100u},{2,bit+260},{3,0xbf850002u},
            {3,0xbf840001u},{4,p1+256},{5,p2+256},{6,bit+4},{7,0xbf850002u}}}) {
        auto bad=pixel;
        bad[index]=value;
        assert(!paired(code,bad));
    }
    auto extra=pixel;
    extra.insert(extra.end()-1,{p1,p2});
    assert(!paired(code,extra));
    auto overwrite=pixel;
    overwrite.insert(overwrite.begin()+6,0xbe860380u); // discard the proven SGPR
    assert(!paired(code,overwrite));
    auto cross=pixel;
    cross.insert(cross.begin()+3,mov(5,128)); // independent write preserves SCC
    assert(paired(code,cross));
    cross[3]=bit+260;
    assert(!paired(code,cross));
    auto arithmetic=code;
    arithmetic.insert(arithmetic.begin()+9,mov(10,264));
    assert(!paired(arithmetic,pixel)); // partially defined VGPR cannot feed arithmetic
    auto position_use=code;
    position_use[14]=0x0f0e0d08u;
    assert(!paired(position_use,pixel));
    io.input_cntl[0]=1;
    assert(!paired(code,pixel));
    io.input_cntl[0]=32;
    assert(!paired(code,pixel));
}

void LoadsAndSpills() {
    VertexState s;
    s.user_sgprs=4;
    const auto root=BuildVertex(Program({load(4,2),wait,mov(4,4)}),s);
    assert(root && root.entry.bindings.size()==1);
    assert(root.entry.bindings[0].resource.kind==ResourceKind::RootMemory);
    assert(root.entry.bindings[0].resource.min_bytes==12);
    const auto indirect=BuildVertex(Program({0xc0020002u,wait,mov(4,4)}),s);
    assert(indirect && indirect.entry.bindings[0].resource.dynamic);
    assert(indirect.ir.find("icmp ule i32")!=std::string::npos);
    const auto raw=BuildVertex(Program({0xe0300000u,0x80000400u,wait}),s);
    assert(raw && raw.entry.bindings[0].resource.kind==ResourceKind::Buffer);
    const auto typed=Program({0xe0082000u,0x80000400u,wait});
    Reject(typed,s);
    s.buffer_control=[](const Resource& r)->std::optional<U>{
        assert(r.kind==ResourceKind::Buffer && r.formatted);
        return 0x200373acu;
    };
    const auto formatted=BuildVertex(typed,s);
    assert(formatted && formatted.entry.buffer_controls.size()==1);
    assert(formatted.entry.buffer_controls[0].control==0x200373acu);
    assert(formatted.entry.buffer_controls[0].resource==0);
    for (U lane=0;lane<64;++lane) {
        const auto save=write(8,4,lane);
        const auto restore=read(6,8,lane);
        const Code code={load(4,2),wait,save,0xbe840380u,restore,mov(4,6)};
        const auto m=BuildVertex(Program(code),s);
        assert(m && m.entry.bindings.size()==1);
        assert(m.ir==root.ir);
        Reject(Program({load(4,2),wait,save,read(6,8,lane^1),mov(4,6)}),s);
    }
    const auto save=write(8,4,2),restore=read(6,8,2);
    Reject(Program({load(4,2),wait,save,mov(4,264)}),s);
    Reject(Program({load(4,2),wait,save,mov(8,128),restore,mov(4,6)}),s);
    Reject(Program({load(4,2),wait,cmp(2),0xbf840001u,save,restore,mov(4,6)}),s);
    Reject(Program({write(8,0,2),restore,mov(4,6)}),s);
    Reject(Program({load(4,2),wait,save,read(6,8,64),mov(4,6)}),s);
}

void Descriptors() {
    VertexState s;
    s.user_sgprs=4;
    // A descriptor is loaded from dwords 3..6 of s[0:1]. Both the root
    // and the loaded SGPRs are clobbered before four fixed-lane restores.
    constexpr U x4=0xc0820103u,raw=0xe0300000u,addr=0x80010400u;
    const Code code={x4,wait,write(8,4,0),write(8,5,17),write(8,6,32),write(8,7,63),
                     0xbe800480u,0xbe840480u,0xbe860480u,
                     read(7,8,63),read(6,8,32),read(5,8,17),read(4,8,0),raw,addr,wait};
    const auto direct=BuildVertex(Program({x4,wait,raw,addr,wait}),s);
    const auto spill=BuildVertex(Program(code),s);
    // The proof must not re-read memory, change offsets, or add bindings.
    assert(spill && direct && spill.ir==direct.ir && spill.entry.bindings.size()==2);
    const auto& root=spill.entry.bindings[0].resource;
    const auto& buffer=spill.entry.bindings[1].resource;
    assert(root.kind==ResourceKind::RootMemory && root.min_bytes==28);
    assert(buffer.kind==ResourceKind::Buffer && buffer.word_count==4);
    for (U j=0;j<4;++j) {
        assert(buffer.words[j].source==WordSource::RootWord);
        assert(buffer.words[j].root_sgpr==0 && buffer.words[j].value==3+j);
    }
    auto broken=code;
    broken.insert(broken.begin()+6,mov(8,128));
    Reject(Program(broken),s);
    broken=code;
    broken.insert(broken.begin()+2,{cmp(2),0xbf840001u});
    Reject(Program(broken),s);
    broken=code;
    broken[9]=read(7,8,62);
    Reject(Program(broken),s);
    broken=code;
    broken[0]=x4-256u; // Dynamic SMRD, no fixed descriptor origin.
    Reject(Program(broken),s);
    broken=code;
    broken.insert(broken.begin(),0xbe800480u);
    Reject(Program(broken),s);
    broken=code;
    for (U first=8;first<104;first+=2)
        broken.insert(broken.begin(),0xbe800480u|(first<<16));
    Reject(Program(broken),s); // no fresh analysis pair
}

void Combine() {
    VertexState s;
    s.user_sgprs=4;
    const auto vs=BuildVertex(Program({0xe0300000u,0x80000400u,wait}),s);
    assert(vs && vs.entry.sections.declarations.size()>1);
    FragmentState f;
    f.user_sgprs=4;
    f.io.spi_color_format=9;
    f.io.shader_mask=f.io.target_mask=15;
    f.io.targets[0]=IoTarget::Float;
    const Code code={0xe0300000u,0x80000000u,wait,mov(1,240),mov(2,242),mov(3,244),
                     0xf800180fu,0x03020100u,end};
    const auto ps=Build(code,f);
    assert(ps);
    const auto key=vs.ir;
    const auto linked=CombineStages(vs.ir,vs.entry,ps.ir);
    assert(linked && linked->starts_with(ps.ir) && vs.ir==key);
    assert(linked->find("@armgt_direct_fragment(")!=std::string::npos);
    assert(linked->find("@armgt_direct_vertex(")!=std::string::npos);
    assert(linked->find("!air.vertex = ")!=std::string::npos);
    assert(linked->find("!air.fragment = ")!=std::string::npos);
    for (const char* token:{"!llvm.module.flags = ","%struct.DirectParameters = type ",
                            "declare i32 @air.mul_hi.u.i32"}) {
        const auto first=linked->find(token);
        assert(first!=std::string::npos && linked->find(token,first+1)==std::string::npos);
    }
    assert(!CombineStages(vs.ir,vs.entry,*linked));
    assert(!CombineStages(ps.ir,vs.entry,vs.ir));
    assert(!CombineStages(vs.ir,vs.entry,ps.ir+"\n!512 = !{}\n"));
    assert(!CombineStages(vs.ir,vs.entry,ps.ir+std::string(1,'\0')));
    auto invalid=vs.entry;
    invalid.sections.metadata=~0u;
    assert(!CombineStages(vs.ir,invalid,ps.ir));
    invalid=vs.entry;
    invalid.sections.declarations[0]=~0u;
    assert(!CombineStages(vs.ir,invalid,ps.ir));
    invalid=vs.entry;
    invalid.name="other";
    assert(!CombineStages(vs.ir,invalid,ps.ir));
    invalid=vs.entry;
    invalid.bindings[0].slot=11;
    assert(!CombineStages(vs.ir,invalid,ps.ir));
    assert(CombineStages(vs.ir,vs.entry,ps.ir)==linked);
}

void Fetch() {
    VertexState s;
    s.user_sgprs=4;
    const Code code=Program({call},0x07060504u);
    Reject(code,s);
    constexpr std::array<U,6> fetch{0xc0840300u,0xbf8c007fu,0xe00c2000u,
                                    0x80020400u,wait,0xbe802000u};
    s.fetch.words=fetch;
    Reject(code,s);
    s.fetch.control=[](U root,U dword)->std::optional<U>{
        assert(root==2 && dword==0);
        return 0x00077facu;
    };
    const auto module=BuildVertex(code,s);
    assert(module && module.entry.fetch && module.entry.fetch_begin==0);
    assert(module.entry.bindings.size()==1 && module.entry.bindings[0].slot==1);
    assert(module.entry.fetch->attributes.size()==1);
    Reject(Program({mov(4,128)}),s);
    Reject(Program({mov(4,128),call}),s);
    Reject(Program({call,call}),s);
    Reject(Program({call,mov(4,8)}),s);
    Reject(Program({call,mov(4,0)}),s);
    Reject(Program({call,load(4,0),mov(4,4)}),s);
    s.fetch.control=[](U,U)->std::optional<U>{throw 1;};
    Reject(code,s);
}
} // namespace

int main() {
    GuardedParams();
    GuardedSelector();
    ExplicitFloat4();
    Basic();
    Branches();
    ComplementaryExec();
    LoadsAndSpills();
    Fetch();
    Combine();
    Descriptors();
}
