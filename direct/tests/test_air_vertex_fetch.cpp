#include <armgt/direct/air_local.hpp>
#include <armgt/direct/air_quad.hpp>
#include <armgt/direct/air_vertex_fetch.hpp>

#include "triangle_fixture.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using namespace armgt::direct::air::vertex;
using U = std::uint32_t;
using Wide = std::uint64_t;
using Registers = std::array<std::string,512>;

void Check(bool valid,int line) {
    if (!valid) {
        std::fprintf(stderr,"AIR vertex fetch assertion at line %d\n",line);
        std::abort();
    }
}
#define REQUIRE(expr) Check(static_cast<bool>(expr),__LINE__)

void LocalRows() {
    std::array<U,14> fetch{0xc0820300,0xbf8c007f,0xe00c2000,0x80010400,
        0xc0820304,0xbf8c007f,0xe0042000,0x80010800,
        0xc0820308,0xbf8c007f,0xe0082000,0x80010c00,0xbf8c0000,0xbe802000};
    REQUIRE(FetchDescriptorSlots(fetch)==7u);
    REQUIRE(!FetchDescriptorSlots(std::span(fetch).first(13)));
    auto changed = fetch;
    changed[0] |= 0xfcu;
    REQUIRE(FetchDescriptorSlots(changed)==((Wide{1}<<63) | 6u));
    changed[0] |= 1;
    REQUIRE(!FetchDescriptorSlots(changed));
    changed = fetch;
    changed[0] ^= 0x200u;
    REQUIRE(!FetchDescriptorSlots(changed));
    const std::array<U,3> controls{0x20077fac,0x2005f22c,0x2006f3ac};
    VertexFetchState input{fetch,[&](U root,U offset)->std::optional<U>{
        if (root!=2 || offset%4 || offset>8) return {};
        return controls[offset/4];
    }};
    std::string error;
    std::array<U,16> ls{0xbeeb03ff,12,0xbe802100,0x160002a4,0x927c9081,
        0xd8380100,0x00050400,0xd8380302,0x00070600,0xd8380504,0x00090800,
        0xd8380706,0x000d0c00,0xd8340020,0x00000e00,0xbf810000};
    const auto plan=[&]{return PlanLocalRow(ls,0x12c0003,0xf08,input,error);};
    const auto row=plan();
    const auto kernel=BuildQuadLocal(ls,0x12c0003,0xf08,input);
    REQUIRE(kernel && kernel.entry.name==kQuadLocalEntry && kernel.entry.uses_parameters);
    REQUIRE(kernel.entry.fetch && kernel.entry.bindings.size()==3 && !kernel.entry.quad_domain);
    REQUIRE(kernel.entry.instruction_count==10);
    REQUIRE(!BuildQuadLocal(ls,0x12c0003,0x1008,input));
    REQUIRE(row && row->stride==36 && row->fetch.bindings.size()==3);
    REQUIRE((row->source==std::array<unsigned,10>{4,5,6,7,8,9,12,13,14,0}));
    Builder b;
    REQUIRE(EmitLocalRow(b,*row,"%vid",error).size()==9);
    for (auto [i,mask]:std::array<std::pair<U,U>,5>{{{8,12},{8,4},{11,8u<<8},{9,1},{13,2}}}) {
        fetch[i]^=mask; REQUIRE(!plan()); fetch[i]^=mask;
    }
    for (auto [i,mask]:std::array<std::pair<U,U>,5>{{{3,1},{5,1},{6,0x1000},{13,4},{14,256}}}) {
        ls[i]^=mask; REQUIRE(!plan());
        REQUIRE(!BuildQuadLocal(ls,0x12c0003,0xf08,input)); ls[i]^=mask;
    }
    const std::array<U,13> paired{0xbeeb03ff,11,0xbe802100,0x160202a8,0x7e1e0300,0x927c9081,
        0xd9380100,0x00060401,0xd9380302,0x000c0801,0xd9340020,0x00000e01,0xbf810000};
    const auto extended=PlanLocalRow(paired,0x12c0003,0x1008,input,error);
    REQUIRE(extended && extended->stride==40);
    const auto values=EmitLocalRow(b,*extended,"%vid",error);
    REQUIRE(values.size()==10 && values.back()=="%vid");
    const std::array<U,11> compact{0xbeeb03ff,10,0xbe802100,0x16020298,0x7e160300,0x927c9081,
        0xd9380100,0x00080401,0xd9340010,0x00000a01,0xbf810000};
    std::array<U,10> two{0xc0820300,0xbf8c007f,0xe0042000,0x80010400,
        0xc0820304,0xbf8c007f,0xe0082000,0x80010800,0xbf8c0000,0xbe802000};
    input.words=two;
    input.control=[&](U,U offset){return controls[1+offset/4];};
    const auto small=PlanLocalRow(compact,0x12c0002,0x1008,input,error);
    REQUIRE(small && small->stride==24);
    const auto six=EmitLocalRow(b,*small,"%vid",error);
    REQUIRE(six.size()==6 && six.back()=="%vid");
}

void InterleavedLoads() {
    auto words=tests::InterleavedFetchWords();
    std::string error;
    VertexFetchState state{words,[](U root,U off)->std::optional<U>{
        if (root!=2) return {};
        if (off==12) return 0x20077facu;
        if (off==8) return 0x2005f22cu;
        return {};
    }};
    const auto plan=PlanFetch(state,4,12,8,1,error);
    REQUIRE(plan && !plan->adjust && plan->attributes.size()==2 && plan->bindings.size()==2);
    REQUIRE((plan->attributes[0]==VertexAttribute{4,4,4,2,12,0x20077facu,1}));
    REQUIRE((plan->attributes[1]==VertexAttribute{8,2,4,2,8,0x2005f22cu,2}));
    REQUIRE(plan->bindings[0].resource.words[0].value==12 && plan->bindings[0].resource.min_bytes==16);
    REQUIRE(plan->bindings[1].resource.words[0].value==8 && plan->bindings[1].resource.min_bytes==8);
    Builder b;
    Registers regs{};
    regs[256]="%vid";
    REQUIRE(EmitFetch(b,*plan,regs,error));
    for (U i=4;i<10;++i) REQUIRE(!regs[256+i].empty());
    REQUIRE(!PlanFetch(state,5,12,8,1,error)); // live user SGPR overlap
    REQUIRE(!PlanFetch(state,4,9,8,1,error));
    REQUIRE(!PlanFetch(state,4,12,8,30,error));
    for (const auto& [index,mask]:std::array<std::pair<U,U>,11>{{
        {0,1},{1,1},{3,1u<<16},{4,4},{4,8},{5,1},{6,1u<<16},
        {7,1u<<16},{7,12u<<8},{8,1},{9,2}}}) {
        words[index]^=mask;
        REQUIRE(!PlanFetch(state,4,12,8,1,error));
        words[index]^=mask;
    }
    state.words=state.words.first(9);
    REQUIRE(!PlanFetch(state,4,12,8,1,error));
}

void TypedLoads() {
    struct FormatCase {
        U control,lanes,bytes;
    };
    constexpr FormatCase cases[] = {
        {0x20008204,1,4}, {0x20017204,1,4}, {0x2001822c,2,4}, {0x20027204,1,4},
        {0x2002822c,2,4}, {0x2002f22c,2,4}, {0x200373ac,3,4}, {0x20049fac,4,4},
        {0x20050fac,4,4}, {0x20051fac,4,4}, {0x20052fac,3,4}, {0x2005f22c,2,8},
        {0x20067fac,3,8}, {0x2006f3ac,3,12}, {0x20077fac,4,16},
        {0x2005f22c,4,8}, {0x2006f3ac,4,12}, {0x2002a22c,4,4}, {0x2000a204,4,4},
        {0x20054fac,4,4}, {0x20055fac,4,4},
        {0x2000d204,4,4}, {0x2001d22c,4,4},
        {0x2000c004,1,4}, {0x2000c204,4,4}, {0x2002f22c,3,4}, {0x2002f22c,4,4},
        {0x20008204,2,4}, {0x20027204,2,4}, {0x20027204,3,4}, {0x200373ac,4,4}
    };
    std::string error;
    for (auto c:cases) {
        auto words=tests::FetchWords();
        words[2]=0xe0002000u|((c.lanes-1)<<18);
        VertexFetchState state{words,[&](U sgpr,U off){
            REQUIRE(sgpr==2 && off==12);
            return c.control;
        }};
        const auto plan=PlanFetch(state,4,8,12,30,error);
        REQUIRE(plan && !plan->adjust && plan->attributes.size()==1 && plan->bindings.size()==1);
        const auto& a=plan->attributes[0];
        REQUIRE(a.slot==30 && a.count==c.lanes && a.destination==4 && a.descriptor_sgpr==8);
        REQUIRE(plan->bindings[0].resource.min_bytes==c.bytes);
        Registers regs{};
        regs[256]="%vid";
        Builder b;
        REQUIRE(EmitFetch(b,*plan,regs,error));
        for (U i=0;i<5;++i) REQUIRE(regs[260+i].empty()==(i>=c.lanes));
        REQUIRE(regs[256]=="%vid" && b.Body().find("%mem30")!=std::string::npos);
        const auto ins=Decode(words,2);
        REQUIRE(ins);
        Registers body{};
        body[256]="%vid";
        Builder b2;
        REQUIRE(EmitFormatted(b2,*ins,30,c.control,body,error));
        REQUIRE(body==regs && b.Body()==b2.Body() && b.Declarations()==b2.Declarations());
    }
}

void EquivalentFetchControls() {
    constexpr U half2=0x2002f22c, half4=0x20067fac;
    constexpr U float2=0x2005f22c, float3=0x2006f3ac, float4=0x20077fac;
    auto check=[](U compile_control,U live,U lanes,U stride,bool expected) {
        auto code=tests::FetchWords();
        code[2]=0xe0002000u|((lanes-1)<<18);
        std::string error;
        auto make=[&](U control) {
            return PlanFetch({code,[=](U,U){return control;}},4,8,12,1,error);
        };
        const auto plan=make(compile_control);
        REQUIRE(plan);
        const std::array<U,4> users{0,0,0x1000,0};
        const std::array<U,4> desc{0x2000,stride<<16,stride ? 4u : 64u,live};
        BindingReader r;
        r.extent=[](U,ResourceKind,U,Wide){return 256u;};
        r.read=[&](U,U,Wide address,std::span<U> out){
            REQUIRE(address==0x1030 && out.size()==4);
            std::copy(desc.begin(),desc.end(),out.begin());
            return out.size();
        };
        const auto bound=ResolveBindings(plan->bindings,users,r);
        REQUIRE(bound);
        REQUIRE(MatchesFetch(*plan,bound.resources)==expected);
        if (!expected) return;
        const auto second=make(live);
        REQUIRE(second);
        Builder x,y;
        Registers a{},b{};
        a[256]=b[256]="%vid";
        REQUIRE(EmitFetch(x,*plan,a,error) && EmitFetch(y,*second,b,error));
        REQUIRE(a==b && x.Body()==y.Body() && x.Declarations()==y.Declarations());
        auto stale=bound;
        stale.resources[0].words[2]+=1;
        REQUIRE(!MatchesFetch(*plan,stale.resources));
        auto short_view=ResolveBindings(plan->bindings,users,r,{256,64});
        REQUIRE(short_view && !MatchesFetch(*plan,short_view.resources));
    };
    check(half4,half2,2,44,true);
    check(half2,half4,2,44,true);
    check(float2,float3,2,44,true);
    check(float3,float4,2,44,true);
    check(float4,float2,2,44,true);
    check(float4,float3,3,44,true);
    check(float3,float4,3,44,true);
    check(half4,half2,3,44,false);
    check(float4,float3,4,44,false);
    check(half4,float2,2,44,false);
    check(half4,half2^1u,2,44,false);
    check(half4,half2,2,0,false);
    check(half2,half4,2,4,false);
    check(float3,float4,3,12,false);
}

void Bindings() {
    // Read two interleaved float4s, loading the second descriptor first.
    const std::array<U,9> words{0xc0840304u,0xc0860300u,0xbf8c007fu,
        0xe00c2000u,0x80030400u,0xe00c2000u,0x80020800u,0xbf8c0000u,0xbe802000u};
    constexpr U format=0x20077facu;
    VertexFetchState state{words,[](U,U){return format;}};
    std::string error;
    const auto plan=PlanFetch(state,4,12,16,3,error);
    REQUIRE(plan && plan->bindings.size()==2 && plan->attributes[0].table_dword==0 &&
            plan->attributes[1].table_dword==4);
    const std::array<U,4> users{0,0,0x1000,0};
    std::array<U,8> desc{0x2000,32u<<16,3,format,0x2010,32u<<16,3,format};
    BindingReader reader;
    reader.extent=[&](U,ResourceKind kind,U low,Wide base)->std::optional<Wide>{
        if (kind==ResourceKind::RootMemory && low==2 && base==users[2]) return sizeof(desc);
        if (kind==ResourceKind::Buffer && low==kNoSgpr && base>=0x2000 && base<=0x4000)
            return 512;
        return {};
    };
    reader.read=[&](U,U low,Wide addr,std::span<U> dst)->std::size_t{
        REQUIRE(low==2 && addr==users[2] && dst.size()==desc.size());
        std::copy(desc.begin(),desc.end(),dst.begin());
        return dst.size();
    };
    auto resolve=[&](U cap=512) {
        return ResolveBindings(plan->bindings,users,reader,{1024,cap});
    };
    auto initial=resolve();
    REQUIRE(initial && MatchesFetch(*plan,initial.resources));
    REQUIRE(MatchesExplicitFloat4(format,initial.resources[0]));
    REQUIRE(!MatchesExplicitFloat4(format^1,initial.resources[0]));
    auto altered=initial.resources[0];
    --altered.byte_length;
    REQUIRE(!MatchesExplicitFloat4(format,altered));
    REQUIRE(initial.parameters.bytes[3]==96 && initial.parameters.stride[4]==32);
    REQUIRE(!MatchesFetch(*plan,std::span(initial.resources).first(1)));
    std::swap(initial.resources[0],initial.resources[1]);
    REQUIRE(!MatchesFetch(*plan,initial.resources));
    desc[0]=0x3000;
    desc[1]=48u<<16;
    auto changed=resolve();
    REQUIRE(changed && MatchesFetch(*plan,changed.resources));
    REQUIRE(changed.resources[0].address==0x3000 && changed.parameters.bytes[3]==144 &&
            changed.parameters.stride[3]==48);
    changed.resources[0].words[2]=6;
    REQUIRE(!MatchesFetch(*plan,changed.resources));
    auto clipped=resolve(64);
    REQUIRE(clipped && !MatchesFetch(*plan,clipped.resources));
    desc[3]=0x2006f3ac;
    REQUIRE(!MatchesFetch(*plan,resolve().resources));
    desc[3]=format;
    for (U stride:{8u,17u}) {
        desc[1]=stride<<16;
        REQUIRE(!MatchesFetch(*plan,resolve().resources));
    }
    desc[1]=0;
    const auto records=desc[2];
    desc[2]=16;
    const auto constant=resolve();
    REQUIRE(constant && MatchesFetch(*plan,constant.resources));
    REQUIRE(constant.parameters.bytes[3]==16 && constant.parameters.stride[3]==0);
    desc[2]=15;
    REQUIRE(!resolve());
    desc[2]=records;
    desc[1]=32u<<16|1u<<31;
    REQUIRE(!resolve());
    desc[1]=32u<<16;
    desc[0]=0x3001;
    REQUIRE(!resolve());
}

void EmptyBindings() {
    const auto words=tests::FetchWords();
    VertexFetchState state{words,[](U,U){return 0u;}};
    std::string error;
    REQUIRE(!PlanFetch(state,4,8,12,1,error));
    state.empty_fetch=true;
    auto plan=PlanFetch(state,4,8,12,1,error);
    REQUIRE(plan && plan->attributes.size()==1 && !plan->attributes[0].control);
    const std::array<U,4> users{0,0,0x1000,0};
    std::array<U,4> desc{};
    BindingReader reader;
    reader.extent=[](U,ResourceKind,U,Wide){return 1024u;};
    reader.read=[&](U,U,Wide address,std::span<U> out){
        REQUIRE(address==0x1030 && out.size()==4);
        std::copy(desc.begin(),desc.end(),out.begin());
        return out.size();
    };
    auto resolve=[&]{return ResolveBindings(plan->bindings,users,reader);};
    const auto empty=resolve();
    REQUIRE(empty && MatchesFetch(*plan,empty.resources));
    REQUIRE(!empty.parameters.bytes[1] && !empty.parameters.stride[1]);
    for(U i=0;i<4;++i) {
        desc[i]=4;
        const auto current=resolve();
        REQUIRE(!current || !MatchesFetch(*plan,current.resources));
        desc[i]=0;
    }
    desc={0x2000,32u<<16,1,0x20077facu};
    REQUIRE(!MatchesFetch(*plan,resolve().resources));
    REQUIRE(MatchesFetch(*plan,empty.resources));
    Registers regs{};
    regs[256]="%vid";
    Builder b;
    REQUIRE(EmitFetch(b,*plan,regs,error));
    REQUIRE(b.Body().find("@armgt_vertex_word")!=std::string::npos);
}

void RejectsAndOffsets() {
    auto words=tests::FetchWords();
    U control=0x20052fac;
    std::string error;
    VertexFetchState state{words,[&](U,U){return control;}};
    REQUIRE(!PlanFetch(state,4,8,12,0,error));
    REQUIRE(!PlanFetch(state,4,8,12,31,error));
    REQUIRE(!PlanFetch(state,4,6,12,1,error));
    REQUIRE(!PlanFetch(state,4,8,11,1,error));
    REQUIRE(!PlanFetch(state,9,8,12,1,error));
    REQUIRE(!PlanFetch({words,{}},4,8,12,1,error));
    for (U bad:{0u,0x20052fa0u,0x20054204u,0x20852facu,0x20027205u,
                0x2000d22cu,0x2001d3acu,0x2001d20cu,0x2000d244u,
                0x2005f2acu,0x2005f2ecu,0x20054facu|(1u<<24)}) {
        control=bad;
        REQUIRE(!PlanFetch(state,4,8,12,1,error));
    }
    control=0x20052fac;
    for (U i=0;i<words.size();++i) {
        words[i]^=1;
        REQUIRE(!PlanFetch(state,4,8,12,1,error));
        words[i]^=1;
    }
    auto ins=Decode(words,2);
    REQUIRE(ins);
    Builder b;
    Registers regs{};
    REQUIRE(!EmitFormatted(b,*ins,2,control,regs,error));
    regs[256]="%vid";
    for (U mask:{1u,0x1000u,0x2000u,0x10000u}) {
        ins->lo^=mask;
        REQUIRE(!EmitFormatted(b,*ins,2,control,regs,error));
        ins->lo^=mask;
    }
    for (U mask:{0x400000u,0x800000u,0x01000000u}) {
        ins->hi^=mask;
        REQUIRE(!EmitFormatted(b,*ins,2,control,regs,error));
        ins->hi^=mask;
    }
    REQUIRE(b.Body().empty() && b.Declarations().empty());

    words[0]+=4u<<15;
    words[3]+=1u<<16;
    words.insert(words.begin(),{(37u<<25)|8u,(37u<<25)|(3u<<17)|(3u<<9)|9u});
    state.words=words;
    REQUIRE(!PlanFetch(state,8,8,16,1,error));
    const auto plan=PlanFetch(state,10,8,16,1,error);
    REQUIRE(plan && plan->adjust && !EmitFetch(b,*plan,regs,error));
    regs[8]="%base"; regs[9]="%first"; regs[259]="%iid";
    REQUIRE(EmitFetch(b,*plan,regs,error));
    REQUIRE(regs[256]!="%vid" && regs[259]!="%iid" &&
            !regs[106].empty() && regs[106]==regs[107]);
}
} // namespace

int main() {
    LocalRows();
    EmptyBindings();
    TypedLoads();
    InterleavedLoads();
    EquivalentFetchControls();
    Bindings();
    RejectsAndOffsets();
    std::puts("PASS AIR vertex fetch formats, binding guards, rebinding and base offsets");
}
