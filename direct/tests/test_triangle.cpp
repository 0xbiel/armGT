#include "triangle_fixture.hpp"
#include "layer_fixture.hpp"
#include <armgt/direct/triangle_gather.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace armgt::direct;
using namespace armgt::direct::triangle;
using namespace armgt::direct::tests;
namespace {
int checks{};
#define CHECK(...) do {++checks;if(!(__VA_ARGS__)){std::fprintf(stderr,"failed line=%d %s\n",__LINE__,#__VA_ARGS__);std::abort();}}while(0)
void Layer() {
    LayerFixture f;
    auto check=[&](bool dynamic) {
        const auto m=CompileFragment(f.pixel,f.state);
        const auto a=air::Build(f.pixel,f.state);
        CHECK(m && a && !m.approximate && a.entries.size()==1 && !a.entries[0].approximate);
        CHECK((m.msl.find("uint direct_layer [[render_target_array_index]]")!=std::string::npos)==dynamic);
        CHECK((a.ir.find("!\"air.render_target_array_index\"")!=std::string::npos)==dynamic);
        CHECK((a.ir.find("and i32 %direct_layer, 2047")!=std::string::npos)==dynamic);
    };
    check(true);
    f.state.io.ancillary=2|(1u<<16);
    CHECK(!CompileFragment(f.pixel,f.state));
    CHECK(!air::Build(f.pixel,f.state));
    f.state.io.render_target_array_index=false;
    check(false);
    f.state.io.render_target_array_index=true;
    f.state.io.ancillary=2;
    f.state.io.input_addr=f.state.io.input_ena=1u<<8;
    CHECK(!CompileFragment(f.pixel,f.state));
    CHECK(!air::Build(f.pixel,f.state));
}
void Source() {
    // Authored split XY on PARAM3.ZW and scaled Z on PARAM5.X.
    IoState s{};s.num_interp=2;
    s.input_cntl[0]=3;s.input_cntl[1]=5;
    s.varyings[3]={5,12};s.varyings[5]={8,1};
    const auto f=FetchWords(),v=VertexWords();
    Words p;Id(p,0,2);Id(p,0,3);
    p.insert(p.end(),{Move(20,1,0,0),Move(21,1,0,1),Move(22,1,0,2),0xbf810000u});
    auto proof=[&](const Words& a,const Words& b,const Words& c){return FindTriplet(Read(a),Read(b),Read(c),s);};
    auto source=proof(f,v,p);
    CHECK(source && source->table_sgpr==2 && source->table_dword==12);
    CHECK(source->components==std::array<U,3>{14,15,20});
    Words t;
    for(auto [i,bits]:std::array<std::pair<U,U>,12>{{{0,1},{0,256},{0,512},{1,1},
        {2,1},{2,4096},{2,8192},{2,1<<18},{3,1},{3,1u<<23},{4,1},{5,2}}}) {
        t=f;t[i]^=bits;CHECK(!proof(t,v,p));
    }
    for(auto [i,bits]:std::array<std::pair<U,U>,10>{{{0,1u<<16},{2,1u},{3,1},{5,1},
        {6,1u<<9},{9,1u<<9},{10,1},{11,1u<<10},{12,1u<<16},{14,1}}}) {
        t=v;t[i]^=bits;CHECK(!proof(f,t,p));
    }
    for(U x:{Cv(1,4,1),0xbf84ffffu,0xbf840001u}) {
        t=v;t.insert(t.begin()+3,x);CHECK(!proof(f,t,p));
    }
    for(U x:{0xbefe0402u,0xbf840001u,Cv(1,10,1)}) {
        t=v;t.insert(t.begin()+11,x);CHECK(!proof(f,t,p));
    }
    t=v;t.insert(t.begin()+3,{0xbf840001u,Cv(1,4,1)});CHECK(!proof(f,t,p));
    t=v;t.insert(t.begin()+3,{0xbf840001u,Cv(1,21,1)});CHECK(proof(f,t,p));
    t=p;t[6]=Cv(1,18,15);CHECK(!proof(f,v,t));
    t=p;t[16]=t[17];CHECK(!proof(f,v,t));
    s.varyings[5].mask=0;CHECK(!proof(f,v,p));
    s.varyings[5].mask=1;s.input_cntl[0]|=1024u;CHECK(!proof(f,v,p));
    s.input_cntl[0]=3;s.samples=4;CHECK(!proof(f,v,p));
    s.samples=1;s.triangles=false;CHECK(!proof(f,v,p));
}

void MixedFlat() {
    TriangleFixture f;
    auto& s=f.state.io;
    s.num_interp=3;s.input_cntl[2]=0x409;s.varyings[9]={9,15};
    const auto at=f.pixel.size()-7;
    f.pixel.insert(f.pixel.begin()+at,Move(33,2,0,2));
    auto proof=[&]{return FindTriplet(Read(FetchWords()),Read(VertexWords()),Read(f.pixel),s);};
    CHECK(proof() && proof()==s.triplet && CoversMoves(s,Read(f.pixel)));
    const auto m=CompileFragment(f.pixel,f.state);
    const auto a=air::Build(f.pixel,f.state);
    CHECK(m && a && !m.approximate && !a.entries[0].approximate);
    CHECK(a.ir.find("user(locn9)")!=std::string::npos && a.ir.find("air.flat")!=std::string::npos);
    CHECK(a.ir.find("air.primitive_id")!=std::string::npos);
    for(U sel:{0,1}) {
        f.pixel[at]=Move(33,2,0,sel);
        CHECK(!proof() && !CoversMoves(s,Read(f.pixel)));
    }
    f.pixel[at]=Move(33,2,0,2);
    for(U ctl:{0x429,0x405,0x409+0x800}) {
        s.input_cntl[2]=ctl;
        CHECK(!proof() && !CoversMoves(s,Read(f.pixel)));
    }
    s.input_cntl[2]=0x409;s.varyings[9].mask=14;
    CHECK(!proof() && !CoversMoves(s,Read(f.pixel)));
}

void ByteSource() {
    FragmentState state{};
    auto& s=state.io;
    s.num_interp=2;s.input_cntl[0]=3;s.input_cntl[1]=5;
    s.varyings[3]={5,6};s.varyings[5]={8,1};
    s.barycentrics=true;s.input_ena=s.input_addr=2;
    s.spi_color_format=9;s.shader_mask=s.target_mask=15;
    s.targets[0]=IoTarget::Float;
    const auto f=ByteFetchWords(),v=ByteVertexWords(),p=BytePixelWords();
    auto proof=[&](const Words& fetch,const Words& vs,const Words& ps) {
        return FindTriplet(Read(fetch),Read(vs),Read(ps),s);
    };
    s.triplet=proof(f,v,p);
    CHECK(s.triplet && s.triplet->Valid() && s.triplet->single && s.triplet->Width()==1);
    const auto link=*s.triplet;
    CHECK(link.table_sgpr==2 && link.table_dword==12 && link.Control()==SingleUS8);
    CHECK(link.components==std::array<U,3>{14,Absent,Absent} && link.Lane(3,2)==0);
    CHECK(link.Lane(3,1)==3 && link.Lane(32,0)==3 && CoversMoves(s,Read(p)));
    const auto m=CompileFragment(p,state);
    const auto a=air::Build(p,state);
    CHECK(m && a && !m.approximate && !a.entries[0].approximate);
    CHECK(m.triplet==s.triplet && a.entries[0].triplet==s.triplet);
    CHECK(a.ir.find("user(locn5)")!=std::string::npos && a.ir.find("air.primitive_id")!=std::string::npos);
    CHECK(a.ir.find("air.dfdx")==std::string::npos && m.msl.find("dfdx")==std::string::npos);
    CHECK(!proof(FetchWords(),v,p));
    for(auto [i,mask]:std::array<std::pair<U,U>,5>{{{0,1},{2,1u<<18},{2,1},{3,1u<<23},{3,1}}}) {
        auto bad=f;bad[i]^=mask;CHECK(!proof(bad,v,p));
    }
    for(U index:{3,4}) {
        auto bad=v;bad[index]^=1;CHECK(!proof(f,bad,p));
    }
    for(auto word:{Move(14,0,2,0),Move(14,0,1,1),Move(14,0,2,3),Cv(1,14,13)}) {
        auto bad=p;bad[4]=word;CHECK(!proof(f,v,bad) && !CoversMoves(s,Read(bad)));
    }
    auto extra=p;extra.insert(extra.begin()+5,Move(17,0,1,2));
    CHECK(!proof(f,v,extra) && !CoversMoves(s,Read(extra)));
    VerifiedVertex b{2,12,SingleUS8,32,4,68,72,true,true,true};
    const SubmittedDraw draw{3,0,0,0,0,{},true,true,true,false};
    CHECK(Prepare(link,b,draw));
    for(U i=0;i<3;++i) {
        s.triplet=link;s.triplet->components[i]=i ? 15 : Absent;
        CHECK(!s.triplet->Valid() && !CoversMoves(s,Read(p)) && !Prepare(*s.triplet,b,draw));
    }
    b.control=IdentityUS8x4;CHECK(!Prepare(link,b,draw));
    b.control=SingleUS8;b.length=67;CHECK(!Prepare(link,b,draw));
    b.length=68;b.offset=2;CHECK(!Prepare(link,b,draw));
}

void Integration() {
    TriangleFixture fx;
    CHECK(fx.state.io.triplet);
    const auto& p=fx.pixel;
    auto& s=fx.state;
    const auto plan=PlanIo(s.io,Read(p));
    CHECK(plan && !plan.approximate && plan.output_mask==7);
    const auto m=CompileFragment(p,s);
    const auto a=air::Build(p,s);
    CHECK(m && a && a.entries.size()==1);
    CHECK(m.triplet==s.io.triplet && a.entries[0].triplet==s.io.triplet);
    CHECK(!m.approximate && !a.entries[0].approximate);
    CHECK(!m.uses_parameters && !a.entries[0].uses_parameters);
    CHECK(m.outputs==7 && a.entries[0].outputs==7);
    CHECK(m.msl.find("[[primitive_id]]")!=std::string::npos);
    CHECK(m.msl.find("locn5")!=std::string::npos);
    CHECK(m.msl.find("locn8")==std::string::npos);
    CHECK(m.msl.find("dfdx")==std::string::npos);
    CHECK(a.ir.find("air.primitive_id")!=std::string::npos);
    CHECK(a.ir.find("air.dfdx")==std::string::npos);
    CHECK(a.ir.find("user(locn5)")!=std::string::npos);
    CHECK(a.ir.find("user(locn8)")==std::string::npos);
    for(U slot:{IndexSlot,VertexSlot,ParamsSlot}) {
        CHECK(m.msl.find("[[buffer("+std::to_string(slot)+")]]")!=std::string::npos);
        CHECK(a.ir.find("!\"air.location_index\", i32 "+std::to_string(slot)+", i32 1")!=std::string::npos);
    }
    std::array<air::Request,2> pair{{{p,s},{p,s}}};
    auto batch=air::Build(pair);
    CHECK(batch && batch.entries.size()==2 && batch.entries[0].triplet && batch.entries[1].triplet);
    const auto helper=std::string("define internal i32 @armgt_triangle_word");
    CHECK(batch.ir.find(helper)!=std::string::npos && batch.ir.find(helper)==batch.ir.rfind(helper));
    for(U k=0;k<8;++k) {
        auto bad=s;
        auto body=p;
        switch(k) {
        case 0: bad.io.triplet.reset();break;
        case 1: bad.io.triplet->components[0]=13;break;
        case 2: bad.io.triplet->table_dword=1;break;
        case 3: bad.io.triplet->table_sgpr=0;break;
        case 4: bad.io.experimental_gradients=true;break;
        case 5: bad.io.experimental_integer_rounding=true;break;
        case 6: bad.io.input_cntl[1]|=0x400;break;
        case 7: body.insert(body.begin(),Move(44,0,1,2));break;
        }
        CHECK(!CompileFragment(body,bad));
        const auto failed=air::Build(body,bad);
        CHECK(!failed && failed.entries.size()==1 && !failed.entries[0].triplet);
    }
}


template<class Element>
void IndexRanges() {
    const Link l{2,16,{14,15,20}};
    constexpr U bytes=64000*32;
    const VerifiedVertex v{2,16,IdentityUS8x4,32,0,bytes,bytes,true,true,true};
    std::array<std::byte,1+520*sizeof(Element)> raw{};
    SubmittedDraw d{3,sizeof(Element),0,0,2*sizeof(Element),
        std::span<const std::byte>(raw).subspan(1),true,true,true,true};
    U state=29;
    const auto next=[&]{state=state*1664525u+1013904223u;return state;};
    const auto put=[&](U n,U x) {
        const auto item=static_cast<Element>(x);
        std::memcpy(raw.data()+1+(n+2)*sizeof(Element),&item,sizeof(item));
    };
    for(U j=0;j<1024;++j) {
        d.count=3*(1+next()%171);
        d.base_vertex=std::array<I,6>{0,2,-3,INT32_MIN,INT32_MAX,-200}[j%6];
        for(U k=0;k<d.count;++k)put(k,256+next()%63000);
        if(j&1)put(next()%d.count,std::array<U,5>{0,1,64000,65535,UINT32_MAX}[j%5]);
        const Params p{8,64000,2,d.count,sizeof(Element),d.base_vertex};
        bool valid=true;
        for(U k=0;k<d.count;++k)valid&=VertexIndex(p,d.index_snapshot,k).has_value();
        CHECK(Prepare(l,v,d).has_value()==valid);
    }
}


void Draw() {
    IndexRanges<std::uint16_t>();
    IndexRanges<std::uint32_t>();
    const Link l{2,12,{14,15,20}};
    VerifiedVertex v{2,12,IdentityUS8x4,60,8,7*60+4,8+7*60+4,true,true,true};
    const std::array<std::uint16_t,7> idx16={65535,3,4,10,8,9,4};
    const std::array<U,8> idx32={~0u,~0u,0,1,5,4,3,1};
    SubmittedDraw d{6,2,0,-3,2,std::as_bytes(std::span(idx16)),true,true,true,true};
    const auto p=Prepare(l,v,d);
    CHECK(p && p->vertex_count==8 && p->first==1 && p->stride_words==15);
    CHECK(VertexIndex(*p,d.index_snapshot,0)==0);
    CHECK(VertexIndex(*p,d.index_snapshot,2)==7);
    CHECK(!VertexIndex(*p,d.index_snapshot,6));
    for(int k=0;k<11;++k) {
        auto w=v;
        switch(k) {
        case 0:w.table_sgpr++;break;
        case 1:w.table_dword+=4;break;
        case 2:w.control^=1;break;
        case 3:w.stride=0;break;
        case 4:w.stride=59;break;
        case 5:w.offset=1;break;
        case 6:w.length--;break;
        case 7:w.buffer_size--;break;
        case 8:w.matching_address=false;break;
        case 9:w.readonly_unswizzled=false;break;
        case 10:w.valid_descriptor=false;break;
        }
        CHECK(!Prepare(l,w,d));
    }
    for(int k=0;k<14;++k) {
        auto e=d;
        switch(k) {
        case 0:e.count=4;break;
        case 1:e.count=9;break;
        case 2:e.index_size=3;break;
        case 3:e.first_vertex=1;break;
        case 4:e.base_vertex=-2;break;
        case 5:e.base_vertex=-4;break;
        case 6:e.index_offset=1;break;
        case 7:e.index_offset=UINT64_MAX;break;
        case 8:e.direct_triangle_list=false;break;
        case 9:e.one_instance=false;break;
        case 10:e.original_indices=false;break;
        case 11:e.immutable_indices=false;break;
        case 13:e.first_instance=1;break;
        case 12:e.index_snapshot=e.index_snapshot.first(13);break;
        }
        CHECK(!Prepare(l,v,e));
    }
    d.index_size=4;d.index_snapshot=std::as_bytes(std::span(idx32));d.index_offset=8;d.base_vertex=2;
    auto q=Prepare(l,v,d);
    CHECK(q && q->first==2 && VertexIndex(*q,d.index_snapshot,0)==2);
    CHECK(VertexIndex(*q,d.index_snapshot,2)==7);
    d.index_offset=0;CHECK(!Prepare(l,v,d)); // 0xffffffff + base, no 32-bit wrap
    d.index_offset=8;d.base_vertex=INT32_MIN;CHECK(!Prepare(l,v,d));
    d={6,0,2,0,0,{},true,true,true,false};q=Prepare(l,v,d);
    CHECK(q && q->first==2 && VertexIndex(*q,{},5)==7);
    d.first_vertex=3;CHECK(!Prepare(l,v,d));
    d.first_vertex=UINT32_MAX;CHECK(!Prepare(l,v,d));
    for(U a=0;a<256;++a)for(U b=0;b<256;++b) {
        const float x=float(a),y=float(b),s=std::bit_cast<float>(0x3b808081u);
        CHECK(x+(y-x)==y);
        CHECK(std::abs((x*s+(y*s-x*s))-y*s)<=std::numeric_limits<float>::epsilon());
    }
}
}
int main(){Layer();Source();MixedFlat();ByteSource();Draw();Integration();std::printf("armGT Direct triangle checks=%d\n",checks);return 0;}
