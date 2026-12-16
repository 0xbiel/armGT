#include <armgt/direct/air_vertex_io.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using namespace armgt::direct::air::vertex;
using U=std::uint32_t;
using Code=std::vector<Instruction>;
using Values=std::array<std::string,4>;
int checks{};
#define CHECK(...) do {++checks;if(!(__VA_ARGS__)){std::fprintf(stderr,"failed line=%d %s\n",__LINE__,#__VA_ARGS__);std::abort();}}while(false)

Instruction Export(U t,U mask,bool done=false) {
    return {Format::Exp,0,0,(62u<<26)|(t<<4)|mask|(U(done)<<11),0x03020100u,2};
}
constexpr OutputState layered{.vs_output_control=0x1240000u};
const Values point{"%x","%y","%z","%w"};
const Values layer{"","","%layer",""};
const Values partial{"%a","","%c","%d"};
const Code code{Export(13,4),Export(35,13),Export(12,15,true),Export(32,15)};

void Layout() {
    const auto plan=PlanOutput(code,layered);
    CHECK(plan && plan->fields.size()==4 && plan->layer);
    CHECK(plan->result_type=="<{ <4 x float>, i32, <4 x float>, <4 x float> }>");
    CHECK(plan->fields[0].instruction==2 && plan->fields[1].instruction==0);
    CHECK(plan->fields[2].instruction==3 && plan->fields[3].instruction==1);
    CHECK(plan->varying_masks[0]==15 && plan->varying_masks[3]==13);
    CHECK(plan->output_metas[0].find("!\"air.position\", !\"air.invariant\"")==0);
    CHECK(plan->output_metas[1].find("!\"air.render_target_array_index\"")==0);
    CHECK(plan->output_metas[2].find("!\"user(locn0)\"")!=std::string::npos);
    CHECK(plan->output_metas[3].find("!\"user(locn3)\"")!=std::string::npos);
    Builder b;
    OutputValues outputs{};
    CHECK(!FinishOutput(b,*plan,outputs));
    CHECK(!EmitOutput(b,*plan,4,partial,outputs));
    CHECK(!EmitOutput(b,*plan,0,{},outputs));
    CHECK(EmitOutput(b,*plan,0,layer,outputs));
    CHECK(!EmitOutput(b,*plan,0,layer,outputs));
    CHECK(EmitOutput(b,*plan,1,partial,outputs));
    CHECK(!EmitOutput(b,*plan,2,partial,outputs));
    CHECK(EmitOutput(b,*plan,2,point,outputs));
    CHECK(!FinishOutput(b,*plan,outputs));
    CHECK(EmitOutput(b,*plan,3,point,outputs));
    CHECK(FinishOutput(b,*plan,outputs));
    CHECK(b.Body().find("and i32 %layer, 2047")!=std::string::npos);
    CHECK(b.Body().find("fneg float")!=std::string::npos);
    CHECK(b.Body().find("fadd float")==std::string::npos);
    CHECK(b.Body().find("fdiv float")==std::string::npos);
    CHECK(b.Body().find("insertelement <4 x float> zeroinitializer")!=std::string::npos);
    CHECK(b.Body().find("insertvalue "+plan->result_type)!=std::string::npos);
}
void Positions() {
    const Code simple{Export(12,15,true)};
    auto clamp=layered;
    clamp.clipper_control=kDepthClampControl;
    auto clamped=PlanOutput(code,clamp);
    CHECK(clamped && clamped->state==clamp);
    Builder clip;
    OutputValues values{};
    CHECK(EmitOutput(clip,*clamped,2,point,values));
    CHECK(clip.Body().find("fadd float ")!=std::string::npos);
    CHECK(clip.Body().find("5.000000e-01")!=std::string::npos);
    for (U bits:{1u<<26,1u<<27,kDepthClampControl|(1u<<19)}) {
        clamp.clipper_control=bits;
        CHECK(!PlanOutput(code,clamp));
    }
    CHECK(!PlanOutput(simple,OutputState{.clipper_control=kDepthClampControl}));
    for(U k=0;k<32;++k) {
        OutputState state{};
        state.flip_y=k&1;
        state.clipper_control=(k&2)?0u:1u<<19;
        state.viewport_control=63u|((k>>2)<<8);
        auto plan=PlanOutput(simple,state);
        CHECK(plan && !plan->layer && plan->result_type=="<{ <4 x float> }>");
        Builder b;
        OutputValues values{};
        CHECK(EmitOutput(b,*plan,0,point,values));
        CHECK(FinishOutput(b,*plan,values));
        const auto op=[&](const char* s){return b.Body().find(s)!=std::string::npos;};
        CHECK(op("fneg float")==state.flip_y);
        CHECK(op("fadd float")==bool(k&2));
        CHECK(op("fdiv float")==!(k&16));
        CHECK(op("fmul float")==bool(k&14));
    }
}
void Reject() {
    for(U k=0;k<20;++k) {
        auto c=code;
        auto s=layered;
        switch(k) {
        case 0:c.clear();break;
        case 1:c.erase(c.begin()+2);break;
        case 2:c.push_back(c[1]);break;
        case 3:c.push_back(c[2]);break;
        case 4:c[0].lo|=2048;break;
        case 5:c[0].lo|=2;break;
        case 6:c[1].lo|=2048;break;
        case 7:c[1].lo|=1024;break;
        case 8:c[1].lo|=4096;break;
        case 9:c[1].lo&=~15u;break;
        case 10:c[2].lo&=~2048u;break;
        case 11:c[2].lo&=~2u;break;
        case 12:c[3]=Export(14,15);break;
        case 13:c[1].words=1;break;
        case 14:c[1].lo|=1u<<21;break;
        case 15:s.vs_output_control=0;break;
        case 16:s.vs_output_control|=1u<<19;break;
        case 17:s.clipper_control|=1u;break;
        case 18:s.viewport_control|=1u<<13;break;
        case 19:c.erase(c.begin());break;
        }
        CHECK(!PlanOutput(c,s));
    }
}
}
int main() {
    Layout();Positions();Reject();
    std::printf("armGT Direct vertex output checks=%d\n",checks);
}

