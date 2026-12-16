#include <armgt/direct/integer.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
using namespace armgt::direct;
using U=std::uint32_t;
using Code=std::vector<Instruction>;
static unsigned checks=0;
#define CHECK(x) do { ++checks; if(!(x)) {std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);std::abort();} } while (0)
static Instruction unary(U op,U dst,U src) {
    return {Format::Vop1,static_cast<std::uint16_t>(op),0,(63u<<25)|(dst<<17)|(op<<9)|(src+256),0,1};
}
static Instruction vin(U dst,U sel,U ch=0) {
    return {Format::Vintrp,2,0,(50u<<26)|(dst<<18)|(2u<<16)|(ch<<8)|sel,0,1};
}
static Instruction add(U dst,U a,U b) {
    return {Format::Vop2,3,0,(3u<<25)|(dst<<17)|(b<<9)|(a+256),0,1};
}
static Instruction branch(U offset) {
    return {Format::Sopp,4,0,0xbf840000u|offset,0,1};
}
static Code pc(Code src) {
    U n=0;
    for(auto& ins:src){ins.pc=n;n+=ins.words;}
    return src;
}
int main() {
    IoState s{};
    s.input_ena=s.input_addr=3; s.barycentrics=true;
    s.num_interp=1; s.input_cntl[0]=3; s.varyings[3]={5,15};
    s.targets[0]=IoTarget::Float; s.spi_color_format=4;
    s.target_mask=s.shader_mask=15;
    const Instruction attr{Format::Exp,0,0,(62u<<26)|(35u<<4)|15,0x13121110,2};
    const Instruction color{Format::Exp,0,0,(62u<<26)|0x1c0f,0x13121110,2};
    const Instruction fetch{Format::Sop1,33,0,0xbe802100,0,1};
    const Instruction restore{Format::Sop1,4,0,0xbefe0402,0,1};
    const Code vs={unary(6,16,4),attr};
    const Code ps={vin(8,2),vin(9,0),vin(10,1),add(11,8,9),add(12,10,8),
                   unary(8,13,8),unary(8,14,11),unary(8,15,12),color};
    const auto check=[&](const Code& v,const Code& p,bool verified=false) {
        return ProveIntegerParams(pc(v),pc(p),s,verified)[3];
    };
    CHECK(check(vs,ps)==1);
    CHECK(check({unary(5,16,4),attr},ps)==1);
    CHECK(check({unary(1,16,4),attr},ps)==0);
    CHECK(check({attr},ps)==0);
    CHECK(check({unary(6,16,4),unary(1,16,8),attr},ps)==0);
    CHECK(check({unary(6,16,4),restore,attr},ps)==0);
    CHECK(check({branch(1),unary(6,16,4),attr},ps)==0);
    CHECK(check({unary(6,16,4),attr,attr},ps)==0);
    CHECK(check({unary(1,1,1),unary(1,0,0),fetch,unary(6,16,4),attr},ps)==0);
    CHECK(check({unary(1,1,1),unary(1,0,0),fetch,unary(6,16,4),attr},ps,true)==1);
    CHECK(check({unary(1,1,1),fetch,unary(6,16,4),attr},ps,true)==0);
    auto p=ps;p[3]=add(11,9,10);CHECK(check(vs,p)==0);
    p=ps;p[2]=vin(10,0);CHECK(check(vs,p)==0);
    p=ps;p[2]=vin(10,1,1);CHECK(check(vs,p)==0);
    p=ps;p[6]=unary(1,14,11);CHECK(check(vs,p)==0);
    p=ps;p[7]=unary(8,15,11);CHECK(check(vs,p)==0);
    p=ps;p.insert(p.begin()+2,restore);CHECK(check(vs,p)==0);
    p=ps;p.insert(p.begin(),branch(3));CHECK(check(vs,p)==0);
    p=ps;p.insert(p.begin()+4,unary(1,25,11));CHECK(check(vs,p)==0);
    auto broken=pc(vs);broken[1].pc=3;CHECK(ProveIntegerParams(broken,pc(ps),s)[3]==0);
    s.input_cntl[0]|=0x400;CHECK(check(vs,ps)==0);
    s.input_cntl[0]=3;s.varyings[3].mask=14;CHECK(check(vs,ps)==0);
    s.varyings[3].mask=15;s.varyings[3].integer_mask=check(vs,ps);
    s.experimental_integer_rounding=true;
    CHECK(!PlanIo(s,pc(ps)));
    s.experimental_gradients=true;
    const auto io=PlanIo(s,pc(ps));
    CHECK(io && io.approximate && io.steps[0].expr.find("rint(")!=std::string::npos);
    CHECK(io.steps[1].expr.find("direct_p10_5.x")!=std::string::npos);
    CHECK(io.steps[2].expr.find("direct_p20_5.x")!=std::string::npos);
    s.experimental_integer_rounding=false;
    CHECK(PlanIo(s,pc(ps)).steps[0].expr.find("rint(")==std::string::npos);
    s.experimental_integer_rounding=true;s.varyings[3].integer_mask=2;
    CHECK(PlanIo(s,pc(ps)).steps[0].expr.find("rint(")==std::string::npos);
    s.per_vertex=true;s.varyings[3].integer_mask=1;
    CHECK(PlanIo(s,pc(ps)).steps[0].expr.find("rint(")==std::string::npos);
    std::printf("%u integer linkage checks passed\n",checks);
}
