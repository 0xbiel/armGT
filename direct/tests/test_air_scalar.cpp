#include <armgt/direct/air_scalar.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using U=std::uint32_t;
using Regs=std::array<std::string,512>;
using Live=std::bitset<512>;
void Check(bool ok,int line) {
    if (!ok) {
        std::fprintf(stderr,"air scalar test failure on line %d\n",line);
        std::abort();
    }
}
#define CHECK(x) Check(bool(x), __LINE__)

constexpr U kScc=128;
constexpr U kExec=126;
constexpr U dst=8;
constexpr U unary(U op,U x=0,U d=dst) { return 0xbe800000u|(d<<16)|(op<<8)|x; }
constexpr U binary(U op,U x=0,U y=2,U d=dst) { return 0x80000000u|(op<<23)|(d<<16)|(y<<8)|x; }
constexpr U compare(U op,U x=0,U y=2) { return 0xbf000000u|(op<<16)|(y<<8)|x; }
constexpr U movk(U imm) { return 0xb0000000u|(dst<<16)|(imm&65535u); }
constexpr U sopp(U op) { return 0xbf800000u|(op<<16); }
constexpr U literal=0xfedcba98u;
Instruction instruction(U lo) {
    const U raw[]{lo,literal};
    auto i=Decode(raw,0);
    CHECK(i);
    return *i;
}
Regs inputs() {
    Regs r;
    r[0]="%a";r[1]="%h";r[2]="%b";r[3]="%k";
    r[106]="%p";r[107]="%t";r[126]="%e";r[127]="%f";
    r[128]="%s";r[256]="%a";r[511]="%k";
    return r;
}

void source_tests() {
    Regs r;
    for (U i=0;i<512;++i) r[i]="%x"+std::to_string(i);
    Builder b;
    for (U i=0;i<540;++i) {
        const bool ok=i<104 || (i>=106 && i<=124) || (i>=126 && i<=208) ||
                      (i>=240 && i<=247) || (i>=251 && i<=253) || (i>=255 && i<=511);
        const auto v=Source(b,r,i,literal);
        CHECK(ok==!v.empty());
        if (i<104 || (i>=106 && i<=124) || i==126 || i==127 || (i>=256 && i<=511))
            CHECK(v==r[i]);
    }
    CHECK(Source(b,r,128,0)=="0");
    CHECK(Source(b,r,192,0)=="64");
    CHECK(Source(b,r,193,0)=="-1");
    CHECK(Source(b,r,208,0)=="-16");
    CHECK(Source(b,r,240,0)=="1056964608");
    CHECK(Source(b,r,247,0)=="-1065353216");
    CHECK(Source(b,r,255,0x80000000)=="-2147483648");
    CHECK(Source(b,r,0xffffffff,0).empty());
    Regs blank;
    Builder missing;
    for (U i : {0u,251u,252u,253u,256u,511u}) CHECK(Source(missing,blank,i,0).empty());
    CHECK(missing.Body().empty());
}

void admission_tests() {
    auto r=inputs();
    r[dst]="%d";
    Live all;
    all.set();
    const auto accepted=[&](Format kind,U op,U lo) {
        Builder b;
        Instruction i{kind,static_cast<std::uint16_t>(op),0,lo,0,1};
        return BuildScalar(b,i,r,all).has_value();
    };
    for (U op=0;op<128;++op) {
        CHECK(accepted(Format::Sop1,op,unary(0))==
              (op==3 || op==4 || op==8 || op==11 || op==36));
        CHECK(accepted(Format::Sop2,op,binary(0))==
              (op==0 || op==2 || op==10 || op==11 || (op>=14&&op<=30) ||
               op==32 || op==34 || op==36 || op==38));
        CHECK(accepted(Format::Sopc,op,compare(0))==(op<=13));
        CHECK(accepted(Format::Sopk,op,movk(0))==(op==0 || op==7));
        CHECK(accepted(Format::Sopp,op,sopp(0))==(op==0 || op==12));
        CHECK(!accepted(Format::Mimg,op,0));
    }
    Builder b;
    const auto reject=[&](U lo,bool vote=false,bool whole=false) {
        CHECK(!BuildScalar(b,instruction(lo),r,all,vote,whole));
    };
    reject(unary(4,1));
    reject(unary(4,255));
    reject(unary(4,240));
    reject(unary(3,0,109));
    reject(unary(4,0,9));
    reject(unary(8,0,124));
    reject(unary(10,0,kExec));
    reject(unary(10,kExec,kExec),false,true);
    reject(unary(10,1,kExec),false,true);
    reject(unary(10,0,dst),false,true);
    reject(unary(36,0,kExec));
    reject(binary(11,1));
    reject(binary(15,0,253));
    reject(binary(15,0,2,9));
    reject(binary(0,0,2,108));
    reject(binary(19),true);
    reject(binary(21,0,2,106),true);
    reject(binary(21),true,true);
    reject(compare(14));
    reject(sopp(1));
    reject(sopp(0),false,true);
    CHECK(b.Body().empty() && b.Declarations().empty());
}

void scalar_offset_tests() {
    auto r=inputs();
    const auto cmp=instruction(movk(0xfffd) | (7u << 23)); // S_CMPK_LT_I32 s8, -3
    Live live;
    live.set(dst);
    Builder b;
    auto dead=BuildScalar(b,cmp,r,live);
    CHECK(dead && dead->empty() && b.Body().empty());
    live.set(kScc);
    CHECK(!BuildScalar(b,cmp,r,live));
    CHECK(!BuildScalar(b,instruction(0xb3ea0000u),r,live)); // VCC is not an ordinary SGPR.
    CHECK(b.Body().empty());
    r[dst]="%d";
    auto lt=BuildScalar(b,cmp,r,live);
    CHECK(lt && lt->size()==1 && lt->front().dst==kScc);
    CHECK(b.Body().find("icmp slt i32 %d, -3")!=std::string::npos);
    auto product=BuildScalar(b,instruction(binary(38)),r,live);
    CHECK(product && product->size()==1 && product->front().dst==dst);
    CHECK(b.Body().find("mul i32 %a, %b")!=std::string::npos);
    auto shifted=BuildScalar(b,instruction(binary(34)),r,live);
    CHECK(shifted && shifted->size()==2 && shifted->front().dst==kScc && shifted->back().dst==dst);
    CHECK(b.Body().find("and i32 %b, 31")!=std::string::npos);
    CHECK(b.Body().find("ashr i32 %a,")!=std::string::npos);
    CHECK(b.Body().find("icmp ne i32 "+shifted->back().value+", 0")!=std::string::npos);
}

void liveness_tests() {
    auto r=inputs();
    Regs empty;
    Builder b;
    Live live;
    CHECK(BuildScalar(b,instruction(unary(11)),empty,live)->empty());
    CHECK(BuildScalar(b,instruction(binary(21)),empty,live,true)->empty());
    CHECK(BuildScalar(b,instruction(compare(11)),empty,live)->empty());
    CHECK(b.Body().empty() && b.Declarations().empty());
    live.set(dst);
    auto save=BuildScalar(b,instruction(unary(36)),r,live);
    CHECK(save && save->size()==1 && save->front().value=="%e");
    auto low=BuildScalar(b,instruction(binary(21)),r,live,true);
    CHECK(low && low->size()==1 && low->front().dst==dst);
    CHECK(b.Body().find("%h")==std::string::npos && b.Declarations().empty());
    Builder h;
    live.reset();live.set(dst+1);
    Regs only_hi;
    only_hi[1]="%h";only_hi[3]="%k";
    auto high=BuildScalar(h,instruction(binary(17)),only_hi,live);
    CHECK(high && high->size()==1 && high->front().dst==dst+1);
    CHECK(h.Body().find("%a")==std::string::npos);
    live.set(kScc);
    Builder miss;
    CHECK(!BuildScalar(miss,instruction(binary(17)),only_hi,live));
    CHECK(miss.Body().empty());
    live.reset();live.set(kScc);
    auto sc=BuildScalar(h,instruction(binary(21)),r,live,true);
    CHECK(sc && sc->size()==1 && sc->front().dst==kScc);
    CHECK(h.Body().find("call i1 @air.quad_any")!=std::string::npos);
    CHECK(h.Body().find("%a")!=std::string::npos);
    live.set();
    auto whole=BuildScalar(h,instruction(unary(10,0,kExec)),empty,live,false,true);
    CHECK(whole && whole->size()==3 && (*whole)[2].value=="true");
    auto prologue=BuildScalar(h,instruction(unary(10,kExec,kExec)),r,live);
    CHECK(prologue && prologue->size()==3 && (*prologue)[1].value=="%e" && (*prologue)[2].value=="%f");
    auto pair=BuildScalar(h,instruction(unary(4,106)),r,live);
    CHECK(pair && pair->size()==2 && (*pair)[0].value=="%p" && (*pair)[1].value=="%t");
    CHECK(!BuildScalar(miss,instruction(binary(0,251,10)),r,live));
    CHECK(miss.Body().empty());
    CHECK(!BuildScalar(miss,instruction(binary(11)),only_hi,live));
    CHECK(!BuildScalar(miss,instruction(unary(36)),empty,live));
    CHECK(miss.Body().empty());
    auto aliased=BuildScalar(h,instruction(unary(36,0,0)),r,live);
    CHECK(aliased && aliased->size()==5);
    CHECK((*aliased)[0].dst==0 && (*aliased)[0].value=="%e");
    CHECK((*aliased)[1].dst==1 && (*aliased)[1].value=="%f");
    CHECK((*aliased)[2].dst==kScc);
    CHECK((*aliased)[3].dst==126 && (*aliased)[4].dst==127);
    CHECK(BuildScalar(h,instruction(unary(11)),r,live));
    CHECK(BuildScalar(h,instruction(unary(11)),r,live));
    CHECK(h.Declarations().find("declare i32 @air.reverse_bits.i32")==
          h.Declarations().rfind("declare i32 @air.reverse_bits.i32"));
}

// Export synthetic cases as named raw i32 values to the CPU/assembler harness.
void emit_test_ir() {
    auto r=inputs();
    Live all;
    all.set();
    Builder b;
    std::string outputs;
    const auto emit=[&](const std::string& tag,U lo,bool vote=false,bool whole=false) {
        auto result=BuildScalar(b,instruction(lo),r,all,vote,whole);
        CHECK(result);
        for (const auto& [slot,value] : *result) {
            CHECK(!value.empty());
            auto word=slot==kScc ? b.Assign("zext i1 "+value+" to i32") : value;
            outputs+=tag+" "+std::to_string(slot)+" "+word+"\n";
        }
    };
    for (U op : {3u,4u,8u,11u,36u}) emit("u"+std::to_string(op),unary(op));
    for (U op : {0u,2u,10u,11u,30u,32u,36u}) emit("b"+std::to_string(op),binary(op));
    for (U op=14;op<=29;++op) emit("b"+std::to_string(op),binary(op));
    for (U op=0;op<=13;++op) emit("c"+std::to_string(op),compare(op));
    emit("prologue",unary(10,kExec,kExec));
    emit("whole",unary(10,0,kExec),false,true);
    emit("quad",binary(21),true);
    emit("alias",unary(36,0,0));
    emit("vcc",unary(4,106));
    emit("neg",unary(4,208));
    emit("positive",unary(4,192));
    for (U n : {0u,0x7fffu,0x8000u,0xffffu}) emit("k"+std::to_string(n),movk(n));
    for (U s=128;s<=255;++s) {
        auto value=Source(b,r,s,literal);
        if (!value.empty()) outputs+="s"+std::to_string(s)+" 8 "+value+"\n";
    }
    std::printf("%s;--BODY\n%s;--OUTPUTS\n%s",b.Declarations().c_str(),b.Body().c_str(),outputs.c_str());
}
} // namespace

int main(int argc,char**) {
    source_tests();
    admission_tests();
    scalar_offset_tests();
    liveness_tests();
    if (argc > 1) emit_test_ir();
    else std::puts("Scalar AIR admission, aliasing, liveness and selector checks passed");
}

