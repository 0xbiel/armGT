#include <armgt/direct/vector.hpp>

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

using namespace armgt::direct;

namespace {
using U = std::uint32_t;
using Text = std::string;

void Require(bool test, int line) {
    if (!test) {
        std::fprintf(stderr, "Vector test failed on line %d\n", line);
        std::abort();
    }
}

#define CHECK(expr) Require(bool(expr), __LINE__)

Instruction Ins(U lo, U hi = 0) {
    const std::array code{lo, hi};
    auto result = Decode(code, 0);
    CHECK(result);
    return *result;
}

Instruction Unary(U op, U a = 257, U dst = 5) {
    return Ins(0x7e000000u | dst << 17 | op << 9 | a);
}

Instruction Binary(U op, U a = 257, U b = 2, U dst = 5) {
    return Ins(op << 25 | dst << 17 | b << 9 | a, 0x3f800000u);
}

Instruction Wide(U op, U a = 257, U b = 258, U c = 259, U dst = 6,
                 U absolute = 0, U negate = 0, U scale = 0, bool clamp = false) {
    return Ins(0xd0000000u | op << 17 | U(clamp) << 11 | absolute << 8 | dst,
               negate << 29 | scale << 27 | c << 18 | b << 9 | a);
}

Instruction Cmp(U op) { return Ins(0x7c000000u | op << 17 | 2 << 9 | 257); }

void CheckEncoding() {
    const auto unary = DecodeVector(Unary(1, 255));
    CHECK(unary && unary->src[0] == 255 && unary->count == 1 && unary->dst == 261);
    const auto mac = DecodeVector(Wide(287, 257, 8, 0, 3));
    CHECK(mac && mac->src[0] == 257 && mac->src[1] == 8 && mac->src[2] == 259);
    CHECK(mac->dst == 259 && mac->count == 3);
    for (U op : {32u, 33u}) {
        const auto lit = DecodeVector(Binary(op));
        CHECK(lit && lit->src[1] == 258 && lit->src[2] == 255 && lit->count == 3);
    }
    const auto carry = DecodeVector(Binary(37));
    CHECK(carry && carry->mask_dst == 106 && carry->dst == 261 && carry->mask_src == 0xffff);
    const auto with_carry = DecodeVector(Binary(40));
    CHECK(with_carry && with_carry->mask_src == 106 && with_carry->mask_dst == 106);
    const auto vcc = DecodeVector(Binary(0));
    CHECK(vcc && vcc->mask_src == 106 && vcc->count == 2);
    const auto choose = DecodeVector(Wide(256, 257, 258, 8));
    CHECK(choose && choose->mask_src == 8 && choose->count == 2);
    const auto cmp = DecodeVector(Cmp(149));
    CHECK(cmp && cmp->writes_exec && cmp->dst == 0xffff && cmp->mask_dst == 106);
    const auto wide = DecodeVector(Wide(1, 257, 258, 0, 6, 1, 2));
    CHECK(wide && wide->mask_dst == 6 && !wide->writes_exec && wide->count == 2);
    const auto first = DecodeVector(Unary(2));
    CHECK(first && first->form == VectorForm::ReadFirstLane && first->dst == 5);
    const auto read = DecodeVector(Binary(1, 257, 141));
    CHECK(read && read->form == VectorForm::ReadLane && read->src[1] == 141 && read->dst == 5);
    const auto write = DecodeVector(Binary(2, 4, 128));
    CHECK(write && write->form == VectorForm::WriteLane && write->src[0] == 4);
    CHECK(write->src[1] == 128 && write->src[2] == 261 && write->dst == 261);
    const auto rel = DecodeVector(Unary(67));
    CHECK(rel && rel->form == VectorForm::RelativeSource && rel->src[1] == 124);
    const auto lo = DecodeVector(Binary(35, 193, 0));
    const auto hi = DecodeVector(Wide(292, 193, 257, 0));
    CHECK(lo && lo->form == VectorForm::MaskCountLow);
    CHECK(hi && hi->form == VectorForm::MaskCountHigh);
    const std::array<Text, 3> abc{"a", "b", "c"};
    const auto sum = EmitVector(Binary(40), abc, "carry");
    CHECK(sum.value.find("carry") != Text::npos && sum.mask.find("carry") != Text::npos);
    const auto pred = EmitVector(Cmp(149), abc, "");
    CHECK(!pred.mask.empty() && pred.value.empty());
    const auto swap = EmitVector(Binary(32), abc, "");
    const auto addend = EmitVector(Binary(33), abc, "");
    CHECK(swap.value.find("dvF(c)") < swap.value.find("dvF(b)"));
    CHECK(addend.value.find("dvF(b)") < addend.value.find("dvF(c)"));
    CHECK(EmitVector(Binary(31), abc, "").value == addend.value);
    const auto plain = EmitVector(Binary(8), abc, "");
    const auto extended = EmitVector(Wide(264), abc, "");
    CHECK(!plain.value.empty() && plain.value == extended.value);
    const auto combined = EmitVector(Wide(264, 257, 258, 0, 6, 1, 2, 1, true), abc, "");
    CHECK(!combined.value.empty() && combined.value != plain.value && combined.mask.empty());
    CHECK(EmitVector(Unary(2), {"a", "b", "c"}, "m").value.empty());
    CHECK(EmitVector(Binary(0), {"a", "b", "c"}, "").value.empty());
    CHECK(EmitVector(Wide(321), {"a", "b", ""}, "m").value.empty());

    CHECK(!DecodeVector(Ins(0xbf810000u))); // Not a vector instruction.
    CHECK(!DecodeVector(Unary(3)));         // FP64 pair.
    CHECK(!DecodeVector(Unary(67, 2)));     // Relative scalar operand.
    CHECK(!DecodeVector(Binary(1, 8, 129)));
    CHECK(!DecodeVector(Binary(2, 257, 129)));
    CHECK(!DecodeVector(Wide(256, 257, 258, 5)));  // Unaligned mask.
    CHECK(!DecodeVector(Wide(1, 257, 258, 0, 255)));
    CHECK(DecodeVector(Wide(339)) && DecodeVector(Wide(339))->count == 3);
    CHECK(EmitVector(Wide(339), abc, "").value == "min(min(a,b),c)");
    // V_SUBREV_I32: VOP2 only, src1 - src0 with the unsigned borrow in VCC.
    const auto subrev = DecodeVector(Binary(39));
    CHECK(subrev && subrev->mask_dst == 106 && subrev->mask_src == 0xffff && subrev->count == 2);
    const auto reversed = EmitVector(Binary(39), abc, "");
    CHECK(reversed.value == "(b-a)" && reversed.mask == "(b<a)");
    CHECK(!DecodeVector(Wide(295)));
    CHECK(!DecodeVector(Wide(339, 257, 258, 259, 4, 1)));
    CHECK(!DecodeVector(Wide(339, 257, 258, 259, 4, 0, 1)));
    CHECK(DecodeVector(Wide(344)) && DecodeVector(Wide(344))->count == 3);
    CHECK(!DecodeVector(Wide(344, 257, 258, 259, 4, 1)));
    CHECK(!DecodeVector(Wide(344, 257, 258, 259, 4, 0, 4)));
    CHECK(!DecodeVector(Wide(344, 257, 258, 259, 4, 0, 0, 1, true)));
    CHECK(!DecodeVector(Wide(328, 257, 258, 259, 4, 1))); // ABS on BFE.
    CHECK(!DecodeVector(Wide(287, 257, 258, 0, 4, 0, 4))); // NEG on implicit dst.
    auto short_word = Binary(32);
    short_word.words = 1;
    CHECK(!DecodeVector(short_word));
}

// Optional stdin mode for a read-only corpus of length-prefixed programs.
// The only output is aggregate counts, elapsed time and failing opcode IDs.
int Cohort() {
    using Clock = std::chrono::steady_clock;
    std::array<unsigned, 7> forms{};
    std::array<std::array<unsigned, 512>, 4> miss{};
    std::array<std::array<unsigned, 512>, 4> found{};
    unsigned programs = 0, failed = 0, instructions = 0, bad = 0;
    std::uint64_t output = 0;
    std::chrono::nanoseconds elapsed{};
    const std::array<Text, 3> src{"v12", "v3", "v144"};
    U count;
    while (std::fread(&count, 4, 1, stdin)) {
        CHECK(count && count <= 65536);
        std::vector<U> code(count);
        CHECK(std::fread(code.data(), 4, count, stdin) == count);
        ++programs;
        bool ok = true;
        const auto start = Clock::now();
        for (U pc = 0; pc < count;) {
            const auto v = Decode(code, pc);
            CHECK(v);
            pc += v->words;
            if (v->format != Format::Vop1 && v->format != Format::Vop2 &&
                v->format != Format::Vop3 && v->format != Format::Vopc) continue;
            const auto fmt = unsigned(v->format) - unsigned(Format::Vop1);
            ++found[fmt][v->opcode];
            ++instructions;
            const auto op = DecodeVector(*v);
            if (!op) {
                ++miss[fmt][v->opcode];
                ++bad;
                ok = false;
                continue;
            }
            ++forms[unsigned(op->form)];
            const auto result = EmitVector(*v, src, "m");
            if (op->form != VectorForm::Normal) {
                CHECK(result.value.empty() && result.mask.empty());
                continue;
            }
            CHECK(result.value.empty() == (op->dst == 0xffff));
            CHECK(result.mask.empty() == (op->mask_dst == 0xffff));
            output += result.value.size() + result.mask.size();
        }
        elapsed += Clock::now() - start;
        if (!ok) ++failed;
    }
    unsigned distinct = 0;
    for (U fmt = 0; fmt < 4; ++fmt) {
        for (U op = 0; op < 512; ++op) {
            if (found[fmt][op]) ++distinct;
            if (miss[fmt][op]) std::printf("missing fmt=%u op=%u n=%u\n", fmt, op, miss[fmt][op]);
        }
    }
    std::printf("programs=%u failed=%u vectors=%u distinct=%u missing=%u expr_bytes=%llu time_ms=%.2f\n",
                programs, failed, instructions, distinct, bad, static_cast<unsigned long long>(output),
                static_cast<double>(elapsed.count()) / 1e6);
    for (U i = 0; i < forms.size(); ++i) std::printf("form %u=%u\n", i, forms[i]);
    return int(!programs || failed);
}

// Emit synthetic expressions into a second C++ harness. Pipe this output
// through the host compiler to check the expressions themselves. The shim
// covers the small scalar subset used here, without a Metal device.
void EmitHostCheck() {
    std::fputs(R"CPP(
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
using namespace std;
using uint = uint32_t;
using ushort = uint16_t;
using half = _Float16;
template <class T, class V> T as_type(V v) { return bit_cast<T>(v); }
struct float4 { float x,y,z,w; };
uint popcount(uint x) { return uint(std::popcount(x)); }
uint clz(uint x) { return uint(std::countl_zero(x)); }
uint ctz(uint x) { return uint(std::countr_zero(x)); }
uint reverse_bits(uint x) { return __builtin_bitreverse32(x); }
float rsqrt(float x) { return 1.0f/sqrt(x); }
)CPP", stdout);
    std::fputs(VectorHelpers().c_str(), stdout);
    std::fputs(R"CPP(
struct Result { uint v; bool m; };
Result run(uint opcode,uint a,uint b=0,uint c=0,bool m=false){
    switch(opcode){
)CPP", stdout);
    const auto emit = [](unsigned n, const Instruction& ins) {
        const auto v = DecodeVector(ins);
        if (!v || v->form != VectorForm::Normal) return;
        const auto e = EmitVector(ins, {"a", "b", "c"}, "m");
        CHECK(e.value.empty() == (v->dst == 0xffff));
        CHECK(e.mask.empty() == (v->mask_dst == 0xffff));
        std::printf("case %u: return {%s,%s};\n", n,
                    e.value.empty() ? "0u" : e.value.c_str(),
                    e.mask.empty() ? "false" : e.mask.c_str());
    };
    for (U i = 0; i < 256; ++i) {
        if (i < 128 || (i & 15) < 8 || i == 136 || i == 152) emit(i, Cmp(i));
    }
    for (U i = 0; i <= 49; ++i) emit(256 + i, Binary(i));
    for (U i = 320; i <= 375; ++i) emit(i, Wide(i));
    for (U i = 0; i <= 70; ++i) {
        if (i != 9 && (i < 27 || i >= 32)) emit(384 + i, Unary(i));
    }
    emit(500, Wide(321, 257, 258, 259, 4, 3, 5, 1, true));
    emit(501, Wide(264, 257, 258, 0, 4, 0, 0, 2));
    emit(502, Wide(264, 257, 258, 0, 4, 0, 0, 3));
    emit(503, Wide(256, 257, 258, 6, 8, 0, 2));
    emit(504, Wide(385, 257, 0, 0, 8, 0, 1));
    emit(505, Wide(1, 257, 258, 0, 8, 1, 2));
    emit(506, Wide(299, 257, 258, 0, 8, 0, 0, 0, true));
    emit(507, Binary(15,242));
    emit(508, Binary(16,255));
    emit(509, Binary(16,128));
    emit(510, Wide(343,257,258,128));
    emit(511, Wide(343,242,258,128));
    emit(512, Wide(343,257,258,128,6,0,4));
    emit(513, Wide(343,243,258,128,6,0,1));
    emit(514, Wide(272,128,258,0,6,0,1));
    emit(515, Ins(15u << 25 | 2u << 9 | 255u, 1u));
    emit(516, Ins(16u << 25 | 2u << 9 | 255u, 0xffc00001u));
    std::fputs(R"CPP(
    default: std::abort();
    }
}
#define REQUIRE(expr) do { if(!(expr)) { std::fprintf(stderr,"Host fixture failed at %d\n",__LINE__);std::abort(); } }while(false)
uint pack(uint x){
    // Independent reference: round to half, then step toward zero if needed.
    const float f=bit_cast<float>(x);
    const half h=half(f);
    uint v=bit_cast<ushort>(h);
    if(fabs(float(h))>fabs(f)) --v;
    return v;
}
int main(){
    const auto bits=[](float v){return bit_cast<uint>(v);};
    const auto number=[](uint v){return bit_cast<float>(v);};
    const auto f=[&](uint op,float a,float b=0,float c=0){
        return number(run(op,bits(a),bits(b),bits(c)).v);
    };
    const auto cmp=[&](uint op,float a,float b){return run(op,bits(a),bits(b)).m;};
    REQUIRE(cmp(1,-2,1) && cmp(2,0,-0.0f) && cmp(3,3,3) && cmp(4,4,0));
    REQUIRE(!cmp(5,NAN,0) && !cmp(7,NAN,0) && cmp(8,NAN,0) && cmp(13,NAN,0));
    REQUIRE(cmp(14,NAN,0) && !cmp(14,0,1) && cmp(14,1,1));
    REQUIRE(run(129,0xffffffffu,1).m && !run(193,0xffffffffu,1).m);
    REQUIRE(run(149,0xffffffffu,0).m && run(210,5,5).m);
    constexpr uint classes[]={0x7f800001u,0x7fc00000u,0xff800000u,0xbf800000u,0x80000001u,
                              0x80000000u,0u,1u,0x3f800000u,0x7f800000u};
    for(uint i=0;i<10;++i)for(uint j=0;j<10;++j)
        REQUIRE(run(136,classes[i],1u<<j).m==(i==j));
    REQUIRE(run(256,4,5,0,true).v==5u && run(256,4,5).v==4u);
    REQUIRE(run(503,4,5,0,true).v==0x80000005u);
    REQUIRE(run(504,0x7f800001u).v==0xff800001u);
    REQUIRE(!cmp(505,-2,3) && cmp(505,-2,-3));
    REQUIRE(f(500,-0.25f,-2,-0.875f)==0.75f);
    REQUIRE(f(500,-0.25f,-2,-2)==1 && f(500,-0.25f,-2,2)==0);
    REQUIRE(f(501,0.25f,2)==2 && f(502,0.25f,2)==0.25f);
    REQUIRE(number(run(506,bits(0.25f),3).v)==1);
    REQUIRE(f(287,2,3,4)==10 && f(288,2,3,4)==11 && f(289,2,3,4)==10);
    REQUIRE(f(321,2,3,4)==10 && f(331,2,3,4)==10);
    const float up=number(0x3f800001u), down=number(0x3f7ffffeu);
    REQUIRE(f(321,up,down,-1)==0 && f(331,up,down,-1)==std::fma(up,down,-1.0f));
    REQUIRE(f(343,4,-2,3)==3 && f(343,NAN,4,3)==3);
    REQUIRE(f(337,4,-2,3)==-2 && f(340,4,-2,3)==4);
    REQUIRE(f(271,NAN,3)==3 && f(272,4,NAN)==4);
    REQUIRE(f(416,-2.25f)==0.75f && f(417,-2.25f)==-2.0f);
    REQUIRE(f(421,3)==8 && f(423,8)==3 && f(426,4)==0.25f && f(430,4)==0.5f);
    REQUIRE(f(435,9)==3 && f(437,0.25f)==1 && f(438,0.5f)==-1);
    REQUIRE(f(437,256.5f)==0 && f(438,-257.5f)==1);
    REQUIRE(number(run(398,0x19u).v)==-0.4375f && number(run(398,4u).v)==0.25f);
    REQUIRE(number(run(389,0xffffffffu).v)==-1 && number(run(390,3u).v)==3);
    REQUIRE(run(392,bits(-2.75f)).v==0xfffffffeu && run(392,bits(NAN)).v==0u);
    REQUIRE(run(392,bits(INFINITY)).v==0x7fffffffu && run(392,bits(-INFINITY)).v==0x80000000u);
    REQUIRE(run(391,bits(-2.75f)).v==0u && run(391,bits(NAN)).v==0u);
    REQUIRE(run(391,bits(2.75f)).v==2u && run(391,bits(INFINITY)).v==0xffffffffu);
    for(uint i=0;i<4;i++) REQUIRE(number(run(401+i,0x44332211u).v)==float(17*(i+1)));
    constexpr float cube[][7]={
        { 4, 1, 2,0,-2,-1, 8},{-4, 1, 2,1, 2,-1,-8},
        { 1, 4, 2,2, 1, 2, 8},{ 1,-4, 2,3, 1,-2,-8},
        { 1, 2, 4,4, 1,-2, 8},{ 1, 2,-4,5,-1,-2,-8},
        { 4,-4, 1,3, 4,-1,-8},{ 4, 4,-4,5,-4,-4,-8}};
    for(auto& d:cube)for(uint j=0;j<4;++j) REQUIRE(f(324+j,d[0],d[1],d[2])==d[3+j]);
    REQUIRE(run(303,0x7f800000u,0xff800000u).v==0xfc007c00u);
    REQUIRE(run(303,0x7f7fffffu,0xff7fffffu).v==0xfbff7bffu);
    REQUIRE(run(303,0x7fc00000u,0xffc00000u).v==0xfe007e00u);
    REQUIRE(run(303,0x33800000u,0x80000000u).v==0x80000001u);
    REQUIRE(run(350,bits(2.5f),4,0xaabbccddu).v==0xaabbcc02u);
    REQUIRE(run(350,bits(3.5f),1,0xaabbccddu).v==0xaabb04ddu);
    REQUIRE(run(350,bits(INFINITY),2,0xaabbccddu).v==0xaaffccddu);
    REQUIRE(run(350,bits(NAN),3,0xaabbccddu).v==0x00bbccddu);
    REQUIRE(run(350,bits(-1.f),3,0xaabbccddu).v==0x00bbccddu);
    REQUIRE(run(362,0xffffffffu,0xffffffffu).v==0xfffffffeu);
    REQUIRE(run(441,0).v==0xffffffffu && run(441,32).v==26u);
    REQUIRE(run(342,1,0x80000000u,0x7fffffffu).v==0x80000000u);
    REQUIRE(run(304,4,0x10000u).v==0xffff0004u && run(304,0x10003u,2).v==0x0002ffffu);
    REQUIRE(run(294,3,7).v==0xfffffffcu && run(294,3,7).m && !run(294,7,3).m);
    REQUIRE(run(442,0).v==0xffffffffu && run(442,32).v==5u);
    for(uint i=0;i<65536u;++i){
        const auto h=bit_cast<half>(ushort(i));
        if(!isnan(float(h))){
            REQUIRE(run(394,bits(float(h))).v==i);
            REQUIRE(run(395,i).v==bits(float(h)));
            REQUIRE((run(303,bits(float(h))).v&65535u)==i);
        }
    }
    // Independent Sea Islands non-IEEE numeric selector oracle. Select
    // whole original words so signed-zero and NaN payload ties are visible.
    const auto low=[&](uint a,uint b) {
        return isnan(number(a))?b:isnan(number(b))?a:number(a)<number(b)?a:b;
    };
    const auto high=[&](uint a,uint b) {
        return isnan(number(a))?b:isnan(number(b))?a:number(a)>=number(b)?a:b;
    };
    const auto mid=[&](uint a,uint b,uint c) {
        const float x=number(a),y=number(b),z=number(c);
        if(isnan(x)||isnan(y)||isnan(z))return low(low(a,b),c);
        if(x>=y&&x>=z)return high(b,c);
        if(y>=z)return high(a,c);
        return high(a,b);
    };
    const auto verify=[&](uint a,uint b,uint c) {
        constexpr uint one=0x3f800000u,neg=0x80000000u;
        REQUIRE(run(271,a,b).v==low(a,b));
        REQUIRE(run(272,a,b).v==high(a,b));
        REQUIRE(run(337,a,b,c).v==low(low(a,b),c));
        REQUIRE(run(340,a,b,c).v==high(high(a,b),c));
        REQUIRE(run(343,a,b,c).v==mid(a,b,c));
        int32_t signed_values[]{bit_cast<int32_t>(a), bit_cast<int32_t>(b), bit_cast<int32_t>(c)};
        sort(signed_values, signed_values + 3);
        REQUIRE(run(344,a,b,c).v==bit_cast<uint>(signed_values[1]));
        REQUIRE(run(507,one,b).v==low(one,b));
        REQUIRE(run(508,one,b).v==high(one,b));
        REQUIRE(run(509,0,b).v==high(0,b));
        REQUIRE(run(510,a,b,0).v==mid(a,b,0));
        REQUIRE(run(511,one,b,0).v==mid(one,b,0));
        REQUIRE(run(512,a,b,0).v==mid(a,b,neg));
        REQUIRE(run(513,one|neg,b,0).v==mid(one,b,0));
        REQUIRE(run(514,0,b).v==high(neg,b));
        REQUIRE(run(515,1,b).v==low(1,b));
        REQUIRE(run(516,0xffc00001u,b).v==high(0xffc00001u,b));
    };
    constexpr uint edge[]={0u,0x80000000u,1u,0x80000001u,0x007fffffu,0x807fffffu,
        0x00800000u,0x80800000u,0x3f800000u,0xbf800000u,0x7f800000u,0xff800000u,
        0x7f800001u,0xff800001u,0x7fc12345u,0xffc12345u,0x7fffffffu,0xffffffffu};
    for(auto a:edge)for(auto b:edge)for(auto c:edge)verify(a,b,c);
    uint state=0xdeadbeefu;
    auto randomWord=[&](){state=1664525u*state+1013904223u;return state;};
    for(uint i=0;i<100000u;++i) {
        const uint a=randomWord(),b=randomWord(),c=randomWord();
        verify(a,b,c);
        if(!isnan(number(a))&&!isnan(number(b)))
            REQUIRE(run(303,a,b).v==(pack(a)|(pack(b)<<16)));
        for(uint carry=0; carry<2; ++carry){
            const auto v=run(carry?296:293,a,b,0,carry!=0);
            const auto sum=uint64_t(a)+b+carry;
            REQUIRE(v.v==uint(sum) && v.m==bool(sum>>32u));
        }
        REQUIRE(run(267,a,b).v==uint(uint64_t(a&0xffffffu)*(b&0xffffffu)));
        REQUIRE(run(361,a,b).v==a*b);
        REQUIRE(run(362,a,b).v==uint((uint64_t(a)*b)>>32u));
        REQUIRE(run(363,a,b).v==a*b);
        REQUIRE(run(323,a,b,c).v==(a&0xffffffu)*(b&0xffffffu)+c);
        REQUIRE(run(278,a,b).v==(b>>(a%32u)) && run(282,a,b).v==(b<<(a%32u)));
        REQUIRE(run(290,a,b).v==uint(std::popcount(a))+b);
        REQUIRE(run(330,a,b,c).v==(c^((b^c)&a)));
        REQUIRE(run(349,a,b,c).v==(a>=b?a-b:b-a)+c);
        uint o=b%32u,w=c%32u,k=std::min(w,32u-o);
        uint ext=(a>>o)&((1u<<k)-1u);
        REQUIRE(run(328,a,b,c).v==ext);
        if(k&&(ext>>(k-1u)))ext|=~0u<<k;
        REQUIRE(run(329,a,b,c).v==ext);
    }
    std::puts("Host expression checks passed");
}
)CPP", stdout);
}
} // namespace

int main(int argc, char** argv) {
    CheckEncoding();
    if (argc == 2 && std::string_view(argv[1]) == "--cohort") return Cohort();
    if (argc == 2 && std::string_view(argv[1]) == "--fixture") EmitHostCheck();
    return 0;
}
