// Synthetic IR validation. No application or game inputs.
#include <armgt/direct/air_io.hpp>
#include <armgt/direct/air.hpp>
#include <cstdio>
#include <cstdlib>
#include <string>
namespace {
using namespace armgt::direct;
using namespace armgt::direct::air;
using U=std::uint32_t;
using S=std::string;
#define CHECK(x) do{ if(!(x)){std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);std::abort();} }while(0)

struct Fixture {
    IoState s{};
    std::vector<Instruction> code;
    U pc{};
    void Vin(U op,U dst,U a,U channel,U src) {
        const U x=(50u<<26)|(dst<<18)|(op<<16)|(a<<10)|(channel<<8)|src;
        code.push_back({Format::Vintrp,static_cast<std::uint16_t>(op),pc++,x,0,1});
    }
    void Exp(U t,U a,U b,U c,U d,bool done) {
        const U x=(62u<<26)|(t<<4)|15|(done?0x1800u:0u);
        code.push_back({Format::Exp,0,pc,x,a|(b<<8)|(c<<16)|(d<<24),2});
        pc+=2;
    }
    explicit Fixture(bool plane) {
        s.input_ena=s.input_addr=plane?0xb03u:0x5f03u;
        s.num_interp=2;
        s.input_cntl[0]=plane?0:0x400;
        s.input_cntl[1]=1;
        s.varyings[0]={static_cast<std::uint8_t>(plane?0:7),15};
        s.varyings[1]={static_cast<std::uint8_t>(plane?1:8),15};
        s.barycentrics=true;
        s.experimental_gradients=plane;
        s.spi_color_format=plane?0x9999u:9;
        s.target_mask=s.shader_mask=plane?0xffffu:15;
        for(unsigned i=0;i<(plane?4u:1u);++i)s.targets[i]=IoTarget::Float;
        if(!plane) {
            Vin(2,12,0,2,2);Vin(0,13,1,1,0);Vin(1,13,1,1,1);
            Exp(0,12,13,4,8,true);
            return;
        }
        for(U c=0;c<2;++c) {
            const U base=8+4*c;
            Vin(2,base,0,c,2);Vin(2,base+1,0,c,0);Vin(2,base+2,0,c,1);
            Vin(0,base+3,0,c,0);Vin(1,base+3,0,c,1);
            Vin(0,16+c,1,c,0);Vin(1,16+c,1,c,1);
        }
        Exp(0,8,9,10,11,false);
        Exp(1,12,13,14,15,false);
        Exp(2,2,3,6,7,false);
        Exp(3,16,17,0,1,true);
    }
};

void MixedBarycentricModes() {
    Fixture f(false);
    f.code.clear();
    f.pc=0;
    f.s.input_ena=f.s.input_addr=0x122;
    f.s.input_cntl[0]=0;
    f.Vin(0,12,0,0,0);
    f.Vin(1,12,0,0,1);
    f.Vin(0,13,1,2,2);
    f.Vin(1,13,1,2,3);
    f.Exp(0,12,13,4,12,true);
    const auto p=PlanIo(f.s,f.code);
    Builder b;
    auto io=BuildIO(b,f.s,f.code,p);
    CHECK(io && p.input_vgprs==5 && io->arguments.size()==4);
    CHECK(io->arguments[0].metadata.find("air.perspective")!=S::npos);
    CHECK(io->arguments[1].metadata.find("air.no_perspective")!=S::npos);
    CHECK(io->arguments[2].metadata.find("air.barycentric_coord")!=S::npos);
    CHECK(!io->initial[0].empty() && !io->initial[1].empty());
    CHECK(io->initial[2].empty() && io->initial[3].empty() && !io->initial[4].empty());
    auto linear_plan=PlanIo(f.s,f.code,0x20);
    CHECK(linear_plan && linear_plan.raw_barycentric_mask==0x20);
    Builder affine;
    const auto linear_io=BuildIO(affine,f.s,f.code,linear_plan);
    CHECK(linear_io && linear_io->initial[0].empty() && !linear_io->initial[2].empty());
    CHECK(!linear_io->initial[4].empty());
    CHECK(!PlanIo(f.s,f.code,0x22));
    CHECK(!PlanIo(f.s,f.code,1)); // pair not enabled
    linear_plan.raw_barycentric_mask=0x22;
    CHECK(!BuildIO(affine,f.s,f.code,linear_plan));

    // Only the live raw inputs need a coordinate argument. Reads of the
    // interpolated values and of the following position are always valid.
    FragmentState state{.io=f.s};
    std::vector<U> words{f.code[0].lo,f.code[1].lo,f.code[2].lo,f.code[3].lo,
                         f.code[4].lo,f.code[4].hi,0xbf810000u};
    auto accepts=[&] {
        const auto msl=CompileFragment(words,state);
        const auto air=Build(words,state);
        CHECK(msl && !msl.approximate);
        CHECK(air && !air.entries[0].approximate);
        return air.ir;
    };
    auto rejects=[&] {
        const auto msl=CompileFragment(words,state);
        const auto air=Build(words,state);
        CHECK(!msl && msl.failure==Failure::Interface && msl.reason=="live raw barycentric input");
        CHECK(!air && air.entries[0].failure==Failure::Interface);
    };
    const auto mixed=accepts();
    CHECK(mixed.find("air.perspective")!=S::npos && mixed.find("air.no_perspective")!=S::npos);
    words[5]&=0x00ffffffu; // export raw perspective I
    accepts();
    state.io.assembly=TriangleAssembly::Strip;
    rejects();
    // The backedge cannot make perspective I live if every lane replaces
    // v0 after the loop. A branch bypassing that write still needs raw I.
    {
        const auto original=words;
        words.insert(words.begin()+4,{0xbe940382u,0x81148114u,0xbf85fffeu,0x7e00030cu});
        CHECK(accepts().find("air.barycentric_coord")==S::npos);
        words.insert(words.begin()+7,0xbf880001u);
        rejects();
        words=original;
    }
    words[5]=f.code[4].hi;
    CHECK(accepts().find("air.barycentric_coord")==S::npos);
    state.io.assembly=TriangleAssembly::Fan;
    CHECK(accepts().find("air.barycentric_coord")==S::npos);
    words[5]&=0x00ffffffu;
    rejects();
    state.io.assembly=TriangleAssembly::List;

    for (U reg : {2u,3u}) {
        words[5]=(f.code[4].hi&0x00ffffffu)|(reg<<24);
        const auto linear=accepts();
        CHECK(linear.find(R"(air.barycentric_coord", !"air.center", !"air.no_perspective)")!=S::npos);
        const auto msl=CompileFragment(words,state);
        CHECK(msl.msl.find("bc [[barycentric_coord, center_no_perspective]]")!=S::npos);
        CHECK(msl.msl.find("v2 = as_type<uint>(direct_bc.y);")!=S::npos);
        CHECK(msl.msl.find("v0 = as_type<uint>(direct_bc.y);")==S::npos);
        // Require both raw modes in the same program. Neither can use
        // the other's coordinates, including across a conditional write.
        words[5]&=0xff00ffffu;
        rejects();
        const U mov=(63u<<25)|(reg<<17)|(1u<<9)|268u; // overwrite with v12
        words.insert(words.begin()+4,mov);
        accepts();
        words.insert(words.begin()+4,0xbf880001u); // branch can skip overwrite
        rejects();
        words.erase(words.begin()+4,words.begin()+6);
    }
}

void PredicatedBarycentricReuse() {
    FragmentState state{};
    state.user_sgprs=2;
    auto& io=state.io;
    io.input_ena=io.input_addr=0x22;
    io.assembly=TriangleAssembly::Fan;
    io.barycentrics=true;
    io.spi_color_format=9;
    io.target_mask=io.shader_mask=15;
    io.targets[0]=IoTarget::Float;
    constexpr U end=0xbf810000u, clear=0xbefe0480u, restored=0xbefe0402u;
    constexpr U cmp=0xbf060100u, skip=0xbf840001u, kill=0xbf840000u;
    constexpr U update=0x80000000u|(21u<<23)|(2u<<16)|126u; // s[2:3] = exec & ~s[0:1]
    constexpr U next=0x80000000u|(21u<<23)|(2u<<16)|2u;
    constexpr U whole=0xbefe0a02u, clobber_low=0xbe820380u, clobber_high=0xbe830380u;
    const auto check=[&](std::vector<U> prefix,Failure expected,bool votes=false) {
        prefix.insert(prefix.end(),{0x7e000280u,0xf800180fu,0u,end}); // overwrite v0, export it
        const auto target=prefix.size();
        for (U i=0;i<target;++i) if (prefix[i]==kill) prefix[i]|=U(target-i-1);
        prefix.insert(prefix.end(),{clear,0xf8001800u,0u,end});
        const auto msl=CompileFragment(prefix,state);
        const auto air=Build(prefix,state);
        CHECK(msl.failure==expected && air.entries[0].failure==expected);
        if (expected!=Failure::None) {
            CHECK(!msl && !air);
            return;
        }
        CHECK(msl && air && msl.may_discard && air.entries[0].may_discard);
        CHECK(air.ir.find("air.barycentric_coord")==S::npos);
        if (votes) {
            const auto first=air.ir.find("call i1 @air.quad_any");
            CHECK(first!=S::npos && air.ir.find("call i1 @air.quad_any",first+1)!=S::npos);
        }
    };
    constexpr U save = 0xbe822400u; // S_AND_SAVEEXEC_B64 s[2:3], s[0:1]
    check({update,kill,save,restored},Failure::None);
    check({update,kill,clear,save,restored},Failure::Interface);
    check({update,kill,save,clobber_high,restored},Failure::Interface);
    check({update,kill,save},Failure::Interface); // masked EXEC itself is unknown
    check({update,kill,restored},Failure::None);
    check({update,kill,cmp,skip,0xbf800000u,restored},Failure::None);
    check({update,kill,clobber_low,restored},Failure::Interface);
    check({update,kill,cmp,skip,clobber_high,restored},Failure::Interface);
    check({cmp,skip,update,kill,restored},Failure::Interface); // another predecessor for SCC0
    check({update,cmp,kill,restored},Failure::Interface);
    check({update,kill,restored,clear},Failure::Interface);
    // A then-arm jumps over the vote producer straight to SCC0.
    check({cmp,0xbf840002u,0xbf800000u,0xbf820001u,update,kill,whole},Failure::Scalar);
    check({update,kill,whole,next,kill,whole},Failure::None,true);
    constexpr U set_m0 = 0xbefc0380u, move_scc = 0xbefc03fdu;
    check({update,set_m0,kill,whole,next,kill,whole},Failure::None,true);
    check({update,set_m0,kill,whole,next,set_m0,kill,whole},Failure::None,true);
    check({update,clobber_high,kill,whole,next,kill,whole},Failure::Scalar);
    check({update,move_scc,kill,whole,next,kill,whole},Failure::Scalar);
    check({cmp,skip,update,set_m0,kill,whole,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,cmp,next,kill,whole,next,kill,whole},Failure::None,true);
    // A scalar fetch may separate the common exit branch from its WQM.
    // The following material temporarily selects a subset of lanes.
    constexpr U fetch=0xc0020100u, save4=0xbe842400u, restore4=0xbefe0404u;
    constexpr U skip_empty=0xbf880001u, nop=0xbf800000u;
    check({update,kill,fetch,whole,next,kill,whole},Failure::None,true);
    // The first alpha test keeps whole-quad EXEC and only refines coverage.
    constexpr U save_pixels=0xbe82047eu, enter=0xbefe0a7eu;
    check({save_pixels,enter,next,kill,nop,next,kill,fetch,whole},Failure::None,true);
    check({save_pixels,enter,next,kill,save4,skip_empty,nop,restore4,next,kill,whole},Failure::None,true);
    check({save_pixels,next,kill,nop,next,kill,whole},Failure::Scalar);
    check({save_pixels,enter,next,kill,clobber_high,next,kill,whole},Failure::Scalar);
    check({save_pixels,enter,next,kill,restored,next,kill,whole},Failure::Scalar);
    check({save_pixels,enter,cmp,skip,next,kill,nop,next,kill,whole},Failure::Scalar);
    check({save_pixels,enter,next,kill,skip,nop,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,save4,skip_empty,nop,restore4,next,kill,whole},Failure::None,true);
    check({update,kill,whole,save4,skip_empty,nop,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,save4,skip_empty,clobber_low,restore4,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,save4,skip_empty,restore4,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,clobber_low,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,clobber_high,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,restored,next,kill,whole},Failure::Scalar);
    check({update,kill,whole,restored},Failure::Interface); // quad vote does not prove this lane survives
    check({update,kill,whole,update,kill,whole},Failure::Scalar); // different mask input
    check({update,kill,restored,next,kill,whole},Failure::Scalar); // divergent outer branch
}

void MaskedInterpolation() {
    FragmentState state{};
    state.user_sgprs=2;
    auto& io=state.io;
    io.input_ena=io.input_addr=2;
    io.barycentrics=true;
    io.assembly=TriangleAssembly::Fan;
    io.num_interp=1;
    io.varyings[0]={0,3};
    io.spi_color_format=9;
    io.target_mask=io.shader_mask=15;
    io.targets[0]=IoTarget::Float;
    const auto vin=[](U phase,U dst,U channel) {
        return (50u<<26)|(dst<<18)|(phase<<16)|(channel<<8)|phase;
    };
    // Adjust the Y value in v3 under VCC while X is incomplete in v2.
    // After EXEC is restored v0 can be reused for export.
    constexpr U predicate=0xbeea0400u, save=0xbe82246au, restore=0xbefe0402u;
    constexpr U sub=(4u<<25)|(3u<<17)|(3u<<9)|242u;
    std::array words{predicate,vin(0,3,1),vin(1,3,1),vin(0,2,0),save,sub,restore,
                     vin(1,2,0),0x7e000302u,0xf800180fu,0x00020300u,0xbf810000u};
    const auto msl=CompileFragment(words,state);
    const auto air=Build(words,state);
    CHECK(msl && air && air.ir.find("air.barycentric_coord")==S::npos);
    words[6]=0xbefe0404u;
    CHECK(!CompileFragment(words,state) && !Build(words,state));
}

void MaterialQuadMask() {
    FragmentState s{};
    s.user_sgprs=2;
    s.io.input_ena=s.io.input_addr=0x300u;
    s.io.spi_color_format=9;
    s.io.target_mask=s.io.shader_mask=15;
    s.io.targets[0]=IoTarget::Float;
    constexpr U whole=0xbefe0a7eu, cmp=0x7c0800f2u, save=0xbe82246au;
    constexpr U put=0xbeea047eu, get=0xbefe046au, outer=0xbefe0402u, copy=0x7e020300u;
    constexpr U wait=0xbf8c007fu, load=0xc0020100u; // S_LOAD_DWORD s4, s[0:1], 0
    const auto check=[&](std::vector<U> v, bool expected) {
        v.insert(v.end(),{0xf800180fu,0x01000100u,0xbf810000u});
        const auto msl=CompileFragment(v,s);
        const auto air=Build(v,s);
        CHECK(bool(msl)==expected && bool(air)==expected);
        if (!expected) return;
        CHECK(msl.msl.find("if(quad_any(")!=S::npos);
        CHECK(air.ir.find("call i1 @air.quad_any")!=S::npos);
    };
    check({whole,cmp,save,0xbf880005u,put,whole,copy,get,copy,outer},true);
    check({whole,cmp,save,0xbf880007u,load,put,whole,wait,copy,get,copy,outer},true);
    check({whole,cmp,save,0xbf880007u,load,put,whole,0xbf8c017fu,copy,get,copy,outer},false);
    check({cmp,save,0xbf880005u,put,whole,copy,get,copy,outer},false);
    check({whole,0xbefe0400u,cmp,save,0xbf880005u,put,whole,copy,get,copy,outer},false);
    check({whole,cmp,save,0xbf880005u,put,whole,copy,get,copy,0xbefe0404u},false);
    check({whole,cmp,save,0xbf880005u,put,whole,copy,get,0xbe820380u,outer},false);
    check({whole,cmp,save,0xbf880005u,put,whole,0xbe830380u,get,copy,outer},false);
    check({whole,cmp,save,0xbf880005u,put,whole,cmp,get,copy,outer},false);
    check({whole,cmp,save,0xbf880005u,put,whole,copy,copy,copy,outer},false);
    check({whole,cmp,save,0xbf880005u,put,whole,copy,get,0xbe840380u,outer,0x7e020204u},false);
    check({whole,cmp,0xbf860001u,save,0xbf880005u,put,whole,copy,get,copy,outer},false);
}


void Validation() {
    Fixture f(false);
    auto p=PlanIo(f.s,f.code);
    CHECK(p && !p.approximate);
    Builder b;
    auto io=BuildIO(b,f.s,f.code,p);
    CHECK(io && io->arguments.size()==6 && io->values.size()==f.code.size());
    CHECK(io->arguments[0].metadata==R"x(!"air.fragment_input", !"user(locn7)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"p7")x");
    CHECK(io->arguments[1].metadata.find("air.perspective")!=S::npos);
    CHECK(io->arguments[2].type=="<3 x float>" && io->arguments[2].metadata.find("air.barycentric_coord")!=S::npos);
    CHECK(io->arguments[3].type=="<4 x float>" && io->arguments[3].metadata.find("air.position")!=S::npos);
    CHECK(io->arguments[4].type=="i1" && io->arguments[4].metadata.find("air.front_facing")!=S::npos);
    CHECK(io->arguments[5].type=="i32" && io->arguments[5].metadata.find("air.sample_mask_in")!=S::npos);
    CHECK(io->arguments[0].name=="%p7" && io->arguments[1].name=="%p8");
    CHECK(!io->values[0].empty() && io->values[1].empty() && !io->values[2].empty());
    CHECK(io->initial[0]==io->initial[2] && io->initial[1]==io->initial[3]);
    CHECK(!io->initial[7].empty() && b.Body().find("fdiv float 1.000000e+00, ")!=S::npos);
    CHECK(io->initial[9]=="%direct_coverage" && io->initial[10].empty());
    CHECK(b.Body().find("-1082130432")!=S::npos);
    f.s.baryc=0x1100000u;
    Builder upper;
    CHECK(BuildIO(upper,f.s,f.code,PlanIo(f.s,f.code)));
    CHECK(upper.Body().find("@air.floor.f32")!=S::npos);
    CHECK(upper.Body().find("i32 1, i32 0")!=S::npos);
    f.s.input_cntl[0]=0x220;
    auto c=BuildIO(upper,f.s,f.code,PlanIo(f.s,f.code));
    CHECK(c && c->values[0]=="1065353216");
    f.s.input_cntl[0]=0x120;
    c=BuildIO(upper,f.s,f.code,PlanIo(f.s,f.code));
    CHECK(c && c->values[0]=="0");
    f.s.input_ena=f.s.input_addr=0x2020;
    f.s.ancillary=(3<<16)|2;
    Builder linear;
    c=BuildIO(linear,f.s,f.code,PlanIo(f.s,f.code));
    CHECK(c && c->initial[2]=="196610");
    CHECK(c->arguments[0].metadata.find("air.no_perspective")!=S::npos);
    Builder empty;
    p.steps[0].dst=6;
    CHECK(!BuildIO(empty,Fixture(false).s,f.code,p));
    CHECK(empty.Body().empty() && empty.Declarations().empty());

    Fixture g(true);
    p=PlanIo(g.s,g.code);
    CHECK(p && p.approximate);
    Builder planes;
    io=BuildIO(planes,g.s,g.code,p);
    CHECK(io && io->arguments.size()==4 && io->values.size()==18);
    CHECK(planes.Declarations().find("declare float @air.dfdx.f32(float)")!=S::npos);
    CHECK(planes.Body().find("br i1")==S::npos);
    CHECK(planes.Body().find("@air.rint.f32")==S::npos);
    CHECK(io->arguments[0].metadata.find("air.no_perspective")!=S::npos);
    CHECK(io->arguments[1].metadata.find("air.perspective")!=S::npos);
    CHECK(io->arguments[2].metadata.find("air.no_perspective")!=S::npos);
    Builder rounding;
    g.s.experimental_integer_rounding=true;
    g.s.varyings[0].integer_mask=1;
    CHECK(BuildIO(rounding,g.s,g.code,PlanIo(g.s,g.code)));
    CHECK(rounding.Declarations().find("declare float @air.rint.f32(float)")!=S::npos);
    CHECK(rounding.Body().find("@air.rint.f32")!=S::npos);
    g.s.experimental_integer_rounding=false;
    CHECK(!io->values[0].empty() && !io->values[3].empty() && !io->values[4].empty());
    g.s.experimental_gradients=false;
    CHECK(!BuildIO(empty,g.s,g.code,p));
    g.s.per_vertex=true;
    CHECK(!BuildIO(empty,g.s,g.code,PlanIo(g.s,g.code)));
    g.s.per_vertex=false;g.s.experimental_gradients=true;
    // Make a pair's input depend on a freshly written register.
    g.code[3].lo=(g.code[3].lo&~255u)|8u;
    CHECK(!BuildIO(empty,g.s,g.code,PlanIo(g.s,g.code)));
    CHECK(empty.Body().empty() && empty.Declarations().empty());
    g=Fixture(true);
    g.code[4].lo^=1u<<8; // mismatched channel in manual P2
    CHECK(!BuildIO(empty,g.s,g.code,PlanIo(g.s,g.code)));
    CHECK(empty.Body().empty());
}

} // namespace
int main(){
    Validation();
    MaterialQuadMask();
    MixedBarycentricModes();
    MaskedInterpolation();
    PredicatedBarycentricReuse();
    std::puts("armGT Direct AIR linkage, input metadata and interpolation checks passed");
}
