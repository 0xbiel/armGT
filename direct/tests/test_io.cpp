#include <armgt/direct/io.hpp>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string_view>
using namespace armgt::direct;
using U=std::uint32_t;
using Seq=std::vector<Instruction>;
static unsigned checks=0;
#define CHECK(x) do { ++checks; if(!(x)) {std::fprintf(stderr,"failed at %d: %s\n",__LINE__,#x);std::abort();} } while (0)
static IoState basic() {
    IoState s{};
    s.input_ena=s.input_addr=0xb03;
    s.num_interp=1;
    s.input_cntl[0]=3;
    s.varyings[3]={7,15};
    s.barycentrics=true;
    s.spi_color_format=4;
    s.target_mask=s.shader_mask=15;
    s.targets[0]=IoTarget::Float;
    return s;
}
static Instruction vin(U op,U dst=10,U src=0,U channel=2,U attr=0) {
    return {Format::Vintrp,static_cast<std::uint16_t>(op),0,
        (50u<<26)|(dst<<18)|(op<<16)|(attr<<10)|(channel<<8)|src,0,1};
}
static Instruction ExportTest(U target=0,U enabled=15,U flags=7) {
    return {Format::Exp,0,0,(62u<<26)|(flags<<10)|(target<<4)|enabled,0x0d0c0b0au,2};
}
static Instruction mov(U dst,U src) {
    return {Format::Vop1,1,0,(63u<<25)|(dst<<17)|(1<<9)|(256+src),0,1};
}
static IoPlan plan(const IoState& s,Seq ins) {
    U pc=0;
    for(auto& i:ins){i.pc=pc;pc+=i.words;}
    return PlanIo(s,ins);
}
static bool has(const std::string& s,std::string_view t){return s.find(t)!=std::string::npos;}
static void MaskedInterpolation() {
    const auto s = basic();
    const auto decode = [](U word) {
        const auto ins = Decode(std::array{word},0);
        CHECK(ins);
        return *ins;
    };
    const auto save = decode(0xbe82246au); // S_AND_SAVEEXEC_B64 s[2:3], VCC
    const auto sub = decode((4u<<25) | (12u<<17) | (12u<<9) | 242u);
    const auto restore = decode(0xbefe0402u); // S_MOV_B64 EXEC, s[2:3]
    const Seq seq{vin(0),save,sub,restore,vin(1,10,1),ExportTest()};
    const auto io = plan(s,seq);
    CHECK(io && io.steps[0].dst == IoNoRegister && io.steps[4].dst == 10);
    const auto changed = [&](unsigned index, Instruction instruction) {
        auto invalid = seq;
        invalid[index] = instruction;
        return plan(s,invalid);
    };
    CHECK(!changed(1,decode(0xbe822400u))); // another predicate
    CHECK(!changed(1,decode(0xbe83246au))); // odd pair
    CHECK(!changed(2,decode(sub.lo ^ (6u<<9)))); // reads the partial sum
    CHECK(!changed(2,decode(sub.lo ^ (6u<<17)))); // overwrites the partial sum
    CHECK(!changed(2,decode(sub.lo ^ (13u<<17)))); // overwrites the P2 coordinate
    CHECK(!changed(2,decode(0xbe830380u))); // clobbers a saved half
    CHECK(!changed(3,decode(0xbefe0404u))); // mismatched restore
    CHECK(!changed(3,decode(0xbefe0480u))); // EXEC cleared
    CHECK(!plan(s,{vin(0),save,sub,vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),sub,restore,vin(1,10,1),ExportTest()}));
    for (U offset=1; offset<=4; ++offset) {
        auto branch = seq;
        branch.insert(branch.begin(),decode(0xbf880000u | offset));
        CHECK(!plan(s,branch));
    }
}

static void DepthExports() {
    auto s=basic();
    s.z_export_format=1;
    s.depth_shader_control=0x2061;
    s.spi_color_format=0x44;
    s.target_mask=s.shader_mask=0x3f;
    s.targets[1]=IoTarget::Float;
    const auto end=*Decode(std::array{0xbf810000u},0);
    const auto clear=*Decode(std::array{0xbefe0480u},0);
    const Seq seq{ExportTest(8,1,4),ExportTest(1,3,1),ExportTest(0,15,3),end};
    const auto p=plan(s,seq);
    CHECK(p && p.output_mask==3 && !p.approximate);
    CHECK(has(p.declarations,"float z [[depth(less)]]"));
    CHECK(p.steps[0].reads==std::vector<std::uint16_t>{10});
    CHECK(p.steps[0].code=="result.z = as_type<float>(v10);\n");
    auto early=s;
    early.depth_shader_control=0x2011;
    const auto early_plan=plan(early,seq);
    CHECK(early_plan && early_plan.output_mask==3 && !early_plan.approximate);
    CHECK(has(early_plan.declarations,"float z [[depth(less)]]"));
    for (auto control : {0u,0x61u,0x2010u,0x2013u,0x2015u,0x2021u,0x2051u,
                         0x2060u,0x2063u,0x2065u,0x20e1u,0x2161u,0x3061u,0x4061u}) {
        auto bad=s;
        bad.depth_shader_control=control;
        CHECK(!plan(bad,seq));
    }
    for (U i=0;i<3;++i) {
        auto bad=seq;
        bad.erase(bad.begin()+i);
        CHECK(!plan(s,bad));
        bad=seq;
        bad.insert(bad.begin()+i,seq[i]);
        CHECK(!plan(s,bad));
        bad=seq;
        bad[i].lo^=1u<<12;
        CHECK(!plan(s,bad));
        bad=seq;
        bad.insert(bad.begin(),*Decode(std::array{0xbf840002u+2*i},0));
        CHECK(!plan(s,bad)); // branch bypasses one or more exports
    }
    for (auto bad_z : {ExportTest(8,0,4),ExportTest(8,3,4),ExportTest(8,1,5),ExportTest(8,1,6)}) {
        auto bad=seq;
        bad[0]=bad_z;
        CHECK(!plan(s,bad));
    }
    auto kill=seq;
    kill.insert(kill.end(),{clear,ExportTest(8,0,6),end});
    CHECK(!plan(s,kill));
    s.null_exports_killed=true;
    CHECK(plan(s,kill));
    early.null_exports_killed=true;
    CHECK(!plan(early,kill));
    kill.insert(kill.begin(),*Decode(std::array{0xbf840008u},0));
    CHECK(!plan(s,kill)); // direct branch to null MRTZ bypasses EXEC=0
    kill.erase(kill.begin());
    kill[4]=mov(1,2);
    CHECK(!plan(s,kill));

    auto depth=s;
    depth.depth_shader_control=0x4051;
    depth.target_mask=0;
    depth.shader_mask=15;
    depth.spi_color_format=4;
    depth.targets={};
    const Seq z{seq[0],seq[2],end};
    const auto only=plan(depth,z);
    CHECK(only && !only.output_mask && !only.approximate);
    CHECK(has(only.declarations,"float z [[depth(greater)]]"));
    CHECK(!has(only.declarations,"[[color("));
    CHECK(only.steps[1].reads.empty() && only.steps[1].code.empty());
    CHECK(!plan(depth,seq) && !plan(s,z));
    for (U k=0;k<7;++k) {
        auto bad=depth;
        switch(k) {
        case 0:bad.z_export_format=0;break;
        case 1:bad.depth_shader_control=0x2061;break;
        case 2:bad.depth_shader_control=0x4061;break;
        case 3:bad.targets[0]=IoTarget::Float;break;
        case 4:bad.target_mask=15;break;
        case 5:bad.shader_mask=0;break;
        case 6:bad.spi_color_format=9;break;
        }
        CHECK(!plan(bad,z));
    }
    CHECK(!plan(depth,{seq[0],end})); // missing packed color DONE
    CHECK(!plan(depth,{seq[2],end})); // missing MRTZ
    CHECK(!plan(depth,{seq[0],ExportTest(0,3,3),end}));
    CHECK(plan(depth,{seq[0],seq[2],end,clear,ExportTest(8,0,6),end}));

    depth.z_export_format=0;
    depth.depth_shader_control=0x10;
    const Seq opaque{ExportTest(),end};
    const Seq cutout{ExportTest(),end,clear,ExportTest(0,0),end};
    const auto raster=plan(depth,opaque);
    CHECK(raster && !raster.output_mask && !raster.approximate);
    CHECK(!has(raster.declarations,"DirectOutput"));
    CHECK(raster.steps[0].code.empty() && raster.steps[0].reads.empty());
    CHECK(!plan(depth,z) && !plan(depth,cutout));
    depth.depth_shader_control=0x50;
    CHECK(plan(depth,cutout));
    for (auto bad : {ExportTest(0,3),ExportTest(1),ExportTest(0,15,3),
                     ExportTest(0,15,6),ExportTest(8,1,4)})
        CHECK(!plan(depth,{bad,end}));
    for (auto bad : {ExportTest(0,0,6),ExportTest(1,0),ExportTest(8,0,6)})
        CHECK(!plan(depth,{opaque[0],end,clear,bad,end}));
    for (U k=0;k<9;++k) {
        auto bad=depth;
        switch(k) {
        case 0:bad.depth_shader_control=0;break;
        case 1:bad.depth_shader_control|=1;break;
        case 2:bad.depth_shader_control|=2;break;
        case 3:bad.depth_shader_control|=4;break;
        case 4:bad.depth_shader_control|=0x80;break;
        case 5:bad.targets[1]=IoTarget::Float;break;
        case 6:bad.shader_mask=0;break;
        case 7:bad.spi_color_format=9;break;
        case 8:bad.null_exports_killed=false;break;
        }
        CHECK(!plan(bad,cutout));
    }
}

int main(){
    DepthExports();
    MaskedInterpolation();
    const Seq seq={vin(0),vin(1,10,1),ExportTest()};
    auto s=basic();
    auto a=plan(s,seq);
    CHECK(a); CHECK(!a.approximate);
    CHECK(a.input_vgprs==7 && a.steps.size()==3 && a.output_mask==1);
    CHECK(has(a.declarations,"float4 p7 [[user(locn7), center_perspective]]"));
    CHECK(has(a.declarations,"float3 bc [[barycentric_coord, center_perspective]]"));
    CHECK(!has(a.parameters,"barycentric_coord"));
    CHECK(has(a.parameters,"[[stage_in]]") && has(a.parameters,"[[position]]"));
    CHECK(has(a.init,"v0 = as_type<uint>(direct_bc.y);"));
    CHECK(has(a.init,"v3 = as_type<uint>(direct_bc.z);"));
    CHECK(has(a.init,"v4 = as_type<uint>(direct_pos.x);"));
    CHECK(has(a.init,"v6 = as_type<uint>(1.0f / direct_pos.w);"));
    CHECK(a.steps[0].dst==IoNoRegister && a.steps[0].expr.empty());
    CHECK(a.steps[1].dst==10 && a.steps[1].expr=="as_type<uint>(direct_in.p7.z)");
    CHECK(a.steps[2].reads==std::vector<std::uint16_t>({10,11}));
    CHECK(has(a.steps[2].code,"result.c0.z = float(as_type<half2>(v11).x);"));
    CHECK(has(a.steps[2].code,"result.c0.w = float(as_type<half2>(v11).y);"));
    CHECK(plan(s,{vin(0),mov(16,18),vin(1,10,1),ExportTest()}));
    CHECK(plan(s,{vin(0,0),vin(1,0,1),ExportTest()})); // Last use of native v0
    CHECK(!plan(s,{vin(0),mov(16,10),vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),mov(10,18),vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),mov(1,18),vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),vin(1,10,1,3),ExportTest()}));
    CHECK(!plan(s,{vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),ExportTest()}));
    CHECK(!plan(s,{vin(0,10,1),vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),vin(1,10,0),ExportTest()}));
    CHECK(!plan(s,{vin(0,10,0,1,1),vin(1,10,1,1,1),ExportTest()}));
    CHECK(!plan(s,{vin(2,10,3),ExportTest()}));
    CHECK(!plan(s,{vin(3),ExportTest()}));
    CHECK(!plan(s,{{Format::Sopp,2,0,0xbf820001,0,1},vin(0),vin(1,10,1),ExportTest()}));
    CHECK(!plan(s,{vin(0),vin(1,10,1),{Format::Sopp,2,0,0xbf82fffd,0,1},ExportTest()}));
    CHECK(!plan(s,{vin(0),{Format::Mubuf,14,0,(56u<<26)|(14u<<18),7u<<8,2},vin(1,10,1),ExportTest()}));
    s.varyings[3].mask=3; CHECK(!plan(s,seq));
    s=basic();s.varyings[3].slot=32;CHECK(!plan(s,seq));
    s=basic();s.input_addr=2;CHECK(!plan(s,seq));
    s=basic();s.input_ena=s.input_addr=8;CHECK(!plan(s,seq));
    s=basic();s.barycentrics=false;CHECK(!plan(s,seq));
    s=basic();s.samples=2;CHECK(!plan(s,seq));
    s=basic();s.num_interp=33;CHECK(!plan(s,seq));
    s=basic();s.baryc=3u<<16;CHECK(!plan(s,seq));
    s=basic();s.z_export_format=1;CHECK(!plan(s,seq));
    s=basic();s.input_ena=s.input_addr=0x7f01;
    CHECK(!plan(s,seq));
    s.ancillary=2; s.baryc=0x1100000u;
    a=plan(s,seq);
    CHECK(a && has(a.init,"floor(direct_pos.x)") && has(a.init,"direct_pos.z"));
    CHECK(has(a.init,"v6 = (direct_front ? 1u : 0u);") && has(a.init,"v7 = 2u;"));
    CHECK(has(a.parameters,"[[front_facing]]") && has(a.parameters,"[[sample_mask]]"));
    s.baryc=0;CHECK(has(plan(s,seq).init,"direct_front ? 1.0f : -1.0f"));
    s=basic(); s.input_ena=s.input_addr=0x20;
    CHECK(has(plan(s,seq).declarations,"center_no_perspective"));
    s=basic();s.input_ena=s.input_addr=0x122;
    s.num_interp=2;
    s.input_cntl[1]=4;
    s.varyings[4]={8,15};
    const Seq mixed{vin(0),vin(1,10,1),vin(0,11,2,1,1),vin(1,11,3,1,1),ExportTest()};
    a=plan(s,mixed);
    CHECK(a && !a.approximate && a.input_vgprs==5);
    CHECK(has(a.declarations,"p7 [[user(locn7), center_perspective]]"));
    CHECK(has(a.declarations,"p8 [[user(locn8), center_no_perspective]]"));
    CHECK(has(a.init,"v0 = as_type<uint>(direct_bc.y);") && !has(a.init,"v2 ="));
    CHECK(has(a.init,"v4 = as_type<uint>(direct_pos.x);"));
    CHECK(a.steps[3].expr=="as_type<uint>(direct_in.p8.y)");
    CHECK(!plan(s,{vin(0),vin(1,10,3),ExportTest()})); // split interpolation modes
    CHECK(!plan(s,{vin(0),vin(1,10,1),vin(0,11,2),vin(1,11,3),ExportTest()}));
    s.experimental_gradients=true;CHECK(!plan(s,mixed));
    s.experimental_gradients=false;s.per_vertex=true;CHECK(!plan(s,mixed));
    s.per_vertex=false;s.assembly=TriangleAssembly::Strip;
    a=plan(s,mixed);
    CHECK(a && a.input_vgprs==5 && !has(a.declarations,"barycentric_coord"));
    CHECK(!has(a.init,"direct_bc") && has(a.init,"v4 = as_type<uint>(direct_pos.x);"));
    s.input_cntl[1]|=0x400u;
    CHECK(!plan(s,mixed));
    s=basic(); s.input_cntl[0]=0x403;
    a=plan(s,{vin(2,10,2),ExportTest()});
    CHECK(a && has(a.declarations,", flat") && has(a.steps[0].expr,"direct_in.p7.z"));
    s=basic();s.input_cntl[0]=0x20|(1<<8);
    a=plan(s,{vin(2,10,2,3),vin(2,11,2,2),ExportTest()});
    CHECK(a && !has(a.declarations,"locn"));
    CHECK(a.steps[0].expr=="as_type<uint>(1.0f)" && a.steps[1].expr=="as_type<uint>(0.0f)");
    s=basic();
    const Seq tri={vin(2,9,2),vin(2,10,0),vin(2,11,1),vin(0,12),vin(1,12,1),ExportTest()};
    CHECK(!plan(s,tri));
    s.experimental_gradients=true;
    a=plan(s,tri);
    CHECK(a && a.approximate && has(a.init,"dfdx(direct_in.p7)") && has(a.init,"dfdy(direct_pos.w)"));
    CHECK(has(a.declarations,"center_no_perspective") && !has(a.declarations,"vertex_value"));
    CHECK(a.init.find("dfdx")<a.init.find("v0 ="));
    CHECK(has(a.steps[1].expr,"direct_p10_7.z") && has(a.steps[2].expr,"direct_p20_7.z"));
    CHECK(a.steps[4].reads==std::vector<std::uint16_t>({1,12}));
    s.per_vertex=true; a=plan(s,tri);
    CHECK(a && !a.approximate && has(a.declarations,"vertex_value<float4> p7"));
    CHECK(has(a.steps[1].expr,"vertex_index::second") && has(a.steps[1].expr," - "));
    s.input_cntl[0]=0x423; a=plan(s,tri);
    CHECK(a && !has(a.steps[1].expr," - "));
    s=basic();
    CHECK(!plan(s,{ExportTest(0,1)}));
    CHECK(!plan(s,{ExportTest(0,3)}));
    CHECK(!plan(s,{ExportTest(0,15,1)}));
    CHECK(!plan(s,{ExportTest(0,15,5)}));
    CHECK(!plan(s,{ExportTest(0,15,3)}));
    CHECK(!plan(s,{ExportTest(0,15,6)}));
    CHECK(!plan(s,{ExportTest(8)}));
    CHECK(!plan(s,{ExportTest(),ExportTest()}));
    CHECK(!plan(s,{ExportTest(),ExportTest(0,0)}));
    s.null_exports_killed=true;
    CHECK(plan(s,{ExportTest(),ExportTest(1,0)}));
    CHECK(!plan(s,{ExportTest(),ExportTest(1,0,3)}));
    s=basic();s.target_mask=s.shader_mask=0xc;
    a=plan(s,{ExportTest(0,12)});
    CHECK(a && !has(a.steps[0].code,".x =") && has(a.steps[0].code,"v11"));
    CHECK(a.steps[0].reads==std::vector<std::uint16_t>({11}));
    s=basic();s.targets[1]=IoTarget::Float;s.target_mask=s.shader_mask=0x3f;s.spi_color_format=0x44;
    a=plan(s,{ExportTest(1,3,5),ExportTest(0,15,3)});
    CHECK(a && a.output_mask==3 && has(a.declarations,"[[color(1)]]"));
    CHECK(has(a.steps[0].code,"result.c1.y") && !has(a.steps[0].code,"result.c1.z"));
    s.targets[1]=IoTarget::Absent;
    a=plan(s,{ExportTest(1,3,5),ExportTest(0,15,3)});
    CHECK(a && a.output_mask==1 && a.steps[0].reads.empty() && a.steps[0].code.empty());
    s=basic();s.spi_color_format=9;
    a=plan(s,{ExportTest(0,15,6)});
    CHECK(a && has(a.steps[0].code,"as_type<float>(v13)"));
    s.spi_color_format=5;
    CHECK(has(plan(s,{ExportTest()}).steps[0].code,"/ 65535.0f"));
    s.spi_color_format=6;
    CHECK(has(plan(s,{ExportTest()}).steps[0].code,"/ 32767.0f"));
    s.spi_color_format=7;CHECK(!plan(s,{ExportTest()}));
    s.targets[0]=IoTarget::UInt;CHECK(has(plan(s,{ExportTest()}).steps[0].code,"uint(as_type<ushort2>"));
    s.spi_color_format=8;s.targets[0]=IoTarget::SInt;
    CHECK(has(plan(s,{ExportTest()}).steps[0].code,"int(as_type<short2>"));
    s.spi_color_format=1;s.target_mask=s.shader_mask=1;
    CHECK(plan(s,{ExportTest(0,1,6)}));
    s.shader_mask=0; CHECK(!plan(s,{ExportTest(0,1,6)}));
    std::printf("%u armGT Direct IO checks passed\n",checks);
}
