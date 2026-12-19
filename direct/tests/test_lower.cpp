#include "../src/lower.hpp"
#include <armgt/direct/air.hpp>

#include <cassert>
#include <cstdio>

using namespace armgt::direct;
using namespace armgt::direct::lower;

namespace {
constexpr U nop=0xbf800000u, end=0xbf810000u;
void ScalarSources() {
    assert(Source(128,0)=="0u");
    assert(Source(192,0)=="64u");
    assert(Source(193,0)=="0xffffffffu");
    assert(Source(208,0)=="0xfffffff0u");
    assert(Source(240,0)=="0x3f000000u");
    assert(Source(247,0)=="0xc0800000u");
    assert(Source(249,0).empty());
    assert(Source(255,0xdeadbeef)=="0xdeadbeefu");
    assert(Source(106,0)=="s106" && Source(511,0)=="v255");
    assert(Source(253,0)=="uint(scc)" && Name(scc)=="scc");
    Operation op;
    auto save = Decode(std::array{0xbeeA246au},0);
    assert(save && Scalar(*save,op) && op.writes.size()==5);
    assert(op.writes[0].dst==106 && op.writes[0].expr=="s126");
    assert(op.writes[1].dst==107 && op.writes[1].expr=="s127");
    assert(op.writes[2].dst==scc && op.writes[3].dst==126 && op.writes[4].dst==127);
}
void DynamicScalarOffset() {
    // S_BUFFER_LOAD_DWORDX4 is the only memory operation. Bounds must be
    // available without a MUBUF instruction. MUL must preserve CMPK's SCC.
    FragmentState state{};
    state.user_sgprs=7;
    state.sgprs=16;
    state.vgprs=4;
    state.io.targets[0]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=15;
    state.io.spi_color_format=9;
    constexpr U code[]{
        0x91050504u, // S_ASHR_I32 s5, s4, s5
        0xb384fffdu, // S_CMPK_LT_I32 s4, -3
        0x93050605u, // S_MUL_I32 s5, s5, s6
        0x85078005u, // S_CSELECT_B32 s7, s5, 0
        0xc2840007u, // S_BUFFER_LOAD_DWORDX4 s[8:11], s[0:3], s7
        0xbf8c0000u, 0x7e000208u, 0x7e020209u, 0x7e04020au, 0x7e06020bu,
        0xf800180fu, 0x03020100u, end};
    const auto m=CompileFragment(code,state);
    assert(m && m.uses_parameters && m.bindings.size()==1);
    assert(m.bindings[0].resource.dynamic && m.bindings[0].resource.min_bytes==16);
    for (bool deferred : {false,true}) {
        state.deferred_merges=deferred;
        const auto a=air::Build(code,state);
        assert(a && a.entries.size()==1 && !a.entries[0].approximate);
        assert(a.entries[0].uses_parameters && a.entries[0].bindings.size()==1);
        assert(a.ir.find("ashr i32")!=Text::npos && a.ir.find("mul i32")!=Text::npos);
        assert(a.ir.find("icmp slt i32")!=Text::npos && a.ir.find("icmp ule i32")!=Text::npos);
    }
}
void ExitMasks() {
    FragmentState state{};
    state.user_sgprs=2;
    state.sgprs=8;
    state.vgprs=4;
    state.io.targets[0]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=15;
    state.io.spi_color_format=9;
    const auto check=[&](std::vector<U> prefix,bool discard) {
        prefix.insert(prefix.end(),{0x7e000280u,0x7e020280u,0x7e040280u,0x7e060280u,
                                    0xf800180fu,0x03020100u,end});
        const auto m=CompileFragment(prefix,state);
        const auto a=air::Build(prefix,state);
        assert(m && a && a.entries.size()==1);
        assert(m.may_discard==discard && a.entries[0].may_discard==discard);
        assert((m.msl.find("discard_fragment()")!=Text::npos)==discard);
        assert((a.ir.find("@air.discard_fragment()")!=Text::npos)==discard);
    };
    constexpr U save=0xbe822400u, restore=0xbefe0402u, clear=0xbefe0480u;
    constexpr U copy=0xbe82047eu, low=0xbe820380u, high=0xbe830380u;
    constexpr U cmp=0xbf060100u, skip=0xbf840001u, back=0xbf85fffdu;
    check({save,restore},false);
    check({save,0xbf880001u,nop,restore},false);
    check({copy,clear,restore},false);
    check({clear,0xbefe04c1u},false); // signed -1 restores both halves
    check({save},true);
    check({save,low,restore},true);
    check({save,high,restore},true);
    check({copy,clear,cmp,skip,restore},true); // path bypasses restore
    check({save,cmp,skip,high,restore},true); // only one path clobbers the save
    check({save,cmp,restore,low,back},true);  // later iteration sees the clobber
    check({save,cmp,restore,nop,back},false);
    check({cmp,0xbf840004u,clear,0xf8001800u,0u,end},true); // explicit null export
}
void ScalarLaneSpills() {
    FragmentState state{};
    state.user_sgprs=4;
    state.sgprs=16;
    state.vgprs=8;
    state.io.targets[0]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=15;
    state.io.spi_color_format=9;
    constexpr auto save=[](U lane,U s) { return 0x040f0000u|(lane<<9)|s; }; // v7
    constexpr auto read=[](U lane,U s) { return 0x02010107u|(lane<<9)|(s<<17); };
    constexpr U load=(24u<<27)|(9u<<22)|(4u<<15)|(1u<<8), wait=0xbf8c007fu;
    constexpr U cmp=0xbf060100u, skip=0xbf840001u, out=0x7e000206u;
    constexpr U entry=0xbe88047eu, wqm=0xbefe0a7eu, restore=0xbefe0408u;
    const auto check=[&](std::vector<U> code,bool valid,bool pair=false) {
        code.insert(code.end(),{0xf800180fu,pair ? 0x01000100u : 0u,end});
        const auto m=CompileFragment(code,state);
        const auto a=air::Build(code,state);
        if (!valid) {
            assert(!m && m.failure==Failure::Lane && !a);
            return;
        }
        assert(m && a && !m.may_discard && !a.entries[0].may_discard);
        if (!pair) return;
        assert(m.msl.find("lds3=s4;")!=Text::npos && m.msl.find("s6=lds3;")!=Text::npos);
        // Both saves survive clobbers and forward the original dwords.
        constexpr U plain[]{load,wait,0x7e000204u,0x7e020205u,0xf800180fu,0x01000100u,end};
        assert(a.ir==air::Build(plain,state).ir);
    };
    for (bool deferred:{false,true}) {
        state.deferred_merges=deferred;
        check({load,wait,save(3,4),save(0,5),0xbe840380u,0xbe850380u,
               read(0,7),read(3,6),out,0x7e020207u},true,true);
        // Recycle v7 after a control-flow join, under proved whole-quad EXEC.
        check({wqm,load,wait,save(0,4),read(0,6),out,cmp,skip,nop,0x100e0006u,0x7e000307u},true);
        // A full overwrite may also be MOV or a three-input ALU.
        constexpr U fma7=0xd2820007u, args=6u|(256u<<9)|(256u<<18);
        check({wqm,load,wait,save(0,4),read(0,6),out,cmp,skip,nop,0x7e0e0206u,0x7e000307u},true);
        check({wqm,load,wait,save(0,4),read(0,6),out,cmp,skip,nop,fma7,args,0x7e000307u},true);
        check({wqm,load,wait,save(0,4),read(0,6),out,0xbefe0480u,fma7,args,0x7e000307u},false);
        check({wqm,load,wait,save(0,4),read(0,6),out,fma7,args|(7u<<9),0x7e000307u},false);
        check({entry,wqm,save(0,8),0xbe880380u,0x7e000280u,read(0,8),restore},true);
    }
    check({load,wait,save(0,4),read(1,6),out},false); // unwritten slot
    check({load,wait,save(0,4)&~0x10000u,read(0,6),out},false); // dynamic selector
    check({load,save(0,4),wait,read(0,6),out},false); // unretired save
    check({load,wait,save(0,4),load,cmp,skip,wait,read(0,4),out},false); // can race s4
    check({load,wait,save(0,4),read(0,6),0xbefe0480u,0x100e0006u,0x7e000307u},false);
    check({load,wait,cmp,skip,save(0,4),read(0,6),out},false); // skipped save
    check({load,wait,save(0,4),0x7e0e0280u,read(0,6),out},false); // v7 overwritten
    check({load,wait,save(0,4),read(0,6),0x7e000307u},false); // ordinary read of v7
    check({save(0,0),read(0,6),out},false); // unproved data source
    check({entry,wqm,save(0,8),read(0,8),0x7e000208u,restore},false); // visible mask
    check({entry,wqm,save(0,8),0x7e000280u,cmp,skip,read(0,8),restore},false);
    state.extra_lds_bytes=512;
    check({load,wait,save(0,4),read(0,6),out},false);
}
void UniformReadFirstLane() {
    FragmentState state{};
    state.user_sgprs=4;
    state.sgprs=16;
    state.vgprs=8;
    state.io.targets[0]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=15;
    state.io.spi_color_format=9;
    constexpr auto unary=[](U op,U dst,U src) { return 0x7e000000u|(dst<<17)|(op<<9)|src; };
    constexpr U load=(24u<<27)|(9u<<22)|(4u<<15)|(1u<<8); // S_BUFFER_LOAD_DWORDX2
    constexpr U wait=0xbf8c007fu, cmp=0xbf060100u, skip=0xbf840001u;
    constexpr U round=unary(35,2,4), convert=unary(8,3,258);
    const auto check=[&](std::vector<U> code,bool valid,U dst=106,bool guarded=false) {
        const auto pos=code.size();
        code.insert(code.end(),{unary(2,dst,259),unary(1,0,dst),0xf800180fu,0u,end});
        if (guarded) {
            // End the masked arithmetic group at the same point in the
            // reference below, even with deferred merges enabled.
            code.insert(code.begin()+pos+1,{skip,nop});
            code[1]=0xbf840000u|U(code.size()-2);
            code.insert(code.end(),{0xbefe0480u,0xf8001800u,0u,end});
        }
        const auto m=CompileFragment(code,state);
        const auto a=air::Build(code,state);
        if (!valid) {
            assert(!m && m.failure==Failure::Lane && m.error_pc==pos && !a);
            return;
        }
        assert(m && a && !m.approximate && !a.entries[0].approximate);
        assert(m.msl.find(Name(dst)+"=v3;")!=Text::npos);
        assert(a.ir.find("call float @air.rint.f32")!=Text::npos);
        assert(a.ir.find("call i32 @air.convert.s.i32.f.f32")!=Text::npos);
        // Feeding the converted bits directly to the export is equivalent.
        code[pos]=nop;
        code[pos+(guarded?3:1)]=unary(1,0,259);
        assert(a.ir==air::Build(code,state).ir);
    };
    for (bool deferred:{false,true}) {
        state.deferred_merges=deferred;
        check({load,wait,round,convert},true);
        check({load,wait,cmp,skip,nop,round,convert},true,7);
        // S_ANDN2_B64 s[6:7], EXEC, s[0:1] followed by a kill on SCC0
        // proves the fallthrough MOV_B64 EXEC, s[6:7] nonempty.
        constexpr U mask=0x80000000u|(21u<<23)|(6u<<16)|126u;
        check({mask,0u,0xbefe0406u,load,wait,round,convert},true,107,true);
    }
    check({},false); // arbitrary input VGPR
    check({load,round,convert},false); // no wait
    check({load,wait|256u,round,convert},false); // LGKMCNT(1)
    check({(load&~256u)|3u,wait,round,convert},false); // dynamic offset
    check({load,wait,0xbe840380u,round,convert},false); // scalar clobber
    check({load,wait,round,unary(1,2,257),convert},false); // lane-varying overwrite
    check({load,wait,round,convert,0xbefe0480u},false); // EXEC cleared after conversion
    check({0xbefe0400u,load,wait,round,convert},false); // unknown EXEC
    check({load,cmp,skip,wait,round,convert},false); // skipped wait
    check({load,wait,cmp,skip,0xbe840380u,round,convert},false); // one path clobbers s4
    check({load,wait,round,cmp,skip,convert},false); // skipped conversion
}
void FragmentDepth() {
    FragmentState state{};
    state.user_sgprs=1;
    state.sgprs=8;
    state.vgprs=4;
    state.io.z_export_format=1;
    state.io.depth_shader_control=0x2061;
    state.io.targets[0]=state.io.targets[1]=IoTarget::Float;
    state.io.target_mask=state.io.shader_mask=0x3f;
    state.io.spi_color_format=0x44;
    constexpr U exp=62u<<26, vm=1u<<12, done=1u<<11, pack=1u<<10, z=8u<<4;
    const std::vector<U> code{0x7e000280u,0x7e020281u,0x7e040282u,0x7e060200u,
        exp|vm|z|1u,3u,exp|pack|(1u<<4)|3u,2u,exp|done|pack|15u,0x100u,end};
    const auto m=CompileFragment(code,state);
    const auto a=air::Build(code,state);
    assert(m && a && m.writes_depth && m.outputs==3 && !m.may_discard);
    assert(a.entries[0].writes_depth && a.entries[0].outputs==3 && !a.entries[0].approximate);
    // User s0 is live solely through the depth field.
    assert(m.uses_parameters && a.entries[0].uses_parameters);
    assert(m.msl.find("result.z = as_type<float>(v3);")!=Text::npos);
    assert(a.ir.find("define <{ <4 x float>, <4 x float>, float }>")!=Text::npos);
    assert(a.ir.find("!\"air.depth\", !\"air.depth_qualifier\", !\"air.less\", "
                     "!\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"z\"")!=Text::npos);
    const auto insert=a.ir.rfind("insertvalue ");
    assert(insert!=Text::npos && a.ir.substr(insert,a.ir.find('\n',insert)-insert).ends_with(", 2"));
    auto invalid=code;
    invalid[5]=4;
    assert(!CompileFragment(invalid,state) && !air::Build(invalid,state));
    invalid=code;
    invalid[3]=nop; // v3 in range but neither defined nor declared
    assert(CompileFragment(invalid,state).failure==Failure::Register && !air::Build(invalid,state));
    auto position=state;
    position.io.input_ena=position.io.input_addr=0xf00u;
    assert(CompileFragment(invalid,position) && air::Build(invalid,position));
    invalid=code;
    invalid.insert(invalid.begin()+3,{0xbf068000u,0xbf840001u}); // skips v3 on one edge
    assert(CompileFragment(invalid,state).failure==Failure::Register && !air::Build(invalid,state));
    auto kill=code;
    kill.insert(kill.begin(),{0xbf068000u,0xbf84000bu});
    kill.insert(kill.end(),{0xbefe0480u,exp|vm|done|z,0u,end});
    const auto masked=air::Build(kill,state);
    assert(masked && masked.entries[0].writes_depth && masked.entries[0].may_discard);
    assert(masked.ir.find("call void @air.discard_fragment()")!=Text::npos);
    auto early_state=state;
    early_state.io.depth_shader_control=0x2011;
    const auto early=air::Build(code,early_state);
    assert(CompileFragment(code,early_state) && early && early.entries[0].writes_depth);
    assert(!early.entries[0].may_discard && !early.entries[0].approximate);
    assert(early.ir.find("!\"air.depth_qualifier\", !\"air.less\"")!=Text::npos);
    assert(!CompileFragment(kill,early_state) && !air::Build(kill,early_state));
    kill[1]+=1; // bypass EXEC clear
    assert(!CompileFragment(kill,state) && !air::Build(kill,state));

    state.io.depth_shader_control=0x4051;
    state.io.target_mask=0;
    state.io.shader_mask=15;
    state.io.spi_color_format=4;
    state.io.targets={};
    auto only=code;
    only.erase(only.begin()+6,only.begin()+8); // unbound MRT0 is still the DONE export
    const auto depth=CompileFragment(only,state);
    const auto b=air::Build(only,state);
    assert(depth && b && depth.writes_depth && !depth.outputs && depth.uses_parameters);
    assert(b.entries[0].writes_depth && !b.entries[0].outputs && !b.entries[0].approximate);
    assert(depth.msl.find("float z [[depth(greater)]]")!=Text::npos);
    assert(depth.msl.find("[[color(")==Text::npos && depth.msl.find("result.c0")==Text::npos);
    assert(b.ir.find("define <{ float }>")!=Text::npos);
    assert(b.ir.find("!\"air.depth_qualifier\", !\"air.greater\"")!=Text::npos);
    assert(b.ir.find("air.render_target")==Text::npos && b.ir.find("fpext half")==Text::npos);
    assert(b.ir.find("insertvalue <{ float }> zeroinitializer, float ")!=Text::npos);
    only.insert(only.begin(),{0xbf068000u,0xbf840009u});
    only.insert(only.end(),{0xbefe0480u,exp|vm|done|z,0u,end});
    const auto cutout=air::Build(only,state);
    assert(cutout && cutout.entries[0].may_discard && cutout.entries[0].writes_depth);
    assert(cutout.ir.find("call void @air.discard_fragment()")!=Text::npos);

    // The rasterized position supplies Z. Keep the fragment program
    // active for its coverage and remove only the masked color output.
    state.io.z_export_format=0;
    state.io.depth_shader_control=0x10;
    const std::vector<U> opaque{0x7e000200u,exp|vm|done|pack|15u,0u,end};
    const auto fixed=CompileFragment(opaque,state);
    const auto fixed_air=air::Build(opaque,state);
    assert(fixed && fixed_air && !fixed.writes_depth && !fixed.outputs && !fixed.may_discard);
    assert(fixed.raster_depth_only && fixed_air.entries[0].raster_depth_only);
    assert(!depth.raster_depth_only && !b.entries[0].raster_depth_only);
    assert(!fixed.uses_parameters && !fixed_air.entries[0].uses_parameters);
    assert(fixed.msl.find("fragment void ")!=Text::npos && fixed.msl.find("return;")!=Text::npos);
    assert(fixed.msl.find("DirectOutput")==Text::npos && fixed.msl.find("result")==Text::npos);
    assert(fixed_air.ir.find("define void @")!=Text::npos && fixed_air.ir.find("ret void\n")!=Text::npos);
    assert(fixed_air.ir.find("air.depth")==Text::npos && fixed_air.ir.find("air.render_target")==Text::npos);
    auto masked_color=opaque;
    masked_color.insert(masked_color.begin(),{0xbf068000u,0xbf840004u});
    masked_color.insert(masked_color.end(),{0xbefe0480u,exp|vm|done|pack,0u,end});
    assert(!CompileFragment(masked_color,state) && !air::Build(masked_color,state));
    state.io.depth_shader_control=0x50;
    const auto msl_cut=CompileFragment(masked_color,state);
    const auto air_cut=air::Build(masked_color,state);
    assert(msl_cut && air_cut && msl_cut.may_discard && air_cut.entries[0].may_discard);
    assert(msl_cut.raster_depth_only && air_cut.entries[0].raster_depth_only);
    assert(msl_cut.uses_parameters && air_cut.entries[0].uses_parameters);
    assert(msl_cut.msl.find("discard_fragment()")!=Text::npos);
    assert(air_cut.ir.find("call void @air.discard_fragment()\n  ret void\n")!=Text::npos);
    masked_color[0]+=1; // s1 has no user data or dominating definition
    assert(!CompileFragment(masked_color,state) && !air::Build(masked_color,state));
    masked_color[0]-=1;
    masked_color[1]+=1; // branch bypasses explicit EXEC clear
    assert(!CompileFragment(masked_color,state) && !air::Build(masked_color,state));
}
void AtomicWrites() {
    auto p = AnalyzeFlow(std::array{nop,nop,nop,end});
    assert(p);
    std::vector<Operation> ops(4);
    ops[0].Write(1,"s2");
    ops[0].Write(2,"s1");
    ops[1].Write(10,"s11");
    ops[2].Write(11,"s10");
    ops[3].effect="result.x=s1+s2;\n";
    auto e = Analyze(p,ops);
    const auto body = Emit(p,ops,e);
    assert(e.removed==2 && e.retained==2 && e.pc[0].needed.count()==2);
    assert(e.pc[0].needed[1] && e.pc[0].needed[2] && !e.pc[0].needed[10] && !e.pc[0].needed[11]);
    assert(body.find("old_s2=s1;") < body.find("s1=s2;"));
    assert(body.find("s2=old_s2;") > body.find("s1=s2;"));
    assert(body.find("s10")==Text::npos);
}
void MaskedLoop() {
    auto p=AnalyzeFlow(std::array{nop,nop,nop,0xbf85fffdu,end});
    assert(p && p.loops==1);
    std::vector<Operation> ops(5);
    ops[0].Write(vgpr,"s5");
    ops[1].Write(vgpr+1,"v0");
    ops[2].masked=true;
    ops[2].Write(vgpr,"s10");
    ops[4].effect="result.x=v1;\n";
    auto e = Analyze(p,ops);
    const auto body = Emit(p,ops,e);
    assert(e.removed==0 && e.retained==3);
    assert(e.pc[0].needed[scc] && e.pc[0].needed[exec] && e.pc[0].needed[exec+1]);
    assert(e.pc[0].needed[5] && e.pc[0].needed[10] && !e.pc[0].needed[1] && !e.pc[0].needed[vgpr]);
    assert(body.find("do{")!=Text::npos && body.find("while(scc);")!=Text::npos);
}
} // namespace

int main() {
    ScalarSources();
    DynamicScalarOffset();
    AtomicWrites();
    MaskedLoop();
    ExitMasks();
    ScalarLaneSpills();
    UniformReadFirstLane();
    FragmentDepth();
    std::puts("armGT Direct scalar, liveness and mask checks passed");
}
