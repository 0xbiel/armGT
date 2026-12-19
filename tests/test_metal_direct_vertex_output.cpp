#include "metal_direct_vertex_output.h"
#include "metal_direct_vertex_bindings.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
using namespace armgt;
using namespace armgt::metal;
using namespace armgt::direct::air::vertex;
using U=std::uint32_t;
int checks{};
#define CHECK(...) do {++checks;if(!(__VA_ARGS__)){std::fprintf(stderr,"failed line=%d %s\n",__LINE__,#__VA_ARGS__);std::abort();}}while(false)
direct::Instruction Exp(U t,U mask,bool done=false) {
    return {direct::Format::Exp,0,0,(62u<<26)|(t<<4)|mask|(U(done)<<11),0x03020100u,2};
}

void CheckDepthLayer(OutputState output) {
    direct::air::VertexState state{};
    state.output=output;
    state.user_sgprs=2;
    // Unconditional scalar root word 2 copied to POS1.Z, with a wait.
    std::array<U,11> code{0xc0020102u,0xbf8c007fu,0x7e0c0204u,
        0x7e020280u,0x7e040280u,0x7e0602f2u,
        Exp(12,15).lo,0x03020201u,Exp(13,4,true).lo,0x00060000u,0xbf810000u};
    const auto module=direct::air::BuildVertex(code,state);
    CHECK(module && module.entry.layer_load && module.entry.layer_load->offset_bytes==8);
    const auto& vs=module.entry;
    using Kind=MetalTessellationResourceKind;
    std::array<MetalTessellationBinding,2> rows{{
        {Kind::StorageBuffer,0,0,1,{},1},
        {Kind::UniformBuffer,0,MetalDirectFragment::kParametersBinding,0,{},1}
    }};
    DirectVertexUpload upload;
    upload.slices={{512,12},{0,sizeof(direct::Parameters)}};
    upload.bytes.resize(524);
    for (U first=0;first<4;++first) {
        const MetalDepthSlices view{first,4-first};
        for (U layer=0;layer<=4;++layer) {
            const U packed=0x8800u|layer;
            std::memcpy(upload.bytes.data()+520,&packed,4);
            CHECK(DirectDepthLayer(vs,rows,upload,view)==(layer<view.count));
        }
    }
    std::fill(upload.bytes.begin(),upload.bytes.end(),std::byte{});
    CHECK(!DirectDepthLayer(vs,rows,upload,{2047,2}));
    auto forged=vs;
    forged.layer_load->offset_bytes=12;
    CHECK(!DirectDepthLayer(forged,rows,upload,{1,3}));
    forged=vs;
    forged.bindings[0].resource.dynamic=true;
    CHECK(!DirectDepthLayer(forged,rows,upload,{1,3}));
    code[2]=0x7e0c0280u; // layer comes from an unrelated immediate
    const auto changed=direct::air::BuildVertex(code,state);
    CHECK(changed && !changed.entry.layer_load);
    CHECK(!DirectDepthLayer(changed.entry,rows,upload,{1,3}));
    rows[0].metal_index=2;
    CHECK(!DirectDepthLayer(vs,rows,upload,{1,3}));
    rows[0].metal_index=1;
    upload.bytes.pop_back();
    CHECK(!DirectDepthLayer(vs,rows,upload,{1,3}));
    // Every DWORDX4 component carries its own immutable root offset.
    code[0]=0xc0820102u; // s[4:7] from byte offset 8
    upload.slices[0].length=24;
    upload.bytes.resize(536);
    for (U lane=0;lane<4;++lane) {
        code[2]=0x7e0c0204u+lane;
        const auto wide=direct::air::BuildVertex(code,state);
        CHECK(wide && wide.entry.layer_load && wide.entry.layer_load->offset_bytes==8+4*lane);
        std::fill(upload.bytes.begin(),upload.bytes.end(),std::byte{});
        CHECK(DirectDepthLayer(wide.entry,rows,upload,{1,3}));
        upload.bytes[520+4*lane]=std::byte{3};
        CHECK(!DirectDepthLayer(wide.entry,rows,upload,{1,3}));
    }
}

void CheckDepthBacking() {
    // A suffix draw and a full array comparison use the same physical
    // depth backing. The full read also needs an initialized prefix.
    MetalGuestDepthRegisters db{};
    db.control_written=true;
    db.control=6u|(4u<<4);
    db.z_info=3;
    db.z_read_base=db.z_write_base=0x40000;
    db.size=127u|(127u<<11);
    db.slice=16383;
    const std::array<U,8> descriptor{db.z_read_base,(4u<<20)|(7u<<26),1023u|(1023u<<14),
                                    13u<<28,3u|(1023u<<13),3u<<13,0u,0u};
    const auto sample=DecodeMetalGuestSampledDepth(descriptor,MetalGuestTextureFormat::Depth32,
                                                  MetalGuestTextureType::Texture2DArray);
    CHECK(sample && sample->slices==MetalDepthSlices{0,4});
    for (U first:{1u,2u,3u}) {
        db.view=first|(3u<<13);
        std::string error;
        const auto pass=ResolveMetalGuestDepth(db,error);
        CHECK(pass && pass->write && pass->surface && pass->slices==MetalDepthSlices{first,4-first});
        CHECK(sample->MatchesBacking(*pass->surface,pass->guest_slice_bytes));
        auto wrong=*pass->surface;
        wrong.address+=pass->guest_slice_bytes;
        CHECK(!sample->MatchesBacking(wrong,pass->guest_slice_bytes));
        MetalDepthContents contents;
        contents.Initialize(pass->slices);
        CHECK(!contents.Has(sample->slices));
        contents.Initialize({0,first});
        CHECK(contents.Has(sample->slices));
        contents.Invalidate({first,1});
        CHECK(!contents.Has(sample->slices));
    }
}
int main() {
    CheckDepthBacking();
    MetalGraphicsState s{};
    CHECK(!DirectVertexOutput(s));
    s.primitive=4;
    CHECK(DirectVertexOutput(s)==OutputState{});
    s.viewport.clipper_control_written=true;
    const auto minus_w=DirectVertexOutput(s);
    CHECK(minus_w && minus_w->clipper_control==0 && minus_w->flip_y);
    s.shaders.clipper_control=1u<<19;
    CHECK(DirectVertexOutput(s)==OutputState{});
    CHECK(DirectVertexOutput(s)!=minus_w);
    s.shaders.clipper_control=1u<<17;
    CHECK(!DirectVertexOutput(s));
    s.viewport={.control=0x43f,.xscale=960,.xoffset=960,.yscale=-540,.yoffset=540,
                .zscale=1,.zoffset=0,.programmed=true};
    s.shaders.clipper_control=1u<<19;
    s.shaders.vs_output_control=0x1240000;
    const auto ready=DirectVertexOutput(s);
    CHECK(ready && !ready->flip_y && ready->viewport_control==0x43fu);
    {
        // R420 Blue Moon Bay reflection cube faces: 256x256, Y-flipped,
        // far plane 1+1.5e-5 from float rounding. ResolveViewport clamps.
        auto cube=s;
        cube.viewport={.control=0x43f,.xscale=128,.xoffset=128,.yscale=-128,.yoffset=128,
                       .zscale=0x1.fffcbap-1f,.zoffset=0x1.a370dep-16f,.programmed=true};
        const auto face=DirectVertexOutput(cube);
        CHECK(face && !face->flip_y);
        auto far=cube;far.viewport.zoffset=0.01f;
        CHECK(!DirectVertexOutput(far));
        auto near=cube;near.shaders.clipper_control=0;near.viewport.zoffset=0;
        CHECK(!DirectVertexOutput(near));
    }
    auto other=s;
    other.viewport.yoffset=219;
    other.viewport.xscale=384;
    CHECK(DirectVertexOutput(other)==ready);
    other.viewport.yscale=540;
    CHECK(DirectVertexOutput(other)->flip_y && DirectVertexOutput(other)!=ready);
    other=s;other.shaders.clipper_control=0;
    CHECK(!DirectVertexOutput(other));
    other.viewport.zscale=.5f;
    other.viewport.zoffset=.5f;
    CHECK(DirectVertexOutput(other)->clipper_control==0);
    auto clamp=other;
    clamp.shaders.clipper_control=kDepthClampControl;
    clamp.shaders.z_export_format=1;
    clamp.shaders.depth_shader_control=0x4051;
    CHECK(DirectVertexOutput(clamp) && DirectVertexOutput(clamp)->clipper_control==kDepthClampControl);
    CheckDepthLayer(*DirectVertexOutput(clamp));
    auto fixed=clamp;
    fixed.shaders.z_export_format=0;
    for (U db:{0x10u,0x50u}) {
        fixed.shaders.depth_shader_control=db;
        CHECK(DirectVertexOutput(fixed)==DirectVertexOutput(clamp));
    }
    fixed.shaders.depth_shader_control|=1;
    CHECK(!DirectVertexOutput(fixed));
    for (U i=0;i<8;++i) {
        auto bad=clamp;
        switch(i) {
        case 0:bad.shaders.clipper_control=1u<<26;break;
        case 1:bad.shaders.clipper_control=1u<<27;break;
        case 2:bad.shaders.clipper_control|=1u<<19;break;
        case 3:bad.shaders.depth_shader_control=0x2061;break;
        case 4:bad.depth_render_override|=1u<<15;break;
        case 5:bad.color_target_mask=15;break;
        case 6:bad.shaders.vs_output_control=0;break;
        case 7:bad.viewport.programmed=false;break;
        }
        CHECK(!DirectVertexOutput(bad));
    }
    for(U i=0;i<10;++i) {
        auto b=s;
        switch(i) {
        case 0:b.stage_enable=1;break;
        case 1:b.geometry.streamout_config=1;break;
        case 2:b.viewport.xscale=0;break;
        case 3:b.viewport.yscale=0;break;
        case 4:b.viewport.xoffset=std::numeric_limits<float>::infinity();break;
        case 5:b.viewport.zoffset=std::numeric_limits<float>::quiet_NaN();break;
        case 6:b.viewport.zscale=2;break;
        case 7:b.viewport.control|=128;break;
        case 8:b.shaders.clipper_control|=1;break;
        case 9:b.viewport.control=0x73f;b.viewport.programmed=false;break;
        }
        CHECK(!DirectVertexOutput(b));
    }
    DirectLink link{};
    link.vertex_layer=link.io.render_target_array_index=true;
    link.vs_output_control=s.shaders.vs_output_control;
    link.io.varyings[3]={3,9};
    const std::array code{Exp(35,9),Exp(12,15),Exp(13,4,true)};
    const auto plan=PlanOutput(code,*ready);
    std::string error;
    CHECK(plan && VerifyDirectVertexOutput(link,*plan,error));
    for(U i=0;i<7;++i) {
        auto l=link;
        auto p=*plan;
        switch(i) {
        case 0:l.vertex_layer=false;break;
        case 1:l.io.varyings[3].slot=10;break;
        case 2:p.varying_masks[3]^=4;break;
        case 3:p.output_metas.pop_back();break;
        case 4:p.fields[2].target=34;break;
        case 5:p.state.vs_output_control=0;break;
        case 6:p.fields[2].mask=1;break;
        }
        CHECK(!VerifyDirectVertexOutput(l,p,error) && !error.empty());
    }
    std::printf("armGT Direct PM4 output and link checks=%d\n",checks);
}
