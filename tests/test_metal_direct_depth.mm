// Synthetic Direct fragment exports. No game, window or guest assets.
#import <Metal/Metal.h>

#include "armgt/direct/air.hpp"
#include "armgt/direct/air_vertex.hpp"
#include "armgt/direct/tools.hpp"
#include "metal_direct_state.h"
#include "metal_raster_pipeline.h"
#include "test_check.hpp"

#include <bit>
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
using namespace armgt::direct;
using U=std::uint32_t;
constexpr U width=16, height=8, pitch=256, slice=pitch*height;
constexpr U rg0=0x34003000, ba0=0x3c003800, rg1=0xb0003400;

enum class Profile { Dual, DualPosW, DualEarly, Greater, Opaque, Cutout, SingleColor };

enum class LayerSource { Root, StaticBuffer };

std::string Stages(Profile profile,bool layered,bool clamp=false,LayerSource source=LayerSource::Root) {
    const bool buffer=source==LayerSource::StaticBuffer;
    ARMGT_CHECK(!buffer || layered);
    const bool early=profile==Profile::DualEarly;
    const bool pos_w=profile==Profile::DualPosW;
    const bool only=profile!=Profile::Dual && !early && !pos_w;
    // Full-screen triangle from vertex_id. Load the layer through a scalar
    // read (root or static V#) and export its packed bits as POS1.Z.
    constexpr U exp=62u<<26, vm=1u<<12, done=1u<<11, pack=1u<<10, z=8u<<4;
    constexpr U end=0xbf810000u;
    air::VertexState vertex{};
    std::vector<U> vs{0x7e0602ffu,std::bit_cast<U>(3.0f),0x7e0a02f3u,
                      0x7d840081u,0x00020705u,0x7d840082u,0x00040705u,
                      0x7e0802f0u,0x7e0a02f2u};
    if (pos_w) {
        // Preserve coverage at clip W=2; unit W hides a reciprocal-position bug.
        ARMGT_CHECK(!layered);
        vs[1]=std::bit_cast<U>(6.0f);
        vs[2]=0x7e0a02f5u;
        vs[8]=0x7e0a02f4u;
    }
    if (layered) {
        vertex.user_sgprs=buffer?4:2;
        vertex.output.vs_output_control=0x1240000u;
        if (clamp) {
            // Guest Z=-2 with W=1 becomes -0.5 in Metal clip space.
            // Only depth clamp can keep this triangle rasterizable.
            vertex.output.clipper_control=air::vertex::kDepthClampControl;
            vs[7]=0x7e0802f5u;
        }
        vs.insert(vs.end(),{buffer?0xc2020110u:0xc0020102u,0xbf8c007fu,0x7e0c0204u});
    }
    vs.insert(vs.end(),{exp|(layered?0u:done)|(12u<<4)|15u,0x05040201u});
    if (layered) vs.insert(vs.end(),{exp|done|(13u<<4)|4u,0x00060000u});
    vs.push_back(end);
    const auto v=air::BuildVertex(vs,vertex);
    if (!v) std::fprintf(stderr,"Depth VS word %u %s\n",v.entry.error_pc,v.entry.reason.c_str());
    ARMGT_CHECK(v && v.entry.output.layer==layered && v.entry.uses_parameters==layered);
    ARMGT_CHECK(v.entry.bindings.size()==unsigned(layered));
    if (layered) {
        const auto& binding=v.entry.bindings[0];
        const U offset=buffer?64:8;
        ARMGT_CHECK(binding.slot==1 && binding.resource.min_bytes==offset+4);
        ARMGT_CHECK(binding.resource.kind==(buffer?ResourceKind::Buffer:ResourceKind::RootMemory));
        ARMGT_CHECK(v.entry.layer_load && !v.entry.layer_load->resource && v.entry.layer_load->offset_bytes==offset);
    }
    FragmentState state{};
    state.user_sgprs=4;
    state.sgprs=8;
    state.vgprs=4;
    auto& io=state.io;
    io.shader_mask=only?15:0x3f;
    io.target_mask=only?0:0x3f;
    io.spi_color_format=only?4:0x44;
    if (!only) io.targets[0]=io.targets[1]=IoTarget::Float;
    if (profile==Profile::SingleColor) {
        ARMGT_CHECK(!layered && !clamp && !v.entry.output.layer);
        io.target_mask=15;
        io.targets[0]=IoTarget::Float;
        io.depth_shader_control=0x50;
        io.input_ena=io.input_addr=1u<<8;
        const std::array color{0x7e020201u,0x7e040202u,0x7c000000u|(20u<<17),
                               exp|vm|done|pack|15u,0x201u,end};
        const auto module=air::Build(color,state);
        ARMGT_CHECK(module && module.entries.size()==1);
        const auto& entry=module.entries[0];
        ARMGT_CHECK(!entry.writes_depth && entry.outputs==1 && !entry.approximate);
        ARMGT_CHECK(entry.may_discard && entry.uses_parameters);
        auto pair=air::CombineStages(v.ir,v.entry,module.ir);
        ARMGT_CHECK(pair);
        return std::move(*pair);
    }
    if (profile==Profile::Opaque || profile==Profile::Cutout) {
        // The rasterizer supplies Z. V_CMPX_GT_F32 keeps pixels whose
        // center X is less than the per-draw threshold in s0.
        const bool cutout=profile==Profile::Cutout;
        io.depth_shader_control=cutout?0x50:0x10;
        std::vector<U> fixed;
        if (cutout) {
            io.input_ena=io.input_addr=1u<<8;
            fixed.push_back(0x7c000000u|(20u<<17));
        }
        fixed.insert(fixed.end(),{0x7e020280u,exp|vm|done|pack|15u,0x101u,end});
        const auto module=air::Build(fixed,state);
        ARMGT_CHECK(module && module.entries.size()==1);
        const auto& entry=module.entries[0];
        ARMGT_CHECK(!entry.writes_depth && !entry.outputs && !entry.approximate);
        ARMGT_CHECK(entry.may_discard==cutout && entry.uses_parameters==cutout);
        auto pair=air::CombineStages(v.ir,v.entry,module.ir);
        ARMGT_CHECK(pair);
        return std::move(*pair);
    }
    io.z_export_format=1;
    io.depth_shader_control=only?0x4051:early?0x2011:0x2061;
    // If enabled, kill when s0 is nonzero. s1 supplies the base depth. In array mode
    // the PS recovers the actual rasterized layer from ancillary[26:16]
    // and inserts it in two clear bits of the depth mantissa.
    std::vector<U> code;
    if (!early) code.insert(code.end(),{0xbf068000u,0u});
    if (layered) {
        io.input_addr=io.input_ena=1u<<13;
        io.ancillary=2;
        io.render_target_array_index=true;
        code.insert(code.end(),{(22u<<25)|144u,(26u<<25)|148u,(28u<<25)|(3u<<17)|1u});
    } else if (pos_w) {
        io.input_addr=io.input_ena=1u<<11;
        // Multiply the guest POS_W by 1/8, then export it to the depth buffer.
        code.push_back((8u<<25)|(3u<<17)|1u);
    } else code.push_back(0x7e060201u);
    code.insert(code.end(),{0x7e000202u,0x7e0202ffu,ba0,0x7e040203u,exp|vm|z|1u,3u});
    if (!only) code.insert(code.end(),{exp|pack|(1u<<4)|3u,2u});
    code.insert(code.end(),{exp|done|pack|15u,0x100u,end});
    if (!early) {
        code[1]=0xbf840000u|U(code.size()-2);
        code.insert(code.end(),{0xbefe0480u,exp|vm|done|z,0u,end});
    }
    const auto module=air::Build(code,state);
    ARMGT_CHECK(module && module.entries.size()==1);
    const auto& entry=module.entries[0];
    ARMGT_CHECK(entry.writes_depth && entry.may_discard==!early && entry.uses_parameters);
    ARMGT_CHECK(!entry.approximate && entry.outputs==(only?0u:3u));
    auto pair=air::CombineStages(v.ir,v.entry,module.ir);
    ARMGT_CHECK(pair);
    return std::move(*pair);
}

MTLRenderPipelineDescriptor* Pipeline(id<MTLCommandQueue> queue,const MetalTools& tools,
                                      const std::string& stages) {
    ToolLimits limits;
    limits.overlap=false;
    const auto library=tools.Assemble(stages,limits);
    ARMGT_CHECK(library);
    auto data=dispatch_data_create(library.bytes.data(),library.bytes.size(),nullptr,
                                   DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* error=nil;
    auto lib=[queue.device newLibraryWithData:data error:&error];
    if (!lib) std::fprintf(stderr,"Depth library error %s\n",error.localizedDescription.UTF8String);
    auto vs=[lib newFunctionWithName:[NSString stringWithUTF8String:air::kVertexEntry.data()]];
    auto fs=[lib newFunctionWithName:[NSString stringWithUTF8String:kFragmentEntry.data()]];
    ARMGT_CHECK(vs && fs);
    auto pipeline=[MTLRenderPipelineDescriptor new];
    pipeline.vertexFunction=vs;
    pipeline.fragmentFunction=fs;
    pipeline.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;
    return pipeline;
}

void Draw(id<MTLCommandQueue> queue,const MetalTools& tools,Profile profile,U layers,U first=0,
          LayerSource source=LayerSource::Root) {
    const bool early=profile==Profile::DualEarly;
    const bool pos_w=profile==Profile::DualPosW;
    const bool only=profile!=Profile::Dual && !early && !pos_w;
    const bool raster=profile==Profile::Opaque || profile==Profile::Cutout;
    ARMGT_CHECK(first<layers && (!first || only));
    const auto count=layers-first;
    auto pipeline=Pipeline(queue,tools,Stages(profile,layers>1,first!=0,source));
    NSError* error=nil;
    pipeline.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
    auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetArrayLength=count;
    const auto attach=[&](MTLRenderPassAttachmentDescriptor* a,MTLPixelFormat format) {
        auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
            width:width height:height mipmapped:NO];
        d.storageMode=MTLStorageModePrivate;
        d.usage=MTLTextureUsageRenderTarget;
        if (layers>1) {
            d.textureType=MTLTextureType2DArray;
            d.arrayLength=layers;
        }
        a.texture=[queue.device newTextureWithDescriptor:d];
        ARMGT_CHECK(a.texture);
        a.loadAction=MTLLoadActionClear;
        a.storeAction=MTLStoreActionStore;
    };
    attach(pass.depthAttachment,MTLPixelFormatDepth32Float);
    pass.depthAttachment.slice=first;
    const float clear_z=raster?0.875f:0.5f;
    pass.depthAttachment.clearDepth=clear_z;
    if (!only) {
        pipeline.colorAttachments[0].pixelFormat=MTLPixelFormatRG11B10Float;
        pipeline.colorAttachments[1].pixelFormat=MTLPixelFormatRG16Float;
        for (U i=0;i<2;++i) attach(pass.colorAttachments[i],pipeline.colorAttachments[i].pixelFormat);
    }
    auto pso=[queue.device newRenderPipelineStateWithDescriptor:pipeline error:&error];
    if (!pso) std::fprintf(stderr,"Depth pipeline error %s\n",error.localizedDescription.UTF8String);
    ARMGT_CHECK(pso);
    auto depth=[MTLDepthStencilDescriptor new];
    depth.depthWriteEnabled=YES;
    depth.depthCompareFunction=profile==Profile::Greater?MTLCompareFunctionGreater:MTLCompareFunctionLess;
    auto ds=[queue.device newDepthStencilStateWithDescriptor:depth];
    auto cmd=[queue commandBuffer];
    if (first) {
        // A distinct initialized prefix must survive both the subrange
        // load action and every fragment write in the following pass.
        auto init=[MTLRenderPassDescriptor renderPassDescriptor];
        init.renderTargetArrayLength=layers;
        init.depthAttachment.texture=pass.depthAttachment.texture;
        init.depthAttachment.loadAction=MTLLoadActionClear;
        init.depthAttachment.storeAction=MTLStoreActionStore;
        init.depthAttachment.clearDepth=0.125;
        auto clear=[cmd renderCommandEncoderWithDescriptor:init];
        ARMGT_CHECK(clear);
        [clear endEncoding];
    }
    auto enc=[cmd renderCommandEncoderWithDescriptor:pass];
    ARMGT_CHECK(ds && enc);
    [enc setRenderPipelineState:pso];
    [enc setDepthStencilState:ds];
    if (first) [enc setDepthClipMode:MTLDepthClipModeClamp];
    const U value=std::bit_cast<U>(only?0.75f:0.25f);
    for (U draw=0;draw<count;++draw) {
        const U layer=first ? count-1-draw : (3*draw+2)%layers;
        if (layers>1) {
            const U word=source==LayerSource::StaticBuffer?16:2;
            U constants[17]={1u,0u,0x8800u|((layer+1)%count)};
            constants[word]=0x8800u|layer;
            Parameters args{};
            args.bytes[1]=(word+1)*sizeof(U);
            [enc setVertexBytes:&args length:sizeof(args) atIndex:0];
            [enc setVertexBytes:constants length:args.bytes[1] atIndex:1];
        }
        const U edge=width/2+layer;
        if (raster) {
            if (profile==Profile::Cutout) {
                Parameters p{};
                p.user[0]=std::bit_cast<U>(float(edge));
                [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
            } else {
                [enc setScissorRect:MTLScissorRect{0,0,edge,height}];
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            continue;
        }
        for (U kill=0;kill<2;++kill) {
            Parameters p{};
            p.user[0]=kill;
            p.user[1]=pos_w?std::bit_cast<U>(0.125f):value;
            p.user[2]=rg0+(layer<<4);
            p.user[3]=rg1+layer;
            [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
            [enc setScissorRect:MTLScissorRect{kill?edge:0,0,kill?width-edge:edge,height}];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    [enc endEncoding];
    auto buffer=[queue.device newBufferWithLength:3*layers*slice options:MTLResourceStorageModeShared];
    auto blit=[cmd blitCommandEncoder];
    ARMGT_CHECK(buffer && blit);
    for (U i=0;i<(only?1u:3u);++i) for (U layer=0;layer<layers;++layer) {
        auto t=i?pass.colorAttachments[i-1].texture:pass.depthAttachment.texture;
        [blit copyFromTexture:t sourceSlice:layer sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
            sourceSize:MTLSizeMake(width,height,1) toBuffer:buffer destinationOffset:(i*layers+layer)*slice
            destinationBytesPerRow:pitch destinationBytesPerImage:slice];
    }
    [blit endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    ARMGT_CHECK(cmd.status==MTLCommandBufferStatusCompleted);
    const auto* pixels=static_cast<const U*>(buffer.contents);
    // 11/11/10-bit floats have half's exponent bias and 6/6/5 fraction bits.
    constexpr U rgb=((rg0&65535)>>4)|((rg0>>20)<<11)|(((ba0&65535)>>5)<<22);
    for (U slice_id=0;slice_id<layers;++slice_id) {
        if (slice_id<first) {
            for (U i=0;i<height;++i) for (U x=0;x<width;++x)
                ARMGT_CHECK(pixels[(slice_id*slice+i*pitch)/4+x]==std::bit_cast<U>(0.125f));
            continue;
        }
        const U layer=slice_id-first;
        const U expected=raster ? std::bit_cast<U>(first?0.0f:0.5f) : value|(layer<<20);
        for (U y=0;y<height;++y) for (U x=0;x<width;++x) {
            const bool live=early || x<width/2+layer;
            const U offset=(slice_id*slice+y*pitch)/4+x;
            if (pos_w && !x && !y) std::printf("clip W=2: actual=%.8f expected=%.8f\n",
                std::bit_cast<float>(pixels[offset]), std::bit_cast<float>(expected));
            ARMGT_CHECK(pixels[offset]==(live?expected:std::bit_cast<U>(clear_z)));
            if (!only) {
                ARMGT_CHECK(pixels[layers*slice/4+offset]==(live?rgb+layer:0u));
                ARMGT_CHECK(pixels[2*layers*slice/4+offset]==(live?rg1+layer:0u));
            }
        }
        std::printf("colors=%u view=%u+%u layer=%u depth=%.5f live=%u\n",only?0u:2u,first,count,layer,
                    std::bit_cast<float>(expected),height*(early?width:width/2+layer));
    }
}

// A centred, unflipped domain square is front-facing for guest 0x242.
// Swapping either the front indication or the cull side must hide it.
void DrawCulledPatch(id<MTLCommandQueue> queue) {
    auto device=queue.device;
    NSString* source=@R"metal(
        #include <metal_stdlib>
        using namespace metal;
        [[patch(quad,4)]] vertex float4 vs(float2 uv [[position_in_patch]]) {
            return float4(uv-0.5f,0.5f,1.0f);
        }
        fragment float4 fs() { return float4(1.0f); }
    )metal";
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:source options:nil error:&error];
    if (!lib) std::fprintf(stderr,"Patch library: %s\n",error.localizedDescription.UTF8String);
    ARMGT_CHECK(lib);
    auto desc=[MTLRenderPipelineDescriptor new];
    desc.vertexFunction=[lib newFunctionWithName:@"vs"];
    desc.fragmentFunction=[lib newFunctionWithName:@"fs"];
    desc.colorAttachments[0].pixelFormat=MTLPixelFormatRGBA8Unorm;
    armgt::ConfigureDirectQuadRaster(desc);
    auto state=[device newRenderPipelineStateWithDescriptor:desc error:&error];
    ARMGT_CHECK(state);
    auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                             width:width height:height mipmapped:NO];
    td.storageMode=MTLStorageModeShared;
    td.usage=MTLTextureUsageRenderTarget;
    auto tex=[device newTextureWithDescriptor:td];
    constexpr _Float16 values[6]={2,4,2,4,3,3};
    auto factors=[device newBufferWithBytes:values length:sizeof(values) options:MTLResourceStorageModeShared];
    ARMGT_CHECK(tex && factors);
    for (U control : {0x242u,0x246u,0x241u,0x245u}) {
        auto cmd=[queue commandBuffer];
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        auto color=pass.colorAttachments[0];
        color.texture=tex;
        color.loadAction=MTLLoadActionClear;
        color.clearColor=MTLClearColorMake(0,0,0,0);
        color.storeAction=MTLStoreActionStore;
        auto enc=[cmd renderCommandEncoderWithDescriptor:pass];
        [enc setRenderPipelineState:state];
        armgt::SetMetalRasterFaces(enc,armgt::DecodeMetalRasterFaceState(9,control),{0,0,width,height});
        [enc setTessellationFactorBuffer:factors offset:0 instanceStride:0];
        [enc drawPatches:4 patchStart:0 patchCount:1 patchIndexBuffer:nil patchIndexBufferOffset:0
           instanceCount:1 baseInstance:0];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        ARMGT_CHECK(cmd.status==MTLCommandBufferStatusCompleted);
        std::array<U,width*height> pixels{};
        [tex getBytes:pixels.data() bytesPerRow:width*4 fromRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0];
        const bool visible=control==0x242 || control==0x245;
        for (U y=0;y<height;++y) for (U x=0;x<width;++x) {
            const bool inside=x>=width/4 && x<3*width/4 && y>=height/4 && y<3*height/4;
            ARMGT_CHECK(pixels[y*width+x]==(visible && inside ? ~U{} : 0u));
        }
    }
}

void DrawColorSlices(id<MTLCommandQueue> queue,const MetalTools& tools) {
    using namespace armgt;
    constexpr U layers=6;
    constexpr std::array order{3u,0u,4u,1u,2u};
    constexpr U rgb=((rg0&65535)>>4)|((rg0>>20)<<11)|(((ba0&65535)>>5)<<22);
    const auto seed=[](U i,U x,U y) {return rgb+8+i+(y<<11)+(x<<22);};
    auto pipeline=Pipeline(queue,tools,Stages(Profile::SingleColor,false));
    pipeline.colorAttachments[0].pixelFormat=MTLPixelFormatRG11B10Float;
    NSError* error=nil;
    auto pso=[queue.device newRenderPipelineStateWithDescriptor:pipeline error:&error];
    ARMGT_CHECK(pso);
    auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
        width:width height:height mipmapped:NO];
    d.textureType=MTLTextureType2DArray;
    d.arrayLength=layers;
    d.storageMode=MTLStorageModePrivate;
    d.usage=MTLTextureUsageRenderTarget;
    auto tex=[queue.device newTextureWithDescriptor:d];
    auto initial=[queue.device newBufferWithLength:layers*slice options:MTLResourceStorageModeShared];
    auto results=[queue.device newBufferWithLength:order.size()*layers*slice options:MTLResourceStorageModeShared];
    auto cmd=[queue commandBuffer];
    auto upload=[cmd blitCommandEncoder];
    ARMGT_CHECK(tex && initial && results && cmd && upload);
    const auto origin=MTLOriginMake(0,0,0);
    const auto extent=MTLSizeMake(width,height,1);
    for (U i=0;i<layers;++i) {
        auto* data=static_cast<U*>(initial.contents);
        for (U y=0;y<height;++y) for (U x=0;x<width;++x)
            data[(i*slice+y*pitch)/4+x]=seed(i,x,y);
        [upload copyFromBuffer:initial sourceOffset:i*slice sourceBytesPerRow:pitch
            sourceBytesPerImage:slice sourceSize:extent toTexture:tex destinationSlice:i
            destinationLevel:0 destinationOrigin:origin];
    }
    [upload endEncoding];
    MetalGraphicsState state{};
    state.primitive=4;
    state.instances=1;
    state.color_target_mask=state.shaders.color_shader_mask=15;
    state.color_export=4;
    state.shaders.color_control=0xcc0010;
    state.shaders.depth_shader_control=0x50;
    state.color.base=0x40000;
    state.color.pitch=width/8-1;
    state.color.slice=width*height/64-1;
    state.color.attrib=13;
    state.color.info=0x40718;
    std::array<std::optional<MetalColorSurface>,kMetalColorTargetCount> colors{};
    for (U draw=0;draw<order.size();++draw) {
        const auto first=order[draw];
        state.color.view=((layers-1)<<13)|first;
        colors[0]=ResolveMetalColorTarget(state.color);
        const auto view=metal::DirectSingleColorSlice(state,colors,{});
        ARMGT_CHECK(view && view->first==first && view->count==1 && colors[0]->slices.End()==layers);
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        pass.renderTargetArrayLength=view->count;
        auto target=pass.colorAttachments[0];
        target.texture=tex;
        target.slice=view->first;
        target.loadAction=MTLLoadActionLoad;
        target.storeAction=MTLStoreActionStore;
        auto enc=[cmd renderCommandEncoderWithDescriptor:pass];
        ARMGT_CHECK(enc);
        Parameters p{};
        p.user[0]=std::bit_cast<U>(float(width/2+first));
        p.user[1]=rg0+(first<<4);
        p.user[2]=ba0;
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
        auto read=[cmd blitCommandEncoder];
        ARMGT_CHECK(read);
        for (U i=0;i<layers;++i)
            [read copyFromTexture:tex sourceSlice:i sourceLevel:0 sourceOrigin:origin sourceSize:extent
                toBuffer:results destinationOffset:(draw*layers+i)*slice destinationBytesPerRow:pitch
                destinationBytesPerImage:slice];
        [read endEncoding];
    }
    [cmd commit];
    [cmd waitUntilCompleted];
    ARMGT_CHECK(cmd.status==MTLCommandBufferStatusCompleted);
    const auto* pixels=static_cast<const U*>(results.contents);
    std::array<bool,layers> changed{};
    for (U draw=0;draw<order.size();++draw) {
        changed[order[draw]]=true;
        for (U i=0;i<layers;++i) for (U y=0;y<height;++y) for (U x=0;x<width;++x) {
            const U offset=((draw*layers+i)*slice+y*pitch)/4+x;
            const bool live=changed[i] && x<width/2+i;
            ARMGT_CHECK(pixels[offset]==(live?rgb+i:seed(i,x,y)));
        }
    }
    std::puts("Single-slice HDR writes and untouched pixels passed");
}
} // namespace

int main(int argc,char** argv) {
    @autoreleasepool {
        if (argc==2 && std::string_view(argv[1])=="--cpu-only") {
            for (auto profile:{Profile::Dual,Profile::DualEarly,Profile::Greater,Profile::Opaque,Profile::Cutout})
                for (bool layered:{false,true}) Stages(profile,layered);
            Stages(Profile::Greater,true,true);
            Stages(Profile::Cutout,true,true);
            Stages(Profile::Opaque,true,true,LayerSource::StaticBuffer);
            Stages(Profile::SingleColor,false);
            Stages(Profile::DualPosW,false);
            return 0;
        }
        const auto tools=MetalTools::Discover();
        auto device=MTLCreateSystemDefaultDevice();
        if (!device || !tools) return 77;
        auto queue=[device newCommandQueue];
        ARMGT_CHECK(queue);
        // The rasterized depth equals the clear value. Only the requested
        // shader depth can pass the strict Less and Greater comparisons.
        for (U layers:{1u,4u}) for (auto profile:{Profile::Dual,Profile::DualEarly,Profile::Greater})
            Draw(queue,*tools,profile,layers);
        Draw(queue,*tools,Profile::DualPosW,1);
        for (U first:{1u,2u,3u}) Draw(queue,*tools,Profile::Greater,4,first);
        for (auto profile:{Profile::Opaque,Profile::Cutout}) {
            Draw(queue,*tools,profile,4);
            Draw(queue,*tools,profile,4,1);
        }
        Draw(queue,*tools,Profile::Opaque,4,0,LayerSource::StaticBuffer);
        Draw(queue,*tools,Profile::Cutout,4,1,LayerSource::StaticBuffer);
        DrawCulledPatch(queue);
        DrawColorSlices(queue,*tools);
        std::puts("Direct dual-color and depth-only exports, comparisons and discard passed");
    }
}
