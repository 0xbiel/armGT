// armGT Direct synthetic Metal fixture. Test CPU-approved bindings and
// primitive IDs across clipped and degenerate geometry, both windings,
// index offset, nonzero vertexStart and positive/negative base vertex.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <armgt/direct/triangle_gather.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>
using namespace armgt::direct::triangle;
namespace {
using F4=std::array<float,4>;
constexpr char kVertex[]=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct DirectTriangle {
    uint stride_words, vertex_count, first, elements, index_size;
    int base_vertex;
};
struct VS {
    float4 position [[position]];
    float4 p5 [[user(locn5)]];
    float4 p8 [[user(locn8)]];
};
vertex VS exact_vs(uint vid [[vertex_id]],
                   device const float4* positions [[buffer(0)]],
                   device const uint* source [[buffer(1)]],
                   constant DirectTriangle& cfg [[buffer(2)]]) {
    const uint w=source[vid*cfg.stride_words];
    return {positions[vid],float4(500.f,float(vid+1u),float(w&255u),float((w>>8)&255u)),
            float4(float((w>>16)&255u)*(1.f/255.f),0.f,0.f,0.f)};
}
struct LayerVS {
    float4 position [[position]];
    uint layer [[render_target_array_index]];
};
vertex LayerVS layer_vs(uint i [[vertex_id]],uint instance [[instance_id]]) {
    const float2 xy[]={float2(-1,-1),float2(3,-1),float2(-1,3)};
    return {float4(xy[i],.5f,1.f),instance};
}
)MSL";
bool Layers(id<MTLDevice> device,id<MTLCommandQueue> queue,id<MTLRenderPipelineState> pipe,
            U first,U layers,bool flat) {
    constexpr U w=8,h=8;
    auto* desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                 width:w height:h mipmapped:NO];
    if(!flat) {
        desc.textureType=MTLTextureType2DArray;
        desc.arrayLength=first+layers;
    }
    desc.storageMode=MTLStorageModeShared;
    desc.usage=MTLTextureUsageRenderTarget;
    auto tex=[device newTextureWithDescriptor:desc];
    if(!tex)return false;
    auto* pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.renderTargetArrayLength=layers;
    auto* a=pass.colorAttachments[0];
    a.texture=tex;a.slice=first;a.loadAction=MTLLoadActionClear;
    a.clearColor=MTLClearColorMake(0,0,0,0);a.storeAction=MTLStoreActionStore;
    auto cb=[queue commandBuffer];
    auto enc=[cb renderCommandEncoderWithDescriptor:pass];
    if(!cb || !enc)return false;
    [enc setRenderPipelineState:pipe];
    [enc setCullMode:MTLCullModeNone];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3 instanceCount:layers];
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr,"Layer CB failure %s\n",cb.error.localizedDescription.UTF8String);
        return false;
    }
    U wrong=0;
    for(U i=0;i<layers;++i) {
        std::array<F4,w*h> pixels{};
        [tex getBytes:pixels.data() bytesPerRow:w*sizeof(F4) bytesPerImage:sizeof(pixels)
            fromRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 slice:first+i];
        const float expected=float((i<<16)|2u);
        for(const auto& pixel:pixels)
            for(const float channel:pixel)if(channel!=expected)++wrong;
    }
    std::printf("first=%u flat=%u layers=%u pixels=%u wrong_channels=%u\n",first,unsigned(flat),
                layers,w*h*layers,wrong);
    return !wrong;
}
constexpr U W=160,H=112;
bool Scene(id<MTLDevice> device,id<MTLCommandQueue> queue,id<MTLRenderPipelineState> pipe,U scene) {
    constexpr U count=12,n=14;
    const U stride=std::array<U,5>{32,60,92,44,64}[scene];
    const U width=std::array<U,5>{0,2,4,2,4}[scene];
    const I base=std::array<I,5>{0,-3,2,2,-3}[scene];
    // The offset is already applied by the draw encoder, in bytes.
    const U offset=width ? (scene<3?4:8):0;
    const U prefix=16;
    std::vector<std::byte> indices(std::max<U>(16,offset+count*width),std::byte{0xff});
    std::vector<U> attrs((prefix+n*stride)/4,0xfefefefeu);
    std::array<F4,n> positions{};
    std::array<U,count> expected{};
    struct Pt {float x,y;};
    std::array<Pt,count> points{{
        {-100,-32},{-32,-32},{-32,-2},      // clipped out
        {-12,8},{72,12},{21,104},            // clipped, visible left
        {1,1},{1,1},{1,1},                   // zero area
        {90,5},{117,101},{155,48}            // visible right, reversed winding
    }};
    if(scene>=3){std::swap(points[4],points[5]);std::swap(points[10],points[11]);}
    for(U k=0;k<count;++k) {
        const U vid=2+(width ? ((k*5+3)%count) : k);
        const float w=std::array<float,3>{0.5f,1.25f,2.f}[k%3];
        positions[vid]={(points[k].x*(2.f/W)-1.f)*w,(1.f-points[k].y*(2.f/H))*w,.5f*w,w};
        const U word=((65u*k+2u)&255u)|(((17u*k+103u)&255u)<<8)|(((27u*k+21u)&255u)<<16);
        attrs[(prefix+vid*stride)/4]=word|0x7b000000u;
        expected[k]=word;
        if(width) {
            const U item=U(I(vid)-base);
            std::memcpy(indices.data()+offset+k*width,&item,width);
        }
    }
    const Link link{2,12,{14,15,20}};
    const VerifiedVertex source{2,12,IdentityUS8x4,stride,prefix,n*stride,prefix+n*stride,true,true,true};
    const SubmittedDraw draw{count,width,width?0u:2u,base,offset,indices,true,true,true,true};
    const auto cfg=Prepare(link,source,draw);
    if(!cfg)return false;
    id<MTLBuffer> vertex=[device newBufferWithBytes:attrs.data() length:attrs.size()*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> index=[device newBufferWithBytes:indices.data() length:indices.size() options:MTLResourceStorageModeShared];
    auto* pass=[MTLRenderPassDescriptor renderPassDescriptor];
    id<MTLTexture> tex[3]{};
    for(U i=0;i<3;++i) {
        const auto format=MTLPixelFormatRGBA32Float;
        auto* desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:W height:H mipmapped:NO];
        desc.storageMode=MTLStorageModeShared;
        desc.usage=MTLTextureUsageRenderTarget;
        tex[i]=[device newTextureWithDescriptor:desc];
        if(!tex[i])return false;
        auto* a=pass.colorAttachments[i];
        a.texture=tex[i];a.loadAction=MTLLoadActionClear;
        a.clearColor=MTLClearColorMake(0,0,0,0);a.storeAction=MTLStoreActionStore;
    }
    if(!vertex || !index)return false;
    auto cb=[queue commandBuffer];
    auto enc=[cb renderCommandEncoderWithDescriptor:pass];
    if(!cb || !enc)return false;
    [enc setRenderPipelineState:pipe];
    [enc setCullMode:MTLCullModeNone];
    [enc setVertexBytes:positions.data() length:sizeof(positions) atIndex:0];
    [enc setVertexBuffer:vertex offset:prefix atIndex:1];
    [enc setVertexBytes:&*cfg length:sizeof(Params) atIndex:2];
    [enc setFragmentBuffer:index offset:0 atIndex:28];
    [enc setFragmentBuffer:vertex offset:prefix atIndex:29];
    [enc setFragmentBytes:&*cfg length:sizeof(Params) atIndex:30];
    if(width) {
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:count
                         indexType:width==2?MTLIndexTypeUInt16:MTLIndexTypeUInt32
                       indexBuffer:index indexBufferOffset:offset
                     instanceCount:1 baseVertex:base baseInstance:0];
    } else [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:2 vertexCount:count];
    [enc endEncoding];[cb commit];[cb waitUntilCompleted];
    if(cb.status!=MTLCommandBufferStatusCompleted) {
        std::fprintf(stderr,"CB failure %s\n",cb.error.localizedDescription.UTF8String);
        return false;
    }
    std::vector<F4> out[3];
    for(U c=0;c<3;++c) {
        out[c].resize(W*H);
        [tex[c] getBytes:out[c].data() bytesPerRow:W*sizeof(F4) fromRegion:MTLRegionMake2D(0,0,W,H) mipmapLevel:0];
    }
    U left=0,right=0,invalid=0,wrong=0,missing=0;
    double zerror=0,interp=0;
    for(U i=0;i<W*H;++i) {
        const bool lhs=(i%W)<W/2;
        const U k=(lhs?1u:3u)*3;
        const auto& a=points[k];
        const double bx=points[k+1].x-a.x,by=points[k+1].y-a.y;
        const double cx=points[k+2].x-a.x,cy=points[k+2].y-a.y;
        const double x=(i%W)+.5-a.x,y=(i/W)+.5-a.y;
        const double det=bx*cy-by*cx;
        const double u=(x*cy-y*cx)/det,v=(y*bx-x*by)/det;
        const double r=1.-u-v;
        const auto inside=std::min({r,u,v});
        if(out[0][i][3]==0.f) { if(inside>.02)++missing;continue; }
        if(inside<-.02){++invalid;continue;}
        ++(lhs?left:right);
        const auto vid=[&](U n){return 3.+double(width ? (((k+n)*5+3)%count) : k+n);};
        const double py=(r*vid(0)/.5+u*vid(1)/1.25+v*vid(2)/2.)/(r/.5+u/1.25+v/2.);
        for(U c=0;c<3;++c) {
            const U word=expected[k+c];
            const auto& data=out[c][i];
            for(float f:data)if(!std::isfinite(f))++invalid;
            if(data[0]!=float(word&255) || data[1]!=float(word>>8&255))++wrong;
            const double z=float((word>>16)&255)*(1.f/255.f);
            zerror=std::max(zerror,std::abs(data[2]-z));
            interp=std::max(interp,std::abs(data[3]-py));
        }
    }
    std::printf("scene=%u width=%u base=%d stride=%u left=%u right=%u invalid=%u missing=%u "
                "wrong_endpoint=%u peak_z=%.8g peak_native=%.8g\n",scene,width,base,stride,left,right,
                invalid,missing,wrong,zerror,interp);
    return left>500 && right>500 && !invalid && !missing && !wrong && zerror<.000001 && interp<.001;

}
}
int main(int argc,char** argv) {
    @autoreleasepool {
        const bool layer=argc==3 && std::string_view(argv[2])=="layer";
        if(argc!=2 && !layer)return 2;
        auto d=MTLCreateSystemDefaultDevice();
        if(!d || (!layer && !d.supportsShaderBarycentricCoordinates))return 3;
        NSError* error=nil;
        auto* src=[NSString stringWithUTF8String:kVertex];
        if(!src)return 4;
        auto* opts=[MTLCompileOptions new];
        opts.languageVersion=MTLLanguageVersion3_1;
        if(@available(macOS 15,*))opts.mathMode=MTLMathModeSafe;
        auto lib=[d newLibraryWithSource:src options:opts error:&error];
        if(!lib){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 5;}
        NSString* fpath=[NSString stringWithUTF8String:argv[1]];
        id<MTLLibrary> frag=nil;
        if([fpath.pathExtension isEqualToString:@"metal"]) {
            auto* text=[NSString stringWithContentsOfFile:fpath encoding:NSUTF8StringEncoding error:&error];
            if(text)frag=[d newLibraryWithSource:text options:opts error:&error];
        } else {
            frag=[d newLibraryWithURL:[NSURL fileURLWithPath:fpath] error:&error];
        }
        if(!frag){std::fprintf(stderr,"%s\\n",error.localizedDescription.UTF8String);return 8;}
        auto* pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=[lib newFunctionWithName:layer?@"layer_vs":@"exact_vs"];
        pd.fragmentFunction=[frag newFunctionWithName:@"armgt_direct_fragment"];
        for(U i=0;i<(layer?1u:3u);++i)pd.colorAttachments[i].pixelFormat=MTLPixelFormatRGBA32Float;
        pd.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;
        MTLAutoreleasedRenderPipelineReflection reflection=nil;
        auto pipe=[d newRenderPipelineStateWithDescriptor:pd options:MTLPipelineOptionBindingInfo|MTLPipelineOptionBufferTypeInfo
                                               reflection:&reflection error:&error];
        if(!pipe){std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);return 6;}
        U confirmed=0;
        for(id<MTLBinding> binding in reflection.fragmentBindings) {
            if(binding.type!=MTLBindingTypeBuffer)continue;
            if(binding.index!=IndexSlot && binding.index!=VertexSlot && binding.index!=ParamsSlot)return 9;
            if(binding.access!=MTLBindingAccessReadOnly)return 10;
            if(binding.index==ParamsSlot && ((id<MTLBufferBinding>)binding).bufferDataSize!=sizeof(Params))return 11;
            confirmed|=1u<<(binding.index-IndexSlot);
        }
        if(confirmed!=(layer?0u:7u))return 12;
        auto queue=[d newCommandQueue];
        if(layer) {
            // The live raster pass may bind a single slice within a larger array.
            // The shader must receive the guest layer relative to that slice.
            const auto array=Layers(d,queue,pipe,0,3,false);
            const auto slice=Layers(d,queue,pipe,2,1,false);
            const auto flat=Layers(d,queue,pipe,0,1,true);
            return array && slice && flat ? 0 : 7;
        }
        bool pass=true;
        for(U i=0;i<5;++i)@autoreleasepool{pass=Scene(d,queue,pipe,i) && pass;}
        return pass?0:7;
    }
}
