// Synthetic validation for the three libraries built by run_sparse_metal.sh.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <armgt/direct/compiler.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using U = std::uint32_t;
using Pixel = std::array<float,4>;
constexpr NSUInteger w = 512, h = 256;
struct Query {float x,y,ref;};
constexpr std::array<std::array<float,2>,19> locations{{
    {64,64}, {300,64}, {64,192}, {300,192},
    {255.75f,64}, {256.25f,64}, {64,127.75f}, {64,128.25f},
    {256,128}, {256,64}, {64,128}, {0,64}, {w,64}, {64,0}, {64,h},
    {-2,64}, {w+2,64}, {0,0}, {w,h},
}};
constexpr NSUInteger probes = locations.size()*2;
constexpr auto format = MTLPixelFormatDepth16Unorm;

void Check(bool ok, const char* what, NSError* error=nil) {
    if (ok) return;
    std::fprintf(stderr,"%s: %s\n",what,error ? error.localizedDescription.UTF8String : "failed");
    std::exit(2);
}

void Submit(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    Check(cmd.status==MTLCommandBufferStatusCompleted,"command",cmd.error);
}

id<MTLLibrary> Load(id<MTLDevice> d, const char* path) {
    NSError* error = nil;
    auto url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    auto lib = [d newLibraryWithURL:url error:&error];
    Check(lib!=nil,path,error);
    return lib;
}

id<MTLRenderPipelineState> Pipeline(id<MTLDevice> d, id<MTLFunction> vs,
                                    id<MTLLibrary> lib, NSString* name) {
    auto desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = vs;
    desc.fragmentFunction = [lib newFunctionWithName:name];
    Check(desc.fragmentFunction!=nil,"fragment");
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    NSError* error = nil;
    auto p = [d newRenderPipelineStateWithDescriptor:desc error:&error];
    Check(p!=nil,"pipeline",error);
    return p;
}

id<MTLSamplerState> MakeSampler(id<MTLDevice> d, bool linear) {
    auto sd = [MTLSamplerDescriptor new];
    sd.normalizedCoordinates = YES;
    sd.minFilter = sd.magFilter = linear ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
    sd.mipFilter = MTLSamplerMipFilterNotMipmapped;
    sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeClampToBorderColor;
    sd.rAddressMode = MTLSamplerAddressModeRepeat;
    sd.borderColor = MTLSamplerBorderColorOpaqueWhite;
    sd.compareFunction = MTLCompareFunctionLessEqual;
    sd.lodMinClamp = 0;
    sd.lodMaxClamp = 4095.f/256.f;
    auto sampler = [d newSamplerStateWithDescriptor:sd];
    Check(sampler!=nil,"sampler");
    return sampler;
}

struct Surface {
    id<MTLHeap> heap;
    id<MTLTexture> depth;
};

Surface Create(id<MTLDevice> d, id<MTLCommandQueue> q, U mask) {
    auto hd = [MTLHeapDescriptor new];
    hd.type = MTLHeapTypeSparse;
    hd.storageMode = MTLStorageModePrivate;
    hd.hazardTrackingMode = MTLHazardTrackingModeTracked;
    hd.sparsePageSize = MTLSparsePageSize64;
    hd.size = 4*65536;
    Surface s{};
    s.heap = [d newHeapWithDescriptor:hd];
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                          width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderRead|MTLTextureUsageRenderTarget;
    s.depth = [s.heap newTextureWithDescriptor:td];
    Check(s.depth!=nil && s.depth.isSparse,"sparse depth");
    auto cmd = [q commandBuffer];
    if (mask) {
        auto map = [cmd resourceStateCommandEncoder];
        Check(map!=nil,"map");
        for (U i=0; i<4; ++i) if (mask & (1u<<i))
            [map updateTextureMapping:s.depth mode:MTLSparseTextureMappingModeMap
                    region:MTLRegionMake2D(i%2,i/2,1,1) mipLevel:0 slice:0];
        [map endEncoding];
    }
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture = s.depth;
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = 0.75;
    auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
    Check(enc!=nil,"depth clear");
    [enc endEncoding];
    Submit(cmd);
    return s;
}

std::array<Pixel,probes> Draw(id<MTLDevice> d, id<MTLCommandQueue> q, const Surface& s,
                             id<MTLSamplerState> sampler, id<MTLRenderPipelineState> pso,
                             const std::vector<Query>& queries) {
    auto td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                  width:probes height:1 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageRenderTarget;
    auto result = [d newTextureWithDescriptor:td];
    Check(result!=nil,"render target");
    auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = result;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].clearColor = MTLClearColorMake(-1,-1,-1,-1);
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    auto cmd = [q commandBuffer];
    auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
    Check(enc!=nil,"draw");
    [enc setRenderPipelineState:pso];
    [enc setFragmentTexture:s.depth atIndex:0];
    [enc setFragmentSamplerState:sampler atIndex:0];
    for (NSUInteger i=0; i<queries.size(); ++i) {
        const auto& r = queries[i];
        armgt::direct::Parameters args{};
        args.user[12] = std::bit_cast<U>(r.ref);
        args.user[13] = std::bit_cast<U>(r.x/w);
        args.user[14] = std::bit_cast<U>(r.y/h);
        [enc setFragmentBytes:&args length:sizeof(args) atIndex:0];
        [enc setScissorRect:MTLScissorRect{i,0,1,1}];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [enc endEncoding];
    Submit(cmd);
    std::array<Pixel,probes> pixels{};
    [result getBytes:pixels.data() bytesPerRow:sizeof(pixels)
                 fromRegion:MTLRegionMake2D(0,0,probes,1) mipmapLevel:0];
    return pixels;
}

// Model every positive-weight contributing tap. Two reference depths
// exercise both outcomes of the comparison and the opaque-white border.
Pixel Expected(Query q, U mask, bool linear) {
    const float x=q.x-(linear?0.5f:0.f), y=q.y-(linear?0.5f:0.f);
    const int left=int(std::floor(x)), top=int(std::floor(y));
    const float dx=linear?x-left:0.f, dy=linear?y-top:0.f;
    float value=0;
    for (int iy=0; iy<2; ++iy) for (int ix=0; ix<2; ++ix) {
        const float weight=(ix?dx:1-dx)*(iy?dy:1-dy);
        if (!weight) continue;
        const int tx=left+ix, ty=top+iy;
        const bool outside=tx<0 || ty<0 || tx>=int(w) || ty>=int(h);
        if (!outside && !(mask & (1u << (tx/256+2*(ty/128))))) return {.5f,1,.5f,1};
        if (outside || q.ref<=.75f) value+=weight;
    }
    return {value,0,value,0};
}
} // namespace

int main(int argc,char** argv) {
    @autoreleasepool {
        Check(argc==4,"usage: gpu_sparse reference.metallib from_msl.metallib from_air.metallib");
        auto d=MTLCreateSystemDefaultDevice();
        if (!d) return 77;
        auto q=[d newCommandQueue];
        Check(q!=nil,"queue");
        const auto tile=[d sparseTileSizeWithTextureType:MTLTextureType2D pixelFormat:format
                                  sampleCount:1 sparsePageSize:MTLSparsePageSize64];
        if (tile.width!=256 || tile.height!=128 || tile.depth!=1) return 77;
        auto ref=Load(d,argv[1]);
        auto vs=[ref newFunctionWithName:@"test_vertex"];
        auto oracle=Pipeline(d,vs,ref,@"reference_depth");
        auto msl=Pipeline(d,vs,Load(d,argv[2]),@"armgt_direct_fragment");
        auto air=Pipeline(d,vs,Load(d,argv[3]),@"armgt_direct_fragment");
        std::vector<Query> queries;
        for (float v : {.5f,.875f}) for (auto xy:locations) queries.push_back({xy[0],xy[1],v});
        U tested=0, mismatch=0, model=0;
        for (U mask : {0x9u,0x6u,0xfu,0u}) @autoreleasepool {
            const auto s=Create(d,q,mask);
            for (bool linear : {false,true}) {
                auto sampler=MakeSampler(d,linear);
                const auto a=Draw(d,q,s,sampler,oracle,queries);
                const auto b=Draw(d,q,s,sampler,msl,queries);
                const auto c=Draw(d,q,s,sampler,air,queries);
                for (U i=0; i<queries.size(); ++i) {
                    const auto expected=Expected(queries[i],mask,linear);
                    const bool differ=a[i]!=b[i] || a[i]!=c[i];
                    const bool wrong=expected!=a[i];
                    if ((wrong || differ) && model+mismatch<24)
                        std::fprintf(stderr,
                            "mask=%x filter=%d xy=(%.3f,%.3f) ref=%.3f model=(%.3f,%.3f) "
                            "reference=(%.3f,%.3f) msl=(%.3f,%.3f) air=(%.3f,%.3f)\n",
                            mask,linear,queries[i].x,queries[i].y,queries[i].ref,expected[0],expected[1],
                            a[i][0],a[i][1],b[i][0],b[i][1],c[i][0],c[i][1]);
                    ++tested; mismatch+=differ; model+=wrong;
                }
            }
        }
        std::printf("queries=%u translation_mismatches=%u CPU_model_mismatches=%u\n",
                    tested,mismatch,model);
        return mismatch || model;
    }
}
