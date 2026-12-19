// Synthetic Direct vertex and fragment stages, no game assets or window.
#import <Metal/Metal.h>

#include <armgt/direct/air.hpp>
#include <armgt/direct/air_vertex.hpp>
#include <armgt/direct/tools.hpp>
#include "metal_guest_texture_upload.h"
#include "test_check.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <span>
#include <string_view>
#include <vector>

namespace {
using namespace armgt;
using namespace armgt::direct;
using U = std::uint32_t;
using Texel = std::array<__fp16,4>;
using Pixel = std::array<float,4>;
constexpr int width = 19, height = 13, out_width = 23, out_height = 17;
struct Tap { U op; int x, y; bool auxiliary{}; float u{0.25f}, v{-0.25f}; bool encoded_layer{}; };
constexpr Tap single_taps[] = {{32,0,0,false,0.25f,-0.25f,true}};
constexpr Tap ordinary_taps[] = {
    {32,0,0}, {32,0,0,true}, {39,0,0}, {48,1,0}, {48,-1,0}, {48,0,1}, {48,0,-1}, {48,-8,7}, {48,7,-8}
};

constexpr Tap Repeat(float u, float v) { return {32,0,0,true,u,v}; }
constexpr Tap repeat_taps[] = {
    Repeat(-23.25f,40.5f), Repeat(0,-0.5f), Repeat(-0.5f,0.5f),
    Repeat(18.5f,12.5f), Repeat(-19.5f,-13.5f), Repeat(150000.5f,-22351.7f),
    Repeat(-0.50001f,-0.50001f), Repeat(0.49999f,0.49999f),
    Repeat(521.5f,312.5f), Repeat(-1000000.5f,1000011.25f),
    Repeat(15767035.f,-7900064.25f), Repeat(1073741824.f,-2147483648.f)
};

air::Module Fragments(std::span<const Tap> taps, bool array, bool repeat) {
    FragmentState state{};
    state.user_sgprs = 12;
    state.io.spi_color_format = 9;
    state.io.input_addr = state.io.input_ena = 0x300; // position XY
    state.io.shader_mask = state.io.target_mask = 15;
    state.io.targets[0] = IoTarget::Float;
    state.resolve_image = [array](const Resource&,bool,bool) {
        return ImageView{array ? ImageKind::D2Array : ImageKind::D2,ImageScalar::Float};
    };
    std::vector<std::vector<U>> code(taps.size());
    std::vector<air::Request> requests;
    for (const auto& tap : taps) {
        if (array && tap.op != 39) continue;
        // Ordinary taps sample a quarter pixel off center so nearest and
        // linear filtering disagree. The integer displacement precedes XY.
        auto& words = code[requests.size()];
        words = {(3u<<25)|(3u<<17)|255u, std::bit_cast<U>(tap.u),
                 (3u<<25)|(4u<<17)|(1u<<9)|255u, std::bit_cast<U>(tap.v)};
        if (tap.encoded_layer) words.push_back(0x7e0a02f4u); // v5=2, ignored by the non-array image
        if (tap.op == 48)
            words.insert(words.end(),{0x7e0002ffu|(2u<<17),(U(tap.x)&63u)|((U(tap.y)&63u)<<8)});
        words.insert(words.end(),{(tap.encoded_layer ? 0xf0004100u : 0xf0000f00u)|(tap.op<<18)|U(tap.auxiliary),
                                 (2u<<21)|(6u<<8)|(tap.op==48 ? 2u : 3u),
                                 0xbf8c0000u,0xf800180fu,tap.encoded_layer ? 0x06060606u : 0x09080706u,0xbf810000u});
        requests.push_back({words,state});
        if (repeat) requests.back().repeat_pixel_sampler = [](const FragmentInfo&) { return true; };
    }
    return air::Build(requests);
}

using Channels = std::array<MTLTextureSwizzle,4>;
constexpr auto red = MTLTextureSwizzleRed, green = MTLTextureSwizzleGreen,
               blue = MTLTextureSwizzleBlue, alpha = MTLTextureSwizzleAlpha,
               one = MTLTextureSwizzleOne, zero = MTLTextureSwizzleZero;

void CheckPixels(id<MTLCommandQueue> queue, const MetalTools& tools,
                 bool border = false, unsigned components = 4,
                 Channels selectors = {red,green,blue,alpha}, bool array = false, bool repeat = false) {
    // The same full-screen triangle as the Direct depth fixture.
    constexpr std::array vs{0x7e0602ffu,std::bit_cast<U>(3.0f),0x7e0a02f3u,
                            0x7d840081u,0x00020705u,0x7d840082u,0x00040705u,
                            0x7e0802f0u,0x7e0a02f2u,0xf80008cfu,0x05040201u,0xbf810000u};
    const auto vertex = air::BuildVertex(vs,{});
    const bool single = !border && components == 1;
    const std::span<const Tap> taps = single && !repeat ? std::span<const Tap>(single_taps) :
                                      repeat ? std::span<const Tap>(repeat_taps) : ordinary_taps;
    const auto module = Fragments(taps,array,repeat);
    ARMGT_CHECK(vertex && module && module.entries.size()==(array ? 1u : std::size(taps)));
    const std::array<std::string_view,2> stages{vertex.ir,module.ir};
    const auto binary = tools.Assemble(stages);
    if (!binary) std::fprintf(stderr,"Sampler assembly failed %s\n",binary.diagnostic.c_str());
    ARMGT_CHECK(binary);
    auto data = dispatch_data_create(binary.bytes.data(),binary.bytes.size(),nullptr,
                                     DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError* error = nil;
    auto device = queue.device;
    auto library = [device newLibraryWithData:data error:&error];
    ARMGT_CHECK(library);
    const auto make = [&](int w, int h, MTLPixelFormat format, MTLTextureUsage usage) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
        d.usage = usage;
        if (array && usage == MTLTextureUsageShaderRead) {
            d.textureType = MTLTextureType2DArray;
            d.arrayLength = 3;
        }
        if (usage == MTLTextureUsageShaderRead)
            d.swizzle = MTLTextureSwizzleChannelsMake(selectors[0],selectors[1],selectors[2],selectors[3]);
        d.storageMode = MTLStorageModeShared;
        return [device newTextureWithDescriptor:d];
    };
    const auto format = single ? MTLPixelFormatR32Float : (array || repeat) ? MTLPixelFormatRG11B10Float : components == 1 ? MTLPixelFormatR16Float :
                        components == 2 ? MTLPixelFormatRG16Float : MTLPixelFormatRGBA16Float;
    auto src = make(width,height,format,MTLTextureUsageShaderRead);
    auto target = make(out_width,out_height,MTLPixelFormatRGBA32Float,MTLTextureUsageRenderTarget);
    ARMGT_CHECK(src && target);
    std::array<Texel,width*height> input;
    for (int y=0; y<height; ++y) for (int x=0; x<width; ++x)
        input[y*width+x] = {__fp16(x/32.f),__fp16(y/16.f),__fp16(((x*3+y*7)&31)/32.f),__fp16(1.f)};
    if (single) {
        std::array<float,width*height> packed{};
        for (unsigned i=0; i<input.size(); ++i) packed[i] = input[i][0];
        [src replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0
                 withBytes:packed.data() bytesPerRow:width*sizeof(float)];
    } else if (array || repeat) {
        // Input fractions are exactly representable in RG11B10. Alternate
        // sibling values detect an accidental read outside layer zero.
        std::array<U,width*height> packed{};
        for (unsigned i=0; i<input.size(); ++i) {
            const auto channel = [&](unsigned c) { return U(std::bit_cast<std::uint16_t>(input[i][c])); };
            packed[i] = (channel(0)>>4) | ((channel(1)>>4)<<11) | ((channel(2)>>5)<<22);
        }
        for (unsigned i=0; i<(array ? 3u : 1u); ++i) {
            [src replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0 slice:i
                     withBytes:packed.data() bytesPerRow:width*sizeof(U) bytesPerImage:sizeof(packed)];
            packed.fill(0);
        }
    } else {
        std::array<__fp16,width*height*4> packed{};
        for (unsigned i=0; i<input.size(); ++i)
            std::copy_n(input[i].begin(),components,packed.begin()+i*components);
        [src replaceRegion:MTLRegionMake2D(0,0,width,height) mipmapLevel:0
                 withBytes:packed.data() bytesPerRow:width*components*sizeof(__fp16)];
    }
    const auto read = [&](int x, int y, int channel) {
        // Guest component constants remain constants even for a border
        // tap. Only a selector of an actual image lane reads the zero texel.
        switch (selectors[channel]) {
        case MTLTextureSwizzleOne: return 1.f;
        case MTLTextureSwizzleZero: return 0.f;
        case MTLTextureSwizzleRed: channel=0; break;
        case MTLTextureSwizzleGreen: channel=1; break;
        case MTLTextureSwizzleBlue: channel=2; break;
        case MTLTextureSwizzleAlpha: channel=3; break;
        }
        if (border && (x < 0 || y < 0 || x >= width || y >= height)) return 0.f;
        if (unsigned(channel) >= components) return 0.f;
        return float(input[std::clamp(y,0,height-1)*width+std::clamp(x,0,width-1)][channel]);
    };
    std::string message;
    std::array<id<MTLSamplerState>,2> samplers{
        MakeDirectPixelSampler(device,false,message,border),MakeDirectPixelSampler(device,true,message,border)};
    ARMGT_CHECK(samplers[0] && samplers[1]);
    for (unsigned n=0; n<module.entries.size(); ++n) {
        const auto& entry = module.entries[n];
        ARMGT_CHECK(entry.failure==Failure::None && entry.images.size()==1 && !entry.uses_parameters);
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:[NSString stringWithUTF8String:air::kVertexEntry.data()]];
        desc.fragmentFunction = [library newFunctionWithName:[NSString stringWithUTF8String:entry.name.c_str()]];
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        desc.colorAttachments[0].pixelFormat = target.pixelFormat;
        auto pso = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        if (!pso) std::fprintf(stderr,"Sampler pipeline failed %s\n",error.localizedDescription.UTF8String);
        ARMGT_CHECK(pso);
        ARMGT_CHECK(entry.repeat_pixels == repeat);
        for (bool linear : {false,true}) {
            if ((repeat || single) && linear) continue;
            auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
            pass.colorAttachments[0].texture = target;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            auto cmd = [queue commandBuffer];
            auto enc = [cmd renderCommandEncoderWithDescriptor:pass];
            [enc setRenderPipelineState:pso];
            [enc setFragmentTexture:src atIndex:0];
            [enc setFragmentSamplerState:samplers[linear] atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            ARMGT_CHECK(cmd.status==MTLCommandBufferStatusCompleted);
            std::array<Pixel,out_width*out_height> output;
            [target getBytes:output.data() bytesPerRow:out_width*sizeof(Pixel)
                  fromRegion:MTLRegionMake2D(0,0,out_width,out_height) mipmapLevel:0];
            for (int y=0; y<out_height; ++y) for (int x=0; x<out_width; ++x) {
                const auto wrap = [](float coord, int dim) {
                    const auto rem = std::fmod(std::floor(coord),float(dim));
                    return int(rem < 0.f ? rem+dim : rem);
                };
                const int i = repeat ? wrap(x+0.5f+taps[n].u,width) : x+(array ? 0 : taps[n].x);
                const int j = repeat ? wrap(y+0.5f+taps[n].v,height) : y+(array ? 0 : taps[n].y);
                for (int k=0; k<4; ++k) {
                    auto expected = read(i,j,single && !repeat ? 0 : k);
                    if (linear) expected = (9*expected+3*read(i+1,j,k)+3*read(i,j-1,k)+read(i+1,j-1,k))/16;
                    ARMGT_CHECK(std::abs(output[y*out_width+x][k]-expected) <= 1.e-6f);
                }
            }
        }
    }
    std::printf("Direct pixel samplers border=%d components=%u verified %zu pixels\n",
                border,components,module.entries.size()*((repeat || single) ? 1 : 2)*out_width*out_height);
}
} // namespace

int main() {
    @autoreleasepool {
        const auto tools = armgt::direct::MetalTools::Discover();
        auto device = MTLCreateSystemDefaultDevice();
        if (!tools || !device) return 77;
        auto queue = [device newCommandQueue];
        ARMGT_CHECK(queue);
        CheckPixels(queue,*tools);
        CheckPixels(queue,*tools,true);
        CheckPixels(queue,*tools,false,1,{red,zero,zero,one});
        CheckPixels(queue,*tools,false,3,{blue,green,red,one},true);
        CheckPixels(queue,*tools,false,3,{blue,green,red,one},false,true);
        CheckPixels(queue,*tools,false,1,{red,zero,red,one},false,true);
        // The guest's R16 alpha selector aliases red.
        CheckPixels(queue,*tools,true,1,{red,green,blue,red});
        CheckPixels(queue,*tools,true,1,{one,one,one,red});
        CheckPixels(queue,*tools,true,2,{red,green,zero,one});
        CheckPixels(queue,*tools,true,4,{red,green,blue,one});
        CheckPixels(queue,*tools,true,4,{one,zero,red,alpha});
    }
}
