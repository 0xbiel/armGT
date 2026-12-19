#include "metal_direct_compute.h"
#include "metal_direct_depth_fixture.h"
#include "metal_direct_records_fixture.h"
#include "metal_guest_texture_upload.h"
#include "metal_msl_library.h"
#include "metal_shader_resources.h"
#include "test_check.hpp"
#include "metal_direct_wave_fixture.h"
#include "metal_direct_tail_fixture.h"
#include "metal_direct_cube_fixture.h"
#include "metal_direct_cube_filter_fixture.h"
#include "metal_direct_cube_convolve_fixture.h"
#include "metal_direct_image_view.h"
#include <cmath>
#include "metal_direct_volume_fixture.h"
#include "metal_direct_volume_light_fixture.h"
#include "metal_direct_volume_scatter_fixture.h"
#include "metal_direct_weighted_images_fixture.h"
#include "metal_direct_row_reduce_fixture.h"
#include "metal_direct_volume_filter_fixture.h"

#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_color_attachment.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace armgt;
using U = std::uint32_t;
using Resources = std::vector<MetalTessellationResource>;

struct Pipeline {
    id<MTLComputePipelineState> state;
    MetalShaderStageLayout layout;
    MetalShaderStageInputs inputs;

    void Run(id<MTLCommandQueue> queue, const MetalGuestComputeDispatch& dispatch,
             const Resources& values) const {
        std::string error;
        MetalShaderBufferSizes sizes{};
        ARMGT_CHECK(ValidateMetalShaderResources(layout, values, queue.device, nil, {}, sizes, error));
        auto commands = [queue commandBuffer];
        auto encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:state];
        BindMetalComputeResources(encoder, layout, values, sizes);
        const auto shape = [](const auto& dims) { return MTLSizeMake(dims[0], dims[1], dims[2]); };
        [encoder dispatchThreadgroups:shape(dispatch.group_count)
                threadsPerThreadgroup:shape(dispatch.workgroup_size)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    }
};

Pipeline Compile(id<MTLDevice> device, const MetalGuestComputeDispatch& dispatch,
                 const MetalGuestShader& guest, MetalDirectComputeOptions options = {},
                 const MetalShaderInputReader& read = {},
                 std::optional<MetalDirectComputeOverwrite>* proof = nullptr) API_AVAILABLE(macos(14.0)) {
    std::string error;
    MetalTessellationMslStage msl{};
    auto cs = CompileMetalDirectCompute(dispatch, guest, msl, error, read, true, options, proof);
    ARMGT_CHECK(cs && cs->stage.program.spirv.empty());
    ARMGT_CHECK(cs->store_coverage.has_value() == options.store_coverage);
    GuestMemoryMap map;
    MetalGuestGraphicsProgram program{};
    std::ranges::copy(dispatch.user_data, program.words.begin() + 4);
    auto inputs = PrepareMetalShaderStageInputs({map, read}, program, cs->stage, {}, msl.resources, error);
    ARMGT_CHECK(inputs);
    auto function = CompileMetalFunction(device, msl.shader, "Direct compute test", error);
    ARMGT_CHECK(function);
    MTLComputePipelineReflection* reflection = nil;
    NSError* failure = nil;
    auto state = [device newComputePipelineStateWithFunction:function
                                                    options:MetalFunctionCache::kComputeOptions
                                                 reflection:&reflection error:&failure];
    ARMGT_CHECK(state && reflection);
    MetalShaderStageLayout layout{};
    ARMGT_CHECK(ReflectMetalShaderStage(msl, reflection.bindings, {}, layout, error));
    return {state, std::move(layout), std::move(*inputs)};
}

void RowReduce(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    rows_test::Fixture f;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel=Compile(queue.device,f.dispatch,f.guest,{.wave_reduction=true},
                        [&](auto a,auto b){return f.Read(a,b);},&proof);
    ARMGT_CHECK(proof && kernel.inputs.textures.size()==2);
    const auto& words=kernel.inputs.flat_words;
    auto flat=[queue.device newBufferWithBytes:words.data() length:words.size()*sizeof(U)
                                       options:MTLResourceStorageModeShared];
    ARMGT_CHECK(flat);
    Resources bindings{MetalTessellationBuffer{flat,0,flat.length}};
    id<MTLTexture> output=nil;
    using Pixel=std::array<_Float16,4>;
    std::vector<Pixel> input(480*16);
    for (U y=0;y<16;++y) for (U x=0;x<480;++x) {
        input[y*480+x]={_Float16(x),_Float16(y),_Float16((x+9*y)%30),_Float16(0)};
    }
    for (U slot : {0u,1u}) {
        auto desc=[MTLTextureDescriptor new];
        desc.textureType=MTLTextureType2D;
        desc.pixelFormat=MTLPixelFormatRGBA16Float;
        desc.width=slot?480:16;
        desc.height=16;
        desc.storageMode=MTLStorageModeShared;
        desc.usage=slot?MTLTextureUsageShaderRead:MTLTextureUsageShaderWrite;
        auto t=[queue.device newTextureWithDescriptor:desc];
        ARMGT_CHECK(t);
        bindings.push_back(t);
        if (!slot) output=t;
        else [t replaceRegion:MTLRegionMake2D(0,0,480,16) mipmapLevel:0 withBytes:input.data()
                  bytesPerRow:480*sizeof(Pixel)];
    }
    kernel.Run(queue,f.dispatch,bindings);
    std::array<Pixel,256> got{};
    [output getBytes:got.data() bytesPerRow:16*sizeof(Pixel) fromRegion:MTLRegionMake2D(0,0,16,16) mipmapLevel:0];
    for (U y=0;y<16;++y) for (U x=0;x<16;++x) {
        const auto& p=got[y*16+x];
        ARMGT_CHECK(float(p[0])==30*y+14.5f && float(p[1])==float(x) &&
                    float(p[2])==14.5f && float(p[3])==1.f);
    }
}

void WeightedImages(id<MTLCommandQueue> queue, weighted_test::Shape shape, bool resize,
                    int constant = -1) API_AVAILABLE(macos(14.0)) {
    weighted_test::Fixture f(shape, resize);
    const bool mask=shape==weighted_test::Shape::Volume;
    const bool array=shape==weighted_test::Shape::Array;
    if (constant >= 0) {
        ARMGT_CHECK(mask && resize);
        const std::array<U,8> view{0x1000,0x100000,0x70000000,
            constant ? 0x94800249u : 0x94800000u,0x1fe000,0,0,0};
        std::ranges::copy(view,f.in.begin());
    }
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel=Compile(queue.device,f.dispatch,f.guest,{.sky=true},
                        [&](auto a,auto b){return f.Read(a,b);},&proof);
    ARMGT_CHECK(proof && kernel.inputs.textures.size()==(constant<0?3:2));
    const auto& words=kernel.inputs.flat_words;
    auto flat=[queue.device newBufferWithBytes:words.data() length:words.size()*sizeof(U)
                                       options:MTLResourceStorageModeShared];
    ARMGT_CHECK(flat);
    Resources bindings{MetalTessellationBuffer{flat,0,flat.length}};
    const auto pack=[](float r,float g,float b) {
        const auto c=[](float x,U bits) {
            return x ? (std::bit_cast<U>(x)-(112u<<23))>>(23u-bits) : 0u;
        };
        return c(r,6)|(c(g,6)<<11)|(c(b,5)<<22);
    };
    id<MTLTexture> output=nil;
    for (U slot=0;slot<kernel.inputs.textures.size();++slot) {
        const bool first=slot==1 && constant<0;
        auto desc=[MTLTextureDescriptor new];
        desc.textureType=mask?MTLTextureType3D:array?MTLTextureType2DArray:MTLTextureType2D;
        desc.pixelFormat=mask?MTLPixelFormatR8Unorm:MTLPixelFormatRG11B10Float;
        desc.width=slot?f.iw:f.w;
        desc.height=slot?f.ih:f.h;
        desc.depth=mask?f.d:1;
        desc.arrayLength=array?f.d:1;
        desc.storageMode=MTLStorageModeShared;
        desc.usage=slot?MTLTextureUsageShaderRead:MTLTextureUsageShaderWrite;
        auto t=[queue.device newTextureWithDescriptor:desc];
        ARMGT_CHECK(t);
        bindings.push_back(t);
        if (!slot) {
            output=t;
        } else if (mask) {
            std::vector<std::uint8_t> pixels(f.iw*f.ih*f.d,first?255:0);
            [t replaceRegion:MTLRegionMake3D(0,0,0,f.iw,f.ih,f.d) mipmapLevel:0 slice:0
                   withBytes:pixels.data() bytesPerRow:f.iw bytesPerImage:f.iw*f.ih];
        } else {
            std::vector<U> pixels(f.iw*f.ih);
            for (U z=0;z<f.d;++z) {
                for (U i=0;i<pixels.size();++i) {
                    pixels[i]=first?pack(i%f.iw<f.iw/2?4:8,0,0):pack(0,z<f.d/2?4:8,0);
                }
                [t replaceRegion:MTLRegionMake2D(0,0,f.iw,f.ih) mipmapLevel:0 slice:z
                     withBytes:pixels.data() bytesPerRow:f.iw*4 bytesPerImage:f.iw*f.ih*4];
            }
        }
    }
    const auto check=[&](float alpha) {
        auto* u=static_cast<U*>(flat.contents)+16;
        u[20]=std::bit_cast<U>(alpha);
        u[21]=std::bit_cast<U>(1-alpha);
        kernel.Run(queue,f.dispatch,bindings);
        if (mask) {
            std::vector<std::uint8_t> got(f.w*f.h*f.d,0xa5);
            [output getBytes:got.data() bytesPerRow:f.w bytesPerImage:f.w*f.h
                 fromRegion:MTLRegionMake3D(0,0,0,f.w,f.h,f.d) mipmapLevel:0 slice:0];
            const int expected=constant==0?0:int(std::lround(alpha*255));
            ARMGT_CHECK(std::ranges::all_of(got,[&](int v){return std::abs(expected-v)<=1;}));
            return;
        }
        std::vector<U> got(f.w*f.h);
        for (U z=0;z<f.d;++z) {
            [output getBytes:got.data() bytesPerRow:f.w*4 bytesPerImage:f.w*f.h*4
                 fromRegion:MTLRegionMake2D(0,0,f.w,f.h) mipmapLevel:0 slice:z];
            for (U i=0;i<got.size();++i) {
                const U x=i%f.w;
                float red=x<f.w/2?4:8;
                if (f.iw!=f.w && x+1==f.w/2) red=5;
                if (f.iw!=f.w && x==f.w/2) red=7;
                ARMGT_CHECK(got[i]==pack(alpha*red,(1-alpha)*(z<f.d/2?4:8),0));
            }
        }
    };
    check(.25f);
    check(.50f);
}

void VolumeScatter(id<MTLCommandQueue> queue, bool half, bool volume=false, bool zero_ramp=false)
    API_AVAILABLE(macos(14.0)) {
    scatter_test::Fixture f(half);
    if (volume) f.ShadowVolume(zero_ramp);
    // The short path requests mip 1 when the independent lighting term is 1.
    if (!half) f.guest.code[56]=(f.guest.code[56]&~511u) | 242u;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.volume_light = true},
                          [&](auto a, auto b) { return f.Read(a, b); }, &proof);
    ARMGT_CHECK(proof && proof->additional.size()==1 && kernel.inputs.textures.size()==(volume?7:6));
    const U w=f.words[100], h=f.words[101], d=f.words[102];
    const auto region=MTLRegionMake3D(0,0,0,w,h,d);
    const auto& words=kernel.inputs.flat_words;
    auto flat=[queue.device newBufferWithBytes:words.data() length:words.size()*sizeof(U)
                                        options:MTLResourceStorageModeShared];
    ARMGT_CHECK(flat);
    Resources bindings{MetalTessellationBuffer{flat,0,flat.length}};
    id<MTLTexture> outputs[2]={nil,nil};
    const auto pack=[](float r,float g,float b) {
        const auto c=[](float x,U bits) {
            return x ? (std::bit_cast<U>(x)-(112u<<23))>>(23u-bits) : 0u;
        };
        return c(r,6)|(c(g,6)<<11)|(c(b,5)<<22);
    };
    for(U slot=0;slot<kernel.inputs.textures.size();++slot) {
        const bool cube=slot==2 || slot==3;
        auto desc=[MTLTextureDescriptor new];
        desc.textureType=slot<2?MTLTextureType3D:cube?MTLTextureType2DArray:MTLTextureType2D;
        desc.pixelFormat=slot==5 ? MTLPixelFormatR16Float : MTLPixelFormatRG11B10Float;
        desc.width=slot<2?w:slot==5?16:64;
        desc.height=slot<2?h:slot==5?1:64;
        desc.depth=slot<2?d:1;
        desc.arrayLength=cube?6:1;
        desc.mipmapLevelCount=cube?2:1;
        if (slot==6) {
            desc.textureType=MTLTextureType3D;
            desc.pixelFormat=MTLPixelFormatR8Unorm;
            desc.width=w; desc.height=h; desc.depth=d;
        } else if (slot==5 && zero_ramp) {
            desc.pixelFormat=MTLPixelFormatR8Unorm;
            desc.width=1;
        }
        desc.storageMode=MTLStorageModeShared;
        desc.usage=slot<2?MTLTextureUsageShaderWrite:MTLTextureUsageShaderRead;
        id<MTLTexture> t=[queue.device newTextureWithDescriptor:desc];
        ARMGT_CHECK(t);
        bindings.push_back(t);
        if(slot<2) {
            outputs[slot]=t;
        } else if(slot==6) {
            std::vector<std::uint8_t> shadow(w*h*d,255);
            [t replaceRegion:region mipmapLevel:0 slice:0 withBytes:shadow.data()
                  bytesPerRow:w bytesPerImage:w*h];
        } else if(slot==5 && zero_ramp) {
            const std::uint8_t white = 255;
            [t replaceRegion:MTLRegionMake2D(0,0,1,1) mipmapLevel:0 withBytes:&white bytesPerRow:1];
        } else if(slot==5) {
            std::array<std::uint16_t,16> pixels{};
            pixels.fill(0x3800); // 0.5
            [t replaceRegion:MTLRegionMake2D(0,0,16,1) mipmapLevel:0
                   withBytes:pixels.data() bytesPerRow:32];
        } else {
            for(U level=0;level<desc.mipmapLevelCount;++level) {
                const auto len=64u>>level;
                const U value=slot==2 ? pack(level ? 2 : 1, 0, 0) :
                              slot==3 ? pack(0,level ? 4 : 3,0) : pack(5,6,7);
                const std::vector<U> pixels(len*len,value);
                for(U face=0;face<desc.arrayLength;++face) {
                    [t replaceRegion:MTLRegionMake2D(0,0,len,len) mipmapLevel:level slice:face
                           withBytes:pixels.data() bytesPerRow:len*4 bytesPerImage:len*len*4];
                }
            }
        }
    }
    const auto check=[&](U a,U b) {
        std::vector<U> result(w*h*d,0xffffffffu);
        for(auto t:outputs)
            [t replaceRegion:region mipmapLevel:0 slice:0 withBytes:result.data()
                      bytesPerRow:w*4 bytesPerImage:w*h*4];
        kernel.Run(queue,f.dispatch,bindings);
        for(U j=0;j<2;++j) {
            [outputs[j] getBytes:result.data() bytesPerRow:w*4 bytesPerImage:w*h*4
                      fromRegion:region mipmapLevel:0 slice:0];
            ARMGT_CHECK(std::ranges::all_of(result,[&](U v){return v==(j?b:a);}));
        }
    };
    U* u=static_cast<U*>(flat.contents)+16;
    const float ramp = zero_ramp ? 0.0f : 0.5f;
    check(pack(5,6,7),pack(1,3,ramp));
    u[64]=u[66]=std::bit_cast<U>(1.0f);
    check(pack(5,6,7),half ? pack(1,3,ramp):pack(2,4,ramp));
    if (volume) {
        std::vector<std::uint8_t> mask(w*h*d);
        id<MTLTexture> shadow=std::get<id<MTLTexture>>(bindings.back());
        [shadow replaceRegion:region mipmapLevel:0 slice:0 withBytes:mask.data()
                   bytesPerRow:w bytesPerImage:w*h];
    } else u[123]=0x94800000u;
    check(pack(5,6,7),half ? pack(1,3,0):pack(2,4,0));
    u[76]=0;
    check(pack(1,1,1),0);
}

void VolumeLight(id<MTLCommandQueue> queue, bool depth, bool zero_history) API_AVAILABLE(macos(14.0)) {
    light_test::Fixture f(depth, zero_history);
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.volume_light = true},
                          [&](auto a, auto b) { return f.Read(a, b); }, &proof);
    ARMGT_CHECK(proof && proof->additional.size() + 1 == 2);
    ARMGT_CHECK(proof->coverage.Covers(f.dispatch, {13, 11, 9}, kernel.inputs.flat_words, kernel.inputs.aux));
    for (U i = 1; i <= 2; ++i) {
        const auto& arg = kernel.layout.arguments[i];
        ARMGT_CHECK(arg.writable && !(arg.texture_usage & MTLTextureUsageShaderRead));
    }
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
    auto desc = [MTLTextureDescriptor new];
    desc.width = 13;
    desc.height = 11;
    desc.depth = 9;
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRG11B10Float;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> scatter = [queue.device newTextureWithDescriptor:desc];
    id<MTLTexture> transmit = [queue.device newTextureWithDescriptor:desc];
    id<MTLTexture> density = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(flat && scatter && transmit && density);
    const auto pack = [](float r, float g, float b) {
        const auto channel = [](float v, U bits) {
            return v ? (std::bit_cast<U>(v) - (112u << 23)) >> (23u - bits) : 0u;
        };
        return channel(r, 6) | (channel(g, 6) << 11) | (channel(b, 5) << 22);
    };
    using Pixels = std::array<U, 13 * 11 * 9>;
    Pixels light{}, attenuation{}, seed{};
    const auto region = MTLRegionMake3D(0, 0, 0, 13, 11, 9);
    const auto set = [&](id<MTLTexture> image, const Pixels& data) {
        [image replaceRegion:region mipmapLevel:0 slice:0 withBytes:data.data()
                 bytesPerRow:4 * 13 bytesPerImage:4 * 13 * 11];
    };
    seed.fill(pack(1.0f, 0.0625f, 0.5f));
    set(density, seed);
    Resources bindings{MetalTessellationBuffer{flat, 0, flat.length}, scatter, transmit, density};
    if (!zero_history) {
        id<MTLTexture> history = [queue.device newTextureWithDescriptor:desc];
        ARMGT_CHECK(history);
        for (U j = 0; j < seed.size(); ++j) {
            seed[j] = pack((j % 13 + 1) / 16.0f, (j / 13 % 11 + 1) / 16.0f, (j / 143 + 1) / 16.0f);
        }
        set(history, seed);
        bindings.push_back(history);
    }
    if (depth) {
        auto d2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                                     width:13 height:11 mipmapped:NO];
        d2.storageMode = MTLStorageModeShared;
        d2.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> depthMap = [queue.device newTextureWithDescriptor:d2];
        ARMGT_CHECK(depthMap);
        std::array<std::uint16_t, 13 * 11> levels{};
        constexpr std::array<std::uint16_t, 3> encoded{0x4000, 0x4200, 0x4400}; // 2, 3, 4
        for (U j = 0; j < levels.size(); ++j) levels[j] = encoded[j % 3];
        [depthMap replaceRegion:MTLRegionMake2D(0, 0, 13, 11) mipmapLevel:0
                      withBytes:levels.data() bytesPerRow:2 * 13];
        bindings.push_back(depthMap);
    }
    kernel.Run(queue, f.dispatch, bindings);
    [scatter getBytes:light.data() bytesPerRow:4 * 13 bytesPerImage:4 * 13 * 11
           fromRegion:region mipmapLevel:0 slice:0];
    [transmit getBytes:attenuation.data() bytesPerRow:4 * 13 bytesPerImage:4 * 13 * 11
            fromRegion:region mipmapLevel:0 slice:0];
    const auto filtered = [](U axis) { return (axis == 0 ? 1.0f : axis + 0.5f) / 16.0f; };
    for (U j = 0; j < light.size(); ++j) {
        const U z = j / 143;
        const bool tail = z >= (depth ? 4 + j % 143 % 3 : 6);
        const U sentinel = pack(0.25f, 0.5f, 0.75f);
        const U history = zero_history ? 0u : pack(filtered(j % 13), filtered(j / 13 % 11), filtered(z));
        ARMGT_CHECK(light[j] == (tail ? sentinel : pack((z + 1) / 16.0f, 0.5f, float(z))));
        ARMGT_CHECK(attenuation[j] == (tail ? sentinel : history));
    }
}

void VolumeSeed(id<MTLCommandQueue> queue, bool inclusive, bool reverse) API_AVAILABLE(macos(14.0)) {
    volume_test::Fixture f;
    if (inclusive) {
        --f.matrix[60];
        --f.matrix[61];
    }
    if (reverse) {
        f.matrix[1] ^= 1u << 20;
        f.matrix[3] = (10u << 28) | (19u << 20) | 0x32e;
    }
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.volume_seed = true},
                          [&](auto a, auto b) { return f.Read(a, b); }, &proof);
    ARMGT_CHECK(proof && proof->additional.size() + 1 == 1);
    ARMGT_CHECK(proof->coverage.Covers(f.dispatch, {13, 11, 9}, kernel.inputs.flat_words, kernel.inputs.aux));
    for (U i = 1; i <= 1; ++i) {
        const auto& arg = kernel.layout.arguments[i];
        ARMGT_CHECK(arg.writable && !(arg.texture_usage & MTLTextureUsageShaderRead));
    }
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
    auto desc = [MTLTextureDescriptor new];
    desc.width = 13;
    desc.height = 11;
    desc.depth = 9;
    desc.textureType = MTLTextureType3D;
    desc.pixelFormat = MTLPixelFormatRG11B10Float;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    id<MTLTexture> output = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(flat && output);
    kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, output});
    std::array<U, 13 * 11 * 9> actual{};
    [output getBytes:actual.data() bytesPerRow:4 * 13 bytesPerImage:4 * 13 * 11
          fromRegion:MTLRegionMake3D(0, 0, 0, 13, 11, 9) mipmapLevel:0 slice:0];
    // All nonzero gradient samples are exact positive normal values.
    const auto pack = [](float v, U mantissa) -> U {
        return v ? (std::bit_cast<U>(v) - (112u << 23)) >> (23u - mantissa) : 0u;
    };
    for (U z = 0; z < 9; ++z) {
        for (U y = 0; y < 11; ++y) {
            for (U x = 0; x < 13; ++x) {
                const U expected = pack((x + 0.5f) / 16, 6) | (pack((y + 0.5f) / 16, 6) << 11) |
                                   (pack(z / 16.0f, 5) << 22);
                ARMGT_CHECK(actual[(z * 11 + y) * 13 + x] == expected);
            }
        }
    }

    // Keep the seed output on the GPU as the next pass's source. Filtering
    // the X gradient predicts an exact midpoint, except at the positive X
    // edge where the neighbouring zero tap halves every channel.
    volume_filter_test::Fixture filter(/*reversed=*/inclusive);
    auto next = Compile(queue.device, filter.dispatch, filter.guest, {.volume_filter = true},
                        [&](auto a, auto b) { return filter.Read(a, b); });
    const auto& table = next.inputs.flat_words;
    auto params = [queue.device newBufferWithBytes:table.data() length:table.size() * sizeof(U)
                                           options:MTLResourceStorageModeShared];
    auto filtered = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(params && filtered);
    next.Run(queue, filter.dispatch, {MetalTessellationBuffer{params, 0, params.length}, filtered, output});
    [filtered getBytes:actual.data() bytesPerRow:4 * 13 bytesPerImage:4 * 13 * 11
            fromRegion:MTLRegionMake3D(0, 0, 0, 13, 11, 9) mipmapLevel:0 slice:0];
    for (U z = 0; z < 9; ++z) {
        for (U y = 0; y < 11; ++y) {
            for (U x = 0; x < 13; ++x) {
                const float scale = x < 12 ? 1.0f / 16 : 1.0f / 32;
                const U expected = pack((x < 12 ? x + 1.0f : 12.5f) * scale, 6) |
                                   (pack((y + 0.5f) * scale, 6) << 11) | (pack(z * scale, 5) << 22);
                ARMGT_CHECK(actual[(z * 11 + y) * 13 + x] == expected);
            }
        }
    }
}

void CubeConvolve(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    cube_convolve_test::Fixture f;
    for (U j = 0; j < 16; ++j) f.params[8 + 2 * j] = f.fp(j % 4 ? 0.25f : -0.25f);
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.cube_convolve = true},
                          [&](auto a, auto b) { return f.Read(a, b); });
    const auto& words = kernel.inputs.flat_words;
    ARMGT_CHECK(words.size() == 72);
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                width:64 height:64 mipmapped:NO];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = 6;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [queue.device newTextureWithDescriptor:d];
    d.mipmapLevelCount = 2;
    d.usage = MTLTextureUsageShaderRead;
    d.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue,
                                              MTLTextureSwizzleOne);
    id<MTLTexture> src = [queue.device newTextureWithDescriptor:d];
    ARMGT_CHECK(flat && src && dst);
    const auto packed = [](U face, U level, U delta) {
        const U n = 2 * face + 14 * level + delta;
        return ((14u << 6) + n) | (((14u << 6) + n + 3) << 11) | (((14u << 5) + n + 2) << 22);
    };
    // Two constant halves separated by exactly four mantissa steps. Sample
    // left once in every four taps, so both members of each pair matter.
    std::array<U, 64 * 64> pixels{};
    const auto region = MTLRegionMake2D(0, 0, 64, 64);
    for (U face = 0; face < 6; ++face)
        for (U level = 0; level <= 1; ++level) {
            const U n = 64u >> level;
            for (U i = 0; i < n * n; ++i) pixels[i] = packed(face, level, i % n >= n / 2 ? 4 : 0);
            [src replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:level slice:face withBytes:pixels.data()
                   bytesPerRow:4 * n bytesPerImage:4 * n * n];
        }
    constexpr U untouched = 0x71717171u;
    for (U taps : {1u, 2u, 16u})
        for (U level = 0; level <= 1; ++level) {
            auto* p = static_cast<U*>(flat.contents) + 28;
            p[0] = level ? 59 : 64;
            p[1] = level ? 47 : 64;
            p[5] = f.fp(float(level));
            p[43] = f.fp(float(taps));
            pixels.fill(untouched);
            for (U face = 0; face < 6; ++face)
                [dst replaceRegion:region mipmapLevel:0 slice:face withBytes:pixels.data()
                       bytesPerRow:4 * 64 bytesPerImage:4 * 64 * 64];
            kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, dst, src});
            for (U face = 0; face < 6; ++face) {
                [dst getBytes:pixels.data() bytesPerRow:4 * 64 bytesPerImage:4 * 64 * 64 fromRegion:region
                  mipmapLevel:0 slice:face];
                const auto color = packed(face, level, taps == 1 ? 0 : taps == 2 ? 2 : 3);
                for (U i = 0; i < pixels.size(); ++i)
                    ARMGT_CHECK(pixels[i] == (i % 64 < p[0] && i / 64 < p[1] ? color : untouched));
            }
        }
}

void CubeFilter(id<MTLCommandQueue> queue, bool small) API_AVAILABLE(macos(14.0)) {
    cube_filter_test::Fixture f;
    if (small) f.SmallTarget();
    const U extent = small ? 32 : 128;
    auto kernel =
        Compile(queue.device, f.dispatch, f.guest, {.cube_filter = true}, [&](auto a, auto b) { return f.Read(a, b); });
    ARMGT_CHECK(kernel.inputs.textures.size() == 2);
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data()
                                          length:words.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                width:256
                                                               height:256
                                                            mipmapped:YES];
    d.textureType = MTLTextureType2DArray;
    d.arrayLength = 6;
    d.storageMode = MTLStorageModeShared;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    d.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen, MTLTextureSwizzleBlue,
                                              MTLTextureSwizzleOne);
    id<MTLTexture> backing = [queue.device newTextureWithDescriptor:d];
    ARMGT_CHECK(flat && backing);
    auto source = kernel.inputs.textures[1];
    auto cube = MakeMetalDirectComputeCubeView(backing, source);
    ARMGT_CHECK(cube && cube.textureType == MTLTextureTypeCube && cube.mipmapLevelCount == 9);
    source.mips.resize(8);
    ARMGT_CHECK(!MakeMetalDirectComputeCubeView(backing, source));
    auto out = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                  width:extent
                                                                 height:extent
                                                              mipmapped:NO];
    out.textureType = MTLTextureType2DArray;
    out.arrayLength = 6;
    out.storageMode = MTLStorageModeShared;
    out.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [queue.device newTextureWithDescriptor:out];
    ARMGT_CHECK(dst);
    std::array<U, 6> expected{};
    // Fill each face and mip with a different dyadic value. All 32 taps
    // are at half-LOD positions, so interpolation and sums are exact.
    for (U face = 0; face < 6; ++face) {
        float r = 0, g = 0, b = 0;
        for (U level = 0; level <= 8; ++level) {
            const U dim = 256u >> level;
            const U value = ((15u << 6) + 2 * face + 4 * level) | (((15u << 6) + 2 * face + 2 * level) << 11) |
                            (((15u << 5) + face + 2 * level) << 22);
            std::vector<U> pixels(dim * dim, value);
            [backing replaceRegion:MTLRegionMake2D(0, 0, dim, dim)
                       mipmapLevel:level
                             slice:face
                         withBytes:pixels.data()
                       bytesPerRow:4 * dim
                     bytesPerImage:4 * dim * dim];
        }
        for (U tap = 0; tap < 32; ++tap) {
            const float lod = (tap % 8) + 0.5f;
            r += 1.0f + (2 * face + 4 * lod) / 64.0f;
            g += (1.0f + (2 * face + 2 * lod) / 64.0f) * ((tap & 1) ? 0.5f : 1.0f);
            b += (1.0f + (face + 2 * lod) / 32.0f) * ((tap & 1) ? 0.0f : 1.0f);
        }
        const auto pack = [](float sum, U bits) {
            int exponent = 0;
            const float mantissa = std::frexp(sum / 32, &exponent);
            return (U(exponent + 13) << bits) + U(std::nearbyint(std::ldexp(mantissa, bits + 1)));
        };
        expected[face] = pack(r, 6) | (pack(g, 6) << 11) | (pack(b, 5) << 22);
    }
    kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, dst, cube});
    std::vector<U> pixels(extent * extent);
    for (U face = 0; face < 6; ++face) {
        [dst getBytes:pixels.data()
              bytesPerRow:4 * extent
            bytesPerImage:4 * extent * extent
               fromRegion:MTLRegionMake2D(0, 0, extent, extent)
              mipmapLevel:0
                    slice:face];
        ARMGT_CHECK(std::ranges::all_of(pixels, [&](U p) { return p == expected[face]; }));
    }
}

void SkyFilter(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    cube_filter_test::Fixture f;
    f.SkyTarget();
    for (U tap = 0; tap < 32; ++tap) {
        for (U j = 0; j < 3; ++j) f.primary[54 + 4 * tap + j] = std::bit_cast<U>(1.0f);
        f.primary[57 + 4 * tap] = std::bit_cast<U>(3.5f + float(tap % 4));
    }
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.cube_filter = true},
                          [&](auto a, auto b) { return f.Read(a, b); });
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                         options:MTLResourceStorageModeShared];
    auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                width:64 height:64 mipmapped:YES];
    d.textureType = MTLTextureType2DArray;
    d.storageMode = MTLStorageModeShared;
    d.arrayLength = 6;
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> src = [queue.device newTextureWithDescriptor:d];
    d.width = d.height = 32;
    d.mipmapLevelCount = 1;
    d.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> dst = [queue.device newTextureWithDescriptor:d];
    ARMGT_CHECK(flat && src && dst && src.mipmapLevelCount == 7);
    const auto pack = [](U face, U red, U blue) {
        return ((14u << 6) + face + red) | (((14u << 6) + face + 48 - red) << 11) |
               (((14u << 5) + blue) << 22);
    };
    std::array<U, 64 * 64> pixels{};
    for (U face = 0; face < 6; ++face)
        for (U level = 0; level <= 6; ++level) {
            const U n = 64u >> level;
            pixels.fill(pack(face, 8 * level, 8 * std::min(4u, level)));
            [src replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:level slice:face withBytes:pixels.data()
                   bytesPerRow:4 * n bytesPerImage:4 * n * n];
        }
    kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, dst, src});
    for (U face = 0; face < 6; ++face) {
        [dst getBytes:pixels.data() bytesPerRow:4 * 32 bytesPerImage:4 * 32 * 32
           fromRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0 slice:face];
        // Mip 6.5 clamps at 6. Eight times mean LOD is 39, and blue
        // saturates at mip 4, yielding a mean mantissa of exactly 31.
        for (U i = 0; i < 32 * 32; ++i) ARMGT_CHECK(pixels[i] == pack(face, 39, 31));
    }
}

void CubeCopy(id<MTLCommandQueue> queue, U side) API_AVAILABLE(macos(14.0)) {
    cube_test::Fixture f;
    const bool sky = side != 256;
    if (sky) f.SkyCopy(side);
    for (U level : {0u, 3u, U(std::countr_zero(side))}) {
        f.table[17] = f.table[19] = level;
        auto kernel = Compile(queue.device, f.dispatch, f.guest, {.cube_copy = true},
                              [&](auto a, auto b) { return f.Read(a, b); });
        ARMGT_CHECK(kernel.inputs.textures.size() == 2);
        const U dim = side >> level;
        for (const auto& t : kernel.inputs.textures)
            ARMGT_CHECK(t.repack_11_11_10 == sky && t.mips[0].width == dim);
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                    width:dim
                                                                   height:dim
                                                                mipmapped:NO];
        d.textureType = MTLTextureType2DArray;
        d.arrayLength = 6;
        d.storageMode = MTLStorageModeShared;
        d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> src = [queue.device newTextureWithDescriptor:d];
        d.usage = MTLTextureUsageShaderWrite;
        id<MTLTexture> dst = [queue.device newTextureWithDescriptor:d];
        ARMGT_CHECK(dst && src);
        std::vector<U> pixels(dim * dim), expected(dim * dim * 6);
        for (U layer = 0; layer < 6; ++layer) {
            for (U k = 0; k < pixels.size(); ++k) {
                // Exercise exact packed values, subnormals, infinities and
                // NaNs. The guest's finite per-channel ceilings are 2, 4, 1.
                const U r = (k + 31 * layer) & 2047u, g = (13 * k + 487 * layer) & 2047u,
                        b = (91 * k + 127 * layer) & 1023u;
                pixels[k] = r | (g << 11) | (b << 22);
                const U red = r > (31u << 6) ? 0u : std::min(r, 16u << 6);
                const U green = g > (31u << 6) ? 0u : std::min(g, 17u << 6);
                const U blue = b > (31u << 5) ? 0u : std::min(b, 15u << 5);
                expected[layer * pixels.size() + k] = red | (green << 11) | (blue << 22);
            }
            [src replaceRegion:MTLRegionMake2D(0, 0, dim, dim)
                   mipmapLevel:0
                         slice:layer
                     withBytes:pixels.data()
                   bytesPerRow:4 * dim
                 bytesPerImage:4 * dim * dim];
        }
        kernel.Run(queue, f.dispatch, {dst, src});
        for (U layer = 0; layer < 6; ++layer) {
            [dst getBytes:pixels.data()
                  bytesPerRow:4 * dim
                bytesPerImage:4 * dim * dim
                   fromRegion:MTLRegionMake2D(0, 0, dim, dim)
                  mipmapLevel:0
                        slice:layer];
            ARMGT_CHECK(std::equal(pixels.begin(), pixels.end(), expected.begin() + layer * pixels.size()));
        }
    }
}

void MipTail(id<MTLCommandQueue> queue, bool reversed) API_AVAILABLE(macos(14.0)) {
    tail_test::Fixture f;
    if (reversed) f.ReversePackedLayout();
    auto kernel =
        Compile(queue.device, f.dispatch, f.guest, {.mip_tail = true}, [&](auto a, auto b) { return f.Read(a, b); });
    ARMGT_CHECK(kernel.inputs.textures.size() == 7);
    for (const auto& t : kernel.inputs.textures) ARMGT_CHECK(t.repack_11_11_10 == reversed);
    Resources resources;
    id<MTLTexture> tex[7];
    for (U j = 0; j < 7; ++j) {
        const U dim = j == 6 ? 64 : 32u >> j;
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                    width:dim
                                                                   height:dim
                                                                mipmapped:NO];
        d.usage = j == 6 ? MTLTextureUsageShaderRead : MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModeShared;
        tex[j] = [queue.device newTextureWithDescriptor:d];
        ARMGT_CHECK(tex[j]);
        resources.emplace_back(tex[j]);
    }
    // One exponent per input plane makes every intermediate a sum of
    // integer significands divided by a power of four. Keep that numerator
    // exact through the last mip, rounding only the image stores.
    std::vector<U> data(64 * 64);
    std::vector<std::array<U, 3>> sums(data.size());
    for (U exponent : {0u, 1u, 15u, 30u}) {
        for (U i = 0; i < data.size(); ++i) {
            data[i] = 0;
            for (U c = 0; c < 3; ++c) {
                const U width = c == 2 ? 5 : 6;
                const U x = (i * 983u + c * 179u) % 1009u;
                const U m = x % ((1u << width) - 1);
                sums[i][c] = m;
                data[i] |= ((exponent << width) + m) << (11 * c);
            }
        }
        [tex[6] replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:data.data() bytesPerRow:256];
        kernel.Run(queue, f.dispatch, resources);
        for (U j = 0; j < 6; ++j) {
            const U dim = 32u >> j, denominator = 4u << (2 * j);
            std::vector<U> out(dim * dim);
            [tex[j] getBytes:out.data() bytesPerRow:dim * 4 fromRegion:MTLRegionMake2D(0, 0, dim, dim) mipmapLevel:0];
            for (U i = 0; i < out.size(); ++i) {
                const U start = (i / dim) * dim * 4 + (i % dim) * 2;
                U expected = 0;
                for (U c = 0; c < 3; ++c) {
                    const U width = c == 2 ? 5 : 6;
                    const U sum =
                        sums[start][c] + sums[start + 1][c] + sums[start + dim * 2][c] + sums[start + dim * 2 + 1][c];
                    sums[i][c] = sum;
                    const U twice = 2 * (sum % denominator);
                    U m = sum / denominator;
                    if (twice > denominator || (twice == denominator && (m & 1))) ++m;
                    expected |= ((exponent << width) + m) << (11 * c);
                }
                ARMGT_CHECK(out[i] == expected);
            }
        }
    }
}

void MipTailRg16(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    tail_test::Fixture f;
    f.SharedRg16Layout();
    auto kernel =
        Compile(queue.device, f.dispatch, f.guest, {.mip_tail = true}, [&](auto a, auto b) { return f.Read(a, b); });
    ARMGT_CHECK(kernel.inputs.textures.size() == 7);
    Resources resources;
    id<MTLTexture> tex[7];
    for (U j = 0; j < 7; ++j) {
        const auto& t = kernel.inputs.textures[j];
        ARMGT_CHECK(t.format == MetalGuestTextureFormat::Rg16Float && t.mips.size() == 1);
        const auto dim = t.mips.front().width;
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG16Float
                                                                    width:dim height:dim mipmapped:NO];
        d.usage = j == 6 ? MTLTextureUsageShaderRead : MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModeShared;
        tex[j] = [queue.device newTextureWithDescriptor:d];
        ARMGT_CHECK(tex[j]);
        resources.emplace_back(tex[j]);
    }
    // One sign and exponent per channel. Sum the original significands for
    // every output to catch any intermediate rounding or unsigned conversion.
    std::vector<U> data(64 * 64);
    for (U exponent : {0u, 1u, 15u, 30u}) {
        const U base = (exponent << 10) | (exponent << 26) | 0x80000000u;
        for (U i = 0; i < data.size(); ++i)
            data[i] = base | ((i * 983u) % 1021u) | (((i * 827u + 179u) % 1019u) << 16);
        [tex[6] replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:data.data() bytesPerRow:256];
        kernel.Run(queue, f.dispatch, resources);
        for (U j = 0; j < 6; ++j) {
            const U dim = 32u >> j, size = 2u << j, count = size * size;
            std::vector<U> out(dim * dim);
            [tex[j] getBytes:out.data() bytesPerRow:dim * 4 fromRegion:MTLRegionMake2D(0, 0, dim, dim) mipmapLevel:0];
            for (U i = 0; i < out.size(); ++i) {
                const U start = size * ((i / dim) * 64 + i % dim);
                U expected = base;
                for (U shift : {0u, 16u}) {
                    U sum = 0;
                    for (U y = 0; y < size; ++y)
                        for (U x = 0; x < size; ++x) sum += (data[start + 64 * y + x] >> shift) & 1023;
                    U m = sum / count;
                    const U twice = 2 * (sum % count);
                    if (twice > count || (twice == count && (m & 1))) ++m;
                    expected |= m << shift;
                }
                ARMGT_CHECK(out[i] == expected);
            }
        }
    }
}

void Reduction(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    wave_test::Fixture f;
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.wave_reduction = true},
                          [&](auto a, auto b) { return f.Read(a, b); });
    const auto texture = [&](MTLPixelFormat fmt, MTLTextureUsage usage) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:8 height:8 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = usage;
        return [queue.device newTextureWithDescriptor:desc];
    };
    auto src = texture(MTLPixelFormatRG11B10Float, MTLTextureUsageShaderRead);
    auto dst = texture(MTLPixelFormatRG11B10Float, MTLTextureUsageShaderWrite);
    auto params = [queue.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ARMGT_CHECK(src && dst && params);
    std::array<U, 64> pixels{};
    for (U i = 0; i < pixels.size(); ++i)
        pixels[i] = (960u + i) | ((1023u - i) << 11) | ((480u + i % 32) << 22);
    [src replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:32];
    for (U limit : {8u, 3u, 0u, 7u}) {
        U* constants = static_cast<U*>(params.contents);
        constants[0] = std::bit_cast<U>(1.f);
        constants[1] = std::bit_cast<U>(0.5f);
        constants[2] = limit;
        constants[3] = 0;
        kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{params, 0, params.length}, dst, src});
        std::array<U, 64> out{};
        [dst getBytes:out.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        for (U i = 0; i < 64; ++i) {
            U expected = 0;
            // Each active component is in [1,2). Recover and sum exact
            // significands, then round the 2- or 4-tap result to nearest even.
            for (U c = 0; c < 3; ++c) {
                const U width = c == 2 ? 5 : 6;
                U sum = 0, taps = 0;
                for (U other : {i, i ^ 1u, i ^ 8u, i ^ 9u}) {
                    if (i % 8 >= limit || other % 8 >= limit) continue;
                    sum += (pixels[other] >> (11 * c)) & ((1u << width) - 1u);
                    ++taps;
                }
                if (!taps) continue;
                U fraction = sum / taps;
                if (2 * (sum % taps) > taps || (2 * (sum % taps) == taps && (fraction & 1u))) ++fraction;
                expected |= (((taps == 4 ? 17u : 16u) << width) + fraction) << (11 * c);
            }
            ARMGT_CHECK(out[i] == expected);
        }
    }
}

void StructuredRecords(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    record_test::Fixture f;
    constexpr U sentinel = 0xada0ffffu;
    f.aux[22] |= 0xa500u; // V# padding, not the high address
    f.table[2] = 37;     // first store enables lanes [0,37)
    f.aux[23] = 51;      // tail loads read zero
    f.table[6] = 60;     // physical destination has additional sentinel records
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {},
                          [&](auto a, auto b) { return f.Read(a, b); });
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                          options:MTLResourceStorageModeShared];
    std::array<U, 64*3> src{};
    std::array<U, 64*2> aux{};
    for (U i=0; i<src.size(); ++i) src[i] = 0x34000000u + i;
    for (U i=0; i<aux.size(); ++i) aux[i] = 0x57000000u + i;
    auto first = [queue.device newBufferWithBytes:src.data() length:sizeof(src) options:MTLResourceStorageModeShared];
    auto second = [queue.device newBufferWithBytes:aux.data() length:sizeof(aux) options:MTLResourceStorageModeShared];
    auto dst = [queue.device newBufferWithLength:64 * 5 * sizeof(U) options:MTLResourceStorageModeShared];
    ARMGT_CHECK(flat && first && second && dst && kernel.inputs.guest_buffers.size()==3);
    auto* out = static_cast<U*>(dst.contents);
    std::fill_n(out, 64*5, sentinel);
    const auto& buffers = kernel.inputs.guest_buffers;
    kernel.Run(queue, f.dispatch, {
        MetalTessellationBuffer{flat, 0, flat.length},
        MetalTessellationBuffer{first, 0, first.length, false, buffers[0].byte_size},
        MetalTessellationBuffer{second, 0, second.length, false, buffers[1].byte_size},
        MetalTessellationBuffer{dst, 0, dst.length, false, buffers[2].byte_size}});
    for (U i=0; i<64; ++i) {
        ARMGT_CHECK(out[5*i] == (i<37 ? src[3*i+1] : sentinel));
        ARMGT_CHECK(out[5*i+1] == (i<37 ? src[3*i+2] : sentinel));
        ARMGT_CHECK(out[5*i+2] == (i<37 ? aux[2*i] : sentinel));
        ARMGT_CHECK(out[5*i+3] == (i<37 ? aux[2*i+1] : sentinel));
        // The last scalar store must use the restored EXEC and clamped bound.
        ARMGT_CHECK(out[5*i+4] == (i>=60 ? sentinel : i<51 ? aux[2*i] : 0u));
    }
}

void WaveOverwrite(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    wave_test::HalfSize f;
    std::optional<MetalDirectComputeOverwrite> proof;
    auto kernel = Compile(
        queue.device, f.dispatch, f.guest, {.wave_reduction = true}, [&](auto a, auto b) { return f.Read(a, b); },
        &proof);
    ARMGT_CHECK(proof && proof->coverage.Covers(f.dispatch, {8, 8, 1}, {}, {}));
    const auto tex = [&](U dim, MTLTextureUsage usage) {
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                    width:dim
                                                                   height:dim
                                                                mipmapped:NO];
        d.usage = usage;
        d.storageMode = MTLStorageModeShared;
        return [queue.device newTextureWithDescriptor:d];
    };
    auto src = tex(16, MTLTextureUsageShaderRead);
    auto dst = tex(8, MTLTextureUsageShaderWrite);
    auto params = [queue.device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    ARMGT_CHECK(src && dst && params);
    std::array<U, 256> data{};
    data.fill(960u | (960u << 11) | (480u << 22)); // RGB = (1,1,1)
    [src replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:data.data() bytesPerRow:64];
    std::array<U, 64> out{};
    for (auto [width, height] : {std::pair{8u, 8u}, std::pair{7u, 3u}, std::pair{0u, 0u}, std::pair{1u, 6u}}) {
        auto* p = static_cast<U*>(params.contents);
        p[0] = std::bit_cast<U>(1.f);
        p[1] = std::bit_cast<U>(0.5f);
        p[2] = width * 2;
        p[3] = height * 2;
        out.fill(0xdeadbeefu);
        [dst replaceRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0 withBytes:out.data() bytesPerRow:32];
        kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{params, 0, params.length}, dst, src});
        [dst getBytes:out.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        constexpr U four = 1088u | (1088u << 11) | (544u << 22);
        for (U i = 0; i < 64; ++i) ARMGT_CHECK(out[i] == (i % 8 < width && i / 8 < height ? four : 0u));
    }
}

void Fill(id<MTLCommandQueue> queue, bool coverage) API_AVAILABLE(macos(14.0)) {
    // Synthetic kernel. A scalar buffer supplies the value and logical count.
    // The destination has a shorter physical range than the Metal allocation.
    constexpr U capacity = 101;
    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0xc1;
    dispatch.pgm_rsrc2 = 0x90;
    dispatch.group_count = {1, 1, 1};
    dispatch.workgroup_size = {256, 1, 1};
    dispatch.user_data = {0x20000, 0x4ce00, capacity, 0x18024004,
                          0x40000, 0x10db00, 1, 0x20077fac};
    const MetalGuestShader guest{{
        0xc2450500u, // s_buffer_load_dwordx2 s[10:11], s[4:7], 0
        0x8f098808u, // s_lshl_b32 s9, s8, 8
        0x4a000009u, // v_add_i32 v0, vcc, s9, v0
        0xbf8c0000u, // s_waitcnt
        0x7da8000bu, // v_cmpx_gt_u32 s11, v0
        0x7e02020au, // v_mov_b32 v1, s10
        0xe0102000u, 0x80000100u, // buffer_store_format_x v1, v0, s[0:3], 0 idxen
        0xbf810000u}, 1};
    auto kernel = Compile(queue.device, dispatch, guest, {.store_coverage = coverage});
    const auto& buffers = kernel.inputs.guest_buffers;
    ARMGT_CHECK(buffers.size() == (coverage ? 3 : 2) && buffers[0].address == 0x40000 && buffers[0].byte_size == 8);
    ARMGT_CHECK(buffers[1].address == 0x20000 && buffers[1].byte_size == capacity * sizeof(U));
    auto params = [queue.device newBufferWithLength:8 options:MTLResourceStorageModeShared];
    auto output = [queue.device newBufferWithLength:512 options:MTLResourceStorageModeShared];
    auto mask = [queue.device newBufferWithLength:512 options:MTLResourceStorageModeShared];
    ARMGT_CHECK(params && output && mask);
    Resources values{
        MetalTessellationBuffer{params, 0, params.length},
        MetalTessellationBuffer{output, 0, output.length, false, buffers[1].byte_size}};
    if (coverage) values.emplace_back(MetalTessellationBuffer{mask, 0, mask.length, false, buffers[2].byte_size});
    constexpr U sentinel = 0x1e7ea5edu;
    auto* actual = static_cast<U*>(output.contents);
    for (U count : {0u, 37u, capacity, 255u}) {
        const U value = 0xbeef0000u | count;
        static_cast<U*>(params.contents)[0] = value;
        static_cast<U*>(params.contents)[1] = count;
        std::fill_n(actual, 128, sentinel);
        auto* bits = static_cast<U*>(mask.contents);
        std::fill_n(bits, 128, 0);
        kernel.Run(queue, dispatch, values);
        for (U i = 0; i < 128; ++i) {
            const bool written = i < std::min(count, capacity);
            ARMGT_CHECK(actual[i] == (written ? value : sentinel));
            if (coverage) ARMGT_CHECK(bits[i] == (written ? ~0u : 0u));
        }
    }
}

void ClearRed(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    // A full zero store with an R8_UINT descriptor writes only the red channel.
    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0xc1;
    dispatch.pgm_rsrc2 = (8u << 1) | (1u << 11);
    dispatch.workgroup_size = {8, 8, 1};
    dispatch.group_count = {1, 1, 1};
    dispatch.user_data = {0x200, (1u << 20) | (4u << 26), 7u | (7u << 14), 0x90800004};
    const MetalGuestShader guest{{
        0x7da80085u, // v_cmpx_gt_u32 5, v0
        0x7e040280u, 0x7e060280u, 0x7e080280u, 0x7e0a0280u, // zero v[2:5]
        0xf0200f00u, 0x00000200u, // image_store v[2:5], v[0:1], s[0:7] dmask:xyzw
        0xbf810000u}, 3};
    auto kernel = Compile(queue.device, dispatch, guest);
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Uint
                                                                  width:8 height:8 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderWrite;
    auto dst = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(dst);
    std::array<std::uint8_t, 64> data{};
    data.fill(0xd7);
    const auto region = MTLRegionMake2D(0, 0, 8, 8);
    [dst replaceRegion:region mipmapLevel:0 withBytes:data.data() bytesPerRow:8];
    kernel.Run(queue, dispatch, {dst});
    [dst getBytes:data.data() bytesPerRow:8 fromRegion:region mipmapLevel:0];
    for (U i = 0; i < data.size(); ++i) ARMGT_CHECK(data[i] == (i % 8 < 5 ? 0 : 0xd7));
}

template<class Pixel>
void LinearDepth(id<MTLCommandQueue> queue, bool retained = false) API_AVAILABLE(macos(14.0)) {
    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0x2c0042;
    dispatch.pgm_rsrc2 = 0x984;
    dispatch.workgroup_size = {8, 8, 1};
    dispatch.group_count = {1, 1, 1};
    dispatch.user_data = {0x80000, 0};
    constexpr float scale = -3.105f, bias = 3.106f;
    constexpr bool narrow = std::is_same_v<Pixel, _Float16>;
    const std::array<U, 18 + narrow> table{
        0x10000, 0x1c400000, 7u | (7u << 14), 0x90000004, 0, 0, 0, 0,
        0x20000, narrow ? 0x1c200000u : 0x1c400000u, 7u | (7u << 14),
        narrow ? 0x90e30004u : 0x90800004u, 0, 0, 0, 0,
        std::bit_cast<U>(scale), std::bit_cast<U>(bias)};
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == dispatch.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    MetalGuestShader guest{{
        0xc0c20100u, 0xc0c60108u, 0xc04a0110u, 0xbf8c0000u, // read two images and coefficients
        0xf0000100u, 0x10300u, 0x7e080215u, 0xbf8c0000u, // load v3, move bias to v4
        0x3e080614u, // v_mac_f32 v4, s20, v3
        0x7e065504u, // v_rcp_f32 v3, v4
        0x7e040280u, 0xf0240100u, 0x30300u, 0xbf810000u}, 4};
    if constexpr (narrow) {
        guest.code[10] = 0x7e040216u; // v2 = s22 selects level zero
        guest.code.insert(guest.code.begin() + 3, 0xc00b0112u); // s22 = table[18]
    }
    auto kernel = Compile(queue.device, dispatch, guest, {.linear_depth = true}, read);
    const auto& images = kernel.inputs.textures;
    ARMGT_CHECK(images.size() == 2 && images[0].mips.size() == 1);
    ARMGT_CHECK(images[0].format == (narrow ? MetalGuestTextureFormat::R16Float : MetalGuestTextureFormat::R32Float));
    const auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithBytes:words.data() length:words.size() * sizeof(U)
                                           options:MTLResourceStorageModeShared];
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                  width:8 height:8 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if constexpr (narrow) desc.pixelFormat = MTLPixelFormatR16Float;
    auto dst = [queue.device newTextureWithDescriptor:desc];
    std::array<float, 64> z{};
    std::array<Pixel, 64> result{};
    const auto region = MTLRegionMake2D(0, 0, 8, 8);
    id<MTLTexture> src = nil;
    if (retained) {
        // Exercise the same read-only depth view used for a GPU-owned attachment.
        desc.pixelFormat = MTLPixelFormatDepth32Float;
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        auto depth = [queue.device newTextureWithDescriptor:desc];
        ARMGT_CHECK(depth);
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.depthAttachment.texture = depth;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
        pass.depthAttachment.clearDepth = 0.25;
        auto commands = [queue commandBuffer];
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];
        ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
        src = MakeGuestColorSampleView(depth, images[1], 0);
        z.fill(0.25f);
    } else {
        desc.pixelFormat = MTLPixelFormatR32Float;
        src = [queue.device newTextureWithDescriptor:desc];
        for (U i = 0; i < z.size(); ++i) z[i] = float(i) / 63.f;
        [src replaceRegion:region mipmapLevel:0 withBytes:z.data() bytesPerRow:32];
    }
    ARMGT_CHECK(flat && src && dst);
    kernel.Run(queue, dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, dst, src});
    [dst getBytes:result.data() bytesPerRow:8 * sizeof(Pixel) fromRegion:region mipmapLevel:0];
    for (U i = 0; i < z.size(); ++i) {
        volatile float product = scale * z[i];
        volatile float sum = product + bias;
        // An implicit float texture store can truncate a binary16 result on Apple GPUs.
        using Bits = std::conditional_t<narrow, std::uint16_t, U>;
        ARMGT_CHECK(std::bit_cast<Bits>(result[i]) == std::bit_cast<Bits>(Pixel(1.f / sum)));
    }
}

void DepthCoverage(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    depth_test::Fixture f;
    std::optional<MetalDirectComputeOverwrite> proof;
    const auto read = [&](auto a, auto b) { return f.Read(a, b); };
    auto kernel = Compile(queue.device, f.dispatch, f.guest, {.linear_depth = true, .depth_coverage = true},
                          read, &proof);
    ARMGT_CHECK(proof && proof->coverage.inclusive_bounds);
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                  width:32 height:32 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    auto src = [queue.device newTextureWithDescriptor:desc];
    desc.pixelFormat = MTLPixelFormatR16Float;
    desc.width = 15;
    desc.height = 13;
    desc.usage = MTLTextureUsageShaderWrite;
    auto dst = [queue.device newTextureWithDescriptor:desc];
    auto& words = kernel.inputs.flat_words;
    auto flat = [queue.device newBufferWithLength:words.size() * sizeof(U) options:MTLResourceStorageModeShared];
    ARMGT_CHECK(src && dst && flat);
    std::array<float, 32 * 32> z{};
    for (U i = 0; i < z.size(); ++i) z[i] = float(1u << (i % 5));
    [src replaceRegion:MTLRegionMake2D(0, 0, 32, 32) mipmapLevel:0 withBytes:z.data() bytesPerRow:128];
    const auto region = MTLRegionMake2D(0, 0, 15, 13);
    const auto bounds = *proof->coverage.inclusive_bounds;
    for (auto [x, y] : std::array<std::pair<U, U>, 6>{{{14, 12}, {13, 12}, {14, 11}, {7, 5}, {~0u, 0}, {15, 15}}}) {
        words[bounds[0]] = x;
        words[bounds[1]] = y;
        std::memcpy(flat.contents, words.data(), words.size() * sizeof(U));
        std::array<_Float16, 15 * 13> out{};
        out.fill(-1.f);
        [dst replaceRegion:region mipmapLevel:0 withBytes:out.data() bytesPerRow:30];
        kernel.Run(queue, f.dispatch, {MetalTessellationBuffer{flat, 0, flat.length}, dst, src});
        [dst getBytes:out.data() bytesPerRow:30 fromRegion:region mipmapLevel:0];
        bool full = true;
        for (U j = 0; j < out.size(); ++j) {
            const bool hit = int(j % 15) <= std::int32_t(x) && int(j / 15) <= std::int32_t(y);
            ARMGT_CHECK(out[j] == (hit ? 1.f / z[(j / 15) * 32 + j % 15] : -1.f));
            full &= hit;
        }
        ARMGT_CHECK(proof->coverage.Covers(f.dispatch, {15, 13, 1}, words, kernel.inputs.aux) == full);
    }
}

MetalGuestShader FilterProgram(U phase) {
    // Phase zero puts the first sample halfway outside each edge.
    return MetalGuestShader{{
        0xbeea0380u | phase, // s106 = phase
        0xd2860002u, 256u | (130u << 9) | (106u << 18),
        0xd2860003u, 257u | (130u << 9) | (106u << 18),
        0x7e040d02u, 0x7e060d03u, // unsigned coordinates to floats
        0xc1000100u, // load both image descriptors
        0xbe9003ffu, 0x8036u, 0x92118c8cu, 0x8f1294a5u, 0xbe930380u, // pixel-space sampler
        0xbf8c0000u, 0xf09c0f00u, 0x820402u, // sample v[4:7]
        0xbf8c0000u, 0xf0200f00u, 0x400u, 0xbf810000u}, 5};
}

void FilterMip(id<MTLCommandQueue> queue, U phase, U packed = 0, bool rg = false) API_AVAILABLE(macos(14.0)) {
    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0x2c0085;
    dispatch.pgm_rsrc2 = 0x984;
    dispatch.workgroup_size = {8, 8, 1};
    dispatch.group_count = {1, 1, 1};
    dispatch.user_data = {0x80000, 0};
    std::array<U, 16> table{
        0x10000, 0x1cc00000, 15u | (15u << 14), 0x90e11fac, 0, 0, 0, 0,
        0x10000, 0x1cc00000, 15u | (15u << 14), 0x90e10fac, 0, 0, 0, 0};
    if (rg) {
        table[1] = table[9] = 0x1c500000;
        table[3] = 0x90e1102c;
        table[11] = 0x90e1002c;
    }
    if (packed) {
        table[0] = 0x20000;
        table[2] = 7u | (7u << 14);
        table[1] = table[9] = (7u << 26) | (packed << 20);
        table[3] = table[11] = packed == 6 ? 0x90d003ac : 0x90d0032e;
    }
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == dispatch.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    const auto guest = FilterProgram(phase);
    auto kernel = Compile(queue.device, dispatch, guest, {.filtered_mips = true}, read);
    const auto& images = kernel.inputs.textures;
    ARMGT_CHECK(images.size() == 2 && images[0].mips.size() == 1 && images[1].mips.size() == 1);
    ARMGT_CHECK(images[0].mips[0].width == 8 && images[1].mips[0].width == 16);
    auto texture = [&](U width, MTLTextureUsage usage) {
        const auto fmt = rg ? MTLPixelFormatRG16Float : packed ? MTLPixelFormatRG11B10Float : MTLPixelFormatRGBA16Float;
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                      width:width height:width mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = usage;
        return [queue.device newTextureWithDescriptor:desc];
    };
    auto src = texture(16, MTLTextureUsageShaderRead);
    auto dst = texture(8, MTLTextureUsageShaderWrite);
    ARMGT_CHECK(src && dst);
    if (packed) {
        // Each component averages adjacent representable values. Compare
        // exact packed bits for quarter steps, ties, and subnormals.
        ARMGT_CHECK(phase == 1 && images[0].repack_11_11_10 == (packed == 7));
        std::array<U, 16 * 16> data{};
        std::array<U, 8 * 8> result{}, expected{};
        for (U i = 0; i < result.size(); ++i) {
            const U j = (i / 8) * 32 + (i % 8) * 2;
            const U n = (i / 2) % 5;
            constexpr std::array<U, 4> exponents{0, 1, 15, 30};
            const U e = exponents[(i / 4) % 4];
            for (U c = 0; c < 3; ++c) {
                const U mantissa = c == 2 ? 5 : 6;
                const U base = (e << mantissa) + (i + 7 * c) % ((1u << mantissa) - 1u);
                for (U k = 0; k < 4; ++k) data[j + k / 2 * 16 + k % 2] |= (base + U(k < n)) << (11 * c);
                expected[i] |= (base + U(n > 2 || (n == 2 && (base & 1u)))) << (11 * c);
            }
        }
        [src replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:data.data() bytesPerRow:64];
        kernel.Run(queue, dispatch, {dst, src});
        [dst getBytes:result.data() bytesPerRow:32 fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
        ARMGT_CHECK(result == expected);
        return;
    }
    const U channels = rg ? 2 : 4;
    std::array<_Float16, 16 * 16 * 4> data{};
    std::array<_Float16, 8 * 8 * 4> result{};
    for (U i = 0; i < data.size(); ++i) data[i] = float((i * 983u) % 1009u) / 1009.f - (rg ? 0.5f : 0.f);
    [src replaceRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0 withBytes:data.data() bytesPerRow:32 * channels];
    kernel.Run(queue, dispatch, {dst, src});
    [dst getBytes:result.data() bytesPerRow:16 * channels fromRegion:MTLRegionMake2D(0, 0, 8, 8) mipmapLevel:0];
    for (U i = 0; i < 64 * channels; ++i) {
        const int x = int((i / channels) % 8 * 2 + phase);
        const int y = int(i / (8 * channels) * 2 + phase);
        auto tap = [&](int a, int b) {
            return a < 0 || b < 0 ? 0.f : float(data[(16 * b + a) * channels + i % channels]);
        };
        const float top = tap(x - 1, y - 1) + tap(x, y - 1);
        const float bottom = tap(x - 1, y) + tap(x, y);
        ARMGT_CHECK(result[i] == _Float16((top + bottom) * 0.25f));
    }
}

void FilterArrayLayers(id<MTLCommandQueue> queue, bool reversed) API_AVAILABLE(macos(14.0)) {
    constexpr U side = 256, reduced = side / 2, layers = 6, stride = side * side * sizeof(U);
    constexpr U base = 0x1000000;
    const MetalColorSurface surface{
        .address = base, .width = side, .height = side, .pitch = side, .order = MetalColorOrder::Rgba,
        .encoding = MetalColorEncoding::Rg11b10Float, .tiling = MetalColorTiling::RenderTiled,
        .tile_mode_index = 13, .guest_storage_pixels = side * side, .repack_11_11_10 = reversed,
        .slices = {0, layers}};
    ARMGT_CHECK(surface.GuestSliceBytes() == stride);

    // A retained color array has a different exact RGB power of two in
    // each channel of each slice. A copy or wrong slice cannot pass as a view.
    auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float
                                                                  width:side height:side mipmapped:NO];
    desc.textureType = MTLTextureType2DArray;
    desc.arrayLength = layers;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    auto array = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(array);
    array.label = @"Direct compute retained HDR layers";
    auto commands = [queue commandBuffer];
    commands.label = @"Initialize six packed HDR slices";
    for (U i = 0; i < layers; ++i) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto color = pass.colorAttachments[0];
        color.texture = array;
        color.slice = i;
        color.loadAction = MTLLoadActionClear;
        color.storeAction = MTLStoreActionStore;
        color.clearColor = MTLClearColorMake(1u << i, 4u << i, 16u << i, 1);
        auto encoder = [commands renderCommandEncoderWithDescriptor:pass];
        [encoder endEncoding];
    }
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);

    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0x2c00c5;
    dispatch.pgm_rsrc2 = 0x984;
    dispatch.workgroup_size = {8, 8, 1};
    dispatch.group_count = {reduced / 8, reduced / 8, 1};
    dispatch.user_data = {0x80000, 0};
    const U format = reversed ? 0x1c700000 : 0x1c600000;
    const U layout = reversed ? 0x90d0032e : 0x90d003ac;
    const std::array<U, 16> table{
        0x20000, format, (reduced - 1) | ((reduced - 1) << 14), layout, 0, 0, 0, 0,
        base >> 8, format, (side - 1) | ((side - 1) << 14), layout, 0, 0, 0, 0};
    const MetalShaderInputReader read = [&](std::uint64_t address, std::span<std::byte> bytes) {
        ARMGT_CHECK(address == dispatch.user_data[0] && bytes.size() == sizeof(table));
        std::memcpy(bytes.data(), table.data(), bytes.size());
        return true;
    };
    auto guest = FilterProgram(1);
    // Extend the single-group filter to the full surface with global X/Y.
    guest.code.insert(guest.code.begin(), {0x8f6a8302u, 0x4a00006au, 0x8f6a8303u, 0x4a02026au});
    auto kernel = Compile(queue.device, dispatch, guest, {.filtered_mips = true}, read);
    ARMGT_CHECK(kernel.inputs.textures.size() == 2 && kernel.layout.arguments.size() == 2);
    const auto& binding = kernel.layout.arguments[1];
    ARMGT_CHECK(binding.kind == MetalTessellationResourceKind::StorageTexture && !binding.writable);
    const auto& source = kernel.inputs.textures[1];
    ARMGT_CHECK(source.address == base && source.repack_11_11_10 == reversed);
    desc.textureType = MTLTextureType2D;
    desc.arrayLength = 1;
    desc.width = desc.height = reduced;
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderWrite;
    auto dst = [queue.device newTextureWithDescriptor:desc];
    ARMGT_CHECK(dst);
    dst.label = @"Direct compute filtered HDR slice";
    std::vector<U> result(reduced * reduced);
    for (U i = 0; i < layers; ++i) {
        auto image = source;
        image.address += i * stride;
        auto view = MakeDirectStorageLayer(array, surface, image);
        ARMGT_CHECK(view && view.parentTexture == array && view.parentRelativeSlice == i);
        ARMGT_CHECK(view.textureType == MTLTextureType2D && view.arrayLength == 1 && view.mipmapLevelCount == 1);
        view.label = [NSString stringWithFormat:@"Direct compute HDR slice %u", i];
        kernel.Run(queue, dispatch, {dst, view});
        [dst getBytes:result.data() bytesPerRow:reduced * sizeof(U)
           fromRegion:MTLRegionMake2D(0, 0, reduced, reduced) mipmapLevel:0];
        const U expected = ((15u + i) << 6) | ((17u + i) << 17) | ((19u + i) << 27);
        ARMGT_CHECK(std::ranges::all_of(result, [&](U word) { return word == expected; }));
    }
    auto bad = source;
    bad.mips[0].pitch_blocks += 8;
    ARMGT_CHECK(!MakeDirectStorageLayer(array, surface, bad));
    bad = source;
    bad.address += 256;
    ARMGT_CHECK(!MakeDirectStorageLayer(array, surface, bad));
    bad = source;
    bad.address += layers * stride;
    ARMGT_CHECK(!MakeDirectStorageLayer(array, surface, bad));
    bad = source;
    bad.repack_11_11_10 = !reversed;
    ARMGT_CHECK(!MakeDirectStorageLayer(array, surface, bad));
    bad = source;
    bad.mips[0].width -= 8;
    ARMGT_CHECK(!MakeDirectStorageLayer(array, surface, bad));
}

void CopyMip(id<MTLCommandQueue> queue) API_AVAILABLE(macos(14.0)) {
    // Copy the top-left 8x8 texels from source mip zero into destination
    // mip one. Leave the entire destination base level untouched.
    MetalGuestComputeDispatch dispatch{};
    dispatch.shader_address = 0x10000;
    dispatch.pgm_rsrc1 = 0xc1;
    dispatch.pgm_rsrc2 = (16u << 1) | (1u << 11);
    dispatch.workgroup_size = {8, 8, 1};
    dispatch.group_count = {1, 1, 1};
    for (auto i : {0u, 8u}) {
        dispatch.user_data[i] = i ? 0x400 : 0x200;
        dispatch.user_data[i + 1] = (4u << 20) | (7u << 26);
        dispatch.user_data[i + 2] = 15u | (15u << 14);
        dispatch.user_data[i + 3] = 0x90810004u;
    }
    const MetalGuestShader guest{{
        0xf0000100u, 0x00000300u, // image_load v3, v[0:1], s[0:7] dmask:x
        0x7e040281u,              // v_mov_b32 v2, 1
        0xbf8c0000u,              // s_waitcnt
        0xf0240100u, 0x00020300u, // image_store_mip v3, v[0:2], s[8:15] dmask:x
        0xbf810000u}, 2};
    auto kernel = Compile(queue.device, dispatch, guest);
    const auto& images = kernel.inputs.textures;
    ARMGT_CHECK(images.size() == 2 && images[0].address == 0x40000 && images[1].address == 0x20000);
    const auto texture = [&](MTLTextureUsage usage) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                      width:16 height:16 mipmapped:YES];
        desc.mipmapLevelCount = 2;
        desc.storageMode = MTLStorageModeShared;
        desc.usage = usage;
        return [queue.device newTextureWithDescriptor:desc];
    };
    auto src = texture(MTLTextureUsageShaderRead);
    auto dst = texture(MTLTextureUsageShaderWrite);
    ARMGT_CHECK(src && dst);
    std::array<float, 256> data{}, result{};
    for (U i = 0; i < data.size(); ++i) data[i] = float(i + 1);
    result.fill(-1.f);
    const auto base = MTLRegionMake2D(0, 0, 16, 16);
    const auto mip = MTLRegionMake2D(0, 0, 8, 8);
    [src replaceRegion:base mipmapLevel:0 withBytes:data.data() bytesPerRow:64];
    [dst replaceRegion:base mipmapLevel:0 withBytes:result.data() bytesPerRow:64];
    [dst replaceRegion:mip mipmapLevel:1 withBytes:result.data() bytesPerRow:32];
    kernel.Run(queue, dispatch, {dst, src});
    [dst getBytes:result.data() bytesPerRow:64 fromRegion:base mipmapLevel:0];
    for (float value : result) ARMGT_CHECK(value == -1.f);
    [dst getBytes:result.data() bytesPerRow:32 fromRegion:mip mipmapLevel:1];
    for (U i = 0; i < 64; ++i) ARMGT_CHECK(result[i] == data[(i / 8) * 16 + (i % 8)]);
}
} // namespace

int main() {
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            auto device = MTLCreateSystemDefaultDevice();
            if (!device) return 77;
            auto queue = [device newCommandQueue];
            ARMGT_CHECK(queue);
            RowReduce(queue);
            for (auto shape : {weighted_test::Shape::Plane,weighted_test::Shape::Array,
                               weighted_test::Shape::Volume}) {
                for (bool resize : {false,true}) WeightedImages(queue,shape,resize);
            }
            WeightedImages(queue,weighted_test::Shape::Volume,true,0);
            WeightedImages(queue,weighted_test::Shape::Volume,true,1);
            VolumeScatter(queue, false);
            VolumeScatter(queue, true);
            VolumeScatter(queue, false, true);
            VolumeScatter(queue, false, true, true);
            for (bool depth : {false, true}) {
                VolumeLight(queue, depth, false);
                VolumeLight(queue, depth, true);
            }
            for (bool reverse : {false, true}) {
                VolumeSeed(queue, false, reverse);
                VolumeSeed(queue, true, reverse);
            }
            StructuredRecords(queue);
            Reduction(queue);
            CubeConvolve(queue);
            CubeFilter(queue, false);
            CubeFilter(queue, true);
            SkyFilter(queue);
            CubeCopy(queue, 256);
            CubeCopy(queue, 64);
            CubeCopy(queue, 128);
            MipTail(queue, false);
            MipTail(queue, true);
            MipTailRg16(queue);
            WaveOverwrite(queue);
            Fill(queue, false);
            Fill(queue, true);
            ClearRed(queue);
            CopyMip(queue);
            FilterMip(queue, 0);
            FilterMip(queue, 1);
            FilterMip(queue, 1, 6);
            FilterMip(queue, 1, 7);
            FilterMip(queue, 1, 0, true);
            FilterArrayLayers(queue, false);
            FilterArrayLayers(queue, true);
            DepthCoverage(queue);
            LinearDepth<float>(queue);
            LinearDepth<_Float16>(queue);
            LinearDepth<_Float16>(queue, true);
            return 0;
        }
        return 77;
    }
}
