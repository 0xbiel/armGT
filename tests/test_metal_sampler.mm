#include "metal_guest_texture_upload.h"
#include "test_check.hpp"
#include "armgt/metal_shader_reduction.hpp"
#include "metal_spirv_compiler.h"
#include <spirv-tools/libspirv.hpp>
#include <cmath>

#include <array>

namespace {

void CheckFragmentReduction(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLTexture> image) {
    // The Garage shader uses this ordinary 2D implicit-LOD instruction with separate image and sampler bindings.
    const std::string assembly = R"(
        OpCapability Shader
        OpMemoryModel Logical GLSL450
        OpEntryPoint Fragment %main "main" %uv %output %image %state
        OpExecutionMode %main OriginUpperLeft
        OpDecorate %uv Location 0
        OpDecorate %output Location 0
        OpDecorate %image DescriptorSet 0
        OpDecorate %image Binding 1
        OpDecorate %state DescriptorSet 0
        OpDecorate %state Binding 4
        %void = OpTypeVoid
        %func = OpTypeFunction %void
        %float = OpTypeFloat 32
        %zero = OpConstant %float 0
        %vec2 = OpTypeVector %float 2
        %vec4 = OpTypeVector %float 4
        %tex = OpTypeImage %float 2D 0 0 0 1 Unknown
        %sampler = OpTypeSampler
        %sampled = OpTypeSampledImage %tex
        %in = OpTypePointer Input %vec2
        %out = OpTypePointer Output %vec4
        %ptex = OpTypePointer UniformConstant %tex
        %psamp = OpTypePointer UniformConstant %sampler
        %uv = OpVariable %in Input
        %output = OpVariable %out Output
        %image = OpVariable %ptex UniformConstant
        %state = OpVariable %psamp UniformConstant
        %main = OpFunction %void None %func
        %entry = OpLabel
        %coords = OpLoad %vec2 %uv
        %t = OpLoad %tex %image
        %s = OpLoad %sampler %state
        %pair = OpSampledImage %sampled %t %s
        %sample = OpImageSampleImplicitLod %vec4 %pair %coords
        OpStore %output %sample
        OpReturn
        OpFunctionEnd
    )";
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::vector<std::uint32_t> original;
    ARMGT_CHECK(tools.Assemble(assembly, &original));
    ARMGT_CHECK(armgt::MetalSamplerUsesOnly2DImages(original, 0, 4));
    ARMGT_CHECK(!armgt::MetalSamplerUsesOnly2DImages(original, 0, 4, true));
    constexpr std::array clamp_words{0x3aa7e556u, 0u, 0u, 0u};
    ARMGT_CHECK(!armgt::DecodeMetalGuestSampler(clamp_words, false));
    const auto flat_sampler = armgt::DecodeMetalGuestSampler(clamp_words, false, true);
    ARMGT_CHECK(flat_sampler && flat_sampler->address[0] == armgt::MetalGuestClamp::Border &&
                flat_sampler->address[1] == armgt::MetalGuestClamp::Edge);
    auto volume_assembly = assembly;
    volume_assembly.replace(volume_assembly.find("Image %float 2D"), 15, "Image %float 3D");
    std::vector<std::uint32_t> volume_code;
    ARMGT_CHECK(tools.Assemble(volume_assembly, &volume_code) && !armgt::MetalSamplerUsesOnly2DImages(volume_code, 0, 4));
    NSError* error = nil;
    auto vertex = [device newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct Out { float4 position [[position]]; float2 uv [[user(locn0)]]; };
        vertex Out front(uint id [[vertex_id]], constant packed_float3& sample [[buffer(0)]]) {
            float2 screen = float2(id == 1 ? 4 : 0, id == 2 ? 4 : 0);
            return {float4(screen.x - 1, 1 - screen.y, 0, 1), sample.xy + (screen - 0.5f) * sample.z};
        })" options:nil error:&error];
    ARMGT_CHECK(vertex);
    auto output = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                    width:2 height:2 mipmapped:NO];
    output.storageMode = MTLStorageModeShared;
    output.usage = MTLTextureUsageRenderTarget;
    auto pixels = [device newTextureWithDescriptor:output];
    std::string detail;
    const auto lod_state = armgt::DecodeMetalGuestSampler(std::array{0u, 0xfff000u, 1u << 26, 0u}, false);
    auto lod_sampler = armgt::MakeGuestSampler(device, *lod_state, detail);
    constexpr auto filters = (1u << 20) | (1u << 22) | (2u << 26);
    for (auto mode : {1u, 2u}) {
        for (auto clamp : {0xfff000u, 0x1001u, 0x3de678f8u}) {
            const auto guest = armgt::DecodeMetalGuestSampler(std::array{mode << 29, clamp, filters, 0u}, false);
            auto code = original;
            ARMGT_CHECK(guest && armgt::EmulateMetalSamplerReduction(code, 0, 4, *guest));
            auto compiler = armgt::MetalSpirvCompiler::Create(code, SpvExecutionModelFragment, "reduction", detail);
            ARMGT_CHECK(compiler);
            const auto source = compiler->Compile();
            ARMGT_CHECK(source);
            auto fragment = [device newLibraryWithSource:@(source->source.c_str()) options:nil error:&error];
            auto desc = [MTLRenderPipelineDescriptor new];
            desc.colorAttachments[0].pixelFormat = pixels.pixelFormat;
            desc.vertexFunction = [vertex newFunctionWithName:@"front"];
            desc.fragmentFunction = [fragment newFunctionWithName:@(source->entry_point.c_str())];
            auto pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
            ARMGT_CHECK(fragment && pipeline);
            const auto sample = [&](std::array<float, 3> coordinates, float minimum, float maximum) {
                auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = pixels;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                auto command = [queue commandBuffer];
                auto encoder = [command renderCommandEncoderWithDescriptor:pass];
                [encoder setRenderPipelineState:pipeline];
                [encoder setVertexBytes:coordinates.data() length:sizeof(coordinates) atIndex:0];
                [encoder setFragmentTexture:image atIndex:0];
                [encoder setFragmentSamplerState:lod_sampler atIndex:0];
                [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [encoder endEncoding];
                [command commit];
                [command waitUntilCompleted];
                std::array<float, 4> pixel;
                [pixels getBytes:pixel.data() bytesPerRow:sizeof(pixel) fromRegion:MTLRegionMake2D(0, 0, 1, 1)
                     mipmapLevel:0];
                ARMGT_CHECK(command.status == MTLCommandBufferStatusCompleted && pixel[0] == (mode == 1 ? minimum : maximum));
            };
            if (clamp == 0xfff000u) {
                sample({0.375f, 0.375f, 0.25f}, 0.125f, 0.125f);
                sample({0.375f + 1.f / 4096, 0.375f, 0.25f}, 0.125f, 0.125f);
                sample({0.375f + 1.f / 1024, 0.375f, 0.25f}, 0.125f, 0.25f);
                sample({-0.5f, 0.375f, 0.25f}, 0.125f, 0.25f);
                sample({0.5f, 0.5f, 0.25f}, 0.125f, 1.0f);
                sample({0.5f, 0.5f, std::sqrt(2.f) / 4}, 0.0625f, 1.0f);
                sample({0.5f, 0.5f, 0.5f}, 0.0625f, 0.75f);
            } else if (clamp == 0x1001u) {
                sample({0.5f, 0.5f, 0.25f}, 0.0625f, 1.0f);
            } else {
                sample({0.5f, 0.5f, 0.25f}, 0.5f, 0.5f);
            }
        }
    }
    auto mixed_assembly = assembly;
    mixed_assembly.insert(mixed_assembly.find("OpStore"), "%second = OpImageSampleExplicitLod %vec4 %pair %coords Lod %zero\n");
    std::vector<std::uint32_t> mixed;
    ARMGT_CHECK(tools.Assemble(mixed_assembly, &mixed));
    auto first = mixed;
    const auto guest = armgt::DecodeMetalGuestSampler(std::array{1u << 29, 0xfff000u, filters, 0u}, false);
    ARMGT_CHECK(guest && !armgt::EmulateMetalSamplerReduction(mixed, 0, 4, *guest) && mixed == first);
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        ARMGT_CHECK(device && queue);
        NSError* error = nil;
        auto library = [device newLibraryWithSource:@R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void sample_center(texture2d<float> image [[texture(0)]], sampler state [[sampler(0)]],
                                      device float& result [[buffer(0)]]) {
                result = image.sample(state, float2(0.5), level(0.5)).r;
            })" options:nil error:&error];
        auto pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"sample_center"]
                                                              error:&error];
        ARMGT_CHECK(pipeline);
        auto descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                                                              width:4 height:4 mipmapped:YES];
        descriptor.storageMode = MTLStorageModeShared;
        descriptor.usage = MTLTextureUsageShaderRead;
        auto image = [device newTextureWithDescriptor:descriptor];
        auto result = [device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        ARMGT_CHECK(image && result);
        std::array<float, 16> base{};
        base[5] = 0.125f;
        base[6] = 0.25f;
        base[9] = 0.5f;
        base[10] = 1.0f;
        constexpr std::array mip{0.0625f, 0.25f, 0.5f, 0.75f};
        constexpr float last = 0.5f;
        [image replaceRegion:MTLRegionMake2D(0, 0, 4, 4) mipmapLevel:0 withBytes:base.data() bytesPerRow:16];
        [image replaceRegion:MTLRegionMake2D(0, 0, 2, 2) mipmapLevel:1 withBytes:mip.data() bytesPerRow:8];
        [image replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:2 withBytes:&last bytesPerRow:4];
        CheckFragmentReduction(device, queue, image);
        const auto sample = [&](id<MTLSamplerState> sampler) {
            ARMGT_CHECK(sampler);
            auto command = [queue commandBuffer];
            auto encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setTexture:image atIndex:0];
            [encoder setSamplerState:sampler atIndex:0];
            [encoder setBuffer:result offset:0 atIndex:0];
            [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [encoder endEncoding];
            [command commit];
            [command waitUntilCompleted];
            ARMGT_CHECK(command.status == MTLCommandBufferStatusCompleted);
            return *static_cast<const float*>(result.contents);
        };
        std::string detail;
        const auto make = [&](const std::array<std::uint32_t, 4>& words) {
            auto decoded = armgt::DecodeMetalGuestSampler(words, false);
            ARMGT_CHECK(decoded);
            detail.clear();
            return armgt::MakeGuestSampler(device, *decoded, detail);
        };

        // The captured Garage point filter selects one texel of mip zero under either reduction.
        ARMGT_CHECK(sample(make({0x3c800000u, 0x3c800000u, 0u, 0u})) == 1.0f);
        ARMGT_CHECK(sample(make({2u << 29, 0x3c800000u, 0u, 0u})) == 1.0f);
        constexpr auto linear = (1u << 20) | (1u << 22) | (2u << 26);
        ARMGT_CHECK(sample(make({0u, 0xfff000u, linear, 0u})) == 0.4296875f);
        // GT7 uses a bias of -1. Every macOS has to accept it, including those without sampler bias.
        ARMGT_CHECK(sample(make({0u, 0xfff000u, linear | 0x3f00u, 0u})) > 0.0f && detail.empty());
        bool supports_reduction = false;
        if (@available(macOS 26.0, *)) supports_reduction = [device supportsFamily:MTLGPUFamilyApple10];
        for (const auto mode : {1u, 2u}) {
            auto state = make({mode << 29, 0xfff000u, linear, 0u});
            if (supports_reduction) {
                ARMGT_CHECK(sample(state) == (mode == 1 ? 0.0625f : 1.0f));
            } else {
                ARMGT_CHECK(!state && detail.find("Apple10") != std::string::npos);
            }
        }
        // This captured trilinear minimum descriptor clamps the small fixture to its last mip.
        auto garage = make({0x358e0000u, 0x3de678f8u, 0x3a524c00u, 0x3f800000u});
        if (supports_reduction) {
            ARMGT_CHECK(sample(garage) == last);
        } else {
            ARMGT_CHECK(!garage && detail.find("Apple10") != std::string::npos);
        }
    }
}
