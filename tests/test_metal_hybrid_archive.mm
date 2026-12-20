#include "metal_pipeline_archives.h"
#include "test_check.hpp"
#include "metal_msl_library.h"
#include <filesystem>

int main() {
    @autoreleasepool {
        const std::string original = "texture2d_array<uint> fs_img0 [[texture(0)]]; "
            "spvDepthCast(fs_img0).sample_compare(s, xy, i, d); spvDepthCast(fs_img0).sample_compare(s, uv, i, d);";
        auto mixed = original + " fs_img0.read(xy, i);";
        auto before = mixed;
        armgt::NormalizeMetalFragmentSource(mixed);
        ARMGT_CHECK(mixed == before);
        auto depth = original;
        armgt::NormalizeMetalFragmentSource(depth);
        armgt::NormalizeMetalFragmentSource(depth);
        ARMGT_CHECK(depth == "depth2d_array<float> fs_img0 [[texture(0)]]; "
                    "fs_img0.sample_compare(s, xy, i, d); fs_img0.sample_compare(s, uv, i, d);");
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        auto dir = std::filesystem::temp_directory_path() / NSUUID.UUID.UUIDString.UTF8String;
        auto library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 vs(uint i [[vertex_id]]) { return float4(float(i),0,0,1); }\n"
            "fragment float4 fs() { return float4(1); }" options:nil error:nullptr];
        ARMGT_CHECK(library);
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.vertexFunction = [library newFunctionWithName:@"vs"];
        desc.fragmentFunction = [library newFunctionWithName:@"fs"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        auto block = [device newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:nullptr];
        ARMGT_CHECK(block && [block addRenderPipelineFunctionsWithDescriptor:desc error:nullptr]);
        auto build = [&](armgt::MetalPipelineArchives& view) {
            ARMGT_CHECK(view.Render(device, desc, MTLPipelineOptionNone, nullptr, nullptr));
            ARMGT_CHECK(!desc.binaryArchives.count);
        };
        {
            armgt::MetalPipelineArchives session;
            session.Open(device, dir);
            armgt::MetalPipelineArchives view(block, &session);
            build(view);
            ARMGT_CHECK(view.Hits() == 1 && session.Hits() == 1);
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            build(view);
            ARMGT_CHECK(view.Misses() == 1 && session.Misses() == 1);
            session.Flush();
        }
        // A catalog miss must have reached the persistent session writer.
        {
            armgt::MetalPipelineArchives session;
            session.Open(device, dir);
            armgt::MetalPipelineArchives view(block, &session);
            build(view);
            ARMGT_CHECK(view.Hits() == 1 && session.Hits() == 1);
        }
        std::filesystem::remove_all(dir);
    }
}
