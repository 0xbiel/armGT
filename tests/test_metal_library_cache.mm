#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_compile_profile.h"
#include "metal_msl_library.h"
#include "metal_raster_shader.h"
#include "armgt/metal_stage_payload.hpp"
#include "test_check.hpp"

#include <array>
#include <chrono>
#include <filesystem>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits.h>
#include <thread>

using namespace armgt;

namespace {
bool RunTool(NSString* command, NSArray<NSString*>* args) {
    NSTask* task = [NSTask new];
    task.executableURL = [NSURL fileURLWithPath:command];
    task.arguments = args;
    if (![task launchAndReturnError:nullptr]) return false;
    [task waitUntilExit];
    return task.terminationStatus == 0;
}

const std::string source = std::string(4099, ' ') + R"(
        #include <metal_stdlib>
        kernel void first(device uint* dest [[buffer(0)]]) { dest[0] = 123; }
        kernel void second(device uint* dest [[buffer(0)]]) { dest[0] = 456; }
    )";

void WriteStageCache(const std::filesystem::path& directory, bool packed = false) {
    std::ofstream out(directory / (packed ? "armgt_spirv_msl_v2.bin" : "armgt_spirv_msl_v1.bin"),
                      std::ios::binary);
    const auto write = [&](const auto& value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    write(packed ? 0x4D534C32u : 0x4D534C31u);
    for (const auto kind : {9u, 2u, 3u}) {
        // The metadata record contains arbitrary bytes. Its binding table
        // must be skipped to reach the shader that follows.
        auto text = kind == 9 ? std::string("not a shader") : source;
        if (kind == 2) text = "#include <metal_stdlib>\nfragment float4 first() {return float4(0.0f);}";
        const bool compressed = packed && kind == 3;
        if (compressed) {
            const auto block = stage_payload::PackSource(text);
            ARMGT_CHECK(!block.empty());
            text.assign(reinterpret_cast<const char*>(block.data()), block.size());
        }
        write(std::array<std::uint64_t, 2>{kind, 0});
        write(std::array<std::uint32_t, 6>{2, kind << 24, 5,
              static_cast<std::uint32_t>(text.size()), 1, 0});
        out.put(compressed ? 4 : 0);
        out << "first" << text;
        write(std::array<char, 28>{});
    }
    ARMGT_CHECK(out.good());
}

void CheckKernel(id<MTLDevice> device, id<MTLComputePipelineState> pipeline, std::uint32_t expected) {
    ARMGT_CHECK(pipeline);
    auto output = [device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    auto queue = [device newCommandQueue];
    auto commands = [queue commandBuffer];
    auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:output offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    ARMGT_CHECK(commands.status == MTLCommandBufferStatusCompleted);
    ARMGT_CHECK(*static_cast<std::uint32_t*>(output.contents) == expected);
}

void CheckComputeWarmup(id<MTLDevice> device, const std::filesystem::path& directory) {
    using namespace std::chrono_literals;
    OpenMetalSpirvMslCache(directory);
    std::atomic_uint foreground{1};
    MetalFunctionCache cache;
    cache.OpenWarmList(directory);
    const MetalMslSource first{source, "first"};
    cache.WarmComputePipelinesAsync(device, &foreground);
    ARMGT_CHECK(!cache.FindWarmComputePipeline(device, first).state);
    foreground.store(0);
    const auto deadline = std::chrono::steady_clock::now() + 10s;
    while (!cache.FindWarmComputePipeline(device, first).state && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(2ms);
    }
    auto warm = cache.FindWarmComputePipeline(device, first);
    ARMGT_CHECK(warm.state && warm.reflection && warm.reflection.bindings.count == 1);
    CheckKernel(device, warm.state, 123);
    ARMGT_CHECK(!cache.FindWarmComputePipeline(device, {source, "second"}).state);
    ARMGT_CHECK(!cache.FindWarmComputePipeline(device, {source + " ", "first"}).state);
    ARMGT_CHECK(!cache.FindWarmComputePipeline(nil, first).state);
    cache.Clear();
    ARMGT_CHECK(!cache.FindWarmComputePipeline(device, first).state);
    // Clearing while the worker yields to foreground work must also terminate.
    foreground.store(1);
    cache.WarmComputePipelinesAsync(device, &foreground);
    cache.Clear();
    OpenMetalSpirvMslCache({});
}

void CheckLibrary(id<MTLDevice> device, const std::filesystem::path& directory, bool expect_offline) {
    MetalFunctionCache cache;
    cache.OpenWarmList(directory);
    std::string error;
    CompileProfile().precompiled.store(0);
    for (const char* entry : {"first", "second"}) {
        auto function = cache.Get(device, {source, entry}, "cache test", error);
        ARMGT_CHECK(function && error.empty());
        auto pipeline = [device newComputePipelineStateWithFunction:function error:nullptr];
        CheckKernel(device, pipeline, entry[0] == 'f' ? 123 : 456);
    }
    ARMGT_CHECK(CompileProfile().precompiled.load() == (expect_offline ? 2 : 0));
    if (expect_offline) {
        // Keep the functions alive while checking their backing files. A race
        // can use more shader libraries than the app's open-file limit.
        for (const auto& entry : std::filesystem::directory_iterator("/dev/fd")) {
            const int fd = std::stoi(entry.path().filename().string());
            char path[PATH_MAX];
            if (fcntl(fd, F_GETPATH, path) == -1) continue;
            const std::filesystem::path file(path);
            if (file.extension() == ".metallib") {
                ARMGT_CHECK(file.parent_path().parent_path().filename() != directory.filename());
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        ARMGT_CHECK(argc == 2);
        if (@available(macOS 15.0, *)) {
            auto device = MTLCreateSystemDefaultDevice();
            if (!device || !RunTool(@"/usr/bin/xcrun", @[@"--find", @"metal"])) return 77;
            unsetenv("ARMGT_METAL_MATH_MODE");
            unsetenv("ARMGT_MSL_CONSTANT_BUFFERS");
            unsetenv("ARMGT_PRECOMPILED_MSL");
            NSString* tmp = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
            const std::filesystem::path directory{tmp.fileSystemRepresentation};
            CheckLibrary(device, directory, false);
            auto args = @[[NSString stringWithUTF8String:argv[1]], tmp];
            ARMGT_CHECK(RunTool(@"/usr/bin/env", [@[@"python3"] arrayByAddingObjectsFromArray:args]));
            CheckLibrary(device, directory, true);
            const auto warm = directory / "armgt_msl_warm_v1.bin";
            std::filesystem::remove(warm);
            setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
            CheckLibrary(device, directory, true);
            ARMGT_CHECK(!std::filesystem::exists(warm));
            unsetenv("ARMGT_STAGE_CACHE_MIB");
            setenv("ARMGT_PRECOMPILED_MSL", "0", 1);
            CheckLibrary(device, directory, false);
            unsetenv("ARMGT_PRECOMPILED_MSL");
            std::filesystem::remove_all(directory / "armgt_metallib_31_safe_v1");
            std::filesystem::create_directory(directory / "armgt_metallib_31_safe_v1");
            CheckLibrary(device, directory, false);
            // Simulate compaction removing a shader from the recent list.
            std::ofstream(directory / "armgt_msl_warm_v1.bin", std::ios::binary) << "M0WM";
            WriteStageCache(directory);
            ARMGT_CHECK(RunTool(@"/usr/bin/env",
                                @[@"python3", args[0], tmp, @"--include-stage-cache"]));
            CheckComputeWarmup(device, directory);
            CheckLibrary(device, directory, true);
            // Budgeted stages are also usable without a separate warm list.
            std::filesystem::remove(warm);
            std::filesystem::remove(directory / "armgt_spirv_msl_v1.bin");
            std::filesystem::remove_all(directory / "armgt_metallib_31_safe_v1");
            WriteStageCache(directory, true);
            const auto libraries = directory / "armgt_metallib_31_safe_v1";
            // A newly encountered compute specialization can be in the stage
            // cache before the offline library builder has seen it.
            std::filesystem::create_directory(libraries);
            setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
            CheckComputeWarmup(device, directory);
            ARMGT_CHECK(std::filesystem::is_empty(libraries) && !std::filesystem::exists(warm));
            unsetenv("ARMGT_STAGE_CACHE_MIB");
            // Compute stages can block dispatch even with async drawing. Select them
            // by the serialized stage kind and skip the unrelated warm list.
            std::ofstream(warm, std::ios::binary) << "unrelated";
            ARMGT_CHECK(RunTool(@"/usr/bin/env", @[@"python3", args[0], tmp, @"--compute-only"]));
            ARMGT_CHECK(std::distance(std::filesystem::directory_iterator(libraries),
                                      std::filesystem::directory_iterator{}) == 1);
            std::filesystem::remove(warm);
            setenv("ARMGT_STAGE_CACHE_MIB", "1", 1);
            CheckComputeWarmup(device, directory);
            ARMGT_CHECK(!std::filesystem::exists(warm));
            unsetenv("ARMGT_STAGE_CACHE_MIB");
            CheckLibrary(device, directory, true);
            ARMGT_CHECK(RunTool(@"/usr/bin/env",
                                @[@"python3", args[0], tmp, @"--include-stage-cache"]));
            ARMGT_CHECK(std::distance(std::filesystem::directory_iterator(libraries),
                                      std::filesystem::directory_iterator{}) == 2);
            CheckLibrary(device, directory, true);
            std::filesystem::remove_all(directory);
            return 0;
        }
        return 77;
    }
}
