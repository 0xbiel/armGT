#include "metal_direct_signal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace armgt::metal {
namespace {

constexpr char kernel[] = R"msl(
#include <metal_stdlib>
using namespace metal;

inline void record_signal(float3 rgb, float3 center, device atomic_uint* counts) {
    const float3 finite = select(float3(0.0f), rgb, isfinite(rgb));
    const float peak = max(finite.r, max(finite.g, finite.b));
    const uint samples = simd_sum(1u);
    const uint nonblack = simd_sum(uint(peak > 0.0f));
    const uint lit = simd_sum(uint(peak >= 0.03125f));
    const uint nonfinite = simd_sum(uint(!all(isfinite(rgb))));
    const float3 reference = select(float3(0.0f), center, isfinite(center));
    const uint varied = simd_sum(uint(any(abs(finite - reference) > 1.0f / 1024.0f)));
    const uint bright = simd_sum(uint(peak >= 16.0f));
    const uint cyan = simd_sum(uint(min(finite.g, finite.b) >= max(4.0f, finite.r * 4.0f)));
    if (simd_is_first()) {
        atomic_fetch_add_explicit(counts, samples, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 1, nonblack, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 2, lit, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 3, nonfinite, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 4, varied, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 5, bright, memory_order_relaxed);
        atomic_fetch_add_explicit(counts + 6, cyan, memory_order_relaxed);
    }
}

kernel void direct_signal(texture2d<float, access::read> source [[texture(0)]],
                          device atomic_uint* counts [[buffer(0)]],
                          uint2 pos [[thread_position_in_grid]],
                          uint2 grid [[threads_per_grid]]) {
    const uint2 size(source.get_width(), source.get_height());
    const uint2 xy = ((2u * pos + 1u) * size) / (2u * grid);
    record_signal(source.read(xy).rgb, source.read(size / 2u).rgb, counts);
}

kernel void direct_volume_signal(texture3d<float, access::read> source [[texture(0)]],
                                 device atomic_uint* counts [[buffer(0)]],
                                 uint3 pos [[thread_position_in_grid]],
                                 uint3 grid [[threads_per_grid]]) {
    const uint3 size(source.get_width(), source.get_height(), source.get_depth());
    const uint3 xyz = ((2u * pos + 1u) * size) / (2u * grid);
    record_signal(source.read(xyz).rgb, source.read(size / 2u).rgb, counts);
}
)msl";

bool ColorTable(id<MTLTexture> texture) {
    return texture.textureType == MTLTextureType3D && texture.width == 64 && texture.height == 64 &&
           texture.depth == 64 && texture.pixelFormat == MTLPixelFormatRGBA16Float;
}

bool Readable(id<MTLTexture> texture) {
    if (!texture || (texture.textureType != MTLTextureType2D && !ColorTable(texture)) || texture.sampleCount != 1 ||
        !texture.width || !texture.height || texture.framebufferOnly ||
        texture.storageMode == MTLStorageModeMemoryless ||
        texture.hazardTrackingMode == MTLHazardTrackingModeUntracked ||
        (texture.usage && !(texture.usage & MTLTextureUsageShaderRead))) return false;
    switch (texture.pixelFormat) {
    case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGBA16Float:
    case MTLPixelFormatR8Unorm: case MTLPixelFormatRGBA32Float: return true;
    default: return false;
    }
}

} // namespace

bool DirectSignal::Prepare(id<MTLDevice> device, bool direct_only) {
    const auto* flag = std::getenv("ARMGT_DIRECT_SIGNAL");
    if (!direct_only || !flag || std::strcmp(flag, "1") || !device) {
        pipeline_ = volume_ = nil;
        return false;
    }
    const auto* detail = std::getenv("ARMGT_DIRECT_COMPACT_PROBE");
    interval_ = detail && !std::strcmp(detail, "1") ? 10 : 120;
    const auto* stats = std::getenv("ARMGT_DIRECT_PASS_STATS");
    const bool volume = stats && !std::strcmp(stats, "1");
    if (!volume) volume_ = nil;
    if (pipeline_.device == device && (!volume || volume_.device == device)) return true;
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.fastMathEnabled = NO;
    id<MTLLibrary> library = [device newLibraryWithSource:@(kernel) options:options error:nil];
    id<MTLFunction> fn = [library newFunctionWithName:@"direct_signal"];
    pipeline_ = fn ? [device newComputePipelineStateWithFunction:fn error:nil] : nil;
    if (volume) {
        auto table = [library newFunctionWithName:@"direct_volume_signal"];
        volume_ = table ? [device newComputePipelineStateWithFunction:table error:nil] : nil;
    }
    if (!pipeline_) std::fprintf(stderr, "[armgt-direct-signal] disabled=compile\n");
    return pipeline_ != nil;
}

bool DirectSignal::Encode(id<MTLCommandBuffer> commands, id<MTLTexture> source,
                          std::uint64_t native_frame, Completion completion) const {
    if (!Due(native_frame)) return false;
    const auto seq = static_cast<unsigned long long>(native_frame);
    if (!commands || commands.device != pipeline_.device || source.device != commands.device ||
        commands.status > MTLCommandBufferStatusEnqueued || !commands.retainedReferences ||
        !Readable(source)) {
        std::fprintf(stderr, "[armgt-direct-signal] seq=%llu skipped=source\n", seq);
        return false;
    }
    const bool volume = source.textureType == MTLTextureType3D;
    if (volume && !volume_) return false;
    static_assert(sizeof(DirectSignalCounts) == 28);
    id<MTLBuffer> counters = [commands.device newBufferWithLength:sizeof(DirectSignalCounts)
                                                        options:MTLResourceStorageModeShared];
    if (!counters) return false;
    std::memset(counters.contents, 0, sizeof(DirectSignalCounts));
    const auto grid = volume ? MTLSizeMake(16, 16, 16) :
        MTLSizeMake(std::min<NSUInteger>(128, source.width), std::min<NSUInteger>(72, source.height), 1);
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    if (!encoder) return false;
    [encoder setComputePipelineState:volume ? volume_ : pipeline_];
    [encoder setTexture:source atIndex:0];
    [encoder setBuffer:counters offset:0 atIndex:0];
    const auto group = volume ? MTLSizeMake(4, 4, 4) : MTLSizeMake(8, 8, 1);
    [encoder dispatchThreads:grid threadsPerThreadgroup:group];
    [encoder endEncoding];
    // The completion retains only this dispatch's counters. It can run
    // after the backend has gone away, without waiting on the render thread.
    const auto expected = grid.width * grid.height * grid.depth;
    [commands addCompletedHandler:^(id<MTLCommandBuffer> done) {
        DirectSignalCounts result{};
        if (done.status == MTLCommandBufferStatusCompleted)
            std::memcpy(&result, counters.contents, sizeof(result));
        if (result.samples != expected || result.nonblack > result.samples || result.lit > result.nonblack ||
            result.nonfinite > expected || result.varied > expected || result.bright > result.lit || result.cyan > result.lit) {
            std::fprintf(stderr, "[armgt-direct-signal] seq=%llu failed=completion\n", seq);
            return;
        }
        if (completion) completion(result);
        else std::fprintf(stderr, "[armgt-direct-signal] seq=%llu samples=%u nonblack=%u lit=%u\n",
                          seq, result.samples, result.nonblack, result.lit);
    }];
    return true;
}

void DirectCompositeSignal::Add(unsigned slot, id<MTLTexture> view) {
    if (count >= inputs.size() || !view) return;
    if (view.textureType == MTLTextureType2D) {
        const bool control = slot == 2 && view.width == 1 && view.height == 1 &&
                             view.pixelFormat == MTLPixelFormatR8Unorm;
        if (!control && (view.width < 640 || view.height < 360)) return;
    } else if (slot != 3 || !ColorTable(view)) return;
    inputs[count++] = {slot, view};
}

void DirectCompositeSignal::Classify(std::span<const std::byte> upload) {
    controls = {};
    // Both observed display programs use the same tail after sampling
    // the 64-cube color table. Classify only the already captured upload
    // of buffer 2, never a guest address, UMA view, or shader parameter dump.
    if (!DirectCompositeSeries::Tracks(words) || upload.size() < 37 * sizeof(float) ||
        std::none_of(inputs.begin(), inputs.begin() + count, [](const Input& input) {
            return input.slot == 3 && ColorTable(input.view);
        })) return;
    const auto label = [&](unsigned word) {
        float value;
        std::memcpy(&value, upload.data() + word * sizeof(value), sizeof(value));
        if (!std::isfinite(value)) return "nonfinite";
        if (value == 0) return "zero";
        if (value == 1) return "one";
        if (value > 0 && value < 1) return "fraction";
        return "outside";
    };
    controls = {label(36), label(32), label(33)};
}

bool DirectCompositeSignal::Encode(id<MTLCommandBuffer> commands) const {
    if (!DirectCompositeSeries::Tracks(words)) return false;
    const auto ps_words = words;
    const auto seq = static_cast<unsigned long long>(sequence);
    bool encoded = false;
    for (std::size_t i = 0; i < count; ++i) {
        const auto slot = inputs[i].slot;
        encoded |= signal.Encode(commands, inputs[i].view, sequence, ^(DirectSignalCounts counts) {
            std::fprintf(stderr, "[armgt-direct-composite-signal] ps_words=%zu seq=%llu slot=%u samples=%u "
                         "nonblack=%u lit=%u nonfinite=%u varied=%u bright=%u cyan=%u\n", ps_words, seq, slot,
                         counts.samples, counts.nonblack, counts.lit, counts.nonfinite, counts.varied, counts.bright, counts.cyan);
        });
    }
    if (output) {
        const auto weights = controls;
        encoded |= signal.Encode(commands, output, sequence, ^(DirectSignalCounts counts) {
            std::fprintf(stderr, "[armgt-direct-composite-end] ps_words=%zu seq=%llu phase=pass-end "
                         "samples=%u nonblack=%u lit=%u nonfinite=%u varied=%u overlay=%s fade=%s gain=%s\n",
                         ps_words, seq, counts.samples, counts.nonblack, counts.lit, counts.nonfinite,
                         counts.varied, weights.overlay, weights.fade, weights.gain);
        });
    }
    return encoded;
}

} // namespace armgt::metal
