#pragma once

#include "armgt/direct/build_cache.hpp"
#include "armgt/direct/compiler.hpp"
#include "armgt/metal_backend.hpp"
#include "metal_direct.h"
#include "metal_direct_buffers.h"
#include "metal_direct_link.h"
#include "metal_direct_vertex_cache.h"
#include "metal_direct_vertex_stage.h"
#include "metal_msl_library.h"
#include "metal_raster_pipeline.h"

#include <CommonCrypto/CommonDigest.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace armgt::metal {

// The PSO has no draw addresses. Its complete native vertex code, fragment
// module, vertex signature and fixed state do matter. A new draw must supply
// its own verified linkage, binding provenance and attachment checks.
struct DirectPipelineKey {
    using Digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;
    Digest vertex{}, fragment{};
    std::uintptr_t device{};
    MetalRasterColorLayout colors{};
    MTLPixelFormat depth{};
    MTLPrimitiveTopologyClass topology{MTLPrimitiveTopologyClassTriangle};
    bool stencil{}, flip{}, air{}, layer{}, vertex_air{}, rg_zero_alpha{};
    std::uint32_t varyings{}, outputs{}, raster_samples{1};
    auto operator<=>(const DirectPipelineKey&) const = default;

    static std::optional<DirectPipelineKey> Make(std::span<const std::uint32_t> vs,
        const MetalDirectFragment& ps, const MetalRasterColorLayout& colors,
        MTLPixelFormat depth, bool stencil, bool flip, const MetalDirectAir* native_vertex = nullptr,
        MTLPrimitiveTopologyClass topology = MTLPrimitiveTopologyClassTriangle) {
        if (vs.empty() != bool(native_vertex) || vs.size_bytes() > UINT32_MAX ||
            !ps.Valid() || !ps.link || (!native_vertex && ps.link->io.first_vertex_param) ||
            (native_vertex && !DirectVertexMatches(*native_vertex,ps,flip))) return {};
        DirectPipelineKey key;
        key.colors = colors;
        key.depth = depth;
        key.topology = topology;
        key.stencil = stencil;
        key.flip = flip;
        key.vertex_air = native_vertex != nullptr;
        key.layer = ps.link->vertex_layer;
        key.outputs = ps.Outputs();
        if (key.outputs && !DirectPrimaryWriteMask(ps, colors, native_vertex != nullptr)) return {};
        key.raster_samples = ps.link->raster_samples;
        if (key.raster_samples != 1 && (!native_vertex || !DirectEqaaPipeline(ps, colors, depth, stencil))) return {};
        key.rg_zero_alpha = ps.link->rg_zero_alpha;
        if (key.rg_zero_alpha) {
            // Check physical formats and masks before either a hit or a build.
            MetalRasterColorLayout expected{};
            expected[0] = {MTLPixelFormatRG11B10Float, {kDirectRgBlend, 0x18, 15}};
            expected[1] = {MTLPixelFormatRG16Float, {kDirectRgBlend, 0x14, 3}};
            if (colors != expected || key.outputs != 3 || !std::holds_alternative<MetalDirectAir>(ps.code) ||
                ps.link->raw_colors != std::array{0xffu, 0x3fu, 0x44u}) return {};
        }
        for (unsigned n = 0; n < ps.link->io.varyings.size(); ++n)
            if (ps.link->io.varyings[n].mask) key.varyings |= 1u << n;
        const auto* air = std::get_if<MetalDirectAir>(&ps.code);
        key.air = air != nullptr;
        const auto& text = air ? air->ir : std::get<MetalMslSource>(ps.code).source;
        // Include an explicit stage and language domain. Both AIR and legacy
        // SPIR-V keys use the complete payload without making a second copy.
        const char* domain = native_vertex ? "armGT.Direct.VS.AIR" : "armGT.Direct.VS.SPIRV";
        CC_SHA256_CTX digest{};
        if (!CC_SHA256_Init(&digest) ||
            !CC_SHA256_Update(&digest,domain,static_cast<CC_LONG>(std::strlen(domain)+1))) return {};
        if (native_vertex) {
            const auto& entry = native_vertex->entry_point;
            const auto& ir = native_vertex->ir;
            if (!CC_SHA256_Update(&digest,entry.c_str(),static_cast<CC_LONG>(entry.size()+1)) ||
                !CC_SHA256_Update(&digest,ir.data(),static_cast<CC_LONG>(ir.size()))) return {};
        } else if (!CC_SHA256_Update(&digest,vs.data(),static_cast<CC_LONG>(vs.size_bytes()))) return {};
        if (!CC_SHA256_Final(key.vertex.data(),&digest) ||
            !CC_SHA256(text.data(), static_cast<CC_LONG>(text.size()), key.fragment.data())) return {};
        return key;
    }
};

// The lifetime is one backend/device. Hits survive a change of target address,
// base vertex or user SGPRs. Charge distinct programs by their input bytes,
// independently of both the global memory guard and transient queue capacity.
class DirectPipelineCache {
    using Clock = std::chrono::steady_clock;
    using Pool = direct::BuildCache<DirectPipelineKey, MetalRasterPipeline>;
    // Keep a 512 MiB input cap across both stores so camera switches do not
    // evict compiled scene pipelines. Each successful native VS pays once.
    static constexpr std::size_t kVertexBytes = 64u << 20;
    const bool cache_vertices_ = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_VERTEX_CACHE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool reuse_pair_fragments_ = cache_vertices_ && [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_REUSE_PAIR_FRAGMENT");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool recycle_ = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_RECYCLE_VERTEX");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool recycle_pipelines_ = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_RECYCLE_PIPELINES");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    using VertexPool = DirectVertexLoad::Pool;
    VertexPool vertices_{512, kVertexBytes,
        recycle_ ? VertexPool::Policy::RecycleIdle : VertexPool::Policy::Reject};
    // A verified draw owns its copy of the pipeline and its Metal objects.
    // Eviction releases only the cache reference, never a live draw or job.
    Pool pipelines_{2048, (512u << 20) - (cache_vertices_ ? kVertexBytes : 0),
        recycle_pipelines_ ? Pool::Policy::RecycleIdle : Pool::Policy::Reject};
    MetalFunctionCache functions_;
    std::atomic_size_t declined_{};

    std::size_t Charge(std::span<const std::uint32_t> vertex, const MetalDirectFragment& fragment,
                       const MetalDirectAir* native) const {
        const auto vertex_bytes = native
            ? (cache_vertices_ ? 0 : native->ir.size() + native->entry_point.size()) : vertex.size_bytes();
        const auto* air = std::get_if<MetalDirectAir>(&fragment.code);
        return vertex_bytes + (air ? air->ir.size() : std::get<MetalMslSource>(fragment.code).source.size());
    }
public:
    auto VertexStats() const { return vertices_.Snapshot(); }
    auto PipelineStats() const { return pipelines_.Snapshot(); }

    // Called only on an asynchronous reader. Declining a new key here
    // continues straight to ordinary capture without holding a Metal slot
    // or needing the game to issue the draw again. Never drop a ready or
    // in-flight key just because its cost would exceed the unused budget.
    bool CanQueue(id<MTLDevice> device, std::span<const std::uint32_t> vertex, bool flip,
                  const MetalDirectFragment& fragment, const MetalRasterColorLayout& colors,
                  MTLPixelFormat depth, bool stencil, const MetalDirectAir* native,
                  MTLPrimitiveTopologyClass topology = MTLPrimitiveTopologyClassTriangle) {
        if ((!recycle_ && !recycle_pipelines_) || pipelines_.CanAdmit(Charge(vertex, fragment, native))) return true;
        auto key = DirectPipelineKey::Make(vertex, fragment, colors, depth, stencil, flip, native, topology);
        if (key && device) {
            key->device = reinterpret_cast<std::uintptr_t>((__bridge void*)device);
            if (pipelines_.Contains(*key)) return true;
        }
        declined_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    Pool::Result Get(id<MTLDevice> device, std::span<const std::uint32_t> vertex, bool flip,
                     MetalDirectFragment fragment, const MetalRasterColorLayout& colors,
                     MTLPixelFormat depth, bool stencil, const MetalDirectAir* native_vertex = nullptr,
                     MTLPrimitiveTopologyClass topology = MTLPrimitiveTopologyClassTriangle) {
        auto key = DirectPipelineKey::Make(vertex, fragment, colors, depth, stencil, flip, native_vertex, topology);
        if (!key || !device) return {};
        key->device = reinterpret_cast<std::uintptr_t>((__bridge void*)device);
        const bool share_vertex = native_vertex && cache_vertices_;
        const auto cost = Charge(vertex, fragment, native_vertex);
        const auto info = fragment.info;
        auto result = pipelines_.Get(*key, cost, [&]() -> Pool::Result {
            const auto start = Clock::now();
            std::string error;
            const auto* fragment_key = reuse_pair_fragments_ && key->air ? &key->fragment : nullptr;
            const DirectVertexLoad load(vertices_, key->device, key->vertex, native_vertex, fragment_key);
            auto pipeline = MetalRasterPipeline::CreateDirect(device, vertex, flip, std::move(fragment),
                                                               colors, depth, stencil, functions_, error,
                                                               native_vertex, share_vertex ? &load : nullptr,
                                                               topology);
            if (TraceDirect()) {
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
                std::fprintf(stderr, "[armgt-direct-build] ns=%llu us=%lld bytes=%zu ready=%u reason=%.96s\n",
                    static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        start.time_since_epoch()).count()), static_cast<long long>(us), cost,
                    unsigned(bool(pipeline)), error.c_str());
            }
            return pipeline ? std::make_shared<MetalRasterPipeline>(std::move(*pipeline)) : nullptr;
        });
        // Report each silent rejection once per reason (bounded), so a draw
        // that stays missing without a decline line can be attributed.
        const auto silent = [](const char* why, const std::string& detail = {}) -> Pool::Result {
            if (TraceDirect()) {
                static std::atomic<unsigned> logged{};
                if (logged.fetch_add(1, std::memory_order_relaxed) < 256)
                    std::fprintf(stderr, "[armgt-direct-silent] reason=%s detail=%.120s\n", why, detail.c_str());
            }
            return {};
        };
        if (!result) return silent("pipeline");
        // Identical native argument slots do not imply the same SGPR origins.
        // Validate the new plan on every hit, including concurrent joins.
        const auto rows = result->FragmentBindings();
        if (info ? !DirectBufferShape(*info, rows) : !rows.empty()) return silent("fragment-buffer-shape");
        if (native_vertex) {
            MetalTessellationMslStage expected{};
            std::string error;
            if (!PrepareMetalDirectVertexStage(*native_vertex, expected, error))
                return silent("vertex-prepare", error);
            if (!DirectVertexShape(expected)) return silent("vertex-shape");
            if (!SameDirectVertexBindings(result->VertexBindings(),expected.resources))
                return silent("vertex-bindings");
        }
        return result;
    }

    ~DirectPipelineCache() {
        if (!TraceDirect()) return;
        if (cache_vertices_) {
            const auto v = VertexStats();
            std::fprintf(stderr, "[armgt-direct-vertex-cache] builds=%zu ready=%zu hits=%zu joins=%zu "
                         "failed=%zu rejected=%zu input_bytes=%zu evicted=%zu\n",
                         v.builds, v.ready, v.hits, v.joins, v.failed, v.rejected, v.bytes, v.evicted);
        }
        const auto s = PipelineStats();
        std::fprintf(stderr, "[armgt-direct-cache] builds=%zu ready=%zu hits=%zu joins=%zu failed=%zu "
                     "rejected=%zu input_bytes=%zu declined_before_queue=%zu evicted=%zu\n",
                     s.builds, s.ready, s.hits, s.joins, s.failed, s.rejected, s.bytes,
                     declined_.load(std::memory_order_relaxed), s.evicted);
    }
};

} // namespace armgt::metal
