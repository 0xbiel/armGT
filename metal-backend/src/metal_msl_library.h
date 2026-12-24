#pragma once

#import <Metal/Metal.h>

#include "metal_fragment_alias.h"
#include "metal_warm_record.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace armgt {

void SetMetalError(std::string& error, std::string_view operation, NSError* metal_error);

bool PatchMetalFragmentSubgroupBroadcastFirst(std::string& msl);
void AddFirstCornerOutputs(std::string& producer, std::string_view fragment);
void NormalizeMetalFragmentSource(std::string& msl);

id<MTLFunction> CompileMetalFunction(id<MTLDevice> device, const MetalMslSource& program,
                                    const char* stage, std::string& error) API_AVAILABLE(macos(14.0));

// Shader workers and pipeline builders share functions from the same Metal device.
class MetalFunctionCache {
public:
    MetalFunctionCache() = default;
    MetalFunctionCache(const MetalFunctionCache&) = delete;
    MetalFunctionCache& operator=(const MetalFunctionCache&) = delete;

    ~MetalFunctionCache();
    void Warm(id<MTLDevice> device, const MetalMslSource& program) API_AVAILABLE(macos(14.0));
    id<MTLFunction> Get(id<MTLDevice> device, const MetalMslSource& program,
                        const char* stage, std::string& error) API_AVAILABLE(macos(14.0));
    // A cost hint for workers. Get() still owns arbitration and compilation.
    bool NeedsSource(id<MTLDevice> device, const MetalMslSource& program);
    void Clear();
    // Every source compiled here is appended to `directory`/armgt_msl_warm_v1.bin. A later run
    // replays that list on low-priority background threads, so MSL compilation for shaders seen
    // before happens during startup instead of on the render thread when they first draw.
    void OpenWarmList(const std::filesystem::path& directory);
    void UsePrecompiledLibraries(const std::filesystem::path& directory);
    void WarmFromListAsync(id<MTLDevice> device, unsigned threads,
                           std::atomic_uint* yield_when_active = nullptr) API_AVAILABLE(macos(14.0));
    struct ComputePipeline {
        id<MTLComputePipelineState> state = nil;
        MTLComputePipelineReflection* reflection = nil;
    };
    static constexpr auto kComputeOptions = MTLPipelineOptionBindingInfo | MTLPipelineOptionBufferTypeInfo;
    void WarmComputePipelinesAsync(id<MTLDevice> device, std::atomic_uint* yield_when_active = nullptr);
    ComputePipeline FindWarmComputePipeline(id<MTLDevice> device, const MetalMslSource& program);

private:
    using Key = msl::WarmKey;
    struct KeyHash {
        std::size_t operator()(const Key& k) const noexcept { return static_cast<std::size_t>(k.h1 ^ (k.h2 << 1)); }
    };
    struct Entry {
        Key key;
        id<MTLFunction> function;
        bool prefetched = false;
    };
    struct InFlight {
        std::condition_variable cv;
        bool done = false;
        bool speculative = false;
        bool has_waiter = false;
        id<MTLFunction> function = nil;
        std::string error;
    };
    static Key MakeKey(const MetalMslSource& program);
    void AppendWarmList(const Key& key, const MetalMslSource& program);
    void StopWarmers();
    id<MTLFunction> CompileFragmentBatch(
        id<MTLDevice> device, const MetalMslSource& owner, const Key& owner_key,
        const std::shared_ptr<InFlight>& owner_flight, const std::filesystem::path& precompiled,
        std::uint64_t& prep_ns, bool trace) API_AVAILABLE(macos(14.0));

    std::mutex cache_mutex_;
    std::filesystem::path precompiled_directory_;
    std::shared_ptr<const metal::FragmentAliasIndex> fragment_aliases_;
    id<MTLDevice> device_ = nil;
    std::list<Entry> entries_;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> index_;
    std::unordered_map<Key, std::shared_ptr<InFlight>, KeyHash> in_flight_;
    std::unordered_map<Key, ComputePipeline, KeyHash> compute_pipelines_;

    std::mutex warm_mutex_;
    std::FILE* warm_file_ = nullptr;
    std::filesystem::path warm_path_;
    std::unordered_set<Key, KeyHash> warm_known_;
    std::vector<std::thread> warm_threads_;
    std::thread compute_warm_thread_;
    std::atomic<bool> warm_stop_{false};
};

} // namespace armgt
