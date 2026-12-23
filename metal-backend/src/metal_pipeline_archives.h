#pragma once

#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <variant>

namespace armgt {

class MetalPipelineArchives {
public:
    MetalPipelineArchives() = default;
    // A race worker can consult one immutable archive without opening the
    // general archive directory, starting a writer, or retaining live misses.
    // A scoped catalog view borrows the session cache only during Build().
    explicit MetalPipelineArchives(id<MTLBinaryArchive> source, MetalPipelineArchives* session = nullptr)
        : session_(session) {
        if (source) sources_ = [NSMutableArray arrayWithObject:source];
    }
    ~MetalPipelineArchives();
    MetalPipelineArchives(const MetalPipelineArchives&) = delete;
    MetalPipelineArchives& operator=(const MetalPipelineArchives&) = delete;

    void Open(id<MTLDevice> device, const std::filesystem::path& directory,
              std::atomic_uint* yield_when_active = nullptr);
    void Flush();
    bool Inactive() const {
        std::shared_lock lock(mutex_);
        return directory_.empty() && !sources_.count;
    }
    std::size_t Hits() const { return hits_.load(std::memory_order_relaxed); }
    std::size_t Misses() const { return misses_.load(std::memory_order_relaxed); }

    id<MTLRenderPipelineState> Render(id<MTLDevice> device, MTLRenderPipelineDescriptor* descriptor,
                                      MTLPipelineOption options, MTLAutoreleasedRenderPipelineReflection* reflection,
                                      NSError** error);
    id<MTLComputePipelineState> Compute(id<MTLDevice> device, MTLComputePipelineDescriptor* descriptor,
                                        MTLPipelineOption options, MTLAutoreleasedComputePipelineReflection* reflection,
                                        NSError** error);

    // Before Apple's M3, a shader that needs many registers gets a lower thread limit unless the
    // pipeline asks for more. Only ask when the default is too low, so other pipelines and their
    // cached copies stay as they are.
    id<MTLComputePipelineState> ComputeForThreads(
        id<MTLDevice> device, MTLComputePipelineDescriptor* descriptor, NSUInteger threads,
        MTLPipelineOption options, MTLAutoreleasedComputePipelineReflection* reflection, NSError** error);

private:
    using PendingDescriptor = std::variant<MTLRenderPipelineDescriptor*, MTLComputePipelineDescriptor*>;

    template <typename Descriptor, typename Create>
    auto Make(Descriptor* descriptor, MTLPipelineOption options, Create create);
    void EnqueueWrite(PendingDescriptor desc);
    void WriterLoop();
    void StopWriter();
    void FlushWriterLocked();

    MetalPipelineArchives* const session_ = nullptr;
    mutable std::shared_mutex mutex_;
    id<MTLDevice> device_ = nil;
    NSMutableArray<id<MTLBinaryArchive>>* sources_ = nil;
    std::deque<std::size_t> source_bytes_;
    std::size_t loaded_bytes_ = 0;
    std::size_t max_load_bytes_ = 0;
    id<MTLBinaryArchive> writer_ = nil;
    std::filesystem::path directory_;
    std::size_t dirty_ = 0;
    std::atomic<std::size_t> hits_{0};
    std::atomic<std::size_t> misses_{0};

    std::mutex write_mutex_;
    std::condition_variable write_cv_;
    std::condition_variable drain_cv_;
    std::deque<PendingDescriptor> pending_writes_;
    std::thread writer_thread_;
    bool writer_stopping_ = false;
    bool writer_busy_ = false;
    bool writer_draining_ = false;
    std::atomic_uint* yield_when_active_ = nullptr;
};

} // namespace armgt
