#include "metal_pipeline_archives.h"
#include "metal_compile_profile.h"
#include "metal_pipeline_demand_trace.h"
#include "armgt/metal_stage_budget.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <vector>

namespace armgt {
namespace {

// A session may produce many small archives. Let the byte budget control
// residency while keeping a separate bound on the number of files searched.
constexpr std::size_t kMaxLoadedArchiveFiles = 64;

std::size_t MaxArchiveLoadBytes() noexcept {
    if (StageFileLimit()) return 0;
    if (const char* env = std::getenv("ARMGT_MAX_ARCHIVE_MB")) {
        const auto mb = std::strtoull(env, nullptr, 10);
        if (mb == 0) return 0;
        return static_cast<std::size_t>(std::max<unsigned long long>(mb, 32ull)) << 20;
    }
    const std::uint64_t phys = NSProcessInfo.processInfo.physicalMemory;
    return phys <= (24ull << 30) ? (std::size_t{320} << 20) : (std::size_t{512} << 20);
}

NSURL* FileUrl(const std::filesystem::path& path) {
    return [NSURL fileURLWithFileSystemRepresentation:path.c_str() isDirectory:NO relativeToURL:nil];
}

void ReportArchiveError(const char* operation, NSError* error) {
    std::fprintf(stderr, "[armgt-metal-archive] %s: %s\n", operation,
                 error.localizedDescription.UTF8String ?: "unknown Metal error");
}

} // namespace

MetalPipelineArchives::~MetalPipelineArchives() {
    Flush();
    StopWriter();
}

void MetalPipelineArchives::StopWriter() {
    {
        std::lock_guard lock(write_mutex_);
        writer_stopping_ = true;
        pending_writes_.clear();
    }
    write_cv_.notify_all();
    if (writer_thread_.joinable()) writer_thread_.join();
    {
        std::lock_guard lock(write_mutex_);
        writer_stopping_ = false;
        writer_busy_ = false;
        writer_draining_ = false;
    }
}

void MetalPipelineArchives::Open(id<MTLDevice> device, const std::filesystem::path& directory,
                                 std::atomic_uint* yield_when_active) {
    Flush();
    StopWriter();
    std::unique_lock lock(mutex_);
    device_ = nil;
    sources_ = nil;
    source_bytes_.clear();
    loaded_bytes_ = 0;
    max_load_bytes_ = MaxArchiveLoadBytes();
    writer_ = nil;
    directory_.clear();
    dirty_ = 0;
    yield_when_active_ = yield_when_active;
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
    if (directory.empty() || max_load_bytes_ == 0) return;
    device_ = device;
    directory_ = directory / "armgt_metal_pipeline_archives_v2";
    sources_ = [NSMutableArray new];
    const auto load = [&](const std::filesystem::path& path, std::size_t file_bytes) {
        auto* descriptor = [MTLBinaryArchiveDescriptor new];
        descriptor.url = FileUrl(path);
        NSError* error = nil;
        auto archive = [device newBinaryArchiveWithDescriptor:descriptor error:&error];
        if (archive) {
            [sources_ addObject:archive];
            source_bytes_.push_back(file_bytes);
            loaded_bytes_ += file_bytes;
            return true;
        }
        ReportArchiveError("open", error);
        return false;
    };
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
    if (ec) {
        std::fprintf(stderr, "[armgt-metal-archive] %s: %s\n", directory_.c_str(), ec.message().c_str());
        directory_.clear();
        return;
    }
    struct ArchiveFile {
        std::filesystem::path path;
        std::size_t bytes = 0;
        std::filesystem::file_time_type mtime{};
    };
    std::vector<ArchiveFile> files;
    for (std::filesystem::directory_iterator it(directory_, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().extension() != ".bin") continue;
        std::error_code fec;
        const auto sz = it->file_size(fec);
        if (fec || sz == 0) continue;
        const auto mt = it->last_write_time(fec);
        files.push_back({it->path(), static_cast<std::size_t>(sz), mt});
    }
    std::ranges::sort(files, [](const ArchiveFile& a, const ArchiveFile& b) {
        return a.mtime > b.mtime;
    });
    // Load newest archives first within RAM budget; prune ancient files beyond 2x disk budget so
    // accumulated historical archives never bloat daemon startup memory into multiple GBs.
    const std::size_t max_disk_bytes = max_load_bytes_ * 2u;
    std::size_t disk_kept = 0;
    std::size_t pruned = 0;
    for (const auto& f : files) {
        const bool can_load = sources_.count < kMaxLoadedArchiveFiles &&
            (sources_.count == 0 || loaded_bytes_ + f.bytes <= max_load_bytes_);
        if (can_load && load(f.path, f.bytes)) {
            disk_kept += f.bytes;
        } else if (disk_kept + f.bytes <= max_disk_bytes) {
            disk_kept += f.bytes;
        } else {
            std::error_code rec;
            if (std::filesystem::remove(f.path, rec) && !rec) ++pruned;
        }
    }
    const auto legacy = directory / "armgt_metal_pipelines.bin";
    if (sources_.count == 0 && std::filesystem::is_regular_file(legacy, ec)) {
        const auto sz = std::filesystem::file_size(legacy, ec);
        if (!ec && sz > 0 && sz <= max_load_bytes_) load(legacy, static_cast<std::size_t>(sz));
    }
    if (!files.empty()) {
        std::fprintf(stderr, "[armgt-metal-archive] loaded %lu/%zu archives (%.1fMB, pruned %zu old)\n",
                     static_cast<unsigned long>(sources_.count), files.size(),
                     static_cast<double>(loaded_bytes_) / (1024.0 * 1024.0), pruned);
    }
    lock.unlock();
    writer_thread_ = std::thread([this] { WriterLoop(); });
}

void MetalPipelineArchives::FlushWriterLocked() {
    id<MTLBinaryArchive> to_flush = nil;
    std::filesystem::path dir;
    {
        std::unique_lock lock(mutex_);
        if (!dirty_ || !writer_) return;
        to_flush = writer_;
        dir = directory_;
        dirty_ = 0;
        writer_ = nil;
    }
    const auto output = dir / (std::string{NSUUID.UUID.UUIDString.UTF8String} + ".bin");
    const auto tmp = output.string() + ".tmp";
    NSError* error = nil;
    std::size_t flushed_bytes = 0;
    if ([to_flush serializeToURL:FileUrl(tmp) error:&error]) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(tmp, ec);
        if (!ec) flushed_bytes = static_cast<std::size_t>(sz);
        std::filesystem::rename(tmp, output, ec);
        if (ec) std::fprintf(stderr, "[armgt-metal-archive] %s: %s\n", output.c_str(), ec.message().c_str());
    } else {
        ReportArchiveError("serialize", error);
    }
    // Now that `to_flush` is immutable, make it visible for subsequent archive lookups in this run,
    // evicting oldest loaded archives if we would exceed the RAM budget.
    {
        std::unique_lock lock(mutex_);
        if (sources_) {
            while (sources_.count > 0 &&
                   (sources_.count >= kMaxLoadedArchiveFiles ||
                    (max_load_bytes_ > 0 && loaded_bytes_ + flushed_bytes > max_load_bytes_))) {
                // sources_ is ordered newest-first from Open(), so oldest is at the back.
                [sources_ removeLastObject];
                if (!source_bytes_.empty()) {
                    loaded_bytes_ -= std::min(loaded_bytes_, source_bytes_.back());
                    source_bytes_.pop_back();
                }
            }
            [sources_ insertObject:to_flush atIndex:0];
            source_bytes_.push_front(flushed_bytes);
            loaded_bytes_ += flushed_bytes;
        }
    }
    std::error_code ignored;
    std::filesystem::remove(tmp, ignored);
}

void MetalPipelineArchives::Flush() {
    if (writer_thread_.joinable()) {
        std::unique_lock lock(write_mutex_);
        writer_draining_ = true;
        write_cv_.notify_all();
        drain_cv_.wait(lock, [&] { return (pending_writes_.empty() && !writer_busy_) || writer_stopping_; });
        writer_draining_ = false;
    }
    FlushWriterLocked();
}

void MetalPipelineArchives::EnqueueWrite(PendingDescriptor desc) {
    constexpr std::size_t kMaxPendingWrites = 2048;
    std::lock_guard lock(write_mutex_);
    if (writer_stopping_ || !writer_thread_.joinable()) return;
    if (pending_writes_.size() >= kMaxPendingWrites) return;
    pending_writes_.push_back(std::move(desc));
    write_cv_.notify_one();
}

void MetalPipelineArchives::WriterLoop() {
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    for (;;) {
        PendingDescriptor item;
        {
            std::unique_lock lock(write_mutex_);
            write_cv_.wait(lock, [&] { return writer_stopping_ || !pending_writes_.empty(); });
            if (writer_stopping_) return;
            // Yield MTLCompilerScheduler while foreground/async live compiles are active unless
            // Flush() explicitly requested an immediate drain.
            while (!writer_draining_ && !writer_stopping_ && yield_when_active_ &&
                   yield_when_active_->load(std::memory_order_relaxed) != 0) {
                lock.unlock();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                lock.lock();
            }
            if (writer_stopping_) return;
            if (pending_writes_.empty()) continue;
            item = std::move(pending_writes_.front());
            pending_writes_.pop_front();
            writer_busy_ = true;
        }
        @autoreleasepool {
            id<MTLBinaryArchive> active_writer = nil;
            id<MTLDevice> dev = nil;
            {
                std::unique_lock lock(mutex_);
                if (!directory_.empty()) {
                    dev = device_;
                    if (!writer_) {
                        NSError* err = nil;
                        writer_ = [dev newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
                        if (!writer_) {
                            ReportArchiveError("create", err);
                        }
                    }
                    active_writer = writer_;
                }
            }
            if (active_writer) {
                NSError* error = nil;
                BOOL ok = NO;
                if (auto* rd = std::get_if<MTLRenderPipelineDescriptor*>(&item)) {
                    (*rd).binaryArchives = nil;
                    ok = [active_writer addRenderPipelineFunctionsWithDescriptor:*rd error:&error];
                } else if (auto* cd = std::get_if<MTLComputePipelineDescriptor*>(&item)) {
                    (*cd).binaryArchives = nil;
                    ok = [active_writer addComputePipelineFunctionsWithDescriptor:*cd error:&error];
                }
                if (!ok) {
                    ReportArchiveError("add", error);
                } else {
                    bool should_flush = false;
                    {
                        std::unique_lock lock(mutex_);
                        if (writer_ == active_writer && ++dirty_ >= 512) should_flush = true;
                    }
                    if (should_flush) FlushWriterLocked();
                }
            }
        }
        {
            std::lock_guard lock(write_mutex_);
            writer_busy_ = false;
            if (pending_writes_.empty()) drain_cv_.notify_all();
        }
    }
}

template <typename Descriptor, typename Create>
auto MetalPipelineArchives::Make(Descriptor* descriptor, MTLPipelineOption options, Create create) {
    CompileProfileScope prof{CompileProfile().pso_ns, CompileProfile().pso_n};
    const auto report = [&](bool hit, bool built) {
        metal::PipelineDemandTrace::Pipeline(prof.t0, hit);
        if (!TraceShaderWork()) return;
        static std::atomic_uint records{};
        if (records.fetch_add(1, std::memory_order_relaxed) >= 65536) return;
        std::fprintf(stderr, "[armgt-race-pso] start=%llu ns=%llu archive=%u ready=%u\n",
                     static_cast<unsigned long long>(prof.t0),
                     static_cast<unsigned long long>(CompileProfileNowNs() - prof.t0), unsigned(hit), unsigned(built));
    };
    NSArray<id<MTLBinaryArchive>>* snapshot = nil;
    // Search the exact recipe and the normal archives in one Metal request.
    // A miss still belongs to the session writer, not this short-lived view.
    auto& owner = session_ ? *session_ : *this;
    bool has_dir = false;
    {
        std::shared_lock lock(owner.mutex_);
        has_dir = !owner.directory_.empty();
        if (session_ && sources_.count) {
            snapshot = owner.sources_.count ? [sources_ arrayByAddingObjectsFromArray:owner.sources_] : [sources_ copy];
        } else if (owner.sources_.count) snapshot = [owner.sources_ copy];
    }
    if (snapshot.count) {
        descriptor.binaryArchives = snapshot;
        if (auto hit = create(options | MTLPipelineOptionFailOnBinaryArchiveMiss)) {
            descriptor.binaryArchives = nil;
            hits_.fetch_add(1, std::memory_order_relaxed);
            if (session_) session_->hits_.fetch_add(1, std::memory_order_relaxed);
            report(true, true);
            return hit;
        }
    }
    descriptor.binaryArchives = nil;
    auto result = create(options);
    report(false, result != nil);
    if (snapshot.count || (result && has_dir)) misses_.fetch_add(1, std::memory_order_relaxed);
    if (session_) session_->misses_.fetch_add(1, std::memory_order_relaxed);
    if (!result || !has_dir) return result;
    Descriptor* copy = [descriptor copy];
    copy.binaryArchives = nil;
    owner.EnqueueWrite(copy);
    return result;
}

id<MTLRenderPipelineState> MetalPipelineArchives::Render(
    id<MTLDevice> device, MTLRenderPipelineDescriptor* descriptor, MTLPipelineOption options,
    MTLAutoreleasedRenderPipelineReflection* reflection, NSError** error) {
    return Make(descriptor, options, [&](MTLPipelineOption opts) {
        if (error) *error = nil;
        return [device newRenderPipelineStateWithDescriptor:descriptor options:opts reflection:reflection error:error];
    });
}

id<MTLComputePipelineState> MetalPipelineArchives::Compute(
    id<MTLDevice> device, MTLComputePipelineDescriptor* descriptor, MTLPipelineOption options,
    MTLAutoreleasedComputePipelineReflection* reflection, NSError** error) {
    return Make(descriptor, options, [&](MTLPipelineOption opts) {
        if (error) *error = nil;
        return [device newComputePipelineStateWithDescriptor:descriptor options:opts reflection:reflection error:error];
    });
}

id<MTLComputePipelineState> MetalPipelineArchives::ComputeForThreads(
    id<MTLDevice> device, MTLComputePipelineDescriptor* descriptor, NSUInteger threads,
    MTLPipelineOption options, MTLAutoreleasedComputePipelineReflection* reflection, NSError** error) {
    auto state = Compute(device, descriptor, options, reflection, error);
    // No Apple GPU runs more than 1024, and Metal aborts the process for very large requests.
    if (!state || state.maxTotalThreadsPerThreadgroup >= threads || threads > 1024) return state;
    descriptor.maxTotalThreadsPerThreadgroup = threads;
    return Compute(device, descriptor, options, reflection, error);
}

} // namespace armgt
