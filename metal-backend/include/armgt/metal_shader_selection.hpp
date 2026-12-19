#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_guest_depth.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt {

class GuestMemoryMap;
struct MetalGuestDraw;
enum class MetalGraphicsProgramKind {
    Raster, DepthOnly, Tessellation, Geometry, EliminateFastClear, ColorResolve, InitializeTargets
};

struct MetalGraphicsBatch {
    std::size_t first_draw;
    std::size_t draw_count;
    MetalGraphicsProgramKind kind;
    std::size_t shader_set;
};

// Incremental O(1) hash index and guest shader snapshot cache for verified graphics programs.
class MetalGraphicsProgramIndex {
public:
    MetalGraphicsProgramIndex();
    ~MetalGraphicsProgramIndex();
    MetalGraphicsProgramIndex(MetalGraphicsProgramIndex&&) noexcept;
    MetalGraphicsProgramIndex& operator=(MetalGraphicsProgramIndex&&) noexcept;

    void SetWriteWatch(std::function<std::uint64_t(std::uint64_t, std::uint64_t)> protect_ro_fn,
                       std::function<std::uint64_t()> ack_seq_fn);
    void OnGuestCpuWrite(std::uint64_t address, std::uint64_t size);
    void OnMemoryMappingChanged(std::uint64_t address, std::uint64_t size);
    bool IsPageWatched(std::uint64_t page_address) const noexcept;
    void InvalidateCode(std::uint64_t address, std::uint64_t size);
    void Clear();

    struct Impl;
    Impl* Raw() const noexcept { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
};

// Optional render-thread budget shared by every submission in one native
// presentation. This is a first-use correctness probe, not a speed preset.
struct MetalDirectFirstUse {
    using Clock = std::chrono::steady_clock;
    Clock::duration remaining{};
    Clock::duration waited{};
    std::size_t attempted{}, recovered{}, waits{}, timed_out{};
};

// Builds missing graphics programs on persistent workers. Eligible draws are omitted
// until their program passes the normal live-memory match. A failed first capture can
// try once more with fresh user data. Repeated failures or mismatches fall back to
// synchronous compilation. Once a build identifies specialization registers, their
// masked values become part of the key.
// All public methods are called only on the render thread.
class MetalAsyncProgramCompiler {
public:
    struct Stats {
        std::uint64_t enqueued = 0;
        std::uint64_t built = 0;
        std::uint64_t failed = 0;
        std::uint64_t skipped_draws = 0;
        std::uint64_t queue_us = 0, longest_us = 0;
        std::uint64_t early_variants = 0, repeat_requests = 0, pending = 0;
        std::uint64_t ready_siblings = 0, pending_misses = 0, base_limit_misses = 0, queue_limit_misses = 0;
        std::uint64_t repeated_full = 0, pressure_hits = 0, pressure_retries = 0, displaced = 0;
        std::uint64_t family_admitted = 0, refused_displaced = 0;
        std::uint64_t live_candidates = 0, unconfirmed_images = 0;
        // Overflow snapshots released to the owner since the last sample, then still in flight.
        std::uint64_t retained_merged = 0, retained_pending = 0, retained_bytes = 0;
        // Synchronous compiles, by cause.
        std::uint64_t serial_no_compiler = 0;
        std::uint64_t serial_failed = 0;   // off-thread build failed for this specialization
        std::uint64_t serial_attempts = 0; // off-thread builds kept not matching
        std::uint64_t SerialFallbacks() const { return serial_no_compiler + serial_failed + serial_attempts; }
    };

    // `compilers.memory` must outlive this object and read guest memory without side effects.
    // `set_busy(true)` is called before the first outstanding job and `set_busy(false)` after the
    // last result is merged. For warm callbacks that only use immutable data, set_reading
    // marks the shorter interval requiring concurrent guest memory access. Both callbacks
    // run on the owner thread. Without set_reading, protect guest memory while busy.
    using TimeSource = std::chrono::steady_clock::time_point (*)();
    MetalAsyncProgramCompiler(unsigned threads, MetalGraphicsProgramCompilers::Parallel compilers,
                              std::function<void(bool busy)> set_busy,
                              std::function<void(bool reading)> set_reading = {},
                              TimeSource clock = std::chrono::steady_clock::now,
                              bool retain_raster_overflow = false, bool admit_busy_families = false,
                              bool live_raster_demand = false, bool burst_readers = false);
    ~MetalAsyncProgramCompiler();
    MetalAsyncProgramCompiler(const MetalAsyncProgramCompiler&) = delete;
    MetalAsyncProgramCompiler& operator=(const MetalAsyncProgramCompiler&) = delete;

    // Moves finished programs into the caches.
    void Merge(std::vector<MetalVerifiedRasterPrograms>& raster,
               std::vector<MetalVerifiedTessellationPrograms>& tessellation,
               std::vector<MetalVerifiedGeometryPrograms>* geometry);
    // True: the draw is skipped this submission (its program is building). False: compile now.
    bool Defer(const MetalGuestDraw& draw, bool has_geometry_cache);
    // A late Direct guard failed after selection. Never schedule another
    // Direct candidate or wait for its replacement on the render thread.
    bool DeferOrdinaryRaster(const MetalGuestDraw& draw);
    bool Busy() const;
    // Do not start jobs or merge results here. Only the owner can submit,
    // so the set of already admitted Direct jobs is finite during a wait.
    bool WaitDirectUntil(std::chrono::steady_clock::time_point deadline);
    // Render-thread query. Reading this must not reset the five-second log.
    std::uint64_t SkippedDraws() const;
    Stats TakeStats();

    struct Impl;

private:
    bool Queue(const MetalGuestDraw& draw, bool has_geometry_cache, bool ordinary_only);
    std::unique_ptr<Impl> impl_;
};

struct MetalProgramBucketStats {
    std::uint64_t raster_new_code = 0, raster_respecialized = 0, raster_max_bucket = 0;
    std::uint64_t tess_new_code = 0, tess_respecialized = 0, tess_max_bucket = 0;
};
// Counts since the last call (max_bucket is all-time).
MetalProgramBucketStats TakeMetalProgramBucketStats();

// A depth T# does not specify the padding between array layers. Only use
// DB_DEPTH_SLICE when all possible producers agree on the backing layout.
class MetalDepthStrideTable {
public:
    void Record(const MetalGuestDepthSurface& surface, std::uint64_t stride);
    [[nodiscard]] std::uint64_t Lookup(const MetalGuestSampledDepth& sample) const;

private:
    struct Entry {
        MetalGuestDepthSurface surface;
        std::uint64_t stride;
    };
    std::vector<Entry> entries;
};

// Shader code snapshots live for a single decoded submission. Program registers and user-data
// predicates are evaluated for every draw, and mismatched or ambiguous permutations fail closed.
[[nodiscard]] std::optional<std::vector<MetalGraphicsBatch>> SelectMetalGraphicsBatches(
    const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> draws,
    std::span<const MetalVerifiedRasterPrograms> raster,
    std::span<const MetalVerifiedTessellationPrograms> tessellation, std::string& error,
    std::span<const MetalVerifiedGeometryPrograms> geometry = {},
    const MetalDepthStrideTable& depth_strides = {});

// Exact lookup without compiling, merging work or disturbing other shader indexes.
[[nodiscard]] std::optional<std::size_t> FindOrdinaryMetalRaster(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
    std::span<const MetalVerifiedRasterPrograms> raster, MetalGraphicsProgramIndex& index,
    std::uint64_t validation_epoch);

// Append matching programs on cache misses. Batch indices remain stable when the caches grow.
[[nodiscard]] std::optional<std::vector<MetalGraphicsBatch>> ResolveMetalGraphicsBatches(
    const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> draws,
    std::vector<MetalVerifiedRasterPrograms>& raster,
    std::vector<MetalVerifiedTessellationPrograms>& tessellation,
    const MetalGraphicsProgramCompilers& compilers, std::string& error,
    std::vector<MetalVerifiedGeometryPrograms>* geometry = nullptr,
    MetalGraphicsProgramIndex* index = nullptr,
    std::uint64_t validation_epoch = 0,
    const MetalDepthStrideTable& depth_strides = {});

} // namespace armgt
