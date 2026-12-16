#pragma once

#include "armgt/protocol.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace armgt {

struct MappedRegion {
    std::uint32_t slot = 0;
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    std::uint64_t contiguous_end = 0;
    std::uint64_t prefix_max_end = 0;
    std::uint64_t file_offset = 0;
    std::uint64_t file_device = 0;
    std::uint64_t file_inode = 0;
    std::uint32_t prot_flags = 0;
    void* host_ptr = nullptr;
    bool fixed_1to1 = false;
    bool host_writable = false;
    bool is_flexible = false;
    std::string posix_path;
    std::uint64_t mapping_id = 0;
};

struct GuestUmaRegion {
    std::uint32_t slot = 0;
    std::uint64_t guest_vaddr = 0;
    std::uint64_t size_bytes = 0;
    void* host_ptr = nullptr;
    bool host_writable = false;
    std::uint64_t file_offset = 0;
    std::string posix_path;
    std::uint64_t mapping_id = 0;
};

struct GuestMemoryRange {
    std::uint64_t address;
    std::uint64_t size;
};

struct GuestMemoryWrite {
    std::uint64_t address;
    std::span<const std::byte> bytes;
    // A compute overwrite can retire previous GPU ownership. The range covers
    // whole pages unless the caller supplies exact byte ownership.
    bool full_overwrite = false;
    bool exact_ownership = false;
};

// Maps guest Direct/Flexible Memory backing files zero-copy into native arm64 VA space.
// For GT7's GuestArena (0x7200000000..0xFC00000000), maps 1:1 with MAP_SHARED | MAP_FIXED
// at the EXACT same 64-bit virtual address as the guest process, so shadGT's video_core
// dereferences guest VAddrs directly on native arm64 without page faults.
class GuestMemoryMap {
public:
    GuestMemoryMap() = default;
    ~GuestMemoryMap();

    GuestMemoryMap(const GuestMemoryMap&) = delete;
    GuestMemoryMap& operator=(const GuestMemoryMap&) = delete;

    Status MapRegion(std::uint32_t slot,
                     std::uint64_t guest_vaddr,
                     std::uint64_t size_bytes,
                     std::uint64_t file_offset,
                     std::uint32_t prot_flags,
                     const char* posix_path,
                     bool try_fixed_1to1 = true);

    Status UnmapRegion(std::uint32_t slot);
    // Install a run of unused slots at adjacent VAs, sharing one backing
    // lookup. IO failures leave exactly the first 'installed' pages visible.
    Status MapNewRegions(std::span<const RegionOpPayload> requests, const char* path,
                         std::size_t& installed);
    // No effect if the requested slots aren't consecutive in virtual memory.
    bool UnmapContiguousRegions(std::span<const std::uint16_t> slots);
    void UnmapAll();

    // Translates [guest_vaddr, guest_vaddr + size_bytes) to a native arm64 pointer.
    std::uint8_t* Translate(std::uint64_t guest_vaddr, std::size_t size_bytes) const;
    const std::uint8_t* TranslateConst(std::uint64_t guest_vaddr, std::size_t size_bytes) const;
    // Prefer a bounded copy over a persistent direct pointer for large CPU reads.
    static bool PreferTransientRead(std::size_t bytes) noexcept;
    // Visit one contiguous CPU-owned subresource while its mapping is pinned.
    // The callback must not re-enter this map or retain the span. Returns false
    // without calling it for GPU-owned, missing or split mappings.
    using CpuReadVisitor = void (*)(void*, std::span<const std::byte>) noexcept;
    bool VisitCpuSubresource(std::uint64_t address, std::size_t bytes,
                             CpuReadVisitor visit, void* context) const;
    std::optional<GuestUmaRegion> FindUmaRegion(std::uint64_t guest_vaddr, std::size_t size_bytes) const;
    // Test a borrowed view after the global map generation changes. Slot
    // numbers, file offsets and even host addresses can be reused on remap.
    bool HasUmaMapping(std::uint64_t mapping_id, std::uint64_t address, std::size_t size) const;

    bool IsValidMapping(std::uint64_t guest_vaddr, std::size_t size_bytes) const;
    bool IsFlexibleMemory(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const;
    // True for overlapping backing bytes or ranges whose backing cannot be compared.
    bool MayAlias(GuestMemoryRange first, GuestMemoryRange second) const;
    // Append the portions of other guest mappings that expose these backing bytes.
    void AppendAliasedRanges(GuestMemoryRange range, std::vector<GuestMemoryRange>& out) const;
    // True when the range fits one mapping and no other guest mapping exposes any of its bytes.
    bool HasUniqueBacking(GuestMemoryRange range) const;
    // Allow adjacent mappings while requiring exactly one VA translation
    // per byte and no other mapping of the backing bytes. No ownership claim.
    bool HasUniqueMappedCoverage(GuestMemoryRange range) const;
    bool HasFileAliases() const noexcept { return has_file_aliases_.load(std::memory_order_acquire); }
    bool RangeMayFileAlias(std::uint64_t address, std::uint64_t size) const noexcept;
    std::uint64_t MappingGeneration() const noexcept { return mapping_generation_.load(std::memory_order_acquire); }
    std::uint64_t MappedAreaEnd(std::uint64_t guest_vaddr, std::uint64_t limit) const;

    std::vector<GuestMemoryRange> MappedRanges(std::uint64_t address, std::uint64_t bytes) const;
    // Shader reads return zero in holes. Reject mapped bytes that still have a GPU producer.
    bool ReadSparseCpuBuffer(std::uint64_t address, std::span<std::byte> destination,
                             std::vector<GuestMemoryRange>& resident_ranges) const;

    // Every byte must be resident, CPU-owned, and equal. The mapping lock
    // covers the complete test, including adjacent but separate regions.
    [[nodiscard]] std::optional<std::uint8_t> ReadCpuUniformByte(
        std::uint64_t address, std::size_t bytes) const;

    // Copies [guest_vaddr, guest_vaddr + size_bytes) into dst, zero-filling unmapped holes.
    void CopySparse(std::uint64_t guest_vaddr, std::uint8_t* dst, std::size_t size_bytes) const;

    // Writes src into mapped UMA backing; returns false if any byte is unmapped.
    bool WriteDirect(std::uint64_t guest_vaddr, const void* src, std::size_t size_bytes) const;

    // Validates all destinations under the mapping lock before publishing any writes.
    [[nodiscard]] bool WriteCpuOwned(std::span<const GuestMemoryWrite> writes) const;
    // Publishes complete GPU page images and transfers their ownership back to shared memory.
    [[nodiscard]] bool PublishGpuPages(std::span<const GuestMemoryWrite> writes);
    // Publishes only the supplied GPU-owned subresources, leaving neighboring bytes owned by their producers.
    [[nodiscard]] bool PublishGpuSubresources(std::span<const GuestMemoryWrite> writes);
    // Updates one contiguous, wholly GPU-owned slice while holding the mapping lock.
    // The writer must validate its layout before modifying any bytes and cannot reenter the map.
    [[nodiscard]] bool TryPublishGpuSlice(GuestMemoryRange slice,
                                         const std::function<bool(std::span<std::byte>)>& write);
    [[nodiscard]] bool PublishFence(std::uint64_t address, std::uint64_t value, std::size_t width);
    [[nodiscard]] bool PublishDmaWrite(const GuestMemoryWrite& write);
    [[nodiscard]] bool PublishComputeWrites(std::span<const GuestMemoryWrite> writes);

    // Non-faulting SRT / metadata read straight from native arm64 shared mapping.
    bool ReadNonFaulting(std::uint64_t guest_vaddr,
                         void* dst,
                         std::size_t size_bytes,
                         bool* out_has_gpu_write = nullptr) const;
    // The snapshot may omit a known zero-filled suffix. Check its ownership and contents too.
    bool MatchesCpuSnapshot(std::uint64_t guest_vaddr, std::span<const std::byte> snapshot,
                            bool exact_ownership = false, std::size_t trailing_zero_bytes = 0,
                            bool allow_sparse = false) const;
    bool ReadSubresource(std::uint64_t guest_vaddr, void* dst, std::size_t size_bytes,
                         bool* out_has_gpu_write) const;

    // Snapshot bytes and their exact ownership under the same mapping lock.
    bool ReadSubresource(std::uint64_t address, std::span<std::byte> bytes,
                         std::vector<GuestMemoryRange>& gpu_ranges) const;

    // GPU page-ownership tracking (16 KiB PS4 / Apple Silicon page granularity).
    void MarkGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes);
    void ClearGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes);
    void ClearSubresourceGpuWritten(std::uint64_t address, std::uint64_t bytes);
    bool IsRangeGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const;
    bool IsSubresourceGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const;
    bool IsRangeFullyGpuWritten(std::uint64_t guest_vaddr, std::uint64_t size_bytes) const;
    // Returns the exact GPU-owned portions of the supplied byte range.
    [[nodiscard]] std::vector<GuestMemoryRange> GpuWrittenRanges(std::uint64_t guest_vaddr,
                                                                std::uint64_t size_bytes) const;

    static constexpr std::size_t kMaxRendererWriteLog = 65536;

    // Renderer-side byte writes and GPU ownership changes, in order. Caches that skip
    // byte comparisons between guest synchronization points use this to observe the
    // renderer's own writes. Returns false when the cursor fell out of the retained
    // window; the caller must then revalidate every comparison. Advances the cursor.
    bool RendererWritesSince(std::uint64_t& cursor, std::vector<GuestMemoryRange>& out) const;
    // True if a logged renderer write since `sequence` overlaps `range`, or if the log no
    // longer reaches back that far.
    bool WrittenSince(std::uint64_t sequence, GuestMemoryRange range) const;
    std::uint64_t RendererWriteSequence() const noexcept {
        return write_log_end_.load(std::memory_order_acquire);
    }

    // Called on the writing thread before renderer-side bytes change (not for ownership-only
    // updates). Zero-copy GPU readers use it to finish reads of the old contents first.
    void SetBeforeRendererWrite(std::function<void(GuestMemoryRange)> hook) { before_write_ = std::move(hook); }

    std::size_t ActiveRegionCount() const;
    std::uint64_t SlotGuestBase(std::uint32_t slot) const;
    // When all accesses come from a single owner thread (e.g. RendererBridge::RunLoop),
    // bypass per-call shared_mutex/mutex overhead.
    // Both switches are controlled by the owner. A run-loop restart may change
    // the requested mode while workers still use the map. Don't even write
    // the lock-bypass flag until those readers are gone.
    void SetSingleThreadOwner(bool enabled) noexcept {
        single_owner_requested_ = enabled;
        if (!async_readers_) single_thread_owner_ = enabled;
    }
    void SetAsyncReaders(bool active) noexcept {
        if (async_readers_ == active) return;
        async_readers_ = active;
        single_thread_owner_ = single_owner_requested_ && !active;
    }
    bool SingleThreadOwner() const noexcept { return single_thread_owner_; }

private:
    std::vector<GuestMemoryRange> MappedRangesLocked(std::uint64_t address, std::uint64_t bytes) const;
    struct FastSharedLock {
        std::shared_mutex* m;
        explicit FastSharedLock(std::shared_mutex& mu, bool bypass) noexcept : m(bypass ? nullptr : &mu) {
            if (m) m->lock_shared();
        }
        ~FastSharedLock() { if (m) m->unlock_shared(); }
        FastSharedLock(const FastSharedLock&) = delete;
        FastSharedLock& operator=(const FastSharedLock&) = delete;
    };
    struct FastUniqueLock {
        std::shared_mutex* m;
        explicit FastUniqueLock(std::shared_mutex& mu, bool bypass) noexcept : m(bypass ? nullptr : &mu) {
            if (m) m->lock();
        }
        ~FastUniqueLock() { if (m) m->unlock(); }
        FastUniqueLock(const FastUniqueLock&) = delete;
        FastUniqueLock& operator=(const FastUniqueLock&) = delete;
    };
    struct FastMutexLock {
        std::mutex* m;
        explicit FastMutexLock(std::mutex& mu, bool bypass) noexcept : m(bypass ? nullptr : &mu) {
            if (m) m->lock();
        }
        ~FastMutexLock() { if (m) m->unlock(); }
        FastMutexLock(const FastMutexLock&) = delete;
        FastMutexLock& operator=(const FastMutexLock&) = delete;
    };
    enum class WriteSource { Cpu, GpuReadback, GpuSubresource, Compute, Dma, Fence };
    bool WriteBatchLocked(std::span<const GuestMemoryWrite> writes, WriteSource source) const;
    bool PublishWrites(std::span<const GuestMemoryWrite> writes, WriteSource source);
    bool ReadLocked(std::uint64_t address, void* dst, std::size_t bytes,
                    bool* out_has_gpu_write, bool exact_ownership) const;
    std::uint8_t* TranslateLocked(std::uint64_t guest_vaddr, std::size_t size_bytes) const;
    std::vector<GuestMemoryRange> GpuWrittenRangesLocked(std::uint64_t begin, std::uint64_t end) const;
    bool FullyGpuWrittenLocked(std::uint64_t begin, std::uint64_t end) const;
    bool HasGpuWriteLocked(std::uint64_t begin, std::uint64_t end) const;
    void ClearGpuRangeLocked(std::uint64_t begin, std::uint64_t end);
    void LogRendererWrite(std::uint64_t address, std::uint64_t size) const;
    void RebuildAliasWindowsLocked();
    void RefreshRegionEndsLocked(std::size_t changed, bool inserted);
    bool IsolatedFileRegionLocked(std::size_t index) const;
    void RememberUniqueRegionLocked(GuestMemoryRange range);
    void ForgetUniqueRegionLocked(GuestMemoryRange range);
    void NotifyBeforeWrite(GuestMemoryRange range) const;
    struct AliasWindow {
        GuestMemoryRange source;
        GuestMemoryRange target;
        bool exact;
        std::optional<GuestMemoryRange> Project(GuestMemoryRange write) const;
    };
    std::vector<AliasWindow> alias_windows_;
    static constexpr std::size_t kMaxFastAliasWindows = 64;
    static constexpr std::size_t kMaxFastUniqueRegions = 8;
    std::atomic<std::uint64_t> alias_seq_{0};
    std::size_t alias_fast_count_ = 0;
    bool alias_fast_overflow_ = false;
    bool alias_fast_unknown_ = false;
    std::uint64_t alias_fast_min_ = UINT64_MAX;
    std::uint64_t alias_fast_max_ = 0;
    GuestMemoryRange alias_fast_sources_[kMaxFastAliasWindows]{};
    std::size_t unique_fast_count_ = 0;
    GuestMemoryRange unique_fast_regions_[kMaxFastUniqueRegions]{};

    mutable std::shared_mutex mutex_;
    bool single_thread_owner_ = false;
    bool single_owner_requested_ = false;
    bool async_readers_ = false;
    std::vector<MappedRegion> regions_;
    // Addresses remain stable when insertion moves the sorted region array.
    std::vector<std::uint64_t> slot_addresses_;
    std::vector<MappedRegion>::iterator FindSlotLocked(std::uint32_t slot);
    struct FileRegionKey {
        std::uint64_t file_inode = 0;
        std::uint64_t file_device = 0;
        std::uint64_t file_offset = 0;
        std::uint64_t size_bytes = 0;
        std::uint64_t guest_vaddr = 0;
        std::uint32_t slot = 0;
        // Largest file end up to this entry within the same device and inode.
        std::uint64_t prefix_file_end = 0;
        bool operator<(const FileRegionKey& o) const noexcept {
            if (file_inode != o.file_inode) return file_inode < o.file_inode;
            if (file_device != o.file_device) return file_device < o.file_device;
            if (file_offset != o.file_offset) return file_offset < o.file_offset;
            if (guest_vaddr != o.guest_vaddr) return guest_vaddr < o.guest_vaddr;
            return slot < o.slot;
        }
    };
    std::vector<FileRegionKey> file_order_;
    std::vector<std::uint8_t> scratch_has_alias_;
    std::vector<std::size_t> scratch_active_;
    static constexpr std::size_t kRegionHintSlots = 16;
    static constexpr std::size_t RegionHintSlot(std::uint64_t addr) noexcept {
        return static_cast<std::size_t>(((addr >> 28) ^ (addr >> 35)) & (kRegionHintSlots - 1));
    }
    mutable std::array<std::atomic<std::size_t>, kRegionHintSlots> region_hints_{};
    std::atomic<bool> has_file_aliases_{false};
    static std::uint64_t NextInitialMappingGeneration() noexcept {
        static std::atomic<std::uint64_t> s_next_instance{1};
        return s_next_instance.fetch_add(1, std::memory_order_relaxed) << 32;
    }
    std::atomic<std::uint64_t> mapping_generation_{NextInitialMappingGeneration()};
    std::vector<std::pair<std::uint64_t, std::uint64_t>> gpu_dirty_ranges_;
    struct GpuDirtyMask {
        static constexpr unsigned kShift = 16; // 64 KB blocks
        static constexpr std::size_t kWords = 256; // 16384 bits (1 GB non-aliasing period)
        static constexpr std::size_t kBits = kWords * 64;
        std::uint64_t min_addr = UINT64_MAX;
        std::uint64_t max_addr = 0;
        std::array<std::uint64_t, kWords> bits{};
        void Clear() noexcept {
            min_addr = UINT64_MAX;
            max_addr = 0;
            bits.fill(0);
        }
        void Add(std::uint64_t begin, std::uint64_t end) noexcept {
            if (begin >= end) return;
            if (begin < min_addr) min_addr = begin;
            if (end > max_addr) max_addr = end;
            const auto first = begin >> kShift;
            const auto last = (end - 1) >> kShift;
            if (first == last) {
                const auto idx = first & (kBits - 1);
                bits[idx >> 6] |= 1ull << (idx & 63);
                return;
            }
            if (last - first >= kBits) {
                bits.fill(~0ull);
                return;
            }
            auto cur = first;
            while (cur <= last) {
                const auto idx = cur & (kBits - 1);
                const auto bit = idx & 63u;
                const auto avail = 64u - bit;
                const auto rem = (last - cur) + 1u;
                const auto take = rem < avail ? static_cast<unsigned>(rem) : static_cast<unsigned>(avail);
                const std::uint64_t mask = (take == 64u ? ~0ull : ((1ull << take) - 1ull)) << bit;
                bits[idx >> 6] |= mask;
                cur += take;
            }
        }
        bool MayOverlap(std::uint64_t begin, std::uint64_t end) const noexcept {
            if (begin >= end || min_addr >= max_addr || end <= min_addr || begin >= max_addr) return false;
            const auto lo = begin > min_addr ? begin : min_addr;
            const auto hi = end < max_addr ? end : max_addr;
            const auto first = lo >> kShift;
            const auto last = (hi - 1) >> kShift;
            if (first == last) {
                const auto idx = first & (kBits - 1);
                return (bits[idx >> 6] & (1ull << (idx & 63))) != 0;
            }
            if (last - first >= kBits) return true;
            auto cur = first;
            while (cur <= last) {
                const auto idx = cur & (kBits - 1);
                const auto bit = idx & 63u;
                const auto avail = 64u - bit;
                const auto rem = (last - cur) + 1u;
                const auto take = rem < avail ? static_cast<unsigned>(rem) : static_cast<unsigned>(avail);
                const std::uint64_t mask = (take == 64u ? ~0ull : ((1ull << take) - 1ull)) << bit;
                if (bits[idx >> 6] & mask) return true;
                cur += take;
            }
            return false;
        }
    };
    // Only writers update the filter. Extra bits after a clear are harmless
    // because a positive result is always checked against gpu_dirty_ranges_.
    GpuDirtyMask gpu_dirty_mask_{};
    std::uint8_t gpu_mask_clears_ = 0;
    std::atomic<bool> has_gpu_writes_{false};
    std::function<void(GuestMemoryRange)> before_write_;
    mutable std::mutex write_log_mutex_;
    struct LoggedWrite {
        GuestMemoryRange range;
        std::uint64_t sequence; // Sequence of the newest write of this range.
    };
    mutable std::deque<LoggedWrite> write_log_;
    // Cursors below the floor missed dropped entries.
    mutable std::uint64_t write_log_floor_ = 0;
    // Sequence number after the newest write.
    mutable std::atomic<std::uint64_t> write_log_end_{0};

    // Read-only aliases of the native direct-memory object. Only the single
    // owner reuses these views. Shared readers always map their own spans.
    struct ReadView {
        std::byte* ptr = nullptr;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::uint32_t slot = 0;
        void Reset() noexcept;
    };
    static constexpr std::size_t kMaxReadViewBytes = 512 * 1024;
    mutable std::array<ReadView, 24> read_views_{};
    mutable std::size_t next_read_view_ = 0;
    void DropReadViews(const MappedRegion& region) noexcept;
    template <typename Read>
    void WithMappedBytes(const MappedRegion& region, std::uint64_t offset, std::size_t length,
                         Read read) const noexcept;
    void CopyMappedBytes(void* output, const MappedRegion& region, std::uint64_t offset,
                         std::size_t length) const;
};

} // namespace armgt
