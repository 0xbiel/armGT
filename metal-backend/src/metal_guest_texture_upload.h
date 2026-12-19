#pragma once

#import <Metal/Metal.h>

#include "armgt/metal_guest_texture.hpp"
#include "metal_protected_pages.h"

#include <algorithm>
#include <atomic>
#include <memory>
#include <chrono>
#include <functional>
#include <list>
#include <map>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace armgt {

class GuestMemoryMap;
struct GuestMemoryRange;
struct MetalColorSurface;

MTLPixelFormat MetalGuestTexturePixelFormat(MetalGuestTextureFormat format) noexcept;
MTLTextureType MetalGuestTextureMetalType(MetalGuestTextureType type) noexcept;

id<MTLTexture> UploadGuestSampledTexture(id<MTLDevice> device, const GuestMemoryMap& memory,
                                       const MetalGuestTexture& image, std::size_t& remaining_bytes,
                                       std::string& error, MTLTextureUsage usage = MTLTextureUsageShaderRead,
                                       std::uint32_t level_mask = ~0u, bool exact_ownership = false,
                                       std::optional<MetalGuestTextureLayers> layers = std::nullopt);

id<MTLTexture> NewUnmappedR16Binding(id<MTLCommandBuffer> commands, std::uint64_t base,
                                     NSUInteger width, NSUInteger height, NSUInteger pitch,
                                     bool write_only, std::size_t& remaining_bytes, std::string& error);

id<MTLTexture> NewSparseR16Texture(id<MTLCommandBuffer> commands, MTLTextureDescriptor* desc,
                                   std::uint64_t base, NSUInteger pitch, std::span<const GuestMemoryRange> ranges,
                                   std::string& error);

// For complete CPU-backed shader-read uploads, after attachment alias resolution.
class MetalSampledTextureCache {
    struct Entry;
public:
    MetalSampledTextureCache();
    explicit MetalSampledTextureCache(std::size_t max_bytes);

    class GraphicsTicket {
        friend class MetalSampledTextureCache;
        const MetalSampledTextureCache* owner_ = nullptr;
        const Entry* entry_ = nullptr;
        std::size_t slot_ = 0;
        std::uint64_t generation_ = 0;
    };
    // Read-only lookup for an already populated complete CPU view. The caller
    // must separately validate all live GPU producers, guest ownership and
    // target hazards. Borrow only until the next cache mutation.
    bool PeekCompleteGraphics(id<MTLDevice> device, const GuestMemoryMap& memory,
                              const MetalGuestTexture& image,
                              __unsafe_unretained id<MTLTexture>& out,
                              bool* out_write_watched = nullptr) const;
    id<MTLTexture> ResolveGraphics(const GraphicsTicket& ticket, const GuestMemoryMap& memory);
    // Fast unretained variant when the caller already ran SyncRendererWrites(memory) in this stage.
    bool ResolveGraphicsSynced(const GraphicsTicket& ticket, __unsafe_unretained id<MTLTexture>& out) const noexcept;
    // The caller may prove that a draw reads only these sorted, disjoint view-relative
    // layer ranges at every mip. Empty or invalid ranges require full validation.
    id<MTLTexture> Upload(id<MTLDevice> device, const GuestMemoryMap& memory, const MetalGuestTexture& image,
                          std::size_t& remaining_bytes, std::string& error,
                          std::span<const MetalGuestTextureLayers> sampled_layers = {},
                          std::size_t* validated_bytes = nullptr,
                          bool for_compute = true,
                          GraphicsTicket* ticket = nullptr);
    // Apply renderer writes logged since the last call, so epoch-validated entries never
    // outlive a write or GPU ownership change made by the renderer itself. Call before Put
    // when the seeded bytes were just published, so the seed is not evicted by its own write.
    void SyncRendererWrites(const GuestMemoryMap& memory);
    std::uint64_t WriteLogCursor() const noexcept { return write_log_cursor_; }
    void Put(const MetalGuestTexture& image, std::uint64_t address, std::vector<std::byte> bytes,
             id<MTLTexture> texture);
    void Invalidate(std::uint64_t address, std::uint64_t size);
    using ProtectFn = std::function<std::uint64_t(std::uint64_t, std::uint64_t, std::uint32_t)>;
    using AckSeqFn = std::function<std::uint64_t()>;
    void SetWriteWatch(ProtectFn protect, AckSeqFn ack_seq);
    void OnGuestCpuWrite(std::uint64_t address, std::uint64_t size);
    void OnMemoryMappingChanged(std::uint64_t address, std::uint64_t size);
    std::size_t WatchedPageCount() const noexcept { return watched_pages_.size(); }
    bool IsPageWatched(std::uint64_t page) const noexcept { return watched_pages_.contains(page); }
    // Call at guest synchronization points: new GFX/ACE ingress or a satisfied memory wait.
    // Between them, an entry whose bytes matched once is reused without another comparison.
    // Renderer-side writes still go through Invalidate.
    void AdvanceEpoch() noexcept { ++epoch_; ++gfx_epoch_; }
    void AdvanceComputeEpoch() noexcept { ++epoch_; }
    std::uint64_t Epoch() const noexcept { return epoch_; }
    std::uint64_t GfxEpoch() const noexcept { return gfx_epoch_; }
    std::uint64_t StateGeneration() const noexcept { return state_gen_; }
    std::uint64_t BulkClearGeneration() const noexcept { return bulk_clear_gen_; }
    using EntryInvalidateFn = std::function<void(const void*)>;
    void SetEntryInvalidateCallback(EntryInvalidateFn fn) { on_entry_invalidate_ = std::move(fn); }
    void Clear();
    // Graphics batches borrow pointers. A texture that bypasses or leaves
    // the cache still needs an owner until the batch has been encoded.
    void SetDeferEviction(bool defer) {
        defer_eviction_ = defer;
        if (!defer) batch_textures_.clear();
    }
    std::uint64_t Hits() const noexcept { return hits_; }
    std::uint64_t Misses() const noexcept { return misses_; }
    // Hits that needed a byte comparison, as opposed to an epoch proof.
    std::uint64_t Compares() const noexcept { return compares_; }
    // Byte-compare telemetry since the last call: why a cached texture had to be re-validated.
    struct CompareStats {
        std::uint64_t watch_ack = 0;   // write-watch armed; first check after the protect is acked
        std::uint64_t blocked = 0;     // watch impossible (sub-page, noisy or GPU-protected pages)
        std::uint64_t unarmed = 0;     // not armed (yet) or watch fired and was disarmed
        std::uint64_t pending = 0;     // armed, protect not yet acknowledged by the guest
        std::uint64_t bytes = 0;
    };
    CompareStats TakeCompareStats() noexcept { return std::exchange(compare_stats_, CompareStats{}); }
    // Cache insertions, not draws. A snapshot may contain zeros for holes.
    struct PrtColorStats {
        std::uint64_t full{}, holes{}, trimmed{}, other{};
    };
    PrtColorStats TakePrtColorStats() noexcept { return std::exchange(prt_color_stats_, PrtColorStats{}); }
    std::size_t EntryCount() const noexcept { return entries_.size(); }
    std::size_t UsedBytes() const noexcept { return used_bytes_; }

private:
    struct GuestRange {
        std::uint64_t address;
        std::size_t size;
    };
    struct Entry {
        MetalGuestTexture image;
        std::vector<GuestRange> ranges;
        std::vector<std::byte> bytes;
        id<MTLTexture> texture;
        std::size_t charge;
        // Before zero suffix compression, the bytes concatenate every view mip in order.
        bool has_packed_mips;
        // Sparse PRT entries may span unmapped pages or omit unmapped leading mips.
        bool allow_sparse = false;
        // Ranges indexed in address_blocks_ (includes unmapped leading mips when sparse).
        std::vector<GuestRange> index_ranges;
        // Actually resident ranges for hardware MMU write-watch (empty => use ranges).
        std::vector<GuestRange> watch_ranges;
        const std::vector<GuestRange>& IndexedRanges() const noexcept {
            return index_ranges.empty() ? ranges : index_ranges;
        }
        const std::vector<GuestRange>& WatchedRanges() const noexcept {
            return allow_sparse ? watch_ranges : ranges;
        }
        // The epoch in which every snapshot byte last matched guest memory.
        std::uint64_t validated_epoch = 0;
        std::uint64_t validated_gfx_epoch = 0;
        // View-relative layers validated in layers_epoch, sorted and disjoint.
        std::uint64_t layers_epoch = 0;
        std::vector<MetalGuestTextureLayers> validated_layers;
        std::uint64_t gfx_layers_epoch = 0;
        std::vector<MetalGuestTextureLayers> validated_gfx_layers;
        // Hardware MMU write-watch state: once ack_seq >= watch_pending_seq and one
        // post-ack snapshot comparison succeeds, write_watched skips future memcmps.
        std::uint64_t watch_pending_seq = 0;
        bool watch_armed = false;
        bool write_watched = false;
        bool watch_blocked = false;
        bool bytes_released = false;
        // Ticket hits bypass the list. A small saturating counter lets a hot
        // texture survive scans without splicing the list on every draw.
        mutable std::uint8_t references = 0;
        void Reference() const noexcept {
            if (references < 4) ++references;
        }
        std::uint64_t snapshot_hash_lo = 0;
        std::uint64_t snapshot_hash_hi = 0;
        enum class WatchOrigin : std::uint8_t { Insert, Rearm, SyncOverflow, SyncOverlap };
        WatchOrigin watch_origin = WatchOrigin::Insert;
        std::chrono::steady_clock::time_point watch_retry_at{}; // When a blocked watch may retry.
        __unsafe_unretained id<MTLDevice> cached_device = nil;
        bool ValidatedIn(std::uint64_t epoch, std::span<const MetalGuestTextureLayers> sampled_layers,
                         bool for_compute = true) const;
        void MarkValidated(std::uint64_t epoch, std::span<const MetalGuestTextureLayers> sampled_layers,
                           bool for_compute = true);
        std::size_t MatchedBytes(const GuestMemoryMap& memory,
                                 std::span<const MetalGuestTextureLayers> sampled_layers) const;
        bool MatchesRange(const GuestMemoryMap& memory, std::uint64_t address,
                          std::size_t size, std::size_t offset) const;
    };
    using List = std::list<Entry>;
    template<typename Visit>
    void VisitOverlapping(std::uint64_t address, std::uint64_t size, Visit visit);
    Entry& Insert(Entry entry, std::uint64_t ack_before_read = 0);
    void Erase(List::iterator entry);
    void ReleaseSnapshotBytes(Entry& entry) noexcept;
    void ArmWriteWatch(Entry& entry, std::uint64_t ack_before_read = 0);
    void DisarmWriteWatch(Entry& entry);
    void DrainPendingUnprotects();
    // Narrow a write to nearby texture snapshots before testing exact byte spans.
    std::map<std::uint64_t, std::vector<List::iterator>> address_blocks_;
    List entries_;
    std::unordered_map<MetalGuestTexture, List::iterator, MetalGuestTextureHash> index_;
    ProtectFn protect_fn_;
    AckSeqFn ack_seq_fn_;
    struct WatchedPage {
        std::uint32_t refs = 0;
        std::uint64_t protect_seq = 0;
    };
    metal::WatchedPages<WatchedPage> watched_pages_;
    // Pages the guest CPU wrote while watched. A page is only "noisy" (unwatchable) for a cooldown
    // that grows with its fault count: texture streaming writes a pool page once, then the pages
    // stay read-only for the race, and a permanent block made every texture there byte-compare
    // on every validation (~200 MB/frame).
    struct NoisyPage {
        std::chrono::steady_clock::time_point last_write{};
        std::uint32_t faults = 0;
        // A streaming page can stall the guest every time the renderer
        // re-protects it. Keep checking the bytes while writes are frequent.
        static constexpr auto Cooldown(std::uint32_t count) {
            const auto intervals = count ? 1u << std::min(count - 1, 8u) : 0u;
            return std::chrono::milliseconds(250) * std::min(intervals, 240u);
        }
        std::chrono::steady_clock::time_point QuietAfter() const {
            return last_write + Cooldown(faults);
        }
    };
    std::unordered_map<std::uint64_t, NoisyPage> noisy_pages_;
    bool RetryBlockedWatch(Entry& entry) const;
    bool PageNoisy(std::uint64_t page, std::chrono::steady_clock::time_point now,
                   std::chrono::steady_clock::time_point* quiet_after = nullptr) const;
    std::vector<GuestRange> pending_unprotects_;
    std::uint64_t latest_protect_seq_ = 0;
    std::size_t max_bytes_;
    std::size_t used_bytes_ = 0;
    std::uint64_t epoch_ = 1;
    std::uint64_t gfx_epoch_ = 1;
    const GuestMemoryMap* write_log_owner_ = nullptr;
    std::uint64_t write_log_cursor_ = 0;
    std::uint64_t state_gen_ = 1;
    std::uint64_t bulk_clear_gen_ = 1;
    EntryInvalidateFn on_entry_invalidate_;
    std::vector<GuestMemoryRange> write_log_scratch_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t compares_ = 0;
    CompareStats compare_stats_;
    PrtColorStats prt_color_stats_;
    static constexpr std::size_t kFastCacheSlots = 8192;
    struct FastSlot {
        std::uint64_t generation = 1;
        std::optional<List::iterator> it;

        void Invalidate() {
            it.reset();
            ++generation;
        }
    };
    std::array<FastSlot, kFastCacheSlots> fast_cache_{};
    bool defer_eviction_ = false;
    std::vector<id<MTLTexture>> batch_textures_;
    void KeepForBatch(id<MTLTexture> texture) {
        if (defer_eviction_ && texture) batch_textures_.push_back(texture);
    }
    static std::size_t FastSlotFor(const MetalGuestTexture& image) noexcept;
};

struct MetalGuestTextureSliceSource {
    id<MTLTexture> texture = nil;
    std::uint32_t slice = 0;
    std::uint32_t level = 0;
};

struct MetalGuestTexturePatchSlice {
    std::uint32_t level = 0;
    std::uint32_t layer = 0;
    MetalGuestTextureSliceSource source{};
};

// Read a tracked, tiled 256-square D32 slice after its graphics-queue writer.
bool EncodeDirectShadowSlice(id<MTLCommandBuffer>, id<MTLBuffer>, NSUInteger offset, id<MTLTexture>, unsigned slice);

// A single immutable, read-only atlas. Only CPU planes whose entire guest
// representation still matches can be inherited. GPU planes are always refreshed.
struct MetalMixedCpuTemplate {
    MetalGuestTexture image{};
    id<MTLTexture> texture = nil;
    std::shared_ptr<std::atomic<MTLCommandBufferStatus>> status;
    std::vector<std::uint32_t> offsets;
    std::vector<std::byte> bytes;
    unsigned reused = 0;
};

// Sources are indexed by mip * layer count + layer. A nil texture uses CPU guest memory.
id<MTLTexture> UploadMixedGuestTexture(id<MTLCommandBuffer> commands, const GuestMemoryMap& memory,
                                            const MetalGuestTexture& image,
                                            std::span<const MetalGuestTextureSliceSource> sources,
                                            std::size_t& remaining_bytes, std::string& error,
                                            bool exact_ownership = false, std::uint32_t level_mask = ~0u,
                                            MTLTextureUsage usage = MTLTextureUsageShaderRead,
                                            std::optional<MetalGuestTextureLayers> layers = {},
                                            MetalMixedCpuTemplate* cpu_template = nullptr);

// Clones `base` into `recycled_dst` (or a new texture matching `base`) and applies only `patches`
// in GPU stream order using a single Metal blit encoder (GPU slice copies + staging buffer copies
// for any CPU-sourced slices).
id<MTLTexture> PatchMixedGuestTexture(id<MTLCommandBuffer> commands, const GuestMemoryMap& memory,
                                      const MetalGuestTexture& image, id<MTLTexture> base,
                                      id<MTLTexture> recycled_dst,
                                      std::span<const MetalGuestTexturePatchSlice> patches,
                                      std::size_t& remaining_bytes, std::string& error,
                                      bool exact_ownership = false);

struct MetalGuestStorageWriteback {
    std::uint64_t address;
    std::vector<std::byte> bytes;
};

// Reads a completed storage image back into staged guest slices, preserving padding.
[[nodiscard]] bool ReadBackGuestStorageTexture(id<MTLTexture> texture, const GuestMemoryMap& memory,
                                               const MetalGuestTexture& image,
                                               std::vector<MetalGuestStorageWriteback>& writes,
                                               std::string& error, std::uint32_t level_mask,
                                               bool allow_gpu_owned = false,
                                               std::optional<MetalGuestTextureLayers> layers = std::nullopt,
                                               bool only_gpu_written = false);
id<MTLTexture> MakeGuestColorSampleView(id<MTLTexture> texture, const MetalGuestTexture& image,
                                      NSUInteger first_slice = 0);
id<MTLTexture> MakeGuestComputeImageView(id<MTLTexture> texture, const MetalGuestTexture& image,
                                       NSUInteger first_mip, NSUInteger first_slice, bool storage);
// Exact read-only packed-color layer. The caller owns producer ordering
// and must verify complete, unmodified content for the selected slice.
id<MTLTexture> MakeDirectStorageLayer(id<MTLTexture> texture, const MetalColorSurface& surface,
                                     const MetalGuestTexture& image);
id<MTLSamplerState> MakeGuestSampler(id<MTLDevice> device, const MetalGuestSampler& sampler,
                                    std::string& error);
// Only for validated Direct pixel-coordinate samplers. Keep these out of
// the normalized sampler cache, which intentionally ignores S# bit 15.
id<MTLSamplerState> MakeDirectPixelSampler(id<MTLDevice> device, bool linear, std::string& error,
                                          bool transparent_border = false);

} // namespace armgt
