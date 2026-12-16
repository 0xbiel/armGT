#include "armgt/metal_shader_selection.hpp"
#include "metal_compile_profile.h"
#include "metal_pipeline_demand_trace.h"
#include "metal_pipeline_schedule.h"
#include "metal_fragment_alias.h"
#include "metal_compile_demand.h"
#include "metal_compute_image_lod.h"
#include "metal_fragment_candidates.h"
#include "metal_fragment_hints.h"
#include "metal_direct_state.h"
#include "metal_direct_eqaa.h"
#include "metal_direct_image_snapshot.h"
#include "metal_direct_link.h"
#include "metal_protected_pages.h"

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_backend.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_draw_geometry.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <utility>
#include <mutex>
#include <condition_variable>
#include <thread>
#if defined(__APPLE__)
#include <pthread.h>
#endif
#include <string_view>
#include <unordered_map>
#include <variant>

namespace armgt {
namespace {

using Kind = MetalGraphicsProgramKind;
using Stage = MetalGuestGraphicsStage;
enum class ProgramMatch { Missing, Ambiguous, CompileFailed };
using Selection = std::variant<std::size_t, ProgramMatch>;

// Telemetry: programs that add a new shader-code bucket vs. re-specializations of code that
// already has programs (each extra variant lengthens every matching scan for that code).
struct BucketStats {
    std::atomic<std::uint64_t> new_code{0};
    std::atomic<std::uint64_t> respecialized{0};
    std::atomic<std::uint64_t> max_bucket{0};
};
BucketStats g_raster_bucket_stats;
BucketStats g_tess_bucket_stats;
void NoteBucketGrowth(BucketStats& stats, std::size_t size) {
    (size == 1 ? stats.new_code : stats.respecialized).fetch_add(1, std::memory_order_relaxed);
    auto prev = stats.max_bucket.load(std::memory_order_relaxed);
    while (size > prev && !stats.max_bucket.compare_exchange_weak(prev, size, std::memory_order_relaxed)) {}
}

std::uint64_t HashCodeWords(std::span<const std::uint32_t> words) noexcept {
    if (words.empty()) return 0;
    const std::string_view bytes{reinterpret_cast<const char*>(words.data()), words.size_bytes()};
    return static_cast<std::uint64_t>(std::hash<std::string_view>{}(bytes));
}

struct StageKey {
    std::uint64_t code_hash = 0;
    std::uint32_t resources1 = 0;
    std::uint32_t resources2 = 0;

    bool operator==(const StageKey&) const = default;
};

inline std::size_t MixHash(std::size_t h, std::uint64_t v) noexcept {
    h ^= std::hash<std::uint64_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

struct RasterKey {
    StageKey vs;
    StageKey ps;
    bool has_ps = false;

    bool operator==(const RasterKey&) const = default;
};

struct RasterKeyHash {
    std::size_t operator()(const RasterKey& k) const noexcept {
        std::size_t h = k.has_ps ? 1u : 0u;
        h = MixHash(h, k.vs.code_hash);
        h = MixHash(h, (std::uint64_t{k.vs.resources1} << 32) | k.vs.resources2);
        if (k.has_ps) {
            h = MixHash(h, k.ps.code_hash);
            h = MixHash(h, (std::uint64_t{k.ps.resources1} << 32) | k.ps.resources2);
        }
        return h;
    }
};

struct QuadStageKey {
    std::array<StageKey, 4> stages{};

    bool operator==(const QuadStageKey&) const = default;
};

struct QuadStageKeyHash {
    std::size_t operator()(const QuadStageKey& k) const noexcept {
        std::size_t h = 0;
        for (const auto& s : k.stages) {
            h = MixHash(h, s.code_hash);
            h = MixHash(h, (std::uint64_t{s.resources1} << 32) | s.resources2);
        }
        return h;
    }
};

struct SimpleRasterKey {
    std::uint64_t vs_addr = 0;
    std::uint32_t vs_r1 = 0;
    std::uint32_t vs_r2 = 0;
    std::uint64_t ps_addr = 0;
    std::uint32_t ps_r1 = 0;
    std::uint32_t ps_r2 = 0;
    bool depth_only = false;
    bool ordinary_only = false;
    bool prefer_direct = false;

    bool operator==(const SimpleRasterKey&) const = default;
};

struct SimpleRasterKeyHash {
    std::size_t operator()(const SimpleRasterKey& k) const noexcept {
        std::size_t h = (k.depth_only ? 1u : 0u) | (k.ordinary_only ? 2u : 0u) |
                        (k.prefer_direct ? 4u : 0u);
        h = MixHash(h, k.vs_addr);
        h = MixHash(h, (std::uint64_t{k.vs_r1} << 32) | k.vs_r2);
        h = MixHash(h, k.ps_addr);
        h = MixHash(h, (std::uint64_t{k.ps_r1} << 32) | k.ps_r2);
        return h;
    }
};

// Material variants often differ only in a few image descriptor bits. Index those
// bits once per code bucket. Every candidate still goes through the full matcher.
struct FragmentVariants {
    using Word = MetalVerifiedShaderProgram::QuickDescWord;
    std::vector<Word> discriminators;
    std::unordered_map<std::size_t, std::vector<std::size_t>> groups;
    std::unique_ptr<metal::FragmentCandidates> mixed;

    bool Enabled() const noexcept { return mixed || !groups.empty(); }

    void Build(std::span<const MetalVerifiedRasterPrograms> profiles, std::span<const std::size_t> indices) {
        if (indices.size() < 8) return;
        const auto& first = profiles[indices.front()].fragment;
        if (!first || !first->srt || !first->program.srt_prog_hash) return;
        const auto& words = first->program.quick_desc_words;
        std::vector<std::uint32_t> differing(words.size());
        bool uniform = true;
        for (auto index : indices) {
            const auto& stage = profiles[index].fragment;
            if (!stage || !stage->srt || !stage->srt->peek_shared_flat ||
                stage->srt->dword_count != first->srt->dword_count ||
                stage->program.srt_prog_hash != first->program.srt_prog_hash ||
                !stage->program.matches_specialization) return;
            const auto& other = stage->program.quick_desc_words;
            if (!uniform || other.size() != words.size()) {
                uniform = false;
                continue;
            }
            for (std::size_t i = 0; i < words.size(); ++i) {
                if (words[i].offset != other[i].offset || words[i].mask != other[i].mask ||
                    words[i].offset >= stage->srt->dword_count) {
                    uniform = false;
                    break;
                }
                differing[i] |= words[i].value ^ other[i].value;
            }
        }
        if (!uniform) {
            if (indices.size() >= 32) {
                auto filter = std::make_unique<metal::FragmentCandidates>();
                if (filter->Build(indices, first->srt->dword_count, [&](std::size_t i) -> const auto& {
                        return profiles[i].fragment->program.quick_desc_words;
                    })) mixed = std::move(filter);
            }
            return;
        }
        std::vector<std::size_t> positions;
        for (std::size_t i = 0; i < words.size(); ++i) {
            if (!differing[i]) continue;
            positions.push_back(i);
            discriminators.push_back(words[i]);
        }
        if (positions.empty()) return;
        for (auto index : indices) {
            const auto& descriptors = profiles[index].fragment->program.quick_desc_words;
            std::size_t key = 0;
            for (auto i : positions) key = MixHash(key, descriptors[i].value);
            groups[key].push_back(index);
        }
    }

    std::vector<std::size_t>* Lookup(std::span<const std::uint32_t> flat) {
        if (mixed) return &mixed->Lookup(flat);
        std::size_t key = 0;
        for (const auto& word : discriminators) key = MixHash(key, flat[word.offset] & word.mask);
        const auto it = groups.find(key);
        return it == groups.end() ? nullptr : &it->second;
    }
};

struct RasterCandidates {
    std::vector<std::size_t> indices;
    std::vector<std::size_t> direct;
};

struct SimpleRasterHit : RasterCandidates {
    std::uint64_t validated_epoch = 0;
    std::uint64_t vs_code_hash = 0;
    std::uint64_t ps_code_hash = 0;
    // These identify the exact snapshots compared word for word when
    // building indices. A fresh read must rebuild the candidate list.
    std::uint64_t vs_snapshot = 0, ps_snapshot = 0;
    bool single_simple = false;
    std::uint16_t vs_spec_mask = 0xffffu;
    std::uint16_t ps_spec_mask = 0xffffu;
    bool write_watched = false;
    FragmentVariants variants;
};

struct CachedSnapshot {
    MetalGuestShader shader;
    std::uint64_t code_hash = 0;
    std::uint64_t validated_epoch = 0;
    std::uint64_t revision = 0;
    std::uint64_t watch_pending_seq = 0;
    bool watch_armed = false;
    bool write_watched = false;

    std::uint64_t ByteExtent() const {
        return shader.record_offset + shader.record.size();
    }
};

} // namespace

struct MetalGraphicsProgramIndex::Impl {
    const MetalVerifiedRasterPrograms* raster_data = nullptr;
    std::size_t indexed_raster = 0;
    std::unordered_map<RasterKey, RasterCandidates, RasterKeyHash> raster_buckets;
    // Shader reads may publish GPU writes and invalidate the index during a match.
    std::unordered_map<SimpleRasterKey, std::shared_ptr<SimpleRasterHit>, SimpleRasterKeyHash> simple_raster_hits;
    std::uint64_t code_generation = 0;
    std::uint64_t next_snapshot = 0;
    // Last program that matched a draw with these exact program registers (incl. user data).
    // Specialized buckets hold up to ~200 variants; scanning them runs one specialization
    // check per candidate for every draw. Trying the hint first is one check on a repeat draw.
    struct MatchHint {
        std::uint64_t key = 0;
        std::size_t index = 0;
        std::uint64_t bucket_id = 0;
    };
    static constexpr std::size_t kMatchHintSlots = 16384;
    std::array<MatchHint, kMatchHintSlots> match_hints{};
    void ClearMatchHints() noexcept {
        for (auto& h : match_hints) h.bucket_id = 0;
    }

    const MetalVerifiedTessellationPrograms* tess_data = nullptr;
    std::size_t indexed_tess = 0;
    std::unordered_map<QuadStageKey, std::vector<std::size_t>, QuadStageKeyHash> tess_buckets;

    const MetalVerifiedGeometryPrograms* geom_data = nullptr;
    std::size_t indexed_geom = 0;
    std::unordered_map<QuadStageKey, std::vector<std::size_t>, QuadStageKeyHash> geom_buckets;

    static constexpr std::uint64_t kPageSize = 16384u;
    static constexpr std::uint64_t kPageMask = kPageSize - 1u;

    std::map<std::uint64_t, CachedSnapshot> code_cache;
    metal::WatchedPages<std::uint64_t> watched_pages;
    std::function<std::uint64_t(std::uint64_t, std::uint64_t)> protect_ro_fn;
    std::function<std::uint64_t()> ack_seq_fn;
    std::uint64_t max_snapshot_bytes = 0;
    std::uint64_t epoch = 1;

    void ArmCodeWatch(const GuestMemoryMap& memory, std::uint64_t address, std::size_t bytes,
                      CachedSnapshot& snap, bool freshly_read) {
        if (!protect_ro_fn || !ack_seq_fn || !bytes || address > UINT64_MAX - bytes ||
            bytes > kMaxMetalGraphicsShaderWords * sizeof(std::uint32_t) + snap.shader.record.size()) return;
        const std::uint64_t first_page = address & ~kPageMask;
        const std::uint64_t last_page = (address + bytes - 1u) & ~kPageMask;
        const std::uint64_t span_bytes = (last_page - first_page) + kPageSize;
        if (memory.IsRangeGpuWritten(first_page, span_bytes) ||
            memory.RangeMayFileAlias(first_page, span_bytes)) {
            return;
        }
        bool all_watched = true;
        std::uint64_t max_seq = 0;
        for (std::uint64_t p = first_page;; p += kPageSize) {
            const auto it = watched_pages.find(p);
            if (it == watched_pages.end()) {
                all_watched = false;
                break;
            }
            max_seq = std::max(max_seq, it->second);
            if (p == last_page) break;
        }
        if (!all_watched) {
            const std::uint64_t seq = protect_ro_fn(first_page, span_bytes);
            if (seq == 0) return;
            max_seq = std::max(max_seq, seq);
            for (std::uint64_t p = first_page;; p += kPageSize) {
                auto& entry = watched_pages[p];
                entry = std::max(entry, seq);
                if (p == last_page) break;
            }
        }
        snap.watch_armed = true;
        snap.watch_pending_seq = max_seq;
        if (all_watched && freshly_read && ack_seq_fn() >= max_seq) {
            snap.write_watched = true;
        }
    }

    void DropWatchedPages(std::uint64_t address, std::uint64_t size) {
        if (!size || watched_pages.empty()) return;
        const std::uint64_t first_page = address & ~kPageMask;
        const std::uint64_t end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
        const std::uint64_t last_page = (end - 1u) & ~kPageMask;
        bool dropped_any = false;
        if (watched_pages.size() <= ((last_page - first_page) / kPageSize + 1u)) {
            dropped_any = watched_pages.erase_range(first_page, last_page);
        } else {
            for (std::uint64_t p = first_page;; p += kPageSize) {
                if (watched_pages.erase(p)) dropped_any = true;
                if (p == last_page) break;
            }
        }
        if (!dropped_any) return;
        const std::uint64_t page_range_end =
            last_page > UINT64_MAX - kPageSize ? UINT64_MAX : last_page + kPageSize;
        const std::uint64_t earliest = first_page - std::min(first_page, max_snapshot_bytes);
        for (auto it = code_cache.lower_bound(earliest); it != code_cache.end(); ++it) {
            const auto start = it->first;
            if (start >= page_range_end) break;
            const auto bytes = it->second.ByteExtent();
            const auto snap_end = bytes > UINT64_MAX - start ? UINT64_MAX : start + bytes;
            if (snap_end > first_page) {
                it->second.write_watched = false;
                it->second.watch_armed = false;
                it->second.watch_pending_seq = 0;
            }
        }
        for (auto& [_, hit] : simple_raster_hits) {
            hit->write_watched = false;
        }
    }

    void Clear() {
        raster_data = nullptr;
        indexed_raster = 0;
        raster_buckets.clear();
        simple_raster_hits.clear();
        ClearMatchHints();
        tess_data = nullptr;
        indexed_tess = 0;
        tess_buckets.clear();
        geom_data = nullptr;
        indexed_geom = 0;
        geom_buckets.clear();
        code_cache.clear();
        ++code_generation;
        watched_pages.clear();
        max_snapshot_bytes = 0;
        ++epoch;
    }

    void InvalidateCode(std::uint64_t address, std::uint64_t size) {
        if (!size) return;
        if (code_cache.empty()) return;
        const auto earliest = address - std::min(address, max_snapshot_bytes);
        bool erased_any = false;
        for (auto it = code_cache.lower_bound(earliest); it != code_cache.end();) {
            const auto start = it->first;
            if (start >= address && start - address >= size) break;
            const auto bytes = it->second.ByteExtent();
            const bool overlaps = address < start ? (start - address < size)
                                                  : (address - start < bytes);
            if (overlaps) {
                it = code_cache.erase(it);
                erased_any = true;
            } else {
                ++it;
            }
        }
        if (erased_any) {
            ++code_generation;
            simple_raster_hits.clear();
            ClearMatchHints();
        }
    }

    void SyncRaster(std::span<const MetalVerifiedRasterPrograms> raster) {
        if (raster.size() < indexed_raster ||
            (indexed_raster > 0 && raster.data() != raster_data)) {
            raster_buckets.clear();
            simple_raster_hits.clear();
            indexed_raster = 0;
        }
        raster_data = raster.data();
        if (indexed_raster == raster.size()) return;
        std::vector<RasterKey> dirty_keys;
        dirty_keys.reserve(raster.size() - indexed_raster);
        for (std::size_t i = indexed_raster; i < raster.size(); ++i) {
            const auto& p = raster[i];
            RasterKey key{};
            key.vs = {HashCodeWords(p.vertex.program.gcn), p.vertex.program.resources1,
                      p.vertex.program.resources2};
            key.has_ps = p.fragment.has_value();
            if (p.fragment) {
                key.ps = {HashCodeWords(p.fragment->program.gcn), p.fragment->program.resources1,
                          p.fragment->program.resources2};
            }
            auto& bucket = raster_buckets[key];
            bucket.indices.push_back(i);
            if (p.direct) bucket.direct.push_back(i);
            NoteBucketGrowth(g_raster_bucket_stats, bucket.indices.size());
            dirty_keys.push_back(key);
        }
        if (!simple_raster_hits.empty() && !dirty_keys.empty()) {
            std::erase_if(simple_raster_hits, [&](const auto& entry) {
                const auto& fk = entry.first;
                const auto& hv = *entry.second;
                const bool has_ps = fk.ps_addr != 0;
                for (const auto& dk : dirty_keys) {
                    if (dk.has_ps == has_ps &&
                        dk.vs.code_hash == hv.vs_code_hash &&
                        dk.vs.resources1 == fk.vs_r1 && dk.vs.resources2 == fk.vs_r2 &&
                        (!has_ps || (dk.ps.code_hash == hv.ps_code_hash &&
                                     dk.ps.resources1 == fk.ps_r1 && dk.ps.resources2 == fk.ps_r2))) {
                        return true;
                    }
                }
                return false;
            });
        }
        indexed_raster = raster.size();
    }

    void SyncTessellation(std::span<const MetalVerifiedTessellationPrograms> tess) {
        if (tess.size() < indexed_tess ||
            (indexed_tess > 0 && tess.data() != tess_data)) {
            tess_buckets.clear();
            indexed_tess = 0;
        }
        tess_data = tess.data();
        for (std::size_t i = indexed_tess; i < tess.size(); ++i) {
            const auto& p = tess[i];
            QuadStageKey key{std::array<StageKey, 4>{{
                {HashCodeWords(p.local.program.gcn), p.local.program.resources1, p.local.program.resources2},
                {HashCodeWords(p.hull.program.gcn), p.hull.program.resources1, p.hull.program.resources2},
                {HashCodeWords(p.domain.program.gcn), p.domain.program.resources1, p.domain.program.resources2},
                {HashCodeWords(p.fragment.program.gcn), p.fragment.program.resources1, p.fragment.program.resources2},
            }}};
            auto& bucket = tess_buckets[key];
            bucket.push_back(i);
            NoteBucketGrowth(g_tess_bucket_stats, bucket.size());
        }
        indexed_tess = tess.size();
    }

    void SyncGeometry(std::span<const MetalVerifiedGeometryPrograms> geom) {
        if (geom.size() < indexed_geom ||
            (indexed_geom > 0 && geom.data() != geom_data)) {
            geom_buckets.clear();
            indexed_geom = 0;
        }
        geom_data = geom.data();
        for (std::size_t i = indexed_geom; i < geom.size(); ++i) {
            const auto& p = geom[i];
            QuadStageKey key{std::array<StageKey, 4>{{
                {HashCodeWords(p.export_stage.program.gcn), p.export_stage.program.resources1,
                 p.export_stage.program.resources2},
                {HashCodeWords(p.geometry_stage.program.gcn), p.geometry_stage.program.resources1,
                 p.geometry_stage.program.resources2},
                {HashCodeWords(p.copy_shader.gcn), p.copy_shader.resources1, p.copy_shader.resources2},
                {HashCodeWords(p.fragment.program.gcn), p.fragment.program.resources1,
                 p.fragment.program.resources2},
            }}};
            geom_buckets[key].push_back(i);
        }
        indexed_geom = geom.size();
    }
};

MetalGraphicsProgramIndex::MetalGraphicsProgramIndex() : impl_(std::make_unique<Impl>()) {}
MetalGraphicsProgramIndex::~MetalGraphicsProgramIndex() = default;
MetalGraphicsProgramIndex::MetalGraphicsProgramIndex(MetalGraphicsProgramIndex&&) noexcept = default;
MetalGraphicsProgramIndex& MetalGraphicsProgramIndex::operator=(MetalGraphicsProgramIndex&&) noexcept = default;

void MetalGraphicsProgramIndex::SetWriteWatch(
    std::function<std::uint64_t(std::uint64_t, std::uint64_t)> protect_ro_fn,
    std::function<std::uint64_t()> ack_seq_fn) {
    if (!impl_) return;
    impl_->protect_ro_fn = std::move(protect_ro_fn);
    impl_->ack_seq_fn = std::move(ack_seq_fn);
}

void MetalGraphicsProgramIndex::OnGuestCpuWrite(std::uint64_t address, std::uint64_t size) {
    if (!impl_) return;
    impl_->DropWatchedPages(address, size);
    impl_->InvalidateCode(address, size);
}

void MetalGraphicsProgramIndex::OnMemoryMappingChanged(std::uint64_t address, std::uint64_t size) {
    if (!impl_) return;
    impl_->DropWatchedPages(address, size);
    impl_->InvalidateCode(address, size);
}

bool MetalGraphicsProgramIndex::IsPageWatched(std::uint64_t page_address) const noexcept {
    return impl_ && impl_->watched_pages.contains(page_address);
}

void MetalGraphicsProgramIndex::InvalidateCode(std::uint64_t address, std::uint64_t size) {
    if (impl_) impl_->InvalidateCode(address, size);
}

void MetalGraphicsProgramIndex::Clear() {
    if (impl_) impl_->Clear();
}

namespace {

struct GraphicsProgramCache {
    std::vector<MetalVerifiedRasterPrograms>& raster;
    std::vector<MetalVerifiedTessellationPrograms>& tessellation;
    std::vector<MetalVerifiedGeometryPrograms>* geometry;
    const MetalGraphicsProgramCompilers& compilers;
};

template <typename Profile, typename Match>
Selection FindProgram(std::span<const Profile> profiles, const Match& matches) {
    Selection selected = ProgramMatch::Missing;
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (!matches(profiles[i])) continue;
        if (std::holds_alternative<std::size_t>(selected)) return ProgramMatch::Ambiguous;
        selected = i;
    }
    return selected;
}

struct SelectionScanStats {
    std::atomic<std::uint64_t> draws{0}, hint_hits{0}, scans{0}, evals{0}, closure_ns{0}, closures{0};
};
SelectionScanStats g_selection_scan_stats;
const bool g_trace_select = std::getenv("ARMGT_TRACE_SELECT") != nullptr;

// Record the checks already made by selection. Re-reading a live descriptor
// for a diagnostic could itself publish writes or observe a different epoch.
struct DirectMatchProbe {
    std::size_t ps_words{}, vs_words{};
    unsigned context{}, pixel{}, vertex{};
    bool operator==(const DirectMatchProbe&) const = default;

    static bool Enabled(const MetalGuestDraw& draw) {
        static const auto* path = std::getenv("ARMGT_DIRECT_PASS_PROBE");
        return path && *path && draw.state.primitive == 5 && draw.count == 4;
    }
    bool Reject(const MetalVerifiedRasterPrograms& p, unsigned& reason) {
        if (p.direct && p.fragment) {
            ps_words = p.fragment->program.gcn.size();
            vs_words = p.vertex.program.gcn.size();
            ++reason;
        }
        return false;
    }
    void Report() const {
        static thread_local std::array<DirectMatchProbe, 64> seen{};
        static thread_local std::size_t count{};
        if (count == seen.size() || std::find(seen.begin(), seen.begin() + count, *this) != seen.begin() + count) return;
        seen[count++] = *this;
        std::fprintf(stderr, "[armgt-direct-match-blocked] ps_words=%zu vs_words=%zu context=%u pixel=%u vertex=%u\n",
                     ps_words, vs_words, context, pixel, vertex);
    }
};

// A draw can have many variants with the same resource table but different texture formats.
// Borrow one verified walk while rejecting variants. A lookup for another stage replaces it.
struct StageMatcher {
    const MetalShaderInputMemory& memory;
    bool multiple_variants;
    const MetalGuestGraphicsProgram* owner = nullptr;
    std::uint64_t walk_hash = 0;
    std::span<const std::uint32_t> flat{};

    bool Check(const MetalGuestGraphicsProgram& guest, const MetalVerifiedShaderStage& stage) {
        const auto& expected = stage.program;
        const auto ud = guest.UserData();
        for (const auto& reg : expected.user_registers) {
            if (reg.user_register >= ud.size() || (ud[reg.user_register] & reg.mask) != reg.value) return false;
        }
        if (!expected.matches_specialization) return true;
        if (multiple_variants && memory.reuse_epoch && expected.srt_prog_hash &&
            !expected.quick_desc_words.empty() && stage.srt && stage.srt->peek_shared_flat) {
            if (owner != &guest || walk_hash != expected.srt_prog_hash || flat.size() != stage.srt->dword_count) {
                flat = stage.srt->PeekVerifiedWords(memory, ud);
                owner = &guest;
                walk_hash = expected.srt_prog_hash;
            }
            if (!flat.empty()) {
                for (const auto& word : expected.quick_desc_words) {
                    if (word.offset >= flat.size() || (flat[word.offset] & word.mask) != word.value) return false;
                }
                if (expected.matches_screened_flat) {
                    owner = nullptr;
                    return expected.matches_screened_flat(memory, guest, flat);
                }
            }
        }
        owner = nullptr;
        if (!g_trace_select) return expected.matches_specialization(memory, guest);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = expected.matches_specialization(memory, guest);
        g_selection_scan_stats.closure_ns.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
        g_selection_scan_stats.closures.fetch_add(1, std::memory_order_relaxed);
        return ok;
    }
};

template <typename Profile, typename Match>
Selection FindProgramInBucket(std::span<const Profile> profiles, std::span<const std::size_t> bucket,
                              const Match& matches, bool stop_on_first = false) {
    Selection selected = ProgramMatch::Missing;
    if (g_trace_select) g_selection_scan_stats.scans.fetch_add(1, std::memory_order_relaxed);
    for (const std::size_t i : bucket) {
        if (g_trace_select) g_selection_scan_stats.evals.fetch_add(1, std::memory_order_relaxed);
        if (!matches(profiles[i])) continue;
        if (stop_on_first) return i;
        if (std::holds_alternative<std::size_t>(selected)) return ProgramMatch::Ambiguous;
        selected = i;
    }
    return selected;
}

// A feedback snapshot must follow the previous draw's stores. Resolve indirect SRT T#s
// via the cached SRT walk when descriptors live past the 16 inline user registers.
struct ActiveColorRanges {
    // CB0 can also write its separate fast-clear metadata.
    std::array<std::pair<std::uint64_t, std::uint64_t>, kMetalColorTargetCount + 1> ranges{};
    std::size_t count = 0;
    const MetalDepthStrideTable* depth_strides = nullptr;
    bool unknown = false;
};

ActiveColorRanges ResolveActiveColorRanges(const MetalGraphicsState& state) {
    ActiveColorRanges out{};
    for (std::size_t slot = 0; slot < kMetalColorTargetCount; ++slot) {
        const auto& target = state.ColorTarget(slot);
        const auto mask = 0xfu << (slot * 4);
        if (!target.base || !(state.color_target_mask & mask) || !(state.color_export & mask)) continue;
        std::optional<MetalColorSurface> surface;
        if (slot == 0 && (target.info & kMetalColorFastClear)) {
            // Use the same validation as the render pass. A single-sample
            // HDR target with a separate CMASK is not a plain color surface.
            std::string error;
            const auto clear = ResolveMetalColorFastClear(state, error);
            if (!clear) { out.unknown = true; return out; }
            surface = clear->surface;
            out.ranges[out.count++] = {clear->cmask_address, clear->cmask_address + clear->cmask_bytes};
        } else {
            surface = ResolveMetalColorTarget(target);
        }
        if (!surface) { out.unknown = true; return out; }
        const auto stride = surface->GuestSliceBytes();
        if (!stride) { out.unknown = true; return out; }
        out.ranges[out.count++] = {
            surface->address + *stride * surface->slices.first,
            surface->address + *stride * surface->slices.End(),
        };
    }
    return out;
}

bool HasWritableShaderResource(const MetalVerifiedShaderStage& shader) {
    return std::ranges::any_of(shader.buffers, &MetalVerifiedShaderBuffer::writable) ||
           std::ranges::any_of(shader.images, &MetalVerifiedShaderImage::writable);
}

bool MaySampleDrawColor(const MetalShaderInputMemory& memory, const MetalGraphicsState& state,
                        const ActiveColorRanges& active_colors,
                        const MetalVerifiedShaderStage& shader, Stage stage) {
    if (shader.images.empty()) return false;
    if (active_colors.unknown) return true;
    if (active_colors.count == 0) return false;
    const auto registers = state.Program(stage).UserData();
    std::span<const std::uint32_t> words = registers;
    const bool needs_srt = std::ranges::any_of(shader.images, [&](const auto& image) {
        return !image.FitsIn(registers.size());
    });
    static thread_local std::vector<std::uint32_t> flat;
    static thread_local std::string srt_error;
    if (needs_srt) {
        if (!shader.srt || !shader.srt->refresh || shader.srt->dword_count < registers.size()) {
            return true;
        }
        const auto& srt = *shader.srt;
        words = srt.PeekVerifiedWords(memory, registers);
        if (words.empty()) {
            flat.resize(srt.dword_count);
            srt_error.clear();
            if (!srt.refresh(memory, registers, flat, srt_error)) return true;
            words = flat;
        }
    }
    static thread_local std::vector<GuestMemoryRange> mirrors;
    std::uint64_t max_color_end = 0;
    for (std::size_t i = 0; i < active_colors.count; ++i) {
        if (active_colors.ranges[i].second > max_color_end) max_color_end = active_colors.ranges[i].second;
    }
    const bool has_aliases = memory.map.HasFileAliases();
    return std::ranges::any_of(shader.images, [&](const auto& image) {
        std::array<std::uint32_t, 8> image_words{};
        if (!image.ReadWords(words, image_words)) return true;
        if (image.convert_cube_to_2d_array) {
            image_words[3] = (image_words[3] & 0x0fffffffu) | (13u << 28);
            const auto cubes = (image_words[4] & 0x1fffu) + 1u;
            image_words[4] = (image_words[4] & ~0x1fffu) | ((cubes * 6u - 1u) & 0x1fffu);
        }
        const std::span<const std::uint32_t, 8> descriptor{image_words};
        const bool depth = image.format == MetalGuestTextureFormat::Depth16 ||
                           image.format == MetalGuestTextureFormat::Depth32;
        const auto data_format = (descriptor[1] >> 20) & 63u;
        const bool null_image = !(descriptor[0] | (descriptor[1] & 63u)) || !(descriptor[3] & (1u << 31)) ||
                                data_format == 0u || (!image.writable && HasInvalidMsaaArrayLevels(descriptor[3])) ||
                                (depth && data_format != 2u && data_format != 4u);
        if (null_image && image.allow_null) return false;
        if (!has_aliases && !depth && MetalGuestTextureAddress(descriptor[0], descriptor[1]) >= max_color_end) {
            return false;
        }
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
        if (depth) {
            const auto dsample = DecodeMetalGuestSampledDepth(descriptor, image.format, image.type);
            if (!dsample) return true;
            if (!has_aliases && dsample->surface.address >= max_color_end) return false;
            auto slice_bytes = dsample->FeedbackSliceBytes();
            if (!slice_bytes && active_colors.depth_strides) {
                slice_bytes = active_colors.depth_strides->Lookup(*dsample);
            }
            if (!slice_bytes) return true;
            begin = dsample->surface.address + slice_bytes * dsample->slices.first;
            end = dsample->surface.address + slice_bytes * dsample->slices.End();
        } else {
            MetalGuestTextureFormat fmt = image.format;
            if (image.dynamic_float_format) {
                if (const auto live_fmt = DecodeMetalGuestFloatTextureFormat(descriptor[1])) {
                    fmt = *live_fmt;
                }
            }
            const auto* sample = DecodeMetalGuestTextureCached(descriptor, fmt, image.type);
            if (!sample) return true;
            begin = sample->address + sample->mips.front().guest_offset;
            end = sample->address + sample->GuestReadBytes();
        }
        for (std::size_t i = 0; i < active_colors.count; ++i) {
            const auto [color_begin, color_end] = active_colors.ranges[i];
            if (begin < color_end && color_begin < end) return true;
        }
        if (end <= begin) return true;
        if (!memory.map.RangeMayFileAlias(begin, end - begin)) return false;
        mirrors.clear();
        memory.map.AppendAliasedRanges({begin, end - begin}, mirrors);
        for (auto mirror : mirrors) {
            for (std::size_t i = 0; i < active_colors.count; ++i) {
                const auto [color_begin, color_end] = active_colors.ranges[i];
                if (mirror.address < color_end && color_begin < mirror.address + mirror.size) return true;
            }
        }
        return false;
    });
}

bool CanBatch(const MetalGuestDraw& first, const MetalGuestDraw& next, Kind kind) {
    const auto& a = first.state;
    const auto& b = next.state;
    const bool same_metadata = !(a.color.info & (1u << 13)) ||
        (a.color_cmask_base == b.color_cmask_base && a.color_cmask_slice == b.color_cmask_slice &&
         a.color_clear_words == b.color_clear_words);
    const bool same_color = same_metadata && a.color == b.color && a.color_export == b.color_export &&
        a.additional_colors == b.additional_colors && a.color_target_mask == b.color_target_mask &&
        a.shaders.color_shader_mask == b.shaders.color_shader_mask &&
        a.shaders.blend_control == b.shaders.blend_control && a.shaders.color_control == b.shaders.color_control &&
        a.shaders.color_base == b.shaders.color_base;
    const auto prim_class = [](std::uint32_t p) -> int {
        if (p == 1) return 1; // Point
        if (p == 2 || p == 3 || p == 18) return 2; // Line
        return 3; // Triangle / Quad / Fan
    };
    return a.viewport == b.viewport && a.depth == b.depth && !(a.depth.render_control & 1u) &&
           prim_class(a.primitive) == prim_class(b.primitive) &&
           (kind == Kind::DepthOnly || same_color) &&
           (kind != Kind::Tessellation ||
            (first.indices.has_value() == next.indices.has_value() &&
             first.state.index_type == next.state.index_type &&
             (first.state.ls_hs_config & ~0xffu) == (next.state.ls_hs_config & ~0xffu) &&
             first.state.tess_config == next.state.tess_config));
}

std::optional<std::vector<MetalGraphicsBatch>> SelectBatches(
    const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> draws,
    std::span<const MetalVerifiedRasterPrograms> raster,
    std::span<const MetalVerifiedTessellationPrograms> tessellation, std::string& error,
    std::span<const MetalVerifiedGeometryPrograms> geometry,
    const MetalDepthStrideTable& depth_strides,
    std::optional<GraphicsProgramCache> cache = std::nullopt,
    MetalGraphicsProgramIndex* program_index = nullptr,
    std::uint64_t validation_epoch = 0,
    const std::function<bool(std::size_t)>* defer_miss = nullptr,
    bool ordinary_only = false) {
    std::size_t max_code_words = cache || ordinary_only ? kMaxMetalGraphicsShaderWords : 0;
    if (!cache && !ordinary_only) {
        for (const auto& profile : raster) {
            max_code_words = std::max({max_code_words, profile.vertex.program.gcn.size(),
                                       profile.fragment ? profile.fragment->program.gcn.size() : 0});
        }
        for (const auto& profile : tessellation) {
            for (const auto* stage : profile.Stages()) {
                max_code_words = std::max(max_code_words, stage->program.gcn.size());
            }
        }
        for (const auto& profile : geometry) {
            max_code_words = std::max({max_code_words, profile.export_stage.program.gcn.size(),
                                       profile.geometry_stage.program.gcn.size(), profile.copy_shader.gcn.size(),
                                       profile.fragment.program.gcn.size()});
        }
    }

    auto* idx = program_index ? program_index->Raw() : nullptr;
    if (idx) {
        if (validation_epoch != 0) {
            idx->epoch = validation_epoch;
        } else {
            ++idx->epoch;
        }
        idx->SyncRaster(raster);
        if (!ordinary_only) {
            idx->SyncTessellation(tessellation);
            idx->SyncGeometry(geometry);
        }
    }

    std::unordered_map<std::uint64_t, std::optional<CachedSnapshot>> local_snapshots;
    const auto get_snapshot = [&](std::uint64_t address) -> const CachedSnapshot* {
        if (!address) return nullptr;
        if (idx) {
            auto it = idx->code_cache.find(address);
            if (it != idx->code_cache.end()) {
                if (it->second.validated_epoch == idx->epoch) {
                    return &it->second;
                }
                if (it->second.write_watched) {
                    it->second.validated_epoch = idx->epoch;
                    return &it->second;
                }
                const auto bytes = std::as_bytes(std::span{it->second.shader.code});
                const auto& shader = it->second.shader;
                if (!bytes.empty() && memory.map.MatchesCpuSnapshot(address, bytes) &&
                    memory.map.MatchesCpuSnapshot(address + shader.record_offset, shader.record)) {
                    it->second.validated_epoch = idx->epoch;
                    if (it->second.watch_armed && idx->ack_seq_fn &&
                        idx->ack_seq_fn() >= it->second.watch_pending_seq) {
                        it->second.write_watched = true;
                    } else if (!it->second.watch_armed) {
                        idx->ArmCodeWatch(memory.map, address, it->second.ByteExtent(), it->second, false);
                    }
                    return &it->second;
                }
                idx->code_cache.erase(it);
            }
            if (auto read = ReadMetalGuestShader(memory, address, max_code_words)) {
                const auto hash = HashCodeWords(read->code);
                const auto bytes = read->record_offset + read->record.size();
                idx->max_snapshot_bytes = std::max<std::uint64_t>(idx->max_snapshot_bytes, bytes);
                auto [inserted, _] = idx->code_cache.emplace(
                    address, CachedSnapshot{std::move(*read), hash, idx->epoch, ++idx->next_snapshot});
                idx->ArmCodeWatch(memory.map, address, bytes, inserted->second, true);
                return &inserted->second;
            }
            return nullptr;
        }
        auto [it, inserted] = local_snapshots.try_emplace(address);
        if (inserted) {
            if (auto read = ReadMetalGuestShader(memory, address, max_code_words)) {
                const auto hash = HashCodeWords(read->code);
                it->second = CachedSnapshot{std::move(*read), hash, 0};
            }
        }
        return it->second ? &*it->second : nullptr;
    };
    const auto invalidate_snapshot = [&](std::uint64_t address) {
        if (idx) {
            // A synchronous compiler may have reread code at the same address.
            // Expire all references to that snapshot, including the other route.
            idx->InvalidateCode(address, 1);
        } else {
            local_snapshots.erase(address);
        }
    };

    std::vector<MetalGraphicsBatch> batches;
    batches.reserve(std::min<std::size_t>(draws.size(), 64));
    const auto matches = [&](const MetalGuestGraphicsProgram& guest, const MetalVerifiedShaderProgram& expected,
                             bool allows_non_spirv = false) {
        const auto address = guest.Address();
        if (!address || expected.gcn.empty() || (!allows_non_spirv && expected.spirv.empty()) ||
            guest.Resources1() != expected.resources1 || guest.Resources2() != expected.resources2) {
            return false;
        }
        const auto ud = guest.UserData();
        if (!std::ranges::all_of(expected.user_registers, [&](const auto& condition) {
                return condition.user_register < ud.size() &&
                       (ud[condition.user_register] & condition.mask) == condition.value;
            })) {
            return false;
        }

        const auto* actual = get_snapshot(address);
        if (!actual || (expected.orb_hash && actual->shader.hash != *expected.orb_hash) ||
            actual->shader.code != expected.gcn) return false;
        // Publishing a shader input during the match can erase this code snapshot.
        if (!expected.matches_specialization) return true;
        if (!g_trace_select) return expected.matches_specialization(memory, guest);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = expected.matches_specialization(memory, guest);
        g_selection_scan_stats.closure_ns.fetch_add(static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()));
        g_selection_scan_stats.closures.fetch_add(1, std::memory_order_relaxed);
        return ok;
    };

    const auto draw_hint_key = [](const MetalGraphicsState& st, std::uint64_t tag) {
        std::uint64_t h = 1469598103934665603ull ^ (tag * 0x9e3779b97f4a7c15ull);
        const auto mix_stage = [&](Stage stage) {
            for (const auto w : st.Program(stage).words) {
                h ^= w;
                h *= 1099511628211ull;
            }
        };
        if (tag == 1 || tag == 5) {
            mix_stage(Stage::Vs);
            if (st.Program(Stage::Ps).Address() != 0) mix_stage(Stage::Ps);
            return h;
        }
        for (std::size_t stage = 0; stage < static_cast<std::size_t>(Stage::Count); ++stage) {
            mix_stage(static_cast<Stage>(stage));
        }
        return h;
    };
    const auto masked_raster_hint_key = [](const MetalGraphicsState& st, std::uint16_t vs_mask,
                                           std::uint16_t ps_mask, std::uint64_t tag) {
        std::uint64_t h = 1469598103934665603ull ^ (tag * 0x9e3779b97f4a7c15ull);
        const auto mix_u32 = [&](std::uint32_t w) noexcept {
            h ^= w;
            h *= 1099511628211ull;
        };
        const auto mix_masked_stage = [&](Stage stage, std::uint16_t mask) {
            const auto& p = st.Program(stage);
            mix_u32(p.words[0]);
            mix_u32(p.words[1]);
            mix_u32(p.words[2]);
            mix_u32(p.words[3]);
            const auto ud = p.UserData();
            std::uint16_t m = mask;
            while (m) {
                const unsigned ri = static_cast<unsigned>(__builtin_ctz(m));
                mix_u32(ud[ri]);
                m &= static_cast<std::uint16_t>(m - 1u);
            }
        };
        mix_masked_stage(Stage::Vs, vs_mask);
        if (st.Program(Stage::Ps).Address() != 0) {
            mix_masked_stage(Stage::Ps, ps_mask);
        }
        mix_u32(st.color_target_mask);
        mix_u32(st.color_export);
        mix_u32(st.shaders.color_control);
        mix_u32(st.shaders.ps_input_ena);
        mix_u32(st.shaders.ps_input_addr);
        mix_u32(st.primitive);
        return h;
    };
    // A hinted program is only returned after the same full match check the scan applies, so
    // it is valid for the draw; with a program cache the scan already takes the first match.
    // On a miss, move the winning index to the front of mutable buckets so repeated materials
    // with varying per-draw constant pointers hit on try #1 instead of scanning 200+ variants.
    static const bool s_hints = [] {
        const char* env = std::getenv("ARMGT_SELECT_HINTS");
        return !env || std::strcmp(env, "0") != 0;
    }();
    const auto hinted_scan = [&]<typename Profile, typename Match>(std::span<const Profile> profiles,
                                                                   std::vector<std::size_t>& bucket,
                                                                   const Match& match, std::uint64_t key) -> Selection {
        const bool use_hint = s_hints && idx && cache.has_value() && bucket.size() > 2;
        const auto cur_bucket_id = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&bucket));
        const std::size_t hset = static_cast<std::size_t>((key ^ (key >> 16)) & (MetalGraphicsProgramIndex::Impl::kMatchHintSlots - 2));
        if (use_hint) {
            for (std::size_t way = 0; way < 2; ++way) {
                const auto& slot = idx->match_hints[hset | way];
                // Rebuilt buckets can reuse an old allocation. The mixed-mask
                // index also reuses its candidate list with different members.
                if (slot.bucket_id == cur_bucket_id && slot.key == key && slot.index < profiles.size() &&
                    std::ranges::find(bucket, slot.index) != bucket.end() &&
                    match(profiles[slot.index])) {
                    if (g_trace_select) g_selection_scan_stats.hint_hits.fetch_add(1, std::memory_order_relaxed);
                    return slot.index;
                }
            }
        }
        const auto chosen = FindProgramInBucket(profiles, std::span<const std::size_t>{bucket}, match,
                                                 ordinary_only || cache.has_value());
        if (const auto* index = std::get_if<std::size_t>(&chosen); s_hints && idx && cache.has_value() && index) {
            if (bucket.size() > 1 && bucket.front() != *index) {
                if (const auto pos = std::ranges::find(bucket, *index); pos != bucket.end()) {
                    std::rotate(bucket.begin(), pos, pos + 1);
                }
            }
            if (use_hint) {
                auto& s0 = idx->match_hints[hset];
                auto& s1 = idx->match_hints[hset | 1u];
                if (s0.bucket_id == 0 || (s0.bucket_id == cur_bucket_id && s0.key == key)) {
                    s0 = {key, *index, cur_bucket_id};
                } else {
                    s1 = s0;
                    s0 = {key, *index, cur_bucket_id};
                }
            }
        }
        return chosen;
    };

    // Per-submission 1-entry fast path for consecutive draws sharing the same simple raster bucket.
    SimpleRasterKey prev_fast_key{};
    std::shared_ptr<SimpleRasterHit> prev_simple_hit;
    std::uint64_t prev_code_generation = 0;
    std::size_t prev_raster_size = 0;
    std::uint64_t prev_hint_key = 0;
    std::size_t prev_chosen = std::numeric_limits<std::size_t>::max();
    std::uint64_t prev_chosen_wr_seq = 0;
    std::uint64_t prev_chosen_mapping = 0;
    std::array<std::uint32_t, 16> prev_vs_ud{};
    std::array<std::uint32_t, 16> prev_ps_ud{};
    ActiveColorRanges batch_active_colors{};
    bool batch_active_colors_valid = false;
    struct FeedbackEpoch {
        std::uint64_t writes;
        std::uint64_t mapping;
        bool operator==(const FeedbackEpoch&) const = default;
    };
    std::optional<FeedbackEpoch> previous_feedback;

    for (std::size_t draw_index = 0; draw_index < draws.size(); ++draw_index) {
        const auto& draw = draws[draw_index];
        const auto& state = draw.state;
        if (g_trace_select) {
            auto& st = g_selection_scan_stats;
            if (const auto n = st.draws.fetch_add(1, std::memory_order_relaxed) + 1; n % 20000 == 0) {
                std::fprintf(stderr, "[armgt-select-scan] draws=20000 closures=%llu closure_ms=%.2f hint_hits=%llu scans=%llu evals=%llu\n",
                             static_cast<unsigned long long>(st.closures.exchange(0)),
                             static_cast<double>(st.closure_ns.exchange(0)) * 1e-6,
                             static_cast<unsigned long long>(st.hint_hits.exchange(0)),
                             static_cast<unsigned long long>(st.scans.exchange(0)),
                             static_cast<unsigned long long>(st.evals.exchange(0)));
            }
        }
        const auto color_mode = (state.shaders.color_control >> 4) & 7u;
        if (color_mode == 2 || color_mode == 3) {
            // These operations use CB state independently of the currently bound shaders.
            batches.push_back({draw_index, 1, color_mode == 2 ? Kind::EliminateFastClear : Kind::ColorResolve, 0});
            continue;
        }
        const bool no_fragment = !state.Program(Stage::Ps).Address();
        const bool direct_only = cache && cache->compilers.direct_only;
        const bool direct_z = direct_only && !state.color_target_mask && !no_fragment &&
            (direct::IsGreaterDepthExport(state.shaders.z_export_format, state.shaders.depth_shader_control) ||
             (metal::DirectRasterDepthEnabled() && direct::IsRasterDepthOnly(
                state.shaders.z_export_format, state.shaders.depth_shader_control, state.color_target_mask))) &&
            metal::DirectColors(state, false, true).has_value();
        const bool depth_only = direct_z || (state.color_target_mask == 0 && state.color_export == 0) ||
                                (color_mode <= 1 && no_fragment);
        const bool direct_line = direct_only && metal::DirectLineCandidate(draw);
        const auto kind = direct_line ? Kind::Raster : IsMetalGeometryLineDraw(draw) ? Kind::Geometry :
                          IsMetalPatchDraw(draw) ? Kind::Tessellation :
                          depth_only ? Kind::DepthOnly : Kind::Raster;
        if (direct_only && !direct_line && ((kind != Kind::Raster && !(direct_z && kind == Kind::DepthOnly)) ||
                                            state.stage_enable)) {
            if (defer_miss) (*defer_miss)(draw_index);
            continue;
        }
        bool deferred = false;
        DirectMatchProbe blocked{};
        const bool probe = direct_only && idx && DirectMatchProbe::Enabled(draw);
        const auto compile_missing = [&](auto& programs, const auto& compile, const auto& matches_program,
                                         std::span<const Stage> stages, const char* stage_mode) -> Selection {
            if (direct_only) {
                if (defer_miss && !(*defer_miss)(draw_index) && probe) blocked.Report();
                deferred = true;
                return ProgramMatch::Missing;
            }
            if (!compile) return ProgramMatch::Missing;
            if (defer_miss && (*defer_miss)(draw_index)) {
                // The caller builds this program off the render thread; the draw gets no
                // batch in this pass (collect-then-reselect, or skipped until ready).
                deferred = true;
                return ProgramMatch::Missing;
            }
            auto compiled = compile(memory, draw, error);
            if (!compiled) {
                error = std::string("Metal ") + stage_mode + " shader compilation failed at PM4 draw " +
                        std::to_string(draw_index) + ": " + error;
                return ProgramMatch::CompileFailed;
            }
            for (const auto stage : stages) invalidate_snapshot(state.Program(stage).Address());
            if (!matches_program(*compiled)) {
                error = std::string("Compiled Metal ") + stage_mode +
                        " programs do not match PM4 draw " + std::to_string(draw_index);
                return ProgramMatch::CompileFailed;
            }
            const auto index = programs.size();
            programs.push_back(std::move(*compiled));
            return index;
        };
        Selection selected = ProgramMatch::Missing;
        if (direct_line) {
            // The normal raster hit cache covers VS and PS only. Validate all
            // four guest stages before using a generated triangle mesh.
            const auto exact_line = [&](const MetalVerifiedRasterPrograms& profile) {
                const auto& stages = profile.direct_geometry;
                return profile.direct && stages && stages->plan && profile.fragment && profile.matches_context &&
                    profile.matches_context(state) &&
                    matches(state.Program(Stage::Es), stages->es, true) &&
                    matches(state.Program(Stage::Gs), stages->gs, true) &&
                    matches(state.Program(Stage::Vs), profile.vertex.program, true) &&
                    matches(state.Program(Stage::Ps), profile.fragment->program, true);
            };
            for (unsigned attempt = 0; attempt < 2; ++attempt) {
                const auto revision = idx ? idx->code_generation : 0;
                selected = FindProgram(raster, exact_line);
                if (!idx || revision == idx->code_generation) break;
                selected = ProgramMatch::Missing;
            }
        } else if (kind == Kind::Geometry) {
            const auto matches_geometry = [&](const MetalVerifiedGeometryPrograms& profile) {
                return !profile.vertex_pull_spirv.empty() &&
                       (!profile.matches_context || profile.matches_context(state)) &&
                       matches(state.Program(Stage::Es), profile.export_stage.program) &&
                       matches(state.Program(Stage::Gs), profile.geometry_stage.program) &&
                       matches(state.Program(Stage::Vs), profile.copy_shader, true) &&
                       matches(state.Program(Stage::Ps), profile.fragment.program);
            };
            // Reading another stage or materializing a descriptor may publish a
            // write to any shader and erase its code snapshot. Check the generation
            // before borrowing earlier pointers and before accepting the winner.
            // A second publication falls through to the ordinary miss path.
            for (unsigned attempt = 0; idx && attempt != 2; ++attempt) {
                const auto snapshot_generation = idx->code_generation;
                const auto* es = get_snapshot(state.Program(Stage::Es).Address());
                const auto* gs = get_snapshot(state.Program(Stage::Gs).Address());
                const auto* vs = get_snapshot(state.Program(Stage::Vs).Address());
                const auto* ps = get_snapshot(state.Program(Stage::Ps).Address());
                if (idx->code_generation == snapshot_generation && es && gs && vs && ps) {
                    const QuadStageKey key{std::array<StageKey, 4>{{
                        {es->code_hash, state.Program(Stage::Es).Resources1(), state.Program(Stage::Es).Resources2()},
                        {gs->code_hash, state.Program(Stage::Gs).Resources1(), state.Program(Stage::Gs).Resources2()},
                        {vs->code_hash, state.Program(Stage::Vs).Resources1(), state.Program(Stage::Vs).Resources2()},
                        {ps->code_hash, state.Program(Stage::Ps).Resources1(), state.Program(Stage::Ps).Resources2()},
                    }}};
                    if (const auto b = idx->geom_buckets.find(key); b != idx->geom_buckets.end()) {
                        const auto fast_stage = [&](const MetalGuestGraphicsProgram& guest,
                                                    const MetalVerifiedShaderProgram& expected,
                                                    const CachedSnapshot* snap, bool copy_shader = false) {
                            if (idx->code_generation != snapshot_generation ||
                                expected.gcn.empty() || (!copy_shader && expected.spirv.empty()) ||
                                (expected.orb_hash && snap->shader.hash != *expected.orb_hash) ||
                                snap->shader.code.size() != expected.gcn.size()) {
                                return false;
                            }
                            const auto ud = guest.UserData();
                            if (!std::ranges::all_of(expected.user_registers, [&](const auto& c) {
                                    return c.user_register < ud.size() && (ud[c.user_register] & c.mask) == c.value;
                                })) {
                                return false;
                            }
                            return !expected.matches_specialization || expected.matches_specialization(memory, guest);
                        };
                        const auto matches_bucket_geom = [&](const MetalVerifiedGeometryPrograms& profile) {
                            return !profile.vertex_pull_spirv.empty() &&
                                   (!profile.matches_context || profile.matches_context(state)) &&
                                   fast_stage(state.Program(Stage::Es), profile.export_stage.program, es) &&
                                   fast_stage(state.Program(Stage::Gs), profile.geometry_stage.program, gs) &&
                                   fast_stage(state.Program(Stage::Vs), profile.copy_shader, vs, true) &&
                                   fast_stage(state.Program(Stage::Ps), profile.fragment.program, ps);
                        };
                        selected = hinted_scan(geometry, b->second, matches_bucket_geom, draw_hint_key(state, 4));
                    }
                }
                if (idx->code_generation == snapshot_generation) break;
                selected = ProgramMatch::Missing;
            }
            if (!idx) {
                selected = FindProgram(geometry, matches_geometry);
            }
            if (selected == Selection{ProgramMatch::Missing} && cache && cache->geometry) {
                constexpr std::array stages{Stage::Es, Stage::Gs, Stage::Vs, Stage::Ps};
                selected = compile_missing(*cache->geometry, cache->compilers.geometry,
                                           matches_geometry, stages, "geometry");
                geometry = *cache->geometry;
                if (idx) idx->SyncGeometry(geometry);
            }
        } else if (kind == Kind::Tessellation) {
            const auto matches_patch = [&](const MetalVerifiedTessellationPrograms& profile) {
                return (profile.ls_hs_config & ~0xffu) == (state.ls_hs_config & ~0xffu) &&
                       profile.tess_config == state.tess_config &&
                       (!profile.matches_context || profile.matches_context(state)) &&
                       matches(state.Program(Stage::Ls), profile.local.program) &&
                       matches(state.Program(Stage::Hs), profile.hull.program) &&
                       matches(state.Program(Stage::Vs), profile.domain.program) &&
                       matches(state.Program(Stage::Ps), profile.fragment.program);
            };
            for (unsigned attempt = 0; idx && attempt != 2; ++attempt) {
                const auto snapshot_generation = idx->code_generation;
                const auto* ls = get_snapshot(state.Program(Stage::Ls).Address());
                const auto* hs = get_snapshot(state.Program(Stage::Hs).Address());
                const auto* vs = get_snapshot(state.Program(Stage::Vs).Address());
                const auto* ps = get_snapshot(state.Program(Stage::Ps).Address());
                if (idx->code_generation == snapshot_generation && ls && hs && vs && ps) {
                    const QuadStageKey key{std::array<StageKey, 4>{{
                        {ls->code_hash, state.Program(Stage::Ls).Resources1(), state.Program(Stage::Ls).Resources2()},
                        {hs->code_hash, state.Program(Stage::Hs).Resources1(), state.Program(Stage::Hs).Resources2()},
                        {vs->code_hash, state.Program(Stage::Vs).Resources1(), state.Program(Stage::Vs).Resources2()},
                        {ps->code_hash, state.Program(Stage::Ps).Resources1(), state.Program(Stage::Ps).Resources2()},
                    }}};
                    if (const auto b = idx->tess_buckets.find(key); b != idx->tess_buckets.end()) {
                        // A specialization lookup can publish guest writes and evict snapshots.
                        // Retain just the immutable metadata needed after the first lookup.
                        const auto code_info = [](const CachedSnapshot* snap) {
                            return std::pair{snap->shader.hash, snap->shader.code.size()};
                        };
                        const auto local = code_info(ls), hull = code_info(hs);
                        const auto domain = code_info(vs), fragment = code_info(ps);
                        StageMatcher matcher{memory, b->second.size() > 1};
                        const auto check = [&](Stage stage, const MetalVerifiedShaderStage& expected,
                                               const auto& code) {
                            const auto& program = expected.program;
                            return !program.gcn.empty() && !program.spirv.empty() &&
                                   (!program.orb_hash || *program.orb_hash == code.first) &&
                                   program.gcn.size() == code.second && matcher.Check(state.Program(stage), expected);
                        };
                        const auto matches_bucket_patch = [&](const MetalVerifiedTessellationPrograms& profile) {
                            return (profile.ls_hs_config & ~0xffu) == (state.ls_hs_config & ~0xffu) &&
                                   profile.tess_config == state.tess_config &&
                                   (!profile.matches_context || profile.matches_context(state)) &&
                                   check(Stage::Ps, profile.fragment, fragment) &&
                                   check(Stage::Vs, profile.domain, domain) &&
                                   check(Stage::Ls, profile.local, local) &&
                                   check(Stage::Hs, profile.hull, hull);
                        };
                        const auto hint = b->second.size() > 2 && s_hints && cache ? draw_hint_key(state, 3) : 0;
                        selected = hinted_scan(tessellation, b->second, matches_bucket_patch, hint);
                    }
                }
                if (idx->code_generation == snapshot_generation) break;
                selected = ProgramMatch::Missing;
            }
            if (!idx) {
                selected = FindProgram(tessellation, matches_patch);
            }
            if (selected == Selection{ProgramMatch::Missing} && cache) {
                constexpr std::array stages{Stage::Ls, Stage::Hs, Stage::Vs, Stage::Ps};
                selected = compile_missing(cache->tessellation, cache->compilers.patch, matches_patch,
                                           stages, "patch");
                tessellation = cache->tessellation;
                if (idx) idx->SyncTessellation(tessellation);
            }
        } else if (state.stage_enable == 0) {
            const auto matches_raster = [&](const MetalVerifiedRasterPrograms& profile) {
                if (ordinary_only && profile.direct) return false;
                if (profile.matches_context && !profile.matches_context(state))
                    return probe && blocked.Reject(profile, blocked.context);
                const auto& ps = state.Program(Stage::Ps);
                const bool fragment_matches = profile.fragment ?
                    matches(ps, profile.fragment->program, bool(profile.direct)) : depth_only && !ps.Address();
                if (!fragment_matches) return probe && blocked.Reject(profile, blocked.pixel);
                return matches(state.Program(Stage::Vs), profile.vertex.program, bool(profile.direct)) ||
                       (probe && blocked.Reject(profile, blocked.vertex));
            };
            for (unsigned attempt = 0; idx && attempt != 2; ++attempt) {
                const auto snapshot_generation = idx->code_generation;
                const auto& vs_prog = state.Program(Stage::Vs);
                const auto& ps_prog = state.Program(Stage::Ps);
                const SimpleRasterKey fast_key{
                    vs_prog.Address(), vs_prog.Resources1(), vs_prog.Resources2(),
                    ps_prog.Address(), ps_prog.Resources1(), ps_prog.Resources2(), depth_only, ordinary_only,
                    cache.has_value() && !ordinary_only};
                SimpleRasterHit* hit_ptr = nullptr;
                if (prev_simple_hit && prev_code_generation == idx->code_generation &&
                    prev_raster_size == raster.size() && prev_fast_key == fast_key &&
                    prev_simple_hit->validated_epoch == idx->epoch) {
                    hit_ptr = prev_simple_hit.get();
                } else {
                    const auto it = idx->simple_raster_hits.find(fast_key);
                    auto hit = it != idx->simple_raster_hits.end() ? it->second : nullptr;
                    const auto generation = idx->code_generation;
                    if (hit && hit->validated_epoch != idx->epoch) {
                        if (hit->write_watched) {
                            hit->validated_epoch = idx->epoch;
                        } else {
                            const auto* vs_snap = get_snapshot(vs_prog.Address());
                            const bool has_ps = ps_prog.Address() != 0;
                            const auto* ps_snap = has_ps ? get_snapshot(ps_prog.Address()) : nullptr;
                            if (idx->code_generation == snapshot_generation && vs_snap &&
                                (!has_ps || ps_snap) && vs_snap->revision == hit->vs_snapshot &&
                                (has_ps ? ps_snap->revision : 0ull) == hit->ps_snapshot) {
                                hit->validated_epoch = idx->epoch;
                                if (vs_snap->write_watched && (!has_ps || ps_snap->write_watched)) {
                                    hit->write_watched = true;
                                }
                            }
                        }
                    }
                    if (hit && generation == idx->code_generation && hit->validated_epoch == idx->epoch) {
                        hit_ptr = hit.get();
                        prev_fast_key = fast_key;
                        prev_simple_hit = std::move(hit);
                        prev_code_generation = generation;
                        prev_raster_size = raster.size();
                        prev_chosen = std::numeric_limits<std::size_t>::max();
                    }
                }
                if (hit_ptr) {
                    // An ordinary specialization may match more states than
                    // the paired pipeline. Its last-hit hint must never mask
                    // a Direct match when the draw changes back.
                    if (!hit_ptr->direct.empty()) {
                        StageMatcher check{memory, false};
                        const auto exact = [&](const MetalVerifiedRasterPrograms& p) {
                            if (p.matches_context && !p.matches_context(state))
                                return probe && blocked.Reject(p, blocked.context);
                            if (p.fragment && !check.Check(ps_prog, *p.fragment))
                                return probe && blocked.Reject(p, blocked.pixel);
                            return check.Check(vs_prog, p.vertex) || (probe && blocked.Reject(p, blocked.vertex));
                        };
                        selected = hinted_scan(raster, hit_ptr->direct, exact, 0);
                        if (idx->code_generation != snapshot_generation) {
                            selected = ProgramMatch::Missing;
                            prev_simple_hit.reset();
                            prev_chosen = std::numeric_limits<std::size_t>::max();
                            continue;
                        }
                        if (std::holds_alternative<std::size_t>(selected)) {
                            prev_chosen = std::numeric_limits<std::size_t>::max();
                            break;
                        }
                    }
                    if (hit_ptr->single_simple && !hit_ptr->indices.empty() &&
                        hit_ptr->indices.front() < raster.size()) {
                        selected = hit_ptr->indices.front();
                    } else {
                        const auto masked_ud_eq = [](std::span<const std::uint32_t, 16> a,
                                                     const std::array<std::uint32_t, 16>& b,
                                                     std::uint16_t mask) noexcept {
                            std::uint16_t m = mask;
                            while (m) {
                                const unsigned ri = static_cast<unsigned>(__builtin_ctz(m));
                                m &= static_cast<std::uint16_t>(m - 1u);
                                if (a[ri] != b[ri]) return false;
                            }
                            return true;
                        };
                        const std::uint64_t cur_wr_seq = memory.map.RendererWriteSequence();
                        const auto mapping = memory.map.MappingGeneration();
                        const bool has_ps_stage = ps_prog.Address() != 0;
                        const bool can_reuse_stage = s_hints && cache.has_value() && memory.reuse_epoch != 0;
                        // Equal registers can point at different guest descriptors.
                        // Reuse only within this submission and an unchanged descriptor epoch.
                        const bool reusable_previous = can_reuse_stage && prev_chosen < raster.size() &&
                                                       !raster[prev_chosen].direct &&
                                                       prev_chosen_wr_seq == cur_wr_seq && prev_chosen_mapping == mapping;
                        const bool same_vs = reusable_previous &&
                            masked_ud_eq(vs_prog.UserData(), prev_vs_ud, hit_ptr->vs_spec_mask);
                        const bool same_ps = reusable_previous && has_ps_stage &&
                            masked_ud_eq(ps_prog.UserData(), prev_ps_ud, hit_ptr->ps_spec_mask);
                        if (same_vs && (!has_ps_stage || same_ps) &&
                            (!raster[prev_chosen].matches_context || raster[prev_chosen].matches_context(state))) {
                            selected = prev_chosen;
                        } else {
                            StageMatcher matcher{memory, hit_ptr->indices.size() > 1};
                            const auto matches_verified_raster = [&](const MetalVerifiedRasterPrograms& profile) {
                                if (profile.matches_context && !profile.matches_context(state)) return false;
                                // Reuse a stage only for the exact profile that was checked. The
                                // other stage's descriptor reads can synchronize pending GPU writes.
                                const auto unchanged = [&](bool same_stage) {
                                    return same_stage && &profile == &raster[prev_chosen] &&
                                           memory.map.RendererWriteSequence() == cur_wr_seq &&
                                           memory.map.MappingGeneration() == mapping;
                                };
                                const bool fragment_matches = profile.fragment
                                    ? unchanged(same_ps) || matcher.Check(ps_prog, *profile.fragment)
                                    : (depth_only && !ps_prog.Address());
                                return fragment_matches && (unchanged(same_vs) || matcher.Check(vs_prog, profile.vertex));
                            };
                            if (hit_ptr->indices.size() <= 2) {
                                selected = hinted_scan(raster, hit_ptr->indices, matches_verified_raster, 0);
                            } else {
                                const std::uint64_t hkey = masked_raster_hint_key(
                                    state, hit_ptr->vs_spec_mask, hit_ptr->ps_spec_mask, depth_only ? 6 : 2);
                                if (s_hints && cache.has_value() && prev_chosen < raster.size() &&
                                    prev_hint_key == hkey && matches_verified_raster(raster[prev_chosen])) {
                                    selected = prev_chosen;
                                } else {
                                    auto* candidates = &hit_ptr->indices;
                                    auto& variants = hit_ptr->variants;
                                    if (can_reuse_stage && variants.Enabled()) {
                                        const auto& ps = *raster[candidates->front()].fragment;
                                        matcher.flat = ps.srt->PeekVerifiedWords(memory, ps_prog.UserData());
                                        if (!matcher.flat.empty()) {
                                            matcher.owner = &ps_prog;
                                            matcher.walk_hash = ps.program.srt_prog_hash;
                                            candidates = variants.Lookup(matcher.flat);
                                        }
                                    }
                                    if (candidates) {
                                        selected = hinted_scan(raster, *candidates, matches_verified_raster, hkey);
                                    }
                                }
                                if (std::holds_alternative<std::size_t>(selected)) prev_hint_key = hkey;
                            }
                            if (const auto* chosen_idx = std::get_if<std::size_t>(&selected)) {
                                prev_chosen = *chosen_idx;
                                // Matching the vertex stage can publish writes after the
                                // fragment stage was checked. Reuse this pair only if
                                // both checks belonged to the same descriptor epoch.
                                prev_chosen_wr_seq = cur_wr_seq;
                                prev_chosen_mapping = mapping;
                                std::ranges::copy(vs_prog.UserData(), prev_vs_ud.begin());
                                if (has_ps_stage) std::ranges::copy(ps_prog.UserData(), prev_ps_ud.begin());
                            }
                        }
                    }
                } else {
                    const auto* vs_snap = get_snapshot(vs_prog.Address());
                    const bool has_ps = ps_prog.Address() != 0;
                    const auto* ps_snap = has_ps ? get_snapshot(ps_prog.Address()) : nullptr;
                    if (idx->code_generation == snapshot_generation && vs_snap && (!has_ps || ps_snap)) {
                        RasterKey key{};
                        key.vs = {vs_snap->code_hash, vs_prog.Resources1(), vs_prog.Resources2()};
                        key.has_ps = has_ps;
                        if (has_ps) {
                            key.ps = {ps_snap->code_hash, ps_prog.Resources1(), ps_prog.Resources2()};
                        }
                        if (const auto b = idx->raster_buckets.find(key); b != idx->raster_buckets.end()) {
                            const auto prefer_direct = fast_key.prefer_direct && !b->second.direct.empty();
                            if (prefer_direct)
                                selected = hinted_scan(raster, b->second.direct, matches_raster, 0);
                            if (!std::holds_alternative<std::size_t>(selected) &&
                                idx->code_generation == snapshot_generation) {
                                const auto remaining = [&](const MetalVerifiedRasterPrograms& p) {
                                    return !(prefer_direct && p.direct) && matches_raster(p);
                                };
                                selected = hinted_scan(raster, b->second.indices, remaining,
                                                       draw_hint_key(state, depth_only ? 5 : 1));
                            }
                            if (const auto* chosen = std::get_if<std::size_t>(&selected);
                                chosen && idx->code_generation == snapshot_generation) {
                                std::vector<std::size_t> verified_indices, verified_direct;
                                verified_indices.reserve(b->second.indices.size());
                                for (const std::size_t cand : b->second.indices) {
                                    const auto& prof = raster[cand];
                                    // A native stage has no SPIR-V. Check the live GCN
                                    // and OrbShdr identity for both stages, and keep
                                    // ordinary retries in their own lookup domain.
                                    if (ordinary_only && prof.direct) continue;
                                    const auto& vp = prof.vertex.program;
                                    if (vp.gcn.empty() || (!prof.direct && vp.spirv.empty()) ||
                                        (vp.orb_hash && vs_snap->shader.hash != *vp.orb_hash) ||
                                        vs_snap->shader.code != vp.gcn) {
                                        continue;
                                    }
                                    if (prof.fragment) {
                                        const auto& fp = prof.fragment->program;
                                        if (!ps_snap || fp.gcn.empty() || (!prof.direct && fp.spirv.empty()) ||
                                            (fp.orb_hash && ps_snap->shader.hash != *fp.orb_hash) ||
                                            ps_snap->shader.code != fp.gcn) {
                                            continue;
                                        }
                                    } else if (has_ps || !depth_only) {
                                        continue;
                                    }
                                    if (prefer_direct && prof.direct) verified_direct.push_back(cand);
                                    else verified_indices.push_back(cand);
                                }
                                if (!verified_indices.empty() || !verified_direct.empty()) {
                                    bool single_simple = false;
                                    if (verified_indices.size() == 1) {
                                        const auto& prof = raster[verified_indices.front()];
                                        single_simple = !prof.direct && !prof.matches_context &&
                                            prof.vertex.program.user_registers.empty() &&
                                            !prof.vertex.program.matches_specialization &&
                                            (!prof.fragment ||
                                             (prof.fragment->program.user_registers.empty() &&
                                              !prof.fragment->program.matches_specialization));
                                    }
                                    std::uint16_t vs_mask = 0;
                                    std::uint16_t ps_mask = 0;
                                    for (const std::size_t cand : verified_indices) {
                                        const auto& prof = raster[cand];
                                        vs_mask |= prof.vertex.program.spec_reg_mask;
                                        if (prof.fragment) ps_mask |= prof.fragment->program.spec_reg_mask;
                                    }
                                    if (idx->simple_raster_hits.size() >= 4096) {
                                        idx->simple_raster_hits.clear();
                                        idx->ClearMatchHints();
                                        prev_simple_hit = nullptr;
                                    }
                                    const bool hit_watched =
                                        vs_snap->write_watched && (!has_ps || ps_snap->write_watched);
                                    auto hit = std::make_shared<SimpleRasterHit>();
                                    hit->indices = std::move(verified_indices);
                                    hit->direct = std::move(verified_direct);
                                    hit->validated_epoch = idx->epoch;
                                    hit->vs_code_hash = vs_snap->code_hash;
                                    hit->ps_code_hash = has_ps ? ps_snap->code_hash : 0;
                                    hit->vs_snapshot = vs_snap->revision;
                                    hit->ps_snapshot = has_ps ? ps_snap->revision : 0;
                                    hit->single_simple = single_simple;
                                    hit->vs_spec_mask = vs_mask;
                                    hit->ps_spec_mask = ps_mask;
                                    hit->write_watched = hit_watched;
                                    hit->variants.Build(raster, hit->indices);
                                    idx->simple_raster_hits.insert_or_assign(fast_key, std::move(hit));
                                }
                            }
                        }
                    }
                }
                if (idx->code_generation == snapshot_generation) break;
                selected = ProgramMatch::Missing;
                prev_simple_hit.reset();
                prev_chosen = std::numeric_limits<std::size_t>::max();
            }
            if (!idx) {
                selected = FindProgram(raster, matches_raster);
            }
            if (selected == Selection{ProgramMatch::Missing} && cache) {
                if (static const bool s_trace_miss = std::getenv("ARMGT_TRACE_RASTER_MISS") != nullptr;
                    s_trace_miss) {
                    // Classify why each same-code candidate rejected this draw.
                    static std::atomic<std::uint32_t> s_miss_logs{0};
                    if (s_miss_logs.fetch_add(1, std::memory_order_relaxed) < 4000) {
                        const auto& vs = state.Program(Stage::Vs);
                        const auto& ps = state.Program(Stage::Ps);
                        unsigned same_code = 0, ctx = 0, vs_ureg = 0, vs_spec = 0, ps_ureg = 0, ps_spec = 0;
                        const auto ureg_ok = [](const MetalGuestGraphicsProgram& guest,
                                                const MetalVerifiedShaderProgram& expected) {
                            const auto ud = guest.UserData();
                            return std::ranges::all_of(expected.user_registers, [&](const auto& c) {
                                return c.user_register < ud.size() && (ud[c.user_register] & c.mask) == c.value;
                            });
                        };
                        for (const auto& profile : raster) {
                            if (profile.vertex.program.gcn.empty() ||
                                profile.vertex.program.resources1 != vs.Resources1() ||
                                (profile.fragment.has_value() != (ps.Address() != 0)) ||
                                (profile.fragment && profile.fragment->program.resources1 != ps.Resources1())) continue;
                            const auto generation = idx ? idx->code_generation : 0;
                            const auto* vsnap = get_snapshot(vs.Address());
                            const auto* psnap = ps.Address() ? get_snapshot(ps.Address()) : nullptr;
                            if (idx && idx->code_generation != generation) continue;
                            if (!vsnap || vsnap->shader.code != profile.vertex.program.gcn) continue;
                            if (profile.fragment && (!psnap || psnap->shader.code != profile.fragment->program.gcn)) continue;
                            ++same_code;
                            if (profile.matches_context && !profile.matches_context(state)) { ++ctx; continue; }
                            if (!ureg_ok(vs, profile.vertex.program)) { ++vs_ureg; continue; }
                            if (profile.vertex.program.matches_specialization &&
                                !profile.vertex.program.matches_specialization(memory, vs)) { ++vs_spec; continue; }
                            if (profile.fragment) {
                                if (!ureg_ok(ps, profile.fragment->program)) { ++ps_ureg; continue; }
                                if (profile.fragment->program.matches_specialization &&
                                    !profile.fragment->program.matches_specialization(memory, ps)) { ++ps_spec; continue; }
                            }
                        }
                        std::fprintf(stderr, "[raster-miss] vs=%#llx ps=%#llx same_code=%u ctx=%u vs_ureg=%u vs_spec=%u "
                                     "ps_ureg=%u ps_spec=%u\n",
                                     static_cast<unsigned long long>(vs.Address()),
                                     static_cast<unsigned long long>(ps.Address()),
                                     same_code, ctx, vs_ureg, vs_spec, ps_ureg, ps_spec);
                    }
                }
                constexpr std::array stages{Stage::Vs, Stage::Ps};
                selected = compile_missing(cache->raster, cache->compilers.raster, matches_raster,
                                           stages, "raster");
                raster = cache->raster;
                if (idx) idx->SyncRaster(raster);
            }
        } else {
            error = "Unsupported Metal shader stage mode " + std::to_string(state.stage_enable) +
                    " for primitive " + std::to_string(state.primitive) + " in PM4 draw " +
                    std::to_string(draw_index);
            return std::nullopt;
        }
        if (deferred) {
            // The asynchronous Direct preview omits uncompiled draws but
            // later resolve packets still need any real guest fast clear.
            if (direct_only && kind == Kind::Raster && metal::DirectEqaaClear(memory.map, draw))
                batches.push_back({draw_index, 1, Kind::EliminateFastClear, 0});
            continue;
        }
        const auto* shader_set = std::get_if<std::size_t>(&selected);
        if (direct_only && (!shader_set || *shader_set >= raster.size() || !raster[*shader_set].direct)) {
            if (defer_miss) (*defer_miss)(draw_index);
            continue;
        }
        if (!shader_set) {
            if (selected == Selection{ProgramMatch::CompileFailed}) return std::nullopt;
            error = selected == Selection{ProgramMatch::Ambiguous} ?
                "Ambiguous verified Metal shader sets for PM4 draw " :
                "No verified Metal shader set matches PM4 draw ";
            error += std::to_string(draw_index);
            return std::nullopt;
        }

        if (!batches.empty() && batches.back().kind == kind &&
            batches.back().first_draw + batches.back().draw_count == draw_index &&
            batches.back().shader_set == *shader_set &&
            CanBatch(draws[batches.back().first_draw], draw, kind) && [&] {
                if (kind == Kind::DepthOnly) return true;
                if (!batch_active_colors_valid) {
                    batch_active_colors = ResolveActiveColorRanges(state);
                    batch_active_colors.depth_strides = &depth_strides;
                    batch_active_colors_valid = true;
                }
                if (kind == Kind::Raster) {
                    const auto& profile = raster[*shader_set];
                    const bool check_vs = !profile.vertex.images.empty();
                    const bool check_ps = profile.fragment && !profile.fragment->images.empty();
                    if (!check_vs && !check_ps) return true;
                    const auto epoch = [&] {
                        return FeedbackEpoch{memory.map.RendererWriteSequence(), memory.map.MappingGeneration()};
                    };
                    const auto before = epoch();
                    const auto& prev_state = draws[draw_index - 1].state;
                    const auto unchanged = [&](Stage stage) {
                        return memory.reuse_epoch && previous_feedback == before &&
                               state.Program(stage).words == prev_state.Program(stage).words;
                    };
                    if (check_vs && !unchanged(Stage::Vs) &&
                        MaySampleDrawColor(memory, state, batch_active_colors, profile.vertex, Stage::Vs)) {
                        return false;
                    }
                    if (check_ps && !unchanged(Stage::Ps) &&
                        MaySampleDrawColor(memory, state, batch_active_colors, *profile.fragment, Stage::Ps)) {
                        return false;
                    }
                    // Either stage may synchronize pending GPU writes and
                    // invalidate the other stage's earlier feedback check.
                    if (epoch() != before) return false;
                    previous_feedback = before;
                    return true;
                }
                if (kind == Kind::Geometry) {
                    const auto& profile = geometry[*shader_set];
                    return !MaySampleDrawColor(memory, state, batch_active_colors, profile.export_stage, Stage::Es) &&
                           !MaySampleDrawColor(memory, state, batch_active_colors, profile.geometry_stage, Stage::Gs) &&
                           !MaySampleDrawColor(memory, state, batch_active_colors, profile.fragment, Stage::Ps);
                }
                if (kind == Kind::Tessellation) {
                    const auto& profile = tessellation[*shader_set];
                    if (HasWritableShaderResource(profile.local) || HasWritableShaderResource(profile.hull) ||
                        HasWritableShaderResource(profile.domain) || HasWritableShaderResource(profile.fragment)) {
                        return false;
                    }
                    return !MaySampleDrawColor(memory, state, batch_active_colors, profile.local, Stage::Ls) &&
                           !MaySampleDrawColor(memory, state, batch_active_colors, profile.hull, Stage::Hs) &&
                           !MaySampleDrawColor(memory, state, batch_active_colors, profile.domain, Stage::Vs) &&
                           !MaySampleDrawColor(memory, state, batch_active_colors, profile.fragment, Stage::Ps);
                }
                return true;
            }()) {
            ++batches.back().draw_count;
        } else {
            batches.push_back({draw_index, 1, kind, *shader_set});
            batch_active_colors_valid = false;
            previous_feedback.reset();
        }
    }
    error.clear();
    return batches;
}

using MissKey = std::array<std::uint64_t, 1 + 3 * static_cast<std::size_t>(Stage::Count)>;

// Identifies the program set a draw needs (kind + every stage's code address and resource
// registers). User data is excluded: draws of one shader differ in it per object.
MissKey ProgramMissKey(const MetalGuestDraw& draw) {
    MissKey key{};
    key[0] = IsMetalGeometryLineDraw(draw) ? 2 : IsMetalPatchDraw(draw) ? 1 : 0;
    for (std::size_t s = 0; s < static_cast<std::size_t>(Stage::Count); ++s) {
        const auto& program = draw.state.Program(static_cast<Stage>(s));
        key[1 + 3 * s] = program.Address();
        key[2 + 3 * s] = program.Resources1();
        key[3 + 3 * s] = program.Resources2();
    }
    return key;
}

bool HasCompiler(const MetalGraphicsProgramCompilers::Parallel& parallel, int kind, bool has_geometry) {
    return (kind == 0 && (parallel.raster || parallel.capture_direct)) || (kind == 1 && parallel.patch) ||
           (kind == 2 && parallel.geometry && has_geometry);
}

struct BuiltPrograms {
    std::optional<MetalVerifiedRasterPrograms> raster;
    std::optional<MetalVerifiedTessellationPrograms> patch;
    std::optional<MetalVerifiedGeometryPrograms> geometry;
    MetalDirectRasterBuild direct_build{};
    std::size_t direct_bytes{};
    metal::DirectImageFailure image_failure{};
    bool Built() const { return raster || patch || geometry || direct_build; }
};

// Read live guest descriptors before the game reuses its resource table.
BuiltPrograms BuildProgramsOffThread(const MetalGraphicsProgramCompilers::Parallel& parallel,
                                     const MetalGuestDraw& draw, int kind, bool try_direct = false) {
    BuiltPrograms out;
    std::string error;
    try {
        auto& prof = CompileProfile();
        CompileProfileScope scope{prof.front_ns, prof.front_n};
        if (try_direct && kind == 0 && parallel.capture_direct) {
            try {
                metal::DirectImageFailureScope capture(parallel.raster ? nullptr : &out.image_failure);
                out.direct_build = parallel.capture_direct(*parallel.memory, draw, out.direct_bytes);
                if (out.direct_build) return out;
            } catch (...) {
                // A declined translation keeps the original compiler available.
            }
        }
        if (kind == 0) {
            if (parallel.raster) out.raster = parallel.raster(*parallel.memory, draw, error);
        }
        else if (kind == 1) out.patch = parallel.patch(*parallel.memory, draw, error);
        else out.geometry = parallel.geometry(*parallel.memory, draw, error);
    } catch (...) {
        return {};
    }
    return out;
}

// Backend compilation only needs the captured draw and owned program data.
void WarmPrograms(const MetalGraphicsProgramCompilers::Parallel& parallel,
                  const MetalGuestDraw& draw, BuiltPrograms& built) {
    try {
        auto& prof = CompileProfile();
        CompileProfileScope scope{prof.warm_ns, prof.warm_n};
        if (built.raster && parallel.warm_raster) parallel.warm_raster(draw, *built.raster);
        else if (built.patch && parallel.warm_patch) parallel.warm_patch(draw, *built.patch);
        else if (built.geometry && parallel.warm_geometry) parallel.warm_geometry(draw, *built.geometry);
    } catch (...) {
        built = {};
    }
}

void AppendBuilt(BuiltPrograms&& built, std::vector<MetalVerifiedRasterPrograms>& raster,
                 std::vector<MetalVerifiedTessellationPrograms>& tessellation,
                 std::vector<MetalVerifiedGeometryPrograms>* geometry) {
    if (built.raster) raster.push_back(std::move(*built.raster));
    else if (built.patch) tessellation.push_back(std::move(*built.patch));
    else if (built.geometry && geometry) geometry->push_back(std::move(*built.geometry));
}

// Compiles one representative draw per distinct program set among `misses` on worker
// threads and appends successful results to the caches. Draws whose specialization
// differs from their representative's, and programs a worker could not build (e.g.
// GPU-written inputs the side-effect-free reader refuses), are compiled by the serial
// reselect pass afterwards.
void CompileMissesConcurrently(std::span<const MetalGuestDraw> draws, std::span<const std::size_t> misses,
                               std::vector<MetalVerifiedRasterPrograms>& raster,
                               std::vector<MetalVerifiedTessellationPrograms>& tessellation,
                               std::vector<MetalVerifiedGeometryPrograms>* geometry,
                               const MetalGraphicsProgramCompilers::Parallel& parallel) {
    std::map<MissKey, std::size_t> unique;
    for (const auto draw_index : misses) unique.try_emplace(ProgramMissKey(draws[draw_index]), draw_index);
    struct Job {
        std::size_t draw_index;
        int kind;
        BuiltPrograms built;
    };
    std::vector<Job> jobs;
    jobs.reserve(unique.size());
    for (const auto& [key, draw_index] : unique) {
        const int kind = static_cast<int>(key[0]);
        if (HasCompiler(parallel, kind, geometry != nullptr)) jobs.push_back({draw_index, kind, {}});
    }
    // One program gains nothing from a worker, and the serial path's syncing reader can
    // build programs whose inputs the side-effect-free worker reader must refuse.
    if (jobs.size() < 2) return;

    const auto t0 = std::chrono::steady_clock::now();
    // The map orders jobs by kind, then pixel shader, then the other stages.
    // Warming adjacent variants can block all workers on one Metal function.
    // Start one per fragment address first. Only the work order changes, so
    // profile insertion and serial re-selection stay deterministic.
    std::vector<std::size_t> order;
    if (jobs.size() > parallel.max_threads &&
        (parallel.warm_raster || parallel.warm_patch || parallel.warm_geometry)) {
        order.resize(jobs.size());
        std::size_t first = 0, last = jobs.size();
        std::uint64_t previous = 0;
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            const auto ps = draws[jobs[i].draw_index].state.Program(Stage::Ps).Address();
            const bool repeated = i && ps == previous && jobs[i].kind == jobs[i - 1].kind;
            order[repeated ? --last : first++] = i;
            previous = ps;
        }
        std::reverse(order.begin() + first, order.end());
    }
    std::atomic<std::size_t> next{0};
    const auto work = [&] {
        for (auto i = next.fetch_add(1, std::memory_order_relaxed); i < jobs.size();
             i = next.fetch_add(1, std::memory_order_relaxed)) {
            auto& job = jobs[order.empty() ? i : order[i]];
            job.built = BuildProgramsOffThread(parallel, draws[job.draw_index], job.kind);
            if (job.built.Built()) WarmPrograms(parallel, draws[job.draw_index], job.built);
        }
    };
    const auto thread_count = std::min<std::size_t>(parallel.max_threads, jobs.size());
    std::vector<std::thread> workers;
    workers.reserve(thread_count > 0 ? thread_count - 1 : 0);
    for (std::size_t t = 1; t < thread_count; ++t) workers.emplace_back(work);
    work();
    for (auto& worker : workers) worker.join();

    std::size_t compiled = 0;
    for (auto& job : jobs) {
        if (!job.built.Built()) continue;
        AppendBuilt(std::move(job.built), raster, tessellation, geometry);
        ++compiled;
    }
    if (parallel.on_complete) {
        parallel.on_complete(static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - t0).count()),
                             jobs.size(), compiled);
    }
}

} // namespace

struct MetalAsyncProgramCompiler::Impl {
    // Off-thread builds of one specialization key that never yield a matching program
    // (e.g. memory-dependent specialization) fall back to serial.
    static constexpr unsigned kMaxAttempts = 4;
    // Keep the queue bounded and ordered by descriptor lifetime so readers can
    // prioritize live work before GT7's per-frame SRT ring buffer wraps.
    static constexpr std::size_t kMaxQueued = 96;
    static constexpr std::size_t kReaderReserve = 16;
    static constexpr std::size_t kWarmLimit = kMaxQueued - kReaderReserve;
    static constexpr std::size_t kDemandReserve = 4;
    static constexpr unsigned kRepeatedDraws = 4;
    static constexpr std::size_t kMaxConcurrentPerBase = 6;
    static constexpr auto kMaxQueueAge = std::chrono::milliseconds(60);
    using Traffic = metal::RecentDraws;
    static constexpr auto kDemandWindow = Traffic::kWindow;

    // Base key + the masked user-data values the shader is known to specialize on.
    using SpecKey = std::vector<std::uint64_t>;
    // Pending jobs already track draw demand. Remember recent misses for
    // specializations that could not enter the queue, too. Never keep a
    // rejected draw's guest pointers or count a rejection as a compile.
    struct Attempts {
        unsigned tries = 0;
        bool skip_direct = false;
        unsigned waiting = 0;
        std::chrono::steady_clock::time_point first_miss{};
        std::chrono::steady_clock::time_point retry_after{};
        std::chrono::steady_clock::time_point failure_backoff{};
        metal::DirectImageFailure image_failure{};

        unsigned DemandAt(std::chrono::steady_clock::time_point now) {
            if (!waiting || now - first_miss > kDemandWindow) {
                first_miss = now;
                waiting = 0;
            }
            return ++waiting;
        }
    };
    struct SpecRegister {
        std::uint8_t stage;
        std::uint8_t user_register;
        std::uint32_t mask;
        auto operator<=>(const SpecRegister&) const = default;
    };

    MetalGraphicsProgramCompilers::Parallel compilers;
    std::function<void(bool)> set_busy;
    std::function<void(bool)> set_reading;
    std::size_t active_readers = 0; // under mutex, excludes immutable warm jobs
    TimeSource read_clock = std::chrono::steady_clock::now;

    struct Family {
        std::size_t pending = 0;
        Traffic blocked;
    };

    // The render thread updates demand only for draws that actually missed.
    // A pending map node stays alive until eviction or the completed job's merge.
    struct Demand {
        unsigned draws = 0; // render thread only, lifetime total for prewarm
        const std::chrono::steady_clock::time_point submitted;
        Traffic direct;
        std::unique_ptr<metal::PipelineDemandTrace> trace;
        const Traffic* blocked = nullptr; // family node lives through the final merge
        std::chrono::steady_clock::time_point refresh_at = submitted + kMaxQueueAge / 2; // render thread
        explicit Demand(Traffic::Clock::time_point now) : submitted(now) {}
        bool UrgentForBatch(Traffic::Clock::time_point now) const {
            // Every job starts with one miss. Leave a fresh single miss, any
            // repeated request, and every recently blocked family unbatched.
            const auto age = now - direct.latest.load(std::memory_order_relaxed);
            return age < kDemandWindow / 2 ||
                   (age <= kDemandWindow && direct.weight.load(std::memory_order_relaxed) > 1) ||
                   blocked->Score(now) != 0;
        }
        unsigned Score(std::chrono::steady_clock::time_point now) const {
            // Rotating SRT pointers can hit the variant cap without ever
            // refreshing an exact key. Boost the family to open a slot, but
            // never substitute a different material or refresh its pointers.
            return std::max(direct.Score(now), blocked->Score(now) / 2);
        }
    };
    struct Job {
        MissKey base;
        SpecKey key;
        int kind;
        std::chrono::steady_clock::time_point enqueued_at;
        MetalGuestDraw draw;
        Demand* demand;
        bool skip_direct = false;
    };
    struct Done {
        MissKey base;
        SpecKey key;
        BuiltPrograms built;
        bool expired = false;
        std::optional<std::uint64_t> failed_inputs{};
        bool ready_sibling = false;
        bool pressure_hit = false;
        bool retry_later = false;
        bool displaced = false;
        std::size_t retained_bytes = 0;
        bool live_candidate = false;
        bool unconfirmed_images = false;
        bool retry_without_direct = false;
    };
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable burst_wake;
    std::list<Job> queue;
    // Keep an ordinary reader available even when extra workers are parked.
    // Wake them only on a burst, before the ring of guest descriptors wraps.
    static constexpr std::size_t kBurstThreshold = 4;
    bool use_burst = false;
    bool refresh_queued_direct = false;
    unsigned reader_pops = 0;
    struct WarmJob {
        MetalGuestDraw draw;
        Done result;
        Demand* demand;
    };
    std::condition_variable warm_wake;
    std::condition_variable load_wake;
    std::list<WarmJob> warm_queue;
    std::size_t checking_ready = 0;
    unsigned warm_pops = 0;
    unsigned hint_cursor = 0;
    std::size_t live_backlog = 0;

    // Let the selector see the translated program before spending a Metal
    // slot on a layout that may never be used again. The ordinary PSO
    // compiler is still responsible for the exact layout after a live match.
    // An indirect image with bit 31 clear can be a legitimate null binding.
    // Use this only to decide when to compile, never to reject a program.
    static bool UnconfirmedImages(const MetalVerifiedRasterPrograms& raster) {
        return raster.fragment && std::ranges::any_of(raster.fragment->program.quick_desc_words,
            [](const auto& word) {
                return word.offset >= 16 && word.mask == 0x80000000u && !word.value;
            });
    }
    // Keep an extra, bounded share of the existing warm queue for completed
    // captures only. No reader slots, lifetime extensions or extra workers.
    // Charge jobs until Merge, including siblings temporarily out for a lookup.
    bool retain_overflow = false;
    bool admit_busy_families = false;
    static constexpr std::size_t kRetainedJobs = 64;
    static constexpr std::size_t kRetainedBytes = 16u << 20;
    std::size_t retained_queued = 0, retained_pending = 0, retained_bytes = 0; // mutex

    std::size_t WarmSlots() const {
        return warm_queue.size() + checking_ready - retained_queued;
    }

    // Logical payload, counting even shared shader words in full. Opaque
    // callback allocations are covered by the separate hard job limit.
    std::size_t RetainCharge(const MetalVerifiedRasterPrograms& raster, const SpecKey& key) const {
        if (!retain_overflow || retained_pending >= kRetainedJobs) return 0;
        const auto room = std::min<std::size_t>(1u << 20, kRetainedBytes - retained_bytes);
        if (room < sizeof(WarmJob)) return 0;
        auto bytes = sizeof(WarmJob);
        const auto add = [&](std::size_t count, std::size_t width) {
            if (count > (room - bytes) / width) return false;
            bytes += count * width;
            return true;
        };
        const auto vector = [&](const auto& items) { return add(items.capacity(), sizeof(items[0])); };
        const auto stage = [&](const MetalVerifiedShaderStage& shader) {
            const auto& p = shader.program;
            return add(p.gcn.size(), sizeof(std::uint32_t)) && add(p.spirv.size(), sizeof(std::uint32_t)) &&
                   vector(p.user_registers) && vector(p.quick_desc_words) && vector(shader.buffers) &&
                   vector(shader.images) && vector(shader.samplers);
        };
        if (!vector(key) || !stage(raster.vertex) || (raster.fragment && !stage(*raster.fragment))) return 0;
        return bytes;
    }
    std::vector<Done> done;
    bool stopping = false;
    std::vector<std::thread> workers;

    // Render-thread state.
    bool reading = false;
    std::size_t outstanding = 0; // queued + running + finished but not merged
    std::map<SpecKey, Demand> pending;
    std::map<MissKey, Family> pending_per_base;
    std::map<SpecKey, Attempts> attempts;
    // A rotating descriptor can make thousands of draws miss without ever
    // repeating one specialization key. Use that traffic only to schedule a
    // fresh reader. Never reuse another draw's descriptors or compile result.
    std::map<MissKey, Attempts> blocked_families;
    // A failed guest read may be specific to a ring of user-data pointers.
    // A null value requires synchronous compilation for all remaining draws.
    std::map<SpecKey, std::optional<std::uint64_t>> failures;
    std::map<MissKey, std::vector<SpecRegister>> learned;
    // The guest-dependent front end usually finishes well before Metal.
    // Expose its scheduling hints early, never its incomplete program. An
    // original demand still owns the coarse key until its result is merged.
    struct Discovery {
        std::vector<SpecRegister> regs;
        SpecKey first;
    };
    std::vector<std::pair<MissKey, Discovery>> discoveries; // protected by mutex
    std::map<MissKey, Discovery> warming_first; // render thread only
    Stats stats;

    // Only schedules a retry. A collision takes the usual synchronous path,
    // and every completed program still passes live specialization checks.
    static std::uint64_t InputHash(const MetalGuestDraw& draw) {
        std::uint64_t hash = 0xcbf29ce484222325ull;
        for (std::size_t i = 0; i < static_cast<std::size_t>(Stage::Count); ++i) {
            for (auto word : draw.state.Program(static_cast<Stage>(i)).UserData()) {
                hash = (hash ^ word) * 0x100000001b3ull;
            }
        }
        return hash;
    }

    static SpecKey MaskedKey(const MissKey& base, const MetalGuestDraw& draw,
                             const std::vector<SpecRegister>& regs) {
        SpecKey key(base.begin(), base.end());
        for (const auto& reg : regs) {
            const auto ud = draw.state.Program(static_cast<Stage>(reg.stage)).UserData();
            key.push_back(reg.user_register < ud.size() ? (ud[reg.user_register] & reg.mask) : ~0ull);
        }
        return key;
    }

    SpecKey KeyFor(const MissKey& base, const MetalGuestDraw& draw) const {
        if (!warming_first.empty()) {
            if (const auto it = warming_first.find(base); it != warming_first.end()) {
                auto key = MaskedKey(base, draw, it->second.regs);
                if (key == it->second.first) key.resize(base.size());
                return key;
            }
        }
        if (const auto it = learned.find(base); it != learned.end()) return MaskedKey(base, draw, it->second);
        return SpecKey(base.begin(), base.end());
    }

    static void GatherRegisters(std::vector<SpecRegister>& regs, const BuiltPrograms& built) {
        const auto add = [&](Stage stage, const MetalVerifiedShaderProgram& program) {
            std::uint16_t mask_bits = 0;
            for (const auto& condition : program.user_registers) {
                const SpecRegister reg{static_cast<std::uint8_t>(stage), condition.user_register, condition.mask};
                if (std::ranges::find(regs, reg) == regs.end()) regs.push_back(reg);
                if (condition.user_register < 16u) mask_bits |= static_cast<std::uint16_t>(1u << condition.user_register);
            }
            // Also learn memory/SRT-dependent specialization registers (`spec_reg_mask`) so
            // distinct materials sharing one shader binary compile in parallel instead of
            // colliding on `base` and tripping kMaxAttempts into serial fallback.
            if (program.matches_specialization) {
                std::uint16_t extra = program.spec_reg_mask & static_cast<std::uint16_t>(~mask_bits);
                while (extra) {
                    const auto ri = static_cast<std::uint8_t>(__builtin_ctz(extra));
                    const SpecRegister reg{static_cast<std::uint8_t>(stage), ri, 0xffffffffu};
                    if (std::ranges::find(regs, reg) == regs.end()) regs.push_back(reg);
                    extra &= static_cast<std::uint16_t>(extra - 1u);
                }
            }
        };
        if (built.raster) {
            add(Stage::Vs, built.raster->vertex.program);
            if (built.raster->fragment) add(Stage::Ps, built.raster->fragment->program);
        } else if (built.patch) {
            add(Stage::Ls, built.patch->local.program);
            add(Stage::Hs, built.patch->hull.program);
            add(Stage::Vs, built.patch->domain.program);
            add(Stage::Ps, built.patch->fragment.program);
        } else if (built.geometry) {
            add(Stage::Es, built.geometry->export_stage.program);
            add(Stage::Gs, built.geometry->geometry_stage.program);
            add(Stage::Vs, built.geometry->copy_shader);
            add(Stage::Ps, built.geometry->fragment.program);
        }
        std::ranges::sort(regs);
    }

    void RequestAgain(Demand& demand, const MetalGuestDraw& draw) {
        const auto now = read_clock();
        demand.direct.Record(now);
        ++demand.draws;
        if (demand.trace) demand.trace->Requested(1);
        if (now < demand.refresh_at) return;

        // A live draw supplies new SRT pointers. Only refresh jobs that no
        // reader has claimed. Keep the queue ordered by descriptor lifetime.
        std::lock_guard lock(mutex);
        const auto it = std::ranges::find(queue, &demand, &Job::demand);
        if (it == queue.end()) {
            demand.refresh_at = std::chrono::steady_clock::time_point::max();
            return;
        }
        // One earlier check for strict Direct. The SRT ring can turn over
        // before the ordinary 30 ms refresh. Only move a job when a later
        // request supplies different declared pixel inputs.
        const auto ordinary = it->enqueued_at + kMaxQueueAge / 2;
        if (now < ordinary) {
            demand.refresh_at = ordinary;
            const auto& ps = draw.state.Program(Stage::Ps);
            const auto count = (ps.Resources2() >> 1) & 31u;
            if (count > ps.UserData().size() ||
                std::ranges::equal(ps.UserData().first(count),
                                   it->draw.state.Program(Stage::Ps).UserData().first(count))) return;
        }
        it->draw = draw;
        it->enqueued_at = now;
        demand.refresh_at = now + kMaxQueueAge / 2;
        queue.splice(queue.end(), queue, it);
    }

    bool RasterReady(const MetalGuestDraw& draw, const MetalVerifiedRasterPrograms& raster) const {
        try {
            return compilers.raster_prepared(draw, raster);
        } catch (...) {
            return false;
        }
    }

    // Multiple descriptor sets may have reached the queue before their shared
    // pipeline finished. Release them now, even when every worker is about to
    // enter another slow build. Stage hashes are a filter, never proof of a hit.
    void PublishWarm(Done completed) {
        std::list<WarmJob> candidates;
        std::unique_lock lock(mutex);
        if (completed.built.raster && !completed.built.raster->direct &&
            compilers.raster_prepared && !warm_queue.empty()) {
            const auto& built = *completed.built.raster;
            for (auto it = warm_queue.begin(); it != warm_queue.end();) {
                auto current = it++;
                const auto& pending = current->result.built.raster;
                if (pending && pending->vertex.program.spirv.Hash() == built.vertex.program.spirv.Hash() &&
                    pending->FragmentHash() == built.FragmentHash()) {
                    candidates.splice(candidates.end(), warm_queue, current);
                }
            }
        }
        done.push_back(std::move(completed));
        if (candidates.empty()) return;
        const auto count = candidates.size();
        checking_ready += count;
        lock.unlock();
        std::vector<Done> ready;
        for (auto it = candidates.begin(); it != candidates.end();) {
            if (!RasterReady(it->draw, *it->result.built.raster)) {
                ++it;
                continue;
            }
            it->result.ready_sibling = true;
            ready.push_back(std::move(it->result));
            it = candidates.erase(it);
        }
        lock.lock();
        checking_ready -= count;
        for (auto& result : ready) {
            if (result.retained_bytes) --retained_queued;
            done.push_back(std::move(result));
        }
        if (candidates.empty() || stopping) return;
        warm_queue.splice(warm_queue.begin(), candidates);
        lock.unlock();
        warm_wake.notify_all();
        load_wake.notify_all();
    }

    void RunWarm(bool load_only = false, bool may_assist = false) {
        metal::FragmentAliasWorker alias_worker;
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(AsyncCompileQos(), 0);
        bool boosted = false;
#endif
        for (;;) {
            std::unique_lock lock(mutex);
            // Never hold the program queue lock over a raster build. Recheck
            // warm work and stop state before borrowing another job.
            if (may_assist && !stopping && warm_queue.empty()) {
                lock.unlock();
#if defined(__APPLE__)
                if (boosted) {
                    pthread_set_qos_class_self_np(AsyncCompileQos(), 0);
                    boosted = false;
                }
#endif
                if (compilers.assist_raster()) continue;
                lock.lock();
            }
            (load_only ? load_wake : warm_wake).wait(lock, [&] {
                return stopping || (!warm_queue.empty() && (!load_only || compilers.race_loading()));
            });
            if (stopping) return;
            // A shader needed by many live draws can restore a whole surface.
            // Keep every fourth pop FIFO so rare materials also make progress.
            auto chosen = metal::PickLivePipeline(warm_queue, warm_pops, read_clock());
            auto job = std::move(*chosen);
            warm_queue.erase(chosen);
            if (job.result.retained_bytes) --retained_queued;
            metal::FragmentHints hints;
            const auto group_limit = metal::FragmentHints::Limit();
            const auto& raster = job.result.built.raster;
            if (group_limit && warm_queue.size() >= metal::FragmentHints::Backlog &&
                compilers.race_loading && compilers.race_loading() && raster && raster->vertex.srt &&
                raster->fragment && metal::FragmentHints::Large(raster->fragment->program.spirv)) {
                const auto now = read_clock();
                if (!job.demand->UrgentForBatch(now)) {
                    // Skip the immediate worker picks and rotate a short lookahead.
                    // Queue positions, priority and pending ownership never change.
                    const auto owner = raster->fragment->program.spirv.Hash();
                    auto it = std::next(warm_queue.begin(), 4 + hint_cursor % 12u);
                    hint_cursor += group_limit - 1;
                    for (unsigned n = 0; n < 12 && it != warm_queue.end() && hints.count + 1 < group_limit;
                         ++n, ++it) {
                        const auto& next = it->result.built.raster;
                        if (!next || !next->vertex.srt || !next->fragment || it->demand->UrgentForBatch(now)) continue;
                        hints.Offer(next->fragment->program.spirv, owner);
                    }
                    if (hints.count) {
                        // This job's own demand survives until PublishWarm. Other
                        // jobs may be evicted, so never retain their demand nodes.
                        hints.eligible = [this, demand = job.demand] {
                            if (!compilers.race_loading()) return false;
                            std::lock_guard guard(mutex);
                            return !stopping && !demand->UrgentForBatch(read_clock());
                        };
                    }
                }
            }
            lock.unlock();
#if defined(__APPLE__)
            const bool loading = compilers.race_loading && compilers.race_loading();
            if (loading != boosted) {
                pthread_set_qos_class_self_np(loading ? QOS_CLASS_DEFAULT : AsyncCompileQos(), 0);
                boosted = loading;
            }
#endif
            {
#if defined(__APPLE__)
                VisibleCompileScope priority(!loading && job.demand->Score(read_clock()));
#endif
                metal::FragmentHintScope lookahead(hints);
                metal::PipelineDemandTrace::Build measure(job.demand->trace.get());
                auto& built = job.result.built;
                if (built.direct_build) {
                    // A failed native build never enters the ordinary PSO
                    // failure map. Re-read the next live demand off-thread.
                    try {
                        built.raster = built.direct_build();
                    } catch (...) {
                        built.raster.reset();
                    }
                    built.direct_build = {};
                    if (!built.raster || !built.raster->direct) {
                        built.raster.reset();
                        job.result.retry_without_direct = bool(compilers.raster);
                    }
                } else {
                    WarmPrograms(compilers, job.draw, built);
                }
            }
            PublishWarm(std::move(job.result));
        }
    }

    void Run(bool separate_warm, bool burst = false) {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(separate_warm ? AsyncReaderQos() : AsyncCompileQos(), 0);
#endif
        for (;;) {
            Job job;
            bool expired = false;
            {
                std::unique_lock lock(mutex);
                if (burst) {
                    burst_wake.wait(lock, [&] { return stopping || queue.size() >= kBurstThreshold; });
                } else {
                    wake.wait(lock, [&] { return stopping || !queue.empty(); });
                }
                if (stopping) return;
                // Give heavily used surfaces priority only within the current
                // descriptor refresh window. Newer draws win ties, and every
                // fourth read takes the latest submission unconditionally.
                const auto now = read_clock();
                auto chosen = metal::PickShaderRead(queue, reader_pops, now, kMaxQueueAge, use_burst);
                job = std::move(*chosen);
                queue.erase(chosen);
                expired = now - job.enqueued_at > kMaxQueueAge;
                if (!expired) ++active_readers;
            }
            if (expired) {
                CompileProfile().expired.fetch_add(1, std::memory_order_relaxed);
                std::lock_guard lock(mutex);
                done.push_back({job.base, std::move(job.key), {}, true});
                continue;
            }
            auto* trace = job.demand->trace.get();
            if (trace) trace->read_start = CompileProfileNowNs();
            auto built = BuildProgramsOffThread(compilers, job.draw, job.kind, !job.skip_direct);
            if (trace) trace->read_finish = CompileProfileNowNs();
            bool warm = separate_warm && built.Built();
            const bool can_check = warm && built.raster && compilers.warm_raster && compilers.raster_prepared;
            if (can_check) {
                // A different guest specialization may already have produced the
                // same render pipeline. Don't wait behind unrelated Metal builds.
                warm = !RasterReady(job.draw, *built.raster);
            }
            const auto failed_inputs = built.Built() ? std::nullopt : std::optional{InputHash(job.draw)};
            Discovery discovery;
            if (warm && job.key.size() == job.base.size()) {
                GatherRegisters(discovery.regs, built);
                if (!discovery.regs.empty()) discovery.first = MaskedKey(job.base, job.draw, discovery.regs);
            }
            {
                std::unique_lock lock(mutex);
                --active_readers;
                if (stopping) return;
                if (live_backlog && can_check && warm && job.draw.state.primitive != 17u &&
                    built.raster->vertex.srt && built.raster->fragment &&
                    built.raster->vertex.has_only_raster_effects && built.raster->fragment->has_only_raster_effects) {
                    const bool suspect = UnconfirmedImages(*built.raster);
                    if (suspect || WarmSlots() >= live_backlog) {
                        // Everything below uses owned code. Do not retain guest
                        // pointers or hold the admission lock over analysis.
                        lock.unlock();
                        try {
                            (void)GraphicsImageSampleUsage(built.raster->vertex);
                            (void)GraphicsImageSampleUsage(*built.raster->fragment);
                        } catch (...) {
                            built = {};
                        }
                        lock.lock();
                        if (stopping) return;
                        done.push_back({.base = job.base, .key = std::move(job.key), .built = std::move(built),
                                        .live_candidate = true, .unconfirmed_images = suspect});
                        continue;
                    }
                }
                const bool pressure = (can_check || built.direct_build) && WarmSlots() >= kWarmLimit;
                std::size_t charge = 0;
                if (pressure && warm) {
                    if (built.direct_build) {
                        // The Direct compiler has finished reading a short-lived
                        // descriptor table. Retain its owned AIR and exact VS
                        // without allowing unbounded draft or byte counts.
                        const auto room = std::min<std::size_t>(1u << 20, kRetainedBytes - retained_bytes);
                        const auto overhead = sizeof(WarmJob) + job.key.capacity() * sizeof(job.key[0]);
                        if (retain_overflow && retained_pending < kRetainedJobs && built.direct_bytes &&
                            overhead < room && built.direct_bytes <= room - overhead)
                            charge = overhead + built.direct_bytes;
                    } else {
                        charge = RetainCharge(*built.raster, job.key);
                    }
                }
                if (pressure && warm && !charge) {
                    // Keep the last slots available for reader-side hits, even
                    // with every Metal worker occupied. Only replace waiting
                    // raster jobs that have lost all recent demand. Otherwise
                    // try the new key again on a later draw. Never publish an
                    // unprepared layout or retain its guest pointers for retry.
                    const auto now = read_clock();
                    auto stale = warm_queue.end();
                    if (job.demand->Score(now) >= kRepeatedDraws) {
                        stale = std::find_if(warm_queue.begin(), warm_queue.end(), [&](const auto& item) {
                            return !item.result.retained_bytes &&
                                   (item.result.built.raster || item.result.built.direct_build) &&
                                   now - item.demand->submitted > kDemandWindow &&
                                   !item.demand->Score(now);
                        });
                    }
                    if (stale == warm_queue.end()) {
                        done.push_back({.base = job.base, .key = std::move(job.key), .expired = true,
                                        .retry_later = true});
                        continue;
                    }
                    done.push_back({.base = stale->result.base, .key = std::move(stale->result.key),
                                    .expired = true, .retry_later = true, .displaced = true});
                    warm_queue.erase(stale);
                }
                if (warm) {
                    if (!discovery.regs.empty()) discoveries.emplace_back(job.base, std::move(discovery));
                    warm_queue.push_back({std::move(job.draw), {job.base, std::move(job.key), std::move(built)},
                                          job.demand});
                    if (charge) {
                        warm_queue.back().result.retained_bytes = charge;
                        ++retained_queued;
                        ++retained_pending;
                        retained_bytes += charge;
                    }
                } else {
                    done.push_back({job.base, std::move(job.key), std::move(built), false, failed_inputs,
                                    false, pressure});
                }
            }
            if (warm) warm_wake.notify_one();
            if (warm && compilers.race_loading && compilers.race_loading()) load_wake.notify_one();
        }
    }
};

MetalAsyncProgramCompiler::MetalAsyncProgramCompiler(unsigned threads, MetalGraphicsProgramCompilers::Parallel compilers,
                                                     std::function<void(bool)> set_busy,
                                                     std::function<void(bool)> set_reading, TimeSource clock,
                                                     bool retain_raster_overflow, bool admit_busy_families,
                                                     bool live_raster_demand, bool burst_readers)
    : impl_(std::make_unique<Impl>()) {
    impl_->retain_overflow = retain_raster_overflow;
    impl_->admit_busy_families = admit_busy_families;
    impl_->compilers = std::move(compilers);
    impl_->set_busy = std::move(set_busy);
    impl_->set_reading = std::move(set_reading);
    if (clock) impl_->read_clock = clock;
    const unsigned count = std::max(1u, threads);
    if (live_raster_demand) impl_->live_backlog = std::max(4u, count);
    const auto& callbacks = impl_->compilers;
    const bool separate_warm = callbacks.warm_raster || callbacks.warm_patch ||
                               callbacks.warm_geometry || callbacks.capture_direct;
    // Metal library builds can outlast the entire descriptor ring. Reserve readers
    // for the short guest-dependent phase and prioritize immutable work independently.
    const unsigned readers = separate_warm ? std::max(1u, count / 4) : count;
    const unsigned extra = burst_readers && separate_warm && count >= 4 && readers < 3 ? 3 - readers : 0;
    impl_->use_burst = extra != 0;
    if (callbacks.capture_direct && !callbacks.raster) {
        const auto* flag = std::getenv("ARMGT_DIRECT_QUEUE_REFRESH");
        impl_->refresh_queued_direct = flag && std::strcmp(flag, "1") == 0;
    }
    impl_->workers.reserve(readers + extra + (separate_warm ? count : 0));
    for (unsigned i = 0; i < readers; ++i) {
        impl_->workers.emplace_back([impl = impl_.get(), separate_warm] { impl->Run(separate_warm); });
    }
    for (unsigned i = 0; i < extra; ++i) {
        impl_->workers.emplace_back([impl = impl_.get()] { impl->Run(true, true); });
    }
    if (separate_warm) {
        const auto helpers = callbacks.assist_raster ? std::min(4u, count / 2) : 0u;
        for (unsigned i = 0; i < count; ++i) {
            impl_->workers.emplace_back([impl = impl_.get(), assist = i < helpers] { impl->RunWarm(false, assist); });
        }
        if (callbacks.race_loading && count >= 4) {
            for (unsigned i = 0; i < 2; ++i) {
                impl_->workers.emplace_back([impl = impl_.get()] { impl->RunWarm(true); });
            }
        }
    }
}

MetalAsyncProgramCompiler::~MetalAsyncProgramCompiler() {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->stopping = true;
        impl_->queue.clear();
        impl_->warm_queue.clear();
    }
    impl_->wake.notify_all();
    impl_->burst_wake.notify_all();
    impl_->warm_wake.notify_all();
    impl_->load_wake.notify_all();
    for (auto& worker : impl_->workers) worker.join();
    // Running jobs finished before join; workers no longer touch guest memory.
    if (impl_->reading && impl_->set_reading) impl_->set_reading(false);
    if (impl_->outstanding && impl_->set_busy) impl_->set_busy(false);
}

void MetalAsyncProgramCompiler::Merge(std::vector<MetalVerifiedRasterPrograms>& raster,
                                      std::vector<MetalVerifiedTessellationPrograms>& tessellation,
                                      std::vector<MetalVerifiedGeometryPrograms>* geometry) {
    auto& impl = *impl_;
    if (!impl.outstanding) return;
    std::vector<Impl::Done> finished;
    std::vector<std::pair<MissKey, Impl::Discovery>> discoveries;
    {
        std::lock_guard lock(impl.mutex);
        finished.swap(impl.done);
        if (impl.retained_pending) {
            for (const auto& item : finished) {
                if (!item.retained_bytes) continue;
                --impl.retained_pending;
                impl.retained_bytes -= item.retained_bytes;
                ++impl.stats.retained_merged;
            }
        }
        discoveries.swap(impl.discoveries);
        // Defer and Merge run on the same thread. Once the queue and reader
        // count are empty no new reader can start before the next Defer.
        if (impl.reading && impl.queue.empty() && !impl.active_readers) {
            impl.reading = false;
            if (impl.set_reading) impl.set_reading(false);
        }
    }
    for (auto& [base, hint] : discoveries) impl.warming_first.insert_or_assign(base, std::move(hint));
    for (auto& item : finished) {
        if (item.key.size() == item.base.size()) impl.warming_first.erase(item.base);
        const auto pending = impl.pending.find(item.key);
        if (pending != impl.pending.end()) {
            if (const auto& t = pending->second.trace) {
                const auto& built = item.built;
                const auto vertex = built.raster ? built.raster->vertex.program.spirv.Hash() :
                    built.patch ? built.patch->domain.program.spirv.Hash() :
                    built.geometry ? built.geometry->geometry_stage.program.spirv.Hash() : 0;
                const auto fragment = built.raster ? built.raster->FragmentHash() :
                    built.patch ? built.patch->fragment.program.spirv.Hash() :
                    built.geometry ? built.geometry->fragment.program.spirv.Hash() : 0;
                t->Report("program", vertex, fragment,
                    item.retry_without_direct ? "direct-fallback" :
                    item.expired ? (item.retry_later ? "retry" : "expired") :
                    !built.Built() ? "failed" : item.live_candidate ? "forwarded" :
                    item.ready_sibling ? "sibling" : "ready");
            }
            if (item.built.Built()) {
                const auto elapsed = impl.read_clock() - pending->second.submitted;
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
                impl.stats.queue_us += us;
                impl.stats.longest_us = std::max<std::uint64_t>(impl.stats.longest_us, us);
            }
            if (item.built.raster) {
                item.built.raster->deferred_draws = pending->second.draws;
            }
            impl.pending.erase(pending);
        }
        if (const auto pit = impl.pending_per_base.find(item.base); pit != impl.pending_per_base.end()) {
            if (--pit->second.pending == 0) impl.pending_per_base.erase(pit);
        }
        --impl.outstanding;
        if (item.retry_without_direct) {
            // Keep the existing demand/queue policy. This is a conservative
            // routing hint, never permission to reuse a compiled program.
            auto& attempt = impl.attempts[item.key];
            attempt.skip_direct = true;
            if (attempt.tries) --attempt.tries;
            continue;
        }
        if (item.expired) {
            if (const auto ait = impl.attempts.find(item.key); ait != impl.attempts.end() && ait->second.tries > 0) {
                --ait->second.tries;
                if (item.retry_later) {
                    ait->second.retry_after = impl.read_clock() + Impl::kDemandWindow / 2;
                }
            }
            impl.stats.pressure_retries += item.retry_later;
            impl.stats.displaced += item.displaced;
            continue;
        }
        if (item.built.Built()) {
            ++impl.stats.built;
            impl.stats.live_candidates += item.live_candidate;
            impl.stats.unconfirmed_images += item.unconfirmed_images;
            impl.stats.ready_siblings += item.ready_sibling;
            impl.stats.pressure_hits += item.pressure_hit;
            if (!impl.failures.empty()) impl.failures.erase(item.key);
            Impl::GatherRegisters(impl.learned[item.base], item.built);
            AppendBuilt(std::move(item.built), raster, tessellation, geometry);
        } else {
            ++impl.stats.failed;
            // One fresh capture at most. Repeating the same inputs, failing a
            // second time or throwing in the Metal warmup goes straight to sync.
            const auto attempt = impl.attempts.find(item.key);
            if (attempt != impl.attempts.end()) attempt->second.image_failure = item.built.image_failure;
            if (attempt == impl.attempts.end() || attempt->second.tries != 1) item.failed_inputs.reset();
            if (impl.failures.size() >= 8192) impl.failures.clear();
            impl.failures.insert_or_assign(std::move(item.key), item.failed_inputs);
        }
    }
    if (!impl.outstanding && impl.set_busy) impl.set_busy(false);
}

bool MetalAsyncProgramCompiler::Defer(const MetalGuestDraw& draw, bool has_geometry_cache) {
    return Queue(draw, has_geometry_cache, false);
}

bool MetalAsyncProgramCompiler::DeferOrdinaryRaster(const MetalGuestDraw& draw) {
    return Queue(draw, false, true);
}

bool MetalAsyncProgramCompiler::Queue(const MetalGuestDraw& draw, bool has_geometry_cache, bool ordinary_only) {
    auto& impl = *impl_;
    auto base = ProgramMissKey(draw);
    // Keep all four stages in the key. The Direct pipeline builder compiles
    // the final raster pair and stores the validated ES/GS execution plan.
    if (base[0] == 2 && !ordinary_only && impl.compilers.capture_direct && !impl.compilers.raster &&
        !impl.compilers.geometry && metal::DirectLineCandidate(draw)) base[0] = 0;
    const int kind = static_cast<int>(base[0]);
    if (!HasCompiler(impl.compilers, kind, has_geometry_cache)) {
        ++impl.stats.serial_no_compiler;
        return false;
    }
    auto key = impl.KeyFor(base, draw);
    const bool native_only = !kind && impl.compilers.capture_direct && !impl.compilers.raster;
    if (native_only) {
        if (ordinary_only) return false;
        key.push_back(metal::DirectPassDemand(draw));
    }
    // Masked register words are 32-bit (or UINT64_MAX for an invalid
    // register). Do not join a Direct request already in flight.
    constexpr auto ordinary_tag = 1ull << 32;
    if (ordinary_only) key.push_back(ordinary_tag);
    if (const auto it = impl.failures.find(key); !ordinary_only && it != impl.failures.end() &&
        (!it->second || *it->second == Impl::InputHash(draw))) {
        // Strict Direct has no serial fallback. Probe only the exact failed
        // image header, on demand, no more than once per half queue window.
        // Valid changes still require a fresh reader and the normal guards.
        bool changed = false;
        if (native_only) {
            const auto failed = impl.attempts.find(key);
            if (failed != impl.attempts.end() && failed->second.tries < Impl::kMaxAttempts &&
                failed->second.image_failure.root != 0xff) {
                auto& retry = failed->second;
                const auto now = impl.read_clock();
                if (now >= retry.failure_backoff) {
                    retry.failure_backoff = now + Impl::kMaxQueueAge / 2;
                    const auto& ps = draw.state.Program(MetalGuestGraphicsStage::Ps);
                    const auto count = (ps.Resources2() >> 1) & 31u;
                    changed = count <= ps.UserData().size() && retry.image_failure.Changed(
                        impl.compilers.memory->map,ps.UserData().first(count));
                }
            }
        }
        if (!changed) {
            ++impl.stats.serial_failed;
            return false;
        }
        impl.failures.erase(it);
    }
    auto existing = impl.pending.find(key);
    const auto existing_family = existing == impl.pending.end()
        ? impl.pending_per_base.find(base) : impl.pending_per_base.end();
    if (existing_family != impl.pending_per_base.end() && !kind && impl.compilers.capture_direct) {
        // After a rejected Direct link, both routes build ordinary programs.
        // Share only pending work and keep failure and retry policies separate.
        auto alternate = key;
        if (ordinary_only) alternate.pop_back();
        const auto route = impl.attempts.find(alternate);
        if (route != impl.attempts.end() && route->second.skip_direct) {
            if (!ordinary_only) alternate.push_back(ordinary_tag);
            existing = impl.pending.find(alternate);
        }
    }
    if (existing != impl.pending.end()) {
        impl.RequestAgain(existing->second, draw);
        ++impl.stats.pending_misses;
        ++impl.stats.skipped_draws;
        return true;
    }
    // During discovery allow one additional material, even if a rotating
    // descriptor ring supplies many different pointers for the same object.
    const bool early = !impl.warming_first.empty() && impl.warming_first.contains(base);
    if (existing_family != impl.pending_per_base.end() &&
        existing_family->second.pending >= (early ? 2 : Impl::kMaxConcurrentPerBase)) {
        // Already building up to kMaxConcurrentPerBase specializations of this shader in parallel;
        // skip this draw for now and let those finish (many draws share one material layout).
        existing_family->second.blocked.Record(impl.read_clock());
        ++impl.stats.base_limit_misses;
        ++impl.stats.skipped_draws;
        return true;
    }
    if (impl.attempts.size() >= 8192) impl.attempts.clear();
    auto& attempts = impl.attempts[key];
    if (ordinary_only) {
        const auto now = impl.read_clock();
        // Back off after an ordinary failure. A new request reads fresh
        // descriptors, including memory changed behind unchanged SGPRs.
        if (impl.failures.erase(key) || attempts.tries >= Impl::kMaxAttempts) {
            attempts.tries = 0;
            attempts.failure_backoff = now + Impl::kDemandWindow;
        }
        // Pressure-only retries use the live warm-slot check below.
        if (now < attempts.failure_backoff) {
            ++impl.stats.skipped_draws;
            return true;
        }
    }
    if (attempts.tries >= Impl::kMaxAttempts) {
        // Built programs for this key keep not matching (memory-dependent specialization).
        if (impl.failures.size() >= 8192) impl.failures.clear();
        impl.failures.insert_or_assign(key, std::nullopt);
        ++impl.stats.serial_attempts;
        return false;
    }
    std::optional<std::pair<MissKey, Impl::SpecKey>> evicted;
    bool wake_burst = false;
    {
        std::lock_guard lock(impl.mutex);
        const auto now = impl.read_clock();
        const auto queued = impl.queue.size() + impl.WarmSlots();
        const auto draws = attempts.DemandAt(now);
        // A full warm queue can block every new reader. Leave a few slots
        // within the same limit for shaders needed by several live draws.
        const auto reserve = impl.warm_queue.size() >= 24 ? Impl::kReaderReserve : Impl::kDemandReserve;
        const auto limit = draws >= Impl::kRepeatedDraws ? Impl::kMaxQueued : Impl::kMaxQueued - reserve;
        const bool cooling = now < attempts.retry_after &&
                             impl.WarmSlots() >= Impl::kWarmLimit;
        unsigned family_weight = 0;
        if (impl.admit_busy_families && !kind && !cooling && queued >= limit &&
            queued < Impl::kMaxQueued - Impl::kDemandReserve && !early) {
            if (impl.blocked_families.size() >= 2048) impl.blocked_families.clear();
            auto& traffic = impl.blocked_families[base];
            const auto misses = traffic.DemandAt(now);
            if (misses >= 2 * Impl::kRepeatedDraws && now >= traffic.retry_after) {
                const auto pending = impl.pending_per_base.find(base);
                if (pending == impl.pending_per_base.end() || pending->second.pending < 2) {
                    // Give one new variant a reader slot per 30 ms, keeping
                    // the last four slots reserved for exact repeat requests.
                    traffic.retry_after = now + Impl::kMaxQueueAge / 2;
                    traffic.waiting = 0;
                    family_weight = std::min(misses, 128u);
                    ++impl.stats.family_admitted;
                }
            }
        }
        if ((queued >= limit && !family_weight) || cooling) {
            // Keep fresh jobs eligible for compilation. Otherwise a single large
            // draw list can evict the entire queue repeatedly between worker pops.
            if (cooling || impl.queue.empty() || now - impl.queue.front().enqueued_at <= Impl::kMaxQueueAge) {
                if (const auto family = impl.pending_per_base.find(base); family != impl.pending_per_base.end()) {
                    family->second.blocked.Record(now);
                }
                impl.stats.repeated_full += draws >= Impl::kRepeatedDraws;
                ++impl.stats.queue_limit_misses;
                ++impl.stats.skipped_draws;
                return true;
            }
            evicted.emplace(impl.queue.front().base, std::move(impl.queue.front().key));
            impl.queue.pop_front();
        }
        if (!impl.outstanding && impl.set_busy) impl.set_busy(true);
        if (!impl.reading) {
            impl.reading = true;
            if (impl.set_reading) impl.set_reading(true);
        }
        auto& demand = impl.pending.try_emplace(key, now).first->second;
        if (native_only && impl.refresh_queued_direct)
            demand.refresh_at = now + std::chrono::milliseconds(5);
        auto& family = impl.pending_per_base[base];
        ++family.pending;
        if (family_weight) family.blocked.Record(now, family_weight);
        demand.blocked = &family.blocked;
        demand.direct.Record(now, draws);
        demand.draws = draws;
        demand.trace = metal::PipelineDemandTrace::Create(draws);
        attempts.waiting = 0;
        impl.queue.push_back({base, std::move(key), kind, now, draw, &demand, ordinary_only || attempts.skip_direct});
        wake_burst = impl.use_burst && impl.queue.size() >= Impl::kBurstThreshold;
    }
    if (evicted) {
        impl.pending.erase(evicted->second);
        if (const auto pit = impl.pending_per_base.find(evicted->first); pit != impl.pending_per_base.end()) {
            if (--pit->second.pending == 0) impl.pending_per_base.erase(pit);
        }
        if (const auto ait = impl.attempts.find(evicted->second); ait != impl.attempts.end() && ait->second.tries > 0) {
            --ait->second.tries;
        }
        --impl.outstanding;
    }
    impl.stats.repeat_requests += attempts.tries != 0;
    impl.stats.early_variants += early;
    ++attempts.tries;
    impl.wake.notify_one();
    if (wake_burst) impl.burst_wake.notify_one();
    ++impl.outstanding;
    ++impl.stats.enqueued;
    ++impl.stats.skipped_draws;
    return true;
}

bool MetalAsyncProgramCompiler::Busy() const {
    return impl_->outstanding != 0;
}

std::uint64_t MetalAsyncProgramCompiler::SkippedDraws() const {
    return impl_->stats.skipped_draws;
}

MetalAsyncProgramCompiler::Stats MetalAsyncProgramCompiler::TakeStats() {
    impl_->stats.pending = impl_->outstanding;
    if (impl_->retain_overflow) {
        std::lock_guard lock(impl_->mutex);
        impl_->stats.retained_pending = impl_->retained_pending;
        impl_->stats.retained_bytes = impl_->retained_bytes;
    }
    return std::exchange(impl_->stats, Stats{});
}

MetalProgramBucketStats TakeMetalProgramBucketStats() {
    MetalProgramBucketStats out;
    out.raster_new_code = g_raster_bucket_stats.new_code.exchange(0);
    out.raster_respecialized = g_raster_bucket_stats.respecialized.exchange(0);
    out.raster_max_bucket = g_raster_bucket_stats.max_bucket.load();
    out.tess_new_code = g_tess_bucket_stats.new_code.exchange(0);
    out.tess_respecialized = g_tess_bucket_stats.respecialized.exchange(0);
    out.tess_max_bucket = g_tess_bucket_stats.max_bucket.load();
    return out;
}

void MetalDepthStrideTable::Record(const MetalGuestDepthSurface& surface, std::uint64_t stride) {
    if (!surface.address) return;
    const auto found = std::ranges::find(entries, surface, &Entry::surface);
    if (found == entries.end()) {
        entries.push_back({surface, stride});
    } else if (found->stride != stride) {
        found->stride = 0;
    }
}

std::uint64_t MetalDepthStrideTable::Lookup(const MetalGuestSampledDepth& sample) const {
    const auto found = std::ranges::find(entries, sample.surface, &Entry::surface);
    if (found == entries.end() || !sample.slices.Valid()) return 0;
    const auto& surface = sample.surface;
    const auto min_bytes = std::uint64_t{surface.width} * surface.height *
        (surface.format == MetalGuestTextureFormat::Depth32 ? 4u : 2u);
    if (found->stride < min_bytes || found->stride > (UINT64_MAX - surface.address) / sample.slices.End()) {
        return 0;
    }
    return found->stride;
}

std::optional<std::vector<MetalGraphicsBatch>> SelectMetalGraphicsBatches(
    const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> draws,
    std::span<const MetalVerifiedRasterPrograms> raster,
    std::span<const MetalVerifiedTessellationPrograms> tessellation, std::string& error,
    std::span<const MetalVerifiedGeometryPrograms> geometry, const MetalDepthStrideTable& depth_strides) {
    return SelectBatches(memory, draws, raster, tessellation, error, geometry, depth_strides);
}

std::optional<std::size_t> FindOrdinaryMetalRaster(
    const MetalShaderInputMemory& memory, const MetalGuestDraw& draw,
    std::span<const MetalVerifiedRasterPrograms> raster, MetalGraphicsProgramIndex& index,
    std::uint64_t validation_epoch) {
    std::string ignored;
    const auto hit = SelectBatches(memory, {&draw, 1}, raster, {}, ignored, {}, {}, std::nullopt,
                                   &index, validation_epoch, nullptr, true);
    if (!hit || hit->size() != 1 || hit->front().kind != MetalGraphicsProgramKind::Raster ||
        hit->front().shader_set >= raster.size() || raster[hit->front().shader_set].direct) return std::nullopt;
    return hit->front().shader_set;
}

std::optional<std::vector<MetalGraphicsBatch>> ResolveMetalGraphicsBatches(
    const MetalShaderInputMemory& memory, std::span<const MetalGuestDraw> draws,
    std::vector<MetalVerifiedRasterPrograms>& raster,
    std::vector<MetalVerifiedTessellationPrograms>& tessellation,
    const MetalGraphicsProgramCompilers& compilers, std::string& error,
    std::vector<MetalVerifiedGeometryPrograms>* geometry,
    MetalGraphicsProgramIndex* index,
    std::uint64_t validation_epoch, const MetalDepthStrideTable& depth_strides) {
    const auto profiles = [&] {
        return geometry ? std::span<const MetalVerifiedGeometryPrograms>{*geometry} :
                          std::span<const MetalVerifiedGeometryPrograms>{};
    };
    if (!compilers) return SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides, std::nullopt, index, validation_epoch);
    if (compilers.async) {
        compilers.async->Merge(raster, tessellation, geometry);
        if (compilers.direct_only) {
            // No synchronous translation, precompiled fallback or ordinary
            // retry is permitted, even for full-screen or initializing draws.
            const std::function<bool(std::size_t)> preview = [&](std::size_t index) {
                if (!compilers.async_can_defer || compilers.async_can_defer(index))
                    return compilers.async->Defer(draws[index], false);
                return true;
            };
            return SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                                 GraphicsProgramCache{raster, tessellation, geometry, compilers}, index,
                                 validation_epoch, &preview);
        }
        if (compilers.async_can_defer && compilers.parallel) {
            std::vector<std::size_t> sync_misses;
            std::vector<std::uint8_t> deferred_draws(draws.size(), 0);
            const std::function<bool(std::size_t)> route_miss = [&](std::size_t draw_index) {
                if (compilers.async_can_defer(draw_index) &&
                    compilers.async->Defer(draws[draw_index], geometry != nullptr)) {
                    deferred_draws[draw_index] = 1;
                    return true;
                }
                sync_misses.push_back(draw_index);
                return true;
            };
            auto collected = SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                                           GraphicsProgramCache{raster, tessellation, geometry, compilers}, index,
                                           validation_epoch, &route_miss);
            if (!collected || sync_misses.empty()) return collected;
            CompileMissesConcurrently(draws, sync_misses, raster, tessellation, geometry, compilers.parallel);
            const std::function<bool(std::size_t)> defer_marked = [&](std::size_t draw_index) {
                return deferred_draws[draw_index] != 0;
            };
            return SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                                 GraphicsProgramCache{raster, tessellation, geometry, compilers}, index,
                                 validation_epoch, &defer_marked);
        }
        const std::function<bool(std::size_t)> defer = [&](std::size_t draw_index) {
            if (compilers.async_can_defer && !compilers.async_can_defer(draw_index)) return false;
            return compilers.async->Defer(draws[draw_index], geometry != nullptr);
        };
        return SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                             GraphicsProgramCache{raster, tessellation, geometry, compilers}, index,
                             validation_epoch, &defer);
    }
    if (compilers.parallel) {
        std::vector<std::size_t> misses;
        const std::function<bool(std::size_t)> collect = [&](std::size_t draw_index) {
            misses.push_back(draw_index);
            return true;
        };
        auto collected = SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                                       GraphicsProgramCache{raster, tessellation, geometry, compilers}, index,
                                       validation_epoch, &collect);
        if (!collected || misses.empty()) return collected;
        CompileMissesConcurrently(draws, misses, raster, tessellation, geometry, compilers.parallel);
    }
    return SelectBatches(memory, draws, raster, tessellation, error, profiles(), depth_strides,
                         GraphicsProgramCache{raster, tessellation, geometry, compilers}, index, validation_epoch);
}

} // namespace armgt
