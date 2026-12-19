#pragma once

#include "armgt/direct/bind.hpp"
#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_shader.hpp"
#include "armgt/metal_tessellation_shader.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace armgt::metal {

// Private hull output is written and consumed by successive GPU encoders,
// not copied from the guest. Keep factors disjoint from the widest validated
// four-row patch layout, with Metal's conservative buffer offset alignment.
struct DirectQuadWorkspace {
    static constexpr std::size_t kMaxPatches = 4096;
    static constexpr std::size_t kMaxStride = 4 * 224;
    static constexpr std::size_t kFactorStride = 6 * sizeof(std::uint16_t);
    static constexpr std::size_t kFactorOffset = kMaxPatches * kMaxStride;
    static constexpr std::size_t kCapacity = kFactorOffset + kMaxPatches * kFactorStride;
    static_assert(kFactorOffset % 256 == 0 && kCapacity <= (4u << 20));

    static constexpr bool Fits(std::size_t patches, std::size_t stride) {
        return patches && patches <= kMaxPatches && stride && stride <= kMaxStride &&
               stride % 16 == 0;
    }
};

struct DirectBufferBudget {
    std::size_t bytes = 8u << 20;
    std::size_t copies = 4096;
    // Direct-only previews have no secondary renderer when early offscreen
    // work uses up the entire upload budget. Limit that work to 7/8 of the
    // existing budget. Screen copies are still charged against the total.
    std::size_t offscreen_bytes = 7u << 20;
    std::size_t offscreen_copies = 3584;
    bool offscreen{};
    std::size_t auxiliary_bytes{}, auxiliary_copies{};
    bool auxiliary{}, scene_limits{}, resolve{};
    // UI masks are display work, but bound their share of the existing
    // 2 MiB / 4096-copy display allowance independently of scanout.
    std::size_t mask_bytes = 64u << 10, mask_copies = 128;
    bool ui_mask{};
    // Leave 32 MiB of the 46 MiB offscreen pool for non-patch draws.
    // A dense car can otherwise consume it before any road draws arrive.
    std::size_t patch_bytes = 14u << 20;

    // Dense 3D frames can spend the entire SmallReads offscreen quota on
    // shadow and reflection passes before the full-size scene even starts.
    // Bound those passes separately, keeping 22 MiB for the scene and the
    // existing 2 MiB / 4096-copy scanout reserve. No upfront allocation.
    static constexpr DirectBufferBudget SceneReads() {
        return {48u << 20, 32768, 46u << 20, 28672, false, 24u << 20, 22528, false, true};
    }
    void SelectTarget(bool is_offscreen, bool full_size, bool scene_resolve = false,
                      bool auxiliary_resolve = false, bool mask = false) {
        ui_mask = scene_limits && is_offscreen && !full_size && mask;
        offscreen = is_offscreen;
        auxiliary = offscreen && !full_size && scene_limits;
        resolve = offscreen && scene_limits && (full_size ? scene_resolve : auxiliary_resolve);
    }

    bool FitsOffscreen(std::size_t n) const {
        if (n > offscreen_bytes || !offscreen_copies) return false;
        // A full scene can leave too few bytes to resolve any of it. Hold
        // a small slice of its scene quota for fullscreen strips.
        // This does not borrow from the scanout budget or increase totals.
        // Small intermediate HDR targets feed the same resolve. They may
        // borrow at most half its reserve, never the display allocation.
        if (!scene_limits || (resolve && !auxiliary)) return true;
        const std::size_t reserved = resolve ? 64 : 128;
        return offscreen_bytes - n >= (reserved << 10) && offscreen_copies > reserved;
    }

    bool FitsRegularTarget(std::size_t n) const {
        return !offscreen || (FitsOffscreen(n) && (!auxiliary || (n <= auxiliary_bytes && auxiliary_copies)));
    }
    bool FitsTarget(std::size_t n) const {
        return FitsRegularTarget(n) || (ui_mask && n <= mask_bytes && mask_copies);
    }

    // The menu issues hundreds of small descriptor, vertex and PS reads
    // after offscreen rendering. Leave a quarter of both limits available
    // for display draws, keeping the same total bytes charged per frame.
    static constexpr DirectBufferBudget SmallReads() {
        constexpr std::size_t total = 8u << 20, other = 6u << 20;
        return {total, total / 512, other, other / 512};
    }
    static DirectBufferBudget ForFrame(bool direct_only) {
        static const bool small = [] {
            const auto* flag = std::getenv("ARMGT_DIRECT_SMALL_READS");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        static const bool scene = [] {
            const auto* flag = std::getenv("ARMGT_DIRECT_SCENE_READS");
            return flag && std::strcmp(flag, "1") == 0;
        }();
        if (direct_only && small && scene) return SceneReads();
        return direct_only && small ? SmallReads() : DirectBufferBudget{};
    }
    bool Take(std::size_t n) {
        if (n > bytes || !copies || !FitsTarget(n)) return false;
        if (ui_mask && !FitsRegularTarget(n)) {
            mask_bytes -= n;
            --mask_copies;
        } else if (offscreen) {
            if (auxiliary) {
                auxiliary_bytes -= n;
                --auxiliary_copies;
            }
            offscreen_bytes -= n;
            --offscreen_copies;
        }
        bytes -= n;
        --copies;
        return true;
    }
};

// The packed LS/HS packet is constructed in its final shared Metal buffer.
// Charge its allocation up front. Reads filling that packet consume the
// prepaid bytes once; interleaved padding beyond the packet is extra. All
// reads still count against the copy cap, including failed captures.
struct DirectSurfaceBudget {
    DirectBufferBudget& frame;
    std::size_t prepaid{};

    bool Charge(std::size_t n) {
        if (frame.scene_limits && n > frame.patch_bytes) return false;
        if (!frame.Take(n)) return false;
        if (frame.scene_limits) frame.patch_bytes -= n;
        return true;
    }
    bool Allocate(std::size_t n) {
        if (!n || prepaid || !Charge(n)) return false;
        prepaid = n;
        return true;
    }
    bool Read(std::size_t n) {
        const auto covered = std::min(n,prepaid);
        if (!Charge(n-covered)) return false;
        prepaid -= covered;
        return true;
    }
};

// Failure counters are mutually exclusive for one CaptureDirectBuffers call.
// A later failure to bind an approved view is reported separately.
struct DirectPixelTrace {
    std::uint64_t shape{}, binding{}, mapping{}, clipped{}, backing{}, gpu{}, pending{}, read{};
    std::uint64_t shape_reused{};
    std::uint64_t stale{}, budget{}, size{}, root{}, views{}, unavailable{}, depth{};
    // Diagnostic subsets only. Never record guest addresses or register values.
    std::uint64_t bad_buffer{}, null_address{}, overflow{}, address{}, plan{}, open_ended{}, empty{}, aliased{};
    std::uint64_t normalized_raw{}, bounded_open_ended{}, rejected_dynamic{};
    std::uint64_t root_alias_mismatch{}, root_count_overflow{}, root_empty_pair{};
};

struct DirectPixelOptions {
    bool checked_empty{};
    bool root_alias{};
    bool liverpool_raw_buffers{};
    bool bounded_open_ended{};
    bool batch_adjacent_words{};
};

// Probe only rejected shapes. Never print addresses, descriptor contents,
// register values or the live row count. Share one cap across Ready types.
inline void ProbeOpenEnded(const direct::FragmentInfo& info, std::uint32_t index,
                           std::size_t row, const direct::ResolvedResource& value,
                           std::uint32_t limit, DirectPixelOptions options) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_PASS_PROBE");
        return flag && *flag;
    }();
    if (!enabled) return;
    using U = std::uint32_t;
    const auto& b = info.bindings[index];
    const auto& r = b.resource;
    const auto* bound = info.root_bound ? &*info.root_bound : nullptr;
    const auto* root = bound ? &info.bindings[bound->resource].resource : nullptr;
    const bool same = root && r.words[0] == root->words[0] && r.words[1] == root->words[1];
    // The available suffix may change on every draw of the same shape.
    // Report it once, keeping it out of the deduplication key.
    struct Shape {
        U row, resource, minimum, stride, limit;
        U dynamic, index_only, raw, alias, alias_enabled, bounded_enabled, same_root;
        U root_bytes, root_stride, root_width, count_offset, root_resource;
        bool operator==(const Shape&) const = default;
    };
    const Shape shape{
        U(row), index, U(r.min_bytes), value.buffer->stride, limit,
        r.dynamic, b.index_only, b.checked_raw_only, b.root_alias, options.root_alias,
        options.bounded_open_ended, same, U(root ? root->min_bytes : 0), bound ? bound->stride : 0,
        bound ? bound->width : 0, bound ? bound->count_offset : 0, bound ? bound->resource : direct::kNoResource};
    static std::mutex lock;
    static std::array<Shape, 20> seen{};
    static std::size_t count{};
    std::lock_guard guard(lock);
    if (count == seen.size() || std::find(seen.begin(), seen.begin() + count, shape) != seen.begin() + count)
        return;
    seen[count++] = shape;
    std::fprintf(stderr, "[armgt-direct-ps-open] row=%u resource=%u min=%u stride=%u available=%u limit=%u "
                 "dynamic=%u index_only=%u raw=%u alias=%u alias_enabled=%u bounded_enabled=%u "
                 "same_root=%u root_bytes=%u root_stride=%u root_width=%u count_offset=%u root_resource=%u\n",
                 shape.row, shape.resource, shape.minimum, shape.stride, value.byte_length, shape.limit,
                 shape.dynamic, shape.index_only, shape.raw, shape.alias, shape.alias_enabled, shape.bounded_enabled,
                 shape.same_root, shape.root_bytes, shape.root_stride, shape.root_width, shape.count_offset,
                 shape.root_resource);
}

// Keep capacity, not the last draw's contents. A nested capture borrows an
// empty vector while the outer draw keeps exclusive ownership of its storage.
template<class Tag, class T>
std::vector<T>& DirectScratchSlot() {
    static thread_local std::vector<T> storage;
    return storage;
}
template<class Tag, class T>
void TakeDirectScratch(std::vector<T>& values) {
    values.swap(DirectScratchSlot<Tag, T>());
}
template<class Tag, class T>
void ReturnDirectScratch(std::vector<T>& values, std::size_t limit) {
    if (!values.capacity() || values.capacity() > limit) return;
    values.clear();
    auto& storage = DirectScratchSlot<Tag, T>();
    if (values.capacity() > storage.capacity()) values.swap(storage);
}

struct DirectBufferUpload {
    static constexpr std::size_t kPerBinding = 64u << 10;
    static constexpr std::size_t kPerDraw = 128u << 10;
    static constexpr std::size_t kAlignment = 256;
    struct Slice {
        std::size_t offset;
        std::size_t length;
    };
    // Reflected argument order, independent of SGPR and Metal slot order.
    std::vector<Slice> slices;
    std::optional<direct::BindingPlan> images;
    std::vector<std::byte> bytes;
    // Created only if an otherwise oversized read-only V# needs an exact
    // no-copy view. Indexed by the reflected row, not the descriptor slot.
    std::vector<GuestMemoryRange> views;
    std::uint64_t mapping{}, writes{};

    DirectBufferUpload() {
        TakeDirectScratch<DirectBufferUpload>(slices);
        TakeDirectScratch<DirectBufferUpload>(bytes);
        TakeDirectScratch<DirectBufferUpload>(views);
    }
    DirectBufferUpload(DirectBufferUpload&&) = default;
    DirectBufferUpload& operator=(DirectBufferUpload&&) = default;
    ~DirectBufferUpload() {
        ReturnDirectScratch<DirectBufferUpload>(slices, 256);
        ReturnDirectScratch<DirectBufferUpload>(bytes, kPerDraw);
        ReturnDirectScratch<DirectBufferUpload>(views, 256);
    }

    [[nodiscard]] bool Stable(const GuestMemoryMap& map) const noexcept {
        return mapping == map.MappingGeneration() && writes == map.RendererWriteSequence();
    }
};

// One attempted draw. Keep only offsets into the immutable PS upload, never
// guest pointers. Adjacent ranges can share a read only if both the guest
// and destination bytes touch. No padding, holes or UMA views are approved.
struct DirectReadCache {
    void Reset() noexcept {
        count = 0;
        map = nullptr;
    }

    [[nodiscard]] std::optional<std::size_t> Offset(std::uint64_t address, std::size_t length) const {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& r = spans[i];
            if (address < r.address) continue;
            const auto delta = address - r.address;
            if (delta <= r.length && length <= r.length - delta) return r.offset + delta;
        }
        return std::nullopt;
    }

    bool Include(const GuestMemoryMap& backing, std::uint64_t address, std::size_t offset,
                 std::size_t length, bool loaded) {
        if (!length || length > DirectBufferUpload::kPerBinding) return false;
        if (count && !loaded) {
            auto& r = spans[count - 1];
            // Two valid guest buffers can touch at a mapping boundary.
            // In that case keep the original two independently checked reads.
            if (!r.loaded && r.address + r.length == address && r.offset + r.length == offset &&
                length <= DirectBufferUpload::kPerBinding - r.length &&
                backing.HasUniqueBacking({r.address, r.length + length}) &&
                backing.HasUniqueMappedCoverage({r.address, r.length + length})) {
                r.length += length;
                return true;
            }
        }
        if (count == spans.size()) return false;
        spans[count++] = {address, offset, length, loaded};
        return true;
    }

    template<class Copy>
    bool Capture(std::span<std::byte> bytes, const Copy& copy) const {
        for (std::size_t i = 0; i < count; ++i) {
            const auto& r = spans[i];
            if (!r.loaded && !copy(r.address, bytes.subspan(r.offset, r.length))) return false;
        }
        return true;
    }

    void Publish(const MetalShaderInputMemory& memory, const DirectBufferUpload& upload) noexcept {
        map = &memory.map;
        epoch = memory.reuse_epoch;
        storage = upload.bytes.data();
    }

    // The VS checks its own mapping, producer and target hazards first.
    [[nodiscard]] bool Read(const MetalShaderInputMemory& memory, const DirectBufferUpload* upload,
                            std::uint64_t address, std::span<std::byte> out) const {
        if (map != &memory.map || !upload || upload->bytes.data() != storage || !epoch ||
            epoch != memory.reuse_epoch || !memory.reuse_write_sequence ||
            upload->writes != memory.reuse_write_sequence || !upload->Stable(memory.map)) return false;
        const auto start = Offset(address, out.size());
        if (!start || *start > upload->bytes.size() || out.size() > upload->bytes.size() - *start) return false;
        std::memcpy(out.data(), upload->bytes.data() + *start, out.size());
        return true;
    }

private:
    struct Range {
        std::uint64_t address;
        std::size_t offset, length;
        bool loaded;
    };
    std::array<Range, direct::kBufferSlots> spans;
    std::size_t count{};
    const GuestMemoryMap* map{};
    std::uint64_t epoch{};
    const std::byte* storage{};
};

// An inactive image has no reflected texture or sampler. Its guest descriptor
// must still be rechecked on each draw in case it has become live.
inline bool CanDropDirectFragmentInfo(const direct::FragmentInfo& info) {
    return info.images.empty() && std::none_of(info.bindings.begin(), info.bindings.end(),
        [](const auto& b) { return b.metadata_only || b.resource.kind == direct::ResourceKind::Image; });
}

inline bool DirectBufferShape(const direct::FragmentInfo& info,
                              std::span<const MetalTessellationBinding> rows) {
    using Kind = MetalTessellationResourceKind;
    using Resource = direct::ResourceKind;
    using Fragment = MetalDirectFragment;
    const auto omitted = std::count_if(info.bindings.begin(),info.bindings.end(),
                                      [](const auto& b) { return b.metadata_only; });
    if (info.failure != direct::Failure::None || info.approximate || !direct::HasBoundedRoots(info) ||
        (info.raster_depth_only ? (info.outputs != 0 || info.writes_depth) :
            (info.outputs != 1 && info.outputs != 3 && !(info.outputs == 15 && !info.writes_depth) &&
             !(info.outputs == 0 && info.writes_depth))) ||
        info.bindings.size() > direct::kMaxBindingResources ||
        rows.size() != info.bindings.size() - omitted + unsigned(info.uses_parameters) +
                       (info.triplet ? 3u : 0u)) return false;
    bool alias = false;
    for (const auto& b : info.bindings) {
        if (b.root_alias) {
            if (alias || !info.root_bound || info.root_bound->stride != 64 || info.root_bound->width != 64 ||
                !direct::IsInlineRoot(b, info.bindings[info.root_bound->resource].resource)) return false;
            alias = true;
        }
        if (!b.metadata_only) continue;
        if (info.images.empty()) return false;
        if (b.resource.kind == Resource::Image) {
            if (!b.image || !b.image->IsInactive()) return false;
        } else if (b.resource.kind != Resource::Sampler || b.image) return false;
    }
    // A Metal index is local to its namespace. The PS has separate buffer,
    // texture and sampler slots, even for arguments with the same number.
    std::array<bool, direct::kBufferSlots> buffers{};
    std::array<bool, 128> textures{};
    std::array<bool, 16> samplers{};
    std::array<bool, Fragment::kTriangleBinding + 1> descriptors{};
    const auto take = [](auto& used, std::uint32_t i) {
        if (i >= used.size() || used[i]) return false;
        used[i] = true;
        return true;
    };
    for (const auto& row : rows) {
        const auto index = row.descriptor_binding;
        const auto slot = row.metal_index;
        if (row.descriptor_set || row.count != 1 || row.sampler_index || row.shadgt_aux_data ||
            row.writable || row.runtime_array_at_zero || !take(descriptors, index)) return false;
        if (index == Fragment::kParametersBinding) {
            if (!info.uses_parameters || row.kind != Kind::UniformBuffer || slot || !take(buffers, slot))
                return false;
            continue;
        }
        if (index >= Fragment::kIndicesBinding) {
            using namespace direct::triangle;
            const auto expected = index == Fragment::kIndicesBinding ? IndexSlot :
                                  index == Fragment::kVerticesBinding ? VertexSlot : ParamsSlot;
            if (!info.triplet || slot != expected || !take(buffers, slot) ||
                row.kind != (slot == ParamsSlot ? Kind::UniformBuffer : Kind::StorageBuffer)) return false;
            continue;
        }
        if (index >= info.bindings.size()) return false;
        const auto& b = info.bindings[index];
        if (b.metadata_only || b.slot != slot) return false;
        if (b.checked_raw_only && (!info.uses_parameters || b.resource.kind != Resource::Buffer))
            return false;
        if (b.resource.kind == Resource::Image) {
            if (!b.image || info.images.empty() || row.kind != Kind::Texture ||
                !take(textures, slot)) return false;
            continue;
        }
        if (b.resource.kind == Resource::Sampler) {
            if (b.image || info.images.empty() || row.kind != Kind::Sampler ||
                !take(samplers, slot)) return false;
            continue;
        }
        if (!slot || !take(buffers, slot) || row.kind != Kind::StorageBuffer ||
            b.image || b.resource.formatted != b.require_r32_float ||
            (b.resource.kind != Resource::Buffer && b.resource.kind != Resource::RootMemory)) return false;
    }
    return true;
}

// Run immediately before this draw. The caller checks pending GPU producers
// and render-target aliases. Copying private bytes prevents later descriptor
// mutations from changing an earlier draw that has not reached the GPU yet.
// Built from the exact immutable fragment interface and its pipeline's
// reflected rows. No captured guest bytes, ownership, or mapping are reused.
struct DirectPixelShapeProof {
    [[nodiscard]] static DirectPixelShapeProof Build(const direct::FragmentInfo& info,
        std::span<const MetalTessellationBinding> rows) {
        DirectPixelShapeProof proof;
        if (!DirectBufferShape(info, rows)) return proof;
        proof.info_ = &info;
        proof.rows_ = rows;
        for (const auto& binding : info.bindings) {
            const auto& r = binding.resource;
            if (r.kind == direct::ResourceKind::RootMemory && r.words[0].value < proof.root_limits_.size()) {
                auto& n = proof.root_limits_[r.words[0].value];
                n = std::max(n, r.min_bytes);
            }
            for (const auto& word : r.words) {
                if (word.source != direct::WordSource::RootWord || word.root_sgpr >= proof.root_limits_.size())
                    continue;
                auto& n = proof.root_limits_[word.root_sgpr];
                n = std::max(n, (std::uint64_t{word.value} + 1) * 4);
            }
        }
        return proof;
    }

    [[nodiscard]] bool Matches(const direct::FragmentInfo& info,
        std::span<const MetalTessellationBinding> rows) const noexcept {
        return info_ == &info && rows_.data() == rows.data() && rows_.size() == rows.size();
    }

    [[nodiscard]] std::uint64_t RootExtent(std::uint32_t low) const noexcept {
        return low < root_limits_.size() ? root_limits_[low] : 0;
    }

private:
    const direct::FragmentInfo* info_ = nullptr;
    std::span<const MetalTessellationBinding> rows_;
    std::array<std::uint64_t, 16> root_limits_{};
};

template<class Ready, class CheckDepth = std::nullptr_t>
std::optional<DirectBufferUpload> CaptureDirectBuffers(
    const MetalShaderInputMemory& memory, const MetalGuestGraphicsProgram& ps,
    const direct::FragmentInfo& info, std::span<const MetalTessellationBinding> rows,
    DirectBufferBudget& budget, const Ready& ready, std::uint32_t max_view_bytes = 0,
    DirectPixelTrace* trace = nullptr, DirectPixelOptions options = {},
    DirectReadCache* shared = nullptr, const CheckDepth& check_depth = nullptr,
    const DirectPixelShapeProof* shape = nullptr) try {
    if (shared) shared->Reset();
    using Upload = DirectBufferUpload;
    using Stats = DirectPixelTrace;
    using Reason = std::uint64_t Stats::*;
    const auto reject = [&](Reason reason) -> std::optional<Upload> {
        if (trace) ++(trace->*reason);
        return std::nullopt;
    };
    const auto users = (ps.Resources2() >> 1) & 31u;
    const bool known_shape = shape && shape->Matches(info, rows);
    if (users > ps.UserData().size() || rows.empty() || (!known_shape && !DirectBufferShape(info, rows)))
        return reject(&Stats::shape);
    if (trace && known_shape) ++trace->shape_reused;
    Upload upload;
    upload.mapping = memory.map.MappingGeneration();
    upload.writes = memory.map.RendererWriteSequence();
    const auto stable = [&] { return upload.Stable(memory.map); };
    Reason fault = &Stats::binding;
    const bool alias_enabled = options.root_alias && info.root_bound &&
        (!info.root_bound->nonempty_alias || options.bounded_open_ended);
    const auto fail = [&](Reason reason) { fault = reason; return false; };
    const auto safe = [&](GuestMemoryRange range) {
        if (!stable()) return fail(&Stats::stale);
        if (!memory.map.HasUniqueBacking(range)) return fail(&Stats::backing);
        if (memory.map.IsSubresourceGpuWritten(range.address, range.size)) return fail(&Stats::gpu);
        if (!ready(range)) return fail(&Stats::pending);
        return stable() || fail(&Stats::stale);
    };
    // Reserve room for the eventual Metal upload, but charge only reads
    // actually attempted if the immutable root or a later binding fails.
    std::size_t upload_charge = 0;
    const auto copy = [&](std::uint64_t base, std::span<std::byte> out) {
        if (!memory.HasReader()) return fail(&Stats::read);
        if (!safe({base, out.size()})) return false;
        auto remaining = budget;
        if (upload_charge && (!remaining.Take(upload_charge) || !remaining.Take(out.size())))
            return fail(&Stats::budget);
        if (!budget.Take(out.size())) return fail(&Stats::budget);
        if (!memory.Read(base, out)) return fail(&Stats::read);
        return stable() || fail(&Stats::stale);
    };
    const auto align = [](std::size_t length) {
        return (length + Upload::kAlignment - 1) & ~(Upload::kAlignment - 1);
    };
    // When a shader reads the root itself, descriptors embedded in the root
    // must agree with those immutable shader bytes. Prefix only the explicitly
    // declared root slices. Descriptor-only roots still use exact sparse reads.
    struct RootSlice : Upload::Slice { bool copied{}; };
    std::array<RootSlice, 16> roots{};
    const auto buffer_limit = std::max<std::uint32_t>(Upload::kPerBinding, max_view_bytes);
    direct::BindingReader reader;
    reader.batch_adjacent_words = options.batch_adjacent_words;
    auto extent_cb = [&](std::uint32_t index, direct::ResourceKind kind, std::uint32_t low,
                        std::uint64_t base) -> std::optional<std::uint64_t> {
        if (!stable() || base >= (1ull << 40) || index >= info.bindings.size()) return std::nullopt;
        // A root has no byte-count field. Grant only the prefix required
        // by the static access or the proven descriptor words at that root.
        std::uint64_t limit = buffer_limit;
        if (kind == direct::ResourceKind::Buffer && alias_enabled && info.bindings[index].root_alias)
            limit = info.bindings[info.root_bound->resource].resource.min_bytes;
        if (kind == direct::ResourceKind::RootMemory) {
            if (known_shape) {
                limit = shape->RootExtent(low);
            } else {
                limit = 0;
                for (const auto& binding : info.bindings) {
                    const auto& r = binding.resource;
                    if (r.kind == kind && r.words[0].value == low) limit = std::max(limit, r.min_bytes);
                    for (const auto& word : r.words) {
                        if (word.source == direct::WordSource::RootWord && word.root_sgpr == low)
                            limit = std::max(limit, (std::uint64_t{word.value} + 1) * 4);
                    }
                }
            }
            if (!limit || limit > Upload::kPerBinding) return std::nullopt;
            const auto& r = info.bindings[index].resource;
            if (options.batch_adjacent_words && r.kind == kind && r.min_bytes == limit &&
                r.words[0].value == low && low < users && users - low >= 2 && low < roots.size())
                roots[low].length = limit;
        }
        limit = std::min(limit, direct::kBindingAddressLimit - base);
        const auto end = memory.map.MappedAreaEnd(base, base + limit);
        if (end <= base) {
            fault = &Stats::mapping;
            return std::nullopt;
        }
        return end - base;
    };
    auto read_cb = [&](auto, std::uint32_t low, std::uint64_t address,
                      std::span<std::uint32_t> words) -> std::size_t {
        if (low >= roots.size() || !roots[low].length)
            return copy(address, std::as_writable_bytes(words)) ? words.size() : 0u;
        auto& root = roots[low];
        const auto base = std::uint64_t{ps.UserData()[low]} | (std::uint64_t{ps.UserData()[low+1]} << 32);
        const auto delta = address - base;
        if (!stable() || delta > root.length || words.size_bytes() > root.length - delta) return 0;
        if (!root.copied) {
            const auto start = align(upload.bytes.size());
            if (start > Upload::kPerDraw || root.length > Upload::kPerDraw - start) { fail(&Stats::size); return 0; }
            upload.bytes.resize(start + root.length);
            if (!copy(base, std::span(upload.bytes).subspan(start, root.length))) return 0;
            root.offset = start;
            root.copied = true;
        }
        std::memcpy(words.data(), upload.bytes.data() + root.offset + delta, words.size_bytes());
        return words.size();
    };
    reader.extent_ctx = &extent_cb;
    reader.extent_fn = [](void* p, std::uint32_t i, direct::ResourceKind k, std::uint32_t s, std::uint64_t b) {
        return (*static_cast<decltype(&extent_cb)>(p))(i, k, s, b);
    };
    reader.read_ctx = &read_cb;
    reader.read_fn = [](void* p, std::uint32_t i, std::uint32_t s, std::uint64_t a, std::span<std::uint32_t> w) {
        return (*static_cast<decltype(&read_cb)>(p))(i, s, a, w);
    };
    auto plan = direct::ResolveBindings(info.bindings, ps.UserData().first(users), reader,
                                        {Upload::kPerBinding, buffer_limit, options.checked_empty,
                                         options.liverpool_raw_buffers, options.bounded_open_ended});
    if (!plan || plan.resources.size() != info.bindings.size()) {
        if (!stable()) return reject(&Stats::stale);
        if (trace) {
            using Error = direct::BindingError;
            switch (plan.error) {
            case Error::BadBuffer: ++trace->bad_buffer; break;
            case Error::NullBufferAddress: ++trace->null_address; break;
            case Error::Overflow: ++trace->overflow; break;
            case Error::BadAddress: case Error::Misaligned: ++trace->address; break;
            case Error::BadPlan: case Error::BadSlot: case Error::BadRegister: ++trace->plan; break;
            default: break;
            }
        }
        if (plan.error == direct::BindingError::ShortRange) return reject(&Stats::mapping);
        if (plan.error == direct::BindingError::Limit) return reject(&Stats::size);
        return reject(fault);
    }
    if constexpr (!std::is_same_v<CheckDepth, std::nullptr_t>) {
        if (!check_depth(std::as_const(plan))) return reject(&Stats::depth);
        if (!stable()) return reject(&Stats::stale);
    }
    const auto copied_root = [&](std::uint32_t index) -> const Upload::Slice* {
        if (index >= info.bindings.size()) return nullptr;
        const auto& r = info.bindings[index].resource;
        const auto low = r.words[0].value;
        if (r.kind != direct::ResourceKind::RootMemory || low >= roots.size() || !roots[low].copied)
            return nullptr;
        return &roots[low];
    };
    upload.slices.resize(rows.size());
    std::size_t packed = 0;
    std::size_t bounded = 0;
    std::size_t root_row = rows.size(), alias_row = rows.size();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto index = rows[i].descriptor_binding;
        std::size_t length = sizeof(plan.parameters);
        if (index == MetalDirectFragment::kIndicesBinding || index == MetalDirectFragment::kVerticesBinding ||
            rows[i].kind == MetalTessellationResourceKind::Texture ||
            rows[i].kind == MetalTessellationResourceKind::Sampler) continue;
        if (index == MetalDirectFragment::kTriangleBinding) {
            length = sizeof(direct::triangle::Params);
        } else if (index != MetalDirectFragment::kParametersBinding) {
            const auto& value = plan.resources[index];
            if (info.root_bound && index == info.root_bound->resource) root_row = i;
            if (alias_enabled && info.bindings[index].root_alias) {
                const auto& root = plan.resources[info.root_bound->resource];
                if (!value.buffer || value.buffer->stride || value.buffer->num_records != ~0u ||
                    value.dummy || value.address != root.address || value.byte_length != root.byte_length ||
                    value.slot != rows[i].metal_index) {
                    if (trace) ++trace->root_alias_mismatch;
                    return reject(&Stats::root);
                }
                alias_row = i;
                if (info.root_bound->nonempty_alias) ++bounded;
                continue;
            }
            // Never silently truncate a guest buffer to a mapping hole or budget.
            if (value.bounded_open_ended) {
                ++bounded;
            } else if (value.buffer && value.byte_length != value.buffer->byte_length) {
                if (trace && value.buffer->num_records == ~0u) {
                    ++trace->open_ended;
                    if (value.provenance.dynamic) ++trace->rejected_dynamic;
                    ProbeOpenEnded(info, index, i, value, buffer_limit, options);
                }
                return reject(value.buffer->byte_length > buffer_limit ? &Stats::size : &Stats::clipped);
            }
            if (trace && options.checked_empty && value.dummy && info.bindings[index].checked_raw_only)
                ++trace->empty;
            length = value.dummy ? sizeof(std::uint32_t) : value.byte_length;
            if (!length || value.slot != rows[i].metal_index) return reject(&Stats::shape);
        }
        upload.slices[i].length = length;
        if (length <= Upload::kPerBinding) packed += align(length);
    }
    // Large, read-only tables are often shared by hundreds of scene
    // draws. Copying one per draw can exhaust the offscreen budget before
    // other meshes arrive. Use the existing pinned UMA path for complete
    // tables of at least 4 KiB. Root/count proofs, small reads, parameters, null
    // buffers and triangle constants still use private snapshots.
    const bool scene_tables = budget.scene_limits && budget.offscreen && !budget.auxiliary && !budget.resolve;
    std::size_t total = upload.bytes.size();
    if (shared) {
        for (std::size_t i = 0; i < info.bindings.size(); ++i) {
            if (const auto* root = copied_root(i)) {
                if (!shared->Include(memory.map, plan.resources[i].address, root->offset, root->length, true))
                    return reject(&Stats::shape);
            }
        }
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& slice = upload.slices[i];
        if (!slice.length) continue;
        const auto index = rows[i].descriptor_binding;
        if (const auto* root = copied_root(index)) {
            if (root->length != slice.length) return reject(&Stats::root);
            slice.offset = root->offset;
            continue;
        }
        const bool private_read = shared && index < plan.resources.size() && !plan.resources[index].dummy;
        if (private_read && slice.length <= Upload::kPerBinding) {
            const auto offset = shared->Offset(plan.resources[index].address, slice.length);
            if (offset && *offset % Upload::kAlignment == 0) {
                slice.offset = *offset;
                continue;
            }
        }
        if (max_view_bytes && index < plan.resources.size()) {
            const auto& x = plan.resources[index];
            const bool large_table = scene_tables && slice.length >= (4u << 10) && !(x.address & 3u) &&
                                     x.buffer && !x.bounded_open_ended && x.byte_length == x.buffer->byte_length &&
                                     (!info.root_bound || index != info.root_bound->resource);
            if ((large_table || slice.length > Upload::kPerBinding || packed > Upload::kPerDraw) &&
                x.buffer && !x.dummy && slice.length <= max_view_bytes) {
                const GuestMemoryRange range{x.address, x.byte_length};
                if (!safe(range)) return reject(fault);
                if (upload.views.empty()) upload.views.resize(rows.size());
                upload.views[i] = range;
                slice = {};
                continue;
            }
        }
        if (slice.length > Upload::kPerBinding) return reject(&Stats::size);
        slice.offset = align(total);
        total = slice.offset + slice.length;
        if (total > Upload::kPerDraw) return reject(&Stats::size);
        if (private_read && !shared->Include(memory.map, plan.resources[index].address, slice.offset,
                                             slice.length, false))
            return reject(&Stats::shape);
    }
    // Charge only actual copies. UMA keeps the normal command-buffer read
    // tracking, lifetime pinning and window cache limits in the renderer.
    upload_charge = align(total);
    auto remaining = budget;
    if (upload_charge && !remaining.Take(upload_charge)) return reject(&Stats::budget);
    upload.bytes.resize(total);
    if (shared && !shared->Capture(upload.bytes, copy)) return reject(fault);
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto index = rows[i].descriptor_binding;
        const auto [offset, length] = upload.slices[i];
        if (!length || index == MetalDirectFragment::kTriangleBinding) continue;
        auto out = std::span(upload.bytes).subspan(offset, length);
        if (index == MetalDirectFragment::kParametersBinding) {
            std::memcpy(out.data(), &plan.parameters, length);
        } else {
            const auto& value = plan.resources[index];
            if (!shared && !value.dummy && !copied_root(index) && !copy(value.address, out)) return reject(fault);
            if (info.root_bound && index == info.root_bound->resource) {
                // Validate the immutable bytes that will actually reach Metal.
                // Never widen the authorized root prefix to satisfy an index.
                const auto& bound = *info.root_bound;
                if (value.dummy || length != info.bindings[index].resource.min_bytes ||
                    !bound.Fits(0, length)) return reject(&Stats::root);
                std::uint32_t count{};
                std::memcpy(&count, out.data() + bound.count_offset, sizeof(count));
                if (!bound.Fits(count, length)) {
                    if (trace) ++trace->root_count_overflow;
                    return reject(&Stats::root);
                }
                if (bound.nonempty_alias && !count && !bound.empty_pair_safe) {
                    if (trace) ++trace->root_empty_pair;
                    return reject(&Stats::root);
                }
            }
        }
    }
    if (!stable()) return reject(&Stats::stale);
    if (alias_row != rows.size()) {
        // Both Metal arguments must see the same immutable root bytes,
        // including the exact count just checked above. No second read.
        if (root_row == rows.size() || !upload.slices[root_row].length) return reject(&Stats::root);
        upload.slices[alias_row] = upload.slices[root_row];
        if (trace) ++trace->aliased;
    }
    if (trace) {
        trace->normalized_raw += plan.normalized_raw;
        trace->bounded_open_ended += bounded;
    }
    if (!info.images.empty()) upload.images = std::move(plan);
    if (upload_charge && !budget.Take(upload_charge)) return reject(&Stats::budget);
    if (shared) shared->Publish(memory, upload);
    return upload;
} catch (...) {
    if (trace) ++trace->binding;
    return std::nullopt;
}

} // namespace armgt::metal
