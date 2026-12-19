#pragma once

#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_direct_images.hpp>
#include <armgt/metal_guest_texture.hpp>

#include <array>
#include <atomic>
#include <bitset>
#include <memory>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace armgt {

enum class MetalDirectOwner { Missing, Cpu, Gpu, Depth };

// Reject a missing comparison source as soon as the draw's descriptor table
// is resolved. A hit only permits further validation. DirectDepthSource still
// proves the complete view, layer contents, ordering and mapping before use.
// Report a resource only for an absent producer, never a malformed plan.
template<class Exists>
[[nodiscard]] bool MayBindDirectDepth(const direct::FragmentInfo& info,
                                     const direct::BindingPlan& plan, const Exists& exists,
                                     std::uint32_t* missing_resource = nullptr) {
    if (missing_resource) *missing_resource = direct::kNoResource;
    std::bitset<direct::kMaxBindingResources> checked;
    for (const auto& use : info.images) {
        if (!use.instruction.comparison) continue;
        const auto index = use.resource;
        if (index >= info.bindings.size() || index >= plan.resources.size() || index >= checked.size())
            return false;
        if (info.bindings[index].metadata_only || checked[index]) continue;
        checked.set(index);
        const auto& image = plan.resources[index];
        if (image.provenance.kind != direct::ResourceKind::Image || image.word_count != 8) return false;
        if (!exists(MetalGuestTextureAddress(image.words[0], image.words[1]))) {
            if (missing_resource) *missing_resource = index;
            return false;
        }
    }
    return true;
}

// For an existing, current lookup only. No creation, substitute views, sparse
// page substitution, dynamic layer selection or implicit first-mip changes.
// A set bit certifies ALL view layers for the corresponding selected mip.
struct MetalDirectTextureSource {
    MetalDirectOwner owner{};
    const MetalGuestTexture* layout{};
    const void* producer{};
    const void* view{};
    std::uint32_t complete_mips{};
};

// A dense shadow map can have any mix of current GPU and guest layers.
// Only missing, unowned layers may be recovered. Preserve the actual slice
// index because the bank swizzle is part of the guest tiling convention.
class MetalDirectDepthSeed {
public:
    static constexpr unsigned kMaxLayers = kMetalDirectShadowLayers;
    // Without a DB producer only the complete, uncompressed texture
    // descriptor can prove the slice stride. Never infer it from a crop.
    [[nodiscard]] static std::optional<MetalGuestSampledDepth> FullArray(
        std::span<const std::uint32_t, 8> words);
    static constexpr std::size_t kBytes = 256 * 256 * sizeof(float);
    [[nodiscard]] static unsigned MissingMask(
        MetalDepthSlices, const MetalDepthContents& available, const MetalDepthContents& protected_layers);
    [[nodiscard]] static std::optional<MetalDirectDepthSeed> Capture(
        const GuestMemoryMap&, const MetalGuestDepthSurface&, unsigned slice, unsigned layers);
    [[nodiscard]] bool Matches(const GuestMemoryMap&) const;
    [[nodiscard]] bool Decode(std::span<std::byte> dest) const;
    [[nodiscard]] bool AllZero() const { return tiled_.empty(); }
    [[nodiscard]] unsigned Slice() const { return slice_; }

private:
    MetalDirectDepthSeed() = default;
    const GuestMemoryMap* owner_{};
    std::uint64_t mapping_{}, address_{};
    unsigned slice_{};
    MetalGuestTexture layout_{};
    std::vector<std::byte> tiled_;
};

// Preserve identity across unrelated mapping changes without accepting a
// same-address page replacement. Captured once when the sparse heap is made.
// Active and retained copies of a depth attachment share this certificate.
class MetalDirectDepthMapping {
public:
    [[nodiscard]] static std::shared_ptr<const MetalDirectDepthMapping> Capture(
        const GuestMemoryMap&, GuestMemoryRange, std::span<const GuestMemoryRange>,
        std::uint64_t original_generation) noexcept;
    [[nodiscard]] bool Matches(const GuestMemoryMap&, GuestMemoryRange,
                               std::span<const GuestMemoryRange>) const;
private:
    struct Piece { std::uint64_t address, size, id; };
    const GuestMemoryMap* owner_{};
    GuestMemoryRange extent_{};
    std::vector<GuestMemoryRange> pages_;
    std::vector<Piece> pieces_;
    mutable std::atomic<std::uint64_t> checked_{0};
};

// A large comparison atlas can have only a handful of mapped tiles. Its
// virtual span is not the number of bytes to stage for a first CPU upload.
class MetalDirectSparseDepthUpload {
public:
    static constexpr std::size_t kWidth = 256, kHeight = 128, kTile = kWidth * kHeight * 2;
    struct Tile { std::uint32_t x, y; };
    static std::optional<MetalDirectSparseDepthUpload> Plan(
        const GuestMemoryMap&, const MetalGuestDepthSurface&, std::size_t max_bytes);
    [[nodiscard]] std::size_t Bytes() const { return tiles_.size() * kTile; }
    [[nodiscard]] std::span<const Tile> Tiles() const { return tiles_; }
    [[nodiscard]] bool CopyTiles(const GuestMemoryMap&, std::size_t first, std::span<std::byte>) const;
    [[nodiscard]] bool Copy(const GuestMemoryMap& m, std::span<std::byte> dst) const {
        return dst.size() == Bytes() && CopyTiles(m, 0, dst);
    }
    [[nodiscard]] bool Matches(const GuestMemoryMap&, const MetalGuestDepthSurface&,
                               std::span<const GuestMemoryRange>) const;
private:
    MetalDirectSparseDepthUpload() = default;
    MetalGuestDepthSurface surface_{};
    GuestMemoryRange extent_{};
    std::shared_ptr<const MetalDirectDepthMapping> mapping_;
    std::vector<GuestMemoryRange> pages_;
    std::vector<Tile> tiles_;
};

// The live sample view must belong to this exact current depth producer.
// resident is the list used at allocation, not a new guest map query.
struct MetalDirectDepthSource {
    MetalGuestDepthSurface surface{};
    std::uint64_t stride{}, bytes{};
    const MetalDepthContents* contents{};
    const MetalDepthContents* rewritten{};
    std::span<const GuestMemoryRange> resident{};
    const void* producer{};
    const void* view{};
    MetalDepthSlices slices{0, 0};
    MetalGuestTextureType type{};
    const MetalDirectDepthMapping* mapping{};
    // True only for the current producer's existing cropped D32 copy. A
    // full padded attachment or a freshly allocated empty view is invalid.
    bool cached_crop{};
};

// The caller owns and pins all references for the duration of the draw.
// Callbacks must be read-only. A missing callback, stale generation or throw
// rejects Direct before any shader or target state can change.
struct MetalDirectImagePreflight {
    using Requirement = MetalDirectImageRequirement;
    // Command/pass, texture cache, pending writes and current ownership.
    // Mapping generation and renderer-write sequence are checked separately.
    using Epoch = std::array<std::uint64_t, 4>;
    const GuestMemoryMap* memory{};
    std::function<Epoch()> epoch;
    std::function<MetalDirectTextureSource(const Requirement&, const MetalGuestTexture&)> texture;
    std::function<MetalDirectDepthSource(const Requirement&, const MetalGuestSampledDepth&)> depth;

    // Reject feedback to any target of the upcoming draw and every other
    // producer, pending transfer, UMA write, unresolved queue or stale owner.
    std::function<bool(MetalDirectOwner, const void* producer, GuestMemoryRange)> hazard_free;
    // Use MatchesMetalDirectImageView with the exact pinned view.
    std::function<bool(const Requirement&, const void* view)> matches;
    // Required for LWE with a constant-zero status.
    std::function<bool(const Requirement&)> no_lod_warning;
    // Opt-in hardware contract for a sparse D16 comparison. True only when
    // resident() reports exactly the guest's missing bilinear taps, including
    // border handling. Direct separately proves the failed data and all
    // higher status bits are unobservable. Leave unset without that evidence.
    std::function<bool(const Requirement&)> sparse_compare;

    enum class ColorStage { Ready, Shape, Hole, Backing, Gpu, Hazard };
    // For upload staging only. No current Metal texture has been proved.
    [[nodiscard]] ColorStage StageColorPrt(const Requirement&) const noexcept;
    // Validate the exact dense mip ranges for the full original descriptor.
    // An unused layer prefix or an alignment gap is never uploaded.
    [[nodiscard]] ColorStage StageColor(const Requirement&) const noexcept;

    // Single-resource form can be passed as std::cref(preflight) to Resolve
    // and Make. Before drawing, use the all-image form to include regular
    // views and revalidate the bound descriptors at a single stable epoch.
    [[nodiscard]] bool operator()(const Requirement&) const noexcept;
    [[nodiscard]] bool Ready(const MetalDirectImagePlan&, const direct::BindingPlan&) const noexcept;
};

} // namespace armgt
