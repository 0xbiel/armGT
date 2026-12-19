#include <armgt/metal_direct_preflight.hpp>

#include <algorithm>

namespace armgt {
namespace {
using U = std::uint32_t;
using Q = std::uint64_t;
using Check = MetalDirectImagePreflight;
using Req = MetalDirectImageRequirement;
using Owner = MetalDirectOwner;
using Kind = direct::ImageKind;
using Format = MetalGuestTextureFormat;

bool ContainsSparseDepth(const MetalDirectDepthSource& owner, GuestMemoryRange range) {
    // NewSparseR16Texture maps 256 x 128 texels in one 64 KiB guest page.
    constexpr Q page = 65536;
    if (owner.surface.width % 256 || owner.surface.height % 128 ||
        (range.address | range.size) % page || owner.stride != range.size) return false;
    Q next = range.address, end = range.address + range.size;
    for (const auto& r : owner.resident) {
        if (!r.size || (r.address | r.size) % page || r.address != next ||
            r.size > end - next) return false;
        next += r.size;
    }
    return next == end;
}

bool SamePages(std::span<const GuestMemoryRange> a, std::span<const GuestMemoryRange> b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](auto x, auto y) {
        return x.address == y.address && x.size == y.size;
    });
}

bool SameSparsePages(const Check& ctx, const MetalDirectDepthSource& source, GuestMemoryRange range) {
    if (!source.mapping || !source.surface.IsSparseDepth16() ||
        source.surface.width % 256 || source.surface.height % 128 || source.stride != range.size ||
        ctx.memory->RangeMayFileAlias(range.address, range.size) ||
        !source.mapping->Matches(*ctx.memory, range, source.resident)) return false;
    return ctx.hazard_free(Owner::Depth, source.producer, range);
}

bool Resident(const Check& ctx, Owner owner, const void* producer, GuestMemoryRange range) {
    const auto& m = *ctx.memory;
    if (!range.size || range.address >= kLiverpoolGpuAddressLimit ||
        range.size > kLiverpoolGpuAddressLimit - range.address ||
        !m.IsValidMapping(range.address, range.size) ||
        m.RangeMayFileAlias(range.address, range.size) ||
        (owner == Owner::Cpu && m.IsSubresourceGpuWritten(range.address, range.size))) return false;
    // Frame-local GPU writes may still be unpublished. A GPU-owned bit
    // alone proves neither freshness nor a producer covering the whole view.
    return ctx.hazard_free(owner, producer, range);
}

bool CheckDepth(const Check& ctx, const Req& req) {
    if (!ctx.depth || req.native.scalar != direct::ImageScalar::Depth ||
        (req.native.format != Format::Depth16 && req.native.format != Format::Depth32)) return false;
    const auto info = DecodeMetalGuestSampledDepth(req.words, req.native.format, req.backing);
    if (!info || !info->slices.Valid() || info->surface.address != req.address ||
        info->surface.IsSparseDepth16() != req.prt || info->slices.first != req.first_layer ||
        info->slices.count != req.backing_layers || req.native.layers != req.backing_layers ||
        req.native.depth != 1 || req.native.levels != 1 || req.native.samples != 1 ||
        info->FeedbackSliceBytes() != req.guest_bytes) return false;
    if (info->crop) {
        if (req.array || req.prt || req.status || req.native.kind != Kind::D2 ||
            req.native.format != Format::Depth32 || req.backing != MetalGuestTextureType::Texture2D ||
            info->slices != MetalDepthSlices{0,1} || info->crop->width != req.native.width ||
            info->crop->height != req.native.height) return false;
    } else if (info->surface.width != req.native.width || info->surface.height != req.native.height) {
        return false;
    }
    const auto d = ctx.depth(req, *info);
    const Q visible = Q(info->surface.width) * info->surface.height *
                      (req.native.format == Format::Depth16 ? 2 : 4);
    if (!d.producer || !d.view || !d.contents || !d.rewritten ||
        d.cached_crop != info->crop.has_value() || !info->MatchesBacking(d.surface, d.stride) ||
        d.type != info->type || d.slices != info->slices ||
        !d.contents->Has(info->slices) || d.rewritten->Intersects(info->slices) ||
        d.stride < visible || d.bytes > kLiverpoolGpuAddressLimit - req.address ||
        d.stride > d.bytes / info->slices.End()) return false;
    // A depth array stride is sourced from the matching live attachment.
    // For a full first slice, FeedbackSliceBytes may exclude trailing padding.
    const GuestMemoryRange range{req.address + d.stride * info->slices.first,
                                 req.guest_bytes ? req.guest_bytes : d.stride * info->slices.count};
    if (req.sparse_depth_status)
        return SameSparsePages(ctx, d, range) && ctx.matches(req, d.view);
    if (req.prt && !ContainsSparseDepth(d, range)) return false;
    return Resident(ctx, Owner::Depth, d.producer, range) && ctx.matches(req, d.view);
}

bool SameLayout(const Req& req, const MetalGuestTexture& image) {
    if (image.mips.empty() || !image.layers) return false;
    const auto& top = image.mips.front();
    const bool cube = req.native.kind == Kind::Cube || req.native.kind == Kind::CubeArray;
    if (image.format != req.native.format || image.address != req.address ||
        image.type != req.backing || image.guest_first_layer != req.first_layer ||
        image.layers != req.backing_layers || image.min_lod_fixed ||
        IsSparsePrtLayout(image.layout) != req.prt || image.GuestReadBytes() != req.guest_bytes ||
        top.width != req.native.width || top.height != req.native.height || top.depth != req.native.depth ||
        !req.UploadLayers() || req.UploadLayers() != Q(req.native.layers) * (cube ? 6 : 1) ||
        image.swizzle != req.native.swizzle ||
        image.sample_count != req.native.samples || image.mips.size() != req.native.levels ||
        req.native.levels > MetalGuestTextureMipList::kCapacity) return false;
    return true;
}

// The parent can have one or two leading mips unmapped when the T# starts
// at that offset. The decoder retains their byte span but does not expose
// them to the shader. Require every byte of the selected chain; never
// substitute a lower mip or zero-fill a hole in a selected level.
bool CompletePrtTail(const GuestMemoryMap& map, const Req& req, const MetalGuestTexture& image) {
    const U first = (req.words[3] >> 12) & 15u;
    if (!first || first > 2u || image.mips.empty()) return false;
    const Q offset = image.mips.front().guest_offset;
    if (!offset || offset >= req.guest_bytes || map.RangeMayFileAlias(req.address, req.guest_bytes) ||
        map.IsSubresourceGpuWritten(req.address, req.guest_bytes)) return false;
    const GuestMemoryRange selected{req.address + offset, req.guest_bytes - offset};
    return map.IsValidMapping(selected.address, selected.size) && map.HasUniqueMappedCoverage(selected);
}

bool CheckTexture(const Check& ctx, const Req& req) {
    if (!ctx.texture || req.native.scalar == direct::ImageScalar::Depth) return false;
    bool big = false;
    const auto* cached = DecodeMetalGuestTextureCached(req.words, req.native.format, req.backing, &big);
    if (!cached || big || !SameLayout(req, *cached)) return false;
    auto image = *cached; // callbacks can evict a thread-local decode result
    if (req.prt && req.FullColorPrtShape() &&
        !ctx.memory->HasUniqueMappedCoverage({req.address, req.guest_bytes}) &&
        !CompletePrtTail(*ctx.memory, req, image)) return false;
    // The cache entry has only the proven prefix. Retain the original
    // descriptor bounds for every residency, ownership and hazard check.
    const U original_layers = image.layers;
    image.layers = req.UploadLayers();
    const auto source = ctx.texture(req, image);
    const auto levels = (U{1} << req.native.levels) - 1;
    if (!source.producer || !source.view || !source.layout || *source.layout != image ||
        (source.owner != Owner::Cpu && source.owner != Owner::Gpu) ||
        (source.owner == Owner::Cpu && image.sample_count > 1) ||
        (source.complete_mips & levels) != levels) return false;
    // Fast path for multi-mip CPU textures: verify every mip's arithmetic
    // bounds first, then check GuestMemoryMap predicates once on the tight
    // bounding span while still invoking ctx.hazard_free per mip.
    if (source.owner == Owner::Cpu && image.mips.size() > 1) {
        Q lo = UINT64_MAX, hi = 0;
        for (const auto& mip : image.mips) {
            const Q bytes = image.GuestLayerBytes(mip);
            if (!bytes || mip.guest_offset >= req.guest_bytes ||
                bytes > (req.guest_bytes - mip.guest_offset) / original_layers) return false;
            const Q start = image.address + mip.guest_offset;
            const Q end = start + bytes * original_layers;
            if (start < lo) lo = start;
            if (end > hi) hi = end;
        }
        const Q span = hi - lo;
        const auto& m = *ctx.memory;
        if (lo < hi && lo < kLiverpoolGpuAddressLimit && span <= kLiverpoolGpuAddressLimit - lo &&
            m.IsValidMapping(lo, span) && !m.RangeMayFileAlias(lo, span) &&
            !m.IsSubresourceGpuWritten(lo, span)) {
            for (const auto& mip : image.mips) {
                const Q bytes = image.GuestLayerBytes(mip);
                if (!ctx.hazard_free(Owner::Cpu, source.producer,
                                     {image.address + mip.guest_offset, bytes * original_layers})) return false;
            }
            return ctx.matches(req, source.view);
        }
    }
    for (const auto& mip : image.mips) {
        const Q bytes = image.GuestLayerBytes(mip);
        if (!bytes || mip.guest_offset >= req.guest_bytes ||
            bytes > (req.guest_bytes - mip.guest_offset) / original_layers ||
            !Resident(ctx, source.owner, source.producer,
                      {image.address + mip.guest_offset, bytes * original_layers})) return false;
    }
    return ctx.matches(req, source.view);
}

bool CheckOne(const Check& ctx, const Req& req) {
    if (!ctx.matches || !ctx.hazard_free || !IsAddressableMetalGuestTexture(req.address) ||
        req.guest_bytes > kLiverpoolGpuAddressLimit - req.address ||
        ((req.words[1] >> 8) & 0xfffu)) return false;
    if (req.sparse_depth_status) {
        if (!req.prt || !req.comparison || !req.status || !req.lod_warning || req.array ||
            req.native.kind != Kind::D2 || req.native.format != Format::Depth16 ||
            !ctx.sparse_compare || !ctx.sparse_compare(req)) return false;
    } else if (req.lod_warning && (!req.status || (req.words[6] & 0xfffu) ||
               !ctx.no_lod_warning || !ctx.no_lod_warning(req))) return false;
    return req.comparison ? CheckDepth(ctx, req) : CheckTexture(ctx, req);
}

template<class F>
bool Stable(const Check& ctx, F&& check) noexcept {
    if (!ctx.memory || !ctx.epoch) return false;
    try {
        const auto& map = *ctx.memory;
        const auto mapping = map.MappingGeneration(), writes = map.RendererWriteSequence();
        const auto before = ctx.epoch();
        return check() && ctx.epoch() == before && map.RendererWriteSequence() == writes &&
               map.MappingGeneration() == mapping;
    } catch (...) {
        return false;
    }
}
} // namespace

std::optional<MetalGuestSampledDepth> MetalDirectDepthSeed::FullArray(
    std::span<const std::uint32_t, 8> words) {
    constexpr auto type = MetalGuestTextureType::Texture2DArray;
    const auto depth = DecodeMetalGuestSampledDepth(words, Format::Depth32, type);
    if (!depth || depth->crop || depth->surface.tile_mode || depth->surface.width != 256 ||
        depth->surface.height != 256 || depth->slices.first || !depth->slices.count ||
        depth->slices.count > kMaxLayers || depth->slices.count != (words[4] & 8191u) + 1 ||
        (words[3] & 7u) != 4u || depth->surface.address > kLiverpoolGpuAddressLimit - kBytes * depth->slices.count)
        return {};
    // Validate the T# independently as a raw, one-level R32 view. This
    // forbids treating a padded DB array, a subview or an HTILE handle as
    // if it contained a tightly packed array of CPU-authored depth layers.
    const auto raw = DecodeMetalGuestTexture(words, Format::R32Float, type);
    if (!raw || raw->layers != depth->slices.count || raw->guest_first_layer ||
        !AliasesMetalDepthFloatBacking(depth->surface, kBytes, *raw) ||
        raw->GuestLayerBytes(raw->mips.front()) != kBytes) return {};
    return depth;
}

unsigned MetalDirectDepthSeed::MissingMask(
    MetalDepthSlices layers, const MetalDepthContents& available, const MetalDepthContents& protected_layers) {
    if (!layers.Valid() || layers.first || layers.count > kMaxLayers) return 0;
    unsigned mask = 0;
    for (unsigned i = 0; i < layers.count; ++i) {
        if (available.HasSlice(i)) continue;
        if (protected_layers.HasSlice(i)) return 0;
        mask |= 1u << i;
    }
    return mask;
}

std::optional<MetalDirectDepthSeed> MetalDirectDepthSeed::Capture(
    const GuestMemoryMap& map, const MetalGuestDepthSurface& surface, unsigned slice, unsigned layers) {
    if (layers > kMaxLayers || slice >= layers || surface.width != 256 || surface.height != 256 ||
        surface.format != MetalGuestTextureFormat::Depth32 || surface.sample_count != 1 ||
        surface.tile_mode || !surface.address || surface.address % 256 ||
        surface.address > kLiverpoolGpuAddressLimit - layers * kBytes) return {};
    auto layout = DescribeMetalDepthBacking(surface, kBytes, layers);
    if (!layout || layout->mips.size() != 1) return {};
    MetalDirectDepthSeed seed;
    seed.owner_ = &map;
    seed.mapping_ = map.MappingGeneration();
    seed.address_ = surface.address + slice * kBytes;
    seed.slice_ = slice;
    seed.layout_ = std::move(*layout);
    if (!map.HasUniqueBacking({seed.address_, kBytes}) ||
        map.RangeMayFileAlias(seed.address_, kBytes)) return {};
    seed.tiled_.resize(kBytes);
    bool gpu = false;
    if (!map.ReadSubresource(seed.address_, seed.tiled_.data(), kBytes, &gpu) || gpu ||
        map.MappingGeneration() != seed.mapping_) return {};
    if (std::ranges::all_of(seed.tiled_, [](auto b) { return b == std::byte{}; }))
        seed.tiled_.clear();
    return seed;
}

bool MetalDirectDepthSeed::Matches(const GuestMemoryMap& map) const {
    return &map == owner_ && map.MappingGeneration() == mapping_ &&
           map.MatchesCpuSnapshot(address_, tiled_, true, AllZero() ? kBytes : 0) &&
           map.MappingGeneration() == mapping_;
}

bool MetalDirectDepthSeed::Decode(std::span<std::byte> dest) const {
    if (dest.size() != kBytes) return false;
    if (AllZero()) {
        std::ranges::fill(dest, std::byte{});
        return true;
    }
    // The layer participates in the macro-tile bank swizzle.
    return layout_.Detile(layout_.mips.front(), tiled_, dest, slice_);
}

std::shared_ptr<const MetalDirectDepthMapping> MetalDirectDepthMapping::Capture(
    const GuestMemoryMap& map, GuestMemoryRange extent, std::span<const GuestMemoryRange> pages,
    Q original_generation) noexcept {
    try {
        constexpr Q tile = 65536;
        if (!original_generation || original_generation != map.MappingGeneration() ||
            !extent.size || !IsAddressableMetalGuestTexture(extent.address) ||
            (extent.address | extent.size) % tile ||
            extent.size > kLiverpoolGpuAddressLimit - extent.address ||
            !SamePages(pages, map.MappedRanges(extent.address, extent.size))) return {};
        auto result = std::make_shared<MetalDirectDepthMapping>();
        result->owner_ = &map;
        result->extent_ = extent;
        result->pages_.assign(pages.begin(), pages.end());
        result->pieces_.reserve(pages.size());
        for (const auto& r : pages) {
            if (!r.size || (r.address | r.size) % tile) return {};
            if (!map.HasUniqueMappedCoverage(r)) return {};
            // A 64 KiB tile can consist of multiple adjacent 16 KiB host
            // mappings. Preserve their IDs, never a CPU pointer or a path.
            const auto end = r.address + r.size;
            for (Q address = r.address; address < end;) {
                const auto region = map.FindUmaRegion(address, 1);
                if (!region || !region->mapping_id || region->guest_vaddr > address ||
                    address - region->guest_vaddr >= region->size_bytes) return {};
                const auto bytes = std::min(end - address, region->size_bytes - (address - region->guest_vaddr));
                if (!map.HasUmaMapping(region->mapping_id, address, bytes)) return {};
                result->pieces_.push_back({address, bytes, region->mapping_id});
                address += bytes;
            }
        }
        if (map.MappingGeneration() != original_generation) return {};
        result->checked_.store(original_generation, std::memory_order_release);
        return result;
    } catch (...) {
        // Optional metadata must never fail an ordinary depth allocation.
        return {};
    }
}

bool MetalDirectDepthMapping::Matches(const GuestMemoryMap& map, GuestMemoryRange extent,
                                      std::span<const GuestMemoryRange> pages) const {
    if (&map != owner_ || extent.address != extent_.address || extent.size != extent_.size ||
        !SamePages(pages, pages_)) return false;
    const auto generation = map.MappingGeneration();
    if (checked_.load(std::memory_order_acquire) == generation) return true;
    // Detect new mappings inside holes, missing old pages and replacement
    // backing even at the very same guest addresses. No capture or callback
    // holds a map lock over any other map operation.
    if (!SamePages(pages_, map.MappedRanges(extent.address, extent.size))) return false;
    for (const auto& page : pages_) if (!map.HasUniqueMappedCoverage(page)) return false;
    for (const auto& part : pieces_)
        if (!map.HasUmaMapping(part.id, part.address, part.size)) return false;
    if (map.MappingGeneration() != generation) return false;
    checked_.store(generation, std::memory_order_release);
    return true;
}

std::optional<MetalDirectSparseDepthUpload> MetalDirectSparseDepthUpload::Plan(
    const GuestMemoryMap& map, const MetalGuestDepthSurface& surface, std::size_t max_bytes) {
    const auto size = Q{surface.width} * surface.height * 2u;
    if (!surface.IsSparseDepth16() || !DescribeMetalDepthBacking(surface, size, 1) ||
        map.RangeMayFileAlias(surface.address, size) ||
        map.IsSubresourceGpuWritten(surface.address, size)) return std::nullopt;
    MetalDirectSparseDepthUpload out;
    out.surface_ = surface;
    out.extent_ = {surface.address, size};
    const auto generation = map.MappingGeneration();
    out.pages_ = map.MappedRanges(surface.address, size);
    out.mapping_ = MetalDirectDepthMapping::Capture(map, out.extent_, out.pages_, generation);
    if (!out.mapping_) return std::nullopt;
    const auto columns = surface.width / kWidth;
    for (const auto& range : out.pages_) {
        if (range.size > max_bytes - out.Bytes()) return std::nullopt;
        const auto first = (range.address - surface.address) / kTile;
        for (auto page = first; page < first + range.size / kTile; ++page) {
            out.tiles_.push_back({static_cast<U>(page % columns * kWidth),
                                  static_cast<U>(page / columns * kHeight)});
        }
    }
    return out;
}

bool MetalDirectSparseDepthUpload::Matches(const GuestMemoryMap& map, const MetalGuestDepthSurface& s,
                                           std::span<const GuestMemoryRange> pages) const {
    return s == surface_ && mapping_ && mapping_->Matches(map, extent_, pages) &&
           !map.RangeMayFileAlias(extent_.address, extent_.size) &&
           !map.IsSubresourceGpuWritten(extent_.address, extent_.size);
}

bool MetalDirectSparseDepthUpload::CopyTiles(const GuestMemoryMap& map, std::size_t first, std::span<std::byte> dst) const {
    if (dst.size() % kTile || first > tiles_.size() || dst.size() / kTile > tiles_.size() - first ||
        !Matches(map, surface_, pages_)) return false;
    auto page_layout = surface_;
    page_layout.width = kWidth;
    page_layout.height = kHeight;
    const auto layout = DescribeMetalDepthBacking(page_layout, kTile, 1);
    if (!layout) return false;
    const auto columns = surface_.width / kWidth;
    std::array<std::byte, kTile> tiled;
    for (const auto& t : Tiles().subspan(first, dst.size() / kTile)) {
        const auto page = (t.y / kHeight) * columns + t.x / kWidth;
        bool gpu = false;
        if (!map.ReadSubresource(extent_.address + page * kTile, tiled.data(), tiled.size(), &gpu) || gpu ||
            !layout->Detile(layout->mips.front(), tiled, dst.first(kTile))) return false;
        dst = dst.subspan(kTile);
    }
    return Matches(map, surface_, pages_);
}

namespace {
Check::ColorStage CheckCpuRange(const Check& ctx, GuestMemoryRange range) {
    using Stage = Check::ColorStage;
    if (!ctx.memory->IsValidMapping(range.address, range.size)) return Stage::Hole;
    if (!ctx.memory->HasUniqueMappedCoverage(range)) return Stage::Backing;
    if (ctx.memory->IsSubresourceGpuWritten(range.address, range.size)) return Stage::Gpu;
    if (!ctx.hazard_free(Owner::Cpu, ctx.memory, range)) return Stage::Hazard;
    return Stage::Ready;
}
} // namespace

MetalDirectImagePreflight::ColorStage MetalDirectImagePreflight::StageColorPrt(
    const Requirement& req) const noexcept {
    if (!req.FullColorPrtShape()) return ColorStage::Shape;
    if (!memory || !hazard_free) return ColorStage::Hazard;
    auto result = ColorStage::Ready;
    const bool stable = Stable(*this, [&] {
        const GuestMemoryRange all{req.address, req.guest_bytes};
        result = CheckCpuRange(*this, all);
        if (result == ColorStage::Hole && ((req.words[3] >> 12) & 15u)) {
            const auto image = DecodeMetalGuestTexture(req.words, req.native.format, req.backing);
            if (image && CompletePrtTail(*memory, req, *image))
                result = hazard_free(Owner::Cpu, memory, all) ? ColorStage::Ready : ColorStage::Hazard;
        }
        return true;
    });
    return stable ? result : ColorStage::Hazard;
}

MetalDirectImagePreflight::ColorStage MetalDirectImagePreflight::StageColor(
    const Requirement& req) const noexcept {
    if (req.comparison || req.prt || req.status || req.lod_warning || req.sparse_depth_status ||
        req.native.scalar == direct::ImageScalar::Depth || req.native.samples != 1 ||
        !IsAddressableMetalGuestTexture(req.address) || !req.guest_bytes ||
        req.guest_bytes > kLiverpoolGpuAddressLimit - req.address) return ColorStage::Shape;
    if (!memory || !hazard_free) return ColorStage::Hazard;
    auto result = ColorStage::Shape;
    const bool stable = Stable(*this, [&] {
        bool big = false;
        const auto* cached = DecodeMetalGuestTextureCached(req.words, req.native.format, req.backing, &big);
        if (!cached || big || !SameLayout(req, *cached)) return true;
        // Validate every mip's arithmetic bounds and collect the tight bounding
        // span before calling into GuestMemoryMap / hazard_free. If the single
        // bounding span is Ready, every contained mip is guaranteed Ready.
        const auto mip_count = cached->mips.size();
        const auto layers = cached->layers;
        const auto base_addr = cached->address;
        Q lo = UINT64_MAX, hi = 0;
        std::array<GuestMemoryRange, MetalGuestTextureMipList::kCapacity> ranges{};
        for (std::size_t mi = 0; mi < mip_count; ++mi) {
            const auto& mip = cached->mips[mi];
            const Q layer = cached->GuestLayerBytes(mip);
            if (!layer || mip.guest_offset >= req.guest_bytes ||
                layer > (req.guest_bytes - mip.guest_offset) / layers) {
                result = ColorStage::Shape;
                return true;
            }
            const Q start = base_addr + mip.guest_offset;
            const Q len = layer * layers;
            ranges[mi] = {start, len};
            if (start < lo) lo = start;
            if (start + len > hi) hi = start + len;
        }
        if (mip_count > 1 && lo < hi) {
            const GuestMemoryRange span{lo, hi - lo};
            if (memory->IsValidMapping(span.address, span.size) &&
                memory->HasUniqueMappedCoverage(span) &&
                !memory->IsSubresourceGpuWritten(span.address, span.size)) {
                result = ColorStage::Ready;
                for (std::size_t mi = 0; mi < mip_count; ++mi) {
                    if (!hazard_free(Owner::Cpu, memory, ranges[mi])) {
                        result = ColorStage::Hazard;
                        break;
                    }
                }
                return true;
            }
        }
        for (std::size_t mi = 0; mi < mip_count; ++mi) {
            result = CheckCpuRange(*this, ranges[mi]);
            if (result != ColorStage::Ready) break;
        }
        return true;
    });
    return stable ? result : ColorStage::Hazard;
}

bool MetalDirectImagePreflight::operator()(const Requirement& req) const noexcept {
    return Stable(*this, [&] { return CheckOne(*this, req); });
}

bool MetalDirectImagePreflight::Ready(const MetalDirectImagePlan& plan,
                                      const direct::BindingPlan& bound) const noexcept {
    return Stable(*this, [&] {
        if (!plan.Matches(bound, [&](const auto& req) { return CheckOne(*this, req); })) return false;
        for (const auto& req : plan.requirements) {
            if (!req.status && !req.prt && !CheckOne(*this, req)) return false;
        }
        return true;
    });
}
} // namespace armgt
