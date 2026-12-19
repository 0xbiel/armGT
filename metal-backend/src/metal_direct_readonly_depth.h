#pragma once

#include <armgt/guest_memory_map.hpp>
#include <armgt/metal_color_surface.hpp>
#include <armgt/metal_guest_depth.hpp>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace armgt::metal {

// A transient comparison map is often initialized by a D32 compute fill,
// then written by raster in the same command buffer. Record only complete
// GPU initializations, not inferred contents of an unfinished CPU snapshot.
struct DirectShadowInit {
    static constexpr std::uint64_t stride = 256 * 256 * 4;
    static constexpr unsigned layers = kMetalDirectShadowLayers;
    std::uint64_t command{};
    std::bitset<layers> initialized;

    static bool Matches(const MetalGuestDepthSurface& s, std::uint64_t bytes) {
        return s.format == MetalGuestTextureFormat::Depth32 && !s.tile_mode && s.sample_count == 1 &&
               s.width == 256 && s.height == 256 && bytes == stride;
    }
    void Set(MetalDepthSlices slices, bool value, std::uint64_t writer = 0) {
        if (!slices.Valid()) return;
        // Never combine partial proofs from different command buffers.
        if (value && command != writer) {
            initialized.reset();
            command = writer;
        }
        for (auto i = slices.first; i < slices.End() && i < layers; ++i) initialized.set(i, value);
    }
    bool Covers(const MetalGuestDepthSurface& s, std::uint64_t bytes, GuestMemoryRange r,
                const MetalDepthContents& valid, std::uint64_t writer) const {
        if (!writer || command != writer || !Matches(s, bytes) || r.address < s.address || (r.address-s.address) % stride ||
            !r.size || r.size % stride || r.size > layers*stride || r.address-s.address > layers*stride-r.size)
            return false;
        const MetalDepthSlices slices{unsigned((r.address-s.address)/stride),unsigned(r.size/stride)};
        for (auto i = slices.first; i < slices.End(); ++i)
            if (!initialized.test(i)) return false;
        return valid.Has(slices);
    }
};

// Only after PreserveSparseDepthNeighbors: a partial remap invalidates the
// whole sparse slice, not just the changed page. Do not retain its old
// ownership mask once all unchanged GPU bytes have been published.
inline bool DirectRetireSparseDepth(const GuestMemoryMap& map, const MetalGuestDepthSurface& surface,
                                    std::uint64_t stride, std::uint64_t bytes, GuestMemoryRange changed) {
    if (!surface.IsSparseDepth16() || !stride || bytes != stride || !changed.size ||
        !surface.address || bytes > UINT64_MAX - surface.address ||
        (surface.address < changed.address ? changed.address - surface.address >= bytes
                                           : surface.address - changed.address >= changed.size)) return false;
    return !map.IsSubresourceGpuWritten(surface.address, bytes);
}

// A four-layer D32 shadow restore may mix completed CPU metadata with
// proven UMA fills. Callers must rebuild the proof after every hazard scan;
// an in-flight slice must never be sampled from guest memory.
struct DirectHtileFills {
    static constexpr unsigned layers = 4;
    static constexpr std::size_t bytes = 1024 * 1024 / 16;
    std::array<std::optional<std::uint32_t>, layers> pending{};

    bool Verify(const GuestMemoryMap& map, std::uint64_t base, std::uint32_t expected,
                const MetalDepthContents& restore, const auto& safe) const {
        std::vector<std::uint32_t> words;
        for (unsigned i = 0; i < layers; ++i) {
            if (!restore.HasSlice(i)) continue;
            const GuestMemoryRange range{base + i * bytes, bytes};
            if (!safe(range) || !map.HasUniqueBacking(range) ||
                map.IsSubresourceGpuWritten(range.address, bytes)) return false;
            if (pending[i]) {
                if (*pending[i] != expected) return false;
                continue;
            }
            words.resize(bytes / sizeof(std::uint32_t));
            bool gpu = false;
            if (!map.ReadSubresource(range.address, words.data(), bytes, &gpu) || gpu ||
                !std::ranges::all_of(words, [&](auto w) { return w == expected; })) return false;
        }
        return true;
    }
};

// Type-9 DA reads use the same D2 texture and discard the extra coordinate.
// Only the exact read-only depth target may overlap. The shader receives
// an independent color copy, never the active attachment.
inline const MetalGuestDepthPass* DirectReadOnlyDepthTarget(
        const MetalGuestDepthPass& db, std::span<const std::optional<MetalColorSurface>> colors) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_READONLY_DEPTH");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || !db.surface || !db.surface->address || db.write || db.raw_write || db.clear ||
        db.surface->format != MetalGuestTextureFormat::Depth32 || db.surface->tile_mode ||
        db.surface->sample_count != 1 || db.slices != MetalDepthSlices{0, 1} ||
        !db.guest_slice_bytes) return nullptr;
    const MetalColorMetadataRange source{db.surface->address, db.guest_slice_bytes};
    for (const auto& color : colors) {
        if (!color) continue;
        const auto bytes = color->GuestBackingBytes();
        if (!bytes || !*bytes || source.Overlaps({color->address, *bytes}) ||
            (color->cmask && source.Overlaps(*color->cmask)) ||
            (color->fmask && source.Overlaps(*color->fmask))) return nullptr;
    }
    if (db.stencil) {
        const auto& s = *db.stencil;
        if (!s.slices.Valid() || s.sample_count != 1 || !s.width || !s.height ||
            source.Overlaps({s.address, std::size_t{s.width} * s.height * s.slices.End()})) return nullptr;
    }
    return &db;
}

} // namespace armgt::metal
