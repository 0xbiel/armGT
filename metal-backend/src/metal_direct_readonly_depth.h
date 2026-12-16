#pragma once

#include <armgt/metal_color_surface.hpp>
#include <armgt/metal_guest_depth.hpp>
#include <cstdlib>
#include <cstring>
#include <span>

namespace armgt::metal {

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
