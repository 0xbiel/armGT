#pragma once

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_guest_depth.hpp"
#include "metal_direct_state.h"

#include <cstdlib>
#include <cstring>

namespace armgt::metal {

inline bool DirectEqaaEnabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_EQAA");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on;
}

inline bool DirectEqaaBlendEnabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_EQAA_BLEND");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on;
}

inline bool DirectEqaaDepthEnabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_EQAA_DEPTH");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on && DirectRasterDepthEnabled();
}

// A sample-frequency list writes reversed RGBA8 without blending. Each
// stored fragment receives its own interpolated PARAM0. Do not reuse the
// center-interpolated or source-alpha PSO for this path.
inline bool DirectEqaaSampleProfile(const std::array<std::uint32_t, 4>& regs, std::uint32_t blend) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_EQAA_SAMPLE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    const bool ok_blend = blend == 0x25000504 || (blend == 0x65000504 && DirectEqaaBlendEnabled());
    return enabled && DirectEqaaEnabled() && ok_blend &&
           regs == std::array{0x32c0082u, 0x10u, 0x2c0001u, 0u};
}

// RGBA8 with four coverage samples and two stored fragments. Only the
// validated sample list uses per-fragment interpolation. The other paths
// interpolate at pixel center. No explicit sample ID or coverage reads.
// The native attachment, PSO and resolve use the two stored fragments.
inline bool DirectEqaaState(const MetalGraphicsState& s) {
    const auto& a = s.shaders;
    if (a.ps_input_ena == 1) {
        const auto& vs = s.Program(MetalGuestGraphicsStage::Vs);
        const auto& ps = s.Program(MetalGuestGraphicsStage::Ps);
        const auto& d = s.depth;
        const bool unblended = a.blend_control[0] == 0x25000504 && s.primitive == 4 &&
            d.control == 0x5005e0 && !d.z_info;
        // Course-map car arrows (TriangleList) and start/sector lines (LineList)
        // draw alpha-blended sample-rate overlays against a 2-sample stencil-only
        // backing with depth test disabled (Z_ENABLE=0, STENCIL_ENABLE=1).
        // GT7 leaves z_read_base/z_write_base populated from the preceding depth
        // draw; ResolveMetalGuestDepth ignores them when Z_ENABLE=0 and no Z clear.
        const bool stencil_overlay = a.blend_control[0] == 0x65000504 && DirectEqaaBlendEnabled() &&
            (s.primitive == 4 || s.primitive == 2) &&
            (d.control & 0xff8ff0ffu) == 0xe5u && d.z_info == 0xa0102007 &&
            d.stencil_info == 0x20102001 && d.stencil_read_base && !d.view;
        return (unblended || stencil_overlay) && s.color.info == 0xf028 && s.color.attrib == 0xa1ce && !s.color.view &&
            (s.color_target_mask == 15 || s.color_target_mask == ~0u) && a.color_shader_mask == 15 &&
            a.color_control == 0xcc0010 && a.color_info[0] == s.color.info && s.color_export == 4 &&
            a.depth_shader_control == 0x10 && !a.z_export_format && !a.barycentric_control &&
            a.ps_input_addr == 1 && a.num_interp == 1 && !a.ps_inputs[0] && !a.vs_output_control &&
            a.aa_config == 0x20c002 && DirectEqaaSampleRaster(s) && d.control_written &&
            !(d.render_control & 3u) &&
            !s.stage_enable && !s.geometry.streamout_config && !s.primitive_restart && s.instances == 1 &&
            DirectEqaaSampleProfile({vs.Resources1(),vs.Resources2(),ps.Resources1(),ps.Resources2()},
                                    a.blend_control[0]);
    }
    const bool straight = s.color.info == 0xe028 && s.color_target_mask == 15 &&
        a.color_shader_mask == 0x3f && s.color_export == 0x44 && a.blend_control[0] == 0x65010504 &&
        (s.primitive == 4 || s.primitive == 6);
    // With no writable color channels a real fragment can still discard.
    // Keep Z and coverage, never touch the inactive color or its CMASK.
    const auto& d = s.depth;
    const bool depth_only = !s.color_target_mask && s.primitive == 6 &&
        (!a.color_info[0] || a.color_info[0] == s.color.info) &&
        d.control_written && d.control == 0x7007e6 && d.z_info == 0xa0102007 &&
        d.stencil_info == 0x20102001 && d.htile_base && !(d.htile_base & 7) && d.htile_surface == 8 &&
        !d.view && d.z_read_base && d.z_write_base == d.z_read_base &&
        (!d.clear_value_bits || d.clear_value_bits == 0x3f800000) && DirectEqaaDepthEnabled();
    const bool reversed = s.color.info == 0xf028 &&
        (s.color_target_mask == 0xffffffffu || s.color_target_mask == 15 || depth_only) &&
        a.color_shader_mask == 15 && s.color_export == 4 && a.blend_control[0] == 0x65000504 &&
        a.aa_config == 0x20c002 && !a.vs_output_control &&
        (s.primitive == 4 || s.primitive == 5 || s.primitive == 6) && DirectEqaaBlendEnabled();
    return (straight || reversed) && s.color.attrib == 0xa1ce && !s.color.view &&
        a.color_control == 0xcc0010 &&
        a.depth_shader_control == 0x50 && !a.z_export_format && !a.barycentric_control &&
        a.ps_input_ena == 2 && a.ps_input_addr == 2 && (a.aa_config & 7u) == 2 &&
        ((a.aa_config >> 20) & 7u) <= 2 && !(s.depth.render_control & 3u) &&
        !s.stage_enable && !s.geometry.streamout_config && !s.primitive_restart &&
        s.instances == 1 && DirectEqaaEnabled();
}

inline bool DirectEqaaDraw(const MetalGuestDraw& draw) {
    const auto& s = draw.state;
    if (!DirectEqaaState(s) || draw.indirect_args_address || draw.first_instance) return false;
    const auto source = draw.initiator & ~0xe0000000u;
    if (s.shaders.ps_input_ena == 1)
        return DirectEqaaSampleList(draw);
    if (s.color.info == 0xf028) {
        if (s.primitive == 4)
            return draw.indices && !source && s.index_type <= 1 && draw.count && !(draw.count % 3) &&
                   draw.indices->address && draw.indices->first_index <= draw.indices->capacity &&
                   draw.count <= draw.indices->capacity - draw.indices->first_index;
        if (s.primitive == 5 ? draw.count != 4 : draw.count < 4) return false;
    } else if (draw.count != (s.primitive == 4 ? 6 : 4)) return false;
    return !draw.indices && source == 2 && s.index_offset <= 0xffffffffu - (draw.count - 1);
}

// A deferred shader does not cancel a preceding PM4 register clear. Only
// send the existing fast-clear operation a validated, fully mapped target.
// It still has to classify live CMASK. Expanded pixels require a producer.
inline bool DirectEqaaMapped(const GuestMemoryMap& map, const MetalGuestColorTarget& target) {
    if (target.clear_words[1]) return false;
    const auto surface = ResolveMetalColorTarget(target);
    if (!surface || !surface->cmask || !surface->fmask || surface->sample_count != 4 ||
        surface->RasterSampleCount() != 2 || surface->slices != MetalColorSlices{}) return false;
    const auto valid = [&](const MetalColorMetadataRange& r) {
        return r.bytes && map.IsValidMapping(r.address, r.bytes) &&
               map.HasUniqueBacking({r.address, r.bytes}) && !map.RangeMayFileAlias(r.address, r.bytes);
    };
    return valid({surface->address, surface->GuestBackingBytes().value_or(0)}) &&
           valid(*surface->cmask) && valid(*surface->fmask);
}

// Color carries a logical view, whereas DB_SIZE describes the tiled storage.
// A cropped view may only pair with its exact Depth2DThin128 allocation.
inline bool DirectEqaaExtent(const MetalColorSurface& color, std::uint32_t info,
                             std::uint32_t width, std::uint32_t height) {
    if (width == color.width && height == color.height) return true;
    const auto aligned = [](std::uint64_t v) { return (v + 127u) & ~std::uint64_t{127}; };
    // The CB may store fewer rows than DB_SIZE (GT7's 500x280 course map:
    // 512x320 color over a 512x384 depth). Each stored color row still
    // needs a depth row, and the view must fit the stored rows.
    const auto rows = color.pitch ? color.guest_storage_pixels / color.pitch : 0;
    return info == 0xf028 && color.width && color.height && color.tile_mode_index == 14 &&
        color.sample_count == 4 && color.RasterSampleCount() == 2 &&
        width == aligned(color.width) && height == aligned(color.height) && color.pitch == width &&
        rows * color.pitch == color.guest_storage_pixels && rows >= color.height && rows <= height &&
        !(rows % 64);
}

inline bool DirectMsaa2HdrEnabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_MSAA2_HDR");
        return !flag || std::strcmp(flag, "0") != 0;
    }();
    return on;
}

// 2x MSAA RG11B10Float (e.g. cockpit mirror 1024x256): 2 coverage samples,
// 2 stored fragments, pixel-rate fragment shader, optional 2x depth/stencil.
inline bool DirectMsaa2HdrState(const MetalGraphicsState& s) {
    const auto& a = s.shaders;
    return DirectMsaa2HdrEnabled() &&
        s.color.info == 0x42718u && s.color.attrib == 0x91ceu && !s.color.view &&
        (s.color_target_mask == 15u || s.color_target_mask == ~0u) &&
        (a.color_shader_mask & 15u) == 15u && !(a.color_shader_mask & ~0xffu) &&
        a.color_control == 0xcc0010u &&
        (!a.color_info[0] || a.color_info[0] == s.color.info) &&
        (s.color_export == 4u || s.color_export == 0x44u) &&
        !a.z_export_format && !(a.ps_input_addr & (1u << 14)) &&
        a.ps_input_ena == a.ps_input_addr && a.ps_input_ena != 1u &&
        (a.aa_config & 7u) == 1u && ((a.aa_config >> 20) & 7u) <= 1u &&
        !(s.depth.render_control & 3u) &&
        !s.stage_enable && !s.geometry.streamout_config &&
        (s.primitive == 4u || s.primitive == 5u || s.primitive == 6u) &&
        s.instances >= 1u;
}

inline bool DirectMsaa2HdrDraw(const MetalGuestDraw& draw) {
    return DirectMsaa2HdrState(draw.state);
}

inline bool DirectMsaa2HdrMapped(const GuestMemoryMap& map, const MetalGuestColorTarget& target) {
    if (target.clear_words[1]) return false;
    const auto surface = ResolveMetalColorTarget(target);
    if (!surface || surface->sample_count != 2 || surface->RasterSampleCount() != 2 ||
        surface->encoding != MetalColorEncoding::Rg11b10Float || surface->fmask ||
        surface->slices != MetalColorSlices{}) return false;
    const auto valid = [&](const MetalColorMetadataRange& r) {
        return r.bytes && map.IsValidMapping(r.address, r.bytes) &&
               map.HasUniqueBacking({r.address, r.bytes}) && !map.RangeMayFileAlias(r.address, r.bytes);
    };
    if (!valid({surface->address, surface->GuestBackingBytes().value_or(0)})) return false;
    if (surface->cmask && !valid(*surface->cmask)) return false;
    return true;
}

inline bool DirectMsaa2HdrBacking(const GuestMemoryMap& map, const MetalGuestDraw& draw) {
    return DirectMsaa2HdrDraw(draw) && DirectMsaa2HdrMapped(map, draw.state.color);
}

inline bool DirectEqaaBacking(const GuestMemoryMap& map, const MetalGuestDraw& draw) {
    const auto& state = draw.state;
    if (!DirectEqaaDraw(draw) || !DirectEqaaMapped(map, state.color)) return false;
    if (state.color_target_mask) {
        if (state.shaders.ps_input_ena != 1 || !(state.depth.control & 1u)) return true;
        std::string error;
        const auto pass = ResolveMetalGuestDepth(state.depth, error);
        const auto color = ResolveMetalColorTarget(state.color);
        if (!pass || pass->surface || !color) return false;
        if (!pass->stencil) return true;
        const auto& st = *pass->stencil;
        if (st.sample_count != 2 || !DirectEqaaExtent(*color, state.color.info, st.width, st.height) ||
            st.slices.first || st.slices.count != 1) return false;
        const MetalColorMetadataRange stencil{st.address, std::uint64_t{st.width} * st.height * st.sample_count};
        const MetalColorMetadataRange pixels{color->address, color->GuestBackingBytes().value_or(0)};
        return !stencil.Overlaps(pixels) && !stencil.Overlaps(*color->cmask) && !stencil.Overlaps(*color->fmask) &&
            map.IsValidMapping(stencil.address, stencil.bytes) &&
            map.HasUniqueBacking({stencil.address, stencil.bytes}) &&
            !map.RangeMayFileAlias(stencil.address, stencil.bytes);
    }
    std::string error;
    const auto pass = ResolveMetalGuestDepth(state.depth, error);
    const auto color = ResolveMetalColorTarget(state.color);
    if (!pass || !pass->surface || pass->stencil || !pass->write || pass->clear ||
        pass->compare != MetalDepthCompare::GreaterEqual || pass->surface->sample_count != 2 ||
        !color || !DirectEqaaExtent(*color, state.color.info, pass->surface->width, pass->surface->height) ||
        pass->slices.first || pass->slices.count != 1) return false;
    const auto align = [](std::uint64_t size) { return (size + 511u) & ~std::uint64_t{511}; };
    const MetalColorMetadataRange z{pass->surface->address, pass->guest_slice_bytes};
    const MetalColorMetadataRange htile{std::uint64_t{state.depth.htile_base} << 8,
        align(pass->surface->width) * align(pass->surface->height) / 16};
    const MetalColorMetadataRange pixels{color->address, color->GuestBackingBytes().value_or(0)};
    const auto valid = [&](const MetalColorMetadataRange& r) {
        return !r.Overlaps(pixels) && !r.Overlaps(*color->cmask) && !r.Overlaps(*color->fmask) &&
            map.IsValidMapping(r.address, r.bytes) && map.HasUniqueBacking({r.address,r.bytes}) &&
            !map.RangeMayFileAlias(r.address,r.bytes);
    };
    return !z.Overlaps(htile) && valid(z) && valid(htile);
}

// The reversed-channel blend may still be deferred. Its genuine register
// clear is observable by a later resolve. CLEAR_WORD0 is in
// storage order, so this needs no fragment shader or component permutation.
// Never use the color-disabled depth pass or an inactive MRT for this.
inline bool DirectEqaaClear(const GuestMemoryMap& map, const MetalGuestDraw& draw) {
    const auto& s = draw.state;
    if (s.color.info == 0x42718u && s.color.attrib == 0x91ceu) {
        if (!DirectMsaa2HdrBacking(map, draw)) return false;
        const auto surface = ResolveMetalColorTarget(s.color);
        return surface && surface->cmask.has_value();
    }
    if (s.color.info != 0xf028) return DirectEqaaBacking(map, draw);
    // A single MRT0 export can have either the single-slot mask or all
    // slot masks left enabled. Do not consume a clear for an inactive slot.
    const bool line = s.primitive == 2 && s.color_target_mask == 15 && !draw.indices &&
        !draw.indirect_args_address && !draw.first_instance && s.instances == 1 &&
        (draw.initiator & ~0xe0000000u) == 2 && !(draw.count & 1u) && !s.primitive_restart;
    return s.color.attrib == 0xa1ce && !s.color.view && s.shaders.color_control == 0xcc0010 &&
        (s.color_target_mask == 15 || s.color_target_mask == 0xffffffffu) &&
        s.shaders.color_shader_mask == 15 && s.color_export == 4 &&
        draw.count && s.instances && !s.stage_enable && !s.geometry.streamout_config &&
        (line || s.primitive == 4 || s.primitive == 5 || s.primitive == 6) &&
        DirectEqaaEnabled() && DirectEqaaMapped(map, s.color);
}

inline bool DirectDeferEmptyResolveEnabled() {
    static const bool on = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_DEFER_EMPTY_RESOLVE");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return on;
}

// Called after the full resolve layout and overlap checks, before an
// attachment can be imported, discarded or published. A CPU-visible,
// expanded CMASK cannot stand in for the two missing native fragments.
// Never consume an unknown/pending clear or any GPU-owned destination.
template<class Busy>
inline bool DirectEqaaMissingSource(const GuestMemoryMap& map, const MetalColorResolve& resolve, Busy busy) {
    const auto& src = resolve.source;
    const auto& dst = resolve.destination;
    if (src.sample_count != 4 || src.RasterSampleCount() != 2 || !src.cmask || !src.fmask ||
        src.encoding != MetalColorEncoding::Unorm || src.slices != MetalColorSlices{} ||
        dst.IsMultisampled() || dst.slices != MetalColorSlices{}) return false;
    const auto mapping = map.MappingGeneration();
    const auto writes = map.RendererWriteSequence();
    const std::array ranges{
        MetalColorMetadataRange{src.address, src.GuestBackingBytes().value_or(0)},
        *src.cmask, *src.fmask,
        MetalColorMetadataRange{dst.address, dst.GuestBackingBytes().value_or(0)}};
    for (const auto& range : ranges) {
        const auto [a, n] = range;
        if (!n || !map.IsValidMapping(a, n) || !map.HasUniqueBacking({a, n}) ||
            map.RangeMayFileAlias(a, n) || map.IsSubresourceGpuWritten(a, n) || busy(a, n)) return false;
    }
    return map.ReadCpuUniformByte(src.cmask->address, src.cmask->bytes) == 0xff &&
           map.MappingGeneration() == mapping && map.RendererWriteSequence() == writes;
}

} // namespace armgt::metal
