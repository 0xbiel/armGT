#pragma once

#include <armgt/metal_graphics_pm4.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace armgt::metal {

inline bool DirectRasterDepthEnabled() {
    static const bool enabled = [] {
        const auto* option = std::getenv("ARMGT_DIRECT_RASTER_DEPTH");
        return option && std::strcmp(option, "1") == 0;
    }();
    return enabled;
}

inline bool DirectSingleColorSliceEnabled() {
    static const bool enabled = [] {
        const auto* option = std::getenv("ARMGT_DIRECT_SINGLE_COLOR_SLICE");
        return option && std::strcmp(option, "1") == 0;
    }();
    return enabled;
}

inline bool DirectLineCandidate(const MetalGuestDraw& draw) {
    const auto& state = draw.state;
    if (state.stage_enable != 0xb0 || state.primitive != 2 || draw.count != 2 || draw.initiator != 2 ||
        draw.indices || draw.indirect_args_address || draw.first_instance || state.instances != 1 ||
        state.primitive_restart || state.geometry.streamout_config) return false;
    static const bool enabled = [] {
        const auto* name = std::getenv("ARMGT_DIRECT_LINES");
        return name && std::strcmp(name, "1") == 0;
    }();
    return enabled;
}

// The encoder shortens all render targets to their common layer count.
// Never allow that to drop a Direct layer export. A depth-only view can
// also select the last two or three slices of a four-slice array. The
// attachment supplies the start slice, and the VS layer is view-relative.
struct DirectTargetLayers {
    std::uint32_t count{};
    bool from_zero{true};
    bool depth_tail{};
    bool Include(std::uint32_t first, std::uint32_t length, bool depth_only = false) {
        if (!length || first >= 2048 || length > 2048 - first || (count && length != count)) return false;
        depth_tail = !count && depth_only &&
                     ((first == 0 && length == 3) ||
                      ((first == 1 || first == 2) && (first + length == 4 || (first == 1 && length == 2))));
        count = length;
        from_zero &= first == 0;
        return true;
    }
    [[nodiscard]] bool Ready(bool enabled, bool vertex_layer) const {
        return count == 1 || (enabled && vertex_layer &&
            (depth_tail || (from_zero && (count == 2 || count == 4 || count == 6))));
    }
};

// Without a VS array-index export, the rasterizer supplies relative layer
// zero. CB_COLOR_VIEW.SLICE_START selects the physical slice. Keep the
// original six-slice allocation for alias checks and sampling, and narrow
// only the render-pass attachment, initialization and write tracking.
[[nodiscard]] inline std::optional<MetalColorSlices> DirectSingleColorSlice(
        const MetalGraphicsState& state,
        const std::array<std::optional<MetalColorSurface>, kMetalColorTargetCount>& colors,
        const MetalGuestDepthPass& depth) {
    const auto& ps = state.shaders;
    if (!colors[0] || colors[0]->slices.count <= 1 || !colors[0]->slices.Valid() ||
        colors[0]->slices.End() != 6 || ps.vs_output_control || state.stage_enable ||
        state.geometry.streamout_config || state.primitive != 4 || state.instances != 1 ||
        state.color_target_mask != 15 || ps.color_shader_mask != 15 || state.color_export != 4 ||
        ps.z_export_format || (ps.depth_shader_control != 0x10 && ps.depth_shader_control != 0x50) ||
        (ps.color_control & 0xff0078u) != 0xcc0010u || (state.depth.render_control & 3u) ||
        depth.surface || depth.stencil || depth.clear ||
        std::any_of(colors.begin()+1, colors.end(), [](const auto& c) { return c.has_value(); })) return {};
    const auto& surface = *colors[0];
    constexpr auto metadata = (1u << 13) | (1u << 14) | (1u << 28);
    if (surface.encoding != MetalColorEncoding::Rg11b10Float || surface.tiling != MetalColorTiling::RenderTiled ||
        surface.sample_count != 1 || surface.fragment_count != 1 || surface.cmask || surface.fmask ||
        (state.color.info & metadata) || surface != ResolveMetalColorTarget(state.color)) return {};
    return MetalColorSlices{surface.slices.first, 1};
}

// A cutout can leave any part of the selected slice untouched. Require
// complete prior contents for that slice in the exact full allocation.
[[nodiscard]] inline bool DirectColorSliceReady(MetalColorSurface view, const MetalColorSurface& backing,
        const MetalDepthContents& contents, const MetalDepthContents& partial, bool lost) {
    if (lost || !view.slices.Valid() || view.slices.End() != 6 || view.slices.count <= 1 ||
        !contents.HasSlice(view.slices.first) || partial.HasSlice(view.slices.first)) return false;
    view.slices = {0, view.slices.End()};
    return view == backing;
}

// A rotating swap chain can change backing addresses on every flip. They
// belong to the render pass, not the compiled program. Keep presence and
// all format, view, sample and blend state. The encoder resolves the actual
// live attachments and checks them against the verified PSO before drawing.
inline MetalGuestColorTarget DirectColorState(MetalGuestColorTarget target) {
    target.base = target.base != 0;
    target.cmask_base = target.cmask_base != 0;
    target.fmask_base = target.fmask_base != 0;
    target.clear_words = {};
    return target;
}

inline MetalGuestDepthRegisters DirectDepthState(MetalGuestDepthRegisters db) {
    db.z_read_base = db.z_read_base != 0;
    db.z_write_base = db.z_write_base != 0;
    db.stencil_read_base = db.stencil_read_base != 0;
    db.stencil_write_base = db.stencil_write_base != 0;
    // Disabling a depth target does not reset DB_HTILE_* registers.
    // These values cannot affect a draw with no DB attachments or controls.
    // Preserve unprogrammed DB state because scanouts can use implicit depth.
    if (db.control_written && !(db.control | db.render_control | db.z_info | db.stencil_info |
                                db.z_read_base | db.z_write_base | db.stencil_read_base | db.stencil_write_base)) {
        db.htile_base = db.htile_surface = 0;
    } else {
        db.htile_base = db.htile_base != 0;
    }
    db.stencil_clear = db.clear_value_bits = 0;
    return db;
}

inline MetalGuestShaderContext DirectShaderState(MetalGuestShaderContext s, bool dual, bool four = false) {
    s.color_base = {};
    const auto n = four ? 4 : dual ? 2 : 1;
    std::fill(s.color_info.begin()+n, s.color_info.end(), 0);
    std::fill(s.blend_control.begin()+n, s.blend_control.end(), 0);
    std::fill(s.ps_inputs.begin()+std::min<std::size_t>(s.num_interp, s.ps_inputs.size()), s.ps_inputs.end(), 0);
    return s;
}

// PA_SC_MODE_CNTL_0 must have been programmed with MSAA disabled.
// The only other permitted bit enables viewport scissoring.
inline bool DirectUiRaster1x(const MetalGraphicsState& s) {
    return s.scissor.mode_control_written && !(s.scissor.mode_control & ~2u);
}

// This UI profile uses MSAA and viewport scissoring. The color backing
// separately establishes four coverage and two stored fragments.
inline bool DirectEqaaSampleRaster(const MetalGraphicsState& s) {
    return s.scissor.mode_control_written && s.scissor.mode_control == 3;
}

inline bool DirectEqaaSampleList(const MetalGuestDraw& d) {
    return !d.indices && (d.initiator & ~0xe0000000u) == 2 && d.count == 216 &&
           d.state.index_offset <= 0xffffffffu - (d.count - 1);
}

// A scheduling hint only. A failed topology or color layout must not exhaust
// the queue's retry allowance for a different use of the same binary pair.
// Neither draw selection nor pipeline reuse relies on this hash.
inline std::uint64_t DirectPassDemand(const MetalGuestDraw& d) {
    const auto& s = d.state;
    const auto& a = s.shaders;
    std::uint64_t h = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint32_t v) { h = (h ^ v) * 0x100000001b3ull; };
    mix(s.primitive);
    if (s.stage_enable) {
        mix(s.stage_enable);
        mix(s.geometry.mode);
        mix(s.geometry.input_stride);
        mix(s.geometry.output_stride);
        mix(s.geometry.output_primitive);
        mix(s.geometry.max_output_vertices);
        mix(s.geometry.instance_count);
    }
    mix(s.primitive_restart);
    mix(unsigned(d.indices.has_value()) | (unsigned(d.indirect_args_address != 0) << 1) |
        (unsigned(s.instances != 1) << 2) | (unsigned(d.first_instance != 0) << 3) |
        (unsigned(s.primitive != 4 && d.count == 4) << 4) |
        (unsigned(s.geometry.streamout_config != 0) << 5));
    // Use the same normalized state as the Direct matches_context callback.
    // Successfully building one layout also spends its attempt budget. A
    // fifth, different layout still needs an independent first capture.
    mix(s.color_export);
    mix(s.color_target_mask);
    mix(a.color_shader_mask);
    mix(a.color_control);
    const bool dual = (s.color_export & 0xf0u) && (s.color_target_mask & 0xf0u);
    const bool four = s.color_export == 0x4444 && s.color_target_mask == 0xffff;
    for (unsigned i = 0; i < (four ? 4u : dual ? 2u : 1u); ++i) {
        const auto color = DirectColorState(s.ColorTarget(i));
        mix(color.base);
        mix(color.pitch);
        mix(color.slice);
        mix(color.info);
        mix(color.attrib);
        mix(color.view);
        mix(color.extent);
        mix(color.cmask_base);
        mix(color.cmask_slice);
        mix(color.fmask_base);
        mix(color.fmask_slice);
        mix(a.color_info[i]);
        mix(a.blend_control[i]);
    }
    mix(a.ps_input_addr);
    mix(a.ps_input_ena);
    mix(a.barycentric_control);
    mix(a.num_interp);
    for (std::size_t i = 0; i < a.num_interp && i < a.ps_inputs.size(); ++i) mix(a.ps_inputs[i]);
    mix(a.z_export_format);
    mix(a.depth_shader_control);
    mix(a.vs_output_control);
    mix(a.clipper_control);
    mix(a.vertex_sgpr_offset);
    mix(a.instance_sgpr_offset);
    mix(a.vgt_instance_step_rate_0);
    mix(a.vgt_instance_step_rate_1);
    mix(a.aa_config);
    if (a.aa_config & 0x700007u) mix(DirectUiRaster1x(s));
    if (a.aa_config == 0x20c002 && a.ps_input_ena == 1) {
        if (s.color.info == 0xf028) {
            mix(DirectEqaaSampleRaster(s));
            mix(DirectEqaaSampleList(d));
        }
        if (s.primitive == 4) mix(d.count == 6 && d.initiator == 2 && !s.index_offset);
    }
    const auto db = DirectDepthState(s.depth);
    mix(db.render_control);
    mix(db.view);
    mix(db.htile_base);
    mix(db.htile_surface);
    mix(db.z_info);
    mix(db.z_read_base);
    mix(db.z_write_base);
    mix(db.stencil_info);
    mix(db.stencil_read_base);
    mix(db.stencil_write_base);
    mix(db.stencil_control);
    mix(db.stencil_ref_front);
    mix(db.stencil_ref_back);
    mix(db.size);
    mix(db.slice);
    mix(db.control);
    mix(db.control_written);
    mix(s.depth_render_override);
    mix(s.viewport.control);
    mix(s.viewport.programmed && (s.viewport.control & 4u) && !(s.viewport.yscale >= 0));
    return h;
}

} // namespace armgt::metal
