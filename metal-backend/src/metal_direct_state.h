#pragma once

#include <armgt/metal_graphics_pm4.hpp>
#include <armgt/direct/patch.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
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

// Four-point passthrough, compact indexed surface, or a packed indexed mesh.
// Fixed-function state alone never admits a patch.
inline bool DirectIndexedSurface(const MetalGraphicsState& s) {
    return s.ls_hs_config == direct::IndexedQuad::config || direct::IndexedMesh::Find(s.ls_hs_config).has_value();
}

inline bool DirectMeshContext(const MetalGraphicsState& s) {
    using Stage = MetalGuestGraphicsStage;
    const auto& ls = s.Program(Stage::Ls);
    const auto& hs = s.Program(Stage::Hs);
    const auto& vs = s.Program(Stage::Vs);
    if (ls.Resources1() != 0x12c0002 || hs.Resources2() != 0x1a || hs.UserData()[6] ||
        vs.Resources2() != 0x10) return false;
    if (s.ls_hs_config == 0x1100a || s.ls_hs_config == 0x11609)
        return ls.Resources2() == 0xf08 && (hs.Resources1() == 0x2c0310 ||
            (s.ls_hs_config == 0x11609 && hs.Resources1() == 0x2c0311)) && vs.Resources1() == 0x32c031a;
    if (s.ls_hs_config == 0x1080f)
        return ls.Resources2() == 0xf88 && hs.Resources1() == 0x2c030d && vs.Resources1() == 0x32c0318;
    if (s.ls_hs_config == 0x1140a && (vs.Resources1() == 0x32c031c || vs.Resources1()==0x32c031a))
        return ls.Resources2()==0x1008 && hs.Resources1()==0x2c0311;
    if (s.ls_hs_config == 0x11809 && vs.Resources1() == 0x32c031a)
        return ls.Resources2()==0xf88 && hs.Resources1()==0x2c0311;
    if (s.ls_hs_config == 0x1120a)
        return ls.Resources2() == 0xf88 && hs.Resources1() == 0x2c0311 &&
               (vs.Resources1() == 0x32c031a || vs.Resources1() == 0x32c031b);
    if (s.ls_hs_config == 0x1100d) return ls.Resources2() == 0xf88 &&
        hs.Resources1() == 0x2c030f && vs.Resources1() == 0x32c0313;
    if (s.ls_hs_config == 0x1160b) return ls.Resources2() == 0xe88 &&
        (hs.Resources1() == 0x2c030e || hs.Resources1() == 0x2c030f) && vs.Resources1() == 0x32c0313;
    if (const auto packed = direct::IndexedMesh::Packed(s.ls_hs_config))
        return ls.Resources2() == packed->local_regs && vs.Resources1() == 0x32c0313 &&
               hs.Resources1() == (packed->ShortRow() ? 0x2c030fu : 0x2c030eu);
    const bool packed20 = direct::IndexedMesh::Packed20(s.ls_hs_config);
    if (s.ls_hs_config == 0x1140c && hs.Resources1() == 0x2c030f)
        return ls.Resources2() == 0xf08 && vs.Resources1() == 0x32c0313;
    if (s.ls_hs_config == 0x1120d || s.ls_hs_config == 0x1130d || packed20)
        return ls.Resources2() == (packed20 ? 0xf08 : 0x1008) &&
               hs.Resources1() == 0x2c030e && vs.Resources1() == 0x32c0313;
    if (vs.Resources1() != 0x32c0317) return false;
    if (s.ls_hs_config == 0x1140a) return ls.Resources2() == 0xf88 && hs.Resources1() == 0x2c0312;
    if (s.ls_hs_config == 0x1100b) return ls.Resources2() == 0xf88 && hs.Resources1() == 0x2c0312;
    if (s.ls_hs_config == 0x1160a) return ls.Resources2() == 0x1008 && hs.Resources1() == 0x2c0312;
    return s.ls_hs_config == 0x11809 && ls.Resources2() == 0xf08 &&
           (hs.Resources1() == 0x2c0312 || hs.Resources1() == 0x2c0311);
}

inline bool DirectQuadContext(const MetalGraphicsState& s) {
    using Stage = MetalGuestGraphicsStage;
    const auto& ls = s.Program(Stage::Ls);
    const auto& hs = s.Program(Stage::Hs);
    const auto& ds = s.Program(Stage::Vs);
    const bool surface = s.ls_hs_config == direct::IndexedQuad::config;
    const bool shaders = surface ?
        ls.Resources1() == 0x12c0001 && ls.Resources2() == 0xe88 &&
        hs.Resources1() == 0x2c030c && hs.Resources2() == 0x1a &&
        ds.Resources1() == 0x32c030b && ds.Resources2() == 0x14 :
        s.ls_hs_config == 0x4440 && ls.Resources1() == 0x12c0003 && ls.Resources2() == 0xf08 &&
        hs.Resources1() == 0x2c0145 && hs.Resources2() == 0x14 &&
        ds.Resources1() == 0x32c0208 && ds.Resources2() == 0x10;
    return (shaders || DirectMeshContext(s)) && s.stage_enable == 0x45 && s.primitive == 9 &&
        s.color_target_mask == 0xff && s.shaders.color_shader_mask == 0x3f && s.color_export == 0x44 &&
        s.tess_config == 0x4a && !s.geometry.streamout_config && s.instances == 1 &&
        !s.index_offset && !s.primitive_restart && !s.shaders.vertex_sgpr_offset &&
        !s.shaders.instance_sgpr_offset;
}

inline bool DirectQuadCandidate(const MetalGuestDraw& draw) {
    const auto fail_quad = [&](const char* why) -> bool {
        const auto& s = draw.state;
        const auto& ls = s.Program(MetalGuestGraphicsStage::Ls);
        const auto& hs = s.Program(MetalGuestGraphicsStage::Hs);
        const auto& ds = s.Program(MetalGuestGraphicsStage::Vs);
        const bool is_30b = s.primitive == 9 && ds.Resources1() == 0x32c030b;
        if (s.primitive == 9 && (s.ls_hs_config == direct::IndexedQuad::config || is_30b)) {
            static std::atomic<unsigned> logged{0}, logged_30b{0};
            const bool emit = is_30b ? (logged_30b.fetch_add(1, std::memory_order_relaxed) < 32)
                                     : (logged.fetch_add(1, std::memory_order_relaxed) < 16);
            if (emit) {
                std::fprintf(stderr,
                    "[quad-cand-why] why=%s cnt=%u lshs=%x fi=%u ind=%llu rind=%u ls=%x/%x hs=%x/%x ds=%x/%x hs6=%x "
                    "st=%x cm=%x csm=%x ce=%x tc=%x so=%x idx=%u itype=%u fidx=%u ioff=%u init=%x cap=%u "
                    "rst=%u inst=%u vsoff=%u isoff=%u\n",
                    why, draw.count, s.ls_hs_config, draw.first_instance,
                    (unsigned long long)draw.indirect_args_address,
                    unsigned(draw.resolved_indirect), ls.Resources1(), ls.Resources2(),
                    hs.Resources1(), hs.Resources2(), ds.Resources1(), ds.Resources2(), hs.UserData()[6],
                    s.stage_enable, s.color_target_mask, s.shaders.color_shader_mask, s.color_export,
                    s.tess_config, s.geometry.streamout_config, unsigned(draw.ExplicitlyIndexed()),
                    s.index_type, draw.indices ? draw.indices->first_index : 0u, s.index_offset,
                    draw.initiator, draw.indices ? draw.indices->capacity : 0u, s.primitive_restart,
                    s.instances, s.shaders.vertex_sgpr_offset, s.shaders.instance_sgpr_offset);
            }
        }
        return false;
    };
    if (draw.state.primitive != 9 || !draw.count || draw.first_instance ||
        draw.indirect_args_address || draw.resolved_indirect || !DirectQuadContext(draw.state))
        return fail_quad("context");
    if (DirectIndexedSurface(draw.state)) {
        const auto mesh = direct::IndexedMesh::Find(draw.state.ls_hs_config);
        const auto points = mesh ? mesh->points : direct::IndexedQuad::points;
        static const bool indexed = [] {
            const auto* name = std::getenv("ARMGT_DIRECT_INDEXED_QUAD");
            return name && std::strcmp(name, "1") == 0;
        }();
        if (!indexed || !draw.ExplicitlyIndexed() || (draw.initiator & ~0xe0000000u) ||
            draw.state.index_type || draw.indices->first_index ||
            !draw.indices->address || (draw.indices->address & 1u) || draw.indices->capacity < draw.count ||
            draw.count % points || draw.count / points > direct::IndexedQuad::limit)
            return fail_quad("indexed");
    } else if (draw.initiator != 2 || draw.count > 16384 || draw.count % 4 || draw.indices) return false;
    static const bool enabled = [] {
        const auto* name = std::getenv("ARMGT_DIRECT_QUAD");
        return name && std::strcmp(name, "1") == 0;
    }();
    return enabled;
}

// Link the post-tessellation raster pair, without discarding either program
// or confusing patch control points with an auto-indexed triangle list.
inline void DirectQuadRasterState(MetalGraphicsState& s) {
    s.primitive = 4;
    s.stage_enable = s.ls_hs_config = s.tess_config = 0;
    s.index_type = s.index_offset = s.primitive_restart = s.num_indices = 0;
    s.index_base = s.indirect_args_addr = 0;
    s.geometry = {};
}

inline MetalGuestDraw DirectQuadRaster(const MetalGuestDraw& original) {
    auto draw = original;
    DirectQuadRasterState(draw.state);
    draw.indices.reset();
    draw.initiator = 2;
    draw.count = 3;
    return draw;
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
                     ((first == 0 && (length == 3 || length == 5)) ||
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

[[nodiscard]] inline bool DirectPackedColorPair(const MetalColorSurface& target) {
    return target.slices == MetalColorSlices{0, 2} && target.repack_11_11_10 &&
           target.encoding == MetalColorEncoding::Rg11b10Float &&
           target.tiling == MetalColorTiling::RenderTiled && target.tile_mode_index == 14;
}

// DirectArrayAccess has already verified every operation is DA=0. The
// packed post-process surface therefore samples only relative layer zero.
// A full snapshot still needs initialized, nonpartial contents throughout.
[[nodiscard]] inline MetalDepthSlices DirectArrayRequiredWrites(
        const MetalColorSurface& target, MetalDepthSlices visible) {
    if (visible == MetalDepthSlices{0, 2} && DirectPackedColorPair(target))
        return {0, 1};
    return visible;
}

// Without a VS array-index export, the rasterizer supplies relative layer
// zero. CB_COLOR_VIEW.SLICE_START selects the physical slice. Keep the
// entire allocation for alias checks and sampling, and narrow
// only the render-pass attachment, initialization and write tracking.
[[nodiscard]] inline std::optional<MetalColorSlices> DirectSingleColorSlice(
        const MetalGraphicsState& state,
        const std::array<std::optional<MetalColorSurface>, kMetalColorTargetCount>& colors,
        const MetalGuestDepthPass& depth) {
    const auto& ps = state.shaders;
    const bool pair = colors[0] && DirectPackedColorPair(*colors[0]);
    if (!colors[0] || colors[0]->slices.count <= 1 || !colors[0]->slices.Valid() ||
        (!pair && colors[0]->slices.End() != 6) || ps.vs_output_control || state.stage_enable ||
        state.geometry.streamout_config || (state.primitive != 4 && !(pair && state.primitive == 5)) ||
        state.instances != 1 ||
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
    if (lost || !view.slices.Valid() || view.slices.count <= 1 ||
        (view.slices.End() != 6 && !DirectPackedColorPair(view)) ||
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
    const auto& s = d.state;
    const bool valid_count =
        (s.shaders.blend_control[0] == 0x25000504 && s.primitive == 4)
            ? d.count == 216
            : (s.primitive == 4 ? (d.count >= 3 && !(d.count % 3))
                                : (s.primitive == 2 && d.count >= 2 && !(d.count % 2)));
    return !d.indices && (d.initiator & ~0xe0000000u) == 2 && valid_count &&
           d.state.index_offset <= 0xffffffffu - (d.count - 1);
}

// A screen-sized, depth-free draw is a potential scene resolve. Its one
// draw can gate the whole image. This is a priority hint, not a way to
// identify a shader, validate its coverage or bypass Direct's state checks.
inline bool DirectResolveDemand(const MetalGuestDraw& d) {
    const auto& s = d.state;
    const bool strip = s.primitive == 5 && d.count == 4;
    // A depth-free triangle also fills the full-size paired HDR targets.
    // Preserve its small constant read when earlier geometry used the quota.
    const bool hdr_triangle = s.primitive == 4 && d.count == 3 && s.color.info == 0x42718 &&
                              (s.color_target_mask & 0xffu) == 0xffu;
    return (strip || hdr_triangle) && !s.stage_enable && !d.indices &&
           !d.indirect_args_address && !d.resolved_indirect && s.instances == 1 &&
           !(s.depth.control & 7u) && s.shaders.ps_input_addr == 2 &&
           (s.color_target_mask & 7u) == 7u &&
           (s.color.extent & 0xffffu) >= 1280 && (s.color.extent >> 16) >= 720;
}

// A narrow single-target strip supplies coverage for a whole row of UI.
// Its clear and mesh each occur just once, even when many display draws
// depend on them. This is a scheduling/budget hint, not a binding proof.
inline bool DirectUiMaskDemand(const MetalGuestDraw& d) {
    const auto& s = d.state;
    const auto width = s.color.extent & 0xffffu, height = s.color.extent >> 16;
    if (s.stage_enable || s.instances != 1 || d.indirect_args_address || d.resolved_indirect ||
        (s.depth.control & 7u) || s.color.info != 0x9028 || s.color_target_mask != 0xf ||
        !height || height > 128 || width < 4 * height || width > 2048) return false;
    const auto blend = s.shaders.blend_control[0];
    return (s.primitive == 5 && d.count == 4 && blend == 0x21000504) ||
           (s.primitive == 4 && d.count && d.count <= 96 && d.count % 3 == 0 && blend == 0x65010504);
}

// An indexed, tessellated object can cover much of the foreground in one
// draw. A repetition count alone ranks that below hundreds of small props.
// A threshold of 32K indices keeps low-detail meshes at the normal
// priority; no descriptor freshness, pipeline or binding rules change.
inline bool DirectSurfaceDemand(const MetalGuestDraw& d) {
    const auto& s = d.state;
    return d.count >= 32768u && d.ExplicitlyIndexed() && !d.first_instance &&
           s.stage_enable == 0x45 && s.primitive == 9 && s.instances == 1 &&
           (s.depth.control & 2u) && s.color.info == 0x42718 && s.color_target_mask == 0xff &&
           (s.color.extent & 0xffffu) >= 1280 && (s.color.extent >> 16) >= 720;
}

// Single small HDR post-processes often sit between the last opaque draw
// and the fullscreen resolve. This grants no extra budget or draw access.
inline bool DirectAuxiliaryResolveDemand(const MetalGuestDraw& d) {
    const auto& s = d.state;
    if (!((s.primitive == 5 && d.count == 4) || (s.primitive == 4 && d.count == 3)) ||
        s.stage_enable || d.indices || d.indirect_args_address || d.resolved_indirect ||
        s.instances != 1 || (s.depth.control & 7u) || !(s.color_target_mask & 1u) ||
        !(s.color.extent & 0xffffu) || !(s.color.extent >> 16)) return false;
    const auto input = s.shaders.ps_input_addr;
    if (input != 1 && input != 2 && input != 0x302) return false;
    switch (s.color.info) {
    case 0x40710: case 0x40718: case 0x42718: case 0x4171c:
    case 0x40730: case 0x41730: return true;
    default: return false;
    }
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
