#pragma once

#include "armgt/direct/io.hpp"
#include "metal_direct_eqaa.h"
#include "metal_direct_link.h"
#include "armgt/metal_graphics_pm4.hpp"

#include <array>
#include <cstdlib>
#include <cstring>

namespace armgt::metal {

// Call only after DirectRasterPrimitive validates the guest topology.
[[nodiscard]] inline direct::TriangleAssembly DirectAssembly(const MetalGraphicsState& state) {
    using Assembly = direct::TriangleAssembly;
    if (state.primitive == 5 || state.primitive == 21) return Assembly::Fan;
    return state.primitive == 6 ? Assembly::Strip : Assembly::List;
}

// A single-slot RGB mask with a stale AA register uses the same
// unswizzled FP16 output. Both the draw and the isolated PSO must agree
// on the register layout and the two blend-disabled equations.
[[nodiscard]] inline bool DirectRgbPolygonProfile(std::array<std::uint32_t, 4> resources,
                                                   std::uint32_t blend) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_RGB_POLYGON");
        return flag && !std::strcmp(flag,"1");
    }();
    return enabled && resources == std::array{0x32c0083u,0x10u,0x2c0042u,0x18u} &&
           (blend == 0x21000504 || blend == 0x21000401);
}

// Liverpool polygons use the same anchored fan expansion as primitive 5.
// Admit only the four-corner UI profiles. RGB-only writes target an
// unswizzled half-float attachment with blending disabled, so the omitted
// source alpha cannot affect RGB. The write mask preserves destination alpha.
[[nodiscard]] inline bool DirectUiPolygon(const MetalGraphicsState& s) {
    const auto& a = s.shaders;
    if (s.primitive != 21 || s.color.view || (s.color.attrib & 0x3f000u) ||
        a.color_control != 0xcc0010 || a.color_shader_mask != 15 || s.color_export != 4 ||
        a.ps_input_addr != 1 || a.ps_input_ena != 1 || a.barycentric_control ||
        a.depth_shader_control != 0x10 || a.z_export_format || a.vs_output_control)
        return false;
    if (a.aa_config) {
        const auto& vs = s.Program(MetalGuestGraphicsStage::Vs);
        const auto& ps = s.Program(MetalGuestGraphicsStage::Ps);
        // Only a proven 1x attachment with PA_SC_MODE_CNTL_0.MSAA_ENABLE
        // explicitly off makes the sample input equivalent to center.
        return a.aa_config == 0x20c002 && DirectUiRaster1x(s) && s.color_target_mask == 7 &&
               s.color.info == 0x40730 && a.color_info[0] == s.color.info && s.color.attrib == 0x1ce &&
               s.depth.control_written && s.depth.control == 0x7007e0 && !s.depth.z_info &&
               !(s.depth.render_control & 3u) && a.num_interp == 2 &&
               a.ps_inputs[0] == 0 && a.ps_inputs[1] == 1 &&
               DirectRgbPolygonProfile({vs.Resources1(),vs.Resources2(),ps.Resources1(),ps.Resources2()},
                                       a.blend_control[0]);
    }
    return (s.color.info == 0x40730 && s.color_target_mask == 0x77777777 &&
            !(a.blend_control[0] & (1u << 30))) ||
           (s.color.info == 0x8824 && s.color_target_mask == 0xffffffff &&
            a.blend_control[0] == 0x60130001);
}

// A second RG16F attachment does not change vertex assembly. Only admit
// the same color projection used for the fragment and pipeline checks;
// in particular, do not infer missing alpha for a blend-dependent write.
[[nodiscard]] inline bool DirectDualFan(const MetalGraphicsState& state) {
    if (state.primitive != 5 || state.color_target_mask != 0xff ||
        state.shaders.color_shader_mask != 0x3f || state.color_export != 0x44) return false;
    const auto masks = DirectColors(state);
    return masks && masks->Dual() && !masks->rg_zero_alpha;
}

// Full-precision ABGR exports to an unswizzled R32F attachment need no
// mask projection. Metal keeps X and discards the three absent channels.
// Restrict this path to plain single-sample writes without blending.
[[nodiscard]] inline bool DirectR32Fan(const MetalGraphicsState& s) {
    const auto& c = s.shaders;
    return s.primitive == 5 && s.color_target_mask == 15 && c.color_shader_mask == 15 &&
           s.color_export == 9 && s.color.info == 0x40710 && c.color_info[0] == s.color.info &&
           !s.color.view && !(s.color.attrib & 0x3f000u) && !(c.blend_control[0] & (1u << 30)) &&
           c.color_control == 0xcc0010 && c.depth_shader_control == 0x10 && !c.aa_config;
}

// Metal draws native strips and expands non-indexed fans as (0,1,2),
// (0,2,3). Neither profile may gather list vertices or observe a provoking
// vertex, and the expansion must preserve the original vertex IDs.
[[nodiscard]] inline bool DirectRasterPrimitive(const MetalGraphicsState& state) {
    if (state.primitive == 4) return true;
    const auto& ps = state.shaders;
    const bool polygon = DirectUiPolygon(state);
    if ((!polygon && state.primitive != 5 && state.primitive != 6 &&
         !(state.primitive == 2 && DirectEqaaState(state))) || state.primitive_restart || state.instances != 1 ||
        state.stage_enable || state.geometry.streamout_config || ps.z_export_format ||
        ((ps.color_shader_mask != 0xf || state.color_export != 4) &&
         !DirectDualFan(state) && !DirectR32Fan(state) && !(state.primitive == 5 && DirectFloatTargets(state)) &&
         !(state.primitive == 6 && DirectEqaaState(state))) ||
        (!polygon && (state.color_target_mask & 0xf) != 0xf && !DirectEqaaState(state)) || ps.num_interp > ps.ps_inputs.size())
        return false;
    for (std::uint32_t n = 0; n < ps.num_interp; ++n)
        if (ps.ps_inputs[n] & 0x400u) return false;
    return true;
}

[[nodiscard]] inline bool DirectRasterTopology(const MetalGuestDraw& draw) {
    if (!DirectRasterPrimitive(draw.state)) return false;
    return draw.state.primitive == 4 ||
           ((draw.state.primitive == 6 || draw.state.primitive == 2) && DirectEqaaDraw(draw)) ||
           (draw.count == 4 && draw.state.index_offset <= 0xfffffffcu &&
            !draw.indices && !draw.indirect_args_address &&
            !draw.first_instance && (draw.initiator & ~0xe0000000u) == 2u);
}

} // namespace armgt::metal
