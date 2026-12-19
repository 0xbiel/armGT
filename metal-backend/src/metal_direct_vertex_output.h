#pragma once

#include "metal_direct_link.h"
#include "metal_direct_ui.h"
#include "armgt/direct/air_vertex_io.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include <cmath>
#include <optional>

namespace armgt::metal {

// Capture before native compilation. Compare again on each draw alongside
// MatchesDirectLink and the ordinary code, descriptor and target checks.
// Positive changes in scale and viewport offsets stay in MTLViewport.
[[nodiscard]] inline std::optional<direct::air::vertex::OutputState>
DirectVertexOutput(const MetalGraphicsState& state, std::optional<std::uint8_t> first_vertex_param = {},
                   bool replay_endpoints = false) {
    using Output=direct::air::vertex::OutputState;
    const auto& vp=state.viewport;
    const auto& c=state.shaders;
    constexpr auto dx=1u<<19;
    // ResolveMetalDepthClamp also requires the DB viewport clamp. Keep
    // one-sided clipping, ordinary color passes and unknown modes out.
    const bool depth_clamp=c.clipper_control==direct::air::vertex::kDepthClampControl &&
        !state.color_target_mask && (direct::IsGreaterDepthExport(c.z_export_format,c.depth_shader_control) ||
            direct::IsRasterDepthOnly(c.z_export_format,c.depth_shader_control,state.color_target_mask)) &&
        (c.vs_output_control&(1u<<18)) && !(state.depth_render_override&(1u<<15)) && vp.programmed;
    if(!DirectRasterPrimitive(state) || state.stage_enable || state.geometry.streamout_config ||
       (!depth_clamp && (c.clipper_control&~dx)) || (vp.control&~0x73fu))return {};
    if(!vp.programmed) {
        // Keep the attachment's implicit Metal depth range until the guest
        // selects one. An explicit zero selects MinusWToW even if no viewport
        // scale or offset registers have been written.
        if(vp.control && vp.control!=0x43fu)return {};
        return Output{.vs_output_control=c.vs_output_control,
                      .clipper_control=vp.clipper_control_written ? c.clipper_control : dx,
                      .first_vertex_param=first_vertex_param,.replay_endpoints=replay_endpoints};
    }
    const double sx=(vp.control&1u)?vp.xscale:1.0;
    const double ox=(vp.control&2u)?vp.xoffset:0.0;
    const double sy=(vp.control&4u)?vp.yscale:1.0;
    const double oy=(vp.control&8u)?vp.yoffset:0.0;
    const double sz=(vp.control&16u)?vp.zscale:1.0;
    const double oz=(vp.control&32u)?vp.zoffset:0.0;
    const double near=(c.clipper_control&dx)?oz:oz-sz;
    const double far=oz+sz;
    // Avoid accepting a projection that would depend on clamping an
    // out-of-range depth transform, degenerate scales or non-finite data.
    // ResolveViewport clamps MTLViewport znear/zfar to [0,1], as shadGT
    // does. GT7's reflection cubes program zscale+zoffset = 1+1.5e-5;
    // accept only such rounding-level overshoot, never real overflow.
    constexpr double slack=1.0/8192;
    if(!(sx>0 && sx<=8192 && std::abs(sy)>0 && std::abs(sy)<=8192 &&
         std::isfinite(ox) && std::isfinite(oy) && near<=far &&
         near>=-slack && near<=1+slack && far>=-slack && far<=1+slack))return {};
    return Output{c.vs_output_control,c.clipper_control,vp.control,sy>=0,first_vertex_param,replay_endpoints};
}

// BuildVertex owns the native signature. The PS link independently proved
// the required PARAM masks, native layer and exact slot identities.
// Validate the pair on the worker before creating the isolated pipeline.
[[nodiscard]] inline bool VerifyDirectVertexOutput(const DirectLink& link,
        const direct::air::vertex::OutputPlan& output,std::string& error) {
    const auto reject=[&]{error="Native vertex outputs do not match the Direct fragment link";return false;};
    if(output.state.first_vertex_param!=link.io.first_vertex_param ||
       output.state.replay_endpoints!=link.io.replay_endpoints ||
       output.state.vs_output_control!=link.vs_output_control ||
       output.layer!=link.vertex_layer || (link.io.render_target_array_index && !output.layer) ||
       output.result_type.empty() || output.fields.size()!=output.output_metas.size())return reject();
    std::size_t k=0;
    const auto field=[&](unsigned target,unsigned mask) {
        if(k>=output.fields.size())return false;
        const auto& f=output.fields[k++];
        return f.target==target && f.mask==mask;
    };
    if(!field(12,15) || (output.layer && !field(13,4)))return reject();
    for(unsigned p=0;p<32;++p) {
        const auto& varying=link.io.varyings[p];
        if(output.varying_masks[p]!=varying.mask ||
           (varying.mask && (varying.slot!=p || !field(32+p,varying.mask))))return reject();
    }
    if(link.io.first_vertex_param) {
        const auto p=*link.io.first_vertex_param;
        if(p>=32 || !link.io.varyings[p].mask || link.io.varyings[direct::triangle::FirstVertexSlot].mask ||
           !field(32+direct::triangle::FirstVertexSlot,link.io.varyings[p].mask))return reject();
    }
    return k==output.fields.size() || reject();
}

} // namespace armgt::metal
