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
DirectVertexOutput(const MetalGraphicsState& state) {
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
                      .clipper_control=vp.clipper_control_written ? c.clipper_control : dx};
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
    if(!(sx>0 && sx<=8192 && std::abs(sy)>0 && std::abs(sy)<=8192 &&
         std::isfinite(ox) && std::isfinite(oy) &&
         near>=0 && near<=1 && far>=0 && far<=1))return {};
    return Output{c.vs_output_control,c.clipper_control,vp.control,sy>=0};
}

// BuildVertex owns the native signature. The PS link independently proved
// the required PARAM masks, native layer and exact slot identities.
// Validate the pair on the worker before creating the isolated pipeline.
[[nodiscard]] inline bool VerifyDirectVertexOutput(const DirectLink& link,
        const direct::air::vertex::OutputPlan& output,std::string& error) {
    const auto reject=[&]{error="Native vertex outputs do not match the Direct fragment link";return false;};
    if(output.state.vs_output_control!=link.vs_output_control ||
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
    return k==output.fields.size() || reject();
}

} // namespace armgt::metal
