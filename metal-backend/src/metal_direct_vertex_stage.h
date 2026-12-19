#pragma once

#include "metal_direct.h"
#include "metal_direct_link.h"
#include <armgt/direct/air_vertex.hpp>

#include <algorithm>
#include <span>

namespace armgt::metal {

// The reader already proved the guest programs and fetch state. Recheck the
// generated vertex interface against this exact fragment on every lookup.
inline bool DirectVertexMatches(const MetalDirectAir& vs, const MetalDirectFragment& ps, bool flip) {
    const auto* frag = std::get_if<MetalDirectAir>(&ps.code);
    if (!frag || frag->vertex || !ps.link || !vs.vertex ||
        vs.entry_point != direct::air::kVertexEntry || vs.ir.empty() || vs.ir.size() > (8u<<20) ||
        vs.ir.find('\0') != std::string::npos || vs.vertex->failure != direct::Failure::None ||
        vs.vertex->name != vs.entry_point) return false;
    const auto& output = vs.vertex->output;
    const auto& link = *ps.link;
    if (output.state.first_vertex_param != link.io.first_vertex_param ||
        output.state.replay_endpoints != link.io.replay_endpoints ||
        output.state.flip_y != flip || output.state.vs_output_control != link.vs_output_control ||
        output.layer != link.vertex_layer) return false;
    for (std::size_t n=0; n<output.varying_masks.size(); ++n) {
        const auto& varying = link.io.varyings[n];
        if (varying.mask != output.varying_masks[n] || (varying.mask && varying.slot != n)) return false;
    }
    return true;
}

inline bool DirectVertexShape(const MetalTessellationMslStage& stage) {
    using Kind = MetalTessellationResourceKind;
    return !stage.uses_buffer_sizes && std::ranges::all_of(stage.resources, [](const auto& row) {
        return (row.kind == Kind::UniformBuffer || row.kind == Kind::StorageBuffer ||
                row.kind == Kind::Texture || row.kind == Kind::Sampler) &&
               row.count == 1 && !row.writable && !row.shadgt_aux_data && !row.sampler_index;
    });
}

inline bool SameDirectVertexBindings(std::span<const MetalTessellationBinding> actual,
                                     std::span<const MetalTessellationBinding> expected) {
    return std::ranges::equal(actual, expected, [](const auto& a, const auto& b) {
        return a.kind == b.kind && a.descriptor_set == b.descriptor_set &&
               a.descriptor_binding == b.descriptor_binding && a.metal_index == b.metal_index &&
               a.sampler_index == b.sampler_index && a.count == b.count &&
               a.shadgt_aux_data == b.shadgt_aux_data && a.writable == b.writable &&
               a.runtime_array_at_zero == b.runtime_array_at_zero;
    });
}

} // namespace armgt::metal
