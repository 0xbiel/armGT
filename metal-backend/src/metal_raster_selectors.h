#pragma once

#include "armgt/metal_shader_buffer_bounds.hpp"
#include "metal_raster_pipeline.h"
#include "metal_selector_proofs.h"

#include <algorithm>

namespace armgt {

struct RasterCubeSelector {
    std::size_t vertex_binding;
    std::size_t fragment_binding;
    std::uint32_t vertex_stride;
};

struct RasterSelectorProofs {
    MetalSelectorProofs<MetalSampledCubeSelector> fragment;
    MetalSelectorProofs<MetalVertexByteSelector> vertex;
};

inline std::vector<RasterCubeSelector> ProveRasterCubeSelectors(
    const MetalVerifiedRasterPrograms& programs, const MetalRasterPipeline& pipeline, RasterSelectorProofs& fallback) {
    auto& proofs = pipeline.SelectorProofs(fallback);
    std::vector<RasterCubeSelector> selectors;
    if (!programs.fragment) return selectors;
    const auto fragment = pipeline.FragmentBindings();
    const auto vertex = pipeline.VertexBindings();
    const auto& ps = programs.fragment->program;
    const auto& vs = programs.vertex.program;
    const auto frag_hash = ps.orb_hash.value_or(ps.spirv.Hash());
    const auto vert_hash = vs.orb_hash.value_or(vs.spirv.Hash());
    for (const auto& image : programs.fragment->images) {
        if (image.type != MetalGuestTextureType::Texture2DArray || image.writable || image.sampled_layer_prefix) continue;
        const auto sampled = std::ranges::find_if(fragment, [&](const auto& binding) {
            return binding.descriptor_set == image.descriptor_set && binding.descriptor_binding == image.descriptor_binding &&
                binding.kind == MetalTessellationResourceKind::Texture;
        });
        if (sampled == fragment.end()) continue;
        const auto consumer = proofs.fragment.Lookup(ps.spirv, frag_hash,
            image.descriptor_set, image.descriptor_binding, ProveMetalSampledCubeSelector);
        if (!consumer) continue;
        const auto source = proofs.vertex.Lookup(vs.spirv, vert_hash,
            consumer->location, consumer->component, ProveMetalVertexByteSelector);
        if (!source) continue;
        const auto fetched = std::ranges::find_if(vertex, [&](const auto& binding) {
            return binding.descriptor_set == source->descriptor_set && binding.descriptor_binding == source->descriptor_binding &&
                binding.kind == MetalTessellationResourceKind::StorageBuffer && !binding.writable;
        });
        if (fetched != vertex.end()) {
            selectors.push_back({static_cast<std::size_t>(fetched - vertex.begin()),
                                 static_cast<std::size_t>(sampled - fragment.begin()), source->vertex_stride});
        }
    }
    return selectors;
}

} // namespace armgt
