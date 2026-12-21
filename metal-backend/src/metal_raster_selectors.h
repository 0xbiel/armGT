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

// Everything a proof reads from the verified profiles. A compile worker can own
// this copy while the render thread keeps appending profiles.
struct RasterCubeProofInputs {
    struct Image { std::uint32_t descriptor_set, descriptor_binding; };
    MetalShaderWords vertex, fragment;
    std::uint64_t vertex_hash = 0, fragment_hash = 0;
    std::vector<Image> images;

    RasterCubeProofInputs() = default;
    explicit RasterCubeProofInputs(const MetalVerifiedRasterPrograms& programs) {
        if (!programs.fragment) return;
        for (const auto& image : programs.fragment->images) {
            if (image.type != MetalGuestTextureType::Texture2DArray || image.writable || image.sampled_layer_prefix) continue;
            images.push_back({image.descriptor_set, image.descriptor_binding});
        }
        if (images.empty()) return;
        const auto& ps = programs.fragment->program;
        const auto& vs = programs.vertex.program;
        vertex = vs.spirv;
        fragment = ps.spirv;
        vertex_hash = vs.orb_hash.value_or(vs.spirv.Hash());
        fragment_hash = ps.orb_hash.value_or(ps.spirv.Hash());
    }
};

inline std::vector<RasterCubeSelector> ProveRasterCubeSelectors(
    const RasterCubeProofInputs& input, const MetalRasterPipeline& pipeline, RasterSelectorProofs& fallback) {
    std::vector<RasterCubeSelector> selectors;
    if (input.images.empty()) return selectors;
    auto& proofs = pipeline.SelectorProofs(fallback);
    const auto fragment = pipeline.FragmentBindings();
    const auto vertex = pipeline.VertexBindings();
    for (const auto& image : input.images) {
        const auto sampled = std::ranges::find_if(fragment, [&](const auto& binding) {
            return binding.descriptor_set == image.descriptor_set && binding.descriptor_binding == image.descriptor_binding &&
                binding.kind == MetalTessellationResourceKind::Texture;
        });
        if (sampled == fragment.end()) continue;
        const auto consumer = proofs.fragment.Lookup(input.fragment, input.fragment_hash,
            image.descriptor_set, image.descriptor_binding, ProveMetalSampledCubeSelector);
        if (!consumer) continue;
        const auto source = proofs.vertex.Lookup(input.vertex, input.vertex_hash,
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

inline std::vector<RasterCubeSelector> ProveRasterCubeSelectors(
    const MetalVerifiedRasterPrograms& programs, const MetalRasterPipeline& pipeline, RasterSelectorProofs& fallback) {
    return ProveRasterCubeSelectors(RasterCubeProofInputs(programs), pipeline, fallback);
}

} // namespace armgt
