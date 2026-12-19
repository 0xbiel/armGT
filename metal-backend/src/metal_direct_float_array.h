#pragma once
// Included inside armgt after DirectMetalBackend::Impl is complete.
namespace metal {
inline bool DirectFloatArrayEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_FLOAT_ARRAY");
        return flag && !std::strcmp(flag, "1");
    }();
    return enabled;
}

// DA=0 in an ordinary image_load addresses view-relative slice zero in
// both Direct emitters. No other access, size query or sampler may observe
// a missing sibling. Keep a typed D2Array and the original base slice.
inline std::optional<MetalDirectImageRequirement> DirectFloatArrayLayer(
        const direct::FragmentInfo& info, std::size_t binding, const MetalDirectImageRequirement& req) {
    const auto& s = req.native;
    const auto first = req.first_layer;
    const bool valid_side = s.width == s.height && (s.width == 64 || s.width == 128 || s.width == 256);
    if (binding >= info.bindings.size() || req.array || req.prt || req.status || req.lod_warning ||
        req.comparison || req.sparse_depth_status || req.first_cube_only ||
        req.backing != MetalGuestTextureType::Texture2DArray || s.kind != direct::ImageKind::D2Array ||
        s.format != MetalGuestTextureFormat::R32Float || s.scalar != direct::ImageScalar::Float ||
        !valid_side || s.depth != 1 || s.levels != 1 || s.samples != 1 ||
        first >= 6 || s.layers != 6 - first || req.backing_layers != s.layers ||
        (req.words[3] >> 28) != 13 || (req.words[3] & 0x01fff000u) ||
        req.words[4] != (((s.width - 1u) << 13) | 5u) || req.words[5] != ((5u << 13) | first))
        return {};
    const std::uint64_t stride = std::uint64_t{s.width} * s.height * sizeof(float);
    if (req.guest_bytes != 6 * stride || req.address > kLiverpoolGpuAddressLimit - req.guest_bytes)
        return {};
    const auto& descriptor = info.bindings[binding];
    if (descriptor.metadata_only || descriptor.resource.kind != direct::ResourceKind::Image ||
        descriptor.resource.word_count != 8) return {};
    unsigned loads = 0;
    for (const auto& op : info.images) {
        if (op.resource != binding) continue;
        const auto& i = op.instruction;
        if (i.opcode || i.da || i.dmask != 1 || i.unorm || i.auxiliary_bit || i.comparison || i.tfe ||
            i.r128 || i.lwe || i.needs_sampler || i.offset || op.sampler != direct::kNoResource) return {};
        ++loads;
    }
    if (!loads) return {};
    auto projected = req;
    projected.words[5] = first | (first << 13);
    projected.guest_bytes = (first + 1) * stride;
    projected.native.layers = projected.backing_layers = 1;
    return projected;
}
} // namespace metal
