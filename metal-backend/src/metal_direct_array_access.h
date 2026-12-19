#pragma once

#include <armgt/metal_guest_texture.hpp>
#include <armgt/metal_direct_images.hpp>
#include <armgt/direct/compiler.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace armgt::metal {

inline bool DirectArrayAccess(const direct::FragmentInfo& info, std::size_t descriptor,
                              const MetalDirectImageRequirement& req) {
    if (descriptor >= info.bindings.size()) return false;
    const auto& b = info.bindings[descriptor];
    if (b.metadata_only || b.resource.kind != direct::ResourceKind::Image || b.resource.word_count != 8)
        return false;
    const auto first = b.resource.words[0];
    const bool root = first.source == direct::WordSource::RootWord;
    const bool post = root && first.root_sgpr == 12 && first.value == 24 &&
        !req.first_layer && req.backing_layers == 2 && req.native.layers == 2 &&
        req.native.levels == 1 && req.native.format == MetalGuestTextureFormat::Rg11b10Float;
    if (root && !post) {
        // Reflection pass: a complete T# in the same 32-dword table as
        // the depth views. The plan still validates the original binding.
        if (first.root_sgpr != 12 || (first.value != 0 && first.value != 24) ||
            req.native.width != 256 || req.native.height != 256 ||
            req.first_layer >= 6 || req.backing_layers != 6 - req.first_layer) return false;
    }
    if (!root && first != direct::ResourceWord{direct::WordSource::UserSGPR, 0}) return false;
    for (unsigned j = 1; j < 8; ++j)
        if (b.resource.words[j] != direct::ResourceWord{first.source, first.value + j, first.root_sgpr})
            return false;
    // A DA=0 sample_lz uses view-relative layer zero like image_load.
    // Keep every visible layer in the snapshot; no sibling is inferred.
    unsigned loads = 0, samples = 0;
    for (const auto& op : info.images) {
        if (op.resource != descriptor) continue;
        const auto& i = op.instruction;
        if (i.unorm || i.da || i.tfe || i.r128 || i.lwe || i.comparison || i.offset || i.auxiliary_bit)
            return false;
        // A post-process pair uses implicit derivatives, not SAMPLE_LZ.
        // With a single mip and DA=0 this still only reads slice zero.
        if (!post && !i.opcode && i.dmask == 7 && !i.needs_sampler && op.sampler == direct::kNoResource) {
            ++loads;
        } else if (i.opcode == (post ? 32u : 39u) && (i.dmask == 7 || (!post && i.dmask == 15)) &&
                   i.needs_sampler &&
                   op.sampler < info.bindings.size() && !req.lod_warning && !req.sparse_depth_status) {
            ++samples;
        } else return false;
    }
    return (!root && loads == 1 && !samples) || (!loads && samples);
}

inline bool DirectArrayLoad(const direct::FragmentInfo& info, std::size_t descriptor,
                            const MetalDirectImageRequirement& req) {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_ARRAY_COLOR");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    if (!enabled || descriptor >= info.bindings.size() || req.prt || req.status || req.array ||
        req.comparison || req.first_cube_only || req.backing != MetalGuestTextureType::Texture2DArray ||
        req.native.kind != direct::ImageKind::D2Array || req.native.scalar != direct::ImageScalar::Float ||
        req.native.format != MetalGuestTextureFormat::Rg11b10Float || req.native.levels != 1 ||
        req.native.depth != 1 || req.native.samples != 1 || req.native.layers != req.backing_layers ||
        !req.backing_layers || req.first_layer >= 6 || req.backing_layers > 6 - req.first_layer ||
        (req.words[3] >> 28) != 13 || ((req.words[3] >> 12) & 255) || (req.words[4] & 8191) >= 6)
        return false;
    return DirectArrayAccess(info, descriptor, req);
}
} // namespace armgt::metal
