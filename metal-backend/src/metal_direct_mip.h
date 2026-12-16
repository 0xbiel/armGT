#pragma once

#include <armgt/metal_guest_texture.hpp>
#include <armgt/metal_direct_images.hpp>
#include <armgt/direct/compiler.hpp>

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>

namespace armgt::metal {

inline bool DirectMipViewEnabled() {
    static const bool enabled = [] {
        const auto* flag = std::getenv("ARMGT_DIRECT_MIP_VIEW");
        return flag && std::strcmp(flag, "1") == 0;
    }();
    return enabled;
}

// Implicit derivatives can select any visible level. Keep the entire
// reduction or material pyramid, including its tail and original swizzle.
inline bool DirectImplicitMipSample(const direct::FragmentInfo& info, std::size_t descriptor,
                                    const MetalDirectImageRequirement& req) {
    const auto& s = req.native;
    if (descriptor >= info.bindings.size() || s.width != 256 || s.height != 256 || req.array)
        return false;
    const auto encoding = (req.words[1] >> 20) & 1023u;
    const bool rg = s.format == MetalGuestTextureFormat::Rg16Float && s.levels == 9 &&
                    encoding == (5u | (7u << 6)) && (req.words[3] & 0xf1ffffffu) == 0x90e8002cu;
    const bool rgba = s.format == MetalGuestTextureFormat::Rgba8Unorm && s.levels == 4 &&
                      encoding == 10 && (req.words[3] & 0xf00ff000u) == 0x90030000u;
    if (!rg && !rgba) return false;
    const auto& b = info.bindings[descriptor];
    const auto& r = b.resource;
    if (b.metadata_only || r.kind != direct::ResourceKind::Image || r.word_count != 8) return false;
    const auto first = r.words[0];
    if (first.source != direct::WordSource::RootWord || first.root_sgpr >= 15 ||
        (first.root_sgpr & 1u) || first.value > 248) return false;
    for (unsigned j = 1; j < 8; ++j)
        if (r.words[j] != direct::ResourceWord{first.source, first.value + j, first.root_sgpr}) return false;
    bool seen = false;
    for (const auto& op : info.images) {
        if (op.resource != descriptor) continue;
        const auto& i = op.instruction;
        const bool mask = i.dmask == 3 || (rg ? i.dmask == 1 : i.dmask == 7);
        if (i.opcode != 32 || !mask || i.unorm || i.da || i.comparison ||
            !i.needs_sampler || i.tfe || i.r128 || i.lwe || (i.auxiliary_bit != rgba) || i.offset ||
            op.sampler >= info.bindings.size()) return false;
        seen = true;
    }
    return seen;
}

// A descriptor can name mip L alone while keeping the parent allocation's
// base address. Its visible storage starts at the decoded offset. Derive a
// separate view for each producer lookup, never change the descriptor used
// by preflight or infer the offset from dimensions alone.
[[nodiscard]] inline std::optional<MetalGuestTexture> DirectSampleMip(
        const MetalGuestTexture& image, std::size_t index = 0) {
    if (image.type != MetalGuestTextureType::Texture2D || image.sample_count != 1 ||
        image.layers != 1 || image.guest_first_layer || image.min_lod_fixed ||
        !IsAddressableMetalGuestTexture(image.address) || IsSparsePrtLayout(image.layout) ||
        index >= image.mips.size()) return std::nullopt;
    auto mip = image.mips[index];
    const auto layout = image.MipLayout(mip);
    const auto available = kLiverpoolGpuAddressLimit - image.address;
    if (IsSparsePrtLayout(layout) || !mip.width || !mip.height || mip.depth != 1 ||
        !mip.pitch_blocks || mip.guest_offset >= available || !mip.guest_slice_bytes ||
        mip.guest_slice_bytes > available - mip.guest_offset ||
        image.GuestLayerBytes(mip) != mip.guest_slice_bytes) return std::nullopt;
    const auto address = image.address + mip.guest_offset;
    mip.guest_offset = 0;
    mip.storage_layout.reset();
    return MetalGuestTexture{image.format, image.type, layout, address, image.swizzle,
                             {mip}, 1, image.repack_11_11_10};
}

} // namespace armgt::metal
