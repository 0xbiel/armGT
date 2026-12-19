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

// The indexed surface hull reads one R32F hierarchy via IMAGE_LOAD_MIP.
// This is a color pyramid, not a reinterpretation of a depth attachment.
// Its two root offsets are part of the independently verified hull ABIs.
inline bool DirectSurfaceMipSample(const direct::FragmentInfo& info, std::size_t descriptor,
                                   const MetalDirectImageRequirement& req) {
    const auto& s = req.native;
    if (descriptor || info.bindings.size() != 1 || info.images.size() != 1 ||
        req.array || req.comparison || req.status || req.lod_warning || req.prt || req.sparse_depth_status ||
        req.first_cube_only || req.first_layer || req.backing_layers != 1 ||
        req.backing != MetalGuestTextureType::Texture2D || s.kind != direct::ImageKind::D2 ||
        s.scalar != direct::ImageScalar::Float || s.format != MetalGuestTextureFormat::R32Float ||
        s.width != 512 || s.height != 256 || s.depth != 1 || s.samples != 1 || s.layers != 1 || s.levels != 10)
        return false;
    const auto& w = req.words;
    if ((w[1] & 0xffffff00u) != 0x1c400000u || (w[2] & 0x0fffffffu) != (511u | (255u << 14)) ||
        w[3] != 0x96890004u || w[4] != (511u << 13) || w[5] || w[6] || w[7]) return false;
    const auto& b = info.bindings.front();
    const auto& r = b.resource;
    const auto root = r.words[0].value;
    if (b.metadata_only || b.slot || r.kind != direct::ResourceKind::Image || r.word_count != 8 ||
        (root != 264 && root != 268 && root != 280 && root != 284 && root != 288 && root != 292)) return false;
    for (unsigned j = 0; j < 8; ++j)
        if (r.words[j] != direct::ResourceWord{direct::WordSource::RootWord, root + j, 0}) return false;
    const auto& op = info.images.front();
    const auto& i = op.instruction;
    return op.resource == descriptor && op.sampler == direct::kNoResource &&
           i.opcode == 1 && i.dmask == 1 && !i.da && !i.unorm && !i.needs_sampler &&
           !i.comparison && !i.tfe && !i.lwe && !i.auxiliary_bit && !i.r128 && !i.offset;
}

// A root-table descriptor must name a complete, proven pyramid. Keep every
// level and the original swizzle even when the shader requests LOD zero:
// aliases at the tail must not silently select the wrong backing.
inline bool DirectRootMipSample(const direct::FragmentInfo& info, std::size_t descriptor,
                                const MetalDirectImageRequirement& req) {
    const auto& s = req.native;
    if (descriptor >= info.bindings.size() || req.array)
        return false;
    const auto encoding = (req.words[1] >> 20) & 1023u;
    // The small reduction pyramid has seven levels rather than nine.
    // Match the descriptor's last mip to the full extent in either case.
    const bool rg_size = (s.levels == 7 && s.width == 64 && s.height == 64) ||
                         (s.levels == 9 && ((s.width == 256 && (s.height == 256 || s.height == 128)) ||
                                            (s.width == 360 && s.height == 203)));
    const bool rg = s.format == MetalGuestTextureFormat::Rg16Float && rg_size &&
                    encoding == (5u | (7u << 6)) &&
                    (req.words[3] & 0xf1ffffffu) == (0x90e0002cu | ((s.levels - 1u) << 16));
    const bool rgba = s.format == MetalGuestTextureFormat::Rgba8Unorm && s.levels == 4 &&
                      s.width == 256 && s.height == 256 &&
                      encoding == 10 && (req.words[3] & 0xf00ff000u) == 0x90030000u;
    const bool srgb_shape = (s.levels == 9 && ((s.width == 256 && s.height == 128) || (s.width == 360 && s.height == 203))) ||
                            (s.levels == 4 && s.width == 512 && s.height == 512);
    const bool srgb = s.format == MetalGuestTextureFormat::Rgba8Srgb && srgb_shape &&
                      encoding == (10u | (9u << 6)) &&
                      (req.words[3] & 0xf00ff000u) == (0x90000000u | ((s.levels - 1u) << 16));
    const bool hdr = s.format == MetalGuestTextureFormat::Rgba16Float && s.levels == 10 &&
                     s.width == 512 && s.height == 256 &&
                     encoding == (12u | (7u << 6)) && (req.words[3] & 0xf00ff000u) == 0x90090000u;
    if (!rg && !rgba && !srgb && !hdr) return false;
    const auto& b = info.bindings[descriptor];
    const auto& r = b.resource;
    if (b.metadata_only || r.kind != direct::ResourceKind::Image || r.word_count != 8)
        return false;
    const auto first = r.words[0];
    const unsigned max_root = srgb ? 504u : 248u;
    if (first.source != direct::WordSource::RootWord || first.root_sgpr >= 15 ||
        (first.root_sgpr & 1u) || first.value > max_root)
        return false;
    for (unsigned j = 1; j < 8; ++j)
        if (r.words[j] != direct::ResourceWord{first.source, first.value + j, first.root_sgpr})
            return false;
    bool seen = false;
    for (const auto& op : info.images) {
        if (op.resource != descriptor) continue;
        const auto& i = op.instruction;
        // The HDR chain is retained whole (base 0, last 9), so an explicit
        // LOD and the level count (GET_RESINFO, dmask 8) both see the same
        // ten levels as the guest. Home water foam samples LZ, L and RESINFO.
        if (hdr && i.opcode == 14) {
            if (i.dmask != 8 || i.da || i.tfe || i.lwe || i.r128 || i.comparison) return false;
            continue;
        }
        const bool allowed = hdr ? (i.opcode == 39 || i.opcode == 36) && i.dmask == 7
                                 : srgb ? (i.opcode == 32 || i.opcode == 36 || i.opcode == 39) &&
                                          (i.dmask == 1 || i.dmask == 3 || i.dmask == 7 || i.dmask == 15)
                                 : i.opcode == 32 && (i.dmask == 3 || i.dmask == (rg ? 1 : 7));
        if (!allowed || i.unorm || i.da || i.comparison ||
            !i.needs_sampler || i.tfe || i.r128 || i.lwe || (!srgb && i.auxiliary_bit != rgba) || i.offset ||
            op.sampler >= info.bindings.size())
            return false;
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
