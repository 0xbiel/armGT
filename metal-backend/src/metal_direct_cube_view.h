#pragma once

#include "metal_direct_cube.h"
#include "metal_direct_reflection_atlas.h"
#include <armgt/metal_direct_images.hpp>
#include <armgt/guest_memory_map.hpp>
#include <algorithm>
#include <array>
#include <bit>

namespace armgt::metal {

enum class AtlasCoverage : std::uint8_t { Cpu, Mixed, Gpu };

// These sorted and coalesced spans are the map's exact GPU-owned byte
// ranges clipped to the atlas. The query must lie inside that atlas.
inline AtlasCoverage AtlasCoverageAt(std::span<const GuestMemoryRange> gpu, GuestMemoryRange read) {
    if (!read.size || read.size>UINT64_MAX-read.address) return AtlasCoverage::Cpu;
    const auto after=std::ranges::upper_bound(gpu,read.address,{},&GuestMemoryRange::address);
    if (after!=gpu.begin()) {
        const auto& prior=*std::prev(after);
        const auto offset=read.address-prior.address;
        if (offset<prior.size)
            return read.size<=prior.size-offset ? AtlasCoverage::Gpu : AtlasCoverage::Mixed;
    }
    return after!=gpu.end() && after->address-read.address<read.size ?
        AtlasCoverage::Mixed : AtlasCoverage::Cpu;
}

// A previous-bounce irradiance atlas has a single unpadded level. Like the
// multi-level reflection atlas, it can have a different writer per cube.
inline bool DirectMixedIrradianceAtlas(const MetalGuestTexture& image) noexcept {
    if (!MetalDirectCubeBacking(image) || !image.repack_11_11_10 || image.guest_first_layer ||
        image.mips.size() != 1 || !image.address) return false;
    const auto& m = image.mips.front();
    return DirectIrradianceCompanion(m.width, 1, image.layers / 6) && !m.guest_offset &&
           m.pitch_blocks == 32 && image.GuestLayerBytes(m) == 32 * 32 * 4 &&
           image.GuestReadBytes() == std::uint64_t{image.layers} * 32 * 32 * 4;
}

// View and allocation proof shared by sampling and the retained GPU
// producer checks. A valid view alone never makes a stale source readable.
struct DirectCubeView {
    static constexpr unsigned kMaxLevels = 9, kFaces = 6;
    struct Shape {
        unsigned side, levels;
        bool reverse, padded;
    };
    MetalDirectImageRequirement req;
    MetalGuestTexture image; // Only visible faces. Keep the original padded mip offsets.
    unsigned levels{};
    std::size_t snapshot_limit = 4u << 20;

    // The full-size weather kernel projects one face at a time. Restrict
    // sub-cube producer resolution to this shape: other cubemap writers
    // must continue to prove complete, six-face ownership.
    [[nodiscard]] unsigned OwnerUnit() const noexcept {
        return levels == 1 && image.layers == kFaces && image.repack_11_11_10 &&
               req.native.width == 256 && req.native.height == 256 ? 1u : kFaces;
    }

    // A non-array sample of an atlas reads exactly one cube, even if
    // the guest view spans many more. The complete mip range remains
    // subject to mapping, alias and target checks; only the six proven
    // faces enter the detached upload. Never read a mixed GPU/CPU face.
    [[nodiscard]] bool CpuPrefixWithGpuTail(const auto& written) const {
        const unsigned cubes = (req.words[4] & 8191u) + 1u;
        const bool supported_multi =
            FindDirectReflectionAtlas(req.native.width, levels, cubes).has_value() ||
            (image.repack_11_11_10 && DirectIrradianceCompanion(req.native.width, levels, cubes)) ||
            (!image.repack_11_11_10 && cubes == 3u && (req.native.width == 256u || req.native.width == 32u));
        if (!req.first_cube_only || req.UploadLayers() != kFaces ||
            image.layers != kFaces || req.backing_layers <= kFaces || !levels ||
            image.mips.size() != levels || !supported_multi) return false;
        bool tail = false;
        for (const auto& mip : image.mips) {
            const auto stride = image.GuestLayerBytes(mip);
            if (!stride || mip.guest_offset >= req.guest_bytes ||
                stride > (req.guest_bytes - mip.guest_offset) / req.backing_layers) return false;
            const auto first = image.address + mip.guest_offset;
            if (written(first, kFaces * stride)) return false;
            if (written(first + kFaces * stride, (req.backing_layers - kFaces) * stride))
                tail = true;
        }
        return tail;
    }

    bool Describe(const MetalDirectImageRequirement& input) {
        using K = direct::ImageKind;
        constexpr std::array<Shape, 8> kShapes{{
            {256, 1, true, false},  // 256^2 BGR1 weather sky, including its half-width view
            {256, 9, false, true},  // 256^2 9-mip RGB1 reflection cube (1 or 3 cubes)
            {32, 1, false, false},  // 32^2 1-mip RGB1 diffuse/irradiance cube (1 or 3 cubes)
            {64, 7, true, true},    // 64^2 7-mip BGR1 filtered sky cube
            {32, 1, true, false},   // 32^2 1-mip BGR1 diffuse sky irradiance cube
            {128, 8, true, true},   // 128^2 8-mip BGR1 sky cube
            {64, 2, true, true},    // 64^2 2-mip BGR1 sky/convolve cube
            {64, 1, true, false},   // 64^2 1-mip BGR1 sky/cloud cube
        }};
        const auto& w = input.words;
        const auto& s = input.native;
        if (s.kind != K::Cube && s.kind != K::CubeArray) return false;
        if (s.kind == K::Cube && (input.array || input.first_cube_only)) return false;
        if (s.kind == K::CubeArray && (input.array == input.first_cube_only)) return false;
        // DA=0 specializes the visible view to one cube, not the physical
        // array. Decode all original bounds and mip offsets even in that case.
        const auto cubes = input.array ? s.layers : (w[4] & 8191u) + 1u;
        const auto atlas = metal::FindDirectReflectionAtlas(s.width, s.levels, cubes);
        const bool full_atlas = atlas && input.array;
        // A DA=0 sample selects cube zero *of the view*. That view may
        // describe exactly six faces (Cube), or a suffix of the allocation
        // (CubeArray). Neither rebases the physical mip chain. The decoder
        // already includes the first visible face in each mip's offset.
        if (atlas) {
            if ((full_atlas && input.first_layer) || input.first_layer >= atlas->Faces()) return false;
            const auto remaining = atlas->Faces() - input.first_layer;
            const auto visible = s.kind == K::Cube ? kFaces : remaining;
            if (visible > remaining || input.backing_layers != visible ||
                (w[4] & 8191u) != atlas->cubes - 1 ||
                (w[5] & 0x3ffffffu) != (((input.first_layer + visible - 1) << 13) | input.first_layer) ||
                MetalGuestArrayBackingLayers(w) != atlas->BackingLayers()) return false;
        }
        // Irradiance companions are unpadded. DA=0 selects six faces of a
        // suffix; DA=1 indexes the whole array and must prove every face.
        const bool companion = !atlas && s.kind == K::CubeArray &&
                               DirectIrradianceCompanion(s.width, s.levels, cubes);
        if (companion) {
            const unsigned faces = cubes * kFaces;
            if (input.first_layer >= faces || (input.array && input.first_layer) ||
                (w[4] & 8191u) != cubes - 1) return false;
            const unsigned visible = faces - input.first_layer;
            if (input.backing_layers != visible ||
                (w[5] & 0x3ffffffu) != (((input.first_layer + visible - 1) << 13) | input.first_layer) ||
                MetalGuestArrayBackingLayers(w) != faces) return false;
        }
        // A one-element CubeArray is also a legal DA=1 view (Home sky).
        if (input.array && !full_atlas && !companion && s.layers != 1) return false;
        if (input.prt || input.comparison || input.sparse_depth_status ||
            input.status || input.lod_warning || input.UploadLayers() != (input.array ? cubes * kFaces : kFaces) ||
            input.backing != MetalGuestTextureType::Texture2DArray ||
            s.format != MetalGuestTextureFormat::Rg11b10Float || s.scalar != direct::ImageScalar::Float ||
            s.samples != 1 || (!input.array && s.layers != 1) || s.depth != 1 ||
            (w[3] >> 28) != 11 || input.first_layer % kFaces ||
            !input.address || input.address >= kLiverpoolGpuAddressLimit ||
            input.guest_bytes > kLiverpoolGpuAddressLimit - input.address) return false;
        const auto shape = std::ranges::find_if(kShapes, [&](const Shape& c) {
            if (s.width != c.side || s.height != c.side || s.levels != c.levels) return false;
            const unsigned data = c.reverse ? 7u : 6u;
            const unsigned selectors = c.reverse ? 0x32eu : 0x3acu;
            const unsigned expected_w3 = (c.padded ? (1u << 25) : 0u) | (13u << 20) |
                                         ((c.levels - 1u) << 16) | selectors;
            const unsigned cubes_m1 = w[4] & 8191u;
            return ((w[1] >> 20) & 1023u) == (data | (7u << 6)) &&
                   (w[3] & 0x3ffffffu) == expected_w3 &&
                   ((atlas && c.reverse) || (companion && c.reverse && !c.padded) ||
                    cubes_m1 == 0 || (!c.reverse && cubes_m1 == 2));
        });
        if (shape == kShapes.end() || shape->levels > kMaxLevels) return false;
        bool oversized = false;
        auto* decoded = DecodeMetalGuestTextureCached(w, s.format, input.backing, &oversized);
        if (!decoded || oversized || decoded->format != s.format || decoded->type != input.backing ||
            decoded->address != input.address || decoded->GuestReadBytes() != input.guest_bytes ||
            decoded->layout != MetalGuestTextureLayout::Thin1D || decoded->sample_count != 1 ||
            decoded->guest_first_layer != input.first_layer || decoded->layers != input.backing_layers ||
            decoded->repack_11_11_10 != shape->reverse || decoded->min_lod_fixed ||
            decoded->swizzle != s.swizzle || decoded->mips.size() != shape->levels ||
            decoded->layers < kFaces || !MetalDirectCubeBacking(*decoded)) return false;
        req = input;
        image = *decoded;
        image.layers = input.UploadLayers();
        levels = shape->levels;
        snapshot_limit = full_atlas ? atlas->max_snapshot_bytes : (4u << 20);
        // Metal charges allocation granularity, not just logical face bytes.
        // Bound by the companion atlas class (4 or 8 MiB), without padding
        // the guest layout or exposing extra faces to the shader.
        if (companion && input.array) snapshot_limit = std::bit_ceil(cubes * kFaces) * 32u * 32u * 4u;
        for (unsigned i = 0; i < levels; ++i) {
            const auto& m = image.mips[i];
            const unsigned side = shape->side >> i;
            const auto layer = image.GuestLayerBytes(m);
            const bool weather_pitch = shape->reverse && shape->side == 256 && levels == 1 &&
                                       m.pitch_blocks == 512;
            if (m.width != side || m.height != side || m.depth != 1 ||
                (!weather_pitch && m.pitch_blocks != std::max(side, 8u)) ||
                image.MipLayout(m) != image.layout ||
                !layer || m.guest_offset >= req.guest_bytes ||
                layer > (req.guest_bytes - m.guest_offset) / req.backing_layers) return false;
        }
        return true;
    }
};

} // namespace armgt::metal
