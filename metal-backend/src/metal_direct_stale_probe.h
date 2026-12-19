#pragma once

#include "armgt/guest_memory_map.hpp"
#include "armgt/metal_direct_images.hpp"
#include "metal_direct_buffers.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <mutex>

namespace armgt::metal::stale_probe {

// Diagnostics only: deduplicate by public shape and flags. No guest reads,
// GPU work, identities, guest addresses or descriptor words in the output.
template<std::size_t Limit, class Shape>
bool First(const Shape& shape) {
    static std::mutex mutex;
    static std::array<Shape, Limit> seen{};
    static std::size_t used{};
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock || used == Limit) return false;
    for (std::size_t i = 0; i < used; ++i)
        if (seen[i] == shape) return false;
    seen[used++] = shape;
    return true;
}

inline void Region(std::size_t words, const MetalDirectImageRequirement& req, const MetalColorSurface& color) {
    const auto image = DecodeMetalGuestTexture(req.words, req.native.format, req.backing);
    if (!image || image->mips.size() != 1) return;
    const auto& mip = image->mips.front();
    const std::array key{unsigned(words), mip.width, mip.height, mip.pitch_blocks, unsigned(image->layout),
        unsigned(image->repack_11_11_10), color.width, color.height, color.pitch, unsigned(color.tile_mode_index),
        unsigned(color.encoding), unsigned(color.repack_11_11_10), unsigned(color.GuestSliceBytes() == mip.guest_slice_bytes)};
    if (First<32>(key))
        std::fprintf(stderr, "[armgt-direct-region] ps_words=%u size=%ux%u pitch=%u layout=%u repack=%u "
            "source=%ux%u source_pitch=%u tile=%u encoding=%u source_repack=%u same_span=%u\n",
            key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], key[8], key[9], key[10], key[11], key[12]);
}

template<class Frame, class Samples>
void Material(const GuestMemoryMap& memory, const Frame& frame, const Samples& s,
              const DirectBufferUpload& ps, std::size_t words, const MetalGuestDraw& draw) {
    const auto& state = draw.state;
    if (state.primitive != 4 || !ps.images || (state.color.extent != (1920u | (1080u << 16)) &&
        state.color.extent != (480u | (270u << 16)) && state.color.extent != (60u | (32u << 16)))) return;
    const auto now = memory.RendererWriteSequence();
    const auto delta = now - s.writes;
    std::vector<GuestMemoryRange> changes;
    auto cursor = s.writes;
    const bool complete = delta <= 128 && memory.RendererWritesSince(cursor, changes) && cursor == now;
    unsigned colors = 0, depth = 0, constants = 0, roots = 0, compute = 0, cubes = 0;
    for (const auto& r : changes) {
        colors += frame.OverlapsColor(r.address, r.size);
        depth += frame.OverlapsDepth(r.address, r.size);
    }
    for (const auto& r : ps.images->resources) {
        if (r.byte_length && memory.WrittenSince(s.writes, {r.address, r.byte_length})) ++constants;
        roots += r.provenance.kind == direct::ResourceKind::RootMemory;
    }
    for (const auto& read : s.compute) compute += memory.WrittenSince(s.writes, read.range);
    for (const auto& cube : s.cubes)
        cubes += memory.WrittenSince(s.writes, {cube->req.address, cube->req.guest_bytes});
    const std::array key{unsigned(words), unsigned(std::min<std::uint64_t>(delta, 129)),
        unsigned(s.mapping != memory.MappingGeneration()), unsigned(s.command != frame.command_id),
        unsigned(complete), colors, depth, constants, roots, unsigned(ps.views.size()),
        unsigned(s.compute.size()), compute, unsigned(s.cubes.size()), cubes, unsigned(bool(draw.indices))};
    if (!First<96>(key)) return;
    std::fprintf(stderr, "[armgt-direct-material-stale] ps_words=%u write_delta=%u mapping_changed=%u "
        "command_changed=%u complete=%u color_writes=%u depth_writes=%u buffer_writes=%u roots=%u views=%u "
        "compute=%u compute_writes=%u cubes=%u cube_writes=%u indexed=%u\n",
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], key[8], key[9], key[10], key[11], key[12], key[13], key[14]);
    for (std::size_t i = 0; i < s.textures.size() && i < ps.images->resources.size(); ++i) {
        auto texture = s.textures[i];
        if (!texture) continue;
        const std::array shape{unsigned(words), ps.images->resources[i].slot, unsigned(texture.textureType),
            unsigned(texture.pixelFormat), unsigned(texture.width), unsigned(texture.height), unsigned(texture.depth),
            unsigned(texture.arrayLength), unsigned(texture.mipmapLevelCount), unsigned(texture.isSparse)};
        if (First<256>(shape))
            std::fprintf(stderr, "[armgt-direct-material-image] ps_words=%u slot=%u type=%u format=%u "
                "size=%ux%ux%u layers=%u levels=%u sparse=%u\n", shape[0], shape[1], shape[2], shape[3],
                shape[4], shape[5], shape[6], shape[7], shape[8], shape[9]);
    }
}

} // namespace armgt::metal::stale_probe
