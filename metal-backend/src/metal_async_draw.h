#pragma once

#include "armgt/metal_color_attachment.hpp"
#include "armgt/metal_graphics_pm4.hpp"
#include "armgt/metal_shader_selection.hpp"

#include <atomic>

namespace armgt {

// In preview mode an indexed mesh can miss its program on the first use
// of an offscreen target. Keep its load and clear operations in draw order.
// Leave clears, copies, UI, indirect draws and split depth surfaces alone.
inline bool IsDeferredMeshCandidate(const MetalGuestDraw& draw) {
    const auto& state = draw.state;
    const auto& depth = state.depth;
    const auto compare = (depth.control >> 4) & 7u;
    return state.primitive == 4u && draw.count > 6 && draw.indices && draw.indices->address &&
           draw.indices->capacity >= draw.count && !draw.indirect_args_address &&
           !state.geometry.streamout_config && !(state.color.info & kMetalColorFastClear) &&
           ((state.shaders.color_control >> 4) & 7u) == 1u &&
           state.Program(MetalGuestGraphicsStage::Vs).Address() &&
           state.Program(MetalGuestGraphicsStage::Ps).Address() &&
           (state.color_target_mask & 0xfu) && (state.color_export & 0xfu) && (state.color_export >> 4) &&
           !(depth.render_control & ~0x60u) && (depth.control & 6u) == 6u &&
           (compare == 1u || compare == 3u || compare == 4u || compare == 6u) &&
           (depth.z_info & 3u) && depth.z_read_base && depth.z_read_base == depth.z_write_base &&
           depth.stencil_read_base == depth.stencil_write_base;
}

// Shader selection may still succeed on a second pass, or after a serial
// fallback. Only fill holes in the final batch list. Both inputs are ordered.
inline void InsertDeferredTargetLoads(std::vector<MetalGraphicsBatch>& batches,
                                     std::span<const std::size_t> candidates) {
    if (candidates.empty()) return;
    std::vector<MetalGraphicsBatch> result;
    result.reserve(batches.size() + candidates.size());
    auto current = batches.begin();
    for (const auto index : candidates) {
        while (current != batches.end() && current->first_draw + current->draw_count <= index) {
            result.push_back(*current++);
        }
        if (current == batches.end() || current->first_draw > index) {
            result.push_back({index, 1, MetalGraphicsProgramKind::InitializeTargets, 0});
        }
    }
    result.insert(result.end(), current, batches.end());
    batches.swap(result);
}

// A fullscreen quad may build an HDR mip only once. Skipping it
// leaves later reads sampling the old allocation, even after compilation.
inline bool NeedsHdrProducer(const MetalGuestDraw& draw) {
    if (draw.count != 6 || !(draw.state.color_target_mask & draw.state.color_export & 0xfu)) return false;
    constexpr unsigned format16x4 = 12, number_float = 7;
    const auto& target = draw.state.ColorTarget(0);
    return target.IsBound() && ((target.info >> 2) & 31u) == format16x4 &&
           ((target.info >> 8) & 7u) == number_float;
}

// Set while GT7 photographs a car for a menu picture.
inline std::atomic<bool> g_taking_photo{false};

// The game reads some images on the CPU, once: liveries and thumbnails in large linear targets, and
// the point under the crosshair from a tiny position and normal target. A skipped draw would be saved
// to disk, or put a decal on the wrong side of the car, and nothing draws it again. It also paints a
// car's skin just once, when the car loads: the body, then its decals, into large square textures.
// It photographs a car in four tiles. Each is drawn as a normal frame, but copied into a 4K image and
// scaled down by plain full-screen quads just once.
inline bool DrawnOnce(const MetalGuestDraw& draw) {
    constexpr unsigned linear_aligned = 8, format16x4 = 12, format8x4 = 10, number_float = 7;
    constexpr unsigned triangle_strip = 5;
    if (g_taking_photo.load(std::memory_order_relaxed)) return true;
    const bool copy = draw.count == 4 && draw.state.primitive == triangle_strip && !(draw.state.depth.control & 4u);
    for (std::size_t slot = 0; slot < kMetalColorTargetCount; ++slot) {
        const auto& target = draw.state.ColorTarget(slot);
        if (!(draw.state.color_target_mask & draw.state.color_export & (0xfu << (slot * 4))) || !target.IsBound()) continue;
        const bool linear = (target.attrib & 31u) == linear_aligned;
        if (linear && ((target.slice & 0x3fffffu) + 1) * 64u > 16384u) return true;
        // The models fill a tiled image, and a quad copies it to a linear one for the CPU.
        const auto width = target.extent & 0xffffu, height = target.extent >> 16;
        if (width == height && width >= 1024) return true;
        if (copy && width >= 1920 && height >= 1080 && ((target.info >> 2) & 31u) == format8x4) return true;
        if ((linear || draw.count > 6) && width && height && width <= 32 && height <= 32 &&
            ((target.info >> 2) & 31u) == format16x4 && ((target.info >> 8) & 7u) == number_float) return true;
    }
    return false;
}

// A program miss occurs before raster preparation can encode a load or clear.
// Only skip geometry if all its destinations already have usable contents.
template <typename ColorReady, typename DepthReady>
bool CanDeferGraphicsProgram(const MetalGuestDraw& draw, const ColorReady& color_ready,
                             const DepthReady& depth_ready) {
    const auto& state = draw.state;
    const auto color_mode = (state.shaders.color_control >> 4) & 7u;
    if (NeedsHdrProducer(draw) || DrawnOnce(draw) || state.primitive == 17u || (draw.count < 6u && draw.count != 3u) ||
        color_mode == 2u || color_mode == 3u)
        return false;

    const bool small = draw.count <= 6u;
    const bool no_ps = !state.Program(MetalGuestGraphicsStage::Ps).Address();
    if (small && (state.primitive != 4u || color_mode != 1u || no_ps ||
                  (state.depth.render_control & 3u) != 0)) return false;
    const auto z_base = state.depth.z_write_base ? state.depth.z_write_base : state.depth.z_read_base;
    const bool has_depth = (state.depth.z_info & 3u) != 0;
    if ((!state.color_target_mask && !state.color_export) || (color_mode <= 1u && no_ps))
        return !small && has_depth && z_base && depth_ready(std::uint64_t{z_base} << 8);

    std::uint32_t first_color = 0;
    bool multiple = false;
    for (std::size_t slot = 0; slot < kMetalColorTargetCount; ++slot) {
        const auto mask = 0xfu << (slot * 4);
        if (!(state.color_target_mask & mask) || !(state.color_export & mask)) continue;
        const auto& color = state.ColorTarget(slot);
        if (!color.IsBound()) continue;
        if (!color_ready(std::uint64_t{color.base} << 8)) return false;
        if (!first_color) first_color = color.base;
        multiple |= color.base != first_color;
    }
    if (!first_color) return false;
    // A depth-tested, indexed mesh can have just one triangle, or use only
    // RT0 of a multi-output material. Preserve the first use of both depth
    // bases, fullscreen triangles and single-output UI quads.
    if (draw.count == 3u || (small && !multiple)) {
        const auto compare = (state.depth.control >> 4) & 7u;
        if (!draw.indices || !draw.indices->address || draw.indices->capacity < draw.count ||
            draw.indirect_args_address || !(state.color_export & 0xfu) || !(state.color_export >> 4) ||
            !(state.color_target_mask & 0xfu) || !has_depth || !(state.depth.control & 2u) ||
            (compare != 1u && compare != 3u && compare != 4u && compare != 6u)) return false;
        const auto read_base = state.depth.z_read_base ? state.depth.z_read_base : z_base;
        if (!read_base || !depth_ready(std::uint64_t{read_base} << 8)) return false;
        if (read_base == z_base) return true;
    }
    if (has_depth && (state.depth.control & 4u))
        return z_base && depth_ready(std::uint64_t{z_base} << 8);
    return true;
}

} // namespace armgt
