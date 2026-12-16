#include "armgt/metal_draw_geometry.hpp"

#include "armgt/metal_graphics_pm4.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace armgt {
namespace {

constexpr auto kMaxShaderIndex = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kPatchPrimitive = 9;
constexpr std::uint32_t kLsHsStages = 0x45;
constexpr std::uint32_t kMaxPatchControlPoints = 32;

bool IndexRangeFits(std::uint32_t count, std::uint32_t stride, std::uint64_t offset,
                    std::uint64_t buffer_size) {
    return stride != 0 && offset % stride == 0 && offset <= buffer_size &&
           count <= (buffer_size - offset) / stride;
}

std::optional<MetalGuestPatchGeometry::VertexSource> PrepareVertexSource(const MetalGuestDraw& guest,
                                                                       std::string& error) {
    constexpr std::uint32_t neo_draw_flags = 0xe0000000u;
    if ((guest.initiator & ~neo_draw_flags) != (guest.indices ? 0u : 2u)) {
        error = "Unsupported PM4 draw initiator";
        return std::nullopt;
    }

    const auto vertex_offset = guest.state.index_offset;
    if (!guest.indices) {
        if (std::uint64_t{vertex_offset} + guest.count - 1 > kMaxShaderIndex) {
            error = "Non-indexed draw exceeds the 32-bit vertex range";
            return std::nullopt;
        }
        return vertex_offset;
    }

    const auto& indices = *guest.indices;
    if (guest.state.index_type > 1 || guest.state.primitive_restart != 0) {
        error = "Metal indexed draws require unswapped 16-bit or 32-bit indices without restart";
        return std::nullopt;
    }
    const auto format = guest.state.index_type == 0 ? MetalIndexFormat::Uint16 : MetalIndexFormat::Uint32;
    const auto stride = MetalIndexElementBytes(format);
    const auto offset = std::uint64_t{indices.first_index} * stride;
    const auto size = std::uint64_t{guest.count} * stride;
    constexpr auto address_limit = std::uint64_t{1} << 40;
    if (indices.address == 0 || indices.address % stride != 0 || indices.address >= address_limit ||
        offset + size > address_limit - indices.address ||
        !IndexRangeFits(guest.count, stride, offset, std::uint64_t{indices.capacity} * stride)) {
        error = "PM4 index range exceeds the aligned guest index buffer";
        return std::nullopt;
    }
    return MetalGuestPatchIndexBuffer{
        format, std::bit_cast<std::int32_t>(vertex_offset), indices.address + offset, size,
    };
}

} // namespace

MetalRasterFaceState DecodeMetalRasterFaceState(std::uint32_t primitive, std::uint32_t polygon_control) {
    MetalRasterFaceState faces{.clockwise = (polygon_control & 4u) != 0};
    switch (primitive) {
    case 4: // Triangle list
    case 5: // Triangle fan
    case 6: // Triangle strip
    case 9: // Patches
    case 12: // Triangle list with adjacency
    case 13: // Triangle strip with adjacency
    case 19: // Quad list
    case 20: // Quad strip
    case 21: // Polygon
        faces.cull = static_cast<MetalFaceCull>(polygon_control & 3u);
        break;
    default:
        // Points, lines, and screen-aligned rectangles bypass face culling.
        break;
    }
    return faces;
}

bool ValidPrimitiveCount(MetalPrimitiveTopology topology, std::uint32_t count) {
    switch (topology) {
    case MetalPrimitiveTopology::PointList:
        return count >= 1;
    case MetalPrimitiveTopology::LineList:
        return count >= 2 && count % 2 == 0;
    case MetalPrimitiveTopology::LineStrip:
        return count >= 2;
    case MetalPrimitiveTopology::TriangleList:
        return count >= 3 && count % 3 == 0;
    case MetalPrimitiveTopology::TriangleStrip:
        return count >= 3;
    case MetalPrimitiveTopology::TriangleFan:
        return count >= 3;
    case MetalPrimitiveTopology::QuadList:
        return count >= 4 && count % 4 == 0;
    case MetalPrimitiveTopology::LineLoop:
        return count >= 2;
    }
    return false;
}

bool MetalIndexRangeFits(const MetalIndexedTriangles& draw, std::uint64_t offset,
                         std::uint64_t buffer_size) {
    return ValidPrimitiveCount(draw.topology, draw.count) && draw.instance_count != 0 &&
           IndexRangeFits(draw.count, MetalIndexElementBytes(draw.format), offset, buffer_size);
}

std::optional<MetalGuestTriangleGeometry> PrepareMetalTriangleGeometry(const MetalGuestDraw& guest,
                                                                       std::string& error) {
    error.clear();
    std::optional<MetalPrimitiveTopology> topology;
    switch (guest.state.primitive) {
    case 1: topology = MetalPrimitiveTopology::PointList; break;
    case 2: topology = MetalPrimitiveTopology::LineList; break;
    case 3: topology = MetalPrimitiveTopology::LineStrip; break;
    case 4: topology = MetalPrimitiveTopology::TriangleList; break;
    case 5:  // Triangle fan
    case 21: // Liverpool polygon uses the same fan assembly.
        topology = MetalPrimitiveTopology::TriangleFan; break;
    case 6: topology = MetalPrimitiveTopology::TriangleStrip; break;
    case 18: topology = MetalPrimitiveTopology::LineLoop; break;
    case 19: topology = MetalPrimitiveTopology::QuadList; break;
    default: break;
    }
    if (!topology || !ValidPrimitiveCount(*topology, guest.count)) {
        error = "Metal raster geometry unsupported (primitive=" +
                std::to_string(guest.state.primitive) + ", count=" +
                std::to_string(guest.count) + ")";
        return std::nullopt;
    }

    const auto source = PrepareVertexSource(guest, error);
    if (!source) {
        return std::nullopt;
    }
    const auto instances = std::max(guest.state.instances, 1u);
    if (const auto* first_vertex = std::get_if<std::uint32_t>(&*source)) {
        return MetalTriangleList{*first_vertex, guest.count, instances, *topology};
    }
    const auto& indices = std::get<MetalGuestPatchIndexBuffer>(*source);
    return MetalGuestIndexedTriangles{
        {indices.format, guest.count, indices.base_vertex, instances, *topology, guest.first_instance},
        indices.address, indices.byte_size,
    };
}

bool IsMetalGeometryLineDraw(const MetalGuestDraw& guest) {
    return guest.state.primitive == 2 && guest.state.stage_enable == 0xb0;
}

bool IsMetalPatchDraw(const MetalGuestDraw& guest) {
    return guest.state.primitive == kPatchPrimitive && guest.state.stage_enable == kLsHsStages;
}

std::optional<MetalGuestPatchGeometry> PrepareMetalPatchGeometry(const MetalGuestDraw& guest,
                                                                 std::string& error) {
    error.clear();
    if (!IsMetalPatchDraw(guest)) {
        error = "Metal patch geometry requires the LS, HS, VS tessellation evaluation, and PS stages";
        return std::nullopt;
    }

    const auto config = guest.state.ls_hs_config;
    const auto input_points = (config >> 8) & 0x3fu;
    const auto hull_threads = (config >> 14) & 0x3fu;
    if (input_points == 0 || input_points > kMaxPatchControlPoints ||
        hull_threads == 0 || hull_threads > kMaxPatchControlPoints) {
        error = "Metal patch input points and hull thread count must be between 1 and 32";
        return std::nullopt;
    }
    if (guest.count == 0 || guest.count % input_points != 0) {
        error = "Metal patch geometry requires a nonempty whole patch list";
        return std::nullopt;
    }

    const auto instances = std::max(guest.state.instances, 1u);
    const auto vertex_count = std::uint64_t{guest.count} * instances;
    if (vertex_count > kMaxShaderIndex ||
        vertex_count / input_points > kMaxShaderIndex / hull_threads) {
        error = "Metal patch geometry exceeds 32-bit shader indexing";
        return std::nullopt;
    }

    const auto source = PrepareVertexSource(guest, error);
    if (!source) {
        return std::nullopt;
    }
    return MetalGuestPatchGeometry{*source, guest.count, instances, input_points, hull_threads};
}

} // namespace armgt
