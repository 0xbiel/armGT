#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

namespace armgt {

struct MetalGuestDraw;

enum class MetalFaceCull : std::uint8_t { None, Front, Back, Both };

struct MetalRasterFaceState {
    MetalFaceCull cull = MetalFaceCull::None;
    bool clockwise = true;
};

[[nodiscard]] MetalRasterFaceState DecodeMetalRasterFaceState(std::uint32_t primitive,
                                                               std::uint32_t polygon_control);

enum class MetalPrimitiveTopology : std::uint8_t {
    TriangleList = 0,
    TriangleStrip = 1,
    LineList = 2,
    LineStrip = 3,
    PointList = 4,
    QuadList = 5,
    TriangleFan = 6,
    LineLoop = 7,
};

struct MetalTriangleList {
    std::uint32_t first_vertex = 0;
    std::uint32_t vertex_count = 0;
    std::uint32_t instance_count = 1;
    MetalPrimitiveTopology topology = MetalPrimitiveTopology::TriangleList;
};

enum class MetalIndexFormat { Uint16, Uint32 };

constexpr std::uint32_t MetalIndexElementBytes(MetalIndexFormat format) {
    switch (format) {
    case MetalIndexFormat::Uint16: return 2;
    case MetalIndexFormat::Uint32: return 4;
    }
    return 0;
}

struct MetalIndexedTriangles {
    MetalIndexFormat format;
    std::uint32_t count;
    std::int32_t base_vertex;
    std::uint32_t instance_count;
    MetalPrimitiveTopology topology = MetalPrimitiveTopology::TriangleList;
    std::uint32_t first_instance = 0;
};

struct MetalGuestIndexedTriangles {
    MetalIndexedTriangles draw;
    std::uint64_t address;
    std::uint64_t byte_size;
};

using MetalGuestTriangleGeometry = std::variant<MetalTriangleList, MetalGuestIndexedTriangles>;

[[nodiscard]] std::optional<MetalGuestTriangleGeometry> PrepareMetalTriangleGeometry(
    const MetalGuestDraw& guest, std::string& error);

struct MetalGuestPatchIndexBuffer {
    MetalIndexFormat format;
    std::int32_t base_vertex;
    std::uint64_t address;
    std::uint64_t byte_size;
};

struct MetalGuestPatchGeometry {
    using VertexSource = std::variant<std::uint32_t, MetalGuestPatchIndexBuffer>;

    VertexSource vertex_source;
    std::uint32_t elements_per_instance;
    std::uint32_t instance_count;
    std::uint32_t input_control_points;
    std::uint32_t hull_threads_per_patch;
};

[[nodiscard]] bool IsMetalGeometryLineDraw(const MetalGuestDraw& guest);

[[nodiscard]] bool IsMetalPatchDraw(const MetalGuestDraw& guest);

[[nodiscard]] std::optional<MetalGuestPatchGeometry> PrepareMetalPatchGeometry(
    const MetalGuestDraw& guest, std::string& error);

[[nodiscard]] bool MetalIndexRangeFits(const MetalIndexedTriangles& draw, std::uint64_t offset,
                                      std::uint64_t buffer_size);

} // namespace armgt
