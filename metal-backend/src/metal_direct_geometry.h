#pragma once

#include "metal_direct_vertex_bindings.h"

#include <memory>
#include <string>

namespace armgt::metal {

// The plan retains no addresses, guest buffers or draw-local register values.
struct DirectGeometryPlan;
std::size_t DirectGeometryPlanSize(const DirectGeometryPlan&) noexcept;

struct DirectGeometryMesh {
    // Only the matched layout is populated. Each triangle vertex is
    // already packed at the stride used by the Direct vertex stage.
    using Vertex = std::array<std::uint32_t, 20>;
    using WideVertex = std::array<std::uint32_t, 24>;
    std::vector<Vertex> vertices;
    std::vector<WideVertex> wide;
    std::size_t Count() const { return vertices.size() + wide.size(); }
    std::size_t Stride() const { return wide.empty() ? sizeof(Vertex) : sizeof(WideVertex); }
    std::uint64_t mapping{}, writes{};
};

std::shared_ptr<const DirectGeometryPlan> BuildDirectGeometry(
    const MetalGuestDraw&, std::span<const std::uint32_t> es, std::span<const std::uint32_t> gs,
    std::span<const std::uint32_t> vs, std::string& error);

// The reader must check pending writes. No guest-map fallback is used.
std::optional<DirectGeometryMesh> EmitDirectGeometry(
    const DirectGeometryPlan&, const MetalGuestDraw&, const MetalShaderInputMemory&, std::string& error);

MetalGuestDraw DirectGeometryRaster(const MetalGuestDraw&, std::uint32_t count);
std::span<const std::uint32_t> DirectGeometryVertexWords(std::uint32_t attributes = 3);

std::optional<DirectVertexUpload> UploadDirectGeometry(
    const DirectGeometryMesh&, const MetalGuestDraw& normalized, const direct::air::VertexEntry& entry,
    std::span<const MetalTessellationBinding> rows, DirectBufferBudget&, const GuestMemoryMap&);

} // namespace armgt::metal
