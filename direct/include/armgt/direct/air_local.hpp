#pragma once

#include <armgt/direct/air_vertex_fetch.hpp>

namespace armgt::direct::air {
// One LS invocation. The workgroup owner must still prove the lane index,
// physical LDS capacity and barrier before exposing these words to the HS.
struct LocalRow {
    unsigned stride{};
    vertex::VertexFetchPlan fetch;
    std::array<unsigned,10> source{};
};

[[nodiscard]] std::optional<LocalRow> PlanLocalRow(std::span<const std::uint32_t> code,
    std::uint32_t resources1, std::uint32_t resources2, const vertex::VertexFetchState& input,
    std::string& error);

// Return the ordered i32 operands rather than assuming a storage address space.
[[nodiscard]] std::vector<std::string> EmitLocalRow(Builder&, const LocalRow&,
    const std::string& vertex_id, std::string& error);
} // namespace armgt::direct::air
