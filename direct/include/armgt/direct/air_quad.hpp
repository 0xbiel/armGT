#pragma once

#include <armgt/direct/air_vertex.hpp>
#include <armgt/direct/quad.hpp>

namespace armgt::direct::air {

// The three stages use separate resource tables. Reserve two device slots
// outside the guest descriptor graph for the exact draw's private buffers.
// The local kernel dispatches 4 * patches threads; the hull kernel dispatches
// patches threads. Both must finish before the matching post-tessellation draw.
inline constexpr unsigned kQuadRows = 29, kQuadFactors = 30;
inline constexpr std::string_view kQuadLocalEntry = "armgt_direct_quad_local";
inline constexpr std::string_view kQuadHullEntry = "armgt_direct_quad_hull";

[[nodiscard]] VertexModule BuildQuadLocal(std::span<const std::uint32_t> code,
    unsigned resources1, unsigned resources2, const vertex::VertexFetchState& input);

// Build only against a checked QuadGroups plan. The consumer must recheck the
// layout, inputs and scratch bounds before use. Capacity affects group-local IDs;
// neither the launch count nor the number of active lanes goes in the shader.
[[nodiscard]] VertexModule BuildQuadStage(std::span<const std::uint32_t> code, const VertexState& state,
    QuadStage stage, const QuadGroups& groups);
// Caller must validate the exact indexed layout and fetch on every draw.
[[nodiscard]] VertexModule BuildIndexedDomain(std::span<const std::uint32_t> code, const VertexState& state,
                                               std::uint32_t ls_hs_config = IndexedQuad::config);
} // namespace armgt::direct::air
