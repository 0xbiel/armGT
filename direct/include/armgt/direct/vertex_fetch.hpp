#pragma once

#include <armgt/direct/bind.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt::direct::air::vertex {

// The callback receives the base SGPR of the original user pointer and
// a dword offset. Only the descriptor format is specialized. Addresses,
// stride and available byte counts belong to the submitted draw.
struct VertexFetchState {
    std::span<const std::uint32_t> words{};
    std::function<std::optional<std::uint32_t>(std::uint32_t, std::uint32_t)> control{};
    // The reader returns a present zero control exclusively for four zero
    // words. Missing and otherwise invalid descriptors remain unresolved.
    bool empty_fetch{};
};

struct VertexAttribute {
    std::uint32_t destination{}, count{}, descriptor_sgpr{}, table_sgpr{}, table_dword{}, control{}, slot{};
    bool operator==(const VertexAttribute&) const = default;
};

struct VertexFetchPlan {
    std::vector<Binding> bindings;
    std::vector<VertexAttribute> attributes;
    bool adjust{};
};

// Bit N means a proved four-word fetch from s[2:3] + 16*N bytes.
// Does not resolve addresses or permit a draw. Zero on invalid code.
[[nodiscard]] std::uint64_t FetchDescriptorSlots(std::span<const std::uint32_t> words);

[[nodiscard]] std::optional<VertexFetchPlan> PlanFetch(const VertexFetchState& state, unsigned users,
    unsigned vgprs, unsigned sgprs, unsigned first_slot, std::string& error);

// Formatted buffer instructions in the vertex body require the same
// descriptor layout and range proof as the fetch program.
[[nodiscard]] bool MatchesFormatted(std::uint32_t control, const ResolvedResource& resource) noexcept;

// TBUFFER_LOAD_FORMAT_XYZW with explicit 32_32_32_32/FLOAT can use the raw
// dword path only when the descriptor selects each original channel in order.
[[nodiscard]] constexpr bool ExplicitFloat4Control(std::uint32_t control) noexcept {
    return (control & 0xc7f80fffu) == 0xfacu;
}
[[nodiscard]] bool MatchesExplicitFloat4(std::uint32_t control, const ResolvedResource& resource,
                                         std::uint32_t width = 16) noexcept;
[[nodiscard]] bool EmptyFetch(const ResolvedResource& resource) noexcept;
[[nodiscard]] bool MatchesFetchControl(const VertexAttribute& attribute,
                                       const ResolvedResource& resource) noexcept;

// Check on every submission. The caller supplies the resolved resources
// for the same draw, restricted to the plan's binding range.
[[nodiscard]] bool MatchesFetch(const VertexFetchPlan& plan,
                                std::span<const ResolvedResource> resources) noexcept;

} // namespace armgt::direct::air::vertex
