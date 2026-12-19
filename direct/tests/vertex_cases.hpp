#pragma once

#include <armgt/direct/air_vertex.hpp>
#include <armgt/direct/bind.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace armgt::direct::vertex_test {

using U = std::uint32_t;
using Words = std::vector<U>;
using Pixel = std::array<float, 4>;
constexpr U kSide = 32, kPixels = kSide * kSide;
constexpr Pixel kClear{-7, -11, -13, -17};

enum class Case {
    Pm4,
    Sparse,
    Instance,
    Perspective,
    Inverted,
    Reciprocal,
    Layer,
    Scc,
    Exec,
    Cmpx,
    Vcc,
    SignedBytes,
    PackedFetch,
    PackedBody,
    GuardedFetch,
    GuardedEmpty,
    GuardedPair,
    GuardedTable,
    Spill
};
struct Fixture {
    Case kind;
    const char* name;
    Words code, fetch;
    U users{}, draws{1};
    air::vertex::OutputState output{};
    bool Branch() const {
        return kind == Case::Scc || kind == Case::Exec || kind == Case::Cmpx || kind == Case::Vcc;
    }
    bool Packed() const { return kind == Case::PackedFetch || kind == Case::PackedBody || kind == Case::SignedBytes; }
    bool Paired() const { return kind == Case::GuardedPair || kind == Case::GuardedTable; }
    bool Guarded() const {
        return kind == Case::GuardedFetch || kind == Case::GuardedEmpty || Paired();
    }
    bool Interleaved() const {
        return kind == Case::Perspective || kind == Case::Inverted || kind == Case::Reciprocal;
    }
    U Layers() const { return kind == Case::Layer ? 2 : 1; }
};
struct alignas(16) Vertex {
    Pixel clip{}, attr{};
};
static_assert(sizeof(Vertex) == 32);
struct Frame {
    std::array<Vertex, 3> expected{};
    std::array<U, 8> users{};
    std::array<U, 8> descriptors{};
    Words data;
    U base{}, stride{}, first_instance{}, layer{}, pixel_flags{};
    std::array<std::uint16_t, 4> indices{65535, 0, 1, 2};
};
struct PixelPair {
    Pixel colour{kClear}, position{kClear};
};

[[nodiscard]] std::vector<Fixture> Cases();
[[nodiscard]] Frame MakeFrame(const Fixture&, U revision);
[[nodiscard]] PixelPair Expected(const Frame&, U x, U y, U layer);
[[nodiscard]] air::VertexState State(const Fixture&, const Frame&);
[[nodiscard]] std::optional<BindingPlan> Bind(const Fixture&, const Frame&, const air::VertexEntry&);
[[nodiscard]] bool Preflight(const std::vector<Fixture>&, std::vector<air::VertexModule>&);
[[nodiscard]] bool CheckReference();

} // namespace armgt::direct::vertex_test
