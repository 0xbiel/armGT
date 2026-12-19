#pragma once

#include "armgt/metal_msl_source.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>

namespace armgt {

struct MetalGraphicsState;
struct MetalShaderInputMemory;
struct MetalGuestGraphicsProgram;
namespace metal {
struct DirectLink;
}
namespace direct {
struct FragmentInfo;
namespace air {
struct VertexEntry;
}
}

// Match the live vertex fetch interface without committing GPU work.
[[nodiscard]] bool MatchMetalDirectVertex(const direct::air::VertexEntry&, const MetalShaderInputMemory&,
                                         const MetalGuestGraphicsProgram&);

// AIR text never enters an MSL function cache or a SPIR-V record. The MSL
// alternative permits differential tests using the same linked vertex.
struct MetalDirectAir {
    std::string ir;
    std::string entry_point;
    // Present only on a natively linked vertex stage. Do not retain the
    // compiler's input span, register values or resolved guest addresses.
    std::shared_ptr<const direct::air::VertexEntry> vertex{};
};

// Worker-local inputs. The reader can inspect bounded descriptor words but
// cannot retain this address space or carry resources over to a later draw.
struct MetalDirectInputs {
    const MetalShaderInputMemory* memory{};
    std::shared_ptr<const metal::DirectLink> link{};
};
struct MetalDirectFragment {
    static constexpr std::uint32_t kParametersBinding = 256;
    static constexpr std::uint32_t kIndicesBinding = 257;
    static constexpr std::uint32_t kVerticesBinding = 258;
    static constexpr std::uint32_t kTriangleBinding = 259;
    static constexpr std::uint32_t kQuadRowsBinding = 260;
    std::variant<MetalMslSource, MetalDirectAir> code;
    std::shared_ptr<const direct::FragmentInfo> info{};
    std::shared_ptr<const metal::DirectLink> link{};
    [[nodiscard]] std::uint32_t Outputs() const;
    [[nodiscard]] bool Valid() const;
};

[[nodiscard]] bool MetalDirectAvailable();
[[nodiscard]] std::optional<MetalDirectFragment> CompileMetalDirectFragment(
    std::span<const std::uint32_t> words, const MetalGraphicsState& state, std::string& error,
    const MetalDirectInputs& inputs = {});

} // namespace armgt
