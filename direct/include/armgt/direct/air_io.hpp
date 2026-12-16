#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/io.hpp>
#include <array>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt::direct::air {

struct IoArgument {
    std::string type, name, metadata;
};

struct IoValues {
    std::vector<IoArgument> arguments;
    std::array<std::string,256> initial;
    std::vector<std::string> values;
};

// Call once with the verified plan for this exact program in the entry block.
// The caller owns export lowering and the argument index in each metadata node.
[[nodiscard]] std::optional<IoValues> BuildIO(
    Builder&, const IoState&, std::span<const Instruction>, const IoPlan&);

} // namespace armgt::direct::air
