#pragma once

#include "bindings.hpp"
#include <armgt/direct/air.hpp>
#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/air_io.hpp>

namespace armgt::direct::air {

struct Interface {
    std::string result;
    std::vector<IoArgument> arguments;
};

[[nodiscard]] bool WriteProgram(Builder&, const lower::Frontend&, const FragmentState&,
                                Entry&, Interface&, std::string& body);

} // namespace armgt::direct::air
