#pragma once
#include "lower.hpp"
#include <armgt/direct/compiler.hpp>
#include <armgt/direct/relative.hpp>

namespace armgt::direct::lower {
struct Layout {
    std::vector<Binding> bindings;
    Text parameters;
    unsigned buffers{};
    unsigned samplers{};
    unsigned textures{};
    bool loads{};
    bool dynamic{};
    bool images{};
};
Failure Bind(const FragmentState&, const ResourcePlan&, const Program&, Layout&);
bool ScalarLoad(const Instruction&, const ResourceUse&, Layout&, Operation&);
bool VectorLoad(const Instruction&, const ResourceUse&, Layout&, Operation&);
bool Image(const ImageInstruction&, const ResourceUse&, const Layout&, Operation&);

struct Frontend {
    Program program;
    IoPlan io;
    ResourcePlan resources;
    Layout layout;
    std::vector<Operation> ops;
    std::vector<RelativeLoop> relative;
    Analysis analysis;
    bool uses_math{};
};

FragmentInfo Prepare(std::span<const U>, const FragmentState&, Frontend&);
} // namespace armgt::direct::lower
