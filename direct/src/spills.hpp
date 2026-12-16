#pragma once

#include "lower.hpp"
#include <armgt/direct/compiler.hpp>

#include <span>

namespace armgt::direct::lower {

struct SpillError {
    U pc;
    const char* reason;
};

struct Frontend;

// Native encoding for a proven fixed-footprint IMAGE_SAMPLE. Keep the
// original instruction in the guest program and in binding metadata.
[[nodiscard]] inline ImageInstruction BaseLevelForm(ImageInstruction image) {
    image.opcode = 39; // IMAGE_SAMPLE_LZ has the same address operands
    image.auxiliary_bit = false; // only present on the implicit form
    return image;
}

// Per-lane dword storage is legal only after the entire proof succeeds.
bool LowerSpill(const Instruction& ins, const FragmentState& state, Operation& op);
// quad_samples lists, in program order, sample results that share a
// register with a later interpolated quad broadcast destination.
[[nodiscard]] std::optional<SpillError> ProveSpills(Frontend& ir, const FragmentState& state,
                                                    bool has_spills, std::span<const U> quad_samples);

} // namespace armgt::direct::lower
