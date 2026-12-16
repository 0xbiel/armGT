#pragma once

#include <armgt/direct/flow.hpp>
#include <array>
#include <bitset>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace armgt::direct::lower {

using U = std::uint32_t;
using Text = std::string;
// Use ISA register numbers for the raw 32-bit lanes. The condition code
// has its own bool slot, separate from the inline constant at selector 128.
inline constexpr U scc = 128;
inline constexpr U vcc = 106;
inline constexpr U exec = 126;
inline constexpr U vgpr = 256;
inline constexpr U slots = 512;
// Slots between the condition bit and VGPRs serve only compiler-local lane spills.
inline constexpr U spill = scc + 1;
using Registers = std::bitset<slots>;

struct Assignment {
    U dst;
    Text expr;
};

struct Operation {
    // All RHS expressions observe the same incoming register state.
    std::vector<Assignment> writes;
    Text setup;   // evaluated once before any writes (e.g. a texture sample)
    Text effect;  // externally visible operation, e.g. an export
    bool masked{}; // preserves destination values on inactive lanes
    bool mask_test{}; // comparison output is gated by the incoming EXEC
    bool quad_vote{};
    bool whole_quad{};
    bool base_level_sample{}; // proved independent of neighboring coordinates
    bool waited_scalar_flag{}; // restored from a waited, static S_LOAD_DWORD
    U spill_source{slots};
    void Write(U dst, Text expr) { writes.push_back({dst, std::move(expr)}); }
};

struct Access {
    Registers written;
    Registers condition;
    Registers setup;
    Registers needed;
    Registers live;
    std::size_t first{};
};

struct Analysis {
    std::vector<Access> pc;
    std::vector<Registers> inputs;
    Registers registers;
    U retained{}, removed{};
};

Text Name(U r);
Text Literal(U bits);
Text Source(U selector, U literal);
bool Scalar(const Instruction&, Operation&);

[[nodiscard]] Analysis Analyze(const Program&, const std::vector<Operation>&);
[[nodiscard]] Text Emit(const Program&, const std::vector<Operation>&, const Analysis&,
                        bool returns_value=true);
} // namespace armgt::direct::lower
