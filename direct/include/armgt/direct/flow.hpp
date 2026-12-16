#pragma once

#include <armgt/direct/decode.hpp>

#include <cstdint>
#include <span>
#include <vector>

namespace armgt::direct {

enum class FlowError : std::uint8_t {
    None, Size, Encoding, BranchTarget, Unreachable, Unterminated,
    UnsupportedControl, Unstructured, Nesting, NoExit
};

// Indexed by instruction, not dword. The emitter can walk once in program
// order. Close previous if blocks, open a loop if requested, then emit the
// instruction. A branch to a loop exit becomes a conditional break.
enum class FlowAction : std::uint8_t {
    Execute, End, SkipIf, Else, BreakIf, BackEdge, Pass
};

struct Control {
    std::uint32_t target{};  // taken successor, or instruction count at an exit
    FlowAction action{};
    std::uint8_t close{};
    bool loop{};
};

struct Program {
    FlowError error{};
    std::uint32_t error_pc{};
    std::vector<Instruction> instructions;
    std::vector<Control> control;
    std::uint32_t loops{};
    explicit operator bool() const noexcept { return error == FlowError::None; }
};

inline constexpr std::uint32_t kMaxProgramWords = 16384;
inline constexpr unsigned kMaxNesting = 48;

[[nodiscard]] Program AnalyzeFlow(std::span<const std::uint32_t> code);

} // namespace armgt::direct
