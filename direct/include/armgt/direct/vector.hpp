#pragma once

#include <armgt/direct/decode.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace armgt::direct {

enum class VectorForm : std::uint8_t {
    Normal,
    ReadFirstLane, // SGPR dst, src[0] VGPR, first active EXEC lane.
    ReadLane,      // SGPR dst, {VGPR, lane selector}, ignores EXEC.
    WriteLane,     // VGPR dst, {scalar value, lane selector, old dst}, ignores EXEC.
    RelativeSource, // VGPR dst, {base VGPR, M0}. Caller resolves base + M0.
    MaskCountLow,  // VGPR dst, {low mask bits, addend}.
    MaskCountHigh, // VGPR dst, {high mask bits, addend}.
};

struct VectorOp {
    // GCN register/constant selectors. VGPRs start at 256. Selector 255
    // denotes Instruction::hi, including src[2] on MADMK and MADAK.
    // MAC uses the previous destination as src[2].
    std::array<std::uint16_t, 3> src{};
    std::uint8_t count{};
    std::uint16_t dst{0xffff};
    // Scalar-pair selector for a per-lane boolean. Comparisons only
    // produce mask_dst. CMPX also intersects the result with EXEC.
    std::uint16_t mask_dst{0xffff};
    std::uint16_t mask_src{0xffff};
    bool writes_exec{};
    VectorForm form{VectorForm::Normal};
};

struct VectorExpr {
    std::string value; // Raw uint bits, empty for mask-only instructions.
    std::string mask;  // bool expression, empty if mask_dst is absent.
};

[[nodiscard]] std::optional<VectorOp> DecodeVector(const Instruction&);

// Inputs are raw uint expressions and an optional per-lane bool. Evaluate
// both outputs before overwriting either destination. Non-Normal forms
// require caller-provided lane/register state and return two empty strings.
[[nodiscard]] VectorExpr EmitVector(const Instruction&,
                                    const std::array<std::string, 3>& src,
                                    const std::string& mask);

// Some color transforms require the Metal reference compiler's contracted
// multiply-add. The default retains intermediate rounding everywhere else.
enum class MultiplyAdd { Separate, Contract };
[[nodiscard]] VectorExpr EmitVector(const Instruction&,
                                    const std::array<std::string, 3>& src,
                                    const std::string& mask, MultiplyAdd);

[[nodiscard]] std::string VectorHelpers();

} // namespace armgt::direct
