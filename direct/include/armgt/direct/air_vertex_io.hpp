#pragma once

#include <armgt/direct/air_builder.hpp>
#include <armgt/direct/decode.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace armgt::direct::air::vertex {

// PA_CL_CLIP_CNTL disables both Z clip planes. The raster encoder must
// use depth clamp and leave the OpenGL clip-space conversion in the VS.
inline constexpr std::uint32_t kDepthClampControl = (1u << 26) | (1u << 27);

// Raw CIK PA_CL_VS_OUT_CNTL, PA_CL_CLIP_CNTL and PA_CL_VTE_CNTL.
// Viewport scale, offset and depth range are applied by MTLViewport.
// flip_y is true when the resolved guest Y scale is nonnegative.
struct OutputState {
    std::uint32_t vs_output_control{};
    std::uint32_t clipper_control{1u << 19};
    std::uint32_t viewport_control{0x43fu};
    bool flip_y{true};
    std::optional<std::uint8_t> first_vertex_param{};
    bool replay_endpoints{};
    bool operator==(const OutputState&) const = default;
};
struct OutputField {
    std::size_t instruction{};
    std::uint8_t target{}, mask{};
    bool operator==(const OutputField&) const = default;
};
struct OutputPlan {
    OutputState state{};
    std::array<std::uint8_t,32> varying_masks{};
    bool layer{};
    std::string result_type;
    std::vector<std::string> output_metas;
    std::vector<OutputField> fields;
    bool operator==(const OutputPlan&) const = default;
};
struct OutputValues {
    std::array<std::string,34> values{};
};

[[nodiscard]] std::optional<OutputPlan> PlanOutput(std::span<const Instruction> code,
                                                   const OutputState& state);
// Call exactly once for each dominating, full-EXEC EXP. The caller supplies
// the four source operands in XYZW order as raw i32 values. Disabled
// components are not read. No bytecode, guest pointers or data are retained.
[[nodiscard]] bool EmitOutput(Builder&, const OutputPlan&, std::size_t instruction,
                              const std::array<std::string,4>& words, OutputValues&);
// The returned SSA name has type plan.result_type. The caller emits the ret.
[[nodiscard]] std::optional<std::string> FinishOutput(Builder&, const OutputPlan&,
                                                      const OutputValues&);

} // namespace armgt::direct::air::vertex
