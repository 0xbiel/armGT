#pragma once

// armGT Direct fragment interface. This header depends on no Apple SDK.
#include <armgt/direct/decode.hpp>
#include <armgt/direct/triangle_link.hpp>
#include <optional>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace armgt::direct {

enum class IoTarget : std::uint8_t { Absent, Float, UInt, SInt };
enum class TriangleAssembly : std::uint8_t { List, Strip, Fan };

// Conservative less, SPI_SHADER_32_R. Re-Z permits a killed tail;
// early then late Z requires a complete depth export on every path.
[[nodiscard]] constexpr bool IsLessDepthExport(std::uint32_t format,std::uint32_t control) {
    constexpr auto less=1u<<13, early_late=1u<<4, re_z=2u<<4, kill=1u<<6, depth=1u;
    return format==1 && (control==(less|re_z|kill|depth) || control==(less|early_late|depth));
}

// The depth-only path uses conservative greater and early-Z then late-Z.
[[nodiscard]] constexpr bool IsGreaterDepthExport(std::uint32_t format,std::uint32_t control) {
    constexpr auto greater=2u<<13, early_late=1u<<4, kill=1u<<6, depth=1u;
    return format==1 && control==(greater|early_late|kill|depth);
}

// Early-Z then late-Z with optional kill. No color write or MRTZ export
// means the depth buffer receives rasterized Z for the surviving pixels.
[[nodiscard]] constexpr bool IsRasterDepthOnly(std::uint32_t format,std::uint32_t control,
                                                std::uint32_t target_mask) {
    constexpr auto early_late=1u<<4, kill=1u<<6;
    return !target_mask && !format && (control==early_late || control==(early_late|kill));
}

// Indexed by the vertex PARAM export number. A zero mask means unlinked.
// A linked VS field must be float4 [[user(locnN)]], with its actual slot N.
struct IoVarying {
    std::uint8_t slot{};
    std::uint8_t mask{};
    std::uint8_t integer_mask{}; // Only from ProveIntegerParams for this exact VS and PS.
};

struct IoState {
    std::uint32_t input_ena{};
    std::uint32_t input_addr{};
    std::uint32_t num_interp{};
    std::uint32_t baryc{};
    std::array<std::uint32_t,32> input_cntl{};
    std::array<IoVarying,32> varyings{};
    std::uint32_t spi_color_format{};
    std::uint32_t target_mask{};
    std::uint32_t shader_mask{};
    std::uint32_t z_export_format{};
    std::uint32_t depth_shader_control{};
    std::array<IoTarget,8> targets{};
    std::uint32_t samples{1};
    bool triangles{true};
    bool per_vertex{}; // Explicit device capability, Metal 4 on Apple10 or later.
    bool barycentrics{}; // Device supports fragment [[barycentric_coord]].
    bool null_exports_killed{}; // Caller proves every data-less export discards its lane.
    std::uint32_t ancillary{0xffffffffu}; // layer[26:16], sample[11:8], primitive[1:0].
    bool experimental_gradients{}; // Lab only. Approximate recovery of per-vertex float values.
    bool experimental_integer_rounding{}; // Only for proven integer MOV patterns.
    // Only when Prepare checks every deferred sample against its bound view.
    bool allow_deferred_sample_width{};
    // Requires primitive_id support and validated per-draw fragment buffers.
    std::optional<triangle::Link> triplet{};
    // The linked VS supplies the layer. ancillary then carries only the
    // primitive type, with sample number zero for the single-sample path.
    bool render_target_array_index{};
    TriangleAssembly assembly{TriangleAssembly::List};
    bool fused_interpolation_only{}; // Require every barycentric VGPR use to disappear after fusion.

    // A native sample-qualified varying is sufficient for the two stored
    // fragments only when the program cannot observe raw sample positions.
    [[nodiscard]] constexpr bool SupportedSampleRate() const {
        return samples == 1 || (samples == 2 && input_addr == 1 && input_ena == 1 &&
            num_interp == 1 && !input_cntl[0] && !baryc && fused_interpolation_only &&
            assembly == TriangleAssembly::List && triangles && !per_vertex && !triplet &&
            !experimental_gradients && !render_target_array_index && !z_export_format &&
            depth_shader_control == 0x10 && spi_color_format == 4 && target_mask == 15 &&
            shader_mask == 15 && targets[0] == IoTarget::Float);
    }

    // Source PARAM of the duplicate flat VS output for ordinary V_INTERP_MOV P0.
    std::optional<std::uint8_t> first_vertex_param{};
    // For an aligned, nonindexed triangle list the VS can instead supply
    // x, dx and dy of one PARAM.x in the duplicate flat output.
    bool replay_endpoints{};

    // Metal has one raw barycentric argument. Fused interpolation uses
    // native varyings, so only raw VGPR reads constrain its qualifier.
    // Strips and fans must not observe triangle corner ordering.
    [[nodiscard]] constexpr std::uint32_t RawBarycentricMask(bool prefer_linear) const {
        if (fused_interpolation_only || assembly != TriangleAssembly::List) return 0;
        const auto perspective = input_addr & 7u;
        const auto linear = input_addr & 0x70u;
        return perspective && (!prefer_linear || !linear) ? perspective : linear;
    }
};

// All non-flat, non-constant MOVs must select P0 of the same exported PARAM.
// The raster linker separately checks first-vertex provoking and native VS use.
[[nodiscard]] std::optional<std::uint8_t> FirstVertexParam(
    const IoState& state, std::span<const Instruction> code);

inline constexpr std::uint16_t IoNoRegister = 0xffff;

struct IoStep {
    std::uint16_t dst{IoNoRegister};
    bool requires_2d_sample{}; // VADDR+2 holds an open VINTRP partial sum.
    std::string expr; // If dst is present, one uint expression without a semicolon.
    std::string code; // Complete statement(s) for EXP. Both strings can be empty.
    std::vector<std::uint16_t> reads; // Raw vN reads for dead-code elimination.
};

struct IoPlan {
    std::string declarations; // DirectInput and DirectOutput when needed.
    std::string parameters;   // No trailing comma. No resource arguments.
    std::string init;         // vN = ...; after caller's uint declarations.
    std::vector<IoStep> steps; // Exactly one per decoded instruction on success.
    std::uint16_t input_vgprs{};
    std::uint8_t raw_barycentric_mask{}; // SPI_PS_INPUT_ADDR bits with materialized VGPRs.
    std::uint32_t output_mask{}; // One bit per active color attachment.
    bool approximate{}; // True only for explicit experimental plane reconstruction.
    std::string error;            // Empty on success.
    [[nodiscard]] explicit operator bool() const noexcept { return error.empty(); }
};

// Caller owns control flow, masking of killed fragments, vN variables,
// DirectOutput result{} (unless void), and the terminal return. Never emit a failed plan.
// live_barycentrics names SPI_PS_INPUT_ADDR pairs still read after fusion.
[[nodiscard]] IoPlan PlanIo(const IoState& state, std::span<const Instruction> instructions,
                            std::uint32_t live_barycentrics = 0);

} // namespace armgt::direct

