#pragma once

#include "armgt/metal_color_surface.hpp"
#include "armgt/metal_guest_depth.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace armgt {

enum class MetalGuestGraphicsStage { Ps, Vs, Gs, Es, Hs, Ls, Count };
inline constexpr std::size_t kMetalColorTargetCount = 8;

struct MetalGuestGraphicsProgram {
    std::array<std::uint32_t, 20> words{};

    std::uint64_t Address() const {
        return ((std::uint64_t{words[1] & 0xffu} << 32) | words[0]) << 8;
    }
    std::uint32_t Resources1() const { return words[2]; }
    std::uint32_t Resources2() const { return words[3]; }
    std::span<const std::uint32_t, 16> UserData() const {
        return std::span{words}.last<16>();
    }
};

struct MetalGuestViewport {
    std::uint32_t control = 0;
    float xscale = 1.0f;
    float xoffset = 0.0f;
    float yscale = 1.0f;
    float yoffset = 0.0f;
    float zscale = 1.0f;
    float zoffset = 0.0f;
    bool programmed = false;
    bool clipper_control_written = false;

    bool operator==(const MetalGuestViewport&) const = default;
};

struct MetalGuestShaderContext {
    std::array<std::uint32_t, 32> ps_inputs{};
    std::array<std::uint32_t, kMetalColorTargetCount> color_base{};
    std::array<std::uint32_t, kMetalColorTargetCount> color_info{};
    std::array<std::uint32_t, kMetalColorTargetCount> blend_control{};
    std::uint32_t ps_input_ena = 0;
    std::uint32_t ps_input_addr = 0;
    std::uint32_t num_interp = 0;
    std::uint32_t barycentric_control = 0;
    std::uint32_t z_export_format = 0;
    std::uint32_t depth_shader_control = 0;
    std::uint32_t clipper_control = 0;
    std::uint32_t vs_output_control = 0;
    std::uint16_t vertex_sgpr_offset = 0;
    std::uint16_t instance_sgpr_offset = 0;
    std::uint32_t vgt_instance_step_rate_0 = 0;
    std::uint32_t vgt_instance_step_rate_1 = 0;
    std::uint32_t aa_config = 0;
    std::uint32_t color_control = 0;
    std::uint32_t color_shader_mask = 0;

    bool operator==(const MetalGuestShaderContext&) const = default;
};

struct MetalGeometryRegisters {
    std::uint32_t mode = 0;
    std::uint32_t output_primitive = 0;
    std::uint32_t input_stride = 0;
    std::uint32_t output_stride = 0;
    std::uint32_t max_output_vertices = 0;
    std::uint32_t instance_count = 0;
    std::uint32_t streamout_config = 0;

    bool operator==(const MetalGeometryRegisters&) const = default;
};

struct MetalGuestScissorRegisters {
    std::uint32_t screen_tl = 0;
    std::uint32_t screen_br = (16384u << 16) | 16384u;
    std::uint32_t window_offset = 0;
    std::uint32_t window_tl = 1u << 31; // window_offset_disable = 1
    std::uint32_t window_br = (16384u << 16) | 16384u;
    std::uint32_t generic_tl = 0;
    std::uint32_t generic_br = (16384u << 16) | 16384u;
    std::uint32_t vport_tl = 0;
    std::uint32_t vport_br = (16384u << 16) | 16384u;
    std::uint32_t mode_control = 0;
    bool programmed = false;
    bool mode_control_written = false;

    bool operator==(const MetalGuestScissorRegisters&) const = default;
};

struct MetalGuestPolyOffset {
    float clamp = 0.0f;
    float front_scale = 0.0f;
    float front_offset = 0.0f;
    float back_scale = 0.0f;
    float back_offset = 0.0f;

    bool operator==(const MetalGuestPolyOffset&) const = default;
};

struct MetalGraphicsState {
    std::array<MetalGuestGraphicsProgram,
               static_cast<std::size_t>(MetalGuestGraphicsStage::Count)> programs{};
    std::uint32_t stage_enable = 0;
    std::uint32_t ls_hs_config = 0;
    std::uint32_t tess_config = 0;
    std::uint32_t primitive = 0;
    std::uint32_t index_type = 0;
    std::uint32_t index_offset = 0;
    std::uint32_t primitive_restart = 0;
    std::uint64_t index_base = 0;
    std::uint32_t num_indices = 0;
    std::uint64_t indirect_args_addr = 0;
    std::uint32_t instances = 1;
    MetalGuestColorTarget color;
    std::uint32_t color_export = 0;
    std::uint32_t color_target_mask = 0;
    std::uint32_t blend_alpha_bits = 0;
    MetalGuestViewport viewport;
    // CIK PA_CL_UCP_[0..5]_{X,Y,Z,W}, independent of shader CCDIST exports.
    std::array<std::uint32_t, 24> user_clip_plane_words{};
    std::uint32_t user_clip_plane_written{};
    MetalGuestScissorRegisters scissor;
    MetalGuestPolyOffset poly_offset;
    MetalGeometryRegisters geometry;
    MetalGuestDepthRegisters depth;
    MetalGuestShaderContext shaders;
    std::uint32_t polygon_control = 4;
    std::uint32_t color_cmask_base = 0;
    std::uint32_t color_cmask_slice = 0;
    std::array<std::uint32_t, 2> color_clear_words{};
    std::uint32_t depth_render_override = 0;
    std::array<MetalGuestColorTarget, kMetalColorTargetCount - 1> additional_colors{};

    MetalGuestColorTarget& ColorTarget(std::size_t slot) {
        return slot == 0 ? color : additional_colors[slot - 1];
    }

    const MetalGuestColorTarget& ColorTarget(std::size_t slot) const {
        return slot == 0 ? color : additional_colors[slot - 1];
    }

    const MetalGuestGraphicsProgram& Program(MetalGuestGraphicsStage stage) const {
        return programs[static_cast<std::size_t>(stage)];
    }
};

struct MetalIndexBuffer {
    std::uint64_t address;
    std::uint32_t capacity;
    std::uint32_t first_index = 0;
};

struct MetalGuestDraw {
    MetalGraphicsState state;
    std::uint32_t count;
    std::uint32_t initiator;
    std::optional<MetalIndexBuffer> indices;
    std::uint64_t indirect_args_address = 0;
    std::uint32_t first_instance = 0;
    // SET_BASE outlives the packet. Retain the origin even after the
    // renderer has consumed and cleared the pending argument address.
    bool resolved_indirect = false;

    [[nodiscard]] bool ExplicitlyIndexed() const {
        return indices.has_value() && !indirect_args_address && !resolved_indirect;
    }
};

struct MetalGraphicsPm4LabelWrite {
    std::uint64_t address;
    std::uint32_t value;
};

// After all draws, write lock, signal GfxFlip, write completion_label if present,
// then signal GfxEop if requested.
struct MetalGraphicsPm4Flip {
    MetalGraphicsPm4LabelWrite lock;
    std::optional<MetalGraphicsPm4LabelWrite> completion_label;
    bool graphics_eop_interrupt = false;
};

struct MetalGraphicsPm4Fence {
    enum class DataKind : std::uint8_t { None, Data32, Data64, GpuClock64, PerfCounter };
    std::uint64_t address = 0;
    std::uint64_t value = 0;
    DataKind data_kind = DataKind::None;
    bool signal_eop_interrupt = false;
};

struct MetalGraphicsPm4Wait {
    std::uint64_t address = 0;
    std::uint32_t reference = 0;
    std::uint32_t mask = 0xffffffffu;
    std::uint8_t function = 3; // PM4CmdWaitRegMem::Function (0..6)
};

struct MetalGraphicsPm4Dispatch {
    std::uint64_t shader_address = 0;
    std::array<std::uint32_t, 16> user_data{};
    std::array<std::uint32_t, 3> workgroup_size{};
    std::array<std::uint32_t, 3> partial_workgroup_size{};
    std::array<std::uint32_t, 3> group_count{};
    std::uint64_t indirect_args_address = 0; // non-zero => indirect dispatch
    std::uint32_t pgm_rsrc1 = 0;
    std::uint32_t pgm_rsrc2 = 0;
    std::array<std::uint32_t, 3> group_start{};
};

struct MetalGraphicsPm4Dma {
    enum class SrcKind : std::uint8_t { Memory, Data, Gds };
    enum class DstKind : std::uint8_t { Memory, Gds };
    SrcKind src_kind = SrcKind::Memory;
    DstKind dst_kind = DstKind::Memory;
    std::uint64_t src_addr = 0;
    std::uint64_t dst_addr = 0;
    std::uint32_t fill_data = 0;
    std::uint32_t num_bytes = 0;
};

struct MetalGraphicsPm4Semaphore {
    std::uint64_t address = 0;
    bool is_signal = false;
    bool write_one = false; // false => increment (+1), true => write (1)
};

struct MetalGraphicsDrawBatch {
    std::vector<MetalGuestDraw> draws;
    std::size_t first = 0;
};

template <typename Draw>
using MetalGraphicsOperation =
    std::variant<Draw, MetalGraphicsPm4Fence, MetalGraphicsPm4Wait, MetalGraphicsPm4Flip,
                 MetalGraphicsPm4Dispatch, MetalGraphicsPm4Dma, MetalGraphicsPm4Semaphore>;
using MetalGraphicsOp = MetalGraphicsOperation<MetalGuestDraw>;
using MetalGraphicsBatchOp = MetalGraphicsOperation<MetalGraphicsDrawBatch>;

enum class MetalGraphicsPm4ErrorCode {
    ConstantEngine, PacketType, Truncated, PacketFlags, PacketLength, Opcode,
    RegisterRange, IndirectBuffer, IndirectRead, Limit, FlipSequence,
    WaitPending, RewindPending,
};

struct MetalGraphicsPm4Error {
    MetalGraphicsPm4ErrorCode code;
    std::uint64_t buffer_address; // Zero denotes the root DCB.
    std::size_t dword_offset;
    std::uint32_t header;
    std::uint64_t wait_address = 0;
};

using MetalGraphicsPm4Result =
    std::variant<std::vector<MetalGuestDraw>, MetalGraphicsPm4Error>;
using MetalGraphicsPm4ReadWords =
    std::function<bool(std::uint64_t, std::span<std::uint32_t>)>;
// Ready, busy, or an address outside the VideoOut label table.
using MetalGraphicsPm4CheckVideoOutLabel = std::function<std::optional<bool>(std::uint64_t)>;

class MetalGraphicsPm4Decoder {
public:
    // Captures shader and draw inputs. The renderer still validates attachments and draw support.
    // Success retains register writes and replaces the optional flip output.
    // A flip requires an output. Errors leave registers and the flip output unchanged.
    [[nodiscard]] MetalGraphicsPm4Result Decode(std::span<const std::uint32_t> dcb,
                                                std::span<const std::uint32_t> ccb = {},
                                                const MetalGraphicsPm4ReadWords& read_words = {},
                                                std::optional<MetalGraphicsPm4Flip>* flip = nullptr,
                                                const MetalGraphicsPm4CheckVideoOutLabel& check_label = {},
                                                std::vector<MetalGraphicsOp>* ops = nullptr);

    // Decode for execution. Return the draw count and replace the ordered stream on success.
    // Omitting the stream uses the same draw-only packet rules as Decode without ops.
    [[nodiscard]] std::variant<std::size_t, MetalGraphicsPm4Error> DecodeCommands(
        std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
        const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
        const MetalGraphicsPm4CheckVideoOutLabel& check_label, std::vector<MetalGraphicsOp>* ops);

    [[nodiscard]] std::variant<std::size_t, MetalGraphicsPm4Error> DecodeBatches(
        std::span<const std::uint32_t> dcb, std::span<const std::uint32_t> ccb,
        const MetalGraphicsPm4ReadWords& read_words, std::optional<MetalGraphicsPm4Flip>* flip,
        const MetalGraphicsPm4CheckVideoOutLabel& check_label, std::vector<MetalGraphicsBatchOp>* ops);

    // Return storage only after the backend has consumed the entire draw batch.
    void RecycleDrawBatch(MetalGraphicsDrawBatch&& batch);

private:
    std::deque<std::vector<MetalGuestDraw>> free_draws_;
    std::size_t free_draw_capacity_ = 0;
    MetalGraphicsState state_;
    std::array<std::uint32_t, 0x50> compute_regs_{};
    std::vector<std::vector<std::uint32_t>> ib_scratch_;
    std::vector<std::uint32_t> owned_chain_;
};

} // namespace armgt
