#pragma once

#include "armgt/metal_backend.hpp"
#include "armgt/metal_compute_pm4.hpp"
#include "armgt/pm4_parser.hpp"

#include <algorithm>
#include <bit>
#include <tuple>

namespace armgt::compare::pm4_slice {

using Word = std::uint32_t;

// PM4 snapshots carry nontrivial defaults and flags for never-written registers.
// Compare fields instead of padding, and require every replayed operation to be
// in the requested slice. Do not silently drop external IBs, waits or writes.
inline bool Equal(const MetalGuestDraw& a, const MetalGuestDraw& b) {
    auto fields = [](const MetalGuestDraw& d) {
        const auto& s = d.state;
        return std::tie(d.count, d.initiator, d.indirect_args_address, d.first_instance,
            s.stage_enable, s.ls_hs_config, s.tess_config, s.primitive, s.index_type,
            s.index_offset, s.primitive_restart, s.index_base, s.num_indices,
            s.indirect_args_addr, s.instances, s.color, s.color_export, s.color_target_mask,
            s.blend_alpha_bits, s.viewport, s.scissor, s.poly_offset, s.geometry, s.depth,
            s.shaders, s.polygon_control, s.color_cmask_base, s.color_cmask_slice,
            s.color_clear_words, s.depth_render_override, s.additional_colors);
    };
    if (fields(a) != fields(b) || a.indices.has_value() != b.indices.has_value()) return false;
    if (a.indices && (a.indices->address != b.indices->address ||
                      a.indices->capacity != b.indices->capacity ||
                      a.indices->first_index != b.indices->first_index)) return false;
    for (std::size_t i = 0; i < a.state.programs.size(); ++i)
        if (a.state.programs[i].words != b.state.programs[i].words) return false;
    return true;
}

inline bool RoundTrips(std::span<const Word> commands, std::span<const MetalGuestDraw> draws) {
    MetalGraphicsPm4Decoder decoder;
    std::vector<MetalGraphicsBatchOp> ops;
    const auto result = decoder.DecodeBatches(commands, {}, {}, nullptr, {}, &ops);
    if (!std::holds_alternative<std::size_t>(result) || ops.size() != 1) return false;
    const auto* batch = std::get_if<MetalGraphicsDrawBatch>(&ops.front());
    return batch && std::ranges::equal(draws, batch->draws, Equal);
}

inline std::vector<Word> DispatchCommands(const MetalGuestComputeDispatch& d) {
    std::vector<Word> words{
        0xc0027602, 0x20c, Word(d.shader_address >> 8), Word(d.shader_address >> 40),
        0xc0027602, 0x212, d.pgm_rsrc1, d.pgm_rsrc2,
        0xc0037602, 0x204, d.group_start[0], d.group_start[1], d.group_start[2],
        0xc0037602, 0x207,
    };
    for (std::size_t i = 0; i < 3; ++i)
        words.push_back(d.workgroup_size[i] | (d.partial_workgroup_size[i] << 16));
    words.insert(words.end(), {0xc0107602, 0x240});
    words.insert(words.end(), d.user_data.begin(), d.user_data.end());
    if (d.indirect_args_address)
        words.insert(words.end(), {0xc0021602, Word(d.indirect_args_address),
                                   Word(d.indirect_args_address >> 32), 1});
    else
        words.insert(words.end(), {0xc0031502, d.group_count[0], d.group_count[1], d.group_count[2], 1});
    return words;
}

inline bool RoundTrips(std::span<const Word> commands, const MetalGuestComputeDispatch& d, Word queue) {
    const auto same_program = [&](const auto& op) {
        return op.shader_address == d.shader_address && op.user_data == d.user_data &&
               op.pgm_rsrc1 == d.pgm_rsrc1 && op.pgm_rsrc2 == d.pgm_rsrc2 &&
               op.workgroup_size == d.workgroup_size &&
               op.partial_workgroup_size == d.partial_workgroup_size;
    };
    if (queue) {
        MetalComputePm4Decoder decoder;
        std::vector<MetalComputeOp> ops;
        const auto result = decoder.Decode(commands, {}, &ops);
        if (!std::holds_alternative<std::vector<MetalComputeDispatch>>(result) || ops.size() != 1 ||
            d.group_start != std::array<Word, 3>{}) return false;
        if (d.indirect_args_address) {
            const auto* op = std::get_if<MetalComputeIndirectDispatch>(&ops.front());
            return op && same_program(*op) && op->args_address == d.indirect_args_address;
        }
        const auto* op = std::get_if<MetalComputeDispatch>(&ops.front());
        return op && same_program(*op) && op->group_count == d.group_count;
    }
    MetalGraphicsPm4Decoder decoder;
    std::vector<MetalGraphicsBatchOp> ops;
    const auto result = decoder.DecodeBatches(commands, {}, {}, nullptr, {}, &ops);
    if (!std::holds_alternative<std::size_t>(result) || ops.size() != 1) return false;
    const auto* op = std::get_if<MetalGraphicsPm4Dispatch>(&ops.front());
    return op && same_program(*op) && op->indirect_args_address == d.indirect_args_address &&
           (d.indirect_args_address || op->group_count == d.group_count) && op->group_start == d.group_start;
}

// Serialize the state *at the draw*, independently of how many earlier
// frames or nested command buffers established it. Keep this inverse of
// SetRegister in metal_graphics_pm4.cpp behind an independent decoder check.
inline void Append(std::vector<Word>& out, const MetalGuestDraw& draw) {
    const auto packet = [&](Word op, std::initializer_list<Word> words) {
        out.push_back(0xc0000000u | (Word(words.size() - 1) << 16) | (op << 8));
        out.insert(out.end(), words);
    };
    const auto bank = [&](Word op, Word index, std::span<const Word> values) {
        out.push_back(0xc0000000u | (Word(values.size()) << 16) | (op << 8));
        out.push_back(index);
        out.insert(out.end(), values.begin(), values.end());
    };
    const auto ctx = [&](Word index, std::initializer_list<Word> values) {
        bank(pm4::kItSetContextReg, index, values);
    };
    const auto bits = [](float f) { return std::bit_cast<Word>(f); };
    const auto& s = draw.state;
    const auto& sh = s.shaders;
    const auto& z = s.depth;
    const auto& sc = s.scissor;
    const auto& v = s.viewport;
    const auto& p = s.poly_offset;
    const auto& g = s.geometry;
    // CLEAR_STATE itself programs the clip range. A draw that never
    // programmed it must retain the decoder's initial unprogrammed state.
    if (v.clipper_control_written) packet(0x12, {0});
    packet(0x11, {1, Word(s.indirect_args_addr), Word(s.indirect_args_addr >> 32)});
    for (Word i = 0; i < s.programs.size(); ++i)
        bank(pm4::kItSetShReg, 0x08 + 0x40 * i, s.programs[i].words);
    bank(pm4::kItSetContextReg, 0x191, sh.ps_inputs);
    bank(pm4::kItSetContextReg, 0x1e0, sh.blend_control);
    ctx(0x000, {z.render_control});
    ctx(0x002, {z.view, s.depth_render_override});
    ctx(0x005, {z.htile_base});
    ctx(0x00a, {z.stencil_clear, z.clear_value_bits});
    ctx(0x010, {z.z_info, z.stencil_info, z.z_read_base, z.stencil_read_base,
                z.z_write_base, z.stencil_write_base, z.size, z.slice});
    ctx(0x080, {sc.window_offset});
    if (sc.programmed) {
        ctx(0x00c, {sc.screen_tl, sc.screen_br});
        ctx(0x081, {sc.window_tl, sc.window_br});
        ctx(0x090, {sc.generic_tl, sc.generic_br});
        ctx(0x094, {sc.vport_tl, sc.vport_br});
    }
    ctx(0x08e, {s.color_target_mask, sh.color_shader_mask});
    ctx(0x102, {s.index_offset});
    ctx(0x108, {s.blend_alpha_bits});
    ctx(0x10b, {z.stencil_control, z.stencil_ref_front, z.stencil_ref_back});
    if (v.programmed)
        ctx(0x10f, {bits(v.xscale), bits(v.xoffset), bits(v.yscale), bits(v.yoffset),
                    bits(v.zscale), bits(v.zoffset)});
    ctx(0x1b3, {sh.ps_input_ena, sh.ps_input_addr});
    ctx(0x1b6, {sh.num_interp});
    ctx(0x1b8, {sh.barycentric_control});
    ctx(0x1c4, {sh.z_export_format, s.color_export});
    if (z.control_written) ctx(0x200, {z.control});
    ctx(0x202, {sh.color_control, sh.depth_shader_control});
    if (v.clipper_control_written) ctx(0x204, {sh.clipper_control});
    ctx(0x205, {s.polygon_control, v.control, sh.vs_output_control});
    ctx(0x290, {g.mode});
    if (sc.mode_control_written) ctx(0x292, {sc.mode_control});
    ctx(0x29b, {g.output_primitive});
    ctx(0x29f, {s.index_type});
    ctx(0x2a5, {s.primitive_restart});
    ctx(0x2a8, {sh.vgt_instance_step_rate_0, sh.vgt_instance_step_rate_1});
    ctx(0x2ab, {g.input_stride});
    ctx(0x2af, {z.htile_surface});
    ctx(0x2ce, {g.max_output_vertices});
    ctx(0x2d5, {s.stage_enable, s.ls_hs_config, g.output_stride});
    ctx(0x2db, {s.tess_config});
    ctx(0x2df, {bits(p.clamp), bits(p.front_scale), bits(p.front_offset),
                bits(p.back_scale), bits(p.back_offset)});
    ctx(0x2e4, {g.instance_count, g.streamout_config});
    ctx(0x2f8, {sh.aa_config});
    for (Word i = 0; i < kMetalColorTargetCount; ++i) {
        const auto& c = s.ColorTarget(i);
        ctx(0x318 + 15 * i, {c.base, c.pitch, c.slice, c.view, c.info, c.attrib, 0,
                            c.cmask_base, c.cmask_slice, c.fmask_base, c.fmask_slice,
                            c.clear_words[0], c.clear_words[1]});
        if (c.extent) packet(0x10, {c.extent});
    }
    packet(pm4::kItSetUconfigReg, {0x242, s.primitive});
    packet(pm4::kItSetUconfigReg, {0x24d, s.instances});
    packet(0x26, {Word(s.index_base), Word(s.index_base >> 32)});
    if (draw.indices) {
        packet(0x35, {draw.indices->capacity, draw.indices->first_index, draw.count, draw.initiator});
    } else {
        packet(pm4::kItDrawIndexAuto, {draw.count, draw.initiator});
    }
}

} // namespace armgt::compare::pm4_slice
