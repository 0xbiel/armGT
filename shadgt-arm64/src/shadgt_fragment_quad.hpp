#pragma once

#include "shader_recompiler/frontend/control_flow_graph.h"
#include "shader_recompiler/ir/ir_emitter.h"

namespace armgt {

// The mask must be reached by the whole shading group. Empty quads may skip
// the remaining code only when its outputs are covered by that same mask.
inline bool HasMaskedFragmentExports(Shader::Gcn::CFG& cfg, const Shader::Gcn::Block& gate,
                                     const Shader::Gcn::Block& empty, u32 saved, u32 wqm_index) {
    using namespace Shader;
    using namespace Gcn;
    for (const auto& block : cfg) {
        if (&block == &gate) continue;
        if (block.begin < gate.begin) {
            if (!block.branch_true || block.branch_true->begin > gate.begin ||
                (block.branch_false && block.branch_false->begin > gate.begin)) return false;
            continue;
        }
        if ((block.branch_true && block.branch_true->begin <= gate.begin) ||
            (block.branch_false && block.branch_false->begin <= gate.begin)) return false;
        if (&block == &empty) continue;

        for (const auto& op : block.ir_block->Instructions()) {
            switch (op.GetOpcode()) {
            case IR::Opcode::SetScalarRegister: {
                const auto reg = u32(op.Arg(0).ScalarReg());
                if (reg == saved || reg == saved + 1) return false;
                break;
            }
            case IR::Opcode::ConditionRef:
            case IR::Opcode::Discard:
            case IR::Opcode::DiscardCond:
            case IR::Opcode::SetAttribute:
            case IR::Opcode::Epilogue:
                break;
            default:
                if (op.MayHaveSideEffects()) return false;
                break;
            }
        }
        bool covered = false;
        bool valid_mask_export = false;
        for (auto index = block.begin_index; index <= block.end_index; ++index) {
            const auto& inst = cfg.inst_list[index];
            if (inst.inst_class == InstClass::VectorLane || inst.category == InstCategory::DataShare) return false;
            if (inst.opcode == Opcode::EXP) {
                valid_mask_export |= bool(inst.control.exp.vm);
                if (!covered || !valid_mask_export) return false;
            } else if (inst.opcode != Opcode::S_NOP && inst.opcode != Opcode::V_MOV_B32) {
                covered = (inst.opcode == Opcode::S_MOV_B64 || index == wqm_index) &&
                          inst.dst[0].field == OperandField::ExecLo &&
                          inst.src[0].field == OperandField::ScalarGPR && inst.src[0].code == saved;
                valid_mask_export = false;
            }
        }
    }
    return true;
}

// A fragment shader can remove failed alpha tests from its saved coverage mask,
// skip an empty wave, then set EXEC to whole quads of the remaining coverage.
// The scalar translator represents SCC from S_ANDN2_B64 as a per-lane bit.
// Branching on that bit drops neighbors needed for implicit texture derivatives.
inline void LowerFragmentQuadBranches(Shader::Gcn::CFG& cfg) {
    using namespace Shader;
    using namespace Gcn;
    for (auto& branch : cfg) {
        if (branch.end_inst.opcode != Opcode::S_CBRANCH_SCC0 ||
            branch.begin_index >= branch.end_index || !branch.branch_true || !branch.branch_false) continue;
        const auto& mask = cfg.inst_list[branch.end_index - 1];
        const auto saved = mask.dst[0].code;
        if (mask.opcode != Opcode::S_ANDN2_B64 || mask.dst[0].field != OperandField::ScalarGPR ||
            mask.src[0].field != OperandField::ScalarGPR || mask.src[0].code != saved ||
            mask.src[1].field != OperandField::VccLo) continue;

        const auto& exit = *branch.branch_true;
        if (exit.end_index != exit.begin_index + 2) continue;
        const auto& clear = cfg.inst_list[exit.begin_index];
        const auto& exp = cfg.inst_list[exit.begin_index + 1];
        if (clear.opcode != Opcode::S_MOV_B64 || clear.dst[0].field != OperandField::ExecLo ||
            clear.src[0].field != OperandField::ConstZero || exp.opcode != Opcode::EXP ||
            exp.control.exp.en || !exp.control.exp.vm || !exp.control.exp.done ||
            exit.end_inst.opcode != Opcode::S_ENDPGM) continue;

        const auto& shade = *branch.branch_false;
        if (shade.num_predecessors != 1) continue;
        auto index = shade.begin_index;
        for (; index <= shade.end_index; ++index) {
            const auto& load = cfg.inst_list[index];
            if (load.opcode < Opcode::S_LOAD_DWORD || load.opcode > Opcode::S_LOAD_DWORDX16) break;
            const auto count = 1u << (u32(load.opcode) - u32(Opcode::S_LOAD_DWORD));
            if (load.dst[0].code < saved + 2 && saved < load.dst[0].code + count) break;
        }
        if (index > shade.end_index) continue;
        const auto& wqm = cfg.inst_list[index];
        if (wqm.opcode != Opcode::S_WQM_B64 || wqm.dst[0].field != OperandField::ExecLo ||
            wqm.src[0].field != OperandField::ScalarGPR || wqm.src[0].code != saved) continue;

        if (!HasMaskedFragmentExports(cfg, branch, exit, saved, index)) continue;

        IR::IREmitter ir{*branch.ir_block};
        const IR::U32 live{ir.Select(branch.ir_block->branch_cond, ir.Imm32(0u), ir.Imm32(1u))};
        auto quad = ir.QuadBroadcast(live, ir.Imm32(0u));
        for (u32 lane = 1; lane < 4; ++lane) {
            quad = ir.BitwiseOr(quad, ir.QuadBroadcast(live, ir.Imm32(lane)));
        }
        branch.ir_block->branch_cond = ir.ConditionRef(ir.IEqual(quad, ir.Imm32(0u)));

        // Each invocation entering this block belongs to a live quad. The
        // intervening scalar descriptor loads consume neither EXEC nor SCC.
        IR::IREmitter enter{*shade.ir_block, shade.ir_block->begin()};
        enter.SetExec(enter.Imm1(true));
        enter.SetScc(enter.Imm1(true));
    }
}

} // namespace armgt
