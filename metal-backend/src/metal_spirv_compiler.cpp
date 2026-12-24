#include "metal_spirv_compiler.h"
#include "metal_cache_limits.h"
#include "metal_prepared_spirv_cache.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <spirv-tools/optimizer.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace armgt {
namespace {

// Flattens shadGT's branched robust read-only StorageBuffer scalar loads:
//   OpSelectionMerge %merge None
//   OpBranchConditional %cond %then %else
//   %then: %ptr = OpAccessChain %ssbo %zero %idx; %val = OpLoad %ptr; OpBranch %merge
//   %else: OpBranch %merge
//   %merge: %res = OpPhi [%val %then] [%fallback %else]
// into 4 branchless straight-line instructions using OpSelect:
//   %safe_idx = OpSelect %u32 %cond %idx %zero
//   %ptr      = OpAccessChain %ssbo %zero %safe_idx
//   %val      = OpLoad %ptr
//   %res      = OpSelect %ty %cond %val %fallback
// Safe because ValidateMetalShaderResources guarantees every bound StorageBuffer
// (including NullBuffer) has length >= 4 bytes and the variable is NonWritable.
std::vector<std::uint32_t> FlattenRobustBufferLoads(std::span<const std::uint32_t> words) {
    if (words.size() < 5 || words[0] != SpvMagicNumber) return {};
    struct Inst {
        std::size_t off;
        std::uint32_t wc;
        std::uint32_t op;
    };
    std::vector<Inst> insts;
    insts.reserve(words.size() / 4);
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t wc = words[i] >> 16;
        const std::uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) return {};
        insts.push_back({i, wc, op});
        i += wc;
    }

    std::unordered_map<std::uint32_t, std::uint32_t> var_sc;
    std::unordered_map<std::uint32_t, std::uint32_t> var_ptr_ty;
    std::unordered_map<std::uint32_t, std::uint32_t> ptr_pointee;
    std::unordered_map<std::uint32_t, std::uint32_t> struct_m0;
    std::unordered_map<std::uint32_t, std::uint32_t> arr_elem;
    std::unordered_set<std::uint32_t> scalar32_types;
    std::unordered_set<std::uint32_t> int32_types;
    std::unordered_set<std::uint32_t> nonwritable_vars;
    std::unordered_set<std::uint64_t> nonwritable_members;
    std::unordered_map<std::uint32_t, std::uint32_t> const_zero_type;
    std::unordered_map<std::uint32_t, std::uint32_t> id_type;
    std::unordered_map<std::uint32_t, std::uint32_t> non_phi_label_refs;
    std::unordered_map<std::uint32_t, std::uint32_t> phi_label_refs;

    auto record_non_phi_ref = [&](std::uint32_t lbl) { ++non_phi_label_refs[lbl]; };
    for (const auto& ins : insts) {
        const std::uint32_t* w = words.data() + ins.off;
        switch (ins.op) {
        case SpvOpTypeInt:
            if (ins.wc == 4 && w[2] == 32) {
                scalar32_types.insert(w[1]);
                int32_types.insert(w[1]);
            }
            break;
        case SpvOpTypeFloat:
            if (ins.wc == 3 && w[2] == 32) scalar32_types.insert(w[1]);
            break;
        case SpvOpTypeRuntimeArray:
            if (ins.wc == 3) arr_elem[w[1]] = w[2];
            break;
        case SpvOpTypeStruct:
            if (ins.wc >= 3) struct_m0[w[1]] = w[2];
            break;
        case SpvOpTypePointer:
            if (ins.wc == 4) ptr_pointee[w[1]] = w[3];
            break;
        case SpvOpVariable:
            if (ins.wc >= 4) {
                var_ptr_ty[w[2]] = w[1];
                var_sc[w[2]] = w[3];
                id_type[w[2]] = w[1];
            }
            break;
        case SpvOpDecorate:
            if (ins.wc >= 3 && w[2] == SpvDecorationNonWritable) nonwritable_vars.insert(w[1]);
            break;
        case SpvOpMemberDecorate:
            if (ins.wc >= 4 && w[3] == SpvDecorationNonWritable) {
                nonwritable_members.insert((std::uint64_t{w[1]} << 32) | w[2]);
            }
            break;
        case SpvOpConstant:
            if (ins.wc >= 4) {
                id_type[w[2]] = w[1];
                if (ins.wc == 4 && w[3] == 0) const_zero_type[w[2]] = w[1];
            }
            break;
        case SpvOpConstantNull:
            if (ins.wc == 3) {
                id_type[w[2]] = w[1];
                const_zero_type[w[2]] = w[1];
            }
            break;
        case SpvOpBranch:
            if (ins.wc == 2) record_non_phi_ref(w[1]);
            break;
        case SpvOpBranchConditional:
            if (ins.wc >= 4) {
                record_non_phi_ref(w[2]);
                record_non_phi_ref(w[3]);
            }
            break;
        case SpvOpSelectionMerge:
            if (ins.wc == 3) record_non_phi_ref(w[1]);
            break;
        case SpvOpLoopMerge:
            if (ins.wc >= 4) {
                record_non_phi_ref(w[1]);
                record_non_phi_ref(w[2]);
            }
            break;
        case SpvOpSwitch:
            if (ins.wc >= 3) {
                record_non_phi_ref(w[2]);
                for (std::uint32_t k = 4; k < ins.wc; k += 2) record_non_phi_ref(w[k]);
            }
            break;
        case SpvOpPhi:
            if (ins.wc >= 3) {
                id_type[w[2]] = w[1];
                for (std::uint32_t k = 4; k < ins.wc; k += 2) ++phi_label_refs[w[k]];
            }
            break;
        default:
            // Record ResultType -> ResultId for value-producing ops that may produce buffer indices.
            if (ins.wc >= 3 && ins.op != SpvOpLabel && ins.op != SpvOpName && ins.op != SpvOpMemberName &&
                ins.op != SpvOpEntryPoint && ins.op != SpvOpExecutionMode && ins.op != SpvOpCapability &&
                ins.op != SpvOpExtension && ins.op != SpvOpExtInstImport && ins.op != SpvOpMemoryModel &&
                ins.op != SpvOpSource && ins.op != SpvOpSourceExtension && ins.op != SpvOpString &&
                ins.op != SpvOpStore && ins.op != SpvOpFunctionEnd && ins.op != SpvOpReturn &&
                ins.op != SpvOpReturnValue && ins.op != SpvOpKill && ins.op != SpvOpUnreachable &&
                ins.op != SpvOpDemoteToHelperInvocation && ins.op != SpvOpTypeVoid &&
                ins.op != SpvOpTypeBool && ins.op != SpvOpTypeVector && ins.op != SpvOpTypeMatrix &&
                ins.op != SpvOpTypeImage && ins.op != SpvOpTypeSampler && ins.op != SpvOpTypeSampledImage &&
                ins.op != SpvOpTypeArray && ins.op != SpvOpTypeFunction && ins.op != SpvOpLine &&
                ins.op != SpvOpNoLine && ins.op != SpvOpControlBarrier && ins.op != SpvOpMemoryBarrier) {
                id_type[w[2]] = w[1];
            }
            break;
        }
    }

    auto is_nonwritable_32bit_ssbo = [&](std::uint32_t base_id, std::uint32_t load_ty) -> bool {
        const auto sc_it = var_sc.find(base_id);
        if (sc_it == var_sc.end() || sc_it->second != SpvStorageClassStorageBuffer) return false;
        const auto vpt_it = var_ptr_ty.find(base_id);
        if (vpt_it == var_ptr_ty.end()) return false;
        const auto sty_it = ptr_pointee.find(vpt_it->second);
        if (sty_it == ptr_pointee.end()) return false;
        const std::uint32_t struct_ty = sty_it->second;
        if (!nonwritable_vars.count(base_id) &&
            !nonwritable_members.count(std::uint64_t{struct_ty} << 32)) {
            return false;
        }
        const auto m0_it = struct_m0.find(struct_ty);
        if (m0_it == struct_m0.end()) return false;
        const auto elem_it = arr_elem.find(m0_it->second);
        if (elem_it == arr_elem.end()) return false;
        return elem_it->second == load_ty && scalar32_types.count(load_ty) != 0;
    };

    std::uint32_t next_id = words[3];
    std::uint32_t cur_block_label = 0;
    std::unordered_map<std::uint32_t, std::uint32_t> label_remap;
    std::unordered_set<std::uint32_t> deleted_labels;
    std::vector<std::uint32_t> out;
    out.reserve(words.size());
    out.insert(out.end(), words.begin(), words.begin() + 5);

    std::size_t flattened = 0;
    for (std::size_t i = 0; i < insts.size();) {
        const auto& ins = insts[i];
        if (ins.op == SpvOpLabel && ins.wc == 2) {
            cur_block_label = words[ins.off + 1];
        } else if (ins.op == SpvOpFunctionEnd) {
            cur_block_label = 0;
        }

        bool matched = false;
        if (cur_block_label != 0 && i + 9 < insts.size() &&
            insts[i + 0].op == SpvOpSelectionMerge && insts[i + 0].wc == 3 &&
            insts[i + 1].op == SpvOpBranchConditional && insts[i + 1].wc >= 4 &&
            insts[i + 2].op == SpvOpLabel && insts[i + 2].wc == 2 &&
            insts[i + 3].op == SpvOpAccessChain && insts[i + 3].wc == 6 &&
            insts[i + 4].op == SpvOpLoad && insts[i + 4].wc == 4 &&
            insts[i + 5].op == SpvOpBranch && insts[i + 5].wc == 2 &&
            insts[i + 6].op == SpvOpLabel && insts[i + 6].wc == 2 &&
            insts[i + 7].op == SpvOpBranch && insts[i + 7].wc == 2 &&
            insts[i + 8].op == SpvOpLabel && insts[i + 8].wc == 2 &&
            insts[i + 9].op == SpvOpPhi && insts[i + 9].wc == 7 &&
            (i + 10 >= insts.size() || insts[i + 10].op != SpvOpPhi)) {
            const std::uint32_t* w0 = words.data() + insts[i + 0].off;
            const std::uint32_t* w1 = words.data() + insts[i + 1].off;
            const std::uint32_t* w2 = words.data() + insts[i + 2].off;
            const std::uint32_t* w3 = words.data() + insts[i + 3].off;
            const std::uint32_t* w4 = words.data() + insts[i + 4].off;
            const std::uint32_t* w5 = words.data() + insts[i + 5].off;
            const std::uint32_t* w6 = words.data() + insts[i + 6].off;
            const std::uint32_t* w7 = words.data() + insts[i + 7].off;
            const std::uint32_t* w8 = words.data() + insts[i + 8].off;
            const std::uint32_t* w9 = words.data() + insts[i + 9].off;

            const std::uint32_t merge_lbl = w0[1];
            const std::uint32_t cond = w1[1];
            const std::uint32_t t_lbl = w1[2];
            const std::uint32_t f_lbl = w1[3];
            const std::uint32_t ptr_ty = w3[1];
            const std::uint32_t ptr_id = w3[2];
            const std::uint32_t base_id = w3[3];
            const std::uint32_t m0_id = w3[4];
            const std::uint32_t idx_id = w3[5];
            const std::uint32_t load_ty = w4[1];
            const std::uint32_t load_id = w4[2];
            const std::uint32_t phi_ty = w9[1];
            const std::uint32_t phi_id = w9[2];

            std::uint32_t fallback_id = 0;
            bool phi_ok = false;
            if (w9[3] == load_id && w9[4] == t_lbl && w9[6] == f_lbl) {
                fallback_id = w9[5];
                phi_ok = true;
            } else if (w9[5] == load_id && w9[6] == t_lbl && w9[4] == f_lbl) {
                fallback_id = w9[3];
                phi_ok = true;
            }

            const auto zt_it = const_zero_type.find(m0_id);
            const auto it_it = id_type.find(idx_id);
            if (phi_ok && phi_ty == load_ty &&
                w2[1] == t_lbl && w4[3] == ptr_id && w5[1] == merge_lbl &&
                w6[1] == f_lbl && w7[1] == merge_lbl && w8[1] == merge_lbl &&
                non_phi_label_refs[t_lbl] == 1 && phi_label_refs[t_lbl] == 1 &&
                non_phi_label_refs[f_lbl] == 1 && phi_label_refs[f_lbl] == 1 &&
                non_phi_label_refs[merge_lbl] == 3 &&
                zt_it != const_zero_type.end() && int32_types.count(zt_it->second) &&
                it_it != id_type.end() && it_it->second == zt_it->second &&
                is_nonwritable_32bit_ssbo(base_id, load_ty)) {
                const std::uint32_t idx_ty = zt_it->second;
                std::uint32_t safe_idx = m0_id;
                if (idx_id != m0_id) {
                    safe_idx = next_id++;
                    out.push_back((6u << 16) | SpvOpSelect);
                    out.push_back(idx_ty);
                    out.push_back(safe_idx);
                    out.push_back(cond);
                    out.push_back(idx_id);
                    out.push_back(m0_id);
                }
                // OpAccessChain %ptr_ty %ptr_id %base_id %m0_id %safe_idx
                out.push_back((6u << 16) | SpvOpAccessChain);
                out.push_back(ptr_ty);
                out.push_back(ptr_id);
                out.push_back(base_id);
                out.push_back(m0_id);
                out.push_back(safe_idx);
                // OpLoad %load_ty %load_id %ptr_id
                out.push_back((4u << 16) | SpvOpLoad);
                out.push_back(load_ty);
                out.push_back(load_id);
                out.push_back(ptr_id);
                // OpSelect %phi_ty %phi_id %cond %load_id %fallback_id
                out.push_back((6u << 16) | SpvOpSelect);
                out.push_back(phi_ty);
                out.push_back(phi_id);
                out.push_back(cond);
                out.push_back(load_id);
                out.push_back(fallback_id);

                label_remap[merge_lbl] = cur_block_label;
                deleted_labels.insert(t_lbl);
                deleted_labels.insert(f_lbl);
                deleted_labels.insert(merge_lbl);
                ++flattened;
                i += 10;
                matched = true;
            }
        }
        if (!matched) {
            out.insert(out.end(), words.begin() + ins.off, words.begin() + ins.off + ins.wc);
            ++i;
        }
    }

    if (flattened == 0) return {};
    out[3] = next_id;
    // Remap OpPhi incoming block labels that pointed to folded merge blocks, and drop any OpName for deleted labels.
    std::vector<std::uint32_t> cleaned;
    bool has_deleted_names = false;
    for (std::size_t i = 5; i < out.size();) {
        const std::uint32_t wc = out[i] >> 16;
        const std::uint32_t op = out[i] & 0xffffu;
        if (op == SpvOpPhi) {
            for (std::uint32_t k = 4; k < wc; k += 2) {
                std::uint32_t lbl = out[i + k];
                for (auto it = label_remap.find(lbl); it != label_remap.end(); it = label_remap.find(lbl)) {
                    lbl = it->second;
                }
                out[i + k] = lbl;
            }
        } else if (op == SpvOpName && wc >= 2 && deleted_labels.count(out[i + 1])) {
            has_deleted_names = true;
        }
        i += wc;
    }
    if (has_deleted_names) {
        cleaned.reserve(out.size());
        cleaned.insert(cleaned.end(), out.begin(), out.begin() + 5);
        for (std::size_t i = 5; i < out.size();) {
            const std::uint32_t wc = out[i] >> 16;
            const std::uint32_t op = out[i] & 0xffffu;
            if (!(op == SpvOpName && wc >= 2 && deleted_labels.count(out[i + 1]))) {
                cleaned.insert(cleaned.end(), out.begin() + i, out.begin() + i + wc);
            }
            i += wc;
        }
        return cleaned;
    }
    return out;
}

// Work around a SPIRV-Tools SimplificationPass bug where OpConvertSToF applied to an
// OpConstant of unsigned 32-bit OpTypeInt (allowed by SPIR-V §3.32.11 and emitted by shadGT)
// is constant-folded as unsigned (e.g. 0xfffffff0 -> 4294967296.0f instead of -16.0f).
// Fold constant 32-bit OpConvertSToF into an explicit float OpConstant before spirv-opt runs.
std::vector<std::uint32_t> FoldSignedConvertConstants(std::span<const std::uint32_t> words) {
    if (words.size() < 5 || words[0] != SpvMagicNumber) return {};
    std::unordered_set<std::uint32_t> int32_types;
    std::unordered_set<std::uint32_t> f32_types;
    std::unordered_map<std::uint32_t, std::uint32_t> int32_consts;
    std::size_t first_func_off = 0;
    bool needs_fix = false;
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t wc = words[i] >> 16;
        const std::uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) return {};
        if (op == SpvOpFunction && first_func_off == 0) first_func_off = i;
        if (op == SpvOpTypeInt && wc == 4 && words[i + 2] == 32) {
            int32_types.insert(words[i + 1]);
        } else if (op == SpvOpTypeFloat && wc == 3 && words[i + 2] == 32) {
            f32_types.insert(words[i + 1]);
        } else if (op == SpvOpConstant && wc == 4 && int32_types.count(words[i + 1])) {
            int32_consts[words[i + 2]] = words[i + 3];
        } else if (op == SpvOpConvertSToF && wc == 4 && f32_types.count(words[i + 1]) &&
                   int32_consts.count(words[i + 3])) {
            needs_fix = true;
        }
        i += wc;
    }
    if (!needs_fix || first_func_off == 0) return {};

    std::uint32_t next_id = words[3];
    std::unordered_map<std::uint64_t, std::uint32_t> new_f32_consts;
    std::vector<std::uint32_t> injected_consts;
    std::vector<std::uint32_t> body;
    body.reserve(words.size() - first_func_off);
    for (std::size_t i = first_func_off; i < words.size();) {
        const std::uint32_t wc = words[i] >> 16;
        const std::uint32_t op = words[i] & 0xffffu;
        if (op == SpvOpConvertSToF && wc == 4 && f32_types.count(words[i + 1])) {
            if (const auto it = int32_consts.find(words[i + 3]); it != int32_consts.end()) {
                const std::uint32_t f32_ty = words[i + 1];
                const std::uint32_t res_id = words[i + 2];
                const float fval = static_cast<float>(static_cast<std::int32_t>(it->second));
                const std::uint32_t fbits = std::bit_cast<std::uint32_t>(fval);
                const std::uint64_t key = (std::uint64_t{f32_ty} << 32) | fbits;
                auto [cit, inserted] = new_f32_consts.emplace(key, 0u);
                if (inserted) {
                    cit->second = next_id++;
                    injected_consts.push_back((4u << 16) | SpvOpConstant);
                    injected_consts.push_back(f32_ty);
                    injected_consts.push_back(cit->second);
                    injected_consts.push_back(fbits);
                }
                body.push_back((4u << 16) | SpvOpCopyObject);
                body.push_back(f32_ty);
                body.push_back(res_id);
                body.push_back(cit->second);
                i += wc;
                continue;
            }
        }
        body.insert(body.end(), words.begin() + i, words.begin() + i + wc);
        i += wc;
    }

    std::vector<std::uint32_t> out;
    out.reserve(words.size() + injected_consts.size());
    out.insert(out.end(), words.begin(), words.begin() + first_func_off);
    out.insert(out.end(), injected_consts.begin(), injected_consts.end());
    out.insert(out.end(), body.begin(), body.end());
    out[3] = next_id;
    return out;
}

std::vector<std::uint32_t> OptimizeSpirvForMetal(std::span<const std::uint32_t> words) {
    // Only optimize non-trivial guest shaders to keep tiny test/helper compilation instant.
    if (words.size() < 256) return {};
    spvtools::Optimizer opt(SPV_ENV_VULKAN_1_2);
    opt.RegisterPass(spvtools::CreateSimplificationPass());
    opt.RegisterPass(spvtools::CreateRedundancyEliminationPass());
    opt.RegisterPass(spvtools::CreateDeadBranchElimPass());
    opt.RegisterPass(spvtools::CreateAggressiveDCEPass());
    opt.RegisterPass(spvtools::CreateCFGCleanupPass());
    std::vector<std::uint32_t> out;
    spvtools::OptimizerOptions options;
    options.set_run_validator(false);
    if (!opt.Run(words.data(), words.size(), &out, options) || out.empty()) return {};
    return out;
}

// Stripping SpvDecorationNoContraction avoids SPIRV-Cross emitting [[clang::optnone]]
// non-inlined spvFMul/spvFAdd/spvFSub helpers on every floating-point operation, which
// disables Metal LLVM optimization, FMA fusion, and register allocation across the shader.
// Vertex position invariance is preserved separately by SpvDecorationInvariant.
std::vector<std::uint32_t> StripNoContractionDecorations(std::span<const std::uint32_t> words) {
    if (words.size() < 5 || words[0] != SpvMagicNumber) return {};
    bool has_no_contraction = false;
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t wc = words[i] >> 16;
        const std::uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) return {};
        if (op == SpvOpFunction) break;
        if (op == SpvOpDecorate && wc == 3 && words[i + 2] == SpvDecorationNoContraction) {
            has_no_contraction = true;
            break;
        }
        i += wc;
    }
    if (!has_no_contraction) return {};
    std::vector<std::uint32_t> out;
    out.reserve(words.size());
    out.insert(out.end(), words.begin(), words.begin() + 5);
    for (std::size_t i = 5; i < words.size();) {
        const std::uint32_t wc = words[i] >> 16;
        const std::uint32_t op = words[i] & 0xffffu;
        if (wc == 0 || i + wc > words.size()) return {};
        if (op == SpvOpFunction) {
            out.insert(out.end(), words.begin() + i, words.end());
            break;
        }
        if (!(op == SpvOpDecorate && wc == 3 && words[i + 2] == SpvDecorationNoContraction)) {
            out.insert(out.end(), words.begin() + i, words.begin() + i + wc);
        }
        i += wc;
    }
    return out;
}

using PreparedWords = std::shared_ptr<const std::vector<std::uint32_t>>;

PreparedWords PrepareSpirvUncached(std::span<const std::uint32_t> words) {
    const auto stripped = StripNoContractionDecorations(words);
    const auto base0 = stripped.empty() ? words : std::span<const std::uint32_t>{stripped};
    const auto folded = FoldSignedConvertConstants(base0);
    const auto base1 = folded.empty() ? base0 : std::span<const std::uint32_t>{folded};
    const auto flattened = FlattenRobustBufferLoads(base1);
    const auto base = flattened.empty() ? base1 : std::span<const std::uint32_t>{flattened};
    auto optimized = OptimizeSpirvForMetal(base);
    if (optimized.empty() && base.data() != words.data()) optimized.assign(base.begin(), base.end());
    // Empty means "use the input words unchanged".
    return std::make_shared<const std::vector<std::uint32_t>>(std::move(optimized));
}

// The preprocessing + spirv-opt pipeline is a pure function of the input words and
// dominates SPIR-V -> MSL time. Pipelines that differ only in render state (color
// formats, topology, flip) re-submit identical shader words, so memoize the result.
PreparedWords PrepareSpirvForMetal(std::span<const std::uint32_t> words) {
    struct InFlight {
        std::vector<std::uint32_t> input;
        std::condition_variable cv;
        bool done = false;
        PreparedWords output;
    };
    static std::mutex mutex;
    static metal::PreparedSpirvCache cache(metal::CacheLimits().prepared_spirv_bytes);
    static std::unordered_multimap<std::uint64_t, std::shared_ptr<InFlight>> in_flight;

    std::uint64_t hash = 14695981039346656037ull ^ words.size();
    for (const auto w : words) {
        hash ^= w;
        hash *= 1099511628211ull;
    }
    const auto same_words = [&](const std::vector<std::uint32_t>& input) {
        return input.size() == words.size() && std::equal(words.begin(), words.end(), input.begin());
    };
    std::shared_ptr<InFlight> flight;
    {
        std::unique_lock lock(mutex);
        if (auto result = cache.Find(hash, words)) return result;
        const auto [fb, fe] = in_flight.equal_range(hash);
        for (auto it = fb; it != fe; ++it) {
            if (same_words(it->second->input)) {
                flight = it->second;
                flight->cv.wait(lock, [&] { return flight->done; });
                return flight->output;
            }
        }
        flight = std::make_shared<InFlight>();
        flight->input.assign(words.begin(), words.end());
        in_flight.emplace(hash, flight);
    }
    auto output = PrepareSpirvUncached(words);
    {
        std::lock_guard lock(mutex);
        flight->output = output;
        flight->done = true;
        const auto [fb, fe] = in_flight.equal_range(hash);
        for (auto it = fb; it != fe; ++it) {
            if (it->second == flight) {
                in_flight.erase(it);
                break;
            }
        }
        cache.Insert(hash, std::move(flight->input), output);
    }
    flight->cv.notify_all();
    return output;
}

} // namespace

std::shared_ptr<const std::vector<std::uint32_t>> PrepareSpirvForMetalShared(std::span<const std::uint32_t> words) {
    return PrepareSpirvForMetal(words);
}

MetalSpirvCompiler::MetalSpirvCompiler(spvc_context context, SpvExecutionModel model,
                                       const char* stage, std::string& error)
    : context_(context, spvc_context_destroy), model_(model), stage_(stage), error_(error) {}

std::optional<MetalSpirvCompiler> MetalSpirvCompiler::Create(
    std::span<const std::uint32_t> words, SpvExecutionModel model,
    const char* stage, std::string& error) {
    if (words.empty()) {
        error = std::string(stage) + " has no SPIR-V words";
        return std::nullopt;
    }
    const auto prepared = PrepareSpirvForMetal(words);
    const auto effective = prepared->empty() ? words : std::span<const std::uint32_t>{*prepared};
    spvc_context context = nullptr;
    if (spvc_context_create(&context) != SPVC_SUCCESS) {
        error = std::string(stage) + ": could not create SPIRV-Cross context";
        return std::nullopt;
    }
    MetalSpirvCompiler shader{context, model, stage, error};
    spvc_parsed_ir ir = nullptr;
    const spvc_entry_point* entries = nullptr;
    std::size_t count = 0;
    if (!shader.Check(spvc_context_parse_spirv(context, effective.data(), effective.size(), &ir), "parse SPIR-V") ||
        !shader.Check(spvc_context_create_compiler(context, SPVC_BACKEND_MSL, ir,
                                                  SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &shader.compiler_),
                      "create MSL compiler") ||
        !shader.Check(spvc_compiler_get_entry_points(shader.compiler_, &entries, &count),
                      "reflect entry points")) {
        return std::nullopt;
    }
    if (count != 1 || entries[0].execution_model != model) {
        error = std::string(stage) + " requires one SPIR-V entry point for its stage";
        return std::nullopt;
    }
    shader.entry_ = entries[0].name;
    spvc_set active = nullptr;
    if (!shader.Check(spvc_compiler_get_active_interface_variables(shader.compiler_, &active),
                      "find active interface variables") ||
        !shader.Check(spvc_compiler_set_enabled_interface_variables(shader.compiler_, active),
                      "enable active interface variables") ||
        !shader.Check(spvc_compiler_create_shader_resources_for_active_variables(
                          shader.compiler_, &shader.resources_, active),
                      "reflect active resources") ||
        !shader.Check(spvc_compiler_create_compiler_options(shader.compiler_, &shader.options_),
                      "create MSL options") ||
        !shader.SetUint(SPVC_COMPILER_OPTION_MSL_VERSION, SPVC_MAKE_MSL_VERSION(3, 1, 0)) ||
        !shader.SetUint(SPVC_COMPILER_OPTION_MSL_PLATFORM, SPVC_MSL_PLATFORM_MACOS)) {
        return std::nullopt;
    }
    return shader;
}

bool MetalSpirvCompiler::Check(spvc_result result, std::string_view operation) const {
    if (result == SPVC_SUCCESS) {
        return true;
    }
    error_ = stage_;
    error_ += ": ";
    error_ += operation;
    const char* detail = spvc_context_get_last_error_string(context_.get());
    if (detail && *detail) {
        error_ += ": ";
        error_ += detail;
    }
    return false;
}

bool MetalSpirvCompiler::SetBool(spvc_compiler_option option, bool value) const {
    return Check(spvc_compiler_options_set_bool(options_, option, value), "set MSL option");
}

bool MetalSpirvCompiler::SetUint(spvc_compiler_option option, unsigned value) const {
    return Check(spvc_compiler_options_set_uint(options_, option, value), "set MSL option");
}

bool PatchMetalFragmentSubgroupBroadcastFirst(std::string& msl) {
    if (msl.find("simd_broadcast_first") == std::string::npos) {
        return false;
    }
    constexpr std::string_view kTarget =
        "template<typename T>\n"
        "inline T spvSubgroupBroadcastFirst(T value)\n"
        "{\n"
        "    return simd_broadcast_first(value);\n"
        "}\n"
        "\n"
        "template<>\n"
        "inline bool spvSubgroupBroadcastFirst(bool value)\n"
        "{\n"
        "    return !!simd_broadcast_first((ushort)value);\n"
        "}\n"
        "\n"
        "template<uint N>\n"
        "inline vec<bool, N> spvSubgroupBroadcastFirst(vec<bool, N> value)\n"
        "{\n"
        "    return (vec<bool, N>)simd_broadcast_first((vec<ushort, N>)value);\n"
        "}";
    constexpr std::string_view kReplacement =
        "template<typename T>\n"
        "inline T spvSubgroupBroadcastFirst(T value)\n"
        "{\n"
        "    return simd_min(value);\n"
        "}\n"
        "\n"
        "template<>\n"
        "inline float spvSubgroupBroadcastFirst(float value)\n"
        "{\n"
        "    return as_type<float>(simd_min(as_type<uint>(value)));\n"
        "}\n"
        "\n"
        "template<>\n"
        "inline half spvSubgroupBroadcastFirst(half value)\n"
        "{\n"
        "    return as_type<half>(simd_min(as_type<ushort>(value)));\n"
        "}\n"
        "\n"
        "template<>\n"
        "inline bool spvSubgroupBroadcastFirst(bool value)\n"
        "{\n"
        "    return !!simd_min((ushort)value);\n"
        "}\n"
        "\n"
        "template<uint N>\n"
        "inline vec<bool, N> spvSubgroupBroadcastFirst(vec<bool, N> value)\n"
        "{\n"
        "    return (vec<bool, N>)simd_min((vec<ushort, N>)value);\n"
        "}";
    bool changed = false;
    if (const auto pos = msl.find(kTarget); pos != std::string::npos) {
        msl.replace(pos, kTarget.size(), kReplacement);
        changed = true;
    }
    // Fallback if SPIRV-Cross emitted a different helper formatting or direct call.
    constexpr std::string_view kCall = "simd_broadcast_first(";
    constexpr std::string_view kSafeCall = "simd_min(";
    std::size_t pos = 0;
    while ((pos = msl.find(kCall, pos)) != std::string::npos) {
        msl.replace(pos, kCall.size(), kSafeCall);
        pos += kSafeCall.size();
        changed = true;
    }
    return changed;
}

// SPIRV-Cross may infer uint from the guest resource even for a Dref-only
// image. Metal has no depth2d_array<uint>. Never retype an integer fetch,
// a mixed-use binding or a resource passed to an unknown helper.
// A GCN waterfall loop takes one lane's value at a time, runs its body on the lanes with that value and
// repeats for the rest. simd operations skip helper lanes, so a helper lane whose value no other lane
// shares would repeat forever. The body only keeps results where the values match, so every lane can
// use its own value and finish in one pass.
static void PatchMetalWaterfallLoops(std::string& msl) {
    constexpr std::string_view call = " = spvSubgroupBroadcastFirst(";
    const auto identifier = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    for (std::size_t at = 0; (at = msl.find(call, at)) != std::string::npos;) {
        const auto argument = at + call.size();
        auto end = argument;
        while (end < msl.size() && identifier(msl[end])) ++end;
        auto start = at;
        while (start && identifier(msl[start - 1])) --start;
        if (end == argument || start == at || msl.compare(end, 2, ");")) {
            at = argument;
            continue;
        }
        const auto value = msl.substr(argument, end - argument);
        const auto match = "(" + msl.substr(start, at - start) + " == " + value + ")";
        const auto next = std::string_view(msl).substr(end, 256);
        if (next.find(match) == std::string_view::npos) {
            at = argument;
            continue;
        }
        msl.replace(at, end + 1 - at, " = " + value);
        at += value.size();
    }
}

void AddFirstCornerOutputs(std::string& producer, std::string_view fragment) {
    constexpr std::string_view input = " fs_first_attr", location = " [[user(locn", done = "return out;";
    for (std::size_t at = 0; (at = fragment.find(input, at)) != std::string_view::npos;) {
        at = fragment.find_first_not_of("0123456789", at + input.size());
        if (at == std::string_view::npos) return;
        if (!fragment.substr(at).starts_with(location)) continue;
        const auto copy = std::strtoul(std::string(fragment.substr(at + location.size(), 4)).c_str(), nullptr, 10);
        if (copy < kFirstCornerLocation) continue;
        const auto member = std::string(location) + std::to_string(copy - kFirstCornerLocation) + ")";
        const auto found = producer.find(member);
        if (found == std::string::npos ||
            producer.find(std::string(location) + std::to_string(copy) + ")") != std::string::npos) continue;
        const auto space = producer.rfind(' ', found - 1);
        const auto line = producer.rfind('\n', found) + 1;
        const auto type = producer.find_first_not_of(' ', line);
        if (space == std::string::npos || producer.compare(type, 6, "float4")) continue;
        const auto name = producer.substr(space + 1, found - space - 1);
        const auto extra = "armgt_first" + std::to_string(copy);
        producer.insert(producer.find('\n', found) + 1,
                        "    float4 " + extra + std::string(location) + std::to_string(copy) + "), flat]];\n");
        const auto store = "out." + extra + " = out." + name + ";\n    ";
        for (auto end = producer.find(done); end != std::string::npos;
             end = producer.find(done, end + store.size() + done.size())) producer.insert(end, store);
    }
}

// Safe math keeps the exact order of every sum, which made GT7's heaviest full-screen effects up to
// three times slower. Relaxed math still honors NaN and infinity. The pragma is part of the source, so
// only the shaders that carry it are compiled again: full-screen filters, and shaders that are new
// anyway because they read a first corner.
static void PatchMetalRelaxedMath(std::string& msl) {
    constexpr std::string_view start = "using namespace metal;", pragma = "#pragma METAL fp math_mode(relaxed)\n";
    constexpr std::size_t filter_samples = 10;
    const auto at = msl.find(start);
    if (at == std::string::npos || msl.find("#pragma METAL fp") != std::string::npos) return;
    bool relaxed = msl.find(" fs_first_attr") != std::string::npos;
    if (!relaxed && msl.find(" fs_in_attr0 [[user(locn") != std::string::npos &&
        msl.find("fs_in_attr1") == std::string::npos) {
        std::size_t samples = 0;
        for (auto i = msl.find(".sample("); i != std::string::npos && samples < filter_samples;
             i = msl.find(".sample(", i + 1)) ++samples;
        relaxed = samples >= filter_samples;
    }
    if (relaxed) msl.insert(at, pragma);
}

void NormalizeMetalFragmentSource(std::string& msl) {
    PatchMetalRelaxedMath(msl);
    // Only shaders that are new anyway, so that everything else keeps its compiled libraries.
    if (msl.find(" fs_first_attr") != std::string::npos) PatchMetalWaterfallLoops(msl);
    PatchMetalFragmentSubgroupBroadcastFirst(msl);
    constexpr std::string_view type = "texture2d_array<uint> ";
    constexpr std::string_view cast = "spvDepthCast(";
    constexpr std::string_view compare = ").sample_compare(";
    if (msl.find(compare) == std::string::npos) return;
    for (std::size_t pos = 0; (pos = msl.find(type, pos)) != std::string::npos;) {
        const auto decl = pos;
        pos += type.size();
        if (msl.compare(pos, 6, "fs_img")) continue;
        const auto end = msl.find_first_not_of("0123456789", pos + 6);
        if (end == std::string::npos || end == pos + 6 ||
            !std::string_view(msl).substr(end).starts_with(" [[texture(")) continue;
        const auto name = msl.substr(pos, end - pos);
        std::vector<std::size_t> uses;
        bool safe = true;
        for (auto at = msl.find(name); at != std::string::npos; at = msl.find(name, at + name.size())) {
            if (at == pos) continue;
            if (at < cast.size() || msl.compare(at - cast.size(), cast.size(), cast) ||
                msl.compare(at + name.size(), compare.size(), compare)) {
                safe = false;
                break;
            }
            uses.push_back(at);
        }
        if (!safe || uses.empty() || uses.front() < pos) continue;
        for (auto it = uses.rbegin(); it != uses.rend(); ++it)
            msl.replace(*it - cast.size(), cast.size() + name.size() + 1, name);
        msl.replace(decl, type.size(), "depth2d_array<float> ");
    }
}

std::optional<MetalMslSource> MetalSpirvCompiler::Compile() const {
    const char* source = nullptr;
    if (!Check(spvc_compiler_install_compiler_options(compiler_, options_), "install MSL options") ||
        !Check(spvc_compiler_compile(compiler_, &source), "translate SPIR-V to MSL")) {
        return std::nullopt;
    }
    const char* name = spvc_compiler_get_cleansed_entry_point_name(compiler_, entry_.c_str(), model_);
    if (!source || !*source || !name || !*name) {
        error_ = std::string(stage_) + " produced invalid MSL source or entry point";
        return std::nullopt;
    }
    std::string msl{source};
    if (model_ == SpvExecutionModelFragment) {
        NormalizeMetalFragmentSource(msl);
    }
    return MetalMslSource{std::move(msl), name};
}

} // namespace armgt
